#!/usr/bin/env python3
"""Tiny Qwen3.5 vision + multimodal oracle fixtures.

Builds a deterministic float32 Qwen3_5ForConditionalGeneration (4-layer text
model matching oracle/qwen3_5 plus a 2-layer vision tower with a 4x4 learned
position grid), generates a synthetic non-square PNG (`test_50x34.png`), runs
image preprocessing, vision encoding, 3D MRoPE index generation, multimodal
prefill, 4 greedy cached decode steps, and a 4-frame video case on CPU in eager
mode.

Run with:

    /work/models/ref-venv-qwen35/bin/python -I oracle/qwen3_5_vision/gen_tiny.py

Outputs next to this script:
  - `test_50x34.png` (W=50, H=34 -> smart_resize to W=48, H=32, grid [1, 4, 6])
  - `tiny-model/{config.json,preprocessor_config.json,video_preprocessor_config.json,model.safetensors}`
  - `tiny.json`

Why pure-stdlib PNG I/O and `torch.nn.functional.interpolate`:
`/work/models/ref-venv-qwen35` ships torch, numpy, safetensors, and
transformers without Pillow or torchvision. Its CPU uint8 bicubic antialias
interpolation (`F.interpolate(..., mode="bicubic", align_corners=False,
antialias=True)`) matches `testdata/vision/lfm3vl_resized_100x70.u8` (produced
by torchvision's uint8 resize backend) byte for byte (max diff 0).
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

SEED = 20261223
PERTURB_SEED = 20261224
PERTURB_STD = 0.1
DT_BIAS_STD = 1.0
POS_EMBED_STD = 0.2

IMG_SHORTEST_EDGE = 1536
IMG_LONGEST_EDGE = 4096
VID_SHORTEST_EDGE = 1024
VID_LONGEST_EDGE = 4096
PATCH_SIZE = 8
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]
RESCALE_FACTOR = 1.0 / 255.0

# Filename uses WxH like testdata/vision/lfm3vl_test_100x70.png.
TEST_IMG_W = 50
TEST_IMG_H = 34
VID_FRAME_W = 18
VID_FRAME_H = 34
VID_NUM_FRAMES = 4

VISION_START_ID = 58
VISION_END_ID = 59
IMAGE_TOKEN_ID = 60
VIDEO_TOKEN_ID = 61
EOS_TOKEN_ID = 1

DECODE_STEPS = 4


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png_rgb(rgb_hwc: np.ndarray) -> bytes:
    """Encode an 8-bit HWC RGB numpy array as a deterministic PNG."""
    h, w, c = rgb_hwc.shape
    if c != 3 or rgb_hwc.dtype != np.uint8:
        raise ValueError(f"expected uint8 HxWx3 RGB array, got {rgb_hwc.shape} {rgb_hwc.dtype}")
    raw = b"".join(b"\x00" + rgb_hwc[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=9))
        + _png_chunk(b"IEND", b"")
    )


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb(data: bytes) -> np.ndarray:
    """Decode an 8-bit non-interlaced RGB PNG into an HWC uint8 numpy array."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if comp != 0 or flt != 0 or interlace != 0:
                raise ValueError(f"unsupported PNG header flags: {comp}, {flt}, {interlace}")
            if bit_depth != 8 or color_type != 2:
                raise ValueError(f"expected 8-bit RGB PNG, got depth={bit_depth} type={color_type}")
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    if width is None or height is None:
        raise ValueError("missing IHDR chunk")
    bpp = 3
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    if len(raw) != height * (1 + stride):
        raise ValueError(f"unexpected decompressed PNG size: {len(raw)}")
    out = np.zeros((height, stride), dtype=np.uint8)
    for y in range(height):
        filt = raw[y * (1 + stride)]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (1 + stride) + 1).copy()
        prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
        if filt == 0:
            pass
        elif filt == 1:
            for i in range(bpp, stride):
                row[i] = (int(row[i]) + int(row[i - bpp])) & 0xFF
        elif filt == 2:
            row = ((row.astype(np.int32) + prev.astype(np.int32)) & 0xFF).astype(np.uint8)
        elif filt == 3:
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                row[i] = (int(row[i]) + ((a + int(prev[i])) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                row[i] = (int(row[i]) + _paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter type {filt}")
        out[y] = row
    return out.reshape(height, width, 3)


def make_synthetic_image(height: int, width: int, phase: int = 0) -> np.ndarray:
    """Create a deterministic RGB image with asymmetric gradients and structure.

    Asymmetry across R/G/B, H/W, and patch quadrants ensures channel swaps,
    transposes, wrong merge order, and dropped pos_embed all produce large diffs.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    r = (xx * 255 // max(width - 1, 1) + phase * 37) % 256
    g = (yy * 255 // max(height - 1, 1) + ((xx // 5 + yy // 7 + phase) % 2) * 80) % 256
    b = ((xx * 3 + yy * 5 + phase * 71) % 256)
    # Sharp diagonal accent stripe so bicubic resize matters across pixels.
    diag = np.abs(xx * height - yy * width) < max(height, width) * 2
    r = np.where(diag, (r + 110) % 256, r)
    g = np.where(diag, (255 - g), g)
    b = np.where(diag, (b + 45) % 256, b)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def smart_resize_image(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Match transformers Qwen2VLImageProcessor smart_resize."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def smart_resize_video(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Match transformers Qwen3VLVideoProcessor smart_resize."""
    if num_frames < temporal_factor:
        raise ValueError(f"num_frames={num_frames} < temporal_factor={temporal_factor}")
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height = int(height * scale)
        width = int(width * scale)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = math.ceil(num_frames / temporal_factor) * temporal_factor
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def rescale_and_normalize_chw(images_u8: torch.Tensor) -> torch.Tensor:
    """Match TorchvisionBackend fused rescale_and_normalize in float32."""
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32) * (1.0 / RESCALE_FACTOR)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32) * (1.0 / RESCALE_FACTOR)
    shape = (1,) * (images_u8.ndim - 3) + (3, 1, 1)
    return (images_u8.to(torch.float32) - mean.view(shape)) / std.view(shape)


def preprocess_image(rgb_hwc: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Run Qwen2VLImageProcessor preprocessing via torch uint8 bicubic AA."""
    h, w, _ = rgb_hwc.shape
    factor = PATCH_SIZE * MERGE_SIZE
    rh, rw = smart_resize_image(h, w, factor, IMG_SHORTEST_EDGE, IMG_LONGEST_EDGE)
    chw = torch.from_numpy(rgb_hwc.copy()).permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(chw, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True)
    norm = rescale_and_normalize_chw(resized)
    b, c, _, _ = norm.shape
    grid_h, grid_w = rh // PATCH_SIZE, rw // PATCH_SIZE
    patches = norm.reshape(
        b, c, grid_h // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, grid_w // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE
    )
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, TEMPORAL_PATCH_SIZE, -1, -1)
        .reshape(grid_h * grid_w, c * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE)
    )
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return flat.contiguous(), grid_thw, (rh, rw)


def preprocess_video(frames_hwc: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Run Qwen3VLVideoProcessor preprocessing via torch uint8 bicubic AA."""
    t_in = len(frames_hwc)
    h, w, _ = frames_hwc[0].shape
    factor = PATCH_SIZE * MERGE_SIZE
    rh, rw = smart_resize_video(
        t_in, h, w, TEMPORAL_PATCH_SIZE, factor, VID_SHORTEST_EDGE, VID_LONGEST_EDGE
    )
    vid = torch.stack([torch.from_numpy(f.copy()).permute(2, 0, 1) for f in frames_hwc], dim=0)
    resized = F.interpolate(vid, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True)
    norm = rescale_and_normalize_chw(resized).unsqueeze(0)
    b, num_frames, c, _, _ = norm.shape
    if pad := -num_frames % TEMPORAL_PATCH_SIZE:
        norm = torch.cat([norm, norm[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1)
        num_frames += pad
    grid_t = num_frames // TEMPORAL_PATCH_SIZE
    grid_h, grid_w = rh // PATCH_SIZE, rw // PATCH_SIZE
    patches = norm.view(
        b,
        grid_t,
        TEMPORAL_PATCH_SIZE,
        c,
        grid_h // MERGE_SIZE,
        MERGE_SIZE,
        PATCH_SIZE,
        grid_w // MERGE_SIZE,
        MERGE_SIZE,
        PATCH_SIZE,
    )
    patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    flat = patches.reshape(
        grid_t * grid_h * grid_w,
        c * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE,
    )
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)
    return flat.contiguous(), grid_thw, (rh, rw)


def f32_exact_json(tensor: torch.Tensor):
    """Return nested Python floats formatted at shortest round-trip float32 precision."""
    arr = tensor.detach().to(torch.float32).cpu().numpy()
    flat_f32 = arr.reshape(-1)
    # str(np.float32) gives Dragon4 shortest f32 decimal, halving JSON size while
    # preserving every IEEE-754 float32 bit pattern after JSON parse.
    converted = [float(str(v)) for v in flat_f32]
    check = np.array(converted, dtype=np.float32)
    if not np.array_equal(check.view(np.uint32), flat_f32.view(np.uint32)):
        raise SystemExit("float32 JSON round-trip mismatch")
    return np.array(converted, dtype=object).reshape(arr.shape).tolist()


def tiny_config_dict() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "vision_start_token_id": VISION_START_ID,
        "vision_end_token_id": VISION_END_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "full_attention_interval": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "attn_output_gate": True,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 250000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
            "eos_token_id": EOS_TOKEN_ID,
        },
        # Match published checkpoints: model_type="qwen3_5" and no rope_parameters
        # so transformers defaults to axial RoPE with rope_theta=10000.0.
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "patch_size": PATCH_SIZE,
            "spatial_merge_size": MERGE_SIZE,
            "temporal_patch_size": TEMPORAL_PATCH_SIZE,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
        },
    }


def perturb_learned_constants(model: Qwen3_5ForConditionalGeneration) -> dict[str, int]:
    """Break flat initialized norms, DeltaNet dt_bias, vision biases, and boost pos_embed."""
    gen = torch.Generator().manual_seed(PERTURB_SEED)
    counts = {
        "text_norm": 0,
        "dt_bias": 0,
        "vision_norm_weight": 0,
        "vision_bias": 0,
        "pos_embed": 0,
    }
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "visual" in name:
                if name.endswith("pos_embed.weight"):
                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.add_(POS_EMBED_STD * noise)
                    counts["pos_embed"] += 1
                elif name.endswith("norm.weight") or name.endswith("norm1.weight") or name.endswith("norm2.weight"):
                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.mul_(1.0 + PERTURB_STD * noise)
                    counts["vision_norm_weight"] += 1
                elif name.endswith(".bias"):
                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.add_(PERTURB_STD * noise)
                    counts["vision_bias"] += 1
            else:
                if name.endswith("dt_bias"):
                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.add_(DT_BIAS_STD * noise)
                    counts["dt_bias"] += 1
                elif name.endswith("norm.weight"):
                    noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    if torch.count_nonzero(param) == 0:
                        param.add_(PERTURB_STD * noise)
                    else:
                        param.mul_(1.0 + PERTURB_STD * noise)
                    counts["text_norm"] += 1
    return counts


def run_prefill_and_decode(
    model: Qwen3_5ForConditionalGeneration,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    position_ids_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[int], list[torch.Tensor], int]:
    """Run multimodal prefill + DECODE_STEPS greedy decode steps with KV/DeltaNet cache."""
    model.model.rope_deltas = None
    with torch.no_grad():
        if position_ids_override is None:
            pos_3d, rope_deltas = model.model.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
            )
            delta = int(rope_deltas.item())
            pos_prefill = pos_3d
            model.model.rope_deltas = rope_deltas
        else:
            delta = 0
            pos_prefill = position_ids_override

        out = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=pos_prefill,
            use_cache=True,
        )
        prefill_logits = out.logits[0, -1].clone()
        cache = out.cache

        seq_len = input_ids.shape[1]
        greedy_ids: list[int] = []
        step_logits: list[torch.Tensor] = []
        next_tok = int(prefill_logits.argmax().item())
        for step in range(DECODE_STEPS):
            greedy_ids.append(next_tok)
            step_in = torch.tensor([[next_tok]], dtype=torch.long)
            if position_ids_override is None:
                pos_val = seq_len + step + delta
            else:
                pos_val = seq_len + step
            step_pos = torch.full((3, 1, 1), pos_val, dtype=torch.long)
            step_out = model(
                input_ids=step_in,
                position_ids=step_pos,
                cache=cache,
                use_cache=True,
            )
            logits_s = step_out.logits[0, -1].clone()
            step_logits.append(logits_s)
            cache = step_out.cache
            next_tok = int(logits_s.argmax().item())
    return prefill_logits, greedy_ids, step_logits, delta


def measure_discriminators(
    model: Qwen3_5ForConditionalGeneration,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    pos_3d: torch.Tensor,
    ref_vis: torch.Tensor,
    ref_prefill_logits: torch.Tensor,
    ref_greedy: list[int],
    ref_step_logits: list[torch.Tensor],
) -> dict[str, object]:
    """Measure how strongly each possible implementation mistake moves outputs."""
    seq_len = input_ids.shape[1]
    out: dict[str, object] = {}

    # 1. Plain 1D positions instead of 3D MRoPE.
    pos_1d = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).contiguous()
    logits_1d, greedy_1d, steps_1d, _ = run_prefill_and_decode(
        model, input_ids, pixel_values, image_grid_thw, mm_token_type_ids, position_ids_override=pos_1d
    )
    out["mrope_1d_prefill_max_diff"] = float((logits_1d - ref_prefill_logits).abs().max().item())
    out["mrope_1d_decode_max_diff"] = float(
        max((a - b).abs().max().item() for a, b in zip(steps_1d, ref_step_logits))
    )
    out["mrope_1d_greedy"] = greedy_1d
    out["mrope_1d_greedy_flips"] = greedy_1d != ref_greedy

    # 2. Swapped H and W in 3D MRoPE.
    pos_swap = pos_3d[[0, 2, 1], :, :].contiguous()
    with torch.no_grad():
        logits_swap = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            position_ids=pos_swap,
            use_cache=False,
        ).logits[0, -1]
    out["mrope_swap_hw_max_diff"] = float((logits_swap - ref_prefill_logits).abs().max().item())

    # 3. Vision ablations (non-destructive save/restore).
    def vis_ablate(fn) -> float:
        with torch.no_grad():
            res = fn()
            vis_out = model.model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
            res()
        return float((vis_out - ref_vis).abs().max().item())

    def zero_param(param: torch.Tensor):
        saved = param.clone()
        param.zero_()
        return lambda: param.copy_(saved)

    out["zero_pos_embed_vis_diff"] = vis_ablate(lambda: zero_param(model.model.visual.pos_embed.weight))
    out["zero_patch_bias_vis_diff"] = vis_ablate(
        lambda: zero_param(model.model.visual.patch_embed.proj.bias)
    )
    out["zero_block0_norm1_bias_vis_diff"] = vis_ablate(
        lambda: zero_param(model.model.visual.blocks[0].norm1.bias)
    )
    out["zero_merger_norm_bias_vis_diff"] = vis_ablate(
        lambda: zero_param(model.model.visual.merger.norm.bias)
    )

    def swap_align_corners():
        orig = model.model.visual.interpolation_align_corners
        model.model.visual.interpolation_align_corners = False
        return lambda: setattr(model.model.visual, "interpolation_align_corners", orig)

    out["align_corners_false_vis_diff"] = vis_ablate(swap_align_corners)

    def swap_block_gelu():
        orig = model.model.visual.blocks[0].mlp.act_fn
        model.model.visual.blocks[0].mlp.act_fn = torch.nn.GELU(approximate="none")
        return lambda: setattr(model.model.visual.blocks[0].mlp, "act_fn", orig)

    out["block0_exact_gelu_vis_diff"] = vis_ablate(swap_block_gelu)

    def swap_merger_gelu():
        orig = model.model.visual.merger.act_fn
        model.model.visual.merger.act_fn = torch.nn.GELU(approximate="tanh")
        return lambda: setattr(model.model.visual.merger, "act_fn", orig)

    out["merger_tanh_gelu_vis_diff"] = vis_ablate(swap_merger_gelu)

    def wrong_vis_rope_theta():
        saved_inv = model.model.visual.rotary_emb.inv_freq.clone()
        dim = saved_inv.numel() * 2
        bad = 1.0 / (1_000_000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        model.model.visual.rotary_emb.inv_freq.copy_(bad)
        return lambda: model.model.visual.rotary_emb.inv_freq.copy_(saved_inv)

    out["vision_rope_1e6_vis_diff"] = vis_ablate(wrong_vis_rope_theta)
    return out


def on_disk_state(state: dict[str, torch.Tensor], tied: bool) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in state.items():
        if name == "lm_head.weight" and tied:
            continue
        out[name] = tensor.detach().contiguous().cpu()
    return out


def main() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    here = Path(__file__).resolve().parent
    model_dir = here / "tiny-model"
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = tiny_config_dict()
    (model_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {
                    "shortest_edge": IMG_SHORTEST_EDGE,
                    "longest_edge": IMG_LONGEST_EDGE,
                },
                "patch_size": PATCH_SIZE,
                "temporal_patch_size": TEMPORAL_PATCH_SIZE,
                "merge_size": MERGE_SIZE,
                "image_mean": IMAGE_MEAN,
                "image_std": IMAGE_STD,
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
            },
            indent=2,
        )
        + "\n"
    )
    (model_dir / "video_preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {
                    "shortest_edge": VID_SHORTEST_EDGE,
                    "longest_edge": VID_LONGEST_EDGE,
                },
                "patch_size": PATCH_SIZE,
                "temporal_patch_size": TEMPORAL_PATCH_SIZE,
                "merge_size": MERGE_SIZE,
                "image_mean": IMAGE_MEAN,
                "image_std": IMAGE_STD,
                "processor_class": "Qwen3VLProcessor",
                "video_processor_type": "Qwen3VLVideoProcessor",
            },
            indent=2,
        )
        + "\n"
    )

    config = Qwen3_5Config.from_pretrained(model_dir)
    if config.vision_config.rope_parameters != {"rope_theta": 10000.0, "rope_type": "axial"}:
        raise SystemExit(f"unexpected default vision rope_parameters: {config.vision_config.rope_parameters}")

    model = Qwen3_5ForConditionalGeneration._from_config(config, attn_implementation="eager")
    model = model.to(torch.float32).eval()
    perturbed = perturb_learned_constants(model)

    # Save and reload strictly before running oracle captures.
    save_file(on_disk_state(model.state_dict(), config.tie_word_embeddings), model_dir / "model.safetensors")

    # Generate synthetic non-square PNG and decode back from disk bytes.
    png_path = here / f"test_{TEST_IMG_W}x{TEST_IMG_H}.png"
    synth = make_synthetic_image(TEST_IMG_H, TEST_IMG_W, phase=0)
    png_bytes = encode_png_rgb(synth)
    png_path.write_bytes(png_bytes)
    decoded = decode_png_rgb(png_path.read_bytes())
    if not np.array_equal(synth, decoded):
        raise SystemExit("PNG round-trip mismatch")

    pixel_values, image_grid_thw, (rh, rw) = preprocess_image(decoded)
    grid_t, grid_h, grid_w = [int(x) for x in image_grid_thw[0].tolist()]
    side = int(round(math.sqrt(config.vision_config.num_position_embeddings)))
    if grid_h == grid_w or (grid_h == side and grid_w == side):
        raise SystemExit(f"image grid must be non-square and force interpolation from {side}x{side}, got {image_grid_thw}")
    if (rh, rw) == (TEST_IMG_H, TEST_IMG_W):
        raise SystemExit("image was not resized by smart_resize")

    num_image_tokens = (grid_t * grid_h * grid_w) // (MERGE_SIZE * MERGE_SIZE)
    with torch.no_grad():
        vis_out = model.model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
    if vis_out.shape != (num_image_tokens, config.vision_config.out_hidden_size):
        raise SystemExit(f"unexpected vis_out shape: {vis_out.shape}")

    prompt_list = [2, 3, VISION_START_ID] + [IMAGE_TOKEN_ID] * num_image_tokens + [VISION_END_ID, 4, 5, 6]
    mm_types_list = [0, 0, 0] + [1] * num_image_tokens + [0, 0, 0, 0]
    input_ids = torch.tensor([prompt_list], dtype=torch.long)
    mm_token_type_ids = torch.tensor([mm_types_list], dtype=torch.int)

    with torch.no_grad():
        pos_3d, rope_deltas = model.model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
    prefill_logits, greedy_ids, step_logits, rope_delta = run_prefill_and_decode(
        model, input_ids, pixel_values, image_grid_thw, mm_token_type_ids
    )

    # Confirm explicit position_ids match model.model auto-computation (cache=None and decode rope_deltas).
    with torch.no_grad():
        model.model.rope_deltas = None
        auto_out = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=True,
        )
        auto_prefill_diff = (auto_out.logits[0, -1] - prefill_logits).abs().max().item()
        auto_step0 = model(
            input_ids=torch.tensor([[greedy_ids[0]]], dtype=torch.long),
            cache=auto_out.cache,
            use_cache=True,
        ).logits[0, -1]
        auto_decode0_diff = (auto_step0 - step_logits[0]).abs().max().item()
    if auto_prefill_diff != 0.0 or auto_decode0_diff != 0.0:
        raise SystemExit(f"auto vs explicit MRoPE mismatch: prefill={auto_prefill_diff}, decode0={auto_decode0_diff}")

    # Reload model strictly from disk and assert diff == 0.0 on vision and multimodal prefill.
    torch.manual_seed(SEED + 1)
    reloaded_cfg = Qwen3_5Config.from_pretrained(model_dir)
    reloaded = Qwen3_5ForConditionalGeneration._from_config(reloaded_cfg, attn_implementation="eager")
    reloaded = reloaded.to(torch.float32).eval()
    missing, unexpected = reloaded.load_state_dict(load_file(model_dir / "model.safetensors"), strict=False)
    missing = [n for n in missing if n != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"reload mismatch: missing={missing}, unexpected={unexpected}")
    reloaded.tie_weights()
    with torch.no_grad():
        rel_vis = reloaded.model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
        vis_reload_diff = float((rel_vis - vis_out).abs().max().item())
        rel_logits, rel_greedy, rel_steps, rel_delta = run_prefill_and_decode(
            reloaded, input_ids, pixel_values, image_grid_thw, mm_token_type_ids
        )
        logits_reload_diff = float((rel_logits - prefill_logits).abs().max().item())
        steps_reload_diff = float(max((a - b).abs().max().item() for a, b in zip(rel_steps, step_logits)))
    if vis_reload_diff != 0.0 or logits_reload_diff != 0.0 or steps_reload_diff != 0.0 or rel_greedy != greedy_ids or rel_delta != rope_delta:
        raise SystemExit(
            f"reload diff nonzero: vis={vis_reload_diff} logits={logits_reload_diff} steps={steps_reload_diff}"
        )

    # 4-frame synthetic video case exercising temporal splitting and per-block independence.
    vid_frames = [make_synthetic_image(VID_FRAME_H, VID_FRAME_W, phase=i + 1) for i in range(VID_NUM_FRAMES)]
    vid_pixels, vid_grid_thw, (vrh, vrw) = preprocess_video(vid_frames)
    vt, vh, vw = [int(x) for x in vid_grid_thw[0].tolist()]
    patches_per_block = vh * vw
    tokens_per_block = patches_per_block // (MERGE_SIZE * MERGE_SIZE)
    with torch.no_grad():
        vid_out = model.model.visual(vid_pixels, grid_thw=vid_grid_thw).pooler_output
        b0 = model.model.visual(vid_pixels[:patches_per_block], grid_thw=torch.tensor([[1, vh, vw]])).pooler_output
        b1 = model.model.visual(vid_pixels[patches_per_block:], grid_thw=torch.tensor([[1, vh, vw]])).pooler_output
        vid_indep_diff = float((vid_out - torch.cat([b0, b1], dim=0)).abs().max().item())
        vid_block_sep = float((b0 - b1).abs().max().item())
    if vid_indep_diff > 1e-6 or vid_block_sep < 1e-3:
        raise SystemExit(f"video check failed: indep_diff={vid_indep_diff}, block_sep={vid_block_sep}")

    vid_prompt = (
        [2, VISION_START_ID]
        + [VIDEO_TOKEN_ID] * tokens_per_block
        + [VISION_END_ID, 7, VISION_START_ID]
        + [VIDEO_TOKEN_ID] * tokens_per_block
        + [VISION_END_ID, 4]
    )
    vid_mm_types = [0, 0] + [2] * tokens_per_block + [0, 0, 0] + [2] * tokens_per_block + [0, 0]
    with torch.no_grad():
        vid_pos_3d, vid_rope_deltas = model.model.get_rope_index(
            torch.tensor([vid_prompt], dtype=torch.long),
            video_grid_thw=vid_grid_thw,
            mm_token_type_ids=torch.tensor([vid_mm_types], dtype=torch.int),
        )

    disc = measure_discriminators(
        model,
        input_ids,
        pixel_values,
        image_grid_thw,
        mm_token_type_ids,
        pos_3d,
        vis_out,
        prefill_logits,
        greedy_ids,
        step_logits,
    )

    result = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "float32",
        "config": {
            "text_hidden_size": config.text_config.hidden_size,
            "num_hidden_layers": config.text_config.num_hidden_layers,
            "layer_types": config.text_config.layer_types,
            "rms_norm_eps": config.text_config.rms_norm_eps,
            "mrope_section": config.text_config.rope_parameters["mrope_section"],
            "mrope_interleaved": config.text_config.rope_parameters["mrope_interleaved"],
            "vision_depth": config.vision_config.depth,
            "vision_hidden_size": config.vision_config.hidden_size,
            "vision_num_heads": config.vision_config.num_heads,
            "vision_out_hidden_size": config.vision_config.out_hidden_size,
            "vision_num_position_embeddings": config.vision_config.num_position_embeddings,
            "vision_rope_parameters_default": config.vision_config.rope_parameters,
            "patch_size": PATCH_SIZE,
            "spatial_merge_size": MERGE_SIZE,
            "temporal_patch_size": TEMPORAL_PATCH_SIZE,
            "perturbed": perturbed,
        },
        "image": {
            "file": png_path.name,
            "orig_hw": [TEST_IMG_H, TEST_IMG_W],
            "resized_hw": [rh, rw],
            "grid_thw": image_grid_thw.tolist(),
            "pixel_values_shape": list(pixel_values.shape),
            "pixel_values": f32_exact_json(pixel_values),
            "pooler_output_shape": list(vis_out.shape),
            "pooler_output": f32_exact_json(vis_out),
        },
        "multimodal": {
            "input_ids": prompt_list,
            "mm_token_type_ids": mm_types_list,
            "position_ids_3d": pos_3d[:, 0, :].tolist(),
            "rope_delta": rope_delta,
            "prefill_logits": f32_exact_json(prefill_logits),
            "greedy_ids": greedy_ids,
            "decode_logits": [f32_exact_json(s) for s in step_logits],
        },
        "video": {
            "num_frames": VID_NUM_FRAMES,
            "orig_hw": [VID_FRAME_H, VID_FRAME_W],
            "resized_hw": [vrh, vrw],
            "grid_thw": vid_grid_thw.tolist(),
            "pixel_values_shape": list(vid_pixels.shape),
            "pixel_values": f32_exact_json(vid_pixels),
            "pooler_output_shape": list(vid_out.shape),
            "pooler_output": f32_exact_json(vid_out),
            "per_block_indep_max_diff": vid_indep_diff,
            "block0_vs_block1_max_diff": vid_block_sep,
            "input_ids": vid_prompt,
            "mm_token_type_ids": vid_mm_types,
            "position_ids_3d": vid_pos_3d[:, 0, :].tolist(),
            "rope_delta": int(vid_rope_deltas.item()),
        },
        "checks": {
            "reload_vis_diff": vis_reload_diff,
            "reload_prefill_logits_diff": logits_reload_diff,
            "reload_decode_logits_diff": steps_reload_diff,
            **disc,
        },
    }

    out_path = here / "tiny.json"
    out_path.write_text(json.dumps(result, separators=(",", ":")))
    st_bytes = (model_dir / "model.safetensors").stat().st_size
    print(f"png: {png_path} ({png_path.stat().st_size} B) orig=({TEST_IMG_H},{TEST_IMG_W}) resized=({rh},{rw}) grid={image_grid_thw.tolist()}", file=sys.stderr)
    print(f"safetensors: {st_bytes} B, perturbed={perturbed}", file=sys.stderr)
    print(f"tiny.json: {out_path.stat().st_size} B", file=sys.stderr)
    print(f"video: grid={vid_grid_thw.tolist()} indep_diff={vid_indep_diff:.3e} block_sep={vid_block_sep:.3e}", file=sys.stderr)
    print(f"reload diffs: vis={vis_reload_diff:.3e} prefill={logits_reload_diff:.3e} decode={steps_reload_diff:.3e}", file=sys.stderr)
    print(f"greedy={greedy_ids} rope_delta={rope_delta}", file=sys.stderr)
    for k, v in disc.items():
        print(f"  disc.{k} = {v}", file=sys.stderr)


if __name__ == "__main__":
    main()
