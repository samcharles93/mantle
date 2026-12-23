#!/usr/bin/env python3
"""Real Qwen3.5-4B float32 CPU vision + multimodal oracle reference.

Loads `/work/models/hf_repos/Qwen3.5-4B` in float32 CPU eager mode, encodes the
existing synthetic repo fixture `testdata/vision/lfm3vl_test_100x70.png`, runs a
short multimodal prefill + 8 greedy decode steps, and measures 1D-vs-3D MRoPE
discrimination.

Run with:

    /work/models/ref-venv-qwen35/bin/python -I oracle/qwen3_5_vision/gen_real_4b.py

Outputs:
  - `testdata/vision/qwen35_4b_100x70_feats.f32` (little-endian f32 [70, 2560])
  - `testdata/vision/qwen35_4b_reference.json`

Why pure-stdlib PNG decoding and `torch.nn.functional.interpolate`:
`/work/models/ref-venv-qwen35` omits Pillow and torchvision. Decoding the PNG
directly and calling `F.interpolate(..., mode="bicubic", align_corners=False,
antialias=True)` on uint8 matches `testdata/vision/lfm3vl_resized_100x70.u8`
byte for byte (asserted at runtime).
"""

from __future__ import annotations

import json
import math
import resource
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path("/work/models/hf_repos/Qwen3.5-4B")
IMAGE_PATH = REPO_ROOT / "testdata/vision/lfm3vl_test_100x70.png"
RESIZED_REF_PATH = REPO_ROOT / "testdata/vision/lfm3vl_resized_100x70.u8"
FEATS_OUT = REPO_ROOT / "testdata/vision/qwen35_4b_100x70_feats.f32"
REF_OUT = REPO_ROOT / "testdata/vision/qwen35_4b_reference.json"

RESCALE_FACTOR = 1.0 / 255.0
TOP_K = 10
DECODE_STEPS = 8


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


def preprocess_image_from_config(rgb_hwc: np.ndarray, proc_cfg: dict) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Preprocess image using parameters derived from preprocessor_config.json."""
    patch_size = int(proc_cfg["patch_size"])
    temporal_patch_size = int(proc_cfg["temporal_patch_size"])
    merge_size = int(proc_cfg["merge_size"])
    min_pixels = int(proc_cfg["size"]["shortest_edge"])
    max_pixels = int(proc_cfg["size"]["longest_edge"])
    image_mean = proc_cfg["image_mean"]
    image_std = proc_cfg["image_std"]

    h, w, _ = rgb_hwc.shape
    rh, rw = smart_resize_image(h, w, patch_size * merge_size, min_pixels, max_pixels)
    chw = torch.from_numpy(rgb_hwc.copy()).permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(chw, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True)

    if RESIZED_REF_PATH.exists():
        ref_u8 = RESIZED_REF_PATH.read_bytes()
        got_u8 = resized.contiguous().numpy().tobytes()
        if got_u8 != ref_u8:
            diffs = [abs(a - b) for a, b in zip(got_u8, ref_u8)]
            raise SystemExit(
                f"resized uint8 mismatch vs {RESIZED_REF_PATH.name}: max={max(diffs)} nonzero={sum(1 for d in diffs if d)}"
            )

    mean = torch.tensor(image_mean, dtype=torch.float32) * (1.0 / RESCALE_FACTOR)
    std = torch.tensor(image_std, dtype=torch.float32) * (1.0 / RESCALE_FACTOR)
    norm = (resized.to(torch.float32) - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

    grid_h, grid_w = rh // patch_size, rw // patch_size
    patches = norm.reshape(
        1, 3, grid_h // merge_size, merge_size, patch_size, grid_w // merge_size, merge_size, patch_size
    )
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size)
    )
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return flat.contiguous(), grid_thw, (rh, rw)


def top_k_entry(logits: torch.Tensor) -> dict:
    vals, ids = torch.topk(logits, TOP_K)
    val_list = [float(v) for v in vals.tolist()]
    return {
        "ids": [int(i) for i in ids.tolist()],
        "logits": val_list,
        "margin": val_list[0] - val_list[1],
    }


def main() -> None:
    t0 = time.monotonic()
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)

    proc_cfg = json.loads((MODEL_DIR / "preprocessor_config.json").read_text())
    rgb = decode_png_rgb(IMAGE_PATH.read_bytes())
    orig_h, orig_w, _ = rgb.shape
    pixel_values, image_grid_thw, (rh, rw) = preprocess_image_from_config(rgb, proc_cfg)
    grid_t, grid_h, grid_w = [int(x) for x in image_grid_thw[0].tolist()]
    merge_size = int(proc_cfg["merge_size"])
    num_image_tokens = (grid_t * grid_h * grid_w) // (merge_size * merge_size)
    print(
        f"image {IMAGE_PATH.name}: orig=({orig_h},{orig_w}) resized=({rh},{rw}) "
        f"grid_thw={image_grid_thw.tolist()} tokens={num_image_tokens}",
        file=sys.stderr,
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    prompt_text = (
        "<|im_start|>user\n<|vision_start|>"
        + "<|image_pad|>" * num_image_tokens
        + "<|vision_end|>Describe this image briefly.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    model_cfg = json.loads((MODEL_DIR / "config.json").read_text())
    image_token_id = int(model_cfg["image_token_id"])
    mm_token_type_ids = [1 if tok == image_token_id else 0 for tok in prompt_tokens]
    if sum(mm_token_type_ids) != num_image_tokens:
        raise SystemExit(
            f"image token count mismatch: {sum(mm_token_type_ids)} vs {num_image_tokens}"
        )

    print(f"loading Qwen3.5-4B in float32 CPU eager ({len(prompt_tokens)} prompt tokens)...", file=sys.stderr, flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    print(f"loaded in {time.monotonic() - t0:.1f}s (rss_max={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB)", file=sys.stderr, flush=True)

    # 1. Vision encoder pooler_output.
    vis_out = model.model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
    if not torch.isfinite(vis_out).all():
        raise SystemExit("non-finite values in visual pooler_output")
    feats_np = vis_out.detach().to(torch.float32).contiguous().numpy().astype("<f4")
    FEATS_OUT.write_bytes(feats_np.tobytes())
    print(f"wrote {FEATS_OUT} shape={list(feats_np.shape)} bytes={FEATS_OUT.stat().st_size}", file=sys.stderr, flush=True)

    # 2. 3D MRoPE indices and delta.
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long)
    mm_types = torch.tensor([mm_token_type_ids], dtype=torch.int)
    pos_3d, rope_deltas = model.model.get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_types,
    )
    rope_delta = int(rope_deltas.item())

    # 3. Multimodal prefill + 8 greedy decode steps with cached states.
    t_run = time.monotonic()
    out = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_types,
        position_ids=pos_3d,
        use_cache=True,
    )
    prefill_logits = out.logits[0, -1].clone()
    if not torch.isfinite(prefill_logits).all():
        raise SystemExit("non-finite prefill logits")
    cache = out.cache
    top0 = top_k_entry(prefill_logits)
    print(f"prefill done in {time.monotonic() - t_run:.1f}s top1={top0['ids'][0]} logit={top0['logits'][0]:.4f} margin={top0['margin']:.4f}", file=sys.stderr, flush=True)

    seq_len = len(prompt_tokens)
    greedy: list[int] = []
    step_top: list[dict] = []
    next_tok = int(prefill_logits.argmax().item())
    for step in range(DECODE_STEPS):
        greedy.append(next_tok)
        if step == 0:
            step_top.append(top0)
        if step == DECODE_STEPS - 1:
            break
        step_in = torch.tensor([[next_tok]], dtype=torch.long)
        step_pos = torch.full((3, 1, 1), seq_len + step + rope_delta, dtype=torch.long)
        step_out = model(
            input_ids=step_in,
            position_ids=step_pos,
            cache=cache,
            use_cache=True,
        )
        logits_s = step_out.logits[0, -1].clone()
        if not torch.isfinite(logits_s).all():
            raise SystemExit(f"non-finite decode logits at step {step}")
        cache = step_out.cache
        step_top.append(top_k_entry(logits_s))
        next_tok = int(logits_s.argmax().item())
    # Release KV cache before running 1D MRoPE control.
    del cache, out, step_out

    # 4. Control run: plain 1D positions 0..seq_len.
    pos_1d = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).contiguous()
    logits_1d = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_types,
        position_ids=pos_1d,
        use_cache=False,
    ).logits[0, -1].clone()
    top_ids_t = torch.tensor(top0["ids"], dtype=torch.long)
    mrope_1d_top_diff = float((logits_1d[top_ids_t] - prefill_logits[top_ids_t]).abs().max().item())
    mrope_1d_all_max_diff = float((logits_1d - prefill_logits).abs().max().item())
    top_1d = top_k_entry(logits_1d)

    # Also measure swapped H/W on the real prompt.
    pos_swap = pos_3d[[0, 2, 1], :, :].contiguous()
    logits_swap = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_types,
        position_ids=pos_swap,
        use_cache=False,
    ).logits[0, -1].clone()
    mrope_swap_hw_max_diff = float((logits_swap - prefill_logits).abs().max().item())

    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ref = {
        "model": "Qwen3.5-4B",
        "dtype": "float32",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "image_file": IMAGE_PATH.name,
        "image_orig_hw": [orig_h, orig_w],
        "image_resized_hw": [rh, rw],
        "feats_file": FEATS_OUT.name,
        "feats_shape": list(feats_np.shape),
        "grid_thw": image_grid_thw.tolist(),
        "prompt_text": prompt_text,
        "prompt_tokens": prompt_tokens,
        "mm_token_type_ids": mm_token_type_ids,
        "position_ids_3d": pos_3d[:, 0, :].tolist(),
        "rope_delta": rope_delta,
        "top_ids": top0["ids"],
        "top_logits": top0["logits"],
        "greedy": greedy,
        "step_top": step_top,
        "mrope_1d_top_diff": mrope_1d_top_diff,
        "mrope_1d_all_max_diff": mrope_1d_all_max_diff,
        "mrope_1d_top_ids": top_1d["ids"],
        "mrope_1d_top1_logits": top_1d["logits"][:1],
        "mrope_swap_hw_max_diff": mrope_swap_hw_max_diff,
        "peak_rss_mib": round(peak_rss_mib, 1),
    }
    REF_OUT.write_text(json.dumps(ref, indent=2) + "\n")
    print(f"wrote {REF_OUT} ({REF_OUT.stat().st_size} B)", file=sys.stderr, flush=True)
    print(
        f"greedy={greedy} mrope_1d_top_diff={mrope_1d_top_diff:.4f} "
        f"mrope_1d_all_max_diff={mrope_1d_all_max_diff:.4f} "
        f"mrope_swap_hw_max_diff={mrope_swap_hw_max_diff:.4f} "
        f"1d_top1={top_1d['ids'][0]} vs 3d_top1={top0['ids'][0]} "
        f"peak_rss={peak_rss_mib:.1f} MiB",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
