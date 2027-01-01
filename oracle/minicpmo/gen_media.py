#!/usr/bin/env python3
"""Generate tiny MiniCPM-o 5.5 media reference fixtures.

Builds float32 tiny vision and audio towers from the local MiniCPM-o 5.5
checkpoint code plus transformers' `MiniCPMV4_7VisionModel`, writes their
weights in the published checkpoint naming (`vpm.*`, `vit_merger.*`,
`resampler.mlp.0.mlp.0/2.*`, `apm.*`, `audio_projection_layer.*`), and
captures the production-reference arithmetic:

* image preprocessing (patch layout, tgt_sizes, token counts and placeholder)
  for an unsliced and a sliced synthetic RGB PNG;
* vision tower per-stage outputs through the window merger and resampler;
* Whisper log-mel (dynamic max-8 dB clip), encoder rows, ReLU projector and
  AvgPool1d(5) rows for a deterministic 16-bit PCM WAV;
* canvas MRoPE token sequences, 3 x L `[T, H, W]` positions and rope deltas
  from the checkpoint's `mrope_canvas.py`, plus a pure-text control.

Run with the Qwen3.5 reference venv (which has torch/transformers/tokenizers
but neither Pillow nor torchvision):

    /work/models/ref-venv-qwen35/bin/python -I oracle/minicpmo/gen_media.py

Both image cases are chosen so the Pillow resize is the identity (32x16
source with scale_resolution=20, size_divisor=16; slices are 16x16 crops), so
no Pillow code is needed. The local `modeling_minicpmo.py` is loaded with
importlib under a minimal PIL/AutoImageProcessor shim because its sibling
`processing_minicpmo.py` imports PIL at module load; no processor image code
is executed through that shim.

Outputs next to this script:
  - `test_image.png` (32x16 8-bit RGB)
  - `test_audio.wav` (16 kHz mono 16-bit PCM, 7600 samples, 48 mel frames)
  - `media-model/{config.json,preprocessor_config.json,processor_config.json,model.safetensors}`
  - `media_tiny.json`
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import struct
import sys
import types
import wave
import zlib
from pathlib import Path

# Loading the local checkpoint modules must not leave __pycache__ in the model dir.
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file

SEED = 20261225
PERTURB_SEED = 20261226

LOCAL_MINICPM_DIR = Path("/work/models/hf_repos/MiniCPM-o-5_5-int4")

# Tiny vision tower.
VISION_HIDDEN = 32
VISION_INTERMEDIATE = 96
VISION_LAYERS = 3
VISION_HEADS = 4
VISION_PATCH = 4
VISION_IMAGE_SIZE = 16
VISION_INSERT_LAYER = 1
VISION_WINDOW = (2, 2)
VISION_NORM_EPS = 1e-5
MERGE_KERNEL = (2, 2)
MERGER_TIMES = 1
TEXT_HIDDEN = 16
TOKEN_DIVISOR = 16  # downsample_mode="16x"

# Tiny image processor / test image.
IMAGE_WIDTH = 32
IMAGE_HEIGHT = 16
SCALE_RESOLUTION = 20
MAX_SLICE_NUMS = 2
SIZE_DIVISOR = VISION_PATCH * 4  # version >= 4.6: max(size_divisor, patch_size * 4)
IMAGE_MEAN = [0.5, 0.5, 0.5]
IMAGE_STD = [0.5, 0.5, 0.5]
IMAGE_FEATURE_SIZE = 2  # fallback only; equals source tokens of the 32x16 tiny image

# Tiny Whisper encoder / projector.
AUDIO_D_MODEL = 16
AUDIO_HEADS = 2
# Keep the published invariant encoder_ffn_dim == 4 * d_model (4096 / 4 = 1024)
# so the projector input width is both ffn_dim // 4 and d_model.
AUDIO_FFN = 64
AUDIO_LAYERS = 2
AUDIO_MAX_POSITIONS = 32
AUDIO_MEL_BINS = 8
AUDIO_SAMPLE_RATE = 16000
AUDIO_N_FFT = 400
AUDIO_HOP = 160
AUDIO_CHUNK_SECONDS = 30
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_SECONDS
AUDIO_POOL_STEP = 5
WAVEFORM_SAMPLES = 7600  # 0.475 s -> 48 mel frames -> 24 CNN rows -> 4 pooled rows
PROJECTOR_IN = AUDIO_FFN // 4
PROJECTOR_OUT = TEXT_HIDDEN
if PROJECTOR_IN != AUDIO_D_MODEL:
    raise SystemExit("audio_ffn_dim // 4 must equal d_model")

# Special token ids pinned from tokenizer.json (task-3).
EXPECTED_SPECIAL_IDS = {
    "<image>": 248078,
    "</image>": 248079,
    "<slice>": 248088,
    "</slice>": 248089,
    "<image_id>": 248090,
    "</image_id>": 248091,
    "<unk>": 248077,
    "<|audio_start|>": 248070,
    "<|audio_end|>": 248071,
    "<|audio|>": 248096,
    "<|listen|>": 248102,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
}
EXPECTED_NEWLINE_ID = 198


def f32_json(array) -> list:
    """Nested Python floats at shortest round-trip float32 precision."""
    arr = np.asarray(array, dtype=np.float32)
    flat = arr.reshape(-1)
    converted = [float(str(v)) for v in flat]
    check = np.array(converted, dtype=np.float32)
    if not np.array_equal(check.view(np.uint32), flat.view(np.uint32)):
        raise SystemExit("float32 JSON round-trip mismatch")
    return np.array(converted, dtype=object).reshape(arr.shape).tolist()


def tensor_f32(tensor: torch.Tensor) -> list:
    return f32_json(tensor.detach().to(torch.float32).cpu().numpy())


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png_rgb(rgb_hwc: np.ndarray) -> bytes:
    """Encode an 8-bit HWC RGB array as a deterministic PNG."""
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


def verify_filter0_png(data: bytes, rgb_hwc: np.ndarray) -> None:
    """Check the filter-0 RGB PNG round-trips to the source pixels."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit("not a PNG")
    pos = 8
    width = height = None
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, depth, colour, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if (depth, colour, comp, flt, interlace) != (8, 2, 0, 0, 0):
                raise SystemExit("unexpected PNG header fields")
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    if (width, height) != (rgb_hwc.shape[1], rgb_hwc.shape[0]):
        raise SystemExit("PNG dimensions differ from source")
    raw = zlib.decompress(bytes(idat))
    stride = width * 3
    rows = []
    for y in range(height):
        if raw[y * (1 + stride)] != 0:
            raise SystemExit("expected filter-0 PNG row")
        rows.append(raw[y * (1 + stride) + 1 : (y + 1) * (1 + stride)])
    decoded = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(height, width, 3)
    if not np.array_equal(decoded, rgb_hwc):
        raise SystemExit("encoded PNG does not round-trip to source pixels")


def make_synthetic_image(height: int, width: int) -> np.ndarray:
    """Deterministic strongly asymmetric 4x4-patch structured RGB image."""
    yy, xx = np.mgrid[0:height, 0:width]
    bx = xx // VISION_PATCH
    by = yy // VISION_PATCH
    r = (xx * 7 + yy * 13 + bx * 29 + by * 37 + 11) % 256
    g = (xx * 3 + yy * 11 + ((bx * 5 + by * 7) % 256) + 40) % 256
    b = (xx * 19 + yy * 5 + (xx * yy) % 113 + 80) % 256
    diag = np.abs(xx * height - yy * width) < max(height, width) * 2
    r = np.where(diag, (r + 97) % 256, r)
    g = np.where(diag, 255 - g, g)
    b = np.where(diag, (b + 53) % 256, b)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def synthetic_waveform_pcm16(num_samples: int) -> np.ndarray:
    """Deterministic 16-bit PCM mono waveform with a quiet head and silent gap."""
    n = np.arange(num_samples, dtype=np.float64)
    t = n / AUDIO_SAMPLE_RATE
    env = np.full(num_samples, 0.55, dtype=np.float64)
    env[: max(1, num_samples // 10)] = 0.05
    gap_start = num_samples // 2
    env[gap_start : gap_start + max(1, num_samples // 20)] = 0.0
    wave_f = env * (
        0.6 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 1234.0 * t + 0.4)
        + 0.1 * np.sin(2.0 * np.pi * 2871.0 * t)
    )
    return np.round(np.clip(wave_f, -1.0, 1.0) * 32767.0).astype(np.int16)


def encode_wav_pcm16(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono signed 16-bit PCM as a standard RIFF/WAVE file."""
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


def verify_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, sample_rate):
            raise SystemExit("WAV header mismatch")
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    if not np.array_equal(frames, pcm):
        raise SystemExit("WAV payload mismatch")


def ensure_divide(length: float, divisor: int) -> int:
    """Mirror MiniCPMVImageProcessor.ensure_divide (Python round half-even)."""
    return max(round(length / divisor) * divisor, divisor)


def find_best_resize(
    original_size: tuple[int, int],
    scale_resolution: int,
    patch_size: int,
    allow_upscale: bool,
    size_divisor: int,
) -> tuple[int, int]:
    width, height = original_size
    if width * height > scale_resolution * scale_resolution or allow_upscale:
        ratio = width / height
        height = int(scale_resolution / math.sqrt(ratio))
        width = int(height * ratio)
    return (
        ensure_divide(width, size_divisor),
        ensure_divide(height, size_divisor),
    )


def get_refine_size(
    original_size: tuple[int, int],
    grid: list[int],
    scale_resolution: int,
    patch_size: int,
    allow_upscale: bool,
    size_divisor: int,
) -> tuple[int, int]:
    width, height = original_size
    grid_x, grid_y = grid
    refine_width = ensure_divide(width, grid_x)
    refine_height = ensure_divide(height, grid_y)
    grid_width = refine_width / grid_x
    grid_height = refine_height / grid_y
    best_width, best_height = find_best_resize(
        (grid_width, grid_height),
        scale_resolution,
        patch_size,
        allow_upscale,
        size_divisor,
    )
    return best_width * grid_x, best_height * grid_y


def get_sliced_grid(
    image_size: tuple[int, int], max_slice_nums: int, scale_resolution: int
) -> list[int] | None:
    """Mirror MiniCPMVImageProcessor.get_sliced_grid; grid is [cols, rows]."""
    original_width, original_height = image_size
    log_ratio = math.log(original_width / original_height)
    ratio = original_width * original_height / (scale_resolution * scale_resolution)
    multiple = min(math.ceil(ratio), max_slice_nums)
    if multiple <= 1:
        return None
    candidate_grids = []
    for split_nums in [multiple - 1, multiple, multiple + 1]:
        if split_nums == 1 or split_nums > max_slice_nums:
            continue
        factor = 1
        while factor <= split_nums:
            if split_nums % factor == 0:
                candidate_grids.append([factor, split_nums // factor])
            factor += 1
    best_grid = [1, 1]
    min_error = float("inf")
    for grid in candidate_grids:
        error = abs(log_ratio - math.log(grid[0] / grid[1]))
        if error < min_error:
            best_grid = grid
            min_error = error
    return best_grid


def normalize_chw(rgb: np.ndarray) -> np.ndarray:
    """Pillow RGB -> float32 /255, (x-mean)/std, channel-first [3, H, W]."""
    x = rgb.astype(np.float32) / np.float32(255.0)
    mean = np.array(IMAGE_MEAN, dtype=np.float32)[None, None, :]
    std = np.array(IMAGE_STD, dtype=np.float32)[None, None, :]
    hwc = (x - mean) / std
    return np.ascontiguousarray(np.transpose(hwc, (2, 0, 1))).astype(np.float32)


def reshape_by_patch(chw: np.ndarray) -> np.ndarray:
    """Processor reshape_by_patch: [3, H, W] -> [3, patch, L*patch]."""
    t = torch.from_numpy(np.ascontiguousarray(chw))
    patches = F.unfold(
        t, (VISION_PATCH, VISION_PATCH), stride=(VISION_PATCH, VISION_PATCH)
    )
    patches = patches.reshape(t.shape[0], VISION_PATCH, VISION_PATCH, -1)
    patches = patches.permute(0, 1, 3, 2).reshape(t.shape[0], VISION_PATCH, -1)
    return patches.numpy()


def preprocess_image_case(rgb: np.ndarray, max_slice_nums: int) -> dict:
    """Mirror MiniCPMVImageProcessor.slice_image + get_sliced_images.

    Both fixture cases are asserted to have identity resize dimensions so the
    missing Pillow dependency is never on the reference path.
    """
    height, width = rgb.shape[:2]
    grid = get_sliced_grid((width, height), max_slice_nums, SCALE_RESOLUTION)
    blocks = []
    slices = []
    if grid is None:
        source_size = find_best_resize(
            (width, height),
            SCALE_RESOLUTION,
            VISION_PATCH,
            allow_upscale=True,
            size_divisor=SIZE_DIVISOR,
        )
        if source_size != (width, height):
            raise SystemExit(f"test image needs non-identity source resize: {source_size}")
        slices.append(
            {
                "kind": "source",
                "row": None,
                "col": None,
                "width": width,
                "height": height,
                "resized_width": width,
                "resized_height": height,
                "rgb": rgb,
            }
        )
        out_grid = [0, 0]
    else:
        source_size = find_best_resize(
            (width, height),
            SCALE_RESOLUTION,
            VISION_PATCH,
            allow_upscale=False,
            size_divisor=SIZE_DIVISOR,
        )
        if source_size != (width, height):
            raise SystemExit(f"test image needs non-identity source resize: {source_size}")
        refine_size = get_refine_size(
            (width, height),
            grid,
            SCALE_RESOLUTION,
            VISION_PATCH,
            allow_upscale=True,
            size_divisor=SIZE_DIVISOR,
        )
        if refine_size != (width, height):
            raise SystemExit(f"test image needs non-identity refine resize: {refine_size}")
        cols, rows = grid
        patch_w = width // cols
        patch_h = height // rows
        slices.append(
            {
                "kind": "source",
                "row": None,
                "col": None,
                "width": width,
                "height": height,
                "resized_width": width,
                "resized_height": height,
                "rgb": rgb,
            }
        )
        for row in range(rows):
            for col in range(cols):
                crop = rgb[
                    row * patch_h : (row + 1) * patch_h,
                    col * patch_w : (col + 1) * patch_w,
                ]
                slices.append(
                    {
                        "kind": "slice",
                        "row": row,
                        "col": col,
                        "width": patch_w,
                        "height": patch_h,
                        "resized_width": patch_w,
                        "resized_height": patch_h,
                        "rgb": crop,
                    }
                )
        out_grid = [cols, rows]

    for entry in slices:
        block_rgb = entry["rgb"]
        chw = normalize_chw(block_rgb)
        raw = reshape_by_patch(chw)
        grid_h = block_rgb.shape[0] // VISION_PATCH
        grid_w = block_rgb.shape[1] // VISION_PATCH
        num_patches = grid_h * grid_w
        if raw.shape != (3, VISION_PATCH, num_patches * VISION_PATCH):
            raise SystemExit(f"unexpected reshape_by_patch shape {raw.shape}")
        patch_rows = (
            raw.reshape(3, VISION_PATCH, num_patches, VISION_PATCH)
            .transpose(2, 0, 1, 3)
            .reshape(num_patches, 3 * VISION_PATCH * VISION_PATCH)
        )
        expected_rows = []
        for index in range(num_patches):
            py, px = divmod(index, grid_w)
            patch = chw[
                :,
                py * VISION_PATCH : (py + 1) * VISION_PATCH,
                px * VISION_PATCH : (px + 1) * VISION_PATCH,
            ]
            expected_rows.append(patch.reshape(-1))
        if not np.array_equal(patch_rows, np.stack(expected_rows)):
            raise SystemExit("patch_rows layout differs from direct raster patch extraction")
        blocks.append(
            {
                "kind": entry["kind"],
                "row": entry["row"],
                "col": entry["col"],
                "width": entry["width"],
                "height": entry["height"],
                "resized_width": entry["resized_width"],
                "resized_height": entry["resized_height"],
                "tgt_size": [grid_h, grid_w],
                "pixel_values_shape": list(raw.shape),
                "pixel_values": raw.astype(np.float32),
                "patch_rows": patch_rows.astype(np.float32),
            }
        )

    source = blocks[0]
    patch_tokens = 0
    if len(blocks) > 1:
        patch_w = blocks[1]["width"]
        patch_h = blocks[1]["height"]
        if patch_w % (VISION_PATCH * 4) or patch_h % (VISION_PATCH * 4):
            raise SystemExit("slice dimensions must divide patch_size * 4")
        patch_tokens = patch_w * patch_h // (VISION_PATCH * VISION_PATCH * TOKEN_DIVISOR)
    if source["width"] % (VISION_PATCH * 4) or source["height"] % (VISION_PATCH * 4):
        raise SystemExit("source dimensions must divide patch_size * 4")
    source_tokens = (
        source["width"] * source["height"] // (VISION_PATCH * VISION_PATCH * TOKEN_DIVISOR)
    )
    return {
        "max_slice_nums": max_slice_nums,
        "grid": out_grid,
        "source_tokens": source_tokens,
        "patch_tokens": patch_tokens,
        "blocks": blocks,
    }


def load_local_minicpmo():
    """Load the local MiniCPM-o classes with importlib.

    The reference venv lacks Pillow, which only `processing_minicpmo.py` needs
    at import time for annotations and its image processor registration. A
    minimal PIL stub plus a no-op `AutoImageProcessor.register` lets the real
    `MiniCPMWhisperEncoder`, `MultiModalProjector` and `mrope_canvas` modules
    load without executing any Pillow-backed image path.
    """
    if not LOCAL_MINICPM_DIR.is_dir():
        raise SystemExit(f"missing local MiniCPM-o checkpoint sources: {LOCAL_MINICPM_DIR}")
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        LlamaConfig,
        LlamaModel,
        PreTrainedModel,
        Qwen3_5PreTrainedModel,
        TextIteratorStreamer,
    )
    from transformers.activations import ACT2FN
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
    from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import (
        MiniCPMV4_7Config,
        MiniCPMV4_7VisionConfig,
    )
    from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import (
        MiniCPMV4_7Merger,
        MiniCPMV4_7VisionModel,
    )
    from transformers.models.whisper.configuration_whisper import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    from transformers.vision_utils import (
        get_vision_nearest_position_ids,
        get_vision_window_index,
    )

    if importlib.util.find_spec("PIL") is None:
        tr = sys.modules["transformers"]

        class _AutoImageProcessor:
            @classmethod
            def register(cls, *args, **kwargs):
                return None

        tr.AutoImageProcessor = _AutoImageProcessor
        pil = types.ModuleType("PIL")
        pil.__path__ = []
        pil_image = types.ModuleType("PIL.Image")
        pil_image.Image = type("Image", (), {})
        pil_image.Resampling = types.SimpleNamespace(
            NEAREST=0, BOX=1, BILINEAR=2, HAMMING=3, BICUBIC=4, LANCZOS=5
        )
        pil.Image = pil_image
        pil.ImageOps = types.ModuleType("PIL.ImageOps")
        sys.modules["PIL"] = pil
        sys.modules["PIL.Image"] = pil_image
        sys.modules["PIL.ImageOps"] = pil.ImageOps

    root = LOCAL_MINICPM_DIR
    package_name = "minicpmo_pkg"
    if package_name not in sys.modules:
        pkg = types.ModuleType(package_name)
        pkg.__path__ = [str(root)]
        sys.modules[package_name] = pkg
    order = [
        ("mrope_canvas", "mrope_canvas.py"),
        ("processing_minicpmo", "processing_minicpmo.py"),
        ("configuration_minicpmo", "configuration_minicpmo.py"),
        ("utils", "utils.py"),
        ("modeling_minicpmo", "modeling_minicpmo.py"),
    ]
    for mod_name, filename in order:
        full = f"{package_name}.{mod_name}"
        if full in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(full, root / filename)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load {full} from {root / filename}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    return {
        "modeling": sys.modules[f"{package_name}.modeling_minicpmo"],
        "canvas": sys.modules[f"{package_name}.mrope_canvas"],
        "processing": sys.modules[f"{package_name}.processing_minicpmo"],
        "vision_config_cls": MiniCPMV4_7VisionConfig,
        "vision_model_cls": MiniCPMV4_7VisionModel,
        "vision_merger_config_cls": MiniCPMV4_7Config,
        "vision_merger_cls": MiniCPMV4_7Merger,
        "whisper_config_cls": WhisperConfig,
        "get_vision_nearest_position_ids": get_vision_nearest_position_ids,
        "get_vision_window_index": get_vision_window_index,
    }


def vision_config_dict() -> dict:
    return {
        "model_type": "minicpmv4_7_vision",
        "hidden_size": VISION_HIDDEN,
        "intermediate_size": VISION_INTERMEDIATE,
        "num_hidden_layers": VISION_LAYERS,
        "num_attention_heads": VISION_HEADS,
        "num_channels": 3,
        "patch_size": VISION_PATCH,
        "image_size": VISION_IMAGE_SIZE,
        "layer_norm_eps": VISION_NORM_EPS,
        "hidden_act": "gelu_pytorch_tanh",
        "attention_dropout": 0.0,
        "insert_layer_id": VISION_INSERT_LAYER,
        "window_kernel_size": list(VISION_WINDOW),
    }


def audio_config_dict() -> dict:
    return {
        "model_type": "whisper",
        "architectures": ["MiniCPMWhisperEncoder"],
        "d_model": AUDIO_D_MODEL,
        "encoder_attention_heads": AUDIO_HEADS,
        "encoder_ffn_dim": AUDIO_FFN,
        "encoder_layers": AUDIO_LAYERS,
        "num_hidden_layers": AUDIO_LAYERS,
        "encoder_layerdrop": 0.0,
        "max_source_positions": AUDIO_MAX_POSITIONS,
        "num_mel_bins": AUDIO_MEL_BINS,
        "activation_function": "gelu",
        "scale_embedding": False,
        "use_cache": True,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "init_std": 0.02,
        "pad_token_id": 50257,
        "vocab_size": 51865,
        "is_encoder_decoder": False,
    }


def slice_config_dict() -> dict:
    return {
        "model_type": "minicpmv",
        "patch_size": VISION_PATCH,
        "max_slice_nums": MAX_SLICE_NUMS,
        "scale_resolution": SCALE_RESOLUTION,
    }


def image_processor_config(flat: bool = False) -> dict:
    cfg = {
        "image_processor_type": "MiniCPMVImageProcessor",
        "processor_class": "MiniCPMOProcessor",
        "max_slice_nums": MAX_SLICE_NUMS,
        "scale_resolution": SCALE_RESOLUTION,
        "patch_size": VISION_PATCH,
        "use_image_id": True,
        "image_feature_size": IMAGE_FEATURE_SIZE,
        "im_start": "<image>",
        "im_end": "</image>",
        "im_start_token": "<image>",
        "im_end_token": "</image>",
        "slice_start": "<slice>",
        "slice_end": "</slice>",
        "slice_start_token": "<slice>",
        "slice_end_token": "</slice>",
        "unk": "<unk>",
        "unk_token": "<unk>",
        "im_id_start": "<image_id>",
        "im_id_end": "</image_id>",
        "slice_mode": True,
        "downsample_mode": "16x",
        "norm_mean": list(IMAGE_MEAN),
        "norm_std": list(IMAGE_STD),
        "mean": list(IMAGE_MEAN),
        "std": list(IMAGE_STD),
        "version": 5.0 if flat else 4.6,
    }
    if not flat:
        cfg["size_divisor"] = SIZE_DIVISOR
    return cfg


def audio_processor_config(feature_extractor_type: str = "MiniCPMAAudioProcessor") -> dict:
    return {
        "feature_extractor_type": feature_extractor_type,
        "audio_pool_step": AUDIO_POOL_STEP,
        "feature_size": AUDIO_MEL_BINS,
        "sampling_rate": AUDIO_SAMPLE_RATE,
        "n_fft": AUDIO_N_FFT,
        "hop_length": AUDIO_HOP,
        "chunk_length": AUDIO_CHUNK_SECONDS,
        "n_samples": AUDIO_N_SAMPLES,
        "nb_max_frames": AUDIO_N_SAMPLES // AUDIO_HOP,
        "dither": 0.0,
        "padding_value": 0.0,
        "padding_side": "right",
        "return_attention_mask": False,
        "dynamic_log_norm": True,
        "dynamic_range_db": 8.0,
        "log_floor_db": -10.0,
    }


def outer_config_dict() -> dict:
    """Published MiniCPMO-shaped config for the tiny media towers.

    The text decoder fields are minimal placeholders: `media-model` stores the
    vision/audio/resampler towers only, and `hidden_size = 16` is the LLM width
    the resampler projects into.
    """
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "version": "5.5",
        "dtype": "float32",
        "hidden_size": TEXT_HIDDEN,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 128,
        "layer_types": ["full_attention"],
        "full_attention_interval": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        "eos_token_id": 1,
        "tie_word_embeddings": False,
        "slice_config": slice_config_dict(),
        "vision_config": vision_config_dict(),
        "audio_config": audio_config_dict(),
        "insert_layer_id": VISION_INSERT_LAYER,
        "merge_kernel_size": list(MERGE_KERNEL),
        "merger_times": MERGER_TIMES,
        "downsample_mode": "16x",
        "drop_vision_last_layer": False,
        "slice_mode": True,
        "use_image_id": True,
        "image_feature_size": IMAGE_FEATURE_SIZE,
        "mrope_mode": "canvas",
        "audio_pool_step": AUDIO_POOL_STEP,
        "audio_chunk_length": 1.0,
        "stream_input": False,
    }


def perturb_parameters(module, generator, counts: dict, tag: str) -> None:
    """Break flat zero/one initialisations and densify block-diagonal weights."""
    with torch.no_grad():
        for name, param in module.named_parameters():
            noise = torch.randn(param.shape, generator=generator, dtype=torch.float32)
            if name.endswith("position_embedding.weight") or name.endswith(
                "embed_positions.weight"
            ):
                param.add_(0.2 * noise)
                counts[f"{tag}_position"] = counts.get(f"{tag}_position", 0) + 1
            elif name.endswith(".bias"):
                param.add_(0.1 * noise)
                counts[f"{tag}_bias"] = counts.get(f"{tag}_bias", 0) + 1
            elif "norm" in name and name.endswith(".weight"):
                param.mul_(1.0 + 0.1 * noise)
                param.add_(0.02 * noise)
                counts[f"{tag}_norm"] = counts.get(f"{tag}_norm", 0) + 1
            else:
                # Additive noise keeps zeros in window-merger block-diagonal init
                # non-zero and lifts the small default weight scale.
                param.add_(0.05 * noise)
                counts[f"{tag}_weight"] = counts.get(f"{tag}_weight", 0) + 1


def build_models(handles: dict):
    torch.manual_seed(SEED)
    vcfg = handles["vision_config_cls"](**vision_config_dict())
    vcfg._attn_implementation = "eager"
    vpm = handles["vision_model_cls"](vcfg).eval()
    merger_cfg = handles["vision_merger_config_cls"](
        text_config={"model_type": "qwen3_5_text", "hidden_size": TEXT_HIDDEN},
        vision_config=vision_config_dict(),
        merge_kernel_size=MERGE_KERNEL,
        merger_times=MERGER_TIMES,
        insert_layer_id=VISION_INSERT_LAYER,
    )
    merger = handles["vision_merger_cls"](merger_cfg).eval()

    wcfg = handles["whisper_config_cls"](**audio_config_dict())
    apm = handles["modeling"].MiniCPMWhisperEncoder(wcfg).eval()
    projector = handles["modeling"].MultiModalProjector(
        in_dim=PROJECTOR_IN, out_dim=PROJECTOR_OUT
    ).eval()

    generator = torch.Generator().manual_seed(PERTURB_SEED)
    counts: dict = {}
    perturb_parameters(vpm, generator, counts, "vision")
    perturb_parameters(merger, generator, counts, "merger")
    perturb_parameters(apm, generator, counts, "audio")
    perturb_parameters(projector, generator, counts, "projector")
    return vpm, merger, apm, projector, counts


def checkpoint_state(vpm, merger, apm, projector) -> dict:
    state = {}
    for key, value in vpm.state_dict().items():
        if key.startswith("vit_merger."):
            state[key] = value
        else:
            state[f"vpm.{key}"] = value
    for key, value in merger.state_dict().items():
        match = re.match(r"^mlp\.0\.(pre_norm|linear_1|linear_2)\.(weight|bias)$", key)
        if not match:
            raise SystemExit(f"unexpected merger tensor name: {key}")
        leaf, kind = match.groups()
        if leaf == "pre_norm":
            state[f"resampler.mlp.0.pre_norm.{kind}"] = value
        elif leaf == "linear_1":
            state[f"resampler.mlp.0.mlp.0.{kind}"] = value
        else:
            state[f"resampler.mlp.0.mlp.2.{kind}"] = value
    for key, value in apm.state_dict().items():
        state[f"apm.{key}"] = value
    for key, value in projector.state_dict().items():
        state[f"audio_projection_layer.{key}"] = value
    return {
        name: value.detach().to(torch.float32).contiguous().cpu()
        for name, value in sorted(state.items())
    }


def normalise_published_checkpoint(state: dict) -> dict:
    """Mirror MiniCPMO.load_state_dict's published-name remapping."""
    remapped = {}
    for key, value in state.items():
        if key.startswith("resampler."):
            suffix = key[len("resampler.") :]
            new_suffix = re.sub(r"(mlp\.\d+)\.mlp\.0", r"\1.linear_1", suffix)
            new_suffix = re.sub(r"(mlp\.\d+)\.mlp\.2", r"\1.linear_2", new_suffix)
            if new_suffix != suffix:
                key = "resampler." + new_suffix
        elif key.startswith(("vit_merger.mlp.", "vit_merger.layer_norm2.")):
            continue
        elif re.match(
            r"^vit_merger\.(self_attn|layer_norm1|pre_norm|linear_1|linear_2)\.", key
        ):
            key = "vpm." + key
        remapped[key] = value
    return remapped


def capture_hook(store: dict, key: str):
    def hook(module, args, output):
        if isinstance(output, tuple):
            output = output[0]
        store[key] = output.detach().clone()

    return hook


def capture_list_hook(store: list):
    def hook(module, args, output):
        store.append(output.detach().clone())

    return hook


def capture_in_out_hooks(inputs: list, outputs: list):
    def hook(module, args, output):
        inputs.append(args[0].detach().clone())
        outputs.append(output.detach().clone())

    return hook


def run_vision_case(vpm, merger, handles: dict, prep: dict) -> dict:
    blocks = prep["blocks"]
    pixel_tensor = torch.cat(
        [torch.from_numpy(block["pixel_values"]) for block in blocks], dim=-1
    ).unsqueeze(0)
    tgt_sizes = torch.tensor([block["tgt_size"] for block in blocks], dtype=torch.int32)
    capture: dict = {}
    handles_list = [
        vpm.embeddings.register_forward_hook(capture_hook(capture, "embeddings")),
        vpm.vit_merger.register_forward_hook(capture_hook(capture, "vit_merger")),
        vpm.post_layernorm.register_forward_hook(capture_hook(capture, "post_layernorm")),
    ]
    for index, layer in enumerate(vpm.encoder.layers):
        handles_list.append(
            layer.register_forward_hook(capture_hook(capture, f"layer{index}"))
        )

    pre_norm_inputs = []
    pre_norm_outputs = []
    linear1_outputs = []
    linear2_outputs = []
    handles_list.append(
        merger.mlp[0].pre_norm.register_forward_hook(
            capture_in_out_hooks(pre_norm_inputs, pre_norm_outputs)
        )
    )
    handles_list.append(
        merger.mlp[0].linear_1.register_forward_hook(capture_list_hook(linear1_outputs))
    )
    handles_list.append(
        merger.mlp[0].linear_2.register_forward_hook(capture_list_hook(linear2_outputs))
    )

    with torch.no_grad():
        vision_out = vpm(pixel_tensor, target_sizes=tgt_sizes, use_vit_merger=True)
        downsampled_tgt = tgt_sizes // 2
        merged_outputs = merger(vision_out.last_hidden_state, downsampled_tgt)
    for handle in handles_list:
        handle.remove()

    num_blocks = len(blocks)
    if len(pre_norm_inputs) != num_blocks or len(linear2_outputs) != num_blocks:
        raise SystemExit(
            f"merger hook count mismatch: {len(pre_norm_inputs)} keys vs {num_blocks} blocks"
        )
    for got, want in zip(linear2_outputs, merged_outputs):
        if not torch.equal(got, want):
            raise SystemExit("merger linear_2 hook differs from returned rows")

    pos_ids = handles["get_vision_nearest_position_ids"](
        tgt_sizes, VISION_IMAGE_SIZE // VISION_PATCH
    )
    full_cu = [0]
    down_cu = [0]
    for h, w in tgt_sizes.tolist():
        full_cu.append(full_cu[-1] + h * w)
        down_cu.append(down_cu[-1] + (h // 2) * (w // 2))
    grid_thw = F.pad(tgt_sizes, (1, 0), value=1)
    window_index, window_cu = handles["get_vision_window_index"](
        grid_thw, spatial_merge_size=1, window_size=VISION_WINDOW[0], patch_size=1
    )
    if [len(merged_outputs[k]) for k in range(num_blocks)] != [
        (h // 2 // 2) * (w // 2 // 2) for h, w in tgt_sizes.tolist()
    ]:
        raise SystemExit("resampler output token counts differ from patch grid")

    return {
        "pixel_tensor": pixel_tensor,
        "tgt_sizes": tgt_sizes,
        "downsampled_tgt_sizes": downsampled_tgt,
        "pos_ids": pos_ids.to(torch.int64),
        "cu_seqlens_full": full_cu,
        "cu_seqlens_downsampled": down_cu,
        "window_index": window_index.to(torch.int64),
        "window_cu_seqlens": window_cu.to(torch.int64),
        "capture": capture,
        "resampler_inputs": pre_norm_inputs,
        "resampler_pre_norm": pre_norm_outputs,
        "resampler_linear1": linear1_outputs,
        "resampler_outputs": merged_outputs,
    }


def run_audio_case(apm, projector, mel_f32: np.ndarray) -> dict:
    pool = torch.nn.AvgPool1d(AUDIO_POOL_STEP, stride=AUDIO_POOL_STEP)
    capture: dict = {}
    handles = [
        apm.conv1.register_forward_hook(capture_hook(capture, "conv1")),
        apm.conv2.register_forward_hook(capture_hook(capture, "conv2")),
    ]
    for index, layer in enumerate(apm.layers):
        handles.append(layer.register_forward_hook(capture_hook(capture, f"layer{index}")))
    mel_tensor = torch.from_numpy(np.ascontiguousarray(mel_f32)).unsqueeze(0)
    with torch.no_grad():
        encoder_out = apm(
            mel_tensor,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        last_hidden = encoder_out.last_hidden_state
        projected = projector(last_hidden)
        pooled = pool(projected.transpose(1, 2)).transpose(1, 2)
    for handle in handles:
        handle.remove()
    if not torch.equal(encoder_out.hidden_states[-1], last_hidden):
        raise SystemExit("audio final layer_norm differs from hidden_states[-1]")
    # conv2 has stride 2: T = ceil(N / 2), then AvgPool1d(5, stride=5).
    cnn_frames = (int(mel_f32.shape[1]) - 1) // 2 + 1
    expected_tokens = (cnn_frames - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1
    if pooled.shape[1] != expected_tokens:
        raise SystemExit(f"pooled token count {pooled.shape[1]} != {expected_tokens}")
    return {
        "conv1": capture["conv1"][0],
        "conv2": capture["conv2"][0],
        "embed_positions_added": encoder_out.hidden_states[0][0],
        "layers": [capture[f"layer{i}"][0] for i in range(len(apm.layers))],
        "final_layer_norm": last_hidden[0],
        "projected": projected[0],
        "pooled": pooled[0],
    }


def audio_mel_reference(processing, waveform_f32: np.ndarray):
    processor = processing.MiniCPMAAudioProcessor(
        feature_size=AUDIO_MEL_BINS,
        sampling_rate=AUDIO_SAMPLE_RATE,
        hop_length=AUDIO_HOP,
        chunk_length=AUDIO_CHUNK_SECONDS,
        n_fft=AUDIO_N_FFT,
        padding_value=0.0,
        dither=0.0,
        return_attention_mask=True,
        dynamic_log_norm=True,
        dynamic_range_db=8.0,
        log_floor_db=-10.0,
    )
    features = processor(
        waveform_f32,
        sampling_rate=AUDIO_SAMPLE_RATE,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="np",
    )
    full_mel = np.asarray(features["input_features"], dtype=np.float32)
    attention_mask = np.asarray(features["attention_mask"])
    expected_frames = math.ceil(len(waveform_f32) / AUDIO_HOP)
    if full_mel.shape[:2] != (1, AUDIO_MEL_BINS) or full_mel.shape[2] != AUDIO_N_SAMPLES // AUDIO_HOP:
        raise SystemExit(f"unexpected full mel shape {full_mel.shape}")
    if int(attention_mask.sum()) != expected_frames:
        raise SystemExit(
            f"feature mask length {int(attention_mask.sum())} != ceil(L/hop) {expected_frames}"
        )
    mel = full_mel[0, :, :expected_frames]
    return mel, full_mel


def load_tokenizer_ids():
    from tokenizers import Tokenizer

    tokenizer_path = LOCAL_MINICPM_DIR / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit(f"missing tokenizer.json at {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = {}
    for token, expected in EXPECTED_SPECIAL_IDS.items():
        got = tokenizer.token_to_id(token)
        if got != expected:
            raise SystemExit(f"token {token!r} id {got} != expected {expected}")
        ids[token] = got
    newline_ids = tokenizer.encode("\n", add_special_tokens=False).ids
    if not newline_ids or newline_ids[0] != EXPECTED_NEWLINE_ID:
        raise SystemExit(f"unexpected newline token ids {newline_ids}")
    return tokenizer, ids, newline_ids[0]


def placeholder_token_ids(ids: dict, tokenizer, prep: dict, image_idx: int = 0) -> list[int]:
    digits = tokenizer.encode(str(image_idx), add_special_tokens=False).ids
    tokens = (
        [ids["<image_id>"]]
        + digits
        + [ids["</image_id>"], ids["<image>"]]
        + [ids["<unk>"]] * prep["source_tokens"]
        + [ids["</image>"]]
    )
    if prep["grid"] != [0, 0]:
        cols, rows = prep["grid"]
        for row in range(rows):
            for _ in range(cols):
                tokens += [ids["<slice>"]] + [ids["<unk>"]] * prep["patch_tokens"] + [
                    ids["</slice>"]
                ]
            if row + 1 < rows:
                tokens.append(EXPECTED_NEWLINE_ID)
    return tokens


def build_canvas_case(
    canvas_mod,
    tokenizer,
    ids: dict,
    newline_id: int,
    image_specs: list[dict] | None,
    text_only: list[int] | None = None,
) -> dict:
    special_ids = {
        "im_start_id": ids["<image>"],
        "im_end_id": ids["</image>"],
        "slice_start_id": ids["<slice>"],
        "slice_end_id": ids["</slice>"],
        "newline_id": newline_id,
    }
    prefix = [ids["<|im_start|>"]] + tokenizer.encode("user", add_special_tokens=False).ids + [newline_id]
    suffix = [ids["<|im_end|>"]] + tokenizer.encode("assistant", add_special_tokens=False).ids
    if text_only is not None:
        tokens = list(text_only)
        bounds = []
        targets = []
    else:
        tokens = list(prefix)
        bounds = []
        targets = []
        for index, spec in enumerate(image_specs):
            digits = tokenizer.encode(str(index), add_special_tokens=False).ids
            tokens += [ids["<image_id>"]] + digits + [ids["</image_id>"], ids["<image>"]]
            start = len(tokens)
            tokens += [ids["<unk>"]] * spec["source_tokens"]
            end = len(tokens)
            tokens.append(ids["</image>"])
            bounds.append([start, end])
            targets.append(list(spec["source_target"]))
            grid = spec["grid"]
            if grid is not None:
                cols, rows = grid
                for row in range(rows):
                    for _ in range(cols):
                        tokens.append(ids["<slice>"])
                        start = len(tokens)
                        tokens += [ids["<unk>"]] * spec["patch_tokens"]
                        end = len(tokens)
                        tokens.append(ids["</slice>"])
                        bounds.append([start, end])
                        targets.append(list(spec["patch_target"]))
                    if row + 1 < rows:
                        tokens.append(newline_id)
            if spec.get("separator_ids"):
                tokens += list(spec["separator_ids"])
        tokens += suffix

    input_ids = torch.tensor([tokens], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    bounds_t = torch.tensor(bounds, dtype=torch.long).reshape(-1, 2)
    targets_t = torch.tensor(targets, dtype=torch.long).reshape(-1, 2)
    position_ids, rope_deltas = canvas_mod.compute_canvas_rope_index(
        input_ids, attention_mask, bounds_t, targets_t, special_ids, start_pos=0
    )
    rows = position_ids[:, 0, :].tolist()
    delta = int(rope_deltas[0, 0].item())
    if len(rows) != 3 or any(len(row) != len(tokens) for row in rows):
        raise SystemExit("canvas position_ids shape mismatch")
    return {
        "tokens": tokens,
        "image_bounds": bounds,
        "target_sizes": targets,
        "position_ids": rows,  # [T, H, W] rows over L tokens
        "rope_deltas": [[delta]],
        "rope_delta": delta,
    }


def main() -> None:
    torch.use_deterministic_algorithms(True)
    here = Path(__file__).resolve().parent
    handles = load_local_minicpmo()
    tokenizer, ids, newline_id = load_tokenizer_ids()

    # 1. Deterministic media inputs.
    image_rgb = make_synthetic_image(IMAGE_HEIGHT, IMAGE_WIDTH)
    png_bytes = encode_png_rgb(image_rgb)
    verify_filter0_png(png_bytes, image_rgb)

    pcm = synthetic_waveform_pcm16(WAVEFORM_SAMPLES)
    wav_bytes = encode_wav_pcm16(pcm, AUDIO_SAMPLE_RATE)

    # 2. Image preprocessing for unsliced (max_slice_nums=1) and sliced (=2) cases.
    image_cases = {
        "unsliced": preprocess_image_case(image_rgb, max_slice_nums=1),
        "sliced": preprocess_image_case(image_rgb, max_slice_nums=MAX_SLICE_NUMS),
    }
    for case in image_cases.values():
        case["placeholder_token_ids"] = placeholder_token_ids(ids, tokenizer, case, image_idx=0)

    # 3. Build and perturb tiny models.
    vpm, merger, apm, projector, perturbed_counts = build_models(handles)

    # 4. Vision reference outputs.
    vision_refs = {
        name: run_vision_case(vpm, merger, handles, prep)
        for name, prep in image_cases.items()
    }

    # 5. Audio mel and tower reference outputs.
    waveform_f32 = pcm.astype(np.float32) / np.float32(32768.0)
    mel_f32, mel_full_f32 = audio_mel_reference(handles["processing"], waveform_f32)
    mel_frames = int(mel_f32.shape[1])
    cnn_frames = (mel_frames - 1) // 2 + 1
    audio_tokens = (cnn_frames - AUDIO_POOL_STEP) // AUDIO_POOL_STEP + 1
    audio_ref = run_audio_case(apm, projector, mel_f32)

    # 6. Canvas MRoPE reference cases.
    canvas_cases = {
        "image_unsliced_32x16": build_canvas_case(
            handles["canvas"],
            tokenizer,
            ids,
            newline_id,
            image_specs=[
                {
                    "source_tokens": 2,
                    "patch_tokens": 0,
                    "grid": None,
                    "source_target": [4, 8],
                    "patch_target": [4, 4],
                }
            ],
        ),
        "image_sliced_32x16": build_canvas_case(
            handles["canvas"],
            tokenizer,
            ids,
            newline_id,
            image_specs=[
                {
                    "source_tokens": 2,
                    "patch_tokens": 1,
                    "grid": [2, 1],
                    "source_target": [4, 8],
                    "patch_target": [4, 4],
                }
            ],
        ),
        "image_sliced_portrait_16x32": build_canvas_case(
            handles["canvas"],
            tokenizer,
            ids,
            newline_id,
            image_specs=[
                {
                    "source_tokens": 2,
                    "patch_tokens": 1,
                    "grid": [1, 2],
                    "source_target": [8, 4],
                    "patch_target": [4, 4],
                }
            ],
        ),
        "two_images_text_separated": build_canvas_case(
            handles["canvas"],
            tokenizer,
            ids,
            newline_id,
            image_specs=[
                {
                    "source_tokens": 2,
                    "patch_tokens": 0,
                    "grid": None,
                    "source_target": [4, 8],
                    "patch_target": [4, 4],
                    "separator_ids": tokenizer.encode("user", add_special_tokens=False).ids,
                },
                {
                    "source_tokens": 2,
                    "patch_tokens": 0,
                    "grid": None,
                    "source_target": [4, 8],
                    "patch_target": [4, 4],
                },
            ],
        ),
        "pure_text": build_canvas_case(
            handles["canvas"],
            tokenizer,
            ids,
            newline_id,
            image_specs=None,
            text_only=[ids["<|im_start|>"]]
            + tokenizer.encode("user", add_special_tokens=False).ids
            + [newline_id]
            + tokenizer.encode(" hello", add_special_tokens=False).ids
            + [ids["<|im_end|>"]],
        ),
    }

    # 7. Checkpoint naming, config and reload validation.
    state = checkpoint_state(vpm, merger, apm, projector)
    tensor_shapes = {name: list(tensor.shape) for name, tensor in state.items()}

    media_dir = here / "media-model"
    media_dir.mkdir(parents=True, exist_ok=True)
    (media_dir / "config.json").write_text(
        json.dumps(outer_config_dict(), indent=2) + "\n"
    )
    preprocessor = image_processor_config(flat=True)
    preprocessor.update(audio_processor_config())
    (media_dir / "preprocessor_config.json").write_text(
        json.dumps(preprocessor, indent=2) + "\n"
    )
    processor = {
        "processor_class": "MiniCPMOProcessor",
        "image_processor": image_processor_config(flat=False),
        "audio_processor": audio_processor_config(),
    }
    (media_dir / "processor_config.json").write_text(
        json.dumps(processor, indent=2) + "\n"
    )
    safetensors_path = media_dir / "model.safetensors"
    save_file(state, str(safetensors_path))

    # Reload exactly as MiniCPMO.load_state_dict would and check bit equality.
    loaded = load_file(str(safetensors_path))
    if set(loaded) != set(state):
        raise SystemExit("saved tensor keys differ from checkpoint state")
    normalised = normalise_published_checkpoint(loaded)
    vpm_reload = handles["vision_model_cls"](
        handles["vision_config_cls"](**vision_config_dict())
    ).eval()
    vpm_reload.config._attn_implementation = "eager"
    merger_cfg = handles["vision_merger_config_cls"](
        text_config={"model_type": "qwen3_5_text", "hidden_size": TEXT_HIDDEN},
        vision_config=vision_config_dict(),
        merge_kernel_size=MERGE_KERNEL,
        merger_times=MERGER_TIMES,
        insert_layer_id=VISION_INSERT_LAYER,
    )
    merger_reload = handles["vision_merger_cls"](merger_cfg).eval()
    wcfg = handles["whisper_config_cls"](**audio_config_dict())
    apm_reload = handles["modeling"].MiniCPMWhisperEncoder(wcfg).eval()
    projector_reload = handles["modeling"].MultiModalProjector(
        in_dim=PROJECTOR_IN, out_dim=PROJECTOR_OUT
    ).eval()

    vpm_state = {k[len("vpm.") :]: v for k, v in normalised.items() if k.startswith("vpm.")}
    merger_state = {
        k[len("resampler.") :]: v for k, v in normalised.items() if k.startswith("resampler.")
    }
    apm_state = {k[len("apm.") :]: v for k, v in normalised.items() if k.startswith("apm.")}
    projector_state = {
        k[len("audio_projection_layer.") :]: v
        for k, v in normalised.items()
        if k.startswith("audio_projection_layer.")
    }
    consumed = (
        len(vpm_state) + len(merger_state) + len(apm_state) + len(projector_state)
    )
    if consumed != len(normalised):
        leftovers = sorted(set(normalised) - (
            {f"vpm.{k}" for k in vpm_state}
            | {f"resampler.{k}" for k in merger_state}
            | {f"apm.{k}" for k in apm_state}
            | {f"audio_projection_layer.{k}" for k in projector_state}
        ))
        raise SystemExit(f"unmapped checkpoint tensors: {leftovers}")
    for model, model_state, label in (
        (vpm_reload, vpm_state, "vpm"),
        (merger_reload, merger_state, "merger"),
        (apm_reload, apm_state, "apm"),
        (projector_reload, projector_state, "projector"),
    ):
        missing, unexpected = model.load_state_dict(model_state, strict=True)
        if missing or unexpected:
            raise SystemExit(f"{label} reload mismatch: missing={missing} unexpected={unexpected}")

    max_reload_diff = 0.0
    for name, prep in image_cases.items():
        reloaded = run_vision_case(vpm_reload, merger_reload, handles, prep)
        original = vision_refs[name]
        for key in (
            "capture",
            "resampler_inputs",
            "resampler_pre_norm",
            "resampler_linear1",
            "resampler_outputs",
        ):
            if key == "capture":
                for subkey, tensor in original[key].items():
                    diff = float((reloaded[key][subkey] - tensor).abs().max().item())
                    max_reload_diff = max(max_reload_diff, diff)
            else:
                for a, b in zip(reloaded[key], original[key]):
                    diff = float((a - b).abs().max().item())
                    max_reload_diff = max(max_reload_diff, diff)
    reloaded_audio = run_audio_case(apm_reload, projector_reload, mel_f32)
    for key, tensor in audio_ref.items():
        if key == "layers":
            for a, b in zip(reloaded_audio[key], tensor):
                max_reload_diff = max(max_reload_diff, float((a - b).abs().max().item()))
        else:
            max_reload_diff = max(
                max_reload_diff, float((reloaded_audio[key] - tensor).abs().max().item())
            )
    if max_reload_diff != 0.0:
        raise SystemExit(f"reloaded checkpoint differs from reference: {max_reload_diff}")

    # Optional cross-check: production BatchedMiniCPMOMerger agrees with the
    # transformer MiniCPMV4_7Merger used for the stored golden rows.
    batched_merger = handles["modeling"].BatchedMiniCPMOMerger(merger_cfg).eval()
    batched_merger.load_state_dict(merger.state_dict())
    batched_diff = 0.0
    for name, prep in image_cases.items():
        tgt_sizes = vision_refs[name]["tgt_sizes"]
        hidden = vision_refs[name]["capture"]["post_layernorm"][0]
        with torch.no_grad():
            batched_rows = batched_merger(hidden.unsqueeze(0), tgt_sizes // 2)
        for got, want in zip(batched_rows, vision_refs[name]["resampler_outputs"]):
            batched_diff = max(batched_diff, float((got - want).abs().max().item()))

    # 8. Write media inputs.
    (here / "test_image.png").write_bytes(png_bytes)
    wav_path = here / "test_audio.wav"
    wav_path.write_bytes(wav_bytes)
    verify_wav(wav_path, pcm, AUDIO_SAMPLE_RATE)

    # 9. Assemble compact JSON.
    image_json_cases = {}
    for name, prep in image_cases.items():
        blocks_json = []
        for block in prep["blocks"]:
            blocks_json.append(
                {
                    "kind": block["kind"],
                    "row": block["row"],
                    "col": block["col"],
                    "width": block["width"],
                    "height": block["height"],
                    "resized_width": block["resized_width"],
                    "resized_height": block["resized_height"],
                    "tgt_size": block["tgt_size"],
                    "pixel_values_shape": block["pixel_values_shape"],
                    # Raw processor layout [C, patch, L*patch] flattened row-major.
                    "pixel_values": f32_json(block["pixel_values"]),
                    # Patch-major rows [L, C*patch*patch] in raster order.
                    "patch_rows": f32_json(block["patch_rows"]),
                }
            )
        image_json_cases[name] = {
            "max_slice_nums": prep["max_slice_nums"],
            "grid": prep["grid"],
            "source_tokens": prep["source_tokens"],
            "patch_tokens": prep["patch_tokens"],
            "placeholder_token_ids": prep["placeholder_token_ids"],
            "tgt_sizes": [block["tgt_size"] for block in prep["blocks"]],
            "grid_thw": [[1, *block["tgt_size"]] for block in prep["blocks"]],
            "blocks": blocks_json,
        }

    vision_json_cases = {}
    for name, ref in vision_refs.items():
        capture = ref["capture"]
        blocks_json = []
        for index in range(len(ref["resampler_outputs"])):
            blocks_json.append(
                {
                    "input": tensor_f32(ref["resampler_inputs"][index]),
                    "pre_norm": tensor_f32(ref["resampler_pre_norm"][index]),
                    "linear1": tensor_f32(ref["resampler_linear1"][index]),
                }
            )
        prep = image_cases[name]
        combined_patch_rows = np.concatenate(
            [block["patch_rows"] for block in prep["blocks"]], axis=0
        )
        vision_json_cases[name] = {
            "tgt_sizes": ref["tgt_sizes"].tolist(),
            "grid_thw": [[1, h, w] for h, w in ref["tgt_sizes"].tolist()],
            "downsampled_tgt_sizes": ref["downsampled_tgt_sizes"].tolist(),
            # Patch-major rows for the concatenated blocks, the tower input form.
            "patch_rows": f32_json(combined_patch_rows),
            "pos_ids": ref["pos_ids"].tolist(),
            "cu_seqlens_full": ref["cu_seqlens_full"],
            "cu_seqlens_downsampled": ref["cu_seqlens_downsampled"],
            "window_index": ref["window_index"].tolist(),
            "window_cu_seqlens": ref["window_cu_seqlens"].tolist(),
            "block_tokens_full": [h * w for h, w in ref["tgt_sizes"].tolist()],
            "block_tokens_downsampled": [
                (h // 2) * (w // 2) for h, w in ref["tgt_sizes"].tolist()
            ],
            "block_tokens_projected": [
                (h // 2 // 2) * (w // 2 // 2) for h, w in ref["tgt_sizes"].tolist()
            ],
            "outputs": {
                "embeddings": tensor_f32(capture["embeddings"][0]),
                "layers": [
                    tensor_f32(capture[f"layer{i}"][0])
                    for i in range(VISION_LAYERS)
                ],
                "vit_merger": tensor_f32(capture["vit_merger"][0]),
                "post_layernorm": tensor_f32(capture["post_layernorm"][0]),
            },
            "resampler": {
                "outputs": [
                    tensor_f32(row) for row in ref["resampler_outputs"]
                ],
                "blocks": blocks_json,
            },
        }

    audio_placeholder_ids = (
        [ids["<|audio_start|>"]] + [ids["<unk>"]] * audio_tokens + [ids["<|audio_end|>"]]
    )
    result = {
        "format": "minicpmo-media-tiny-v1",
        "seed": SEED,
        "perturb_seed": PERTURB_SEED,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "model": {
            "dir": "media-model",
            "safetensors": "media-model/model.safetensors",
            "config_files": [
                "media-model/config.json",
                "media-model/preprocessor_config.json",
                "media-model/processor_config.json",
            ],
            "dtype": "float32",
            "config": outer_config_dict(),
            "tensors": tensor_shapes,
            "checkpoint_naming": {
                "vision": "vpm.* (embeddings/encoder/post_layernorm) and top-level vit_merger.*",
                "resampler": "resampler.mlp.0.mlp.0.* (linear_1), resampler.mlp.0.mlp.2.* (linear_2), resampler.mlp.0.pre_norm.*",
                "audio": "apm.* and audio_projection_layer.*",
            },
            "projector": {
                "in_dim": PROJECTOR_IN,
                "out_dim": PROJECTOR_OUT,
                "activation": "relu",
            },
        },
        "image": {
            "file": "test_image.png",
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "format": "8-bit RGB PNG",
            "config": {
                "patch_size": VISION_PATCH,
                "scale_resolution": SCALE_RESOLUTION,
                "max_slice_nums": MAX_SLICE_NUMS,
                "size_divisor": SIZE_DIVISOR,
                "token_divisor": TOKEN_DIVISOR,
                "downsample_mode": "16x",
                "version": 4.6,
                "slice_mode": True,
                "use_image_id": True,
                "image_feature_size": IMAGE_FEATURE_SIZE,
                "norm_mean": list(IMAGE_MEAN),
                "norm_std": list(IMAGE_STD),
                "resize_is_identity": True,
            },
            "cases": image_json_cases,
        },
        "vision": {
            "config": vision_config_dict(),
            "cases": vision_json_cases,
        },
        "audio": {
            "file": "test_audio.wav",
            "config": audio_config_dict(),
            "processor_config": {
                **audio_processor_config(),
                "audio_pool_step": AUDIO_POOL_STEP,
            },
            "waveform": {
                "sample_rate": AUDIO_SAMPLE_RATE,
                "bits": 16,
                "channels": 1,
                "encoding": "pcm_s16le",
                "samples": WAVEFORM_SAMPLES,
                "duration_ms": WAVEFORM_SAMPLES * 1000.0 / AUDIO_SAMPLE_RATE,
            },
            "mel": {
                "shape": list(mel_f32.shape),
                "frames": mel_frames,
                "rows": f32_json(mel_f32),
                "formula": "pad/truncate to 480000; centered reflect STFT n_fft=400 hop=160; drop last frame; Slaney 8-bin mel; log10(clamp 1e-10); dynamic max-8.0 clip over full padded spectrogram; (x+4)/4; slice ceil(L/160) frames",
            },
            "cnn_frames": cnn_frames,
            "num_audio_tokens": audio_tokens,
            "placeholder_token_ids": audio_placeholder_ids,
            "tower": {
                "conv1": tensor_f32(audio_ref["conv1"]),
                "conv2": tensor_f32(audio_ref["conv2"]),
                "embed_positions_added": tensor_f32(audio_ref["embed_positions_added"]),
                "layers": [tensor_f32(row) for row in audio_ref["layers"]],
                "final_layer_norm": tensor_f32(audio_ref["final_layer_norm"]),
                "projected": tensor_f32(audio_ref["projected"]),
                "pooled": tensor_f32(audio_ref["pooled"]),
            },
        },
        "canvas": {
            "special_token_ids": {
                "im_start_id": ids["<image>"],
                "im_end_id": ids["</image>"],
                "slice_start_id": ids["<slice>"],
                "slice_end_id": ids["</slice>"],
                "newline_id": newline_id,
            },
            "image_id_tokens": {
                "<image_id>": ids["<image_id>"],
                "</image_id>": ids["</image_id>"],
            },
            "cases": canvas_cases,
        },
        "checks": {
            "reloaded_checkpoint_diff": max_reload_diff,
            "batched_merger_max_diff": batched_diff,
            "perturbed_tensors": perturbed_counts,
            "mel_full_shape": list(mel_full_f32.shape),
            "resize_identity": True,
            "wav_roundtrip": True,
            "png_roundtrip": True,
        },
        "limitations": [
            "float32 weights only; the published checkpoint is BF16/compressed-tensors",
            "Pillow/torchvision absent from the reference venv: both image cases have identity resize and RGB-only PNG so Pillow bicubic and alpha-drop paths are untested",
            "media-model stores vision/audio/resampler towers only; config text fields are shape placeholders and no LLM weights are written",
            "tiny Whisper keeps the published encoder_ffn_dim == 4 * d_model invariant (64 vs 16), so both d_model and encoder_ffn_dim//4 give projector in_dim 16",
            "Whisper mel reference uses the production torch float32 path; an f64 front end cast to f32 can differ by ~1e-7",
            "window merger unused checkpoint tensors (vit_merger.layer_norm2/mlp) and merger_times>1 are not represented",
            "canvas cases are synthetic token sequences; the portrait 16x32 geometry is not backed by test_image.png",
            "local modeling_minicpmo.py is imported via importlib with a minimal PIL/AutoImageProcessor shim; no Pillow-backed image path runs",
        ],
    }

    out_path = here / "media_tiny.json"
    payload = json.dumps(result, separators=(",", ":"))
    if len(payload.encode()) >= 2 * 1024 * 1024:
        raise SystemExit(f"media_tiny.json too large: {len(payload.encode())} bytes")
    out_path.write_text(payload)
    print(
        f"wrote {out_path} ({out_path.stat().st_size} bytes), "
        f"{len(state)} tensors, reload diff {max_reload_diff:.3e}, "
        f"batched merger diff {batched_diff:.3e}",
        file=sys.stderr,
    )
    print(
        f"image {IMAGE_WIDTH}x{IMAGE_HEIGHT}: unsliced tokens {image_cases['unsliced']['source_tokens']}, "
        f"sliced grid {image_cases['sliced']['grid']} tokens "
        f"{image_cases['sliced']['source_tokens']}+{image_cases['sliced']['patch_tokens']} per slice",
        file=sys.stderr,
    )
    print(
        f"audio {WAVEFORM_SAMPLES} samples -> {mel_frames} mel frames -> "
        f"{cnn_frames} CNN rows -> {audio_tokens} pooled rows",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
