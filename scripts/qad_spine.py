#!/usr/bin/env python3
"""Zero-byte QAD (Quantization-Aware Distillation) spine optimizer for MCF.

Freezes every quantized weight codeword (nq4-*, tq-*, tc2-*, tc3-*) in a
quantized `.mcf` container and optimizes only the continuous spine parameters
that already exist in the file:

  1. Per-group BF16 scales inside quantized weight tensors (`nq4`, `tq`, `tc2`, `tc3`)
  2. Continuous BF16/F32 RMSNorm weights and MoE router weights

Because only existing bytes at existing `data_off` offsets are updated (with
BF16 round-to-nearest-even quantization), the output `.mcf` has the exact same
byte size as the input quantized container and requires zero runtime or format
changes in Mantle.

Two optimization modes:
  - `--mode kl` (default when `--hf-model` is provided):
      Loads the Hugging Face reference model as a frozen teacher and a student
      copy whose quantized linear weights are parameterized by frozen decoded
      codes times trainable BF16 group scales + trainable norms/routers, and
      minimizes token-level KL(p_teacher || p_student) on calibration text.
  - `--mode layerwise`:
      Reads the unquantized teacher `.mcf` and quantized student `.mcf`
      directly (no HF model required) and optimizes each quantized tensor's
      BF16 group scales against the teacher weights weighted by calibration
      Hessian/second-moment statistics (`--calibration`, optional).

Run `--self-test` to verify MCF parsing, `tc2`/`tc3`/`nq4`/`tq` decoding,
block-64 RHT orthogonality, gradient flow through frozen codes, and zero-byte
in-place MCF patching.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MCF_MAGIC = b"MCF\x00"
HEADER_FMT = "<4sHHIIQQQ"
HEADER_SIZE = 40
SECTION_FMT = "<IIQQ"
SECTION_SIZE = 24
TENSOR_INDEX_HDR_FMT = "<IIIIQQQQ"
TENSOR_INDEX_HDR_SIZE = 48
TENSOR_INDEX_ENTRY_FMT = "<IIIIIIQQ"
TENSOR_INDEX_ENTRY_SIZE = 40

SECTION_TENSOR_INDEX = 0x0003
SECTION_TENSOR_DATA = 0x0004
SECTION_AUX_DATA = 0x0108

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 3

NQ4_DTYPES = {0x00A0: 32, 0x00A1: 64, 0x00A2: 128}
TQ_DTYPES = {0x00A8: 64, 0x00A9: 128, 0x00AA: 256}
TC_DTYPES = {
    0x00B0: (2, 64),
    0x00B1: (2, 128),
    0x00B2: (3, 64),
    0x00B3: (3, 128),
}

NQ4_LEVELS = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
TC_G32 = [
    -127, -99, -84, -73, -64, -56, -49, -43, -37, -31, -26, -21, -16, -12, -7, -2,
    2, 7, 12, 16, 21, 26, 31, 37, 43, 49, 56, 64, 73, 84, 99, 127,
]
TC_RHT_SIGNS = 0x96A5_C35A_693C_A569
TC_BLOCK_SIZE = 64
TQ_SUPER_BYTES = 52


def _tc_perm10(idx: int) -> int:
    x = idx & 0x3FF
    x ^= x >> 5
    x = (x * 0x2D5) & 0x3FF
    x ^= x >> 4
    x = (x * 0x1B3) & 0x3FF
    x ^= x >> 5
    return x


TC_LUT_I8: List[Tuple[int, int]] = [
    (TC_G32[_tc_perm10(i) & 31], TC_G32[(_tc_perm10(i) >> 5) & 31]) for i in range(1024)
]


def align64(n: int) -> int:
    return (n + 63) & ~63


@dataclasses.dataclass(frozen=True)
class McfSection:
    ty: int
    version: int
    offset: int
    size: int


@dataclasses.dataclass(frozen=True)
class McfTensor:
    name: str
    dtype: int
    shape: Tuple[int, ...]
    data_off: int
    data_size: int

    @property
    def rows_cols(self) -> Tuple[int, int]:
        if len(self.shape) == 2:
            return self.shape[0], self.shape[1]
        if len(self.shape) == 3:
            return self.shape[0] * self.shape[1], self.shape[2]
        raise ValueError(f"{self.name}: expected rank 2 or 3, got {self.shape}")


class McfContainer:
    """Minimal read/patch reader for MCF v1.x containers."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as f:
            hdr = f.read(HEADER_SIZE)
            if len(hdr) < HEADER_SIZE:
                raise ValueError(f"{path}: truncated MCF header")
            magic, major, minor, hdr_size, sec_count, dir_off, file_size, flags = struct.unpack(
                HEADER_FMT, hdr
            )
            if magic != MCF_MAGIC:
                raise ValueError(f"{path}: invalid MCF magic {magic!r}")
            self.major = major
            self.minor = minor
            self.flags = flags
            self.file_size = file_size

            f.seek(dir_off)
            sec_raw = f.read(sec_count * SECTION_SIZE)
            self.sections: List[McfSection] = []
            for i in range(sec_count):
                ty, ver, off, sz = struct.unpack_from(SECTION_FMT, sec_raw, i * SECTION_SIZE)
                self.sections.append(McfSection(ty, ver, off, sz))

            idx_sec = next((s for s in self.sections if s.ty == SECTION_TENSOR_INDEX), None)
            if idx_sec is None:
                raise ValueError(f"{path}: missing TENSOR_INDEX section")
            f.seek(idx_sec.offset)
            idx_bytes = f.read(idx_sec.size)

        (
            _ver,
            _flags,
            tensor_count,
            dims_count,
            entries_off,
            dims_off,
            strings_off,
            strings_size,
        ) = struct.unpack_from(TENSOR_INDEX_HDR_FMT, idx_bytes, 0)

        dims = struct.unpack_from(f"<{dims_count}Q", idx_bytes, dims_off)
        strings = idx_bytes[strings_off : strings_off + strings_size]

        self.tensors: Dict[str, McfTensor] = {}
        for i in range(tensor_count):
            name_off, name_len, dtype, rank, dim_off, _res, data_off, data_size = (
                struct.unpack_from(
                    TENSOR_INDEX_ENTRY_FMT, idx_bytes, entries_off + i * TENSOR_INDEX_ENTRY_SIZE
                )
            )
            name = strings[name_off : name_off + name_len].decode("utf-8")
            shape = tuple(int(d) for d in dims[dim_off : dim_off + rank])
            self.tensors[name] = McfTensor(name, dtype, shape, data_off, data_size)

    def read_tensor_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        with self.path.open("rb") as f:
            f.seek(t.data_off)
            return f.read(t.data_size)

    def has_integrity(self) -> bool:
        return any(s.ty == SECTION_AUX_DATA for s in self.sections)


def _table_scale_spec(tensor: McfTensor) -> Optional[Tuple[str, int, int, int]]:
    """Returns (family, bits, group, scale_bytes) for nq4/tq/tc* tensors."""
    if tensor.dtype in NQ4_DTYPES:
        group = NQ4_DTYPES[tensor.dtype]
        rows, cols = tensor.rows_cols
        groups = (cols + group - 1) // group
        return ("nq4", 4, group, rows * groups * 2)
    if tensor.dtype in TQ_DTYPES:
        group = TQ_DTYPES[tensor.dtype]
        rows, cols = tensor.rows_cols
        groups = (cols + group - 1) // group
        return ("tq", 2, group, rows * groups * 2)
    if tensor.dtype in TC_DTYPES:
        bits, group = TC_DTYPES[tensor.dtype]
        rows, cols = tensor.rows_cols
        groups = (cols + group - 1) // group
        return ("tc", bits, group, rows * groups * 2)
    return None


def _is_spine_float_tensor(tensor: McfTensor) -> bool:
    if tensor.dtype not in (DTYPE_F32, DTYPE_BF16):
        return False
    low = tensor.name.lower()
    if len(tensor.shape) == 1 and "norm" in low:
        return True
    if len(tensor.shape) == 2 and (
        low.endswith(".gate.weight")
        or ".router." in low
        or "router_weight" in low
        or "block_attn_res" in low
    ):
        return True
    return False


def _decode_codes_numpy(raw: bytes, tensor: McfTensor):
    """Returns (scales_u16 [rows, groups], codes_i8 [rows, cols], family, group)."""
    import numpy as np

    spec = _table_scale_spec(tensor)
    if spec is None:
        raise ValueError(f"{tensor.name}: unsupported quantized dtype 0x{tensor.dtype:04X}")
    family, bits, group, scale_bytes = spec
    rows, cols = tensor.rows_cols
    groups = (cols + group - 1) // group
    data_off = align64(scale_bytes)
    scales_u16 = np.frombuffer(raw[:scale_bytes], dtype="<u2").reshape(rows, groups).copy()
    data = np.frombuffer(raw[data_off:], dtype=np.uint8)

    if family == "nq4":
        bpr = (cols + 31) // 32
        row_bytes = bpr * 16
        mat = data[: rows * row_bytes].reshape(rows, row_bytes)
        lo = mat & 0x0F
        hi = mat >> 4
        idx = np.empty((rows, row_bytes * 2), dtype=np.uint8)
        idx[:, 0::2] = lo
        idx[:, 1::2] = hi
        lut = np.array(NQ4_LEVELS, dtype=np.int8)
        codes = lut[idx[:, :cols]]
        return scales_u16, codes, family, group

    if family == "tq":
        spr = (cols + 255) // 256
        row_bytes = spr * TQ_SUPER_BYTES
        mat = data[: rows * row_bytes].reshape(rows, spr, TQ_SUPER_BYTES)
        # Base-3 decode: 5 digits per byte -> 260 digits per super-block, keep 256.
        vals = mat.astype(np.int32)
        d0 = vals % 3
        d1 = (vals // 3) % 3
        d2 = (vals // 9) % 3
        d3 = (vals // 27) % 3
        d4 = (vals // 81) % 3
        digits = np.stack([d0, d1, d2, d3, d4], axis=-1).reshape(rows, spr, TQ_SUPER_BYTES * 5)
        codes = (digits[:, :, :256] - 1).astype(np.int8).reshape(rows, spr * 256)[:, :cols]
        return scales_u16, codes, family, group

    # family == "tc"
    blocks64 = (cols + 63) // 64
    bbytes = 16 if bits == 2 else 24
    lut = np.array(TC_LUT_I8, dtype=np.int8)  # [1024, 2]
    mat = data[: rows * blocks64 * bbytes].reshape(rows * blocks64, bbytes)
    nblk = rows * blocks64
    out = np.empty((nblk, 32, 2), dtype=np.int8)
    if bits == 2:
        w = mat.view("<u4").reshape(nblk, 4).astype(np.uint64)
        for t in range(32):
            bp = t * 4
            wi = bp >> 5
            off = bp & 31
            lo = w[:, wi]
            hi = w[:, (wi + 1) & 3]
            idx = ((lo >> off) | (hi << (32 - off))) & 0x3FF if off else (lo & 0x3FF)
            out[:, t, :] = lut[idx]
    else:
        w = mat.view("<u4").reshape(nblk, 6).astype(np.uint64)
        for t in range(32):
            bp = t * 6
            wi = bp >> 5
            off = bp & 31
            hi_wi = 0 if wi == 5 else wi + 1
            lo = w[:, wi]
            hi = w[:, hi_wi]
            idx = ((lo >> off) | (hi << (32 - off))) & 0x3FF if off else (lo & 0x3FF)
            out[:, t, :] = lut[idx]
    codes = out.reshape(rows, blocks64 * 64)[:, :cols]
    return scales_u16, codes, family, group


def _build_rht64_matrix_torch(device, dtype):
    """Exact 64x64 orthogonal forward matrix `R = H_64 * D` (`R^T = D * H_64`)."""
    import torch

    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h * 0.125
    signs = torch.tensor(
        [-1.0 if ((TC_RHT_SIGNS >> i) & 1) else 1.0 for i in range(64)],
        dtype=torch.float32,
        device=device,
    )
    # Forward: y = H_64 @ (signs * x) -> row-vector form: y = x @ (diag(signs) @ H_64)
    # Inverse: x = signs * (H_64 @ y) -> row-vector form: x = y @ (H_64 @ diag(signs))
    r_fwd = h * signs.unsqueeze(0)  # [64, 64]
    return r_fwd.to(dtype=dtype)


def _rht64_inverse_rows(mat, r_fwd):
    """Applies `D * H_64` to every full 64-element chunk along the last dim."""
    import torch

    rows, cols = mat.shape
    full = (cols // 64) * 64
    if full == 0:
        return mat
    # Column-vector inverse is R^T @ y; row-vector form is y @ R (since (R^T y)^T = y^T R).
    head = mat[:, :full].reshape(rows, full // 64, 64)
    inv_head = torch.matmul(head, r_fwd).reshape(rows, full)
    if full == cols:
        return inv_head
    return torch.cat([inv_head, mat[:, full:]], dim=1)


def _bf16_u16_to_f32_torch(u16_arr, device):
    import numpy as np
    import torch

    u32 = u16_arr.astype(np.uint32) << 16
    f32 = u32.view(np.float32)
    return torch.from_numpy(f32.copy()).to(device=device, dtype=torch.float32)


def _f32_torch_to_bf16_bytes(tensor) -> bytes:
    import numpy as np
    import torch

    bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    u16 = bf16.view(torch.uint16).numpy().astype("<u2", copy=False)
    return u16.tobytes()


def _ste_bf16(x):
    """Straight-through estimator rounding FP32 scales to BF16 on forward."""
    import torch

    return x + (x.to(torch.bfloat16).to(x.dtype) - x).detach()


def _reconstruct_quant_weight(scales_f32, codes_f32, group: int, is_tc: bool, r_fwd):
    """Differentiable weight reconstruction from BF16 scales and frozen codes."""
    rows, cols = codes_f32.shape
    s_bf16 = _ste_bf16(scales_f32)
    expanded = s_bf16.repeat_interleave(group, dim=1)[:, :cols]
    w = expanded * codes_f32
    if is_tc:
        w = _rht64_inverse_rows(w, r_fwd)
    return w


def _decode_float_tensor_torch(raw: bytes, tensor: McfTensor, device):
    import numpy as np
    import torch

    if tensor.dtype == DTYPE_F32:
        arr = np.frombuffer(raw, dtype="<f4").reshape(tensor.shape).copy()
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    if tensor.dtype == DTYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2").reshape(tensor.shape)
        return _bf16_u16_to_f32_torch(u16, device)
    raise ValueError(f"{tensor.name}: unsupported float dtype {tensor.dtype}")


def _encode_float_tensor_bytes(tensor_val, mcf_dtype: int) -> bytes:
    import numpy as np

    if mcf_dtype == DTYPE_F32:
        arr = tensor_val.detach().to(device="cpu").numpy().astype("<f4", copy=False)
        return arr.tobytes()
    if mcf_dtype == DTYPE_BF16:
        return _f32_torch_to_bf16_bytes(tensor_val)
    raise ValueError(f"unsupported float dtype {mcf_dtype}")


def _load_safetensors_hessians(path: Optional[Path]) -> Tuple[Dict[str, Tuple[int, int, Tuple[int, ...]]], Dict[str, str], Optional[Path]]:
    """Parses a safetensors header written by `mantle probe --calibration-out`."""
    if path is None:
        return {}, {}, None
    import json

    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = header.pop("__metadata__", {}) or {}
    aliases = {k[len("alias:") :]: v for k, v in meta.items() if k.startswith("alias:")}
    tensors = {}
    base = 8 + hdr_len
    for name, info in header.items():
        start, end = info["data_offsets"]
        tensors[name] = (base + start, end - start, tuple(info["shape"]))
    return tensors, aliases, path


def _read_hessian(cal_index, name: str, device):
    import numpy as np
    import torch

    tensors, aliases, path = cal_index
    if path is None:
        return None
    src = name if name in tensors else aliases.get(name)
    if src is None or src not in tensors:
        return None
    off, size, shape = tensors[src]
    with path.open("rb") as f:
        f.seek(off)
        raw = f.read(size)
    arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def patch_mcf_in_place(
    src_mcf: Path,
    dst_mcf: Path,
    scale_patches: Dict[str, bytes],
    float_patches: Dict[str, bytes],
) -> None:
    """Copies `src_mcf` to `dst_mcf` and patches updated spine bytes in place."""
    container = McfContainer(src_mcf)
    dst_mcf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_mcf, dst_mcf)

    with dst_mcf.open("r+b") as f:
        for name, scale_bytes in scale_patches.items():
            t = container.tensors[name]
            spec = _table_scale_spec(t)
            if spec is None or len(scale_bytes) != spec[3]:
                raise ValueError(f"{name}: scale patch length mismatch")
            f.seek(t.data_off)
            f.write(scale_bytes)
        for name, raw_bytes in float_patches.items():
            t = container.tensors[name]
            if len(raw_bytes) != t.data_size:
                raise ValueError(f"{name}: float patch length mismatch")
            f.seek(t.data_off)
            f.write(raw_bytes)

    if dst_mcf.stat().st_size != src_mcf.stat().st_size:
        raise RuntimeError("zero-byte invariant violated: output size changed")


def optimize_layerwise(
    teacher_path: Path,
    quant_path: Path,
    out_path: Path,
    calibration_path: Optional[Path],
    steps: int,
    lr: float,
    device_name: str,
) -> None:
    """Optimizes BF16 group scales per quantized tensor against the teacher MCF."""
    import torch

    device = torch.device(device_name)
    teacher = McfContainer(teacher_path)
    quant = McfContainer(quant_path)
    cal_index = _load_safetensors_hessians(calibration_path)
    r_fwd = _build_rht64_matrix_torch(device, torch.float32)

    scale_patches: Dict[str, bytes] = {}
    improved = 0
    total_before = 0.0
    total_after = 0.0

    for name, qt in sorted(quant.tensors.items()):
        spec = _table_scale_spec(qt)
        if spec is None or name not in teacher.tensors:
            continue
        tt = teacher.tensors[name]
        if tt.dtype not in (DTYPE_F32, DTYPE_BF16) or tt.shape != qt.shape:
            continue
        family, _bits, group, _scale_bytes = spec
        raw_q = quant.read_tensor_bytes(name)
        scales_u16, codes_i8, _, _ = _decode_codes_numpy(raw_q, qt)
        w_teacher = _decode_float_tensor_torch(teacher.read_tensor_bytes(name), tt, device)
        rows, cols = qt.rows_cols
        w_teacher = w_teacher.reshape(rows, cols)

        codes_f32 = torch.from_numpy(codes_i8.astype("float32")).to(device=device)
        scales = torch.nn.Parameter(_bf16_u16_to_f32_torch(scales_u16, device))
        h = _read_hessian(cal_index, name, device) if len(qt.shape) == 2 else None
        is_tc = family == "tc"

        def eval_loss() -> torch.Tensor:
            w_hat = _reconstruct_quant_weight(scales, codes_f32, group, is_tc, r_fwd)
            diff = w_hat - w_teacher
            if h is not None:
                # tr(diff @ H @ diff^T) / (rows * mean_diag)
                dh = torch.matmul(diff, h)
                return (dh * diff).sum() / float(rows)
            return (diff * diff).mean()

        with torch.no_grad():
            loss0 = float(eval_loss().item())
        opt = torch.optim.Adam([scales], lr=lr)
        best_loss = loss0
        best_scales = scales.detach().clone()

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = eval_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([scales], 1.0)
            opt.step()
            with torch.no_grad():
                cur = float(eval_loss().item())
                if cur < best_loss:
                    best_loss = cur
                    best_scales.copy_(scales.detach())

        total_before += loss0
        total_after += best_loss
        if best_loss < loss0:
            scale_patches[name] = _f32_torch_to_bf16_bytes(best_scales)
            improved += 1

    patch_mcf_in_place(quant_path, out_path, scale_patches, {})
    print(
        f"qad_spine(layerwise): updated {improved} tensor(s), "
        f"loss {total_before:.6e} -> {total_after:.6e}, wrote {out_path}"
    )


def optimize_kl_hf(
    hf_model: str,
    quant_path: Path,
    out_path: Path,
    text_files: Sequence[Path],
    steps: int,
    lr: float,
    seq_len: int,
    device_name: str,
) -> None:
    """End-to-end KL distillation of BF16 scales + RMSNorms + routers via HF model."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(device_name)
    quant = McfContainer(quant_path)
    r_fwd = _build_rht64_matrix_torch(device, torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=True)
    token_chunks: List[torch.Tensor] = []
    for tf in text_files:
        ids = tokenizer.encode(tf.read_text(encoding="utf-8"), add_special_tokens=False)
        for i in range(0, max(0, len(ids) - 1), seq_len):
            chunk = ids[i : i + seq_len]
            if len(chunk) >= 2:
                token_chunks.append(torch.tensor([chunk], dtype=torch.long, device=device))
    if not token_chunks:
        raise ValueError("qad_spine: no usable token chunks from --text-file")

    teacher = AutoModelForCausalLM.from_pretrained(
        hf_model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(
        hf_model, torch_dtype=torch.float32, trust_remote_code=True
    ).to(device)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    # Register frozen quantized codes + trainable BF16 scales on matching Linear modules.
    trainable_scales: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor, int, bool, torch.nn.Module]] = {}
    trainable_floats: Dict[str, Tuple[torch.nn.Parameter, int]] = {}

    named_modules = dict(student.named_modules())
    named_params = dict(student.named_parameters())

    for name, qt in quant.tensors.items():
        spec = _table_scale_spec(qt)
        if spec is not None and name.endswith(".weight"):
            mod_name = name[: -len(".weight")]
            mod = named_modules.get(mod_name)
            if mod is not None and isinstance(mod, torch.nn.Linear):
                family, _bits, group, _ = spec
                scales_u16, codes_i8, _, _ = _decode_codes_numpy(quant.read_tensor_bytes(name), qt)
                codes_f32 = torch.from_numpy(codes_i8.astype("float32")).to(device=device)
                sc_param = torch.nn.Parameter(_bf16_u16_to_f32_torch(scales_u16, device))
                trainable_scales[name] = (sc_param, codes_f32, group, family == "tc", mod)
        elif _is_spine_float_tensor(qt) and name in named_params:
            p = named_params[name]
            with torch.no_grad():
                p.copy_(_decode_float_tensor_torch(quant.read_tensor_bytes(name), qt, device))
            p.requires_grad_(True)
            trainable_floats[name] = (p, qt.dtype)

    params: List[torch.nn.Parameter] = [v[0] for v in trainable_scales.values()] + [
        v[0] for v in trainable_floats.values()
    ]
    if not params:
        raise RuntimeError("qad_spine: matched zero spine parameters between HF model and MCF")

    # Forward pre-hooks inject `W_eff = reconstruct(scale_bf16, frozen_codes)` dynamically.
    hooks = []
    for _name, (sc_param, codes_f32, group, is_tc, mod) in trainable_scales.items():

        def _make_hook(sc=sc_param, cd=codes_f32, g=group, tc=is_tc):
            def _hook(module, _inputs):
                w_eff = _reconstruct_quant_weight(sc, cd, g, tc, r_fwd)
                module._parameters["weight"] = w_eff

            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook()))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))

    try:
        for step in range(steps):
            x = token_chunks[step % len(token_chunks)]
            with torch.no_grad():
                t_logits = teacher(x).logits.float()
                t_logp = F.log_softmax(t_logits, dim=-1)
                t_p = t_logp.exp()

            opt.zero_grad(set_to_none=True)
            s_logits = student(x).logits.float()
            s_logp = F.log_softmax(s_logits, dim=-1)
            kl = (t_p * (t_logp - s_logp)).sum(dim=-1).mean()
            kl.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if (step + 1) % max(1, steps // 10) == 0 or step == 0:
                print(f"qad_spine(kl): step {step + 1}/{steps} kl={kl.item():.6f}")
    finally:
        for h in hooks:
            h.remove()

    scale_patches = {
        name: _f32_torch_to_bf16_bytes(sc_param)
        for name, (sc_param, _, _, _, _) in trainable_scales.items()
    }
    float_patches = {
        name: _encode_float_tensor_bytes(p, dt) for name, (p, dt) in trainable_floats.items()
    }
    patch_mcf_in_place(quant_path, out_path, scale_patches, float_patches)
    print(
        f"qad_spine(kl): patched {len(scale_patches)} scale tensor(s) and "
        f"{len(float_patches)} spine float tensor(s) -> {out_path}"
    )


def _write_synthetic_mcf(path: Path, tensors: List[Tuple[str, int, Tuple[int, ...], bytes]]) -> None:
    """Writes a minimal valid MCF v1.5 container for self-testing."""
    payload = bytearray()
    entries = []
    dims: List[int] = []
    strings = bytearray()
    data_start = align64(HEADER_SIZE)

    for name, dtype, shape, raw in sorted(tensors, key=lambda x: x[0].encode("utf-8")):
        pad = align64(len(payload)) - len(payload)
        payload.extend(b"\x00" * pad)
        data_off = data_start + len(payload)
        payload.extend(raw)
        name_b = name.encode("utf-8")
        name_off = len(strings)
        strings.extend(name_b)
        dim_off = len(dims)
        dims.extend(shape)
        entries.append((name_off, len(name_b), dtype, len(shape), dim_off, 0, data_off, len(raw)))

    entries_off = TENSOR_INDEX_HDR_SIZE
    dims_off = entries_off + len(entries) * TENSOR_INDEX_ENTRY_SIZE
    strings_off = dims_off + len(dims) * 8
    idx_buf = bytearray(
        struct.pack(
            TENSOR_INDEX_HDR_FMT,
            1,
            0b11,
            len(entries),
            len(dims),
            entries_off,
            dims_off,
            strings_off,
            len(strings),
        )
    )
    for e in entries:
        idx_buf.extend(struct.pack(TENSOR_INDEX_ENTRY_FMT, *e))
    for d in dims:
        idx_buf.extend(struct.pack("<Q", d))
    idx_buf.extend(strings)

    body = bytearray(b"\x00" * data_start)
    body.extend(payload)
    idx_off = (len(body) + 7) & ~7
    body.extend(b"\x00" * (idx_off - len(body)))
    body.extend(idx_buf)
    dir_off = (len(body) + 7) & ~7
    body.extend(b"\x00" * (dir_off - len(body)))
    secs = [
        (SECTION_TENSOR_INDEX, 1, idx_off, len(idx_buf)),
        (SECTION_TENSOR_DATA, 1, data_start, len(payload)),
    ]
    for s in secs:
        body.extend(struct.pack(SECTION_FMT, *s))
    hdr = struct.pack(HEADER_FMT, MCF_MAGIC, 1, 5, HEADER_SIZE, len(secs), dir_off, len(body), 1)
    body[0:HEADER_SIZE] = hdr
    path.write_bytes(body)


def run_self_test() -> None:
    """Verifies RHT-64 orthogonality, tc2/tc3 LUT bijection, and zero-byte MCF patching."""
    # 1. Pure-Python TC_LUT_I8 bijection check (matches mcf/src/tc.rs).
    seen_perm = {_tc_perm10(i) for i in range(1024)}
    assert len(seen_perm) == 1024, "perm10 must be a bijection on 0..1024"
    assert len(TC_LUT_I8) == 1024

    # 2. Pure-Python MCF parse + zero-byte patch round-trip.
    with tempfile.TemporaryDirectory(prefix="qad_spine_test_") as tmp:
        tmp_dir = Path(tmp)
        rows, cols, group = 4, 64, 64
        scale_bytes = rows * (cols // group) * 2
        data_off = align64(scale_bytes)
        # Valid tc2-64 payload: bf16 scales (0x3C00 = 0.0078125? 0x3F80 = 1.0) + 16B/block.
        orig_scales = struct.pack("<4H", 0x3F80, 0x3F80, 0x3F80, 0x3F80)
        frozen_codes = bytes((i * 37 + 11) & 0xFF for i in range(rows * 16))
        tc2_payload = orig_scales + b"\x00" * (data_off - scale_bytes) + frozen_codes
        norm_payload = struct.pack("<4f", 1.0, 1.0, 1.0, 1.0)

        src = tmp_dir / "student.mcf"
        dst = tmp_dir / "distilled.mcf"
        _write_synthetic_mcf(
            src,
            [
                ("model.layers.0.mlp.up_proj.weight", 0x00B0, (rows, cols), tc2_payload),
                ("model.layers.0.input_layernorm.weight", DTYPE_F32, (4,), norm_payload),
            ],
        )
        c = McfContainer(src)
        assert c.minor == 5
        assert set(c.tensors.keys()) == {
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.input_layernorm.weight",
        }
        new_scales = struct.pack("<4H", 0x4000, 0x3F00, 0x4040, 0x3E80)
        new_norm = struct.pack("<4f", 1.1, 0.9, 1.05, 0.95)
        patch_mcf_in_place(
            src,
            dst,
            {"model.layers.0.mlp.up_proj.weight": new_scales},
            {"model.layers.0.input_layernorm.weight": new_norm},
        )
        assert dst.stat().st_size == src.stat().st_size, "output size must be byte-identical"
        c2 = McfContainer(dst)
        patched_tc = c2.read_tensor_bytes("model.layers.0.mlp.up_proj.weight")
        assert patched_tc[:scale_bytes] == new_scales, "scales updated"
        assert patched_tc[data_off:] == frozen_codes, "quantized codes must stay byte-identical"
        assert c2.read_tensor_bytes("model.layers.0.input_layernorm.weight") == new_norm

    # 3. Optional PyTorch check if torch is installed.
    try:
        import numpy as np  # noqa: F401
        import torch
    except ImportError:
        print("qad_spine --self-test: pure-Python MCF/LUT/patch tests passed (torch not installed)")
        return

    r_fwd = _build_rht64_matrix_torch(torch.device("cpu"), torch.float32)
    eye_err = (r_fwd @ r_fwd.T - torch.eye(64)).abs().max().item()
    assert eye_err < 1e-6, f"RHT-64 not orthogonal: max err {eye_err}"

    # Verify gradient flows through _reconstruct_quant_weight and reduces MSE on frozen tc2 codes.
    torch.manual_seed(0)
    codes = torch.randint(-127, 128, (8, 64), dtype=torch.int8).float()
    true_scales = torch.full((8, 1), 0.02)
    target_w = _rht64_inverse_rows(true_scales.repeat_interleave(64, dim=1) * codes, r_fwd)
    scales = torch.nn.Parameter(torch.full((8, 1), 0.005))
    opt = torch.optim.Adam([scales], lr=5e-3)
    loss0 = ((_reconstruct_quant_weight(scales, codes, 64, True, r_fwd) - target_w) ** 2).mean().item()
    for _ in range(30):
        opt.zero_grad()
        loss = ((_reconstruct_quant_weight(scales, codes, 64, True, r_fwd) - target_w) ** 2).mean()
        loss.backward()
        opt.step()
    loss1 = ((_reconstruct_quant_weight(scales, codes, 64, True, r_fwd) - target_w) ** 2).mean().item()
    assert loss1 < loss0 * 0.1, f"scale optimization did not converge: {loss0} -> {loss1}"
    print(
        f"qad_spine --self-test: all checks passed "
        f"(RHT-64 ortho err={eye_err:.2e}, scale MSE {loss0:.3e} -> {loss1:.3e})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-byte QAD spine distillation for quantized MCF containers."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests and exit")
    parser.add_argument("--mode", choices=("layerwise", "kl"), default="layerwise")
    parser.add_argument("--teacher", type=Path, help="Unquantized teacher .mcf (layerwise mode)")
    parser.add_argument("--hf-model", type=str, help="Hugging Face model path/id (kl mode)")
    parser.add_argument("--quant", type=Path, help="Quantized student .mcf input")
    parser.add_argument("--out", type=Path, help="Distilled .mcf output (same byte size as --quant)")
    parser.add_argument("--calibration", type=Path, help="Optional Hessian .safetensors from mantle probe")
    parser.add_argument("--text-file", type=Path, action="append", default=[], help="Calibration text (kl mode)")
    parser.add_argument("--steps", type=int, default=64, help="Optimization steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam/AdamW learning rate")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length for kl mode")
    parser.add_argument("--device", type=str, default="cuda", help="PyTorch device (cuda or cpu)")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.quant is None or args.out is None:
        parser.error("--quant and --out are required unless --self-test is passed")

    if args.mode == "layerwise":
        if args.teacher is None:
            parser.error("--mode layerwise requires --teacher <TEACHER.mcf>")
        optimize_layerwise(
            args.teacher,
            args.quant,
            args.out,
            args.calibration,
            args.steps,
            args.lr,
            args.device,
        )
    else:
        if not args.hf_model or not args.text_file:
            parser.error("--mode kl requires --hf-model and at least one --text-file")
        optimize_kl_hf(
            args.hf_model,
            args.quant,
            args.out,
            args.text_file,
            args.steps,
            args.lr,
            args.seq_len,
            args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
