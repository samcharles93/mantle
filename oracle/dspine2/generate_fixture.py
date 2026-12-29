#!/usr/bin/env python3
"""Generate tiny deterministic DSpine2 sidecar oracle fixtures.

Creates:
- tiny-model/config.json: tiny Qwen4DSpine2DraftModel config
- tiny-model/model.safetensors: deterministic BF16/F32/I64 sidecar weights
- target_inputs.safetensors: synthetic target embeddings, lm_head, taps, QSA KV,
  and GDN state S_{a-1} + boundary inputs bnd_x
- expected.json: intermediate activations (h_fused, layer0..2, gdn_readonly,
  gdn_inblock_wy, bridge_out, h_raw, pass1_topk, pass2_scores, proposed_tokens)

All BF16 weights use IEEE-754 round-to-nearest-even; control weights stay F32/I64.
Forward arithmetic executes in F32 over the stored weights, matching Mantle.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "tiny-model"

SEED = 20261231
PERTURB_SEED = 20261232

VOCAB = 256
HIDDEN = 128
INTERMEDIATE = 256
LAYERS = 3
BLOCK_SIZE = 8
NUM_PROPOSALS = 7
MASK_TOKEN_ID = 255
NUM_TARGET_LAYERS = 4
TARGET_LAYER_IDS = [0, 1]
AUX_PREV_LAYERS = [1, 2]
QSA_TARGET_LAYERS = [1, 2, 2]
QSA_TAP_LAYERS = [1, 2]
GDN_TARGET_LAYERS = [2]
GDN_LAYER_MAP = [None, 2, 2]
GDN_MODES = ["none", "readonly", "inblock_wy"]

CONV_KERNEL_SIZE = 2
CONV_GROUP_SIZE = 16

QSA_NUM_HEADS = 4
QSA_NUM_KV_HEADS = 1
QSA_HEAD_DIM = 64
QSA_ROTARY_DIM = 16
PARTIAL_ROTARY_FACTOR = 0.25
ROPE_THETA = 250_000.0
RMS_NORM_EPS = 1e-5

O_ADAPT_RANK = 16
AUX_FUSION_RANK = 32
CTX_SLOT_RANK = 32

GDN_KEY_HEADS = 1
GDN_VALUE_HEADS = 2
GDN_HEAD_DIM = 128

QSP_CORE_K = 64
QSP_TOP_M = 16
QSP_HOP_LAYERS = [1, 2]
QSP_TRANSLATOR_RANK = 32
QSP_SPINE_DIM = 128
QSP_NUM_HEADS = 8
QSP_HEAD_DIM = QSP_SPINE_DIM // QSP_NUM_HEADS

TAIL_INTERMEDIATE_SIZE = 256
PASS1_TOPK_CAND = 32

PREFIX_LEN = 10
K_SEL = 6
ANCHOR_TOKEN = 73
VALID_STATE = True


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_u16 = ((u32 >> np.uint32(16)) | np.uint16(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_u16, rounded)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_bf16(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u16 = f32_to_bf16_u16(arr)
    return u16, bf16_u16_to_f32(u16)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    payload: list[bytes] = []
    for name in sorted(tensors):
        st_dtype, arr = tensors[name]
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload.append(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for chunk in payload:
            handle.write(chunk)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float, unit_offset: bool = False) -> np.ndarray:
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    if unit_offset:
        w32 = 1.0 + w32
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(ms + eps)) * w32


def silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return x32 / (1.0 + np.exp(-x32))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return 1.0 / (1.0 + np.exp(-x32))


def softplus_clamped(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return np.where(x32 > 20.0, x32, np.where(x32 < -20.0, np.exp(x32), np.log1p(np.exp(x32))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x - mx)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    shifted = x - mx
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def grouped_dynamic_conv2(
    x: np.ndarray,
    base_kernel: np.ndarray,
    dyn_w: np.ndarray,
    stage: int,
    group_size: int,
) -> np.ndarray:
    rows, hidden = x.shape
    out = np.zeros((rows, hidden), dtype=np.float32)
    b0 = base_kernel[stage, 0]
    b1 = base_kernel[stage, 1]
    for t in range(rows):
        d0 = np.repeat(dyn_w[t, stage, 0], group_size)
        d1 = np.repeat(dyn_w[t, stage, 1], group_size)
        prev = x[t - 1] if t > 0 else np.zeros(hidden, dtype=np.float32)
        out[t] = (b0 + d0) * x[t] + (b1 + d1) * prev
    return out


def apply_partial_neox_rope(
    x: np.ndarray,
    positions: np.ndarray,
    rotary_dim: int,
    theta: float,
) -> np.ndarray:
    # x: [rows, heads, head_dim]
    half = rotary_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = (1.0 / (theta ** (2.0 * idx / rotary_dim))).astype(np.float32)
    freqs = positions[:, None].astype(np.float32) * inv_freq[None, :]
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]
    x_rot = x[..., :rotary_dim]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rotated = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return np.concatenate([rotated, x[..., rotary_dim:]], axis=-1).astype(np.float32)


def l2_normalize_heads(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    sq = np.sum(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(sq + eps)


def gdn_boundary_conv4(
    bnd_x: np.ndarray,
    bnd_valid: np.ndarray,
    blk_x: np.ndarray,
    proj_w: np.ndarray,
    conv_w: np.ndarray,
) -> np.ndarray:
    masked_bnd = bnd_x * bnd_valid[:, None].astype(np.float32)
    seq = np.concatenate([masked_bnd @ proj_w.T, blk_x @ proj_w.T], axis=0)
    rows = blk_x.shape[0]
    conv_dim = proj_w.shape[0]
    out = np.zeros((rows, conv_dim), dtype=np.float32)
    for t in range(rows):
        acc = (
            conv_w[:, 0] * seq[t]
            + conv_w[:, 1] * seq[t + 1]
            + conv_w[:, 2] * seq[t + 2]
            + conv_w[:, 3] * seq[t + 3]
        )
        out[t] = silu(acc)
    return out


def tensor_summary(arr: np.ndarray) -> dict[str, object]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    digest = hashlib.sha256(f32.tobytes()).hexdigest()
    return {
        "shape": list(f32.shape),
        "sha256": digest,
        "l2": float(np.sqrt(np.sum(f32.astype(np.float64) ** 2))),
        "sum": float(np.sum(f32.astype(np.float64))),
        "values": f32.tolist(),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    p_rng = np.random.default_rng(PERTURB_SEED)

    groups = HIDDEN // CONV_GROUP_SIZE
    n_aux = len(TARGET_LAYER_IDS)
    n_taps = n_aux + 1
    n_slots_rest = NUM_PROPOSALS - 1
    gdn_k_dim = GDN_KEY_HEADS * GDN_HEAD_DIM
    gdn_v_dim = GDN_VALUE_HEADS * GDN_HEAD_DIM

    raw_weights: dict[str, tuple[str, np.ndarray]] = {}
    w: dict[str, np.ndarray] = {}

    def reg_bf16(name: str, arr: np.ndarray) -> None:
        u16, f32 = quantize_bf16(arr)
        raw_weights[name] = ("BF16", u16)
        w[name] = f32

    def reg_f32(name: str, arr: np.ndarray) -> None:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw_weights[name] = ("F32", f32)
        w[name] = f32

    def reg_i64(name: str, arr: np.ndarray) -> None:
        i64 = np.ascontiguousarray(arr, dtype=np.int64)
        raw_weights[name] = ("I64", i64)
        w[name] = i64

    def mk_mat(rows: int, cols: int, scale: float | None = None) -> np.ndarray:
        std = scale if scale is not None else (1.0 / math.sqrt(cols))
        return rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(std)

    def mk_norm(dim: int, base: float = 1.0, std: float = 0.15) -> np.ndarray:
        return base + p_rng.standard_normal(dim, dtype=np.float32) * np.float32(std)

    def mk_base_kernel() -> np.ndarray:
        arr = np.zeros((2, 2, HIDDEN), dtype=np.float32)
        arr[:, 0, :] = 1.0 + p_rng.standard_normal((2, HIDDEN), dtype=np.float32) * 0.15
        arr[:, 1, :] = p_rng.standard_normal((2, HIDDEN), dtype=np.float32) * 0.20
        return arr

    # Entry and context weights.
    for i in range(n_aux):
        reg_bf16(f"aux_fusion.norms.{i}.weight", mk_norm(HIDDEN))
    reg_bf16("aux_fusion.down.weight", mk_mat(AUX_FUSION_RANK, n_aux * HIDDEN))
    reg_bf16("aux_fusion.up.weight", mk_mat(HIDDEN, AUX_FUSION_RANK))

    reg_bf16("mtp_slot0.enorm.weight", mk_norm(HIDDEN))
    reg_bf16("mtp_slot0.hnorm.weight", mk_norm(HIDDEN))
    reg_bf16("mtp_slot0.gate", p_rng.standard_normal(HIDDEN, dtype=np.float32) * 0.25)
    reg_bf16("mtp_slot0.eh_proj.weight", mk_mat(HIDDEN, 2 * HIDDEN))

    reg_bf16("slot_init.enorm.weight", mk_norm(HIDDEN))
    reg_bf16("slot_init.hnorm.weight", mk_norm(HIDDEN))
    reg_bf16("slot_init.down.weight", mk_mat(n_slots_rest * CTX_SLOT_RANK, 2 * HIDDEN))
    reg_bf16("slot_init.up", rng.standard_normal((n_slots_rest, CTX_SLOT_RANK, HIDDEN), dtype=np.float32) * 0.15)
    reg_bf16("slot_init.slot_embed", rng.standard_normal((n_slots_rest, HIDDEN), dtype=np.float32) * 0.2)

    reg_bf16("context_proj.weight", mk_mat(HIDDEN, n_taps * HIDDEN))
    reg_bf16("context_norm.weight", mk_norm(HIDDEN))
    reg_f32("layer_fusion_weights", p_rng.standard_normal((LAYERS, n_taps), dtype=np.float32) * 1.2)
    reg_bf16("norm.weight", mk_norm(HIDDEN))

    # Trunk layers.
    for l in range(LAYERS):
        p = f"layers.{l}."
        reg_bf16(p + "ctx_inject_gate", p_rng.standard_normal(HIDDEN, dtype=np.float32) * 0.25)
        reg_bf16(p + "ctx_inject_proj.weight", mk_mat(HIDDEN, HIDDEN))
        reg_bf16(p + "input_layernorm.weight", mk_norm(HIDDEN))
        reg_bf16(p + "post_attention_layernorm.weight", mk_norm(HIDDEN))
        reg_bf16(p + "attn_conv.base_kernel", mk_base_kernel())
        reg_bf16(p + "attn_conv.kernel_projection.weight", mk_mat(4 * groups, HIDDEN, 0.08))
        reg_bf16(p + "mlp_conv.base_kernel", mk_base_kernel())
        reg_bf16(p + "mlp_conv.kernel_projection.weight", mk_mat(4 * groups, HIDDEN, 0.08))

        # QSA reader: q_proj has per-head interleaved [Q, gate] layout ([heads, 2*hd, hidden]).
        reg_bf16(p + "qsa_reader.q_proj.weight", mk_mat(2 * QSA_NUM_HEADS * QSA_HEAD_DIM, HIDDEN))
        reg_bf16(p + "qsa_reader.k_proj.weight", mk_mat(QSA_NUM_KV_HEADS * QSA_HEAD_DIM, HIDDEN))
        reg_bf16(p + "qsa_reader.v_proj.weight", mk_mat(QSA_NUM_KV_HEADS * QSA_HEAD_DIM, HIDDEN))
        reg_bf16(p + "qsa_reader.o_proj.weight", mk_mat(HIDDEN, QSA_NUM_HEADS * QSA_HEAD_DIM, 0.5 / math.sqrt(QSA_NUM_HEADS * QSA_HEAD_DIM)))
        reg_bf16(p + "qsa_reader.o_adapt_down.weight", mk_mat(O_ADAPT_RANK, HIDDEN))
        reg_bf16(p + "qsa_reader.o_adapt_up.weight", mk_mat(HIDDEN, O_ADAPT_RANK))
        reg_bf16(p + "qsa_reader.q_norm.weight", mk_norm(QSA_HEAD_DIM, base=0.5, std=0.2))
        reg_bf16(p + "qsa_reader.k_norm.weight", mk_norm(QSA_HEAD_DIM, base=0.5, std=0.2))
        reg_bf16(p + "qsa_reader.q_scale", p_rng.standard_normal((QSA_NUM_HEADS, QSA_HEAD_DIM), dtype=np.float32) * 0.2)
        reg_f32(p + "qsa_reader.sink_logits", np.array([-1.4, -0.5, 0.2, 0.8], dtype=np.float32))

        mode = GDN_MODES[l]
        if mode != "none":
            reg_f32(p + "clsm_gate.base_scale", 0.2 + p_rng.standard_normal(HIDDEN, dtype=np.float32) * 0.05)
            reg_bf16(p + "gdn_reader.q_proj.weight", mk_mat(gdn_k_dim, HIDDEN))
            reg_bf16(p + "gdn_reader.conv_q_weight", rng.standard_normal((gdn_k_dim, 4), dtype=np.float32) * 0.35)
            reg_bf16(p + "gdn_reader.in_proj_z.weight", mk_mat(gdn_v_dim, HIDDEN))
            reg_bf16(p + "gdn_reader.norm.weight", mk_norm(GDN_HEAD_DIM, base=1.2, std=0.15))
            reg_bf16(p + "gdn_reader.out_proj.weight", mk_mat(HIDDEN, gdn_v_dim))
            if mode == "inblock_wy":
                reg_bf16(p + "gdn_reader.kv_proj.weight", mk_mat(gdn_k_dim + gdn_v_dim, HIDDEN))
                reg_bf16(p + "gdn_reader.conv_kv_weight", rng.standard_normal((gdn_k_dim + gdn_v_dim, 4), dtype=np.float32) * 0.35)
                reg_bf16(p + "gdn_reader.in_proj_a.weight", mk_mat(GDN_VALUE_HEADS, HIDDEN))
                reg_bf16(p + "gdn_reader.in_proj_b.weight", mk_mat(GDN_VALUE_HEADS, HIDDEN))
                reg_f32(p + "gdn_reader.A_log", np.array([-0.8, -1.3], dtype=np.float32))
                reg_f32(p + "gdn_reader.dt_bias", np.array([0.15, -0.25], dtype=np.float32))

        reg_bf16(p + "mlp.gate_proj.weight", mk_mat(INTERMEDIATE, HIDDEN))
        reg_bf16(p + "mlp.up_proj.weight", mk_mat(INTERMEDIATE, HIDDEN))
        reg_bf16(p + "mlp.down_proj.weight", mk_mat(HIDDEN, INTERMEDIATE, 0.5 / math.sqrt(INTERMEDIATE)))

    # Token Spine bridge (non-contiguous core_ids to catch indexing shortcuts).
    core_ids = rng.choice(VOCAB, size=QSP_CORE_K, replace=False).astype(np.int64)
    reg_i64("bridge.core_ids", core_ids)
    reg_bf16("bridge.pfx_q.weight", mk_mat(QSP_SPINE_DIM, HIDDEN))
    reg_bf16("bridge.pfx_k.weight", mk_mat(QSP_SPINE_DIM, HIDDEN))
    reg_bf16("bridge.pfx_v.weight", mk_mat(QSP_SPINE_DIM, HIDDEN))
    reg_f32("bridge.raw_inv_temp", np.array([-1.1, 0.7], dtype=np.float32))
    reg_f32("bridge.read_res_scales", np.array([0.30, 0.45], dtype=np.float32))
    reg_f32("bridge.write_scales", np.array([0.25, 0.35], dtype=np.float32))
    for hop in range(len(QSP_HOP_LAYERS)):
        reg_bf16(f"bridge.emb_norms.{hop}.weight", mk_norm(HIDDEN))
        reg_bf16(f"bridge.read_norms.{hop}.weight", mk_norm(HIDDEN))
        reg_bf16(f"bridge.state_norms.{hop}.weight", mk_norm(HIDDEN))
        reg_bf16(f"bridge.read_down.{hop}.weight", mk_mat(QSP_TRANSLATOR_RANK, HIDDEN))
        reg_bf16(f"bridge.read_gate.{hop}.weight", mk_mat(QSP_TRANSLATOR_RANK, HIDDEN))
        reg_bf16(f"bridge.read_up.{hop}.weight", mk_mat(HIDDEN, QSP_TRANSLATOR_RANK))
        reg_bf16(f"bridge.write_projs.{hop}.weight", mk_mat(HIDDEN, QSP_SPINE_DIM))

    # Tail corrector.
    reg_bf16("tail_corrector.h_norm.weight", mk_norm(HIDDEN))
    reg_bf16("tail_corrector.embed_norm.weight", mk_norm(HIDDEN))
    reg_bf16("tail_corrector.gate_proj.weight", mk_mat(TAIL_INTERMEDIATE_SIZE, 2 * HIDDEN))
    reg_bf16("tail_corrector.up_proj.weight", mk_mat(TAIL_INTERMEDIATE_SIZE, 2 * HIDDEN))
    reg_bf16("tail_corrector.down_proj.weight", mk_mat(HIDDEN, TAIL_INTERMEDIATE_SIZE))

    # Synthetic target tables and taps.
    emb_u16, target_embed = quantize_bf16(mk_mat(VOCAB, HIDDEN, 0.35))
    lm_u16, target_lm_head = quantize_bf16(mk_mat(VOCAB, HIDDEN, 0.35))
    h_prev = rng.standard_normal(HIDDEN, dtype=np.float32) * 0.5
    aux_prev = rng.standard_normal((n_aux, HIDDEN), dtype=np.float32) * 0.5

    qsa_k_cache = {
        tl: rng.standard_normal((PREFIX_LEN, QSA_NUM_KV_HEADS, QSA_HEAD_DIM), dtype=np.float32) * 0.4
        for tl in QSA_TAP_LAYERS
    }
    qsa_v_cache = {
        tl: rng.standard_normal((PREFIX_LEN, QSA_NUM_KV_HEADS, QSA_HEAD_DIM), dtype=np.float32) * 0.4
        for tl in QSA_TAP_LAYERS
    }
    qsa_selected = {
        1: np.array([0, 2, 4, 6, 8, 9], dtype=np.int64),
        2: np.array([1, 3, 4, 5, 7, 9], dtype=np.int64),
    }

    gdn_state = rng.standard_normal((GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), dtype=np.float32) * 0.25
    gdn_bnd_x = rng.standard_normal((3, HIDDEN), dtype=np.float32) * 0.5
    gdn_bnd_valid = np.array([0, 1, 1], dtype=np.int64)

    config = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "base_model_name_or_path": "tiny-target-qwen4",
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "draft_vocab_size": VOCAB,
        "max_position_embeddings": 256,
        "initializer_range": 0.02,
        "num_hidden_layers": LAYERS,
        "intermediate_size": INTERMEDIATE,
        "hidden_act": "silu",
        "rms_norm_eps": RMS_NORM_EPS,
        "tie_word_embeddings": False,
        "has_embed_tokens": False,
        "num_attention_heads": QSA_NUM_HEADS,
        "num_key_value_heads": QSA_NUM_KV_HEADS,
        "head_dim": QSA_HEAD_DIM,
        "rope_theta": ROPE_THETA,
        "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
        "rope_scaling": {
            "rope_theta": ROPE_THETA,
            "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
            "rope_type": "default",
        },
        "rope_parameters": {
            "rope_theta": ROPE_THETA,
            "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
            "rope_type": "default",
        },
        "is_causal": True,
        "block_size": BLOCK_SIZE,
        "num_proposals": NUM_PROPOSALS,
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "target_layer_ids": TARGET_LAYER_IDS,
            "num_target_layers": NUM_TARGET_LAYERS,
            "mask_token_id": MASK_TOKEN_ID,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "zero_draft_kv": True,
        },
        "dspine2_config": {
            "version": 2,
            "block_size": BLOCK_SIZE,
            "num_proposals": NUM_PROPOSALS,
            "target_layer_ids": TARGET_LAYER_IDS,
            "qsa_target_layers": QSA_TARGET_LAYERS,
            "qsa_head_dim": QSA_HEAD_DIM,
            "qsa_rotary_dim": QSA_ROTARY_DIM,
            "qsa_num_heads": QSA_NUM_HEADS,
            "qsa_num_kv_heads": QSA_NUM_KV_HEADS,
            "qsa_use_qo_adapter": True,
            "lexval_layers": [],
            "use_sublayer_conv": True,
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "aux_fusion_rank": AUX_FUSION_RANK,
            "ctx_slot_rank": CTX_SLOT_RANK,
            "use_per_layer_ctx_inject": True,
            "enable_clsm_gdn": True,
            "gdn_layer_map": GDN_LAYER_MAP,
            "gdn_modes": GDN_MODES,
            "gdn_use_conv_silu": True,
            "clsm_gate_mode": "static",
            "clsm_gate_base_init": 0.15,
            "enable_qsp_bridge": True,
            "qsp_core_k": QSP_CORE_K,
            "qsp_top_m": QSP_TOP_M,
            "qsp_inject_pos": "pre_mlp",
            "qsp_hop_layers": QSP_HOP_LAYERS,
            "qsp_translator_rank": QSP_TRANSLATOR_RANK,
            "qsp_spine_dim": QSP_SPINE_DIM,
            "qsp_num_heads": QSP_NUM_HEADS,
            "qsp_minimal_spine": True,
            "tail_mode": "causal_dual",
            "tail_intermediate_size": TAIL_INTERMEDIATE_SIZE,
            "tail_num_heads": QSA_NUM_HEADS,
            "tail_use_self_attn": False,
            "tail_use_lm_head_emb": False,
            "k_sel": K_SEL,
            "w_loc": 4,
            "pass1_topk_cand": PASS1_TOPK_CAND,
            "use_fp8_weights": False,
        },
    }

    (MODEL_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    write_safetensors(MODEL_DIR / "model.safetensors", raw_weights)
    write_safetensors(
        HERE / "target_inputs.safetensors",
        {
            "target_embed": ("BF16", emb_u16),
            "target_lm_head": ("BF16", lm_u16),
            "h_prev": ("F32", h_prev),
            "aux_prev": ("F32", aux_prev),
            "qsa_k_1": ("F32", qsa_k_cache[1]),
            "qsa_v_1": ("F32", qsa_v_cache[1]),
            "qsa_selected_1": ("I64", qsa_selected[1]),
            "qsa_k_2": ("F32", qsa_k_cache[2]),
            "qsa_v_2": ("F32", qsa_v_cache[2]),
            "qsa_selected_2": ("I64", qsa_selected[2]),
            "gdn_state_2": ("F32", gdn_state),
            "gdn_bnd_x_2": ("F32", gdn_bnd_x),
            "gdn_bnd_valid_2": ("I64", gdn_bnd_valid),
        },
    )

    # 1. Entry & slot init.
    raw_e = target_embed[ANCHOR_TOKEN].copy()
    anc_rms = math.sqrt(max(float(np.mean(raw_e * raw_e)), RMS_NORM_EPS))

    aux_normed = np.concatenate(
        [rmsnorm(aux_prev[i], w[f"aux_fusion.norms.{i}.weight"], RMS_NORM_EPS) for i in range(n_aux)],
        axis=-1,
    )
    h_fused = h_prev + silu(aux_normed @ w["aux_fusion.down.weight"].T) @ w["aux_fusion.up.weight"].T

    # Slot 0: [rms_e, rms_h].
    mtp_cat = np.concatenate(
        [
            rmsnorm(raw_e, w["mtp_slot0.enorm.weight"], RMS_NORM_EPS),
            rmsnorm(h_fused, w["mtp_slot0.hnorm.weight"], RMS_NORM_EPS),
        ],
        axis=-1,
    )
    h0 = raw_e + (mtp_cat @ w["mtp_slot0.eh_proj.weight"].T) * w["mtp_slot0.gate"]

    # Slots 1..6: [rms_e, rms_h].
    si_cat = np.concatenate(
        [
            rmsnorm(raw_e, w["slot_init.enorm.weight"], RMS_NORM_EPS),
            rmsnorm(h_fused, w["slot_init.hnorm.weight"], RMS_NORM_EPS),
        ],
        axis=-1,
    )
    si_lat = silu(si_cat @ w["slot_init.down.weight"].T).reshape(n_slots_rest, CTX_SLOT_RANK)
    si_delta = np.einsum("jr,jrh->jh", si_lat, w["slot_init.up"])
    hs = anc_rms * (w["slot_init.slot_embed"] + si_delta)
    h = np.vstack([h0[None, :], hs]).astype(np.float32)
    slot_init_h = h.copy()

    # Context injection per layer.
    taps = np.vstack([aux_prev, h_prev[None, :]])
    fusion_probs = softmax(w["layer_fusion_weights"], axis=-1)
    proj_ctx = taps.reshape(-1) @ w["context_proj.weight"].T
    fused_taps = fusion_probs @ taps
    ctx_deltas = np.zeros((LAYERS, HIDDEN), dtype=np.float32)
    for l in range(LAYERS):
        raw_ctx_l = proj_ctx + fused_taps[l]
        ctx_n = rmsnorm(raw_ctx_l, w["context_norm.weight"], RMS_NORM_EPS)
        ctx_deltas[l] = (ctx_n @ w[f"layers.{l}.ctx_inject_proj.weight"].T) * w[f"layers.{l}.ctx_inject_gate"]

    # 2. Trunk layers.
    block_pos = np.arange(PREFIX_LEN, PREFIX_LEN + NUM_PROPOSALS, dtype=np.int64)
    qsa_scale = 1.0 / math.sqrt(QSA_HEAD_DIM)
    qsa_group = QSA_NUM_HEADS // QSA_NUM_KV_HEADS
    alibi_slopes = np.array([-0.25 * (2.0 ** (i / 7.0)) for i in range(QSP_NUM_HEADS)], dtype=np.float32)

    emb_core = target_embed[w["bridge.core_ids"]]
    lm_core = target_lm_head[w["bridge.core_ids"]]

    layer_outputs: list[np.ndarray] = []
    gdn_readonly_record: dict[str, object] = {}
    gdn_inblock_wy_record: dict[str, object] = {}
    bridge_records: dict[str, object] = {}

    for l in range(LAYERS):
        p = f"layers.{l}."
        if VALID_STATE:
            h = h + ctx_deltas[l][None, :]

        hn = rmsnorm(h, w[p + "input_layernorm.weight"], RMS_NORM_EPS)
        attn_dyn = (hn @ w[p + "attn_conv.kernel_projection.weight"].T).reshape(
            NUM_PROPOSALS, 2, 2, groups
        )
        hn_conv = grouped_dynamic_conv2(
            hn, w[p + "attn_conv.base_kernel"], attn_dyn, stage=0, group_size=CONV_GROUP_SIZE
        )

        # QSA reader: per-head interleaved [heads, 2 * hd] split.
        qg = (hn_conv @ w[p + "qsa_reader.q_proj.weight"].T).reshape(
            NUM_PROPOSALS, QSA_NUM_HEADS, 2, QSA_HEAD_DIM
        )
        q_raw = qg[:, :, 0, :]
        gate = qg[:, :, 1, :]
        q_normed = rmsnorm(q_raw, w[p + "qsa_reader.q_norm.weight"], RMS_NORM_EPS, unit_offset=True)
        q_rope = apply_partial_neox_rope(q_normed, block_pos, QSA_ROTARY_DIM, ROPE_THETA)
        q_blk = q_rope * (1.0 + w[p + "qsa_reader.q_scale"][None, :, :])

        k_blk = (hn_conv @ w[p + "qsa_reader.k_proj.weight"].T).reshape(
            NUM_PROPOSALS, QSA_NUM_KV_HEADS, QSA_HEAD_DIM
        )
        k_blk = rmsnorm(k_blk, w[p + "qsa_reader.k_norm.weight"], RMS_NORM_EPS, unit_offset=True)
        k_blk = apply_partial_neox_rope(k_blk, block_pos, QSA_ROTARY_DIM, ROPE_THETA)
        v_blk = (hn_conv @ w[p + "qsa_reader.v_proj.weight"].T).reshape(
            NUM_PROPOSALS, QSA_NUM_KV_HEADS, QSA_HEAD_DIM
        )

        tl_qsa = QSA_TARGET_LAYERS[l]
        sel_idx = qsa_selected[tl_qsa]
        k_pre = qsa_k_cache[tl_qsa][sel_idx]
        v_pre = qsa_v_cache[tl_qsa][sel_idx]
        sink = w[p + "qsa_reader.sink_logits"]

        qsa_ctx = np.zeros((NUM_PROPOSALS, QSA_NUM_HEADS, QSA_HEAD_DIM), dtype=np.float32)
        for r in range(NUM_PROPOSALS):
            k_cat = np.concatenate([k_pre, k_blk[: r + 1]], axis=0)
            v_cat = np.concatenate([v_pre, v_blk[: r + 1]], axis=0)
            for head in range(QSA_NUM_HEADS):
                kvh = head // qsa_group
                scores = (k_cat[:, kvh, :] @ q_blk[r, head, :]) * qsa_scale
                m = max(float(np.max(scores)), float(sink[head]))
                ex_kv = np.exp(scores - m)
                ex_sink = math.exp(float(sink[head]) - m)
                denom = float(np.sum(ex_kv)) + ex_sink
                qsa_ctx[r, head, :] = (ex_kv / denom) @ v_cat[:, kvh, :]

        qsa_gated = qsa_ctx * sigmoid(gate)
        ao = qsa_gated.reshape(NUM_PROPOSALS, QSA_NUM_HEADS * QSA_HEAD_DIM) @ w[p + "qsa_reader.o_proj.weight"].T
        ao = ao + silu(ao @ w[p + "qsa_reader.o_adapt_down.weight"].T) @ w[p + "qsa_reader.o_adapt_up.weight"].T

        # GDN reader.
        mode = GDN_MODES[l]
        if mode != "none":
            gdn_q_conv = gdn_boundary_conv4(
                gdn_bnd_x, gdn_bnd_valid, hn_conv, w[p + "gdn_reader.q_proj.weight"], w[p + "gdn_reader.conv_q_weight"]
            )
            gdn_q = l2_normalize_heads(gdn_q_conv.reshape(NUM_PROPOSALS, GDN_KEY_HEADS, GDN_HEAD_DIM))
            gdn_scale = GDN_HEAD_DIM ** -0.5
            gdn_group = GDN_VALUE_HEADS // GDN_KEY_HEADS

            if mode == "readonly":
                o_lin = np.zeros((NUM_PROPOSALS, GDN_VALUE_HEADS, GDN_HEAD_DIM), dtype=np.float32)
                for hv in range(GDN_VALUE_HEADS):
                    hk = hv // gdn_group
                    o_lin[:, hv, :] = (gdn_q[:, hk, :] @ gdn_state[hv]) * gdn_scale
            else:
                gdn_kv_conv = gdn_boundary_conv4(
                    gdn_bnd_x,
                    gdn_bnd_valid,
                    hn_conv,
                    w[p + "gdn_reader.kv_proj.weight"],
                    w[p + "gdn_reader.conv_kv_weight"],
                )
                gdn_k = l2_normalize_heads(
                    gdn_kv_conv[:, :gdn_k_dim].reshape(NUM_PROPOSALS, GDN_KEY_HEADS, GDN_HEAD_DIM)
                )
                gdn_v = gdn_kv_conv[:, gdn_k_dim:].reshape(NUM_PROPOSALS, GDN_VALUE_HEADS, GDN_HEAD_DIM)

                a_proj = hn_conv @ w[p + "gdn_reader.in_proj_a.weight"].T
                b_proj = hn_conv @ w[p + "gdn_reader.in_proj_b.weight"].T
                g_step = -np.exp(w[p + "gdn_reader.A_log"])[None, :] * softplus_clamped(
                    a_proj + w[p + "gdn_reader.dt_bias"][None, :]
                )
                beta = sigmoid(b_proj)
                cg = np.cumsum(g_step, axis=0)

                o_lin = np.zeros((NUM_PROPOSALS, GDN_VALUE_HEADS, GDN_HEAD_DIM), dtype=np.float32)
                for hv in range(GDN_VALUE_HEADS):
                    hk = hv // gdn_group
                    qh = gdn_q[:, hk, :]
                    kh = gdn_k[:, hk, :]
                    vh = gdn_v[:, hv, :]
                    st = gdn_state[hv]

                    l_mat = np.zeros((NUM_PROPOSALS, NUM_PROPOSALS), dtype=np.float32)
                    for i in range(NUM_PROPOSALS):
                        for j in range(i):
                            l_mat[i, j] = beta[i, hv] * float(kh[i] @ kh[j]) * math.exp(float(cg[i, hv] - cg[j, hv]))

                    eye = np.eye(NUM_PROPOSALS, dtype=np.float32)
                    l2 = l_mat @ l_mat
                    l4 = l2 @ l2
                    inv_ip_l = (eye - l_mat) @ (eye + l2) @ (eye + l4)

                    r_mat = beta[:, hv : hv + 1] * (vh - np.exp(cg[:, hv : hv + 1]) * (kh @ st))
                    delta = inv_ip_l @ r_mat

                    for i in range(NUM_PROPOSALS):
                        acc = math.exp(float(cg[i, hv])) * (st.T @ qh[i])
                        for j in range(i + 1):
                            acc = acc + math.exp(float(cg[i, hv] - cg[j, hv])) * float(kh[j] @ qh[i]) * delta[j]
                        o_lin[i, hv, :] = acc * gdn_scale

                    # Cross-check against sequential recurrence without mutating gdn_state.
                    s_seq = st.copy()
                    for i in range(NUM_PROPOSALS):
                        dec = math.exp(float(g_step[i, hv]))
                        bet = float(beta[i, hv])
                        s_seq = dec * (s_seq - bet * np.outer(kh[i], s_seq.T @ kh[i])) + bet * np.outer(kh[i], vh[i])
                        o_seq = (s_seq.T @ qh[i]) * gdn_scale
                        err = float(np.max(np.abs(o_seq - o_lin[i, hv, :])))
                        assert err < 1e-4, f"WY vs sequential mismatch at hv={hv}, i={i}: {err}"

            z_proj = (hn_conv @ w[p + "gdn_reader.in_proj_z.weight"].T).reshape(
                NUM_PROPOSALS, GDN_VALUE_HEADS, GDN_HEAD_DIM
            )
            gdn_normed = (rmsnorm(o_lin, w[p + "gdn_reader.norm.weight"], RMS_NORM_EPS) * sigmoid(z_proj)).reshape(
                NUM_PROPOSALS, gdn_v_dim
            )
            gdn_out = (gdn_normed @ w[p + "gdn_reader.out_proj.weight"].T) * w[p + "clsm_gate.base_scale"][None, :]
            ao = ao + gdn_out

            if mode == "readonly":
                gdn_readonly_record = {
                    "layer": l,
                    "target_gdn_layer": GDN_LAYER_MAP[l],
                    "pre_gate_o": tensor_summary(o_lin),
                    "gated_out": tensor_summary(gdn_out),
                    "values": gdn_out.tolist(),
                }
            else:
                gdn_inblock_wy_record = {
                    "layer": l,
                    "target_gdn_layer": GDN_LAYER_MAP[l],
                    "pre_gate_o": tensor_summary(o_lin),
                    "gated_out": tensor_summary(gdn_out),
                    "values": gdn_out.tolist(),
                }

        h = h + grouped_dynamic_conv2(
            ao, w[p + "attn_conv.base_kernel"], attn_dyn, stage=1, group_size=CONV_GROUP_SIZE
        )

        # Token Spine bridge (pre-MLP).
        if l in QSP_HOP_LAYERS:
            hop = QSP_HOP_LAYERS.index(l)
            rn = rmsnorm(h[: NUM_PROPOSALS - 1], w[f"bridge.read_norms.{hop}.weight"], RMS_NORM_EPS)
            r_delta = (
                silu(rn @ w[f"bridge.read_gate.{hop}.weight"].T) * (rn @ w[f"bridge.read_down.{hop}.weight"].T)
            ) @ w[f"bridge.read_up.{hop}.weight"].T
            q_trans = rn + w["bridge.read_res_scales"][hop] * r_delta
            core_logits = q_trans @ lm_core.T

            beta_sp = 0.5 + 11.5 * float(sigmoid(w["bridge.raw_inv_temp"][hop]))
            e_shift = np.zeros((NUM_PROPOSALS - 1, HIDDEN), dtype=np.float32)
            topm_indices = []
            bridge_cutoffs = []
            for s in range(NUM_PROPOSALS - 1):
                c_all = np.argsort(-core_logits[s], kind="mergesort")
                c_order = c_all[:QSP_TOP_M]
                bridge_cutoffs.append(float(core_logits[s, c_all[QSP_TOP_M - 1]] - core_logits[s, c_all[QSP_TOP_M]]))
                topm_indices.append([int(x) for x in c_order.tolist()])
                probs_s = softmax(core_logits[s, c_order] * beta_sp)
                e_shift[s] = probs_s @ emb_core[c_order]
            assert min(bridge_cutoffs) > 1e-4, f"ambiguous bridge top-m cutoff: {min(bridge_cutoffs)}"

            e_in = np.vstack([raw_e[None, :], e_shift]).astype(np.float32)
            q_sp = (
                rmsnorm(h, w[f"bridge.state_norms.{hop}.weight"], RMS_NORM_EPS) @ w["bridge.pfx_q.weight"].T
            ).reshape(NUM_PROPOSALS, QSP_NUM_HEADS, QSP_HEAD_DIM)
            e_normed = rmsnorm(e_in, w[f"bridge.emb_norms.{hop}.weight"], RMS_NORM_EPS)
            k_sp = (e_normed @ w["bridge.pfx_k.weight"].T).reshape(NUM_PROPOSALS, QSP_NUM_HEADS, QSP_HEAD_DIM)
            v_sp = (e_normed @ w["bridge.pfx_v.weight"].T).reshape(NUM_PROPOSALS, QSP_NUM_HEADS, QSP_HEAD_DIM)

            sp_scale = 1.0 / math.sqrt(QSP_HEAD_DIM)
            sp_ctx = np.zeros((NUM_PROPOSALS, QSP_NUM_HEADS, QSP_HEAD_DIM), dtype=np.float32)
            for row in range(NUM_PROPOSALS):
                dist = np.arange(row, -1, -1, dtype=np.float32)
                for head in range(QSP_NUM_HEADS):
                    sc = (k_sp[: row + 1, head, :] @ q_sp[row, head, :]) * sp_scale + alibi_slopes[head] * dist
                    pr = softmax(sc)
                    sp_ctx[row, head, :] = pr @ v_sp[: row + 1, head, :]

            u_sp = sp_ctx.reshape(NUM_PROPOSALS, QSP_SPINE_DIM) @ w[f"bridge.write_projs.{hop}.weight"].T
            h_rms = np.maximum(np.sqrt(np.mean(h * h, axis=-1, keepdims=True)), 1e-30)
            h = h + h_rms * float(w["bridge.write_scales"][hop]) * u_sp

            bridge_records[f"hop{hop}_layer{l}"] = {
                "hop": hop,
                "layer": l,
                "beta": beta_sp,
                "alibi_slopes": [float(x) for x in alibi_slopes.tolist()],
                "topm_core_positions": topm_indices,
                "e_in": tensor_summary(e_in),
                "post_bridge_h": tensor_summary(h),
                "values": h.tolist(),
            }

        # MLP sublayer.
        mn = rmsnorm(h, w[p + "post_attention_layernorm.weight"], RMS_NORM_EPS)
        mlp_dyn = (mn @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(
            NUM_PROPOSALS, 2, 2, groups
        )
        mn_conv = grouped_dynamic_conv2(
            mn, w[p + "mlp_conv.base_kernel"], mlp_dyn, stage=0, group_size=CONV_GROUP_SIZE
        )
        mo = (
            silu(mn_conv @ w[p + "mlp.gate_proj.weight"].T) * (mn_conv @ w[p + "mlp.up_proj.weight"].T)
        ) @ w[p + "mlp.down_proj.weight"].T
        h = h + grouped_dynamic_conv2(
            mo, w[p + "mlp_conv.base_kernel"], mlp_dyn, stage=1, group_size=CONV_GROUP_SIZE
        )
        layer_outputs.append(h.copy())

    h_raw = rmsnorm(h, w["norm.weight"], RMS_NORM_EPS)

    # 3. Fused Readout (Pass 1 + Pass 2 tail_corrector).
    p1_logits = h_raw @ target_lm_head.T
    cand_ids = np.zeros((NUM_PROPOSALS, PASS1_TOPK_CAND), dtype=np.int64)
    cand_logits = np.zeros((NUM_PROPOSALS, PASS1_TOPK_CAND), dtype=np.float32)
    cutoff_margins = []
    for s in range(NUM_PROPOSALS):
        order = np.argsort(-p1_logits[s], kind="mergesort")
        cand_ids[s] = order[:PASS1_TOPK_CAND]
        cand_logits[s] = p1_logits[s, cand_ids[s]]
        cutoff_margins.append(float(p1_logits[s, order[PASS1_TOPK_CAND - 1]] - p1_logits[s, order[PASS1_TOPK_CAND]]))

    pass2_scores = np.zeros((NUM_PROPOSALS, PASS1_TOPK_CAND), dtype=np.float32)
    pass2_logprobs = np.zeros((NUM_PROPOSALS, PASS1_TOPK_CAND), dtype=np.float32)
    proposed_tokens = []
    top1_margins = []
    cur = ANCHOR_TOKEN

    for s in range(NUM_PROPOSALS):
        rms_h = rmsnorm(h_raw[s], w["tail_corrector.h_norm.weight"], RMS_NORM_EPS)
        rms_emb = rmsnorm(target_embed[cur], w["tail_corrector.embed_norm.weight"], RMS_NORM_EPS)
        # Verified concat order: [rms_h, rms_emb].
        cat = np.concatenate([rms_h, rms_emb], axis=-1)
        tail_x = h_raw[s] + (
            silu(cat @ w["tail_corrector.gate_proj.weight"].T) * (cat @ w["tail_corrector.up_proj.weight"].T)
        ) @ w["tail_corrector.down_proj.weight"].T
        sc = target_lm_head[cand_ids[s]] @ tail_x
        lp = log_softmax(sc)
        sc_order = np.argsort(-sc, kind="mergesort")
        best_k = int(sc_order[0])
        second_k = int(sc_order[1])
        top1_margins.append(float(sc[best_k] - sc[second_k]))
        pass2_scores[s] = sc
        pass2_logprobs[s] = lp
        cur = int(cand_ids[s, best_k])
        proposed_tokens.append(cur)

    min_cutoff = min(cutoff_margins)
    min_top1 = min(top1_margins)
    assert min_cutoff > 1e-4, f"ambiguous Pass-1 top-k cutoff margin: {min_cutoff}"
    assert min_top1 > 1e-4, f"ambiguous Pass-2 top-1 margin: {min_top1}"

    expected = {
        "fixture": "dspine2_tiny_bf16_f32_i64",
        "config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "block_size": BLOCK_SIZE,
            "num_proposals": NUM_PROPOSALS,
            "target_layers": TARGET_LAYER_IDS,
            "aux_prev_layers": AUX_PREV_LAYERS,
            "qsa_layers": QSA_TAP_LAYERS,
            "qsa_target_layers": QSA_TARGET_LAYERS,
            "gdn_layers": GDN_TARGET_LAYERS,
            "gdn_layer_map": GDN_LAYER_MAP,
            "gdn_modes": GDN_MODES,
            "qsp_hop_layers": QSP_HOP_LAYERS,
            "qsp_core_k": QSP_CORE_K,
            "qsp_top_m": QSP_TOP_M,
            "qsp_spine_dim": QSP_SPINE_DIM,
            "qsp_num_heads": QSP_NUM_HEADS,
            "pass1_topk_cand": PASS1_TOPK_CAND,
            "prefix_len": PREFIX_LEN,
            "k_sel": K_SEL,
            "anchor_token": ANCHOR_TOKEN,
            "valid": VALID_STATE,
            "bnd_valid": [bool(x) for x in gdn_bnd_valid.tolist()],
            "rms_norm_eps": RMS_NORM_EPS,
            "rope_theta": ROPE_THETA,
        },
        "target_inputs": {
            "safetensors": "target_inputs.safetensors",
            "h_prev": tensor_summary(h_prev),
            "aux_prev": tensor_summary(aux_prev),
            "qsa_selected_1": qsa_selected[1].tolist(),
            "qsa_selected_2": qsa_selected[2].tolist(),
            "gdn_state_2_sha256": hashlib.sha256(np.ascontiguousarray(gdn_state, dtype=np.float32).tobytes()).hexdigest(),
            "gdn_bnd_x_2": tensor_summary(gdn_bnd_x),
            "gdn_bnd_valid_2": gdn_bnd_valid.tolist(),
        },
        "h_fused": tensor_summary(h_fused),
        "slot_init_h": tensor_summary(slot_init_h),
        "ctx_delta": tensor_summary(ctx_deltas),
        "layer0": tensor_summary(layer_outputs[0]),
        "layer1": tensor_summary(layer_outputs[1]),
        "layer2": tensor_summary(layer_outputs[2]),
        "gdn_readonly": gdn_readonly_record,
        "gdn_inblock_wy": gdn_inblock_wy_record,
        "bridge_out": bridge_records,
        "h_raw": tensor_summary(h_raw),
        "pass1_topk": {
            "candidate_ids": cand_ids.tolist(),
            "candidate_logits": cand_logits.tolist(),
            "min_cutoff_margin": min_cutoff,
        },
        "pass2_scores": {
            "scores": pass2_scores.tolist(),
            "logprobs": pass2_logprobs.tolist(),
            "min_top1_margin": min_top1,
        },
        "proposed_tokens": proposed_tokens,
        "sequence_with_anchor": [ANCHOR_TOKEN] + proposed_tokens,
    }

    (HERE / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print(f"Wrote DSpine2 tiny fixture: {len(raw_weights)} tensors, proposed={proposed_tokens}")


if __name__ == "__main__":
    main()
