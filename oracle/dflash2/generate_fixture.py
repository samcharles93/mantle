#!/usr/bin/env python3
"""Generate tiny deterministic DFlash 2 sidecar oracle fixtures.

Creates:
- tiny-model/config.json: tiny DFlash2DraftModel config (vocab=256, hidden=128)
- tiny-model/model.safetensors: deterministic BF16 sidecar weights
- target_inputs.safetensors: synthetic target embeddings, lm_head, and taps
- expected.json: intermediate activation checksums, full tensors, and proposals
- golden.json: identical copy of expected.json for test runners

All weights in model.safetensors and target_embed/target_lm_head are rounded to
BF16 round-to-nearest-even; forward arithmetic runs in F32 on those BF16 values.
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

SEED = 20261229
PERTURB_SEED = 20261230

VOCAB = 256
HIDDEN = 128
INTERMEDIATE = 256
LAYERS = 2
HEADS = 4
KV_HEADS = 1
HEAD_DIM = 32
BLOCK_SIZE = 8
CONV_KERNEL_SIZE = 2
CONV_GROUP_SIZE = 16
SELECTOR_RANK = 32
SELECTOR_TOP_K = 16
MASK_TOKEN_ID = 255
NUM_TARGET_LAYERS = 4
TARGET_LAYER_IDS = [1, 3]
SLIDING_WINDOW = 64
ROPE_THETA = 250_000.0
RMS_NORM_EPS = 1e-5
CTX_LEN = 6
ANCHOR_TOKEN = 42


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


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(ms + eps)) * w32


def silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return x32 / (1.0 + np.exp(-x32))


def grouped_dynamic_conv2(
    x: np.ndarray,
    base_kernel: np.ndarray,
    dyn_w: np.ndarray,
    stage: int,
    group_size: int,
) -> np.ndarray:
    rows, hidden = x.shape
    groups = hidden // group_size
    out = np.zeros((rows, hidden), dtype=np.float32)
    b0 = base_kernel[stage, 0]
    b1 = base_kernel[stage, 1]
    for t in range(rows):
        d0 = np.repeat(dyn_w[t, stage, 0], group_size)
        d1 = np.repeat(dyn_w[t, stage, 1], group_size)
        prev = x[t - 1] if t > 0 else np.zeros(hidden, dtype=np.float32)
        out[t] = (b0 + d0) * x[t] + (b1 + d1) * prev
    return out


def apply_neox_rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    # x: [rows, heads, head_dim]
    _, _, head_dim = x.shape
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = (1.0 / (theta ** (2.0 * idx / head_dim))).astype(np.float32)
    freqs = positions[:, None].astype(np.float32) * inv_freq[None, :]
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(np.float32)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    shifted = x - mx
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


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
    taps_dim = len(TARGET_LAYER_IDS) * HIDDEN

    def mk_matrix(rows: int, cols: int, scale: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        std = scale if scale is not None else (1.0 / math.sqrt(cols))
        arr = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(std)
        return quantize_bf16(arr)

    def mk_norm(dim: int, base: float = 1.0, std: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
        arr = base + p_rng.standard_normal(dim, dtype=np.float32) * np.float32(std)
        return quantize_bf16(arr)

    def mk_base_kernel() -> tuple[np.ndarray, np.ndarray]:
        arr = np.zeros((2, 2, HIDDEN), dtype=np.float32)
        arr[:, 0, :] = 1.0 + p_rng.standard_normal((2, HIDDEN), dtype=np.float32) * 0.15
        arr[:, 1, :] = p_rng.standard_normal((2, HIDDEN), dtype=np.float32) * 0.20
        return quantize_bf16(arr)

    raw_weights: dict[str, tuple[str, np.ndarray]] = {}
    w: dict[str, np.ndarray] = {}

    def reg(name: str, pair: tuple[np.ndarray, np.ndarray]) -> None:
        u16, f32 = pair
        raw_weights[name] = ("BF16", u16)
        w[name] = f32

    reg("fc.weight", mk_matrix(HIDDEN, taps_dim))
    reg("hidden_norm.weight", mk_norm(HIDDEN))
    reg("norm.weight", mk_norm(HIDDEN))

    for l in range(LAYERS):
        p = f"layers.{l}."
        reg(p + "input_layernorm.weight", mk_norm(HIDDEN))
        reg(p + "post_attention_layernorm.weight", mk_norm(HIDDEN))
        reg(p + "attention_conv.base_kernel", mk_base_kernel())
        reg(p + "attention_conv.kernel_projection.weight", mk_matrix(4 * groups, HIDDEN, 0.08))
        reg(p + "self_attn.q_proj.weight", mk_matrix(HEADS * HEAD_DIM, HIDDEN))
        reg(p + "self_attn.k_proj.weight", mk_matrix(KV_HEADS * HEAD_DIM, HIDDEN))
        reg(p + "self_attn.v_proj.weight", mk_matrix(KV_HEADS * HEAD_DIM, HIDDEN))
        reg(p + "self_attn.o_proj.weight", mk_matrix(HIDDEN, HEADS * HEAD_DIM))
        reg(p + "self_attn.q_norm.weight", mk_norm(HEAD_DIM))
        reg(p + "self_attn.k_norm.weight", mk_norm(HEAD_DIM))
        reg(p + "mlp_conv.base_kernel", mk_base_kernel())
        reg(p + "mlp_conv.kernel_projection.weight", mk_matrix(4 * groups, HIDDEN, 0.08))
        reg(p + "mlp.gate_proj.weight", mk_matrix(INTERMEDIATE, HIDDEN))
        reg(p + "mlp.up_proj.weight", mk_matrix(INTERMEDIATE, HIDDEN))
        reg(p + "mlp.down_proj.weight", mk_matrix(HIDDEN, INTERMEDIATE))

    reg("candidate_selector.hidden_projection.weight", mk_matrix(SELECTOR_RANK, HIDDEN))
    reg("candidate_selector.predecessor_codebook", mk_matrix(VOCAB, SELECTOR_RANK, 0.25))
    reg("candidate_selector.successor_codebook", mk_matrix(VOCAB, SELECTOR_RANK, 0.25))

    # Synthetic target tables and taps.
    emb_u16, target_embed = mk_matrix(VOCAB, HIDDEN, 0.35)
    lm_u16, target_lm_head = mk_matrix(VOCAB, HIDDEN, 0.35)
    target_taps = (
        rng.standard_normal((len(TARGET_LAYER_IDS), CTX_LEN, HIDDEN), dtype=np.float32) * 0.5
    )

    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "draft_vocab_size": VOCAB,
        "max_position_embeddings": 256,
        "initializer_range": 0.02,
        "num_hidden_layers": LAYERS,
        "tie_word_embeddings": False,
        "intermediate_size": INTERMEDIATE,
        "hidden_act": "silu",
        "rms_norm_eps": RMS_NORM_EPS,
        "use_gemma_norm": False,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * LAYERS,
        "sliding_window": SLIDING_WINDOW,
        "use_sliding_window": True,
        "max_window_layers": LAYERS,
        "rope_theta": ROPE_THETA,
        "partial_rotary_factor": 1.0,
        "rope_scaling": {
            "rope_theta": ROPE_THETA,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "rope_parameters": {
            "rope_theta": ROPE_THETA,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "rope_is_neox_style": True,
        "is_neox_style": True,
        "attention_sink_bias": False,
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "block_size": BLOCK_SIZE,
        "num_target_layers": NUM_TARGET_LAYERS,
        "has_embed_tokens": False,
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "target_layer_ids": TARGET_LAYER_IDS,
            "num_target_layers": NUM_TARGET_LAYERS,
            "mask_token_id": MASK_TOKEN_ID,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "projector_type": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
    }

    (MODEL_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    write_safetensors(MODEL_DIR / "model.safetensors", raw_weights)
    write_safetensors(
        HERE / "target_inputs.safetensors",
        {
            "target_embed": ("BF16", emb_u16),
            "target_lm_head": ("BF16", lm_u16),
            "target_taps": ("F32", target_taps),
        },
    )

    # Forward execution.
    taps_cat = np.concatenate([target_taps[i] for i in range(len(TARGET_LAYER_IDS))], axis=-1)
    projected_target_hidden = rmsnorm(taps_cat @ w["fc.weight"].T, w["hidden_norm.weight"], RMS_NORM_EPS)

    block_tokens = [ANCHOR_TOKEN] + [MASK_TOKEN_ID] * (BLOCK_SIZE - 1)
    block_input = target_embed[block_tokens].copy()
    h = block_input.copy()

    prefix_pos = np.arange(CTX_LEN, dtype=np.int64)
    block_pos = np.arange(CTX_LEN, CTX_LEN + BLOCK_SIZE, dtype=np.int64)
    attn_scale = 1.0 / math.sqrt(HEAD_DIM)
    gqa_group = HEADS // KV_HEADS

    layer_records = []
    for l in range(LAYERS):
        p = f"layers.{l}."
        xn = rmsnorm(h, w[p + "input_layernorm.weight"], RMS_NORM_EPS)
        attn_dyn = (xn @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(
            BLOCK_SIZE, 2, 2, groups
        )
        xn_conv = grouped_dynamic_conv2(
            xn, w[p + "attention_conv.base_kernel"], attn_dyn, stage=0, group_size=CONV_GROUP_SIZE
        )

        # Prefix KV from target_hidden.
        k_pre = (projected_target_hidden @ w[p + "self_attn.k_proj.weight"].T).reshape(
            CTX_LEN, KV_HEADS, HEAD_DIM
        )
        k_pre = apply_neox_rope(rmsnorm(k_pre, w[p + "self_attn.k_norm.weight"], RMS_NORM_EPS), prefix_pos, ROPE_THETA)
        v_pre = (projected_target_hidden @ w[p + "self_attn.v_proj.weight"].T).reshape(
            CTX_LEN, KV_HEADS, HEAD_DIM
        )

        # Block QKV.
        q_blk = (xn_conv @ w[p + "self_attn.q_proj.weight"].T).reshape(BLOCK_SIZE, HEADS, HEAD_DIM)
        q_blk = apply_neox_rope(rmsnorm(q_blk, w[p + "self_attn.q_norm.weight"], RMS_NORM_EPS), block_pos, ROPE_THETA)
        k_blk = (xn_conv @ w[p + "self_attn.k_proj.weight"].T).reshape(BLOCK_SIZE, KV_HEADS, HEAD_DIM)
        k_blk = apply_neox_rope(rmsnorm(k_blk, w[p + "self_attn.k_norm.weight"], RMS_NORM_EPS), block_pos, ROPE_THETA)
        v_blk = (xn_conv @ w[p + "self_attn.v_proj.weight"].T).reshape(BLOCK_SIZE, KV_HEADS, HEAD_DIM)

        k_all = np.concatenate([k_pre, k_blk], axis=0)
        v_all = np.concatenate([v_pre, v_blk], axis=0)

        attn_ctx = np.zeros((BLOCK_SIZE, HEADS, HEAD_DIM), dtype=np.float32)
        total_kv = CTX_LEN + BLOCK_SIZE
        for r in range(BLOCK_SIZE):
            abs_q = CTX_LEN + r
            start_k = max(0, abs_q + 1 - SLIDING_WINDOW)
            end_k = CTX_LEN + r + 1
            for head in range(HEADS):
                kvh = head // gqa_group
                scores = (k_all[start_k:end_k, kvh, :] @ q_blk[r, head, :]) * attn_scale
                mx = np.max(scores)
                ex = np.exp(scores - mx)
                probs = ex / np.sum(ex)
                attn_ctx[r, head, :] = probs @ v_all[start_k:end_k, kvh, :]

        attn_out = attn_ctx.reshape(BLOCK_SIZE, HEADS * HEAD_DIM) @ w[p + "self_attn.o_proj.weight"].T
        attn_fin = grouped_dynamic_conv2(
            attn_out, w[p + "attention_conv.base_kernel"], attn_dyn, stage=1, group_size=CONV_GROUP_SIZE
        )
        post_attn = h + attn_fin

        mn = rmsnorm(post_attn, w[p + "post_attention_layernorm.weight"], RMS_NORM_EPS)
        mlp_dyn = (mn @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(
            BLOCK_SIZE, 2, 2, groups
        )
        mn_conv = grouped_dynamic_conv2(
            mn, w[p + "mlp_conv.base_kernel"], mlp_dyn, stage=0, group_size=CONV_GROUP_SIZE
        )
        mo = (
            silu(mn_conv @ w[p + "mlp.gate_proj.weight"].T) * (mn_conv @ w[p + "mlp.up_proj.weight"].T)
        ) @ w[p + "mlp.down_proj.weight"].T
        mlp_fin = grouped_dynamic_conv2(
            mo, w[p + "mlp_conv.base_kernel"], mlp_dyn, stage=1, group_size=CONV_GROUP_SIZE
        )
        h = post_attn + mlp_fin

        layer_records.append(
            {
                "layer": l,
                "attn_conv_prepare": tensor_summary(xn_conv),
                "attn_out": tensor_summary(attn_out),
                "attn_conv_finish": tensor_summary(attn_fin),
                "post_attn": tensor_summary(post_attn),
                "mlp_conv_prepare": tensor_summary(mn_conv),
                "mlp_out": tensor_summary(mo),
                "mlp_conv_finish": tensor_summary(mlp_fin),
                "output": tensor_summary(h),
            }
        )

    final_norm = rmsnorm(h, w["norm.weight"], RMS_NORM_EPS)
    h_prop = final_norm[1:]
    logits = h_prop @ target_lm_head.T
    h_sel = h_prop @ w["candidate_selector.hidden_projection.weight"].T

    # Top-16 candidate selection + sequential path selector.
    cand_ids = []
    unary_logits = []
    scores_all = []
    logprobs_all = []
    greedy_tokens = []
    greedy_logprobs = []
    cutoff_margins = []
    top1_margins = []

    pred = ANCHOR_TOKEN
    pred_cb = w["candidate_selector.predecessor_codebook"]
    succ_cb = w["candidate_selector.successor_codebook"]

    for pos in range(BLOCK_SIZE - 1):
        row = logits[pos]
        order = np.argsort(-row, kind="mergesort")
        top_idx = order[:SELECTOR_TOP_K]
        cutoff_margins.append(float(row[order[SELECTOR_TOP_K - 1]] - row[order[SELECTOR_TOP_K]]))
        u = row[top_idx]
        q_vec = pred_cb[pred] * h_sel[pos]
        sc = u + succ_cb[top_idx] @ q_vec
        lp = log_softmax(sc)

        sc_order = np.argsort(-sc, kind="mergesort")
        best_k = int(sc_order[0])
        second_k = int(sc_order[1])
        top1_margins.append(float(sc[best_k] - sc[second_k]))

        chosen = int(top_idx[best_k])
        cand_ids.append([int(x) for x in top_idx.tolist()])
        unary_logits.append([float(x) for x in u.tolist()])
        scores_all.append([float(x) for x in sc.tolist()])
        logprobs_all.append([float(x) for x in lp.tolist()])
        greedy_tokens.append(chosen)
        greedy_logprobs.append(float(lp[best_k]))
        pred = chosen

    min_cutoff = min(cutoff_margins)
    min_top1 = min(top1_margins)
    assert min_cutoff > 1e-4, f"ambiguous top-k cutoff margin: {min_cutoff}"
    assert min_top1 > 1e-4, f"ambiguous selector top-1 margin: {min_top1}"

    expected = {
        "fixture": "dflash2_tiny_bf16",
        "config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "block_size": BLOCK_SIZE,
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
            "target_layer_ids": TARGET_LAYER_IDS,
            "num_target_layers": NUM_TARGET_LAYERS,
            "mask_token_id": MASK_TOKEN_ID,
            "sliding_window": SLIDING_WINDOW,
            "rope_theta": ROPE_THETA,
            "rms_norm_eps": RMS_NORM_EPS,
            "ctx_len": CTX_LEN,
            "anchor_token": ANCHOR_TOKEN,
            "block_tokens": block_tokens,
        },
        "target_inputs": {
            "safetensors": "target_inputs.safetensors",
            "target_embed_sha256": hashlib.sha256(np.ascontiguousarray(target_embed, dtype=np.float32).tobytes()).hexdigest(),
            "target_lm_head_sha256": hashlib.sha256(np.ascontiguousarray(target_lm_head, dtype=np.float32).tobytes()).hexdigest(),
            "target_taps": tensor_summary(target_taps),
        },
        "intermediates": {
            "projected_target_hidden": tensor_summary(projected_target_hidden),
            "block_input": tensor_summary(block_input),
            "layers": layer_records,
            "final_norm": tensor_summary(final_norm),
            "h_sel": tensor_summary(h_sel),
        },
        "proposals": {
            "anchor": ANCHOR_TOKEN,
            "slots": BLOCK_SIZE - 1,
            "sequence_with_anchor": [ANCHOR_TOKEN] + greedy_tokens,
            "greedy_tokens": greedy_tokens,
            "candidate_ids": cand_ids,
            "unary_logits": unary_logits,
            "scores": scores_all,
            "logprobs": logprobs_all,
            "greedy_logprobs": greedy_logprobs,
            "min_topk_cutoff_margin": min_cutoff,
            "min_selector_top1_margin": min_top1,
        },
    }

    encoded = json.dumps(expected, indent=2) + "\n"
    (HERE / "expected.json").write_text(encoded)
    (HERE / "golden.json").write_text(encoded)
    print(f"Wrote DFlash2 tiny fixture: {len(raw_weights)} tensors, proposed={greedy_tokens}")


if __name__ == "__main__":
    main()
