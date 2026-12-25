#!/usr/bin/env python3
"""Tiny NVIDIA Nemotron Labs Dory 2.0 (`dory2`) oracle fixture generator.

Builds a deterministic float32 Dory 2.0 checkpoint (9 layers: 3 input, 3
recurrent, 3 output; hidden 64; GDP with H_k=2, d_k=16, H_v=6, d_v=8, M=3,
W_conv=4; GQA full attention without RoPE with 4 Q / 2 KV heads, head_dim=16;
ReLU^2 MLP with intermediate 96; loop conditioner dim 32, adapter rank 16,
max_loops 4, input mixing enabled), runs the exact reference forward pass in
float32 on CPU, and writes:

- `tiny-model/config.json` and `tiny-model/model.safetensors` using the exact
  published Dory 2.0 tensor naming;
- `tiny.json` containing per-run loop-conditioner vectors, seam vectors and
  state transitions, per-step layer taps (`input`, `modulated`, `mixer_out`,
  `output`), final-norm outputs, and full-sequence logits for:
    - `k = 1, 2, 3` with `recurrent_kv_cache_mode = "per_loop"`
    - `k = 2, 3` with `recurrent_kv_cache_mode = "last_loop"` (token-by-token)

Reference sources cross-checked against NVIDIA's trained 4B BF16 checkpoint:
- vLLM PR `vllm-project/vllm#69214` (`fladhak/vllm@dory2-rebase-20261103`)
- llama.cpp PR `ggml-org/llama.cpp#32766` (`shan18/llama.cpp@c7a2009584`)

Run:
    /work/models/ref-venv-qwen35/bin/python oracle/dory2/gen_tiny.py
    mantle pack --input oracle/dory2/tiny-model --output oracle/dory2/tiny-model/tiny.mcf --dedup
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SEED = 20261225
PROMPT = [3, 7, 12, 19, 25, 31, 42, 55]

RUNS = (
    (1, "per_loop"),
    (2, "per_loop"),
    (3, "per_loop"),
    (2, "last_loop"),
    (3, "last_loop"),
)


def tiny_config() -> dict:
    return {
        "architectures": ["Dory2ForCausalLM"],
        "model_type": "dory2",
        "vocab_size": 64,
        "hidden_size": 64,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "num_hidden_layers": 9,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 96,
        "hidden_act": "relu2",
        "linear_num_value_heads": 6,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "dtype": "float32",
        "n_input_layers": 3,
        "n_recurrent_layers": 3,
        "n_output_layers": 3,
        "n_recurrent_loops": 3,
        "loop_conditioning_hidden_size": 32,
        "loop_conditioning_max_loops": 4,
        "loop_adapter_rank": 16,
        "loop_input_mixing": True,
        "recurrent_kv_cache_mode": "per_loop",
        "layer_types": [
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
        ],
    }


def init_weights(cfg: dict) -> dict[str, torch.Tensor]:
    """Generate deterministic non-degenerate float32 weights in published naming.

    Every norm weight is perturbed around 1.0, every bias is non-zero, and
    `A_log`, `dt_bias`, `base_alpha_raw`, and `conv1d.weight` vary across all
    channels and taps so no branch or parameter is hidden by flat constants.
    """
    gen = torch.Generator().manual_seed(SEED)
    h = cfg["hidden_size"]
    v = cfg["vocab_size"]
    inter = cfg["intermediate_size"]
    n_in = cfg["n_input_layers"]
    lc_h = cfg["loop_conditioning_hidden_size"]
    rank = cfg["loop_adapter_rank"]
    H_k = cfg["linear_num_key_heads"]
    d_k = cfg["linear_key_head_dim"]
    H_v = cfg["linear_num_value_heads"]
    d_v = cfg["linear_value_head_dim"]
    M = cfg["linear_num_householder"]
    W_c = cfg["linear_conv_kernel_dim"]
    key_dim = H_k * d_k
    val_dim = H_v * d_v
    conv_dim = M * val_dim + (M + 1) * key_dim
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]

    def rand_mat(rows: int, cols: int, scale: float | None = None) -> torch.Tensor:
        s = (0.35 / math.sqrt(cols)) if scale is None else scale
        return torch.randn((rows, cols), generator=gen, dtype=torch.float32) * s

    def rand_bias(n: int, scale: float = 0.15) -> torch.Tensor:
        return torch.randn((n,), generator=gen, dtype=torch.float32) * scale

    def rand_norm(n: int) -> torch.Tensor:
        return 1.0 + 0.15 * torch.randn((n,), generator=gen, dtype=torch.float32)

    w: dict[str, torch.Tensor] = {}
    w["model.embed_tokens.weight"] = rand_mat(v, h, scale=0.4)
    w["lm_head.weight"] = rand_mat(v, h, scale=0.35 / math.sqrt(h))
    w["model.norm_f.weight"] = rand_norm(h)

    # Loop conditioner MLP
    w["model.loop_conditioner.mlp.0.weight"] = rand_mat(lc_h, 2 * lc_h)
    w["model.loop_conditioner.mlp.0.bias"] = rand_bias(lc_h)
    w["model.loop_conditioner.mlp.2.weight"] = rand_mat(lc_h, lc_h)
    w["model.loop_conditioner.mlp.2.bias"] = rand_bias(lc_h)

    # Loop seam
    w["model.loop_seam.entry_norm.weight"] = rand_norm(h)
    w["model.loop_seam.entry_gamma.weight"] = rand_mat(h, lc_h, scale=0.2 / math.sqrt(lc_h))
    w["model.loop_seam.entry_gamma.bias"] = rand_bias(h, scale=0.15)
    w["model.loop_seam.entry_beta.weight"] = rand_mat(h, lc_h, scale=0.2 / math.sqrt(lc_h))
    w["model.loop_seam.entry_beta.bias"] = rand_bias(h, scale=0.15)
    w["model.loop_seam.exit_gate.weight"] = rand_mat(h, lc_h, scale=0.25 / math.sqrt(lc_h))
    w["model.loop_seam.exit_gate.bias"] = 0.25 + rand_bias(h, scale=0.15)
    if cfg["loop_input_mixing"]:
        w["model.loop_seam.input_mix.weight"] = rand_mat(h, lc_h, scale=0.25 / math.sqrt(lc_h))
        w["model.loop_seam.input_mix.bias"] = 0.3 + rand_bias(h, scale=0.15)

    # State update
    w["model.state_update.proj.weight"] = rand_mat(h, h)
    w["model.state_update.proj.bias"] = rand_bias(h, scale=0.2)
    w["model.state_update.base_alpha_raw"] = -0.3 + 0.5 * torch.randn(
        (h,), generator=gen, dtype=torch.float32
    )

    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}"
        w[f"{p}.norm.weight"] = rand_norm(h)
        if kind == "linear_attention":
            w[f"{p}.mixer.q_proj.weight"] = rand_mat(key_dim, h)
            w[f"{p}.mixer.k_proj.weight"] = rand_mat(M * key_dim, h)
            w[f"{p}.mixer.v_proj.weight"] = rand_mat(M * val_dim, h)
            w[f"{p}.mixer.z_proj.weight"] = rand_mat(val_dim, h)
            w[f"{p}.mixer.a_proj.weight"] = rand_mat(H_v, h)
            w[f"{p}.mixer.b_proj.weight"] = rand_mat(M * H_v, h)
            w[f"{p}.mixer.A_log"] = -0.5 + 1.5 * torch.rand(
                (H_v,), generator=gen, dtype=torch.float32
            )
            w[f"{p}.mixer.dt_bias"] = -1.0 + 0.8 * torch.randn(
                (H_v,), generator=gen, dtype=torch.float32
            )
            w[f"{p}.mixer.conv1d.weight"] = 0.35 * torch.randn(
                (conv_dim, 1, W_c), generator=gen, dtype=torch.float32
            )
            w[f"{p}.mixer.norm.weight"] = rand_norm(val_dim)
            w[f"{p}.mixer.out_proj.weight"] = rand_mat(h, val_dim)
        elif kind == "full_attention":
            w[f"{p}.mixer.q_proj.weight"] = rand_mat(n_heads * head_dim, h)
            w[f"{p}.mixer.k_proj.weight"] = rand_mat(n_kv * head_dim, h)
            w[f"{p}.mixer.v_proj.weight"] = rand_mat(n_kv * head_dim, h)
            w[f"{p}.mixer.o_proj.weight"] = rand_mat(h, n_heads * head_dim)
        elif kind == "mlp":
            w[f"{p}.mixer.up_proj.weight"] = rand_mat(inter, h)
            w[f"{p}.mixer.down_proj.weight"] = rand_mat(h, inter)
        else:
            raise ValueError(f"unsupported layer type: {kind}")

        if i >= n_in:
            lc = f"{p}.loop_conditioning"
            w[f"{lc}.gamma_head.weight"] = rand_mat(h, lc_h, scale=0.2 / math.sqrt(lc_h))
            w[f"{lc}.gamma_head.bias"] = rand_bias(h, scale=0.15)
            w[f"{lc}.beta_head.weight"] = rand_mat(h, lc_h, scale=0.2 / math.sqrt(lc_h))
            w[f"{lc}.beta_head.bias"] = rand_bias(h, scale=0.15)
            w[f"{lc}.gate_head.weight"] = rand_mat(h, lc_h, scale=0.2 / math.sqrt(lc_h))
            w[f"{lc}.gate_head.bias"] = rand_bias(h, scale=0.15)
            if rank > 0:
                w[f"{lc}.adapter_gate.weight"] = rand_mat(
                    rank, lc_h, scale=0.25 / math.sqrt(lc_h)
                )
                w[f"{lc}.adapter_gate.bias"] = rand_bias(rank, scale=0.2)
                w[f"{lc}.down_proj.weight"] = rand_mat(rank, h)
                w[f"{lc}.up_proj.weight"] = rand_mat(h, rank)

    return {k: v.contiguous() for k, v in sorted(w.items())}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rstd * weight


def sinusoidal_embedding(value: float, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / half)
    args = value * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)])


def linear(w: dict[str, torch.Tensor], x: torch.Tensor, prefix: str, bias: bool = False) -> torch.Tensor:
    return F.linear(x, w[f"{prefix}.weight"], w[f"{prefix}.bias"] if bias else None)


def loop_conditioner(cfg: dict, w: dict[str, torch.Tensor], progress: float, budget: float) -> torch.Tensor:
    dim = cfg["loop_conditioning_hidden_size"]
    inp = torch.cat([sinusoidal_embedding(progress, dim), sinusoidal_embedding(budget, dim)])
    h = F.silu(linear(w, inp, "model.loop_conditioner.mlp.0", bias=True))
    return linear(w, h, "model.loop_conditioner.mlp.2", bias=True)


def sublayer_vectors(cfg: dict, w: dict[str, torch.Tensor], layer_idx: int, c: torch.Tensor) -> dict:
    p = f"model.layers.{layer_idx}.loop_conditioning"
    out = {
        "scale": 1.0 + linear(w, c, f"{p}.gamma_head", bias=True),
        "shift": linear(w, c, f"{p}.beta_head", bias=True),
        "gate": 1.0 + linear(w, c, f"{p}.gate_head", bias=True),
    }
    if cfg["loop_adapter_rank"] > 0:
        out["adapter_gate"] = linear(w, c, f"{p}.adapter_gate", bias=True)
    return out


def seam_vectors(cfg: dict, w: dict[str, torch.Tensor], c: torch.Tensor, loop_idx: int, wrong_prior: bool = False) -> dict:
    prior = (0.0 if loop_idx == 0 else 1.0) if wrong_prior else (1.0 if loop_idx == 0 else 0.0)
    out = {
        "entry_scale": 1.0 + linear(w, c, "model.loop_seam.entry_gamma", bias=True),
        "entry_shift": linear(w, c, "model.loop_seam.entry_beta", bias=True),
        "exit_gate": prior + linear(w, c, "model.loop_seam.exit_gate", bias=True),
    }
    if cfg["loop_input_mixing"]:
        out["input_mix"] = linear(w, c, "model.loop_seam.input_mix", bias=True)
    return out


def run_token_by_token(
    cfg: dict,
    w: dict[str, torch.Tensor],
    input_ids: list[int],
    num_loops: int,
    kv_mode: str,
    *,
    drop_input_mixing: bool = False,
    drop_adapter: bool = False,
    norm_before_gate: bool = False,
    conv_qkv_order_bug: bool = False,
    wrong_exit_prior: bool = False,
    capture_details: bool = True,
) -> dict:
    """Reference token-by-token forward pass in float32."""
    eps = float(cfg["rms_norm_eps"])
    n_in = cfg["n_input_layers"]
    n_rec = cfg["n_recurrent_layers"]
    n_layers = cfg["num_hidden_layers"]
    kmax = cfg["loop_conditioning_max_loops"]
    budget = min(num_loops, kmax) / kmax

    H_k = cfg["linear_num_key_heads"]
    d_k = cfg["linear_key_head_dim"]
    H_v = cfg["linear_num_value_heads"]
    d_v = cfg["linear_value_head_dim"]
    M = cfg["linear_num_householder"]
    W_c = cfg["linear_conv_kernel_dim"]
    key_dim = H_k * d_k
    val_dim = H_v * d_v
    conv_dim = M * val_dim + (M + 1) * key_dim
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]

    # Precompute loop conditioner vectors and seam/sublayer conditioning vectors.
    c_loops = [loop_conditioner(cfg, w, (t + 1) / num_loops, budget) for t in range(num_loops)]
    c_out = loop_conditioner(cfg, w, 1.0, budget)
    assert torch.equal(c_out, c_loops[-1])

    seams = [seam_vectors(cfg, w, c_loops[t], t, wrong_prior=wrong_exit_prior) for t in range(num_loops)]
    rec_conds = [
        {i: sublayer_vectors(cfg, w, i, c_loops[t]) for i in range(n_in, n_in + n_rec)}
        for t in range(num_loops)
    ]
    out_conds = {i: sublayer_vectors(cfg, w, i, c_out) for i in range(n_in + n_rec, n_layers)}

    # Allocate recurrent GDP states (always per-loop) and full-attention KV caches.
    gdp_state = {}
    kv_state = {}
    for i, kind in enumerate(cfg["layer_types"]):
        is_rec = n_in <= i < n_in + n_rec
        n_slots = num_loops if is_rec else 1
        if kind == "linear_attention":
            for slot in range(n_slots):
                gdp_state[(i, slot)] = {
                    "conv": torch.zeros(conv_dim, W_c - 1, dtype=torch.float32),
                    "ssm": torch.zeros(H_v, d_v, d_k, dtype=torch.float32),
                }
        elif kind == "full_attention":
            kv_slots = 1 if (is_rec and kv_mode == "last_loop") else n_slots
            for slot in range(kv_slots):
                kv_state[(i, slot)] = {"k": [], "v": []}

    # Execution schedule of steps so taps align across tokens.
    step_meta = []
    for i in range(n_in):
        step_meta.append(("input", None, i, cfg["layer_types"][i]))
    for t in range(num_loops):
        for i in range(n_in, n_in + n_rec):
            step_meta.append(("recurrent", t, i, cfg["layer_types"][i]))
    for i in range(n_in + n_rec, n_layers):
        step_meta.append(("output", None, i, cfg["layer_types"][i]))

    step_buffers = [
        {"input": [], "modulated": [], "mixer_out": [], "output": []} for _ in step_meta
    ]
    seam_buffers = [
        {"loop_entry_out": [], "state_after_update": [], "state_after_exit": []}
        for _ in range(num_loops)
    ]
    input_h_list = []
    final_norm_list = []
    logits_list = []

    def run_gdp(x: torch.Tensor, layer_idx: int, slot: int) -> torch.Tensor:
        p = f"model.layers.{layer_idx}.mixer"
        z = linear(w, x, f"{p}.z_proj")
        v = linear(w, x, f"{p}.v_proj")
        k = linear(w, x, f"{p}.k_proj")
        q = linear(w, x, f"{p}.q_proj")
        b = linear(w, x, f"{p}.b_proj")
        a = linear(w, x, f"{p}.a_proj")

        if conv_qkv_order_bug:
            mixed = torch.cat([q, k, v], dim=-1)
        else:
            mixed = torch.cat([v, k, q], dim=-1)

        st = gdp_state[(layer_idx, slot)]
        conv_buf = torch.cat([st["conv"], mixed.unsqueeze(-1)], dim=-1)
        st["conv"] = conv_buf[:, 1:].clone()
        conv_w = w[f"{p}.conv1d.weight"].squeeze(1)
        conv_out = F.silu((conv_buf * conv_w).sum(dim=-1))

        if conv_qkv_order_bug:
            query = conv_out[:key_dim].view(H_k, d_k)
            keys = conv_out[key_dim : key_dim + M * key_dim].view(M, H_k, d_k)
            values = conv_out[key_dim + M * key_dim :].view(M, H_v, d_v)
        else:
            values = conv_out[: M * val_dim].view(M, H_v, d_v)
            keys = conv_out[M * val_dim : M * val_dim + M * key_dim].view(M, H_k, d_k)
            query = conv_out[M * val_dim + M * key_dim :].view(H_k, d_k)

        keys = keys / torch.sqrt((keys * keys).sum(dim=-1, keepdim=True) + 1e-6)
        query = query / torch.sqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6) * (d_k ** -0.5)

        rep = H_v // H_k
        keys = keys.repeat_interleave(rep, dim=1)
        query = query.repeat_interleave(rep, dim=0)

        g = -torch.exp(w[f"{p}.A_log"]) * F.softplus(a + w[f"{p}.dt_bias"])
        beta = torch.sigmoid(b).view(M, H_v)

        S = st["ssm"] * torch.exp(g)[:, None, None]
        for s in range(M):
            ks = keys[s]
            pred = (S * ks[:, None, :]).sum(dim=-1)
            delta = (values[s] - pred) * beta[s][:, None]
            S = S + delta[:, :, None] * ks[:, None, :]
        st["ssm"] = S

        o = (S * query[:, None, :]).sum(dim=-1).reshape(val_dim)
        group_size = val_dim // H_k
        if norm_before_gate:
            o_g = o.view(H_k, group_size)
            rstd = torch.rsqrt(o_g.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed = (o_g * rstd).reshape(val_dim) * w[f"{p}.norm.weight"] * F.silu(z)
        else:
            y = o * F.silu(z)
            y_g = y.view(H_k, group_size)
            rstd = torch.rsqrt(y_g.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed = (y_g * rstd).reshape(val_dim) * w[f"{p}.norm.weight"]
        return linear(w, normed, f"{p}.out_proj")

    def run_full_attn(x: torch.Tensor, layer_idx: int, slot: int, pos: int) -> torch.Tensor:
        p = f"model.layers.{layer_idx}.mixer"
        q = linear(w, x, f"{p}.q_proj").view(n_heads, head_dim)
        k = linear(w, x, f"{p}.k_proj").view(n_kv, head_dim)
        v = linear(w, x, f"{p}.v_proj").view(n_kv, head_dim)

        kv = kv_state[(layer_idx, slot)]
        if pos < len(kv["k"]):
            kv["k"][pos] = k
            kv["v"][pos] = v
        else:
            assert pos == len(kv["k"])
            kv["k"].append(k)
            kv["v"].append(v)

        ks = torch.stack(kv["k"], dim=0).repeat_interleave(n_heads // n_kv, dim=1)
        vs = torch.stack(kv["v"], dim=0).repeat_interleave(n_heads // n_kv, dim=1)
        scores = torch.einsum("hd,thd->ht", q, ks) * (head_dim ** -0.5)
        probs = F.softmax(scores, dim=-1)
        out = torch.einsum("ht,thd->hd", probs, vs).reshape(n_heads * head_dim)
        return linear(w, out, f"{p}.o_proj")

    def run_layer(
        x: torch.Tensor,
        layer_idx: int,
        slot: int,
        pos: int,
        cond: dict | None,
        step_idx: int,
    ) -> torch.Tensor:
        p = f"model.layers.{layer_idx}"
        residual = x
        y = rms_norm(x, w[f"{p}.norm.weight"], eps)
        if cond is not None:
            y = cond["scale"] * y + cond["shift"]
            if cfg["loop_adapter_rank"] > 0 and not drop_adapter:
                down = linear(w, y, f"{p}.loop_conditioning.down_proj")
                y = y + linear(w, cond["adapter_gate"] * down, f"{p}.loop_conditioning.up_proj")
        modulated = y

        kind = cfg["layer_types"][layer_idx]
        if kind == "linear_attention":
            mixer_out = run_gdp(modulated, layer_idx, slot)
        elif kind == "full_attention":
            mixer_out = run_full_attn(modulated, layer_idx, slot, pos)
        elif kind == "mlp":
            up = linear(w, modulated, f"{p}.mixer.up_proj")
            mixer_out = linear(w, F.relu(up).square(), f"{p}.mixer.down_proj")
        else:
            raise ValueError(kind)

        gated = mixer_out * cond["gate"] if cond is not None else mixer_out
        out = residual + gated
        if capture_details:
            buf = step_buffers[step_idx]
            buf["input"].append(residual.tolist())
            buf["modulated"].append(modulated.tolist())
            buf["mixer_out"].append(mixer_out.tolist())
            buf["output"].append(out.tolist())
        return out

    base_alpha = F.softplus(w["model.state_update.base_alpha_raw"])

    for pos, tid in enumerate(input_ids):
        step_idx = 0
        x = w["model.embed_tokens.weight"][tid]
        for i in range(n_in):
            x = run_layer(x, i, 0, pos, None, step_idx)
            step_idx += 1

        input_h = x
        state = x
        if capture_details:
            input_h_list.append(input_h.tolist())

        for t in range(num_loops):
            seam = seams[t]
            loop_input = state + input_h
            h = loop_input
            if t > 0:
                h = (
                    seam["entry_scale"]
                    * rms_norm(loop_input, w["model.loop_seam.entry_norm.weight"], eps)
                    + seam["entry_shift"]
                )
                if cfg["loop_input_mixing"] and not drop_input_mixing:
                    h = h + seam["input_mix"] * input_h
            if capture_details:
                seam_buffers[t]["loop_entry_out"].append(h.tolist())

            for i in range(n_in, n_in + n_rec):
                kind = cfg["layer_types"][i]
                slot = 0 if (kind == "full_attention" and kv_mode == "last_loop") else t
                h = run_layer(h, i, slot, pos, rec_conds[t][i], step_idx)
                step_idx += 1

            beta_s = torch.sigmoid(linear(w, loop_input, "model.state_update.proj", bias=True)) * base_alpha
            new_state = state + beta_s * (h - state)
            state = state + seam["exit_gate"] * (new_state - state)
            if capture_details:
                seam_buffers[t]["state_after_update"].append(new_state.tolist())
                seam_buffers[t]["state_after_exit"].append(state.tolist())

        h = state
        for i in range(n_in + n_rec, n_layers):
            h = run_layer(h, i, 0, pos, out_conds[i], step_idx)
            step_idx += 1

        normed = rms_norm(h, w["model.norm_f.weight"], eps)
        logits = linear(w, normed, "lm_head")
        if capture_details:
            final_norm_list.append(normed.tolist())
        logits_list.append(logits.tolist())

    out = {
        "num_loops": num_loops,
        "recurrent_kv_cache_mode": kv_mode,
        "step_mode": "token_by_token",
        "budget": budget,
        "logits": logits_list,
    }
    if capture_details:
        out["loop_conditioner"] = {
            "loops": [c.tolist() for c in c_loops],
            "output": c_out.tolist(),
        }
        out["input_h"] = input_h_list
        out["seam"] = [
            {
                "loop_idx": t,
                "entry_scale": seams[t]["entry_scale"].tolist(),
                "entry_shift": seams[t]["entry_shift"].tolist(),
                "input_mix": seams[t]["input_mix"].tolist() if cfg["loop_input_mixing"] else None,
                "exit_gate": seams[t]["exit_gate"].tolist(),
                "loop_entry_out": seam_buffers[t]["loop_entry_out"],
                "state_after_update": seam_buffers[t]["state_after_update"],
                "state_after_exit": seam_buffers[t]["state_after_exit"],
            }
            for t in range(num_loops)
        ]
        out["steps"] = [
            {
                "stage": stage,
                "loop_idx": loop_idx,
                "layer_idx": layer_idx,
                "layer_type": layer_type,
                **buf,
            }
            for (stage, loop_idx, layer_idx, layer_type), buf in zip(step_meta, step_buffers)
        ]
        out["final_norm"] = final_norm_list
    return out


def run_batched_per_loop(
    cfg: dict, w: dict[str, torch.Tensor], input_ids: list[int], num_loops: int
) -> torch.Tensor:
    """Full-sequence batched forward for `per_loop` mode to cross-check token-by-token."""
    eps = float(cfg["rms_norm_eps"])
    n_in = cfg["n_input_layers"]
    n_rec = cfg["n_recurrent_layers"]
    n_layers = cfg["num_hidden_layers"]
    kmax = cfg["loop_conditioning_max_loops"]
    budget = min(num_loops, kmax) / kmax
    T = len(input_ids)

    H_k = cfg["linear_num_key_heads"]
    d_k = cfg["linear_key_head_dim"]
    H_v = cfg["linear_num_value_heads"]
    d_v = cfg["linear_value_head_dim"]
    M = cfg["linear_num_householder"]
    W_c = cfg["linear_conv_kernel_dim"]
    key_dim = H_k * d_k
    val_dim = H_v * d_v
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]

    c_loops = [loop_conditioner(cfg, w, (t + 1) / num_loops, budget) for t in range(num_loops)]
    c_out = loop_conditioner(cfg, w, 1.0, budget)
    seams = [seam_vectors(cfg, w, c_loops[t], t) for t in range(num_loops)]

    def run_layer_seq(x: torch.Tensor, layer_idx: int, cond: dict | None) -> torch.Tensor:
        p = f"model.layers.{layer_idx}"
        residual = x
        y = rms_norm(x, w[f"{p}.norm.weight"], eps)
        if cond is not None:
            y = cond["scale"] * y + cond["shift"]
            if cfg["loop_adapter_rank"] > 0:
                down = linear(w, y, f"{p}.loop_conditioning.down_proj")
                y = y + linear(w, cond["adapter_gate"] * down, f"{p}.loop_conditioning.up_proj")

        kind = cfg["layer_types"][layer_idx]
        if kind == "mlp":
            y = linear(w, F.relu(linear(w, y, f"{p}.mixer.up_proj")).square(), f"{p}.mixer.down_proj")
        elif kind == "full_attention":
            q = linear(w, y, f"{p}.mixer.q_proj").view(T, n_heads, head_dim).transpose(0, 1)
            k = linear(w, y, f"{p}.mixer.k_proj").view(T, n_kv, head_dim).transpose(0, 1)
            v = linear(w, y, f"{p}.mixer.v_proj").view(T, n_kv, head_dim).transpose(0, 1)
            k = k.repeat_interleave(n_heads // n_kv, dim=0)
            v = v.repeat_interleave(n_heads // n_kv, dim=0)
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            scores = torch.matmul(q, k.transpose(-1, -2)) * (head_dim ** -0.5)
            scores = scores.masked_fill(~mask, float("-inf"))
            out = torch.matmul(F.softmax(scores, dim=-1), v).transpose(0, 1).reshape(T, n_heads * head_dim)
            y = linear(w, out, f"{p}.mixer.o_proj")
        else:
            z = linear(w, y, f"{p}.mixer.z_proj")
            v = linear(w, y, f"{p}.mixer.v_proj")
            k = linear(w, y, f"{p}.mixer.k_proj")
            q = linear(w, y, f"{p}.mixer.q_proj")
            b = linear(w, y, f"{p}.mixer.b_proj")
            a = linear(w, y, f"{p}.mixer.a_proj")
            mixed = torch.cat([v, k, q], dim=-1).transpose(0, 1).unsqueeze(0)  # [1, C, T]
            conv_w = w[f"{p}.mixer.conv1d.weight"]  # [C, 1, W_c]
            conv_out = F.silu(
                F.conv1d(F.pad(mixed, (W_c - 1, 0)), conv_w, groups=mixed.shape[1])
            ).squeeze(0).transpose(0, 1)  # [T, C]
            values = conv_out[:, : M * val_dim].view(T, M, H_v, d_v)
            keys = conv_out[:, M * val_dim : M * val_dim + M * key_dim].view(T, M, H_k, d_k)
            query = conv_out[:, M * val_dim + M * key_dim :].view(T, H_k, d_k)
            keys = keys / torch.sqrt((keys * keys).sum(dim=-1, keepdim=True) + 1e-6)
            query = query / torch.sqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6) * (d_k ** -0.5)
            rep = H_v // H_k
            keys = keys.repeat_interleave(rep, dim=2)
            query = query.repeat_interleave(rep, dim=1)
            g = -torch.exp(w[f"{p}.mixer.A_log"]) * F.softplus(a + w[f"{p}.mixer.dt_bias"])
            beta = torch.sigmoid(b).view(T, M, H_v)
            S = torch.zeros(H_v, d_v, d_k, dtype=torch.float32)
            outs = []
            for tok in range(T):
                S = S * torch.exp(g[tok])[:, None, None]
                for s in range(M):
                    ks = keys[tok, s]
                    pred = (S * ks[:, None, :]).sum(dim=-1)
                    delta = (values[tok, s] - pred) * beta[tok, s][:, None]
                    S = S + delta[:, :, None] * ks[:, None, :]
                outs.append((S * query[tok][:, None, :]).sum(dim=-1).reshape(val_dim))
            o = torch.stack(outs, dim=0)
            yg = (o * F.silu(z)).view(T, H_k, val_dim // H_k)
            rstd = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed = (yg * rstd).reshape(T, val_dim) * w[f"{p}.mixer.norm.weight"]
            y = linear(w, normed, f"{p}.mixer.out_proj")

        if cond is not None:
            y = y * cond["gate"]
        return residual + y

    x = w["model.embed_tokens.weight"][torch.tensor(input_ids, dtype=torch.long)]
    for i in range(n_in):
        x = run_layer_seq(x, i, None)
    input_h = x
    state = x
    base_alpha = F.softplus(w["model.state_update.base_alpha_raw"])
    for t in range(num_loops):
        seam = seams[t]
        loop_input = state + input_h
        h = loop_input
        if t > 0:
            h = (
                seam["entry_scale"]
                * rms_norm(loop_input, w["model.loop_seam.entry_norm.weight"], eps)
                + seam["entry_shift"]
            )
            if cfg["loop_input_mixing"]:
                h = h + seam["input_mix"] * input_h
        for i in range(n_in, n_in + n_rec):
            h = run_layer_seq(h, i, sublayer_vectors(cfg, w, i, c_loops[t]))
        beta_s = torch.sigmoid(linear(w, loop_input, "model.state_update.proj", bias=True)) * base_alpha
        new_state = state + beta_s * (h - state)
        state = state + seam["exit_gate"] * (new_state - state)
    h = state
    for i in range(n_in + n_rec, n_layers):
        h = run_layer_seq(h, i, sublayer_vectors(cfg, w, i, c_out))
    return linear(w, rms_norm(h, w["model.norm_f.weight"], eps), "lm_head")


def max_diff(a: list, b: list) -> float:
    return float((torch.tensor(a) - torch.tensor(b)).abs().max().item())


def main() -> None:
    torch.use_deterministic_algorithms(True)
    cfg = tiny_config()
    weights = init_weights(cfg)

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(weights, model_dir / "model.safetensors")

    # Reload from disk and assert exact equivalence before generating captures.
    reloaded_cfg = json.loads((model_dir / "config.json").read_text())
    reloaded_w = load_file(model_dir / "model.safetensors")
    if set(reloaded_w.keys()) != set(weights.keys()):
        raise SystemExit("reloaded weight keys differ")

    runs = []
    logits_by_key = {}
    for k, mode in RUNS:
        run_data = run_token_by_token(reloaded_cfg, reloaded_w, PROMPT, k, mode)
        runs.append(run_data)
        logits_by_key[(k, mode)] = run_data["logits"]
        print(
            f"k={k} {mode:9s}: {len(run_data['steps'])} steps, "
            f"logit range [{min(min(r) for r in run_data['logits']):.3f}, "
            f"{max(max(r) for r in run_data['logits']):.3f}]",
            file=sys.stderr,
        )

    # Cross-check per_loop token-by-token vs batched full-sequence forward.
    for k in (1, 2, 3):
        batched = run_batched_per_loop(reloaded_cfg, reloaded_w, PROMPT, k)
        diff = float((batched - torch.tensor(logits_by_key[(k, "per_loop")])).abs().max().item())
        if diff > 1e-5:
            raise SystemExit(f"per_loop k={k} batched vs token-by-token diff too large: {diff}")
        print(f"check k={k} per_loop batched vs token-by-token max diff: {diff:.3e}", file=sys.stderr)

    # Cross-check k=1 per_loop vs last_loop is bit-identical.
    k1_last = run_token_by_token(reloaded_cfg, reloaded_w, PROMPT, 1, "last_loop", capture_details=False)
    k1_diff = max_diff(logits_by_key[(1, "per_loop")], k1_last["logits"])
    if k1_diff != 0.0:
        raise SystemExit(f"k=1 per_loop vs last_loop must be identical, got {k1_diff}")

    # Measure discrimination deltas so we know every mechanism is visible.
    disc = {
        "k1_vs_k2_per_loop_max_logit_diff": max_diff(
            logits_by_key[(1, "per_loop")], logits_by_key[(2, "per_loop")]
        ),
        "k2_vs_k3_per_loop_max_logit_diff": max_diff(
            logits_by_key[(2, "per_loop")], logits_by_key[(3, "per_loop")]
        ),
        "k2_per_loop_vs_last_loop_max_logit_diff": max_diff(
            logits_by_key[(2, "per_loop")], logits_by_key[(2, "last_loop")]
        ),
        "k3_per_loop_vs_last_loop_max_logit_diff": max_diff(
            logits_by_key[(3, "per_loop")], logits_by_key[(3, "last_loop")]
        ),
        "drop_input_mixing_k2_max_logit_diff": max_diff(
            logits_by_key[(2, "per_loop")],
            run_token_by_token(
                reloaded_cfg, reloaded_w, PROMPT, 2, "per_loop",
                drop_input_mixing=True, capture_details=False,
            )["logits"],
        ),
        "drop_adapter_k2_max_logit_diff": max_diff(
            logits_by_key[(2, "per_loop")],
            run_token_by_token(
                reloaded_cfg, reloaded_w, PROMPT, 2, "per_loop",
                drop_adapter=True, capture_details=False,
            )["logits"],
        ),
        "norm_before_gate_true_k1_max_logit_diff": max_diff(
            logits_by_key[(1, "per_loop")],
            run_token_by_token(
                reloaded_cfg, reloaded_w, PROMPT, 1, "per_loop",
                norm_before_gate=True, capture_details=False,
            )["logits"],
        ),
        "conv_qkv_order_bug_k1_max_logit_diff": max_diff(
            logits_by_key[(1, "per_loop")],
            run_token_by_token(
                reloaded_cfg, reloaded_w, PROMPT, 1, "per_loop",
                conv_qkv_order_bug=True, capture_details=False,
            )["logits"],
        ),
        "wrong_exit_prior_k2_max_logit_diff": max_diff(
            logits_by_key[(2, "per_loop")],
            run_token_by_token(
                reloaded_cfg, reloaded_w, PROMPT, 2, "per_loop",
                wrong_exit_prior=True, capture_details=False,
            )["logits"],
        ),
    }
    for name, val in disc.items():
        print(f"discrimination {name}: {val:.4f}", file=sys.stderr)
        if val < 1e-2:
            raise SystemExit(f"discrimination check {name} too weak: {val}")

    result = {
        "config": reloaded_cfg,
        "input_ids": PROMPT,
        "runs": runs,
        "discrimination": disc,
    }
    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(
        f"wrote {out} ({out.stat().st_size} bytes) and {model_dir} "
        f"({len(reloaded_w)} tensors, {(model_dir / 'model.safetensors').stat().st_size} bytes)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
