#!/usr/bin/env python3
"""Tiny ZAYA1.5-8B-Diffusion oracle fixture generator.

Builds a small float32 `ZayaForCausalLM` (3 layers: hybrid, hybrid_sliding,
hybrid; hidden 32; 4 Q / 2 KV heads; head_dim 8; partial_rotary_factor 0.5;
4 experts + 1 skip expert; router_hidden_size 16; CCA 2x2) plus deterministic
diffusion draft heads (`diffusion_output_layer.weight`,
`diffusion_markov_head.w1`, `diffusion_markov_head.w2`), perturbs every
init-flat parameter (`qk_norm.temp`, norms, residual scales/biases,
`router_states_scale`, `balancing_biases`), verifies that at least one token
triggers the skip expert, and writes:

- `oracle/zaya/tiny-model/config.json`
- `oracle/zaya/tiny-model/model.safetensors`
- `oracle/zaya/tiny.json`

Run with a venv holding transformers >= 5.22 (`ZayaForCausalLM`):

    /work/models/ref-venv-qwen35/bin/python oracle/zaya/gen_tiny.py
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import ZayaConfig, ZayaForCausalLM

SEED = 20261217
PERTURB_SEED = 20261218
DRAFT_SEED = 20261219

PROMPT_IDS = [2, 7, 13, 19, 5, 29, 11, 37]
GREEDY_STEPS = 6
MASK_TOKEN_ID = 4
BLOCK_SIZE = 6
MARKOV_RANK = 8
SLIDING_WINDOW = 4


def tiny_config() -> ZayaConfig:
    return ZayaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=24,
        num_experts=4,
        num_experts_per_tok=1,
        router_hidden_size=16,
        cca_time0=2,
        cca_time1=2,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        initializer_range=0.15,
        tie_word_embeddings=True,
        attention_bias=False,
        lm_head_bias=False,
        max_position_embeddings=64,
        layer_types=["hybrid", "hybrid_sliding", "hybrid"],
        sliding_window=SLIDING_WINDOW,
        partial_rotary_factor=0.5,
        rope_theta=5_000_000.0,
        rope_parameters={
            "hybrid": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 5_000_000.0,
                "rope_type": "default",
            },
            "hybrid_sliding": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 10_000.0,
                "rope_type": "default",
            },
        },
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        attn_implementation="eager",
    )


def perturb_learned_constants(model: ZayaForCausalLM) -> None:
    """Perturb all parameters that `_init_weights` leaves constant (0 or 1)."""
    gen = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".weight") and ("norm" in name):
                p.mul_(1.0 + 0.15 * torch.randn(p.shape, generator=gen))
            elif name.endswith("_scale") or name.endswith("states_scale"):
                p.mul_(1.0 + 0.15 * torch.randn(p.shape, generator=gen))
            elif name.endswith("_bias") and "balancing" not in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=gen))
            elif name.endswith("qk_norm.temp"):
                # `_init_weights` zeros `temp`; set wide per-KV-head scales so
                # dropping `temp` moves logits far above the parity gate.
                p.copy_(torch.tensor([0.25, 2.75], dtype=torch.float32))
            elif name.endswith(".bias"):
                p.copy_(0.15 * torch.randn(p.shape, generator=gen))
        for name, b in model.named_buffers():
            if name.endswith("balancing_biases"):
                noise = 0.25 * torch.randn(b.shape, generator=gen, dtype=torch.float32)
                # Keep skip class competitive on layer 1 so a mix of tokens skip and route.
                if ".layers.1." in name:
                    noise[-1] = 0.08
                    noise[:-1] = torch.tensor([-0.05, 0.05, -0.02, 0.03])
                else:
                    noise[-1] = -0.35
                b.copy_(noise)


def tensor_list(t: torch.Tensor):
    return t.detach().to(torch.float32).cpu().tolist()


def reference_canvas(
    model: ZayaForCausalLM,
    prompt_ids: torch.Tensor,
    mask_token_id: int,
    block_size: int,
) -> torch.Tensor:
    """Reference float32 bidirectional canvas pass anchored at prompt_ids[-1].

    Runs the prompt causally to build per-layer KV + CCA anchor state, then
    runs `block_size` mask tokens at positions `[P .. P + block_size)` with:
    - CCA continuing causally from the anchor's conv & delayed-V state,
    - attention attending causally to `[window_start .. P)` and bidirectionally
      among all `block_size` canvas positions.
    Returns final-normed canvas hidden states `[block_size, hidden]`.
    """
    cfg = model.config
    P = prompt_ids.shape[1]
    C = block_size
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    group = n_q // n_kv
    scale = head_dim**-0.5

    # Run prompt layer-by-layer to capture exact prefix KV and CCA anchor state.
    with torch.no_grad():
        p_h = model.model.embed_tokens(prompt_ids)
        p_h = ((p_h + model.model.input_hidden_states_bias) * model.model.input_hidden_states_scale).to(
            torch.float32
        )
        c_ids = torch.full((1, C), mask_token_id, dtype=torch.long)
        c_h = model.model.embed_tokens(c_ids)
        c_h = ((c_h + model.model.input_hidden_states_bias) * model.model.input_hidden_states_scale).to(
            torch.float32
        )

        p_pos = torch.arange(P, dtype=torch.long).unsqueeze(0)
        c_pos = torch.arange(P, P + C, dtype=torch.long).unsqueeze(0)

        p_router_prev = None
        c_router_prev = None

        for idx, layer in enumerate(model.model.layers):
            layer_type = cfg.layer_types[idx]
            p_cos, p_sin = model.model.rotary_emb(p_h, p_pos, layer_type)
            c_cos, c_sin = model.model.rotary_emb(c_h, c_pos, layer_type)

            # --- Prefix step ---
            p_res = p_h
            p_norm = layer.input_layernorm(p_res)
            qkv = layer.self_attn.qkv_proj
            # Capture raw qk and delayed_v for anchor continuation.
            pq_raw = qkv.q_proj(p_norm)
            pk_raw = qkv.k_proj(p_norm)
            pqk_raw = torch.cat([pq_raw, pk_raw], dim=-1)  # [1, P, qk_dim]
            pv_del_raw = qkv.v_proj_delayed(p_norm)  # [1, P, kv_dim//2]

            pq, pk, pv = qkv(p_norm, cache=None, conv_mask=None)
            pq, pk = layer.self_attn.qk_norm(pq, pk)
            pq = pq.transpose(1, 2)
            pk = pk.transpose(1, 2)
            pv = pv.transpose(1, 2)
            from transformers.models.zaya.modeling_zaya import apply_rotary_pos_emb, repeat_kv

            pq, pk = apply_rotary_pos_emb(pq, pk, p_cos, p_sin)

            # Causal (or sliding) mask for prefix.
            pk_rep = repeat_kv(pk, group)
            pv_rep = repeat_kv(pv, group)
            p_scores = torch.matmul(pq, pk_rep.transpose(2, 3)) * scale
            p_mask = torch.full((P, P), float("-inf"))
            for i in range(P):
                lo = max(0, i - (SLIDING_WINDOW - 1)) if layer_type == "hybrid_sliding" else 0
                p_mask[i, lo : i + 1] = 0.0
            p_attn = F.softmax(p_scores + p_mask[None, None, :, :], dim=-1)
            p_out = torch.matmul(p_attn, pv_rep).transpose(1, 2).reshape(1, P, -1)
            p_out = layer.self_attn.o_proj(p_out)
            p_res = layer.post_attention_residual_scale(p_out, p_res)
            p_mlp_in = layer.post_attention_layernorm(p_res)
            p_mlp_out, p_router_prev = layer.mlp(p_mlp_in, p_router_prev)
            p_h = layer.post_mlp_residual_scale(p_mlp_out, p_res)

            # --- Canvas step continuing from anchor (last conv_kernel_size prefix tokens) ---
            c_res = c_h
            c_norm = layer.input_layernorm(c_res)
            cq_raw = qkv.q_proj(c_norm)
            ck_raw = qkv.k_proj(c_norm)
            cqk_raw = torch.cat([cq_raw, ck_raw], dim=-1)  # [1, C, qk_dim]

            # Residual Q/K
            c_qres = cq_raw.view(1, C, n_q, head_dim)
            c_kres = ck_raw.view(1, C, n_kv, head_dim).transpose(1, 2)
            c_kres = repeat_kv(c_kres, group).transpose(1, 2)
            c_qres = (c_qres + c_kres) * 0.5
            c_kres = c_qres.view(1, C, n_kv, group, head_dim).mean(dim=-2)

            # Prepend anchor's last `conv_kernel_size` raw qk states before conv
            klen = qkv.conv_kernel_size
            hist = pqk_raw[:, -klen:, :] if P >= klen else F.pad(pqk_raw, (0, 0, klen - P, 0))
            conv_in = torch.cat([hist, cqk_raw], dim=1).transpose(1, 2)
            conv_out = qkv.conv_qk_grouped(qkv.conv_qk_depthwise(conv_in)).transpose(1, 2)
            q_dim = n_q * head_dim
            cq = conv_out[..., :q_dim].view(1, C, n_q, head_dim) + c_qres
            ck = conv_out[..., q_dim:].view(1, C, n_kv, head_dim) + c_kres

            # Delayed V starting from anchor's delayed V
            cv_cur = qkv.v_proj_current(c_norm)
            cv_del_all = qkv.v_proj_delayed(c_norm)
            cv_del = torch.cat([pv_del_raw[:, -1:, :], cv_del_all[:, :-1, :]], dim=1)
            cv = torch.cat([cv_cur, cv_del], dim=-1).view(1, C, n_kv, head_dim)

            cq, ck = layer.self_attn.qk_norm(cq, ck)
            cq = cq.transpose(1, 2)
            ck = ck.transpose(1, 2)
            cv = cv.transpose(1, 2)
            cq, ck = apply_rotary_pos_emb(cq, ck, c_cos, c_sin)

            # Concatenate prefix KV + canvas KV; attend prefix[lo..P] + all canvas[0..C]
            all_k = repeat_kv(torch.cat([pk, ck], dim=2), group)
            all_v = repeat_kv(torch.cat([pv, cv], dim=2), group)
            c_scores = torch.matmul(cq, all_k.transpose(2, 3)) * scale
            c_mask = torch.full((C, P + C), float("-inf"))
            for r in range(C):
                pos = P + r
                lo = max(0, pos - (SLIDING_WINDOW - 1)) if layer_type == "hybrid_sliding" else 0
                if lo < P:
                    c_mask[r, lo:P] = 0.0
                c_mask[r, P : P + C] = 0.0
            c_attn = F.softmax(c_scores + c_mask[None, None, :, :], dim=-1)
            c_out = torch.matmul(c_attn, all_v).transpose(1, 2).reshape(1, C, -1)
            c_out = layer.self_attn.o_proj(c_out)
            c_res = layer.post_attention_residual_scale(c_out, c_res)
            c_mlp_in = layer.post_attention_layernorm(c_res)
            c_mlp_out, c_router_prev = layer.mlp(c_mlp_in, c_router_prev)
            c_h = layer.post_mlp_residual_scale(c_mlp_out, c_res)

        c_normed = model.model.norm(c_h).squeeze(0)
        return c_normed


def main() -> None:
    torch.manual_seed(SEED)
    cfg = tiny_config()
    model = ZayaForCausalLM(cfg).to(torch.float32).eval()
    perturb_learned_constants(model)

    prompt = torch.tensor([PROMPT_IDS], dtype=torch.long)

    # Capture per-layer outputs and router decisions.
    layer_outputs = []
    router_decisions = []
    handles = []

    for idx, layer in enumerate(model.model.layers):
        def make_layer_hook():
            def hook(_m, _args, out):
                h = out[0] if isinstance(out, tuple) else out
                layer_outputs.append(tensor_list(h.squeeze(0)))
            return hook

        def make_router_hook(layer_idx):
            def hook(_m, _args, out):
                logits, probs, indices, _next_state = out
                router_decisions.append({
                    "layer": layer_idx,
                    "logits": tensor_list(logits),
                    "probs": tensor_list(probs.squeeze(-1)),
                    "indices": indices.squeeze(-1).tolist(),
                })
            return hook

        handles.append(layer.register_forward_hook(make_layer_hook()))
        handles.append(layer.mlp.gate.register_forward_hook(make_router_hook(idx)))

    with torch.no_grad():
        out = model(input_ids=prompt, use_cache=False)
    for h in handles:
        h.remove()

    # Check skip-expert coverage: in modeling_zaya.py skip_expert zeroes prob & sets index to 0.
    skip_hits = sum(
        1
        for entry in router_decisions
        for p in entry["probs"]
        if p == 0.0
    )
    assert skip_hits >= 1, "expected at least one skip-expert hit in tiny oracle"

    # Greedy continuation (reference AR tokens).
    seq = list(PROMPT_IDS)
    greedy = []
    with torch.no_grad():
        for _ in range(GREEDY_STEPS):
            step_out = model(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False)
            nxt = int(step_out.logits[0, -1].argmax().item())
            greedy.append(nxt)
            seq.append(nxt)

    # Reference bidirectional canvas + draft heads.
    canvas_hidden = reference_canvas(model, prompt, MASK_TOKEN_ID, BLOCK_SIZE)

    # Seed `diff_out_w` and `markov` so greedy drafting accepts at least one
    # draft token while still having a strong Markov contribution.
    dgen = torch.Generator().manual_seed(DRAFT_SEED)
    diff_out_w = (
        model.model.embed_tokens.weight.detach().to(torch.float32)
        + 0.05 * torch.randn((cfg.vocab_size, cfg.hidden_size), generator=dgen)
    ).to(torch.float32)
    markov_w1 = (0.2 * torch.randn((cfg.vocab_size, MARKOV_RANK), generator=dgen)).to(torch.float32)
    markov_w2 = (0.2 * torch.randn((MARKOV_RANK, cfg.vocab_size), generator=dgen)).to(torch.float32)
    # Give the Markov head a clean transition on the first greedy token so
    # single-forward & double-forward both exercise accepted drafts > 0.
    markov_w1[greedy[0], 0] = 2.0
    markov_w2[0, greedy[1]] = 3.0

    with torch.no_grad():
        base_logits = canvas_hidden @ diff_out_w.T  # [BLOCK_SIZE, vocab]
        prev = greedy[0]
        draft_tokens = []
        draft_logits_first = None
        for i in range(1, BLOCK_SIZE):
            logits = base_logits[i] + markov_w1[prev] @ markov_w2
            if draft_logits_first is None:
                draft_logits_first = tensor_list(logits)
            prev = int(logits.argmax().item())
            draft_tokens.append(prev)

    root = Path(__file__).resolve().parent
    model_dir = root / "tiny-model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save safetensors with exact on-disk checkpoint names (omit tied lm_head.weight,
    # include diffusion_output_layer.weight and diffusion_markov_head.{w1,w2}).
    state = {
        k: v.detach().to(torch.float32).contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    state["diffusion_output_layer.weight"] = diff_out_w.contiguous()
    state["diffusion_markov_head.w1"] = markov_w1.contiguous()
    state["diffusion_markov_head.w2"] = markov_w2.contiguous()
    save_file(state, str(model_dir / "model.safetensors"))

    # Write config.json matching published ZAYA1.5-8B-Diffusion schema (including
    # the stray top-level rope_type inside rope_parameters and single_forward).
    cfg_json = {
        "architectures": ["ZayaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "cca_time0": 2,
        "cca_time1": 2,
        "dtype": "float32",
        "eos_token_id": 1,
        "head_dim": 8,
        "hidden_act": "silu",
        "hidden_size": 32,
        "layer_types": ["hybrid", "hybrid_sliding", "hybrid"],
        "lm_head_bias": False,
        "max_position_embeddings": 64,
        "model_type": "zaya",
        "moe_intermediate_size": 24,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 3,
        "num_key_value_heads": 2,
        "pad_token_id": 0,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "hybrid": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 5_000_000,
                "rope_type": "default",
            },
            "hybrid_sliding": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 10_000,
                "rope_type": "default",
            },
            "rope_type": "default",
        },
        "rope_theta": 5_000_000,
        "router_hidden_size": 16,
        "single_forward": {
            "block_size": BLOCK_SIZE,
            "draft_head_type": "dspark_markov",
            "markov_rank": MARKOV_RANK,
            "mask_token_id": MASK_TOKEN_ID,
        },
        "sliding_window": SLIDING_WINDOW,
        "tie_word_embeddings": True,
        "vocab_size": 64,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg_json, indent=2) + "\n")

    fixture = {
        "prompt_ids": PROMPT_IDS,
        "greedy": greedy,
        "skip_hits": skip_hits,
        "logits": tensor_list(out.logits.squeeze(0)),
        "layers": layer_outputs,
        "canvas_hidden": tensor_list(canvas_hidden),
        "canvas_draft_tokens": draft_tokens,
        "canvas_draft_logits_row1": draft_logits_first,
    }
    (root / "tiny.json").write_text(json.dumps(fixture) + "\n")
    print(
        f"wrote {root / 'tiny.json'} and {model_dir} "
        f"(tensors={len(state)}, skip_hits={skip_hits}, greedy={greedy}, drafts={draft_tokens})"
    )


if __name__ == "__main__":
    main()
