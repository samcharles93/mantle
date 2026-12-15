#!/usr/bin/env python3
"""Tiny Nemotron-Labs-Sigma oracle fixtures.

Builds a random 4-layer `NemotronLabsSigmaConfig` (hidden 64, 4 heads, vocab 64,
embed_dim 16, block 8) with the reference's own modeling code, perturbs the
constants the initialiser leaves flat, and dumps what the Rust port is gated
against at the default tier:

- `layers[]`: every decoder layer's input and output (the residual stream) for a
  causally encoded 12-token prompt.
- `ar`: greedy logits and token ids through `ar_head` for the prompt. This is
  what the dense token path and the self-speculative decoder must both produce.
- `denoise`: one conditioned denoiser call with guidance (two encoder branches)
  and the self-conditioning signal from the preceding call: the projected input
  rows `h`, the encoder output, the conditional logits, `cond_mean` and
  `x_guided`.
- `ddim`: a 4-step DDIM run with CFG 3 over two 8-token blocks, replayed from
  its recorded initial noise: per-NFE gamma, logits, `x_cond` and `x_guided`
  rows, and the committed block tokens.
- `spec`: greedy AR tokens of the same prompt through `generate_speculative`
  with one and with two denoiser calls per round.

Numbers deliberately not the published model's, because each one makes a
mechanism an identity no gate could see:

- `max_position_embeddings: 64` with `original_max_position_embeddings: 8` and a
  nominal YaRN `factor: 4.0`: the real ratio is 8, so a port that takes the
  explicit factor is wrong and the llama 4 query scale moves past position 8.
- `llama_4_scaling_beta: 0.25`, where the checkpoints ship 0.1.
- `rope_theta: 100000`, not the class default 1e4 nor the published 1e6.
- `schedule_parameterization: "projected_bernstein"`, `schedule_degree: 8`, so
  `gamma_bounds.endpoint_values` exists as it does in all three published
  checkpoints (whose legacy configs carry the tensor as an unexpected key).
- `gamma_bounds.endpoint_values = (-4.2, 3.7)`: distinct from the class default
  (-3, 6), so a port that falls back to the defaults moves every result.

Run with a venv holding torch and transformers (the reference files are the
checkpoint's own, so no transformers port is needed):

    /work/models/ref-venv-qwen35/bin/python gen_tiny.py
    mantle pack --input oracle/sigma/tiny-model \\
        --output oracle/sigma/tiny-model/tiny.mcf --dedup

Output: `tiny.json` and `tiny-model/` next to this script. Deterministic: fixed
seeds, float32 CPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ref_model import reference_modules  # noqa: E402

REPO = Path("/work/models/hf_repos/Nemotron-Labs-Sigma-distill-spec-3B")
SEED = 20261215
PERTURB_SEED = 20261216
PERTURB_STD = 0.1
PROMPT_LEN = 12
PROMPT = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
DENOISE_PREFIX = [5, 9, 13, 17, 21, 25]
AR_STEPS = 16
GEN_SEED = 20261217
ROWS = 8
DDIM_STEPS = 4
DDIM_BLOCK = 8
DDIM_NEW = 16
SPEC_NEW = 16
SPEC_WIDTH = 8


def tiny_config(cfg_mod):
    rope = {
        "rope_type": "yarn",
        "type": "yarn",
        "rope_theta": 100000.0,
        "factor": 4.0,
        "original_max_position_embeddings": 8,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.25,
    }
    return cfg_mod.NemotronLabsSigmaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_theta=100000.0,
        rope_parameters=rope,
        embed_dim=16,
        block_size=DDIM_BLOCK,
        replaid_selfcond=True,
        replaid_clean_ar_embedding=True,
        replaid_disable_output_prior=False,
        replaid_disable_time_conditioning=False,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
        schedule_parameterization="projected_bernstein",
        schedule_degree=8,
        include_ar_head=True,
    )


def perturb_learned_constants(model) -> None:
    """Moves the constants the initialiser leaves flat, and only those."""
    g = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                noise = torch.randn(parameter.shape, generator=g)
                parameter.mul_(1.0 + PERTURB_STD * noise)
            elif name == "gamma_bounds.endpoint_values":
                parameter.copy_(torch.tensor([-4.2, 3.7]))
            elif name == "noise_schedule.increment_values":
                # Uniform increments give the identity Bezier map; perturb them
                # slightly so a port that assumed uniform steps moves.
                uniform = parameter.detach().clone()
                noise = torch.randn(parameter.shape, generator=g)
                jittered = (uniform + 0.02 * noise).clamp_min(1e-4)
                parameter.copy_(jittered / jittered.sum())


def f32(tensor):
    return tensor.detach().to(torch.float32).cpu()


def nested(tensor):
    return f32(tensor).numpy().tolist()


def row_stats(row: torch.Tensor):
    row = row.detach().to(torch.float32)
    order = torch.argsort(row, descending=True)
    top5 = order[:5]
    return {
        "argmax": int(order[0]),
        "top5": [int(i) for i in top5],
        "top5_values": [float(row[i]) for i in top5],
        "sum": float(row.double().sum()),
        "max": float(row.max()),
        "min": float(row.min()),
    }


def estimate(values: torch.Tensor):
    values = values.detach().to(torch.float64)
    return {"sum": float(values.sum()), "absmax": float(values.abs().max())}


def fresh_cache(model, mod):
    return mod.KVCache(model.config.num_hidden_layers)


def causal_encode(model, tokens, cache, start=0, key_valid=None):
    ids = torch.tensor([tokens], dtype=torch.long)
    b, length = ids.shape
    q_global = start + torch.arange(length)
    k_global = torch.arange(start + length)
    mask = (q_global[None, :, None] >= k_global[None, None, :])
    if key_valid is None:
        key_valid = torch.ones(b, start + length, dtype=torch.bool)
    mask = mask & key_valid[:, None, :]
    position_ids = q_global[None, :]
    with torch.no_grad():
        return model._encode_clean(ids, start, position_ids, key_valid, cache)


def ar_greedy(model, mod, prompt, steps):
    """Greedy tokens and per-step logits through `ar_head`, the AR contract."""
    cache = fresh_cache(model, mod)
    hidden = causal_encode(model, prompt, cache)
    key_valid = torch.ones(1, len(prompt), dtype=torch.bool)
    logits_seq = []
    ids = []
    position = len(prompt)
    with torch.no_grad():
        for _ in range(steps):
            logits = model.ar_head(hidden[:, -1]).float()
            token = int(logits.argmax(dim=-1)[0])
            logits_seq.append(logits[0].tolist())
            ids.append(token)
            key_valid = torch.cat([key_valid, torch.ones(1, 1, dtype=torch.bool)], dim=1)
            hidden = causal_encode(model, [token], cache, start=position, key_valid=key_valid)
            position += 1
    return ids, logits_seq


def capture_layers(model, mod, prompt):
    recorded = []

    def hook(module, args, output):
        recorded.append({"input": nested(args[0]), "output": nested(output)})

    handles = [layer.register_forward_hook(hook) for layer in model.encoder.layers]
    cache = fresh_cache(model, mod)
    try:
        hidden = causal_encode(model, prompt, cache)
    finally:
        for handle in handles:
            handle.remove()
    return recorded, hidden


def denoise_capture(model, mod):
    """Two denoiser calls: the second is self-conditioned and guided."""
    cache = fresh_cache(model, mod)
    causal_encode(model, DENOISE_PREFIX, cache)
    key_valid = torch.ones(1, len(DENOISE_PREFIX), dtype=torch.bool)
    ed = model.config.embed_dim
    gamma_0, gamma_1 = (float(x) for x in model.gamma_bounds())
    g = torch.Generator().manual_seed(SEED + 1)
    z_first = torch.randn(1, ROWS, ed, dtype=torch.float64, generator=g)
    block_positions = (
        torch.tensor([len(DENOISE_PREFIX)])[:, None]
        + torch.arange(ROWS)[None, :]
    )
    matrix = model.replaid_embedding_matrix().float()
    with torch.no_grad():
        _, _, cond_first, _ = model._denoise_block(
            z_first,
            torch.tensor([gamma_1]),
            cache,
            key_valid,
            block_positions,
            matrix,
            None,
            1.0,
        )
        x_sc = cond_first.float()
        z = torch.randn(1, ROWS, ed, dtype=torch.float64, generator=g)
        gamma = 0.5 * (gamma_0 + gamma_1)
        calls = []

        def hook(module, args, output):
            calls.append({"h": nested(args[0]), "hidden": nested(output)})

        handle = model.encoder.register_forward_hook(hook)
        try:
            logits, x_guided, cond_mean, nfe = model._denoise_block(
                z,
                torch.tensor([gamma]),
                cache,
                key_valid,
                block_positions,
                matrix,
                x_sc,
                3.0,
            )
        finally:
            handle.remove()
    assert nfe == 2 and len(calls) == 2, "guidance must run both encoder branches"
    return {
        "prefix_ids": DENOISE_PREFIX,
        "rows": ROWS,
        "gamma": gamma,
        "guidance": 3.0,
        "embed_dim": ed,
        "z": [[float(v) for v in row] for row in z[0]],
        "x_selfcond": nested(x_sc[0]),
        "h": calls[0]["h"],
        "hidden": calls[0]["hidden"],
        "h_uncond": calls[1]["h"],
        "hidden_uncond": calls[1]["hidden"],
        "logits": [row_stats(logits[0, r]) for r in range(ROWS)],
        "logits_rows": nested(logits[0]),
        "x_cond": nested(cond_mean[0]),
        "x_guided": nested(x_guided[0]),
    }


def ddim_capture(model, mod, prompt):
    steps = DDIM_STEPS
    calls_per_block = steps + 1
    recorded = []
    original = model._denoise_block

    def wrapped(z, gamma_t, cache, key_valid, block_position_ids, matrix, x_selfcond, guidance):
        logits, x_guided, cond_mean, nfe = original(
            z, gamma_t, cache, key_valid, block_position_ids, matrix, x_selfcond, guidance
        )
        index = len(recorded)
        block = index // calls_per_block
        i = index % calls_per_block
        entry = {
            "i": i,
            "gamma": float(gamma_t.reshape(-1)[0]),
            "x_cond": estimate(cond_mean),
            "x_guided": estimate(x_guided),
            "nfe": nfe,
        }
        if block == 0:
            entry["logits"] = [row_stats(logits[0, r]) for r in range(z.shape[1])]
            entry["x_cond_rows"] = nested(cond_mean[0])
            entry["x_guided_rows"] = nested(x_guided[0])
        if i == 0:
            entry["z0"] = [[float(v) for v in row] for row in z[0]]
        recorded.append(entry)
        return logits, x_guided, cond_mean, nfe

    model._denoise_block = wrapped
    generator = torch.Generator().manual_seed(GEN_SEED)
    try:
        ids, nfe = model.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=DDIM_NEW,
            steps=steps,
            block_length=DDIM_BLOCK,
            sampler="ddim",
            score_temp=0.3,
            time_schedule="log_snr",
            guidance_scale=3.0,
            last_step_sampling="argmax",
            generator=generator,
        )
    finally:
        model._denoise_block = original
    committed = ids[0].tolist()[len(prompt):]
    blocks = []
    for block in range(DDIM_NEW // DDIM_BLOCK):
        chunk = ids[0].tolist()[len(prompt) + block * DDIM_BLOCK: len(prompt) + (block + 1) * DDIM_BLOCK]
        steps_out = []
        z0 = None
        for entry in recorded[block * calls_per_block:(block + 1) * calls_per_block]:
            if "z0" in entry:
                z0 = entry.pop("z0")
            steps_out.append(entry)
        blocks.append({"index": block, "z0": z0, "steps": steps_out, "tokens": chunk})
    gamma_0, gamma_1 = (float(x) for x in model.gamma_bounds())
    grid = (
        model._log_snr_gamma_grid(
            steps, model.gamma_bounds()[0], model.gamma_bounds()[1], torch.device("cpu")
        )
        .tolist()
    )
    return {
        "prompt_ids": prompt,
        "steps": steps,
        "block_length": DDIM_BLOCK,
        "cfg": 3.0,
        "score_temp": 0.3,
        "embed_dim": model.config.embed_dim,
        "gamma_bounds": [gamma_0, gamma_1],
        "grid": grid,
        "nfe": nfe,
        "blocks": blocks,
        "committed": committed,
    }


def spec_capture(model, mod, prompt):
    cases = []
    for calls in (1, 2):
        generator = torch.Generator().manual_seed(GEN_SEED + calls)
        ids, stats = model.generate_speculative(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=SPEC_NEW,
            draft_width=SPEC_WIDTH,
            diffusion_calls_per_round=calls,
            generator=generator,
            return_stats=True,
        )
        cases.append(
            {
                "diffusion_calls": calls,
                "draft_width": SPEC_WIDTH,
                "ids": ids[0].tolist()[len(prompt):],
                "stats": stats,
            }
        )
    return {"cases": cases}


def main() -> int:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cfg_mod, mod = reference_modules(REPO)
    config = tiny_config(cfg_mod)
    model = mod.NemotronLabsSigmaModel(config)
    perturb_learned_constants(model)
    model = model.float().eval()
    n_touched = sum(
        1
        for name, _ in model.named_parameters()
        if name.endswith("norm.weight")
        or name in ("gamma_bounds.endpoint_values", "noise_schedule.increment_values")
    )

    layers, prompt_hidden = capture_layers(model, mod, PROMPT)
    ar_ids, ar_logits = ar_greedy(model, mod, PROMPT, AR_STEPS)
    short_ids, short_logits = ar_greedy(model, mod, PROMPT[:5], AR_STEPS)
    denoise = denoise_capture(model, mod)
    ddim = ddim_capture(model, mod, PROMPT[:5])
    spec = spec_capture(model, mod, PROMPT[:5])
    for case in spec["cases"]:
        if case["ids"] != short_ids:
            raise SystemExit("the reference speculative output is not its greedy AR output")
    gamma_0, gamma_1 = (float(x) for x in model.gamma_bounds())

    fixture = {
        "source": "HF reference modeling_nemotron_labs_sigma.py, float32 CPU",
        "config": {
            "model_type": config.model_type,
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "embed_dim": config.embed_dim,
            "block_size": config.block_size,
            "gamma_bounds": [gamma_0, gamma_1],
            "schedule_parameterization": config.schedule_parameterization,
            "include_ar_head": config.include_ar_head,
            "rope_theta": config.rope_theta,
            "rope_factor_nominal": config.rope_parameters["factor"],
            "original_max_position_embeddings": config.rope_parameters[
                "original_max_position_embeddings"
            ],
            "max_position_embeddings": config.max_position_embeddings,
            "llama_4_scaling_beta": config.rope_parameters["llama_4_scaling_beta"],
        },
        "perturbed_tensors": n_touched,
        "prompt_ids": PROMPT,
        "layers": layers,
        "prompt_hidden": nested(prompt_hidden[0]),
        "ar": {"ids": ar_ids, "logits": ar_logits},
        "ar_short": {"prompt_ids": PROMPT[:5], "ids": short_ids, "logits": short_logits},
        "denoise": denoise,
        "ddim": ddim,
        "spec": spec,
    }

    model_dir = HERE / "tiny-model"
    model_dir.mkdir(exist_ok=True)
    model.save_pretrained(model_dir)
    saved = load_file(model_dir / "model.safetensors")
    required = [
        "encoder.embed_tokens.weight",
        "encoder.layers.0.self_attn.q_proj.weight",
        "encoder.layers.3.mlp.down_proj.weight",
        "encoder.norm.weight",
        "diffusion_head.weight",
        "ar_head.weight",
        "replaid_embedding_matrix.matrix",
        "replaid_input_linear.weight",
        "replaid_selfcond_linear.weight",
        "replaid_gamma_linear.weight",
        "gamma_bounds.endpoint_values",
        "noise_schedule.increment_values",
    ]
    missing = [name for name in required if name not in saved]
    if missing:
        raise SystemExit(f"tiny-model is missing {missing}")

    # The reload check: a fresh instance over the saved file must reproduce the
    # captures, or the container and the fixture have drifted apart.
    reloaded = mod.NemotronLabsSigmaModel(config)
    reloaded.load_state_dict(saved, strict=True)
    reloaded = reloaded.float().eval()
    reload_ids, reload_logits = ar_greedy(reloaded, mod, PROMPT, AR_STEPS)
    delta_ar = max(
        abs(a - b) for row_a, row_b in zip(ar_logits, reload_logits) for a, b in zip(row_a, row_b)
    )
    if reload_ids != ar_ids or delta_ar > 1e-6:
        raise SystemExit(f"reload diverged: ids equal {reload_ids == ar_ids}, logits {delta_ar}")

    (HERE / "tiny.json").write_text(json.dumps(fixture, separators=(",", ":")))
    print(
        f"tiny.json: {len(ar_ids)} AR tokens, {len(layers)} layers, "
        f"{len(ddim['blocks'])} DDIM blocks, reload delta {delta_ar:.2e} "
        f"({n_touched} perturbed tensors)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
