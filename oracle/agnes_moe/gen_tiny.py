#!/usr/bin/env python3
"""Tiny Agnes-MoE oracle fixture generator.

Imports the checkpoint's own `AgnesMoeConfig` and `AgnesMoeForConditionalGeneration`
from `/work/models/hf_repos/Agnes-3.1-Flash` so the reference runs the checkpoint's
exact remote code rather than a sibling transformers module.

Exercises two things distinct from `oracle/qwen4_moe`:
- Agnes layer-type spellings (`agnes_delta_attention`, `agnes_global_attention`)
  in both `layer_types` and `mtp.layer_types`, preserved on disk in `config.json`.
- `indexer_head_dim` (16) smaller than `head_dim` (32) with `partial_rotary_factor`
  0.25 (`rotary_dim = 8`), mirroring Agnes-3.1-Flash's 128 < 256 geometry.

Run with:

    /work/models/ref-venv-qwen35/bin/python oracle/agnes_moe/gen_tiny.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

AGNES_REPO = Path("/work/models/hf_repos/Agnes-3.1-Flash")

SEED = 20270101
PERTURB_SEED = 20270102
PERTURB_STD = 0.1
PROMPT_LEN = 24
EOS = 1
EOS_POSITION = 9
INDEXER_BUDGET = 8
COMPRESS_RATIO = 4
TOL_RELOAD = 0.0
TOL_CACHED = 1e-5

MTP_BLOCK_SUFFIXES = [
    "attn_hyper_connection.block_inject_weight.weight",
    "attn_hyper_connection.hc_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight",
    "mlp.experts.down_proj",
    "mlp.experts.gate_up_proj",
    "mlp.gate.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert_gate.weight",
    "mlp_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "self_attn.indexer.k_layernorm.weight",
    "self_attn.indexer.q_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
]
MTP_HEAD_SUFFIXES = [
    "hc_norm.weight",
    "input_mix_weight_down.weight",
    "input_mix_weight_up.weight",
]


def load_agnes_modules():
    """Load configuration_agnes_moe and modeling_agnes_moe as a synthetic package."""
    pkg_name = "_agnes_moe_ref"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(AGNES_REPO)]
    sys.modules[pkg_name] = pkg

    cfg_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.configuration_agnes_moe", AGNES_REPO / "configuration_agnes_moe.py"
    )
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[cfg_spec.name] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.modeling_agnes_moe", AGNES_REPO / "modeling_agnes_moe.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    return cfg_mod, mod


def raw_text_config(indexer_budget: int = INDEXER_BUDGET) -> dict:
    layer_types = [
        "agnes_delta_attention",
        "agnes_delta_attention",
        "agnes_delta_attention",
        "agnes_global_attention",
    ]
    return dict(
        model_type="agnes_moe_text",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=97,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        seed=5678,
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=COMPRESS_RATIO,
        output_gate_type="sigmoid",
        eos_token_id=EOS,
        bos_token_id=EOS,
        pad_token_id=None,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 250_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        mtp_num_hidden_layers=1,
        mtp_use_dedicated_embeddings=False,
        mtp={
            "hybrid": True,
            "layer_types": ["agnes_global_attention"],
            "num_hidden_layers": 1,
            "mtp_use_hidden_state_from_layer": None,
            "rope_theta": 10_000_000,
        },
    )


def make_config(cfg_mod, indexer_budget: int = INDEXER_BUDGET):
    vision = dict(
        model_type="agnes_moe_vision",
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    return cfg_mod.AgnesMoeConfig(
        architectures=["AgnesMoeForConditionalGeneration"],
        text_config=raw_text_config(indexer_budget),
        vision_config=vision,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )


def perturb_flat_parameters(model) -> list[str]:
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    touched = []
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "visual" in name:
                continue
            flat = parameter.numel() > 1 and bool((parameter == parameter.flatten()[0]).all())
            if name.endswith("norm.weight") or flat:
                noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
                scale = 0.3 if name.endswith("conv1d.weight") else PERTURB_STD
                parameter.add_(scale * noise)
                touched.append(name)
    return touched


def as_list(value):
    return [float(f"{x:.8g}") for x in value.detach().to(torch.float32).flatten().tolist()]


def capture(model, input_ids):
    text = model.model.language_model
    got = {"layers": [], "ple": None, "indexer": []}
    handles = []

    def layer_hook(module, args, kwargs, output):
        if not got["layers"]:
            got["embedding_streams"] = as_list(args[0])
        got["layers"].append(as_list(output))

    def ple_hook(module, args, kwargs, output):
        got["ple"] = as_list(output)

    def indexer_hook(module, args, kwargs, output):
        got["indexer"].append({"layer": module.layer_idx, "indices": output.flatten().tolist()})

    for layer in text.layers:
        handles.append(layer.register_forward_hook(layer_hook, with_kwargs=True))
        if layer.ple is not None:
            handles.append(layer.ple.register_forward_hook(ple_hook, with_kwargs=True))
        if layer.layer_type != "linear_attention":
            handles.append(layer.self_attn.indexer.register_forward_hook(indexer_hook, with_kwargs=True))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    got["logits"] = as_list(out.logits)
    return got, out.logits[0]


def full_logits(model, input_ids):
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False).logits[0]


def cached_logits(model, input_ids):
    rows = []
    cache = None
    with torch.no_grad():
        for pos in range(input_ids.shape[1]):
            out = model(input_ids=input_ids[:, pos : pos + 1], cache=cache, use_cache=True)
            cache = out.cache if hasattr(out, "cache") else out.past_key_values
            rows.append(out.logits[0, -1])
    return torch.stack(rows)


def selection_margin(mod, model, input_ids) -> float:
    text = model.config.text_config
    keep = text.indexer_budget // text.indexer_compress_ratio
    rows = []
    select = mod.select_compression_indices

    def observe(scores, *args, **kwargs):
        rows.append(scores.detach().clone())
        return select(scores, *args, **kwargs)

    mod.select_compression_indices = observe
    try:
        full_logits(model, input_ids)
    finally:
        mod.select_compression_indices = select

    margin = float("inf")
    for scores in rows:
        for pos, row in enumerate(scores[0]):
            visible = (pos + 1) // text.indexer_compress_ratio
            if visible > keep:
                ranked = row[:visible].sort(descending=True).values
                margin = min(margin, (ranked[keep - 1] - ranked[keep]).item())
    return margin


def on_disk_state(cfg, state: dict) -> dict:
    experts = cfg.text_config.num_experts
    parts = cfg.text_config.split_ngram_parts
    out, pending = {}, {}
    for name, tensor in state.items():
        if name.endswith("ngram_embedding.weight"):
            prefix = name[: -len("weight")]
            for index, shard in enumerate(tensor.chunk(parts, dim=0)):
                out[f"{prefix}shard_{index}.weight"] = shard.contiguous()
            continue
        if ".mlp.experts." in name and name.endswith("_proj.weight"):
            prefix, rest = name.split(".mlp.experts.")
            index, proj = rest.split(".", 1)
            pending.setdefault(prefix, {})[(int(index), proj)] = tensor
            continue
        out[name] = tensor
    for prefix, projections in pending.items():
        gate_up = [
            torch.cat([projections[(e, "gate_proj.weight")], projections[(e, "up_proj.weight")]], dim=0)
            for e in range(experts)
        ]
        out[f"{prefix}.mlp.experts.gate_up_proj"] = torch.stack(gate_up).contiguous()
        out[f"{prefix}.mlp.experts.down_proj"] = torch.stack(
            [projections[(e, "down_proj.weight")] for e in range(experts)]
        ).contiguous()
    return out


def add_mtp_tensors(cfg, state: dict) -> dict:
    """Attach `mtp.*` weights matching the published Agnes-3.1-Flash layout."""
    text = cfg.text_config
    hidden = text.hidden_size
    streams = text.hc_count
    source = f"model.language_model.layers.{len(text.layer_types) - 1}."
    for suffix in MTP_BLOCK_SUFFIXES:
        state[f"mtp.layers.0.{suffix}"] = state[source + suffix].clone()
    for suffix in MTP_HEAD_SUFFIXES:
        state[f"mtp.hyper_connection_mixer.{suffix}"] = state[
            f"model.language_model.hyper_connection_mixer.{suffix}"
        ].clone()
    rng = np.random.default_rng(4321)
    state["mtp.pre_fc_norm_embedding.weight"] = torch.zeros(hidden, dtype=torch.float32)
    state["mtp.pre_fc_norm_hidden.weight"] = torch.zeros(streams * hidden, dtype=torch.float32)
    scale = float(1.0 / np.sqrt(hidden))
    state["mtp.fc_embedding.weight"] = torch.from_numpy(
        (rng.standard_normal((hidden, hidden)).astype(np.float32) * scale)
    )
    state["mtp.fc_hidden.weight"] = torch.from_numpy(
        (rng.standard_normal((hidden, hidden)).astype(np.float32) * scale)
    )
    return state


def prompt() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 1)
    ids = torch.randint(2, 64, (PROMPT_LEN,), generator=generator)
    ids[EOS_POSITION] = EOS
    return ids.unsqueeze(0)


def main() -> None:
    cfg_mod, mod = load_agnes_modules()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cfg = make_config(cfg_mod)
    model = mod.AgnesMoeForConditionalGeneration(cfg).to(torch.float32).eval()
    touched = perturb_flat_parameters(model)

    input_ids = prompt()
    got, logits = capture(model, input_ids)

    margin = selection_margin(mod, model, input_ids)
    if not margin > 1e-3:
        raise SystemExit(f"indexer selection boundary too narrow (margin {margin})")

    cached = cached_logits(model, input_ids)
    cached_error = (cached - logits).abs().max().item()
    if cached_error > TOL_CACHED:
        raise SystemExit(f"cached decode differs from full forward by {cached_error}")

    dense = mod.AgnesMoeForConditionalGeneration(
        make_config(cfg_mod, indexer_budget=4 * PROMPT_LEN)
    ).to(torch.float32).eval()
    dense.load_state_dict(model.state_dict())
    dense_logits = full_logits(dense, input_ids)
    dense_positions = (INDEXER_BUDGET // COMPRESS_RATIO + 1) * COMPRESS_RATIO - 1
    early = (dense_logits[:dense_positions] - logits[:dense_positions]).abs().max().item()
    late = (dense_logits[dense_positions:] - logits[dense_positions:]).abs().max().item()
    if early != 0.0 or late < 1e-3:
        raise SystemExit(f"dense threshold mismatch: early {early}, late {late}")

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    cfg.save_pretrained(model_dir)
    # Restore Agnes layer-type spellings and MTP config in the saved JSON so
    # Mantle's loader exercises the published checkpoint's literal config form.
    saved_cfg = json.loads((model_dir / "config.json").read_text())
    saved_cfg["architectures"] = ["AgnesMoeForConditionalGeneration"]
    raw_tc = raw_text_config()
    saved_cfg["text_config"]["layer_types"] = raw_tc["layer_types"]
    saved_cfg["text_config"]["mtp_num_hidden_layers"] = raw_tc["mtp_num_hidden_layers"]
    saved_cfg["text_config"]["mtp_use_dedicated_embeddings"] = raw_tc["mtp_use_dedicated_embeddings"]
    saved_cfg["text_config"]["mtp"] = raw_tc["mtp"]
    (model_dir / "config.json").write_text(json.dumps(saved_cfg, indent=2) + "\n")

    state = on_disk_state(cfg, {k: v.contiguous() for k, v in model.state_dict().items()})
    state = add_mtp_tensors(cfg, state)
    save_file(state, model_dir / "model.safetensors", metadata={"format": "pt"})
    on_disk = load_file(model_dir / "model.safetensors")
    if not any(name.endswith("mlp.experts.gate_up_proj") for name in on_disk):
        raise SystemExit("stacked expert naming missing from saved checkpoint")
    if not any(name.endswith("ngram_embedding.shard_0.weight") for name in on_disk):
        raise SystemExit("sharded n-gram table missing from saved checkpoint")

    reloaded_cfg = cfg_mod.AgnesMoeConfig.from_pretrained(model_dir)
    reloaded = mod.AgnesMoeForConditionalGeneration.from_pretrained(
        model_dir, config=reloaded_cfg, attn_implementation="eager"
    )
    reloaded = reloaded.to(torch.float32).eval()
    reload_error = (full_logits(reloaded, input_ids) - logits).abs().max().item()
    if reload_error > TOL_RELOAD:
        raise SystemExit(f"reloaded checkpoint differs from captured model by {reload_error}")

    text = cfg.text_config
    result = {
        "transformers": __import__("transformers").__version__,
        "config": {
            "hidden_size": text.hidden_size,
            "num_hidden_layers": text.num_hidden_layers,
            "head_dim": text.head_dim,
            "indexer_head_dim": text.indexer_head_dim,
            "hc_count": text.hc_count,
            "num_experts": text.num_experts,
            "num_experts_per_tok": text.num_experts_per_tok,
            "vocab_size": text.vocab_size,
            "ple_layer_index": text.ple_layer_ids[0] - 1,
            "indexer_budget": text.indexer_budget,
            "indexer_compress_ratio": text.indexer_compress_ratio,
            "eos_token_id": EOS,
        },
        "dense_positions": dense_positions,
        "dense_vs_indexed_late_max_diff": late,
        "cached_vs_full_max_diff": cached_error,
        "indexer_selection_margin": margin,
        "perturbed": touched,
        "input_ids": input_ids.flatten().tolist(),
        **got,
    }
    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        f"wrote {out} ({out.stat().st_size} bytes); dense positions {dense_positions}, "
        f"late dense diff {late:.3e}, cached diff {cached_error:.3e}, "
        f"selection margin {margin:.3e}, {len(touched)} tensors perturbed"
    )


if __name__ == "__main__":
    main()
