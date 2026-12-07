#!/usr/bin/env python3
"""Tiny Qwen4-MoE oracle fixtures.

Builds a random `Qwen4MoeConfig` (8 text layers in the published 3:1
linear/full pattern, hidden 64, four hyper-connection streams, 8 experts top-2
with a gated shared expert, PLE on layer 2, a QSA indexer, and a one-block
vision tower that only fixes the naming), runs the reference text forward in
float32 on a 24-token prompt, and dumps what the Rust port is gated against.

Why tiny: the published checkpoint is 106 GiB. Eight layers reach every
mechanism: both mixers, the stream mixing around each sublayer, the n-gram
table and its dilated conv, softmax routing, the indexer, and the final mixer.

Two thresholds matter, and both are in `tiny.json`:

* The indexer budget is 8 tokens in blocks of 4, so a query sees every causal
  token while it has at most 2 complete blocks. Positions `0..dense_positions`
  are therefore plain causal attention, and the generator proves it by
  rerunning with an unbounded budget. Later positions need the indexer.
* Token 1 is EOS and sits at position 9, so the n-gram history resets inside
  the prompt.

Run with transformers carrying `Qwen4Moe` (main at e021188 or later):

    /work/models/ref-venv-main/bin/python gen_tiny.py

Output: `tiny.json` and `tiny-model/` next to this script. Deterministic: one
seed, float32 CPU, eager attention.

`tiny-model/` uses the published checkpoint's naming, which differs from what
`save_pretrained` writes in one place: the routed experts are stacked
(`mlp.experts.gate_up_proj [E, 2I, H]`, gate rows first, and
`mlp.experts.down_proj [E, H, I]`), not split per expert. The script reloads
the directory through `from_pretrained` and refuses to write the fixture
unless the reloaded model reproduces the logits exactly, and it refuses unless
a token-by-token run with the reference cache matches the full-sequence run.

Constants the initialiser leaves flat are perturbed (see
`perturb_flat_parameters`): every (1 + w) RMSNorm weight starts at 0 and the
PLE conv at 0, which would hide a dropped norm weight or a missing conv.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
import transformers.models.qwen4_moe.modeling_qwen4_moe as reference
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

SEED = 20261208
PERTURB_SEED = 20261209
PERTURB_STD = 0.1
PROMPT_LEN = 24
EOS = 1
EOS_POSITION = 9
INDEXER_BUDGET = 8
COMPRESS_RATIO = 4
TOL_RELOAD = 0.0
TOL_CACHED = 1e-5


def text_config(indexer_budget: int = INDEXER_BUDGET) -> dict:
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2
    return dict(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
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
        # One-based, as the published config: PLE runs on layer index 1.
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=97,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        # Not the class default 1234, so a hardcoded seed moves the hashes.
        seed=4321,
        # A block's score is a sum of ReLUs over heads. Random weights make
        # every head negative for a block about 1 time in 2^heads, which ties
        # the top-k boundary at zero and leaves the selection to the
        # implementation; 8 heads makes that rare, and `selection_margin`
        # refuses it outright.
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=COMPRESS_RATIO,
        output_gate_type="sigmoid",
        eos_token_id=EOS,
        bos_token_id=EOS,
        pad_token_id=None,
        # Not the class default 1e-6, so a hardcoded epsilon is visible.
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 250_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )


def config(indexer_budget: int = INDEXER_BUDGET) -> Qwen4MoeConfig:
    vision = dict(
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
    return Qwen4MoeConfig(
        text_config=text_config(indexer_budget),
        vision_config=vision,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )


def perturb_flat_parameters(model) -> list[str]:
    """Break the constants the reference initialiser leaves behind.

    The (1 + w) RMSNorm weights start at 0, the gated DeltaNet norm at 1 and
    the PLE conv at 0. Each such tensor gets additive noise from its own
    generator; every other tensor stays exactly as initialised. Returns the
    names touched, for the README.
    """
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
    got = {"layers": [], "ple": None, "hc_in": [], "mlp": [], "routers": [], "indexer": []}
    handles = []

    def layer_hook(module, args, kwargs, output):
        # A layer's input is the previous layer's output, so only the first
        # one is kept: the embedding repeated over the streams.
        if not got["layers"]:
            got["embedding_streams"] = as_list(args[0])
        got["layers"].append(as_list(output))

    def ple_hook(module, args, kwargs, output):
        got["ple"] = as_list(output)

    def hc_hook(module, args, output):
        mixed, _, inject = output
        got["hc_in"].append({"mixed": as_list(mixed), "inject": as_list(inject)})

    def mlp_hook(module, args, output):
        # The block's input is the MLP hyper-connection's `mixed`, kept there.
        got["mlp"].append(as_list(output))

    def router_hook(module, args, output):
        logits, weights, indices = output
        got["routers"].append(
            {"logits": as_list(logits), "weights": as_list(weights), "indices": indices.flatten().tolist()}
        )

    def indexer_hook(module, args, kwargs, output):
        got["indexer"].append({"layer": module.layer_idx, "indices": output.flatten().tolist()})

    for layer in text.layers:
        handles.append(layer.register_forward_hook(layer_hook, with_kwargs=True))
        if layer.ple is not None:
            handles.append(layer.ple.register_forward_hook(ple_hook, with_kwargs=True))
        handles.append(layer.attn_hyper_connection.register_forward_hook(hc_hook))
        handles.append(layer.mlp_hyper_connection.register_forward_hook(hc_hook))
        handles.append(layer.mlp.register_forward_hook(mlp_hook))
        handles.append(layer.mlp.gate.register_forward_hook(router_hook))
        if layer.layer_type != "linear_attention":
            handles.append(layer.self_attn.indexer.register_forward_hook(indexer_hook, with_kwargs=True))
    mixer = {}

    def mixer_hook(module, args, output):
        mixer["out"] = as_list(output)

    handles.append(text.hyper_connection_mixer.register_forward_hook(mixer_hook))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    got["final_mix"] = mixer["out"]
    got["logits"] = as_list(out.logits)
    return got, out.logits[0]


def selection_margin(model, input_ids) -> float:
    """The smallest gap between the last kept and first dropped block score.

    Observes the reference's own scores on their way into its selection, and
    leaves the selection to the reference. A zero gap means the top-k boundary
    ties and the reference's choice there is arbitrary, so nothing can be
    gated against it.
    """
    text = model.config.text_config
    keep = text.indexer_budget // text.indexer_compress_ratio
    rows = []
    select = reference.select_compression_indices

    def observe(scores, *args, **kwargs):
        rows.append(scores.detach().clone())
        return select(scores, *args, **kwargs)

    reference.select_compression_indices = observe
    try:
        full_logits(model, input_ids)
    finally:
        reference.select_compression_indices = select
    # One unpadded sequence, so query `p` sees the `(p + 1) // ratio` complete
    # blocks before it; the reference masks the rest inside the selection.
    margin = float("inf")
    for scores in rows:
        for position, row in enumerate(scores[0]):
            visible = (position + 1) // text.indexer_compress_ratio
            if visible > keep:
                ranked = row[:visible].sort(descending=True).values
                margin = min(margin, (ranked[keep - 1] - ranked[keep]).item())
    return margin


def full_logits(model, input_ids):
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False).logits[0]


def cached_logits(model, input_ids):
    """The same prompt one token at a time through the reference cache."""
    rows = []
    cache = None
    with torch.no_grad():
        for position in range(input_ids.shape[1]):
            out = model(input_ids=input_ids[:, position : position + 1], cache=cache, use_cache=True)
            cache = out.cache if hasattr(out, "cache") else out.past_key_values
            rows.append(out.logits[0, -1])
    return torch.stack(rows)


def on_disk_state(cfg: Qwen4MoeConfig, state: dict) -> dict:
    """The published naming.

    The per-expert projections are stacked into two tensors, and the n-gram
    table is split row-wise into `split_ngram_parts` equal shards
    (`ngram_embedding.shard_N.weight`), which `from_pretrained` concatenates.
    """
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


def prompt() -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 1)
    ids = torch.randint(2, 64, (PROMPT_LEN,), generator=generator)
    ids[EOS_POSITION] = EOS
    return ids.unsqueeze(0)


def main() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    cfg = config()
    model = Qwen4MoeForConditionalGeneration(cfg).to(torch.float32).eval()
    touched = perturb_flat_parameters(model)

    input_ids = prompt()
    got, logits = capture(model, input_ids)

    margin = selection_margin(model, input_ids)
    if not margin > 1e-3:
        raise SystemExit(f"indexer selection boundary is tied or nearly tied (margin {margin})")

    cached = cached_logits(model, input_ids)
    cached_error = (cached - logits).abs().max().item()
    if cached_error > TOL_CACHED:
        raise SystemExit(f"cached decode differs from the full forward by {cached_error}")

    # The same weights with an unbounded budget: identical where every causal
    # token is selected anyway, different once the indexer drops some.
    dense = Qwen4MoeForConditionalGeneration(config(indexer_budget=4 * PROMPT_LEN)).to(torch.float32).eval()
    dense.load_state_dict(model.state_dict())
    dense_logits = full_logits(dense, input_ids)
    dense_positions = (INDEXER_BUDGET // COMPRESS_RATIO + 1) * COMPRESS_RATIO - 1
    early = (dense_logits[:dense_positions] - logits[:dense_positions]).abs().max().item()
    late = (dense_logits[dense_positions:] - logits[dense_positions:]).abs().max().item()
    if early != 0.0 or late < 1e-3:
        raise SystemExit(f"dense threshold not where expected: early {early}, late {late}")

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    cfg.save_pretrained(model_dir)
    state = on_disk_state(cfg, {k: v.contiguous() for k, v in model.state_dict().items()})
    save_file(state, model_dir / "model.safetensors", metadata={"format": "pt"})
    on_disk = load_file(model_dir / "model.safetensors")
    if not any(name.endswith("mlp.experts.gate_up_proj") for name in on_disk):
        raise SystemExit("stacked expert naming missing from the saved checkpoint")
    if not any(name.endswith("ngram_embedding.shard_0.weight") for name in on_disk):
        raise SystemExit("sharded n-gram table missing from the saved checkpoint")

    reloaded = Qwen4MoeForConditionalGeneration.from_pretrained(model_dir, attn_implementation="eager")
    reloaded = reloaded.to(torch.float32).eval()
    reload_error = (full_logits(reloaded, input_ids) - logits).abs().max().item()
    if reload_error > TOL_RELOAD:
        raise SystemExit(f"reloaded checkpoint differs from the captured model by {reload_error}")

    text = cfg.text_config
    result = {
        "transformers": __import__("transformers").__version__,
        "config": {
            "hidden_size": text.hidden_size,
            "num_hidden_layers": text.num_hidden_layers,
            "layer_types": text.layer_types,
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
        f"late dense diff {late:.3e}, cached diff {cached_error:.3e}, selection margin {margin:.3e}, "
        f"{len(touched)} tensors perturbed"
    )


if __name__ == "__main__":
    main()
