#!/usr/bin/env python3
"""Tiny MiniCPM5-MoE oracle fixtures.

Builds a random `MiniCPM5MoeConfig` (4 layers, hidden 64, 6 experts, top-2, one
dense layer), runs the reference forward in float32 on a 12-token prompt and
dumps what the Rust port is gated against: every decoder layer's input and
output, every layer's normed feed-forward input and block output, the router
logits and the selected experts with their weights, and the full-sequence
logits.

Why tiny: the published checkpoint is 28 GB and a CPU forward takes minutes. A
4-layer model exercises the gated grouped-query attention, the dense FFN below
`first_k_dense_replace`, the shared expert and the routed block above it, at a
cost of seconds.

Run with a venv holding transformers with `MiniCPM5Moe` (5.25 or later):

    /work/models/ref-venv/bin/python gen_tiny.py

Output: `tiny.json` and `tiny-model/` next to this script. Deterministic: one
seed, float32 CPU, eager attention.

`tiny-model/` is written in the published checkpoint's tensor naming
(`self_attn.q_proj.weight`, `mlp.gate.weight`,
`mlp.gate.e_score_correction_bias`, `mlp.shared_experts.*`,
`mlp.experts.E.{gate,up,down}_proj.weight`), which is what the loader's spec
names, so the fixture also gates the naming. The script reloads the directory
through `from_pretrained` (which applies `conversion_mapping.py`: `q_proj` to
`q_gate_proj`, the per-expert gate/up split out of the stacked `gate_up_proj`)
and refuses to write the fixture unless the reloaded model reproduces the
logits exactly.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference initialiser sets every RMSNorm
weight to 1 and the expert bias to 0, which would hide a dropped norm weight
and the bias's selection-only role.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM

SEED = 20261220
PERTURB_SEED = 20261221
PERTURB_STD = 0.1
BIAS_SCALE = 0.5
PROMPT_LEN = 12
NUM_DENSE_LAYERS = 1


def tiny_config() -> MiniCPM5MoeConfig:
    return MiniCPM5MoeConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=24,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        first_k_dense_replace=NUM_DENSE_LAYERS,
        n_routed_experts=6,
        # Two, not the published 1: the shared width is
        # `moe_intermediate_size * n_shared_experts`, and at 1 that multiply is
        # an identity no gate can see.
        n_shared_experts=2,
        num_experts_per_tok=2,
        # Not 1.0, and not the published 3.66: a port that ignores the field
        # would still pass either way, so this one is distinctive.
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        # Not the class default 1e-6, so a hardcoded epsilon is visible.
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        # The published checkpoint does not tie; keeping it separate makes the
        # output head's own name part of what this fixture proves.
        tie_word_embeddings=False,
        # Far from both the 1e4 fallback and the published 5e6, so a hardcoded
        # theta moves the fixture rather than matching it.
        rope_parameters={"rope_theta": 250_000.0, "rope_type": "default"},
        attn_implementation="eager",
    )


def perturb_learned_constants(model) -> None:
    """Break the constants the reference initialiser leaves behind.

    Every RMSNorm weight starts at 1 and every expert bias at 0, so a fixture
    built from the unperturbed checkpoint cannot see a dropped norm weight or a
    bias that only affects selection. Only those parameters are touched, from
    their own seeded generator, so every other weight stays exactly as the
    reference initialised it.
    """
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
                parameter.mul_(1.0 + PERTURB_STD * noise)
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                noise = torch.randn(buffer.shape, generator=generator, dtype=torch.float32)
                buffer.copy_(BIAS_SCALE * noise)


def tensor_list(value):
    return value.detach().to(torch.float32).numpy().tolist()


def run(model, input_ids):
    captured = {"layers": [], "ffn": [], "routers": []}
    handles = []

    def layer_hook(module, args, output):
        captured["layers"].append(
            {"input": tensor_list(args[0]), "output": tensor_list(output)}
        )

    def ffn_hook(module, args, output):
        # The normed MoE/dense input and the block's own output, so a gate can
        # run the block in isolation from a tensor the layer diff cannot hide.
        captured["ffn"].append(
            {"input": tensor_list(args[0]), "output": tensor_list(output)}
        )

    def router_hook(module, args, output):
        logits, weights, indices = output
        captured["routers"].append(
            {
                "name": names.get(module, "?"),
                "logits": tensor_list(logits),
                "weights": tensor_list(weights),
                "indices": indices.tolist(),
            }
        )

    names = {module: name for name, module in model.named_modules()}
    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(layer_hook))
        handles.append(layer.mlp.register_forward_hook(ffn_hook))
        if hasattr(layer.mlp, "gate"):
            handles.append(layer.mlp.gate.register_forward_hook(router_hook))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    captured["logits"] = tensor_list(out.logits)
    return captured


def on_disk_state(config: MiniCPM5MoeConfig, state: dict) -> dict:
    """Rewrites the module state dict into the published checkpoint's naming.

    `conversion_mapping.py` is the authority both ways: `q_gate_proj` is
    `q_proj` on disk, and the stacked `gate_up_proj` is the concatenation of
    each expert's `gate_proj` and `up_proj` along the intermediate axis.
    """
    intermediate = config.moe_intermediate_size
    out = {}
    for name, tensor in state.items():
        if ".self_attn.q_gate_proj." in name:
            out[name.replace(".self_attn.q_gate_proj.", ".self_attn.q_proj.")] = tensor
            continue
        if name.endswith(".mlp.experts.gate_up_proj") or name.endswith(
            ".mlp.experts.down_proj"
        ):
            prefix = name.rsplit(".", 1)[0]
            stacked = tensor
            for expert in range(config.n_routed_experts):
                if name.endswith("gate_up_proj"):
                    gate, up = stacked[expert].split(intermediate, dim=0)
                    out[f"{prefix}.{expert}.gate_proj.weight"] = gate
                    out[f"{prefix}.{expert}.up_proj.weight"] = up
                else:
                    out[f"{prefix}.{expert}.down_proj.weight"] = stacked[expert]
            continue
        out[name] = tensor
    return out


def main() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    config = tiny_config()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model = model.to(torch.float32).eval()
    perturb_learned_constants(model)

    # Starting at 2, not 1: token 1 is this config's pad and eos id, the
    # reference zeroes the embedding row of every special token, and a zero row
    # makes position 0 a vacuous comparison at every layer.
    input_ids = torch.tensor([list(range(2, 2 + PROMPT_LEN))], dtype=torch.long)
    capture = run(model, input_ids)

    routed = config.num_hidden_layers - NUM_DENSE_LAYERS
    if len(capture["routers"]) != routed:
        raise SystemExit(f"expected {routed} router captures, got {len(capture['routers'])}")

    result = {
        "config": {
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "moe_intermediate_size": config.moe_intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_dense_layers": NUM_DENSE_LAYERS,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "num_experts": config.n_routed_experts,
            "num_shared_experts": config.n_shared_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "routed_scaling_factor": config.routed_scaling_factor,
            "norm_topk_prob": config.norm_topk_prob,
            "rms_norm_eps": config.rms_norm_eps,
            "vocab_size": config.vocab_size,
            "attn_output_gate": True,
        },
        "transformers": __import__("transformers").__version__,
        "input_ids": input_ids.tolist(),
        "layers": capture["layers"],
        "ffn": capture["ffn"],
        "routers": capture["routers"],
        "logits": capture["logits"],
    }

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    config.save_pretrained(model_dir)
    # `use_gated_attention` is not a declared field of the config class (its
    # `validate_architecture` reads it with a default of true), so
    # `save_pretrained` drops it. The published checkpoint sets it, and it is
    # what makes the loader split the fused query projection at load time
    # instead of fusing the projection at run time, so the fixture carries it
    # too.
    saved = json.loads((model_dir / "config.json").read_text())
    saved["use_gated_attention"] = True
    (model_dir / "config.json").write_text(json.dumps(saved, indent=2) + "\n")
    state = on_disk_state(config, model.state_dict())
    save_file(state, model_dir / "model.safetensors")

    # The directory is what the container is packed from, so it has to reload
    # into the model that produced the captures. This is what validates the
    # on-disk naming above against the reference's own conversion mapping.
    reloaded = MiniCPM5MoeForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, use_kernels=False
    )
    reloaded.eval()
    with torch.no_grad():
        again = reloaded(input_ids=input_ids, use_cache=False)
    diff = (again.logits - torch.tensor(capture["logits"])).abs().max().item()
    if diff > 1e-5:
        raise SystemExit(f"reloaded checkpoint differs from the reference: {diff}")
    print(f"wrote {model_dir} (reload diff {diff:.3e})", file=sys.stderr)

    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
