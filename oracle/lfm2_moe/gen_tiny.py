#!/usr/bin/env python3
"""Tiny LFM2-MoE oracle fixtures.

Builds a random `Lfm2MoeConfig` (4 layers, hidden 64, 6 experts, top-2, one
dense layer), runs the reference forward in float32 on a 12-token prompt and
dumps what the Rust port is gated against: every decoder layer's input and
output, every routed layer's normed MoE input and block output, the router
logits and the selected experts with their weights, and the full-sequence
logits.

Why tiny: the published checkpoint is 16 GB and a CPU forward takes minutes. A
4-layer model exercises both layer types (conv, full attention), the dense FFN
below `num_dense_layers`, and the routed block above it, at a cost of seconds.

Run with a venv holding transformers with `Lfm2Moe` (5.5 or later):

    /work/models/ref-venv/bin/python gen_tiny.py

Output: `tiny.json` and `tiny-model/` next to this script. Deterministic: one
seed, float32 CPU, eager attention.

`tiny-model/` is written in the published checkpoint's tensor naming
(`feed_forward.gate.weight`, `feed_forward.expert_bias`,
`feed_forward.experts.E.w1/w2/w3.weight`), which is what the loader's spec
names, so the fixture also gates the naming. The script reloads the directory
through `from_pretrained` (which merges the per-expert weights) and refuses to
write the fixture unless the reloaded model reproduces the logits exactly.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference initialiser sets every RMSNorm
weight to 1 and the expert bias to 0, which would hide a dropped norm weight
and the bias's selection-only role.
"""

import json
import struct
import sys
from pathlib import Path

import torch
from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

SEED = 20261215
PERTURB_SEED = 20261216
PERTURB_STD = 0.1
BIAS_SCALE = 0.5
PROMPT_LEN = 12
LAYER_TYPES = ["conv", "full_attention", "conv", "conv"]
NUM_DENSE_LAYERS = 1


def tiny_config() -> Lfm2MoeConfig:
    return Lfm2MoeConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=24,
        moe_intermediate_size=16,
        num_hidden_layers=len(LAYER_TYPES),
        layer_types=list(LAYER_TYPES),
        num_dense_layers=NUM_DENSE_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_L_cache=3,
        conv_bias=False,
        num_experts=6,
        num_experts_per_tok=2,
        norm_eps=1e-5,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        rope_theta=1_000_000.0,
        # Not 1.0: a port that ignores the field would still pass at 1.0.
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        use_expert_bias=True,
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
            if name.endswith("expert_bias"):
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
        out = output if isinstance(output, (tuple, list)) else (output,)
        entry = {"name": module_name(module)}
        if len(out) == 3:
            logits, weights, indices = out
            entry["weights"] = tensor_list(weights)
            entry["indices"] = indices.tolist()
        else:
            logits = out[0]
        entry["logits"] = tensor_list(logits)
        captured["routers"].append(entry)

    names = {module: name for name, module in model.named_modules()}

    def module_name(module):
        return names.get(module, "?")

    for name, module in model.named_modules():
        suffix = name.rsplit(".", 1)[-1]
        if type(module).__name__ == "Lfm2MoeDecoderLayer":
            handles.append(module.register_forward_hook(layer_hook))
        elif suffix == "feed_forward":
            handles.append(module.register_forward_hook(ffn_hook))
        elif suffix == "gate" and name.startswith("model.layers."):
            handles.append(module.register_forward_hook(router_hook))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    captured["logits"] = tensor_list(out.logits)
    return captured


def dumped_names(directory: Path) -> list:
    with open(directory / "model.safetensors", "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    return sorted(header)


def main() -> None:
    import transformers

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    config = tiny_config()
    model = Lfm2MoeForCausalLM(config).to(torch.float32).eval()
    perturb_learned_constants(model)

    input_ids = torch.tensor([list(range(1, 1 + PROMPT_LEN))], dtype=torch.long)
    capture = run(model, input_ids)

    router_layers = [
        layer
        for layer in range(config.num_hidden_layers)
        if layer >= config.num_dense_layers
    ]
    if len(capture["routers"]) != len(router_layers):
        raise SystemExit(
            f"expected {len(router_layers)} router captures, got {len(capture['routers'])}"
        )
    for entry in capture["routers"]:
        if "weights" not in entry:
            raise SystemExit(
                f"router {entry['name']} returned logits only; this transformers "
                "version does not expose the reference selection"
            )

    result = {
        "config": {
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "moe_intermediate_size": config.moe_intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "num_dense_layers": config.num_dense_layers,
            "num_experts": config.num_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "routed_scaling_factor": config.routed_scaling_factor,
            "norm_topk_prob": config.norm_topk_prob,
            "use_expert_bias": config.use_expert_bias,
            "conv_L_cache": config.conv_L_cache,
            "norm_eps": config.norm_eps,
            "vocab_size": config.vocab_size,
            "layer_types": list(config.layer_types),
        },
        "transformers": transformers.__version__,
        "input_ids": input_ids.tolist(),
        "layers": capture["layers"],
        "ffn": capture["ffn"],
        "routers": capture["routers"],
        "logits": capture["logits"],
    }

    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size} bytes)", file=sys.stderr)

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    names = dumped_names(model_dir)
    for wanted in ("feed_forward.gate.weight", "feed_forward.expert_bias",
                   "feed_forward.experts.0.w1.weight"):
        if not any(name.endswith(wanted) for name in names):
            raise SystemExit(f"checkpoint is missing {wanted}; names are {names}")

    # The directory is the fixture the container is packed from, so it has to
    # reload into the model that produced the captures.
    reloaded = Lfm2MoeForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    reloaded.eval()
    with torch.no_grad():
        again = reloaded(input_ids=input_ids, use_cache=False)
    diff = (again.logits - torch.tensor(capture["logits"])).abs().max().item()
    if diff > 1e-5:
        raise SystemExit(f"reloaded checkpoint differs from the reference: {diff}")
    print(f"wrote {model_dir} (reload diff {diff:.3e})", file=sys.stderr)


if __name__ == "__main__":
    main()
