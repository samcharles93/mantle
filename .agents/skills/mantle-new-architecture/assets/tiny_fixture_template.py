#!/usr/bin/env python3
"""Template: tiny oracle fixture for a new architecture.

Copy to `oracle/<arch>/gen_tiny.py` and fill the four `FILL(` blocks. Everything below
them is arch-agnostic: it perturbs the learned constants the initialiser leaves flat,
captures the reference through forward hooks, writes the JSON, saves the checkpoint in
checkpoint naming and refuses to leave a fixture whose checkpoint does not reload into
the same numbers.

    /work/models/ref-venv/bin/python gen_tiny.py
    mantle pack --input oracle/<arch>/tiny-model --output oracle/<arch>/tiny-model/tiny.mcf --dedup

Placeholders are marked `FILL(`, not the repo's placeholder marker, because
`scripts/check_todos.py` rejects that marker in tracked source and `.py` files under
`.agents/` are tracked and scanned.

Read `references/oracle-fixtures.md` for why each block is there.
"""

import json
import struct
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM  # FILL(arch): the arch's classes

# FILL(arch): the config class import, and the config below.
# ArchConfig = ...
SEED = 20260101
PERTURB_SEED = 20260102
PERTURB_STD = 0.1
BIAS_SCALE = 0.5
PROMPT_LEN = 12
# Both mixing layer types, one dense layer, the rest routed.
LAYER_TYPES = ["conv", "full_attention", "conv", "conv"]
NUM_DENSE_LAYERS = 1

# FILL(arch): the layer list attribute and the feed-forward attribute name.
LAYERS_ATTR = "model.layers"
FFN_ATTR = "feed_forward"


def tiny_config():
    """FILL(arch): the smallest config that exercises every mechanism.

    Must include: both mixing layer types, `num_dense_layers` below the layer count,
    more than one expert with top-k above one, a non-zero routed scale, a non-zero
    expert bias, and the reference's defaults for every bool.
    """
    raise SystemExit("fill in tiny_config() from the arch's config class")


def perturb_learned_constants(model) -> None:
    """Break the constants the initialiser leaves flat so the fixture can see them.

    RMSNorm weights start at 1 and router biases at 0 in every HF implementation, so
    an unperturbed fixture cannot see a dropped norm multiply or a mis-signed bias.
    Only those parameters are touched, from their own seed.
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
        captured["layers"].append({"input": tensor_list(args[0]), "output": tensor_list(output)})

    def ffn_hook(module, args, output):
        # The normed block input and the block's own output, so the routed block can
        # be gated in isolation from a tensor the layer diff cannot hide.
        captured["ffn"].append({"input": tensor_list(args[0]), "output": tensor_list(output)})

    def router_hook(module, args, output):
        values = output if isinstance(output, (tuple, list)) else (output,)
        if len(values) != 3:
            raise SystemExit(
                f"router {names.get(module, '?')} returned logits only: this transformers "
                "version does not expose the reference selection, so this file cannot gate it"
            )
        logits, weights, indices = values
        captured["routers"].append(
            {
                "name": names.get(module, "?"),
                "logits": tensor_list(logits),
                "weights": tensor_list(weights),
                "indices": indices.tolist(),
            }
        )

    names = {module: name for name, module in model.named_modules()}
    layers = model.get_submodule(LAYERS_ATTR)
    for layer in layers:
        handles.append(layer.register_forward_hook(layer_hook))
        ffn = getattr(layer, FFN_ATTR, None)
        if ffn is None:
            raise SystemExit(f"no {FFN_ATTR} on {type(layer).__name__}; fix FFN_ATTR")
        handles.append(ffn.register_forward_hook(ffn_hook))
        # The router is the feed-forward's own gate; its name differs per arch.
        for name, module in ffn.named_modules():
            if name.rsplit(".", 1)[-1] in ("gate", "router"):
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
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    config = tiny_config()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model = model.to(torch.float32).eval()
    perturb_learned_constants(model)

    input_ids = torch.tensor([list(range(1, 1 + PROMPT_LEN))], dtype=torch.long)
    capture = run(model, input_ids)

    routed = config.num_hidden_layers - config.num_dense_layers
    if len(capture["routers"]) != routed:
        raise SystemExit(f"expected {routed} router captures, got {len(capture['routers'])}")

    result = {
        "config": {
            # FILL(arch): the values the Rust gate asserts, at least
            # hidden_size, num_hidden_layers, num_dense_layers, num_experts,
            # num_experts_per_tok and the routed scale.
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
    # FILL(arch): the checkpoint naming this fixture is supposed to prove.
    for wanted in ():
        if not any(name.endswith(wanted) for name in dumped_names(model_dir)):
            raise SystemExit(f"checkpoint is missing {wanted}")

    # The directory is what the container is packed from, so it has to reload into the
    # model that produced the captures (from_pretrained applies conversion_mapping).
    reloaded = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    reloaded.eval()
    with torch.no_grad():
        again = reloaded(input_ids=input_ids, use_cache=False)
    diff = (again.logits - torch.tensor(capture["logits"])).abs().max().item()
    if diff > 1e-5:
        raise SystemExit(f"reloaded checkpoint differs from the reference: {diff}")
    print(f"wrote {model_dir} (reload diff {diff:.3e})", file=sys.stderr)


if __name__ == "__main__":
    main()
