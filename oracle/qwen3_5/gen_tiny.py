#!/usr/bin/env python3
"""Tiny Qwen3.5 oracle fixtures.

Builds a random Qwen3.5 text model (4 layers, hidden 64: three Gated DeltaNet
layers and one gated full-attention layer, the published 3:1 pattern), runs the
reference forward in float32 on a 16-token prompt and dumps what the Rust port
is gated against: every decoder layer's input and output, every layer's token
mixer output (DeltaNet or attention), and the full-sequence logits.

Why tiny: the smallest published checkpoint is 0.8B and lives outside the repo,
so a gate on it skips wherever the model directory is absent. Four layers
exercise the DeltaNet conv, recurrence, grouped value heads and gated norm, the
gated attention with partial interleaved rotary, and the tied head in seconds.

Run with a venv holding a transformers that has Qwen3.5 (`qwen3_5_text`):

    <venv>/bin/python -I oracle/qwen3_5/gen_tiny.py

Output: `tiny.json` and `tiny-model/` next to this script. Deterministic: one
seed, float32 CPU, eager attention, the torch DeltaNet path (no fused kernels).

`tiny-model/` is written the way the published checkpoints are: a
`Qwen3_5ForConditionalGeneration` config with the text model under
`text_config`, and tensors under `model.language_model.`, with the head tied to
the embedding as on the 0.8B, 2B and 4B checkpoints. No vision tower is saved;
the loader reads only the text model. The script reloads the saved tensors into
a fresh text model and refuses to write the fixture unless it reproduces the
logits exactly, which is what keeps the container and `tiny.json` together.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): Qwen3.5's RMSNorms are one-centred and start at
zero, the DeltaNet output norm and `dt_bias` start at one in every layer, so an
unperturbed fixture could not see a dropped norm weight, a missing one-centring,
or one layer's `dt_bias` read for another's.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

SEED = 20261214
PERTURB_SEED = 20261215
PERTURB_STD = 0.1
# `dt_bias` passes through softplus and an exponential decay, so a 10% scale
# moves the model by about 1e-6, under any useful tolerance. Unit noise makes a
# layer's own `dt_bias` matter (measured in the README).
DT_BIAS_STD = 1.0
PROMPT_LEN = 16
TEXT_PREFIX = "model.language_model."


def tiny_config():
    return AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        # Two key heads shared by four value heads: the published checkpoints
        # group value heads over key heads (16 over 32 on 4B), and a 1:1 model
        # would not see a wrong grouping.
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        hidden_act="silu",
        # Not the published 1e-6, so a hardcoded epsilon is visible.
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        # The published rotary: a quarter of each head, interleaved multimodal
        # sections. A text prompt gives every section the same position, so
        # this reduces to plain partial rotary, which is what has to be right.
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 250_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        eos_token_id=1,
        attn_implementation="eager",
    )


def perturb_learned_constants(model) -> int:
    """Break the constants the reference initialiser leaves flat.

    A norm weight that starts at zero (one-centred) gains noise; one that starts
    at one is scaled by one plus noise. The DeltaNet `dt_bias` starts at one in
    every layer and gains unit noise. Only those tensors are touched,
    from their own seeded generator. Returns how many tensors were touched.
    """
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    touched = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not (name.endswith("norm.weight") or name.endswith("dt_bias")):
                continue
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
            if name.endswith("dt_bias"):
                parameter.add_(DT_BIAS_STD * noise)
            elif torch.count_nonzero(parameter) == 0:
                parameter.add_(PERTURB_STD * noise)
            else:
                parameter.mul_(1.0 + PERTURB_STD * noise)
            touched += 1
    return touched


def tensor_list(value):
    return value.detach().to(torch.float32).numpy().tolist()


def first(output):
    return output[0] if isinstance(output, tuple) else output


def run(model, input_ids):
    captured = {"layers": [], "mixers": []}
    handles = []

    def layer_hook(module, args, output):
        captured["layers"].append(
            {"input": tensor_list(args[0]), "output": tensor_list(first(output))}
        )

    def mixer_hook(module, args, output):
        # The token mixer's own output, before the residual add, so a gate can
        # tell a DeltaNet error from an attention one.
        captured["mixers"].append(tensor_list(first(output)))

    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(layer_hook))
        mixer = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn")
        handles.append(mixer.register_forward_hook(mixer_hook))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    captured["logits"] = tensor_list(out.logits)
    return captured


def published_config(config) -> dict:
    """The config.json of a published checkpoint: the text model nested under
    `text_config` of a conditional-generation model."""
    text = config.to_dict()
    text["model_type"] = "qwen3_5_text"
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": text,
        "tie_word_embeddings": config.tie_word_embeddings,
    }


def on_disk_state(state: dict, tied: bool) -> dict:
    out = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            if tied:
                continue
            out[name] = tensor.contiguous()
            continue
        if not name.startswith("model."):
            raise SystemExit(f"unexpected tensor outside the text model: {name}")
        out[TEXT_PREFIX + name[len("model.") :]] = tensor.contiguous()
    return out


def from_disk_state(state: dict) -> dict:
    return {
        "model." + name[len(TEXT_PREFIX) :] if name.startswith(TEXT_PREFIX) else name: tensor
        for name, tensor in state.items()
    }


def main() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    config = tiny_config()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model = model.to(torch.float32).eval()
    touched = perturb_learned_constants(model)

    # Starting at 2: token 1 is this config's eos id.
    input_ids = torch.tensor([list(range(2, 2 + PROMPT_LEN))], dtype=torch.long)
    capture = run(model, input_ids)
    if len(capture["layers"]) != config.num_hidden_layers:
        raise SystemExit(f"expected {config.num_hidden_layers} layer captures")

    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(published_config(config), indent=2) + "\n"
    )
    state = on_disk_state(model.state_dict(), config.tie_word_embeddings)
    save_file(state, model_dir / "model.safetensors")

    # Reload the saved tensors into a fresh model: the saved names and the tie
    # have to give back the model that produced the captures.
    torch.manual_seed(SEED + 1)
    reloaded = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    reloaded = reloaded.to(torch.float32).eval()
    from safetensors.torch import load_file

    missing, unexpected = reloaded.load_state_dict(
        from_disk_state(load_file(model_dir / "model.safetensors")), strict=False
    )
    missing = [name for name in missing if name != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"reload: missing {missing}, unexpected {unexpected}")
    reloaded.tie_weights()
    with torch.no_grad():
        again = reloaded(input_ids=input_ids, use_cache=False)
    diff = (again.logits - torch.tensor(capture["logits"])).abs().max().item()
    if diff > 0.0:
        raise SystemExit(f"reloaded checkpoint differs from the reference: {diff}")
    print(f"wrote {model_dir} (reload diff {diff:.3e})", file=sys.stderr)

    result = {
        "config": {
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "layer_types": config.layer_types,
            "linear_num_key_heads": config.linear_num_key_heads,
            "linear_num_value_heads": config.linear_num_value_heads,
            "rms_norm_eps": config.rms_norm_eps,
            "vocab_size": config.vocab_size,
            "perturbed_tensors": touched,
        },
        "transformers": __import__("transformers").__version__,
        "input_ids": input_ids.tolist(),
        "layers": capture["layers"],
        "mixers": capture["mixers"],
        "logits": capture["logits"],
    }
    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size} bytes), {touched} tensors perturbed", file=sys.stderr)


if __name__ == "__main__":
    main()
