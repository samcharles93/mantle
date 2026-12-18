#!/usr/bin/env python3
"""Generate a small float32 Qwen3.5-MoE reference fixture and per-layer captures."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

SEED = 20261218
PERTURB_SEED = 20261219
PERTURB_STD = 0.1
DT_BIAS_STD = 1.0
PROMPT_LEN = 16
TEXT_PREFIX = "model.language_model."


def tiny_config():
    return AutoConfig.for_model(
        "qwen3_5_moe_text",
        vocab_size=64,
        hidden_size=64,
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
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=24,
        num_experts=6,
        num_experts_per_tok=2,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        initializer_range=0.08,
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
    """Break zero/one initialisations so norm signs, DeltaNet gates, and
    shared-expert gates visibly matter under parity checks."""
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
    captured = {"layers": [], "mixers": [], "ffn": [], "routers": []}
    handles = []

    def layer_hook(module, args, output):
        captured["layers"].append(
            {"input": tensor_list(args[0]), "output": tensor_list(first(output))}
        )

    def mixer_hook(module, args, output):
        captured["mixers"].append(tensor_list(first(output)))

    def ffn_hook(module, args, output):
        captured["ffn"].append(
            {"input": tensor_list(args[0]), "output": tensor_list(first(output))}
        )

    def router_hook(module, args, output):
        router_logits, router_scores, router_indices = output
        captured["routers"].append(
            {
                "logits": tensor_list(router_logits),
                "weights": tensor_list(router_scores),
                "indices": router_indices.detach().to(torch.int64).numpy().tolist(),
            }
        )

    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(layer_hook))
        mixer = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn")
        handles.append(mixer.register_forward_hook(mixer_hook))
        handles.append(layer.mlp.register_forward_hook(ffn_hook))
        handles.append(layer.mlp.gate.register_forward_hook(router_hook))

    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    captured["logits"] = tensor_list(out.logits)
    return captured


def published_config(config) -> dict:
    """Published Qwen3.5-MoE config: `text_config` under a VLM wrapper."""
    text = config.to_dict()
    text["model_type"] = "qwen3_5_moe_text"
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text,
        "tie_word_embeddings": config.tie_word_embeddings,
    }


def on_disk_state(state: dict, tied: bool) -> dict:
    out = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            if not tied:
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

    reloaded = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    reloaded = reloaded.to(torch.float32).eval()
    missing, unexpected = reloaded.load_state_dict(
        from_disk_state(load_file(model_dir / "model.safetensors")), strict=True
    )
    if missing or unexpected:
        raise SystemExit(f"reload: missing {missing}, unexpected {unexpected}")
    with torch.no_grad():
        again = reloaded(input_ids=input_ids, use_cache=False)
        cached_logits = []
        cache = None
        for pos in range(PROMPT_LEN):
            step = reloaded(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache,
                use_cache=True,
            )
            cache = step.past_key_values
            cached_logits.append(step.logits)
        cached = torch.cat(cached_logits, dim=1)
    ref_logits = torch.tensor(capture["logits"])
    reload_diff = (again.logits - ref_logits).abs().max().item()
    cache_diff = (cached - ref_logits).abs().max().item()
    if reload_diff > 0.0:
        raise SystemExit(f"reloaded checkpoint differs from reference: {reload_diff}")
    print(
        f"wrote {model_dir} (reload diff {reload_diff:.3e}, cache diff {cache_diff:.3e})",
        file=sys.stderr,
    )

    result = {
        "config": {
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "layer_types": config.layer_types,
            "linear_num_key_heads": config.linear_num_key_heads,
            "linear_num_value_heads": config.linear_num_value_heads,
            "moe_intermediate_size": config.moe_intermediate_size,
            "shared_expert_intermediate_size": config.shared_expert_intermediate_size,
            "num_experts": config.num_experts,
            "num_experts_per_tok": config.num_experts_per_tok,
            "rms_norm_eps": config.rms_norm_eps,
            "vocab_size": config.vocab_size,
            "perturbed_tensors": touched,
        },
        "transformers": __import__("transformers").__version__,
        "input_ids": input_ids.tolist(),
        "layers": capture["layers"],
        "mixers": capture["mixers"],
        "ffn": capture["ffn"],
        "routers": capture["routers"],
        "logits": capture["logits"],
    }
    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(
        f"wrote {out} ({out.stat().st_size} bytes), {touched} tensors perturbed",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
