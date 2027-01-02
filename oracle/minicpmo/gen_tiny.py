#!/usr/bin/env python3
"""Generate a tiny float32 MiniCPM-o 5.5 text reference fixture.

The published checkpoint wraps a Qwen3.5-MoE text decoder under `llm.` and
stores each routed expert as three separate compressed-tensors modules. This
fixture builds the same decoder at tiny scale with transformers
`Qwen3_5MoeForCausalLM`, writes it in that on-disk naming, reloads it from
the written files, and captures the production-reference arithmetic: per-layer
and per-mixer activations, the MoE block input/output, router logits and
selection, and full-sequence logits.

Run with the Qwen3.5 reference venv:

    /work/models/ref-venv-qwen35/bin/python -I oracle/minicpmo/gen_tiny.py
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

SEED = 20261222
PERTURB_SEED = 20261223
PERTURB_STD = 0.1
DT_BIAS_STD = 1.0
PROMPT_LEN = 16
TEXT_PREFIX = "llm.model."
EXPERT_LAYOUT = "separate"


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
    """Break zero/one initialisations so norm signs, DeltaNet gates and the
    gated shared expert visibly matter under parity checks."""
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
    """Flat MiniCPMO wrapper config: the text fields sit at the top level."""
    text = config.to_dict()
    text["architectures"] = ["MiniCPMO"]
    text["model_type"] = "minicpmo"
    text["text_model_type"] = "qwen3_5_moe_text"
    text["mrope_mode"] = "canvas"
    return text


def on_disk_state(state: dict, num_layers: int) -> dict:
    out = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            out["llm.lm_head.weight"] = tensor.contiguous()
            continue
        if not name.startswith("model."):
            raise SystemExit(f"unexpected tensor outside the text model: {name}")
        short = name[len("model.") :]
        out[TEXT_PREFIX + short] = tensor.contiguous()
    # Split each stacked expert stack into the per-expert modules the
    # compressed-tensors checkpoint carries.
    for layer in range(num_layers):
        prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts"
        gate_up = out.pop(f"{prefix}.gate_up_proj")
        down = out.pop(f"{prefix}.down_proj")
        experts, rows, hidden = gate_up.shape
        intermediate = rows // 2
        for expert in range(experts):
            out[f"{prefix}.{expert}.gate_proj.weight"] = gate_up[
                expert, :intermediate
            ].contiguous()
            out[f"{prefix}.{expert}.up_proj.weight"] = gate_up[
                expert, intermediate:
            ].contiguous()
            out[f"{prefix}.{expert}.down_proj.weight"] = down[expert].contiguous()
    return out


def from_disk_state(state: dict, num_layers: int) -> dict:
    out = {}
    expert_parts = {}
    for name, tensor in state.items():
        if name == "llm.lm_head.weight":
            out["lm_head.weight"] = tensor
            continue
        if not name.startswith(TEXT_PREFIX):
            raise SystemExit(f"unexpected tensor outside {TEXT_PREFIX}: {name}")
        short = "model." + name[len(TEXT_PREFIX) :]
        if ".mlp.experts." in name:
            base, marker = name.split(".mlp.experts.", 1)
            expert, leaf = marker.split(".", 1)
            head = base + ".mlp.experts"
            expert_parts.setdefault((head, int(expert)), {})[leaf] = tensor
        else:
            out[short] = tensor
    for layer in range(num_layers):
        head = f"{TEXT_PREFIX}layers.{layer}.mlp.experts"
        experts = sorted(
            expert for (key, expert) in expert_parts if key == head
        )
        gates = [expert_parts[(head, expert)]["gate_proj.weight"] for expert in experts]
        ups = [expert_parts[(head, expert)]["up_proj.weight"] for expert in experts]
        downs = [expert_parts[(head, expert)]["down_proj.weight"] for expert in experts]
        prefix = f"model.layers.{layer}.mlp.experts"
        out[prefix + ".gate_up_proj"] = torch.cat(
            [torch.stack(gates, dim=0), torch.stack(ups, dim=0)], dim=1
        )
        out[prefix + ".down_proj"] = torch.stack(downs, dim=0)
    return out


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
    state = on_disk_state(model.state_dict(), config.num_hidden_layers)
    save_file(state, model_dir / "model.safetensors")

    reloaded = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    reloaded = reloaded.to(torch.float32).eval()
    missing, unexpected = reloaded.load_state_dict(
        from_disk_state(load_file(model_dir / "model.safetensors"), config.num_hidden_layers),
        strict=True,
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
            "expert_layout": EXPERT_LAYOUT,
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
