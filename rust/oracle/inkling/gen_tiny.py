#!/usr/bin/env python3
"""Tiny Inkling-2-Mini oracle fixtures.

Builds a random `Inkling2LoopTextConfig`, runs the reference forward at
`loop_num_passes` 1, 2 and 3 with the same weights, and dumps every executed
decoder step's input and output, the router outputs (logits, weights, expert
indices), the message-gate outputs and the final logits. The Rust single-pass
and loop implementations are gated against this file; `passes = 1` is the plain
12-layer model with no messages, which is the first gate.

Why tiny: the published checkpoint is 20 GB and three passes take minutes; a
12-layer, 64-wide, 4-expert model with a 6-layer loop exercises every
mechanism (sliding and full layers, inside and outside the loop, block
attention residuals, relative bias and sinks, short convolutions, softcapped
MoE, message gates) at a cost of seconds.

Run with a venv holding transformers main (the 5.22 release has base Inkling
but not Inkling2):

    python3 -m venv /work/scratch/inkling-venv
    /work/scratch/inkling-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /work/scratch/inkling-venv/bin/pip install "git+https://github.com/huggingface/transformers"
    /work/scratch/inkling-venv/bin/python gen_tiny.py

Output: `tiny.json` next to this script. Deterministic: one seed, float32 CPU,
eager attention.

The checkpoint's learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference sets every norm weight and clip
scale to 1 and every block-residual query to 0, which hides those values from
the gates. The perturbation is seeded separately and touches nothing else.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

SEED = 20261201
PERTURB_SEED = 20261202
PERTURB_STD = 0.1
PASSES = (1, 2, 3)
LAYER_CLASSES = {
    "Inkling2LoopSlidingDecoderLayer",
    "Inkling2LoopSlidingLoopDecoderLayer",
    "Inkling2LoopFullDecoderLayer",
    "Inkling2LoopFullLoopDecoderLayer",
}


def tiny_config(passes: int) -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=64,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=16,
        log_scaling_n_floor=8,
        log_scaling_alpha=0.1,
        n_layers_per_attn_res_block=3,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        route_scale=8.0,
        rms_norm_eps=1e-6,
        conv_kernel_size=4,
        loop_layer_index_start=3,
        loop_layer_index_end=9,
        loop_num_passes=passes,
        loop_gate_rank=8,
        max_position_embeddings=64,
        eos_token_id=None,
        pad_token_id=None,
        bos_token_id=None,
        attn_implementation="eager",
    )


def perturb_learned_constants(model) -> None:
    """Break the constants the reference initialiser leaves behind.

    Every RMSNorm weight and L2 clip scale starts at 1 and every block-residual
    query at 0, so a fixture built from the unperturbed checkpoint cannot see a
    dropped weight multiply, a dropped clip scale or a swapped query. This
    touches only those parameters, with its own seeded generator, so every other
    weight stays exactly as the reference initialised it.
    """
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm.scale"):
                noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
                parameter.mul_(1.0 + PERTURB_STD * noise)
            elif name.endswith("query"):
                noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
                parameter.copy_(PERTURB_STD * noise)


def tensor_list(value):
    return value.detach().to(torch.float32).numpy().tolist()


MECHANISM_CLASSES = {
    "Inkling2LoopBlockAttentionResidual",
    "Inkling2LoopMessageAttentionResidual",
    "Inkling2LoopRelativePositionBias",
    "Inkling2LoopDynamicShortConvolution",
    "Inkling2LoopShortConvolution",
    "Inkling2LoopL2Clip",
    "Inkling2LoopScaledL2Clip",
    "Inkling2LoopLogScale",
    "Inkling2LoopLogScaledL2Clip",
}


def run(model, input_ids):
    captured = {"steps": [], "routers": [], "gates": [], "mechanisms": []}
    handles = []

    def layer_hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["steps"].append(
            {
                "class": type(module).__name__,
                "input": tensor_list(args[0]),
                "output": tensor_list(hidden),
            }
        )

    def router_hook(module, args, output):
        logits, weights, indices = output
        captured["routers"].append(
            {
                "logits": tensor_list(logits),
                "weights": tensor_list(weights),
                "indices": indices.tolist(),
            }
        )

    def gate_hook(module, args, output):
        captured["gates"].append({"output": tensor_list(output)})

    for name, module in model.named_modules():
        cls = type(module).__name__
        if cls in LAYER_CLASSES:
            handles.append(module.register_forward_hook(layer_hook))
        elif cls == "Inkling2LoopTopKRouter":
            handles.append(module.register_forward_hook(router_hook))
        elif cls == "Inkling2LoopMessageGate":
            handles.append(module.register_forward_hook(gate_hook))
        elif (
            name.endswith(".sink_proj")
            or name.endswith(".v_proj.norm")
            or cls in MECHANISM_CLASSES
        ):
            def mechanism_hook(module, args, output, cls=cls, name=name):
                # The block attention residual returns one tensor per query
                # (three on full layers: q, k, v inputs); every other class
                # returns a single tensor. Record each query separately and
                # tag the module so the fixture is self-describing.
                values = output if isinstance(output, (tuple, list)) else (output,)
                if name.endswith(".sink_proj"):
                    label = "sink_proj"
                elif name.endswith(".v_proj.norm"):
                    label = "v_norm"
                else:
                    label = cls
                for query, value in enumerate(values):
                    captured["mechanisms"].append(
                        {
                            "class": label,
                            "name": name,
                            "query": query,
                            "queries": len(values),
                            "output": tensor_list(value),
                        }
                    )

            handles.append(module.register_forward_hook(mechanism_hook))
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    captured["logits"] = tensor_list(out.logits)
    return captured


def main() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    base = tiny_config(PASSES[-1])
    model = Inkling2LoopForCausalLM(base).to(torch.float32).eval()
    perturb_learned_constants(model)
    state = model.state_dict()

    # 24 tokens: past both relative extents (8 sliding, 16 full), past the
    # log-scale floor (8) and far enough past the sliding window for the window
    # to drop keys from position 8.
    input_ids = torch.tensor([list(range(1, 25))], dtype=torch.long)
    result = {
        "config": {
            "hidden_size": base.hidden_size,
            "num_hidden_layers": base.num_hidden_layers,
            "num_attention_heads": base.num_attention_heads,
            "num_key_value_heads": base.num_key_value_heads,
            "head_dim": base.head_dim,
            "sliding_window_size": base.sliding_window_size,
            "d_rel": base.d_rel,
            "rel_extent": base.rel_extent,
            "n_layers_per_attn_res_block": base.n_layers_per_attn_res_block,
            "moe_intermediate_size": base.moe_intermediate_size,
            "n_routed_experts": base.n_routed_experts,
            "num_experts_per_tok": base.num_experts_per_tok,
            "route_scale": base.route_scale,
            "loop_layer_index_start": base.loop_layer_index_start,
            "loop_layer_index_end": base.loop_layer_index_end,
            "loop_gate_rank": base.loop_gate_rank,
            "vocab_size": base.vocab_size,
            "layer_types": list(base.layer_types),
        },
        "input_ids": input_ids.tolist(),
        "passes": [],
    }

    for passes in PASSES:
        config = tiny_config(passes)
        candidate = Inkling2LoopForCausalLM(config).to(torch.float32)
        candidate.load_state_dict(state)
        candidate.eval()
        capture = run(candidate, input_ids)
        capture["passes"] = passes
        result["passes"].append(capture)
        print(
            f"passes={passes}: {len(capture['steps'])} executed steps, "
            f"{len(capture['routers'])} router calls, {len(capture['gates'])} gate calls, "
            f"{len(capture['mechanisms'])} mechanism outputs",
            file=sys.stderr,
        )

    out = Path(__file__).with_name("tiny.json")
    out.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size} bytes)", file=sys.stderr)

    # The same weights as a loadable checkpoint, so the Rust loader can be
    # developed and tested against a real container before the full model.
    model_dir = Path(__file__).with_name("tiny-model")
    model_dir.mkdir(exist_ok=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    print(f"wrote {model_dir} ({sum(p.stat().st_size for p in model_dir.glob('*'))} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
