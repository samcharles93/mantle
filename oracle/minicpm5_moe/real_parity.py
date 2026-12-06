#!/usr/bin/env python3
"""Greedy reference for the published MiniCPM5-15B-A2.5B checkpoint.

Runs the HF implementation for a fixed prompt with greedy decoding and writes
the token ids and the top of each step's logits, so the `full-parity` tier can
compare a whole-model run without shipping the 28 GB checkpoint.

The ids are recorded, not re-tokenised: the Rust gate feeds literal ids, so no
tokenizer is involved on that side.

Run with a venv holding transformers with `MiniCPM5Moe` (5.25 or later), on
`PYTHONPATH` because the reference venv still carries 5.22:

    PYTHONPATH=<transformers 5.25 site-packages> /work/models/ref-venv/bin/python real_parity.py

`from_pretrained` on 5.25 also needs the `kernels` package unless `use_kernels`
is false, which is why this passes the flag.

This is not `scripts/hf_greedy_fixture.py`: that script records the greedy steps
and refuses a thin top-1 margin, which is the right gate for a float32
reference, but it does not record per-layer residuals and it cannot run this
checkpoint's bfloat16 load on this host. The margin guard and the recorded
versions are copied from it so the two fixtures stay comparable.

The run is bfloat16, not the float32 the smaller oracles use. This checkpoint's
float32 weights are 60 GB and the host does not have them, so the numeric tier
here is weaker by construction: bfloat16 output rounding displaces the residual
stream ~0.4% per layer and the model amplifies that, so two correct
implementations differ in the tenths of a logit by mid-depth. The fixture
therefore carries the last position's residual after every decoder layer
(`layers`, ~0.6 MB) as well as the greedy continuation, and the Rust gate
compares the residual relative to each layer's own scale. That per-layer shape
is what a structural error fails: it moves one layer by tens of percent while
the bf16 floor is a couple of percent. The exact arithmetic is gated in float32
by `tiny.json` and by the ops tests.

Output: `real_greedy.json` next to this script. ~30 GB of RAM and a few minutes
on the CPU.
"""

import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path("/work/models/hf_repos/MiniCPM5-15B-A2.5B")
PROMPT = "The capital of France is"
STEPS = 16
TOP = 8
# Steps whose top-1 margin is under this cannot gate a token; the Rust side
# skips them. Same value as `scripts/hf_greedy_fixture.py`.
THIN_MARGIN = 0.05


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[0].tolist()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="eager", use_kernels=False
    )
    model.eval()

    tokens = list(prompt_ids)
    steps = []
    layers = []

    def hook(module, hook_args, output):
        tensor = output[0] if isinstance(output, tuple) else output
        layers.append(tensor[0, -1].detach().to(torch.float32).tolist())

    handles = [
        layer.register_forward_hook(hook) for layer in model.model.layers
    ]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([tokens]), use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0, -1].float()
        for _ in range(STEPS):
            values, indices = torch.topk(logits, TOP)
            choice = int(indices[0])
            steps.append(
                {
                    "argmax": choice,
                    "top_indices": indices.tolist(),
                    "top_logits": values.tolist(),
                    "margin": float(values[0] - values[1]),
                }
            )
            tokens.append(choice)
            out = model(
                input_ids=torch.tensor([[choice]]), past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            logits = out.logits[0, -1].float()
    for handle in handles:
        handle.remove()
    # The hooks fire for the prompt forward and for all 16 decode steps; only
    # the prompt's residuals are comparable with `mantle trace` on the prompt.
    layers = layers[: len(model.model.layers)]

    # A thin margin is recorded, not refused: the gate uses the margin to decide
    # which steps it can compare at all, so a step where two correct
    # implementations may disagree is data rather than a broken fixture.
    thin = [index for index, step in enumerate(steps) if step["margin"] < THIN_MARGIN]
    if thin:
        print(f"thin top-1 margin at step(s) {thin}, ungated", file=sys.stderr)

    result = {
        "model": MODEL_DIR.name,
        "dtype": "bfloat16",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
        "layers": layers,
        "greedy": [step["argmax"] for step in steps],
        "steps": steps,
        "generated_text": tokenizer.decode(tokens, skip_special_tokens=False),
    }
    out = Path(__file__).with_name("real_greedy.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"prompt ids {prompt_ids}", file=sys.stderr)
    print(f"greedy {result['greedy']}", file=sys.stderr)
    print(f"text {result['generated_text']!r}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
