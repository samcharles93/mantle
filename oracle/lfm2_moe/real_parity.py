#!/usr/bin/env python3
"""Greedy reference for the published LFM2.5-8B-A1B checkpoint.

Runs the HF implementation for a fixed prompt with greedy decoding and writes
the token ids and the top of each step's logits, so the `full-parity` tier can
compare a whole-model run without shipping the 16 GB checkpoint.

The ids are recorded, not re-tokenised: the Rust gate feeds literal ids, so no
tokenizer is involved on that side.

Run with a venv holding transformers with `Lfm2Moe` (5.5 or later):

    /work/models/ref-venv/bin/python real_parity.py

The run is float32, not the checkpoint's own bfloat16: bfloat16 output rounding
displaces the residual stream by ~0.4% per layer, the model amplifies that, and
by layer 18 the two implementations disagree in the tens of a logit, which
reorders ranks 2..8. Float32 is the regime where a numeric gate means
something. Measured against Mantle in float32: every layer within 1.1e-5 and
the final logits within 5.7e-5, with the top eight in the same order.

Output: `real_greedy.json` next to this script. ~32 GB of RAM and a few minutes
on the CPU.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Lfm2MoeForCausalLM

MODEL_DIR = Path("/work/models/hf_repos/LFM2.5-8B-A1B")
PROMPT = "The capital of France is"
STEPS = 16
TOP = 8


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[0].tolist()

    model = Lfm2MoeForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    tokens = list(prompt_ids)
    steps = []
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
                }
            )
            tokens.append(choice)
            out = model(
                input_ids=torch.tensor([[choice]]), past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            logits = out.logits[0, -1].float()

    result = {
        "model": MODEL_DIR.name,
        "dtype": "float32",
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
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
