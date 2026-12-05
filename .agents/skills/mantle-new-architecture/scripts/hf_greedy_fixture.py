#!/usr/bin/env python3
"""Greedy reference fixture for a published checkpoint, for the full-parity tier.

Records the prompt's literal ids, the greedy continuation, and the top of each step's
logits, so a Rust gate can compare a whole-model run without committing the
checkpoint (which is 16 GB for the case this was written for).

    hf_greedy_fixture.py /work/models/hf_repos/<model> --prompt "The capital of France is" \
        --out oracle/<arch>/real_greedy.json

Float32 unless told otherwise. A bfloat16 greedy sequence is not a gate: see
`references/parity-in-practice.md`, and expect the fixture to say which dtype made it.

The top-1 margin is recorded per step and checked: a step where top-1 and top-2 are
within 0.05 logits is a coin flip between two correct implementations, so the script
refuses to write such a fixture unless `--allow-thin-margin` says the prompt is
deliberate.
"""

import argparse
import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
THIN_MARGIN = 0.05


def die(message: str) -> None:
    print(f"hf_greedy_fixture: {message}", file=sys.stderr)
    raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--ids", help="comma separated literal ids")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-thin-margin", action="store_true")
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)

    if args.ids:
        prompt_ids = [int(part) for part in args.ids.replace(" ", "").split(",") if part]
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        prompt_ids = tokenizer(args.prompt, return_tensors="pt").input_ids[0].tolist()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=DTYPES[args.dtype], attn_implementation="eager"
    )
    model.eval()

    steps = []
    tokens = list(prompt_ids)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([tokens]), use_cache=True)
        cache = out.past_key_values
        logits = out.logits[0, -1].float()
        for _ in range(args.steps):
            values, indices = torch.topk(logits, max(args.top, 2))
            steps.append(
                {
                    "argmax": int(indices[0]),
                    "top_indices": indices[: args.top].tolist(),
                    "top_logits": values[: args.top].tolist(),
                    "margin": float(values[0] - values[1]),
                }
            )
            tokens.append(int(indices[0]))
            out = model(
                input_ids=torch.tensor([[tokens[-1]]]), past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            logits = out.logits[0, -1].float()

    thin = [index for index, step in enumerate(steps) if step["margin"] < THIN_MARGIN]
    fixture = {
        "model": args.model_dir.rstrip("/").rsplit("/", 1)[-1],
        "dtype": args.dtype,
        "transformers": transformers.__version__,
        "prompt": args.prompt,
        "prompt_ids": prompt_ids,
        "greedy": [step["argmax"] for step in steps],
        "steps": steps,
        "generated_text": None
        if args.ids
        else AutoTokenizer.from_pretrained(args.model_dir).decode(
            tokens, skip_special_tokens=False
        ),
    }
    with open(args.out, "w") as handle:
        json.dump(fixture, handle, indent=2)
        handle.write("\n")

    print(f"prompt ids {prompt_ids}", file=sys.stderr)
    print(f"greedy {fixture['greedy']}", file=sys.stderr)
    print(f"smallest margin {min(step['margin'] for step in steps):.3f}", file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)
    if thin and not args.allow_thin_margin:
        die(
            f"steps {thin} sit within {THIN_MARGIN} logits of a tie; change the prompt, or "
            "pass --allow-thin-margin if the thin margin is the point"
        )


if __name__ == "__main__":
    main()
