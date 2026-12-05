#!/usr/bin/env python3
"""Per-layer hidden states and last-position logits from a HF checkpoint.

The other half of `scripts/compare_trace.py`: this dumps what a
`mantle trace <model>.mcf --no-template --prompt ...` dump holds, from the
transformers implementation of the same checkpoint, so a divergence can be
localised to a layer instead of inferred from the final logits.

    # both sides must see the same ids: pass --ids, or reuse the ids printed here
    hf_dump_reference.py /work/models/hf_repos/<model> --prompt "The capital of France is" \
        --out /work/agent-scratch/<task>/ref.json
    mantle trace <model>.mcf --no-template --prompt "The capital of France is" \
        --out /work/agent-scratch/<task>/trace.json
    compare_trace.py /work/agent-scratch/<task>/trace.json /work/agent-scratch/<task>/ref.json

Float32 by default. A bfloat16 reference is not a reference: its output rounding is
amplified through the residual stream, so it disagrees with any other correct
implementation by the last layers. See `references/parity-in-practice.md`.
"""

import argparse
import json
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def die(message: str) -> None:
    print(f"hf_dump_reference: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_ids(text: str) -> list:
    try:
        return [int(part) for part in text.replace(" ", "").split(",") if part]
    except ValueError as error:
        die(f"--ids wants comma-separated integers: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", help="HF checkpoint directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="prompt text, tokenised with the checkpoint's tokenizer")
    source.add_argument("--ids", help="literal token ids, comma separated")
    parser.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    parser.add_argument("--out", default="hf-reference.json")
    parser.add_argument("--top", type=int, default=8, help="top-k logits to record")
    parser.add_argument("--no-hidden", action="store_true", help="logits only, for a big model")
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)

    ids = parse_ids(args.ids) if args.ids else None
    if ids is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        ids = tokenizer(args.prompt, return_tensors="pt").input_ids[0].tolist()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=DTYPES[args.dtype], attn_implementation="eager"
    )
    model.eval()

    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([ids]),
            use_cache=False,
            output_hidden_states=not args.no_hidden,
        )

    logits = out.logits[0, -1].float()
    values, indices = torch.topk(logits, args.top)
    reference = {
        "model_dir": args.model_dir,
        "model_class": type(model).__name__,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "prompt": args.prompt,
        "ids": ids,
        "hidden": []
        if args.no_hidden
        else [
            state[0].to(torch.float32).tolist()
            for state in out.hidden_states
        ],
        "logits_last": logits.tolist(),
        "top_indices": indices.tolist(),
        "top_logits": [round(value, 6) for value in values.tolist()],
    }
    with open(args.out, "w") as handle:
        json.dump(reference, handle, separators=(",", ":"))

    print(
        f"ids {ids}\nhidden entries {len(reference['hidden'])} "
        f"(embedding plus every layer; the last is post-norm in most architectures)\n"
        f"top{args.top} {indices.tolist()} {[round(v, 3) for v in values.tolist()]}\n"
        f"wrote {args.out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
