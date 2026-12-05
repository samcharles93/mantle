#!/usr/bin/env python3
"""Diff a `mantle trace` dump against an `hf_dump_reference.py` reference.

    compare_trace.py trace.json ref.json [--tol 1e-4]

Prints, per layer, the worst absolute difference, the per-position breakdown and the
magnitude of the tensor, then the logits and the top-8 on both sides. Exits non-zero
when a layer or the logits exceed the tolerance.

Two things it handles that a hand-written diff gets wrong:

- The **last hidden entry** is excluded from the strict comparison. HF appends the
  state after `model.norm`, while a trace's last entry is the raw residual, so the
  pair is reported separately with a warning instead of counting as a failure.
- **Growth**. A diff that multiplies by a constant per layer is accumulation (bf16
  reference, or reassociation). A diff that steps once has a discrete cause, and the
  step's layer is printed as the first suspect.

Reading the output:

    flat      arithmetic order and rounding, the tolerance covers it
    growth    accumulating scale error, or a reference in the wrong dtype
    step      a discrete decision changed at that layer (expert selection, a mask)
    flat+big  naming: a transposed weight, a wrong norm candidate, an offset
"""

import argparse
import json
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", help="mantle trace JSON")
    parser.add_argument("reference", help="hf_dump_reference.py JSON")
    parser.add_argument("--tol", type=float, default=1e-4, help="absolute tolerance")
    parser.add_argument("--top", type=int, default=8)
    return parser.parse_args()


def max_diff(a, b) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def row_diffs(got, want) -> list:
    """Per-position worst difference for a [positions][hidden] pair."""
    if len(got) != len(want):
        raise SystemExit(f"compare_trace: {len(got)} trace positions against {len(want)} reference ones")
    out = []
    for got_row, want_row in zip(got, want):
        if len(got_row) != len(want_row):
            raise SystemExit(
                f"compare_trace: row widths differ, {len(got_row)} against {len(want_row)}"
            )
        out.append(max_diff(got_row, want_row))
    return out


def scale(rows) -> float:
    return max((abs(value) for row in rows for value in row), default=0.0)


def main() -> None:
    args = parse_args()
    trace = json.load(open(args.trace))
    reference = json.load(open(args.reference))

    if trace.get("token_ids") and trace["token_ids"] != reference["ids"]:
        raise SystemExit(
            "compare_trace: the two sides tokenised differently\n"
            f"  trace {trace['token_ids']}\n  reference {reference['ids']}\n"
            "rerun one side with --ids / --no-template"
        )
    print(f"positions {len(reference['ids'])}  dtype {reference['dtype']}  tol {args.tol:g}")

    failures = 0
    worst = (0.0, -1)
    got_hidden = trace["hidden_states"]
    want_hidden = reference["hidden"]
    pairs = min(len(got_hidden), len(want_hidden))

    previous = None
    for index in range(pairs - 1):
        diffs = row_diffs(got_hidden[index], want_hidden[index])
        layer = index - 1
        label = "embedding" if layer == -1 else f"layer {layer:3d}"
        worst_here = max(diffs)
        if worst_here > worst[0]:
            worst = (worst_here, index)
        ratio = "" if not previous else f"  x{worst_here / previous:.2f}" if previous > 0 else ""
        flag = "  OVER" if worst_here > args.tol else ""
        print(
            f"{label}: max {worst_here:.4e}  scale {scale(want_hidden[index]):.3f}"
            f"  per-position {[f'{value:.2e}' for value in diffs]}{ratio}{flag}"
        )
        if worst_here > args.tol:
            failures += 1
        previous = worst_here

    if pairs > 0:
        last = row_diffs(got_hidden[pairs - 1], want_hidden[pairs - 1])
        print(
            f"final entry (excluded): max {max(last):.4e}"
            "  HF appends the post-norm state here, so this is expected to be large"
        )

    got_logits = trace["last_token_logits"]
    want_logits = reference["logits_last"]
    logits_diff = max_diff(got_logits, want_logits)
    order_got = sorted(range(len(got_logits)), key=lambda i: -got_logits[i])[: args.top]
    order_want = sorted(range(len(want_logits)), key=lambda i: -want_logits[i])[: args.top]
    print(f"\nlogits: max {logits_diff:.4e}  trace top{args.top} {order_got}  reference top{args.top} {order_want}")
    if order_got != order_want:
        print("  ranking differs; compare the values before calling it a bug")
    if logits_diff > args.tol:
        failures += 1

    if failures:
        print(f"\n{failures} comparison(s) over {args.tol:g}")
        if worst[1] >= 0:
            print(f"worst layer entry {worst[1]} (layer {worst[1] - 1}) at {worst[0]:.4e}")
        raise SystemExit(1)
    print(f"\nwithin {args.tol:g}")


if __name__ == "__main__":
    main()
