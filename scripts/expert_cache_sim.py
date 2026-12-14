#!/usr/bin/env python3
"""Replay `mantle trace --routing-out` files against expert placement policies.

The question each policy answers: for a VRAM budget, what share of routed
expert reads would the GPU serve instead of the host? Every routed expert a
token touches counts as one read of that expert's bytes, so the hit rate is
the share of host traffic a cache removes.

Policies:
  layer     whole layers' expert slabs, as the load-time planner places them;
            every MoE layer is visited once per token, so any layers fit to the
            budget serve the same share, taken here as the first ones
  static    the experts the training files routed to most, fixed for the run
  oracle    the experts the evaluated file itself routed to most (an upper
            bound for any fixed set; not achievable at run time)
  lru       an online cache that admits every miss and evicts the least
            recently used expert
  lfu       an online cache that evicts the least frequently used expert, and
            admits a miss only when it has been routed at least as often as
            that expert, so one cold read cannot push out a hot expert

Usage:
  scripts/expert_cache_sim.py EVAL.json [--train A.json ...] [--budget-gb 0.5 1 2]
  scripts/expert_cache_sim.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

Key = tuple[int, int]  # (layer, expert)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reads(trace: dict, phase: str) -> list[Key]:
    """Every (layer, expert) read in token order for `prompt`, `decode` or `all`."""
    out: list[Key] = []
    for token in trace["tokens"]:
        if phase == "prompt" and token["decode"] or phase == "decode" and not token["decode"]:
            continue
        for route in token["layers"]:
            out.extend((route["layer"], e) for e in route["experts"])
    return out


def sizes(trace: dict) -> dict[int, int]:
    return {info["layer"]: info["expert_bytes"] for info in trace["layers"]}


def fill(order: list[Key], size: dict[int, int], budget: int) -> set[Key]:
    """Take keys in order while they fit the budget."""
    held, used = set(), 0
    for key in order:
        cost = size[key[0]]
        if used + cost <= budget:
            held.add(key)
            used += cost
    return held


def hit_rate(seq: list[Key], held: set[Key]) -> float:
    return sum(k in held for k in seq) / len(seq) if seq else 0.0


def layer_policy(trace: dict, budget: int) -> set[Key]:
    held, used = set(), 0
    for info in trace["layers"]:
        slab = info["experts"] * info["expert_bytes"]
        if used + slab > budget:
            break
        used += slab
        held.update((info["layer"], e) for e in range(info["experts"]))
    return held


def ranked(counts: Counter) -> list[Key]:
    # Ties broken by key so the result does not depend on insertion order.
    return [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def online(seq: list[Key], size: dict[int, int], budget: int, policy: str) -> float:
    cache: OrderedDict[Key, None] = OrderedDict()
    freq: Counter = Counter()
    used = hits = 0
    for key in seq:
        freq[key] += 1
        if key in cache:
            hits += 1
            cache.move_to_end(key)
            continue
        cost = size[key[0]]
        if cost > budget:
            continue
        victims, freed = [], 0
        for victim in cache if policy == "lru" else sorted(cache, key=lambda k: (freq[k], k)):
            if used - freed + cost <= budget:
                break
            victims.append(victim)
            freed += size[victim[0]]
        if policy == "lfu" and any(freq[v] > freq[key] for v in victims):
            continue
        for victim in victims:
            del cache[victim]
        used -= freed
        cache[key] = None
        used += cost
    return hits / len(seq) if seq else 0.0


def evaluate(trace: dict, train: list[dict], budget: int, phase: str) -> dict[str, float]:
    seq = reads(trace, phase)
    size = sizes(trace)
    train_counts: Counter = Counter()
    for t in train:
        train_counts.update(reads(t, "all"))
    result = {
        "layer": hit_rate(seq, layer_policy(trace, budget)),
        "oracle": hit_rate(seq, fill(ranked(Counter(seq)), size, budget)),
        "lfu": online(seq, size, budget, "lfu"),
        "lru": online(seq, size, budget, "lru"),
    }
    if train:
        result["static"] = hit_rate(seq, fill(ranked(train_counts), size, budget))
    return result


def concentration(trace: dict, phase: str) -> list[tuple[float, float]]:
    """Share of reads served by the top fraction of experts, at a few fractions."""
    counts = Counter(reads(trace, phase))
    total_experts = sum(info["experts"] for info in trace["layers"])
    order = sorted(counts.values(), reverse=True)
    total = sum(order)
    out = []
    for frac in (0.05, 0.10, 0.25, 0.50):
        top = order[: max(1, int(frac * total_experts))]
        out.append((frac, sum(top) / total if total else 0.0))
    return out


def self_test() -> None:
    trace = {
        "layers": [
            {"layer": 0, "experts": 4, "top_k": 1, "expert_bytes": 10},
            {"layer": 1, "experts": 4, "top_k": 1, "expert_bytes": 10},
        ],
        "tokens": [
            {"token": 1, "decode": False, "layers": [{"layer": 0, "experts": [0]}, {"layer": 1, "experts": [3]}]},
            {"token": 2, "decode": True, "layers": [{"layer": 0, "experts": [0]}, {"layer": 1, "experts": [2]}]},
            {"token": 3, "decode": True, "layers": [{"layer": 0, "experts": [0]}, {"layer": 1, "experts": [3]}]},
        ],
    }
    seq = reads(trace, "all")
    assert seq == [(0, 0), (1, 3), (0, 0), (1, 2), (0, 0), (1, 3)]
    assert reads(trace, "decode") == seq[2:]
    # One whole layer (40 bytes) serves exactly that layer's half of the reads.
    assert hit_rate(seq, layer_policy(trace, 40)) == 0.5
    # The same 40 bytes as the four hottest experts serve every read.
    assert hit_rate(seq, fill(ranked(Counter(seq)), sizes(trace), 40)) == 1.0
    # A one-expert cache: LRU thrashes between alternating experts; LFU keeps
    # the hot (0, 0) because the cold (1, 3) has been routed less often.
    assert online([(0, 0), (1, 3)] * 3, sizes(trace), 10, "lru") == 0.0
    assert online([(0, 0), (0, 0), (1, 3), (0, 0)], sizes(trace), 10, "lfu") == 0.5
    print("expert_cache_sim self-test ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval", nargs="?", type=Path)
    parser.add_argument("--train", nargs="*", type=Path, default=[])
    parser.add_argument("--budget-gb", nargs="*", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--phase", choices=["all", "prompt", "decode"], default="decode")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.eval is None:
        parser.error("give a routing file to evaluate")
    trace = load(args.eval)
    train = [load(p) for p in args.train]
    total = sum(i["experts"] * i["expert_bytes"] for i in trace["layers"])
    print(f"{trace['model']}: {len(trace['layers'])} MoE layers, routed experts {total / 1e9:.2f} GB, "
          f"{trace['prompt_tokens']} prompt + {trace['generated_tokens']} generated tokens, phase {args.phase}")
    print("concentration: " + ", ".join(f"top {f:.0%} of experts serve {s:.0%}" for f, s in concentration(trace, args.phase)))
    cols = ["layer", "static", "lfu", "lru", "oracle"] if train else ["layer", "lfu", "lru", "oracle"]
    print(f"{'budget':>9} " + " ".join(f"{c:>7}" for c in cols))
    for gb in args.budget_gb:
        r = evaluate(trace, train, int(gb * 1e9), args.phase)
        print(f"{gb:>7.2f}GB " + " ".join(f"{r[c]:>7.1%}" for c in cols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
