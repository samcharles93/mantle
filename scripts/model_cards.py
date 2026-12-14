#!/usr/bin/env python3
"""Maintain docs/model-cards.json, the data behind docs/models.html.

A card holds one model's measured runs and its levers. Runs are measurements,
so they come from a scorecard directory and are never edited by hand. Levers
are judgement (what to try next, and what it gave), so they are edited by hand.

A scorecard directory is what one benchmark pass leaves behind:
  results.tsv          model, backend, key, values (tab separated)
  profile.<model>.err  the `mantle run --profile` tables for that model

Usage:
  scripts/model_cards.py check
  scripts/model_cards.py record DIR --host laptop --commit 20c4ffd [--date 2026-12-14] [--note TEXT]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS = ROOT / "docs" / "model-cards.json"
MODELSPEC = ROOT / "model" / "src" / "modelspec.rs"

LEVER_STATUS = {"open", "in progress", "landed", "rejected"}
MODEL_KEYS = {"id", "name", "family", "spec", "container", "placement", "state", "runs", "levers"}
LEVER_KEYS = {"title", "status", "area", "expected", "result"}
SINKS_KEPT = 5


def load() -> dict:
    return json.loads(CARDS.read_text(encoding="utf-8"))


def save(cards: dict) -> None:
    CARDS.write_text(json.dumps(cards, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check(cards: dict) -> list[str]:
    errors: list[str] = []
    specs = set(re.findall(r"pub fn ([a-z0-9_]+_spec)\s*\(", MODELSPEC.read_text(encoding="utf-8")))
    hosts = cards.get("hosts", {})
    ids = set()
    for m in cards.get("models", []):
        name = m.get("id", "?")
        missing = MODEL_KEYS - m.keys()
        if missing:
            errors.append(f"{name}: missing {sorted(missing)}")
            continue
        if name in ids:
            errors.append(f"{name}: duplicate id")
        ids.add(name)
        if m["spec"] not in specs:
            errors.append(f"{name}: spec {m['spec']} is not in model/src/modelspec.rs")
        dates = [r.get("date", "") for r in m["runs"]]
        if dates != sorted(dates):
            errors.append(f"{name}: runs are not in date order")
        for r in m["runs"]:
            if r.get("host") not in hosts:
                errors.append(f"{name}: run {r.get('date')} names unknown host {r.get('host')!r}")
            if not re.fullmatch(r"[0-9a-f]{7,40}", r.get("commit", "")):
                errors.append(f"{name}: run {r.get('date')} has no commit hash")
        for lever in m["levers"]:
            errors += check_lever(name, lever)
    for lever in cards.get("shared_levers", []):
        errors += check_lever("shared", lever)
        unknown = set(lever.get("models", [])) - ids
        if not lever.get("models") or unknown:
            errors.append(f"shared: lever {lever.get('title', '?')!r} must name known models, not {sorted(unknown) or 'none'}")
    return errors


def check_lever(owner: str, lever: dict) -> list[str]:
    missing = LEVER_KEYS - lever.keys()
    if missing:
        return [f"{owner}: lever {lever.get('title', '?')!r} missing {sorted(missing)}"]
    if lever["status"] not in LEVER_STATUS:
        return [f"{owner}: lever {lever['title']!r} has status {lever['status']!r}"]
    if lever["status"] == "landed" and not lever["result"]:
        return [f"{owner}: lever {lever['title']!r} landed without a measured result"]
    return []


def number(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def parse_results(path: Path) -> dict[str, dict]:
    """results.tsv rows into a per-model run body."""
    runs: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) < 4:
            continue
        model, backend, key, values = cols[0], cols[1], cols[2], cols[3:]
        run = runs.setdefault(model, {})
        side = run.setdefault(backend, {})
        if key.startswith("bench-"):
            kv = key.removeprefix("bench-")
            prefill, decode = (values + [""])[:2]
            side.setdefault("prefill", {})[kv] = number(prefill)
            side.setdefault("decode", {})[kv] = number(decode)
        elif key.startswith("lookup"):
            setting, prompt = key.removeprefix("lookup").split("-", 1)
            slot = side.setdefault("lookup", {}).setdefault(prompt, {})
            tps = number(values[0]) if values else None
            if setting == "0":
                slot["off"] = tps
            else:
                slot["on"] = tps
                if len(values) >= 4:
                    slot["drafted"] = int(values[2])
                    slot["accepted"] = int(values[3])
    return runs


def parse_profile(path: Path) -> dict:
    """The top operations of the prefill and decode tables, by share of wall clock."""
    sinks: dict[str, dict] = {}
    phase = None
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        head = re.match(r"^(Prefill|Decode):", line)
        if head:
            phase = head.group(1).lower()
            rows = []
            sinks[phase] = {"ops": rows}
            continue
        if phase is None or line.startswith("operation"):
            continue
        if not line.strip():
            phase = None
            continue
        m = re.match(r"^(.+?)\s{2,}(\d+)\s+([\d.]+)\s+([\d.]+)%\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\S+)$", line)
        if m:
            roof = number(m.group(6))
            rows.append({
                "op": m.group(1).strip(),
                "share": float(m.group(4)),
                "bound": m.group(5) if m.group(5) != "-" else None,
                "roof": roof,
            })
            continue
        gap = re.match(r"^untimed gap\s+[\d.]+\s+([\d.]+)%", line)
        if gap:
            sinks[phase]["untimed"] = float(gap.group(1))
    for phase in sinks.values():
        phase["ops"] = sorted(phase["ops"], key=lambda r: -r["share"])[:SINKS_KEPT]
    return sinks


def record(cards: dict, run_dir: Path, host: str, commit: str, date: str, note: str | None) -> list[str]:
    if host not in cards.get("hosts", {}):
        sys.exit(f"unknown host {host!r}; add it under \"hosts\" first")
    by_container = {Path(m["container"]).stem: m for m in cards["models"]}
    recorded = []
    for model, body in parse_results(run_dir / "results.tsv").items():
        card = by_container.get(model)
        if card is None:
            sys.exit(f"{model}: no card has container {model}.mcf; add the card first")
        profile = run_dir / f"profile.{model}.err"
        run = {"date": date, "commit": commit, "host": host, **body}
        if profile.exists():
            run["sinks"] = parse_profile(profile)
        if note:
            run["note"] = note
        card["runs"] = [
            r for r in card["runs"]
            if not (r["date"] == date and r["host"] == host and r["commit"] == commit)
        ]
        card["runs"].append(run)
        card["runs"].sort(key=lambda r: r["date"])
        recorded.append(card["id"])
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="validate docs/model-cards.json")
    rec = sub.add_parser("record", help="add a scorecard run to every card it covers")
    rec.add_argument("dir", type=Path)
    rec.add_argument("--host", required=True)
    rec.add_argument("--commit", required=True)
    rec.add_argument("--date", default=dt.date.today().isoformat())
    rec.add_argument("--note")
    args = parser.parse_args()

    cards = load()
    if args.cmd == "record":
        recorded = record(cards, args.dir, args.host, args.commit, args.date, args.note)
        errors = check(cards)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        save(cards)
        print(f"recorded {args.date} on {args.host} for: {', '.join(recorded)}")
        return 0
    errors = check(cards)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"model cards: {len(cards['models'])} models ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
