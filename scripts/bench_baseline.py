#!/usr/bin/env python3
"""Multi-model baseline benchmark runner for Mantle.

Runs `mantle benchmark` for single models and `mantle run --stats json` for
target+draft speculative pairs (specified as `target+draft` or `target&&draft`),
recording loadavg, git commit, load time, RSS, and median/max prompt & decode
throughput across repeated runs.

Examples:
    scripts/bench_baseline.py
    scripts/bench_baseline.py --backend cpu --runs 3 --steps 64
    scripts/bench_baseline.py --models gemma-4-E2B-it.k4 LFM3-1.7B.k4 Qwen3.5-2B.k4
    scripts/bench_baseline.py --out scratchpad/baselines/before.json
    scripts/bench_baseline.py --out scratchpad/baselines/after.json --compare scratchpad/baselines/before.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODELS = [
    "gemma-4-E2B-it.k4",
    "gemma-4-E4B-it.k4",
    "granite-4.2-3b.k4",
    "LFM3-1.7B.k4",
    "LFM3-VL-2B.q8",
    "MiniCPM5-2B.k4m",
    "MiniCPM5-2B.k4m+MiniCPM5-2B-DSpark.k4m",
    "Qwen3.5-2B.k4",
    "Qwen3.5-0.8B",
]

DEFAULT_PROMPT = (
    "Explain the difference between synchronous and asynchronous I/O in modern "
    "operating systems, including concrete trade-offs for latency, throughput, "
    "and memory usage."
)

# Parse a duration string emitted by mantle's `human::duration` (e.g. `408.8ms`, `1.23s`, `1m 2.3s`).
def parse_duration_secs(text: str) -> float | None:
    text = text.strip()
    m = re.fullmatch(r"(?:(\d+)m\s*)?([0-9.]+)\s*(ns|us|µs|ms|s)", text)
    if not m:
        return None
    mins = int(m.group(1)) if m.group(1) else 0
    val = float(m.group(2))
    unit = m.group(3)
    scale = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}[unit]
    return mins * 60.0 + val * scale


def parse_rate(text: str) -> float | None:
    text = text.strip().replace(",", "")
    m = re.fullmatch(r"([0-9.]+)([kKM]?)", text)
    if not m:
        return None
    val = float(m.group(1))
    mult = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6}[m.group(2)]
    return val * mult


def read_loadavg() -> tuple[float, float, float]:
    parts = Path("/proc/loadavg").read_text().split()
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def git_revision() -> str:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return f"{rev}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def gpu_info() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out.splitlines()[0] if out else "none"
    except Exception:
        return "none"


def resolve_mcf(spec: str, models_dir: Path, prefer_variants: list[str]) -> Path:
    p = Path(spec)
    if p.is_file():
        return p
    if spec.endswith(".mcf"):
        cand = models_dir / spec
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Model not found: {cand}")

    exact = models_dir / f"{spec}.mcf"
    if not prefer_variants and exact.is_file():
        return exact

    for suf in prefer_variants:
        cand = models_dir / (f"{spec}.mcf" if suf == "raw" else f"{spec}.{suf}.mcf")
        if cand.is_file():
            return cand

    if exact.is_file():
        return exact

    # Fallback: prefix match sorted by file size (smallest quantized first).
    matches = sorted(
        (m for m in models_dir.glob(f"{spec}*.mcf") if m.is_file()),
        key=lambda m: m.stat().st_size,
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No .mcf matching {spec!r} in {models_dir}")


def split_spec(spec: str) -> tuple[str, str | None]:
    for sep in ("&&", "+"):
        if sep in spec:
            left, right = spec.split(sep, 1)
            return left.strip(), right.strip()
    return spec.strip(), None


def parse_benchmark_output(stdout: str, stderr: str) -> dict:
    load_secs = None
    rss_text = None
    backend_used = None
    prompt_runs: list[float] = []
    gen_runs: list[float] = []
    total_runs: list[float] = []
    tokens_runs: list[int] = []

    combined = stderr + "\n" + stdout
    if "falling back to CPU" in combined or "fallback to CPU" in combined:
        backend_used = "cpu (fallback)"

    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("Load:"):
            load_secs = parse_duration_secs(s.split(":", 1)[1])
        elif s.startswith("Memory:"):
            rss_text = s.split(":", 1)[1].strip()
        elif s.startswith("Backend:") and backend_used is None:
            backend_used = s.split(":", 1)[1].strip()
        else:
            m = re.match(
                r"^(\d+)\s+([0-9.,kKM]+)\s+([0-9.,kKM]+)\s+([0-9.,kKM]+)\s+(\S+)\s+([0-9,]+)$",
                s,
            )
            if m:
                pt = parse_rate(m.group(2))
                gt = parse_rate(m.group(3))
                tt = parse_rate(m.group(4))
                toks = int(m.group(6).replace(",", ""))
                if pt is not None and gt is not None and tt is not None:
                    prompt_runs.append(pt)
                    gen_runs.append(gt)
                    total_runs.append(tt)
                    tokens_runs.append(toks)

    return {
        "backend_used": backend_used or "unknown",
        "load_secs": load_secs,
        "rss": rss_text,
        "prompt_runs": prompt_runs,
        "gen_runs": gen_runs,
        "total_runs": total_runs,
        "tokens_runs": tokens_runs,
    }


def run_single_benchmark(
    binary: Path,
    model_path: Path,
    args: argparse.Namespace,
) -> dict:
    cmd = [
        str(binary),
        "benchmark",
        str(model_path),
        "--backend",
        args.backend,
        "--cache-type",
        args.cache_type,
        "--max-context",
        str(args.max_context),
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "-p",
        args.prompt,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    wall = time.monotonic() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return {
            "status": "error",
            "error": err[-1] if err else f"exit {proc.returncode}",
            "wall_secs": wall,
        }
    parsed = parse_benchmark_output(proc.stdout, proc.stderr)
    if not parsed["gen_runs"]:
        return {
            "status": "error",
            "error": "failed to parse benchmark table",
            "wall_secs": wall,
        }
    return {
        "status": "ok",
        "wall_secs": wall,
        **parsed,
    }


def run_speculative_benchmark(
    binary: Path,
    target_path: Path,
    draft_path: Path,
    args: argparse.Namespace,
) -> dict:
    cmd = [
        str(binary),
        "run",
        "-m",
        str(target_path),
        "--draft-model",
        str(draft_path),
        "--backend",
        args.backend,
        "--cache-type",
        args.cache_type,
        "--max-context",
        str(args.max_context),
        "--steps",
        str(args.steps),
        "--seed",
        "42",
        "--stats",
        "json",
        "-p",
        args.prompt,
    ]
    prompt_runs: list[float] = []
    gen_runs: list[float] = []
    total_runs: list[float] = []
    tokens_runs: list[int] = []
    backend_used = args.backend
    t0 = time.monotonic()

    total_iters = args.warmup + args.runs
    for i in range(total_iters):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return {
                "status": "error",
                "error": err[-1] if err else f"exit {proc.returncode}",
                "wall_secs": time.monotonic() - t0,
            }
        if "falling back to CPU" in proc.stderr:
            backend_used = "cpu (fallback)"
        stats = None
        for line in reversed(proc.stderr.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    stats = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if stats is None:
            return {
                "status": "error",
                "error": "missing JSON stats line on stderr",
                "wall_secs": time.monotonic() - t0,
            }
        if i >= args.warmup:
            pt = float(stats.get("prompt_tps", 0.0))
            gt = float(stats.get("generate_tps", 0.0))
            toks = int(stats.get("generated_tokens", 0))
            tot_s = float(stats.get("total_seconds", 0.0))
            prompt_runs.append(pt)
            gen_runs.append(gt)
            total_runs.append(toks / tot_s if tot_s > 0 else 0.0)
            tokens_runs.append(toks)

    return {
        "status": "ok",
        "backend_used": backend_used,
        "load_secs": None,
        "rss": None,
        "prompt_runs": prompt_runs,
        "gen_runs": gen_runs,
        "total_runs": total_runs,
        "tokens_runs": tokens_runs,
        "wall_secs": time.monotonic() - t0,
    }


def summarize_entry(name: str, file_bytes: int, res: dict) -> dict:
    row = {
        "name": name,
        "size_gb": round(file_bytes / 1e9, 2),
        "status": res["status"],
        "backend": res.get("backend_used", ""),
        "load_s": round(res["load_secs"], 3) if res.get("load_secs") is not None else None,
        "rss": res.get("rss") or "",
        "error": res.get("error", ""),
    }
    if res["status"] == "ok":
        row["prompt_med_tps"] = round(statistics.median(res["prompt_runs"]), 2)
        row["prompt_max_tps"] = round(max(res["prompt_runs"]), 2)
        row["gen_med_tps"] = round(statistics.median(res["gen_runs"]), 2)
        row["gen_max_tps"] = round(max(res["gen_runs"]), 2)
        row["tokens"] = int(statistics.median(res["tokens_runs"]))
        row["prompt_runs"] = res["prompt_runs"]
        row["gen_runs"] = res["gen_runs"]
    return row


def fmt_delta(cur: float | None, prev: float | None) -> str:
    if cur is None or prev is None or prev <= 0:
        return ""
    pct = (cur / prev - 1.0) * 100.0
    sign = "+" if pct >= 0 else ""
    return f" ({sign}{pct:.1f}%)"


def print_table(rows: list[dict], compare_map: dict[str, dict]) -> None:
    headers = ["Model", "Size", "Backend", "Prefill med (max)", "Decode med (max)", "Load", "RSS"]
    table: list[list[str]] = []
    for r in rows:
        prev = compare_map.get(r["name"])
        if r["status"] != "ok":
            table.append([
                r["name"],
                f"{r['size_gb']:.2f}G",
                r["backend"] or "-",
                "ERR",
                r["error"][:48],
                "-",
                "-",
            ])
            continue
        p_d = fmt_delta(r["prompt_med_tps"], prev.get("prompt_med_tps") if prev else None)
        g_d = fmt_delta(r["gen_med_tps"], prev.get("gen_med_tps") if prev else None)
        table.append([
            r["name"],
            f"{r['size_gb']:.2f}G",
            r["backend"],
            f"{r['prompt_med_tps']:.1f} ({r['prompt_max_tps']:.1f}){p_d}",
            f"{r['gen_med_tps']:.1f} ({r['gen_max_tps']:.1f}){g_d}",
            f"{r['load_s']:.2f}s" if r["load_s"] is not None else "-",
            r["rss"] or "-",
        ])

    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    hdr = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    print("\n" + hdr)
    print(sep)
    for row in table:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a multi-model Mantle baseline.")
    parser.add_argument(
        "--bin",
        type=Path,
        default=None,
        help="Mantle binary (default: target/release/mantle-cuda if present, else target/release/mantle)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("MCF_DIR", "/work/models/mcf")),
        help="Directory containing .mcf models",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model names, stems, paths, or target+draft pairs (also accepts target&&draft)",
    )
    parser.add_argument(
        "--prefer",
        default="",
        help="Comma-separated variant preference when bare stems are given (e.g. k4,k4m,q8,raw)",
    )
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "vulkan"], default="auto")
    parser.add_argument("--cache-type", choices=["f32", "f16", "q8"], default="f16")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (also writes sibling .csv)")
    parser.add_argument("--compare", type=Path, default=None, help="Prior baseline JSON to diff against")
    args = parser.parse_args()

    if args.bin is None:
        cuda_bin = Path("target/release/mantle-cuda")
        cpu_bin = Path("target/release/mantle")
        args.bin = cuda_bin if cuda_bin.is_file() else cpu_bin
    if not args.bin.is_file():
        print(f"error: binary not found: {args.bin} (build with `just build-cuda` or `just build`)", file=sys.stderr)
        return 2

    prefer = [v.strip() for v in args.prefer.split(",") if v.strip()]
    load_before = read_loadavg()
    if load_before[0] >= 3.0:
        print(
            f"WARNING: 1m loadavg is {load_before[0]:.2f} (>= 3.0); measurements may be noisy.",
            file=sys.stderr,
        )

    compare_map: dict[str, dict] = {}
    if args.compare and args.compare.is_file():
        prior = json.loads(args.compare.read_text())
        for r in prior.get("results", []):
            if r.get("status") == "ok":
                compare_map[r["name"]] = r

    rev = git_revision()
    gpu = gpu_info()
    print(f"Mantle baseline | bin={args.bin} | rev={rev} | backend={args.backend} | kv={args.cache_type}")
    print(f"GPU: {gpu} | loadavg(before)={load_before[0]:.2f} {load_before[1]:.2f} {load_before[2]:.2f}")
    print(f"steps={args.steps} warmup={args.warmup} runs={args.runs} models={len(args.models)}\n")

    rows: list[dict] = []
    for spec in args.models:
        target_s, draft_s = split_spec(spec)
        try:
            target_p = resolve_mcf(target_s, args.models_dir, prefer)
            draft_p = resolve_mcf(draft_s, args.models_dir, prefer) if draft_s else None
        except FileNotFoundError as exc:
            print(f"[skip] {spec}: {exc}", file=sys.stderr)
            rows.append({"name": spec, "size_gb": 0.0, "status": "error", "backend": "", "load_s": None, "rss": "", "error": str(exc)})
            continue

        label = target_p.stem if draft_p is None else f"{target_p.stem}+{draft_p.stem}"
        size_bytes = target_p.stat().st_size + (draft_p.stat().st_size if draft_p else 0)
        print(f"==> {label} ({size_bytes / 1e9:.2f} GB) ...", flush=True)

        if draft_p is None:
            res = run_single_benchmark(args.bin, target_p, args)
        else:
            res = run_speculative_benchmark(args.bin, target_p, draft_p, args)

        row = summarize_entry(label, size_bytes, res)
        rows.append(row)
        if row["status"] == "ok":
            print(
                f"    prefill={row['prompt_med_tps']:.1f} (max {row['prompt_max_tps']:.1f}) tok/s | "
                f"decode={row['gen_med_tps']:.1f} (max {row['gen_max_tps']:.1f}) tok/s | "
                f"backend={row['backend']} | rss={row['rss'] or '-'}",
                flush=True,
            )
        else:
            print(f"    ERROR: {row['error']}", flush=True)

    load_after = read_loadavg()
    print_table(rows, compare_map)
    print(f"\nloadavg(after)={load_after[0]:.2f} {load_after[1]:.2f} {load_after[2]:.2f}")

    if args.out is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_json = Path("scratchpad/baselines") / f"baseline_{ts}.json"
    else:
        out_json = args.out
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_rev": rev,
        "binary": str(args.bin),
        "gpu": gpu,
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "config": {
            "backend": args.backend,
            "cache_type": args.cache_type,
            "max_context": args.max_context,
            "steps": args.steps,
            "warmup": args.warmup,
            "runs": args.runs,
            "prompt": args.prompt,
        },
        "results": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    out_csv = out_json.with_suffix(".csv")
    csv_fields = ["name", "size_gb", "status", "backend", "prompt_med_tps", "prompt_max_tps", "gen_med_tps", "gen_max_tps", "tokens", "load_s", "rss", "error"]
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {out_json} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
