#!/usr/bin/env python3
"""Standardised Mantle profiling and Firefox-ready HTML report generator.

Runs `mantle bench --profile` for every .mcf under --models-dir (or renders a
saved JSON run with --from-json), prints one compact pipe-delimited stat line per
model on stdout, and writes a sortable, filterable HTML report with clickable
per-op tables, auto-detected P0/P1/P2 bottleneck highlights and a copyable
plain-text summary block.

Stat line format (exact):

    Name | 0.39 GiB | qwen3 (k4) | 4232.0 PP / 402.2 TG tok | 4096 ctx | 32 gen tok | 0.0 temp
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PROMPT = (
    "Explain how modern GPU memory hierarchies, warp scheduling, and KV cache "
    "quantisation interact during autoregressive LLM decoding versus batched prefill."
)

# Arch families whose runtime loop is recurrent/diffusion/looped rather than
# a plain transformer stack.
LOOPED_ARCHS = {"sigma", "inkling2_loop", "dory2"}
# Arch prefixes that mix recurrent/conv state with attention.
HYBRID_PREFIXES = ("qwen3_5", "qwen4_moe", "lfm2", "lfm3", "granite", "d1")

QUANT_PATTERNS = [
    "nvfp4-tq64-q8", "nvfp4-nq4-q8", "nq4-32-q8-plenq4", "nq4-32-q8-gptq",
    "nq4-32-q8", "nq4-32-gptq", "nq4-32", "nq4-q8", "mixed-131k", "mixed",
    "k4m", "k6", "k4", "q8", "tc2-64", "mxfp4", "nvfp4", "aq4-q8", "full",
]

DEFAULT_MODELS_DIR = "/work/models/mcf"
DEFAULT_BINARY = "./target/release/mantle"


# --------------------------------------------------------------------------
# Benchmark output parsing
# --------------------------------------------------------------------------

def parse_bench(out: str) -> dict:
    d = {
        "backend": None,
        "load_ms": None,
        "pp_tps": None,
        "tg_tps": None,
        "rss": None,
        "vram_line": None,
        "prefill_ops": [],
        "decode_ops": [],
        "prefill_gap_pct": None,
        "decode_gap_pct": None,
        "prefill_wall_ms": None,
        "decode_wall_ms": None,
        "prof_pp_tps": None,
        "prof_tg_tps": None,
    }
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Backend:"):
            d["backend"] = s.split(":", 1)[1].strip()
        elif s.startswith("Load:"):
            m = re.search(r"([0-9.]+)\s*(ms|s)", s)
            if m:
                val = float(m.group(1))
                d["load_ms"] = val * 1000.0 if m.group(2) == "s" else val
        elif s.startswith("Avg "):
            parts = s.split()
            if len(parts) >= 3:
                try:
                    d["pp_tps"] = float(parts[1])
                    d["tg_tps"] = float(parts[2])
                except ValueError:
                    pass
        elif s.startswith("Memory:"):
            d["rss"] = s.split(":", 1)[1].strip()
        elif s.startswith("VRAM:"):
            d["vram_line"] = s.split(":", 1)[1].strip()

    phase = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Prefill:"):
            phase = "prefill"
            m = re.search(r"([0-9.]+)\s+prompt tokens/s", s)
            if m:
                d["prof_pp_tps"] = float(m.group(1))
            continue
        if s.startswith("Decode:"):
            phase = "decode"
            m = re.search(r"([0-9.]+)\s+tokens/s", s)
            if m:
                d["prof_tg_tps"] = float(m.group(1))
            continue
        if phase is None:
            continue
        if s.startswith("operation") or not s:
            continue
        if s.startswith("untimed gap"):
            m = re.search(r"([0-9.]+)\s+([0-9.]+)%", s)
            if m:
                d[f"{phase}_gap_pct"] = float(m.group(2))
            continue
        if s.startswith("wall clock"):
            m = re.search(r"([0-9.]+)\s+100", s)
            if m:
                d[f"{phase}_wall_ms"] = float(m.group(1))
            phase = None
            continue
        if s.startswith("timed total"):
            continue
        m = re.match(
            r"^(.+?)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)%\s+([0-9.]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+(\S+)\s+([0-9.-]+)$",
            s,
        )
        if m:
            d[f"{phase}_ops"].append({
                "op": m.group(1).strip(),
                "calls": int(m.group(2)),
                "ms": float(m.group(3)),
                "pct": float(m.group(4)),
                "mean_us": float(m.group(5)),
                "gbs": m.group(6),
                "tflops": m.group(7),
                "bound": m.group(8),
                "roof_pct": float(m.group(9)) if m.group(9) != "-" else None,
            })
    return d


# --------------------------------------------------------------------------
# Model discovery and execution
# --------------------------------------------------------------------------

def detect_quant(stem: str) -> str:
    for q in QUANT_PATTERNS:
        if stem.endswith("." + q) or stem.endswith("-" + q) or f".{q}." in stem:
            return q
    return "full"


def load_arch_map(root: Path) -> dict:
    """Map container filename to arch spec from docs/model-cards.json, when present."""
    path = root / "docs" / "model-cards.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    models = data.get("models", []) if isinstance(data, dict) else data
    out = {}
    if isinstance(models, dict):
        models = list(models.values())
    for card in models:
        if not isinstance(card, dict):
            continue
        container = card.get("container")
        spec = card.get("spec") or ""
        arch = spec[:-5] if spec.endswith("_spec") else spec
        if container and arch:
            out[container] = arch
    return out


def discover_models(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []
    return sorted(models_dir.rglob("*.mcf"), key=lambda p: str(p).lower())


def run_one(binary: str, path: Path, ctx: int, steps: int, profile: bool, timeout: int):
    cmd = [
        binary, "bench", str(path),
        "-p", PROMPT,
        "--warmup", "0" if profile else "1",
        "--runs", "1",
        "-n", str(steps),
    ]
    if ctx and ctx > 0:
        cmd += ["-c", str(ctx)]
    if profile:
        cmd.append("--profile")
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, time.monotonic() - t0, p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired:
        return -1, float(timeout), "TIMEOUT"


def profile_models(args, models_dir: Path) -> list[dict]:
    root = Path(__file__).resolve().parent.parent
    arch_map = load_arch_map(root)
    paths = discover_models(models_dir)
    if not paths:
        print(f"profile_report: no .mcf files under {models_dir}", file=sys.stderr)
        return []
    records = []
    total = len(paths)
    for idx, path in enumerate(paths, 1):
        label = path.stem
        quant = detect_quant(label)
        arch = arch_map.get(path.name, "unknown")
        size_gib = round(path.stat().st_size / (1024 ** 3), 2)
        rc, _, out = run_one(args.binary, path, args.ctx, args.steps, False, args.timeout)
        rec = {
            "label": label,
            "arch": arch,
            "quant": quant,
            "size_gib": size_gib,
            "ok": rc == 0,
            "error": None,
            "ctx": args.ctx,
            "gen_tokens": args.steps,
            "temp": args.temp,
            "path": str(path),
        }
        if rc != 0:
            err_lines = [l.strip() for l in out.splitlines() if l.strip()]
            rec["error"] = " | ".join(err_lines[-2:])[:180]
            print(f"[{idx:02d}/{total}] FAIL {label}", file=sys.stderr)
            records.append(rec)
            continue
        g = parse_bench(out)
        rec.update({
            "backend": g["backend"],
            "load_ms": g["load_ms"],
            "pp_tps": g["pp_tps"],
            "tg_tps": g["tg_tps"],
            "rss": g["rss"],
            "vram_line": g["vram_line"],
        })
        if (g["backend"] or "").startswith("cuda"):
            psteps = max(1, args.steps // 2)
            rc_p, _, out_p = run_one(args.binary, path, args.ctx, psteps, True, args.timeout)
            if rc_p == 0:
                pr = parse_bench(out_p)
                rec.update({
                    "ungraphed_pp_tps": pr["prof_pp_tps"] or pr["pp_tps"],
                    "ungraphed_tg_tps": pr["prof_tg_tps"] or pr["tg_tps"],
                    "prefill_ops": pr["prefill_ops"],
                    "decode_ops": pr["decode_ops"],
                    "prefill_gap_pct": pr["prefill_gap_pct"],
                    "decode_gap_pct": pr["decode_gap_pct"],
                    "prefill_wall_ms": pr["prefill_wall_ms"],
                    "decode_wall_ms": pr["decode_wall_ms"],
                })
        print(
            f"[{idx:02d}/{total}] PASS {label} PP={rec.get('pp_tps') or 0:.1f} TG={rec.get('tg_tps') or 0:.1f}",
            file=sys.stderr,
        )
        records.append(rec)
    return records


# --------------------------------------------------------------------------
# Record helpers
# --------------------------------------------------------------------------

def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_host_offload(rec: dict) -> bool:
    vram = rec.get("vram_line") or ""
    return ("host FFN" in vram) or ("host experts" in vram)


def has_stream(rec: dict) -> bool:
    ops = (rec.get("prefill_ops") or []) + (rec.get("decode_ops") or [])
    return any("stream" in (o.get("op") or "") for o in ops)


def top_op(ops):
    if not ops:
        return None
    return sorted(ops, key=lambda o: o.get("pct") or 0, reverse=True)[0]


def peak_roof(rec):
    vals = []
    for key in ("prefill_ops", "decode_ops"):
        for o in rec.get(key) or []:
            if num(o.get("roof_pct")):
                vals.append(o["roof_pct"])
    return max(vals) if vals else None


def graph_gain(rec):
    tg = rec.get("tg_tps")
    ung = rec.get("ungraphed_tg_tps")
    if num(tg) and num(ung) and ung > 0:
        return tg / ung
    return None


def category(rec: dict) -> str:
    arch = (rec.get("arch") or "").lower()
    if arch in LOOPED_ARCHS:
        return "looped"
    if is_host_offload(rec):
        return "offload"
    if any(arch.startswith(p) for p in HYBRID_PREFIXES):
        return "hybrid"
    return "dense"


def is_target(rec: dict) -> bool:
    ops = rec.get("decode_ops") or []
    if not ops:
        return True
    gap = rec.get("decode_gap_pct")
    if num(gap) and gap > 25:
        return True
    if is_host_offload(rec) and not has_stream(rec):
        return True
    if category(rec) == "looped":
        return True
    return False


def vram_parts(rec: dict):
    line = rec.get("vram_line") or ""
    main = line.split("(")[0].strip()
    host = ""
    m = re.search(r"host\s+(.+)$", line)
    if m:
        host = m.group(1).strip().rstrip(")")
    return main, host


def stat_line(rec: dict, ctx_default: int, steps_default: int, temp_default: float) -> str:
    label = rec.get("label", "?")
    size = rec.get("size_gib")
    size_s = f"{size:.2f} GiB" if num(size) else "-"
    arch = rec.get("arch") or "unknown"
    quant = rec.get("quant") or "full"
    pp = rec.get("pp_tps")
    tg = rec.get("tg_tps")
    pp_s = f"{pp:.1f}" if num(pp) else "-"
    tg_s = f"{tg:.1f}" if num(tg) else "-"
    ctx = rec.get("ctx") if rec.get("ctx") is not None else ctx_default
    gen = rec.get("gen_tokens") if rec.get("gen_tokens") is not None else steps_default
    temp = rec.get("temp") if rec.get("temp") is not None else temp_default
    try:
        temp_s = f"{float(temp):.1f}"
    except (TypeError, ValueError):
        temp_s = "-"
    return (
        f"{label} | {size_s} | {arch} ({quant}) | "
        f"{pp_s} PP / {tg_s} TG tok | {ctx} ctx | {gen} gen tok | {temp_s} temp"
    )


# --------------------------------------------------------------------------
# Bottleneck detection (P0 / P1 / P2)
# --------------------------------------------------------------------------

def _count(n: int) -> str:
    return f"{n} model" if n == 1 else f"{n} models"


def build_findings(records: list[dict]) -> list[dict]:
    ok = [r for r in records if r.get("ok", True)]
    findings = []

    host_fallback = [
        r for r in ok
        if is_host_offload(r) and not has_stream(r) and r.get("decode_ops")
    ]
    if host_fallback:
        tgs = [r["tg_tps"] for r in host_fallback if num(r.get("tg_tps"))]
        ops = sorted({top_op(r["decode_ops"])["op"] for r in host_fallback if top_op(r["decode_ops"])})
        findings.append({
            "sev": "p0",
            "title": "Host-resident weights with no GPU streaming path",
            "impact": f"{_count(len(host_fallback))} · worst {min(tgs):.1f} TG" if tgs else _count(len(host_fallback)),
            "models": host_fallback,
            "why": ("VRAM line reports host FFN/experts and no profiled op contains "
                    f"\"stream\"; top decode ops are {', '.join(ops)}."),
        })

    blind = [r for r in ok if not r.get("decode_ops") or not r.get("prefill_ops")]
    if blind:
        findings.append({
            "sev": "p0",
            "title": "Profiling blind spot: no per-op trace",
            "impact": f"{_count(len(blind))} · 0 profiled ops",
            "models": blind,
            "why": ("No op breakdown was emitted, so time is unattributed and "
                    "bottlenecks stay invisible."),
        })

    gappy = [r for r in ok if num(r.get("decode_gap_pct")) and r["decode_gap_pct"] > 50]
    if gappy:
        gappy.sort(key=lambda r: r["decode_gap_pct"], reverse=True)
        findings.append({
            "sev": "p0",
            "title": "Untimed decode time dominates",
            "impact": f"up to {gappy[0]['decode_gap_pct']:.1f}% outside profiler spans",
            "models": gappy,
            "why": ("Decode time sits in untimed paths (host loops or missing spans), "
                    "so the top named op is only a sliver of wall time."),
        })

    moe_heavy = []
    for r in ok:
        t = top_op(r.get("decode_ops"))
        if not t:
            continue
        name = (t.get("op") or "").lower()
        if any(k in name for k in ("ffn", "moe", "expert")) and (t.get("pct") or 0) >= 40:
            moe_heavy.append(r)
    if moe_heavy:
        pcts = [top_op(r["decode_ops"])["pct"] for r in moe_heavy]
        findings.append({
            "sev": "p1",
            "title": "MoE FFN op is the top decode cost",
            "impact": f"{min(pcts):.0f}%–{max(pcts):.0f}% of decode time",
            "models": moe_heavy,
            "why": ("One MoE FFN op accounts for at least 40% of decode time on "
                    "each of these models; overlap, residency or batching is the lever."),
        })

    recurrent_heavy = []
    for r in ok:
        t = top_op(r.get("decode_ops"))
        if not t:
            continue
        if "recurrent" in (t.get("op") or "").lower() and (t.get("pct") or 0) >= 20:
            recurrent_heavy.append(r)
    if recurrent_heavy:
        pcts = [top_op(r["decode_ops"])["pct"] for r in recurrent_heavy]
        findings.append({
            "sev": "p1",
            "title": "Recurrent state update dominates decode",
            "impact": f"{min(pcts):.0f}%–{max(pcts):.0f}% of decode time",
            "models": recurrent_heavy,
            "why": ("Recurrent block/projection kernels are the top decode op, so "
                    "they gate throughput on hybrid architectures."),
        })

    lm_head_heavy = []
    for r in ok:
        for o in r.get("decode_ops") or []:
            if o.get("op") == "lm_head" and (o.get("pct") or 0) >= 10:
                lm_head_heavy.append(r)
                break
    if lm_head_heavy:
        pcts = []
        for r in lm_head_heavy:
            for o in r.get("decode_ops") or []:
                if o.get("op") == "lm_head":
                    pcts.append(o.get("pct") or 0)
        findings.append({
            "sev": "p2",
            "title": "Large-vocabulary lm_head is a top decode cost",
            "impact": f"up to {max(pcts):.0f}% of decode time",
            "models": lm_head_heavy,
            "why": ("The vocab projection runs every decoded token; its bandwidth "
                    "share is worth measuring against the weight size."),
        })

    low_roof = []
    for r in ok:
        pr = peak_roof(r)
        if pr is not None and pr < 85 and r.get("decode_ops"):
            low_roof.append((pr, r))
    if low_roof:
        low_roof.sort(key=lambda p: p[0])
        findings.append({
            "sev": "p2",
            "title": "Peak kernel roof below 85% of bandwidth",
            "impact": f"lowest {low_roof[0][0]:.0f}% roof",
            "models": [r for _, r in low_roof],
            "why": ("Even the best op on these models leaves bandwidth unused, so "
                    "launch overhead or small grids are capping the ceiling."),
        })

    order = {"p0": 0, "p1": 1, "p2": 2}
    findings.sort(key=lambda f: order[f["sev"]])
    return findings


# --------------------------------------------------------------------------
# HTML rendering
# --------------------------------------------------------------------------

CSS = """
  :root {
    --bg: #f8fafc; --surface: #ffffff; --border: #e2e8f0;
    --ink: #0f172a; --muted: #64748b;
    --good: #15803d; --warn: #b45309; --bad: #b91c1c;
    --p0-bg: #fef2f2; --p0-bd: #ef4444;
    --p1-bg: #fffbeb; --p1-bd: #f59e0b;
    --p2-bg: #f0f9ff; --p2-bd: #0284c7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px 28px 48px;
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: var(--ink); background: var(--bg);
  }
  .wrap { max-width: 1440px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  .meta { color: var(--muted); font-size: 13px; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi-l { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .kpi-v { font-size: 22px; font-weight: 700; margin: 3px 0 2px; font-variant-numeric: tabular-nums; }
  .kpi-s { font-size: 12px; color: var(--muted); }
  h2 { font-size: 15px; font-weight: 700; margin: 22px 0 10px; text-transform: uppercase; letter-spacing: 0.04em; color: #334155; }
  .opps { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 22px; }
  .opp { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--border); border-radius: 8px; padding: 11px 14px; }
  .opp.p0 { border-left-color: var(--p0-bd); background: linear-gradient(90deg, var(--p0-bg) 0%, #fff 18%); }
  .opp.p1 { border-left-color: var(--p1-bd); background: linear-gradient(90deg, var(--p1-bg) 0%, #fff 18%); }
  .opp.p2 { border-left-color: var(--p2-bd); background: linear-gradient(90deg, var(--p2-bg) 0%, #fff 18%); }
  .opp-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; color: #fff; }
  .badge.p0 { background: var(--p0-bd); }
  .badge.p1 { background: var(--p1-bd); }
  .badge.p2 { background: var(--p2-bd); }
  .opp-title { font-weight: 600; font-size: 14px; }
  .opp-impact { margin-left: auto; font-size: 12px; font-weight: 600; color: var(--ink); background: #f1f5f9; padding: 2px 8px; border-radius: 6px; font-variant-numeric: tabular-nums; }
  .opp-models { font-size: 12px; color: #475569; margin: 4px 0 3px; font-weight: 500; }
  .opp-why { font-size: 12.5px; color: #334155; }
  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }
  .filters { display: flex; gap: 6px; flex-wrap: wrap; }
  .fbtn { border: 1px solid var(--border); background: var(--surface); padding: 6px 12px; border-radius: 999px; font-size: 12.5px; cursor: pointer; color: #334155; font-weight: 500; }
  .fbtn.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .hint { font-size: 12px; color: var(--muted); }
  .tbl-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  table.main { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.main th { text-align: left; padding: 10px 10px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: #f8fafc; border-bottom: 1px solid var(--border); cursor: pointer; user-select: none; white-space: nowrap; }
  table.main th:hover { color: var(--ink); }
  table.main td { padding: 9px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
  tr.data-row { cursor: pointer; }
  tr.data-row:hover { background: #f8fafc; }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .num-l { font-variant-numeric: tabular-nums; white-space: nowrap; }
  .m-name { font-weight: 600; color: var(--ink); }
  .sub { font-size: 11.5px; color: var(--muted); }
  .host { color: #9a3412; }
  .dot-alert { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #ef4444; vertical-align: middle; margin-left: 4px; }
  .op-pill { display: inline-block; font-size: 12px; padding: 2px 7px; border-radius: 5px; background: #f1f5f9; color: #334155; white-space: nowrap; }
  .op-hot { background: #fee2e2; color: #991b1b; font-weight: 600; }
  .good { color: var(--good); font-weight: 600; }
  .warn { color: var(--warn); font-weight: 600; }
  .bad { color: var(--bad); font-weight: 700; }
  .muted { color: var(--muted); }
  tr.detail-row td { background: #f8fafc; padding: 12px 16px; border-bottom: 1px solid var(--border); }
  .detail-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  .det-title { font-size: 11.5px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
  table.mini { width: 100%; border-collapse: collapse; font-size: 12px; background: #fff; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  table.mini th, table.mini td { padding: 5px 8px; border-bottom: 1px solid #f1f5f9; }
  table.mini th { background: #f8fafc; color: var(--muted); text-align: left; font-weight: 600; }
  table.mini tr.gap-row { background: #fff7ed; }
  .summary-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .summary-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; }
  pre.summary { margin: 0; font: 12.5px/1.55 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; white-space: pre; overflow-x: auto; }
  @media (max-width: 1000px) { .kpis, .opps, .detail-grid { grid-template-columns: 1fr; } }
"""

SCRIPT = r"""
function toggleDetail(idx) {
  const el = document.getElementById('det-' + idx);
  if (!el) return;
  el.style.display = el.style.display === 'none' ? '' : 'none';
}
function filterRows(mode, btn) {
  document.querySelectorAll('.fbtn[data-filter]').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  document.querySelectorAll('tr.data-row').forEach(tr => {
    const show = mode === 'all' ? true
      : (mode === 'alert' ? tr.dataset.alert === '1' : tr.dataset.cat === mode);
    tr.style.display = show ? '' : 'none';
    const det = tr.nextElementSibling;
    if (det && det.classList.contains('detail-row') && !show) det.style.display = 'none';
  });
}
let sortKey = null, sortAsc = false;
function sortBy(key, numeric) {
  sortAsc = (sortKey === key) ? !sortAsc : !numeric;
  sortKey = key;
  const tbody = document.getElementById('tbody');
  const pairs = [];
  const trs = Array.from(tbody.children);
  for (let i = 0; i + 1 < trs.length; i += 2) pairs.push([trs[i], trs[i + 1]]);
  pairs.sort((a, b) => {
    let va = a[0].dataset[key], vb = b[0].dataset[key];
    if (numeric) { va = parseFloat(va); vb = parseFloat(vb); return sortAsc ? va - vb : vb - va; }
    return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
  });
  pairs.forEach(([r, d]) => { tbody.appendChild(r); tbody.appendChild(d); });
}
function copySummary() {
  const el = document.getElementById('summary-text');
  const btn = document.getElementById('copy-btn');
  if (!el) return;
  const done = () => { if (btn) { btn.textContent = 'Copied'; setTimeout(() => { btn.textContent = 'Copy summary'; }, 1200); } };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(el.textContent).then(done).catch(() => {});
  } else {
    const range = document.createRange();
    range.selectNodeContents(el);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    try { document.execCommand('copy'); done(); } catch (e) {}
  }
}
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def fmt_roof(v):
    return f"{v:.0f}%" if num(v) else "-"


def render_ops_table(ops, gap) -> str:
    if not ops:
        return "<div class='muted'>No CUDA per-op trace emitted.</div>"
    rows = []
    for o in ops[:8]:
        gbs = o.get("gbs")
        if gbs not in (None, "-", ""):
            try:
                gbs_s = f"{float(gbs):.1f}"
            except (TypeError, ValueError):
                gbs_s = esc(gbs)
        else:
            gbs_s = "-"
        roof = o.get("roof_pct")
        roof_s = f"{roof:.0f}%" if num(roof) else "-"
        rows.append(
            "<tr>"
            f"<td>{esc(o.get('op', '-'))}</td>"
            f"<td class='num'>{o.get('calls', '-')}</td>"
            f"<td class='num'>{float(o.get('ms') or 0):.2f} ms</td>"
            f"<td class='num'><b>{float(o.get('pct') or 0):.1f}%</b></td>"
            f"<td class='num'>{gbs_s}</td>"
            f"<td class='num'>{roof_s}</td>"
            "</tr>"
        )
    if num(gap):
        rows.append(
            "<tr class='gap-row'><td>untimed gap</td><td></td><td></td>"
            f"<td class='num'><b>{gap:.1f}%</b></td><td></td><td></td></tr>"
        )
    return (
        "<table class='mini'><thead><tr>"
        "<th>Op</th><th class='num'>Calls</th><th class='num'>Time</th>"
        "<th class='num'>%</th><th class='num'>GB/s</th><th class='num'>Roof</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def render_row(idx: int, rec: dict) -> str:
    label = rec.get("label", "?")
    cat = category(rec)
    alert = is_target(rec)
    size = rec.get("size_gib")
    load = rec.get("load_ms")
    load_s = load / 1000.0 if num(load) else -1
    pp = rec.get("pp_tps")
    tg = rec.get("tg_tps")
    gr = graph_gain(rec)
    gap = rec.get("decode_gap_pct")
    roof = peak_roof(rec)

    pre_top = top_op(rec.get("prefill_ops"))
    dec_top = top_op(rec.get("decode_ops"))

    name_extra = ' <span class="dot-alert" title="Auto-detected optimisation target"></span>' if alert else ""
    sub = f"{esc(rec.get('arch') or 'unknown')} · {esc(rec.get('quant') or 'full')}"

    vram_main, vram_host = vram_parts(rec)
    vram_cell = f'<div class="num-l">{esc(vram_main or "-")}</div>'
    if vram_host:
        vram_cell += f'<div class="sub host">{esc(vram_host)}</div>'

    def op_pill(o):
        if not o:
            return '<span class="op-pill">-</span>'
        hot = " op-hot" if (o.get("pct") or 0) >= 50 else ""
        return f'<span class="op-pill{hot}">{esc(o.get("op", "-"))} ({float(o.get("pct") or 0):.0f}%)</span>'

    gap_cls = ""
    gap_txt = "-"
    if num(gap):
        gap_txt = f"{gap:.1f}%"
        gap_cls = " bad" if gap >= 50 else (" warn" if gap >= 10 else "")
    roof_cls = "good" if (num(roof) and roof >= 85) else ("warn" if (num(roof) and roof >= 70) else "muted")

    row = (
        f'<tr class="data-row" data-cat="{cat}" data-alert="{1 if alert else 0}" onclick="toggleDetail({idx})"\n'
        f'        data-name="{esc(label.lower())}" data-size="{size if num(size) else -1}" data-load="{load_s:.3f}"\n'
        f'        data-pp="{pp if num(pp) else -1:.2f}" data-tg="{tg if num(tg) else -1:.2f}" data-gr="{gr if num(gr) else -1:.3f}"\n'
        f'        data-dg="{gap if num(gap) else -1}" data-roof="{roof if num(roof) else 0:.1f}">\n'
        "      <td>\n"
        f'        <div class="m-name">{esc(label)}{name_extra}</div>\n'
        f'        <div class="sub">{sub}</div>\n'
        "      </td>\n"
        f'      <td class="num">{f"{size:.2f} GiB" if num(size) else "-"}</td>\n'
        f"      <td>{vram_cell}</td>\n"
        f'      <td class="num">{f"{load_s:.2f}s" if num(load) else "-"}</td>\n'
        f'      <td class="num"><b>{f"{pp:.1f}" if num(pp) else "-"}</b></td>\n'
        f'      <td class="num"><b>{f"{tg:.1f}" if num(tg) else "-"}</b></td>\n'
        f'      <td class="num">{f"{gr:.2f}x" if num(gr) else "-"}</td>\n'
        f"      <td>{op_pill(pre_top)}</td>\n"
        f"      <td>{op_pill(dec_top)}</td>\n"
        f'      <td class="num{gap_cls}">{gap_txt}</td>\n'
        f'      <td class="num {roof_cls}">{fmt_roof(roof)}</td>\n'
        "    </tr>\n"
    )

    detail = (
        f'    <tr class="detail-row" id="det-{idx}" style="display:none">\n'
        '      <td colspan="11">\n'
        '        <div class="detail-grid">\n'
        f'          <div><div class="det-title">Prefill Ops (ungraphed)</div>{render_ops_table(rec.get("prefill_ops") or [], rec.get("prefill_gap_pct"))}</div>\n'
        f'          <div><div class="det-title">Decode Ops (ungraphed)</div>{render_ops_table(rec.get("decode_ops") or [], rec.get("decode_gap_pct"))}</div>\n'
        "        </div>\n"
        "      </td>\n"
        "    </tr>\n"
    )
    return row + detail


def render_kpis(records: list[dict]) -> str:
    total = len(records)
    passed = sum(1 for r in records if r.get("ok", True))
    pct = (100.0 * passed / total) if total else 0.0

    fastest = max(
        (r for r in records if r.get("ok", True) and num(r.get("tg_tps"))),
        key=lambda r: r["tg_tps"],
        default=None,
    )
    best_roof_rec = None
    best_roof = None
    for r in records:
        pr = peak_roof(r)
        if pr is not None and (best_roof is None or pr > best_roof):
            best_roof, best_roof_rec = pr, r
    worst_gap_rec = max(
        (r for r in records if num(r.get("decode_gap_pct"))),
        key=lambda r: r["decode_gap_pct"],
        default=None,
    )

    kpis = [
        (
            "Coverage",
            f"{passed} / {total}",
            f"{pct:.0f}% pass",
        ),
        (
            "Fastest Decode",
            f"{fastest['tg_tps']:.1f}" if fastest else "n/a",
            f"tok/s on {esc(fastest.get('label'))}" if fastest else "no successful runs",
        ),
        (
            "Best Peak Roof",
            f"{best_roof:.0f}%" if best_roof is not None else "n/a",
            f"{esc(best_roof_rec.get('label'))} closest to bandwidth limit" if best_roof_rec else "no roofline data",
        ),
        (
            "Worst Untimed Gap",
            f"{worst_gap_rec['decode_gap_pct']:.1f}%" if worst_gap_rec else "n/a",
            f"{esc(worst_gap_rec.get('label'))} decode outside profiler spans" if worst_gap_rec else "all decode time attributed",
        ),
    ]
    return "\n".join(
        f'    <div class="kpi"><div class="kpi-l">{lbl}</div><div class="kpi-v">{val}</div>'
        f'<div class="kpi-s">{sub}</div></div>'
        for lbl, val, sub in kpis
    )


def render_findings(findings: list[dict]) -> str:
    if not findings:
        return '  <div class="muted">No automatic bottlenecks detected.</div>'
    cards = []
    for f in findings:
        sev = f["sev"]
        models = f["models"]
        items = []
        for r in models[:6]:
            size = r.get("size_gib")
            tg = r.get("tg_tps")
            bits = []
            if num(size):
                bits.append(f"{size:.2f} GiB")
            if num(tg):
                bits.append(f"{tg:.1f} TG")
            suffix = f" ({', '.join(bits)})" if bits else ""
            items.append(f"{esc(r.get('label'))}{esc(suffix)}")
        if len(models) > 6:
            items.append(f"+{len(models) - 6} more")
        cards.append(
            f'    <div class="opp {sev}">\n'
            '      <div class="opp-head">\n'
            f'        <span class="badge {sev}">{sev.upper()}</span>\n'
            f'        <span class="opp-title">{esc(f["title"])}</span>\n'
            f'        <span class="opp-impact">{esc(f["impact"])}</span>\n'
            "      </div>\n"
            f'      <div class="opp-models">{", ".join(items)}</div>\n'
            f'      <div class="opp-why">{esc(f["why"])}</div>\n'
            "    </div>"
        )
    return "\n".join(cards)


def render_html(records: list[dict], ctx_default: int, steps_default: int, temp_default: float) -> str:
    total = len(records)
    passed = sum(1 for r in records if r.get("ok", True))
    findings = build_findings(records)
    rows = "\n".join(render_row(i, r) for i, r in enumerate(records))
    lines = [stat_line(r, ctx_default, steps_default, temp_default) for r in records]

    cat_counts = {
        "all": total,
        "alert": sum(1 for r in records if is_target(r)),
        "offload": sum(1 for r in records if category(r) == "offload"),
        "hybrid": sum(1 for r in records if category(r) == "hybrid"),
        "dense": sum(1 for r in records if category(r) == "dense"),
        "looped": sum(1 for r in records if category(r) == "looped"),
    }
    filters = [
        ("all", "All"),
        ("alert", "Targets"),
        ("offload", "Host-Offloaded"),
        ("hybrid", "Hybrid / Recurrent"),
        ("dense", "Dense"),
        ("looped", "Looped / Diffusion"),
    ]
    filter_btns = "\n".join(
        f'      <button class="fbtn{" active" if key == "all" else ""}" data-filter="{key}" '
        f'onclick="filterRows(\'{key}\', this)">{esc(name)} ({cat_counts[key]})</button>'
        for key, name in filters
    )

    today = dt.date.today().isoformat()
    title = f"Mantle {total}-Model Profile Report" if total else "Mantle Profile Report"
    html_out = []
    html_out.append("<!doctype html>")
    html_out.append('<html lang="en">')
    html_out.append("<head>")
    html_out.append('<meta charset="utf-8">')
    html_out.append(f"<title>{esc(title)}</title>")
    html_out.append(f"<style>{CSS}</style>")
    html_out.append("</head>")
    html_out.append("<body>")
    html_out.append('<div class="wrap">')
    html_out.append("  <header>")
    html_out.append("    <div>")
    html_out.append(f"      <h1>{esc(title)}</h1>")
    html_out.append(
        f'      <div class="meta">{passed}/{total} models passed · '
        f"{ctx_default} ctx · {steps_default} gen tok · {temp_default:.1f} temp</div>"
    )
    html_out.append("    </div>")
    html_out.append(f'    <div class="meta">Generated {today}</div>')
    html_out.append("  </header>")
    html_out.append("")
    html_out.append('  <div class="kpis">')
    html_out.append(render_kpis(records))
    html_out.append("  </div>")
    html_out.append("")
    html_out.append("  <h2>Ranked Optimisation Opportunities</h2>")
    html_out.append('  <div class="opps">')
    html_out.append(render_findings(findings))
    html_out.append("  </div>")
    html_out.append("")
    html_out.append(f"  <h2>All {total} Profiled Models</h2>")
    html_out.append('  <div class="toolbar">')
    html_out.append('    <div class="filters">')
    html_out.append(filter_btns)
    html_out.append("    </div>")
    html_out.append(
        '    <div class="hint">Click any column header to sort · Click any row to inspect per-op breakdown</div>'
    )
    html_out.append("  </div>")
    html_out.append("")
    html_out.append('  <div class="tbl-wrap">')
    html_out.append('    <table class="main" id="tbl">')
    html_out.append("      <thead>")
    html_out.append("        <tr>")
    html_out.append('          <th onclick="sortBy(\'name\', false)">Model</th>')
    html_out.append('          <th class="num" onclick="sortBy(\'size\', true)">Size</th>')
    html_out.append("          <th>VRAM / Host</th>")
    html_out.append('          <th class="num" onclick="sortBy(\'load\', true)">Load</th>')
    html_out.append('          <th class="num" onclick="sortBy(\'pp\', true)">PP tok/s</th>')
    html_out.append('          <th class="num" onclick="sortBy(\'tg\', true)">TG tok/s</th>')
    html_out.append('          <th class="num" onclick="sortBy(\'gr\', true)">Graph</th>')
    html_out.append("          <th>Top Prefill Op</th>")
    html_out.append("          <th>Top Decode Op</th>")
    html_out.append('          <th class="num" onclick="sortBy(\'dg\', true)">Gap %</th>')
    html_out.append('          <th class="num" onclick="sortBy(\'roof\', true)">Peak Roof</th>')
    html_out.append("        </tr>")
    html_out.append("      </thead>")
    html_out.append('      <tbody id="tbody">')
    if rows:
        html_out.append("    " + rows)
    else:
        html_out.append('    <tr class="data-row"><td colspan="11" class="muted">No models profiled.</td></tr>')
    html_out.append("      </tbody>")
    html_out.append("    </table>")
    html_out.append("  </div>")
    html_out.append("")
    html_out.append("  <h2>Plain-Text Summary</h2>")
    html_out.append('  <div class="summary-wrap">')
    html_out.append('    <div class="summary-head">')
    html_out.append(
        '      <span class="hint" style="margin:0">Pipe-delimited stat lines, one per model (same as stdout)</span>'
    )
    html_out.append(
        '      <button class="fbtn" id="copy-btn" onclick="copySummary()">Copy summary</button>'
    )
    html_out.append("    </div>")
    html_out.append(
        '<pre class="summary" id="summary-text">' + html.escape("\n".join(lines)) + "</pre>"
    )
    html_out.append("  </div>")
    html_out.append("</div>")
    html_out.append("")
    html_out.append(f"<script>{SCRIPT}</script>")
    html_out.append("</body>")
    html_out.append("</html>")
    return "\n".join(html_out) + "\n"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Profile Mantle models and render an interactive HTML report."
    )
    ap.add_argument("--models-dir", default=DEFAULT_MODELS_DIR,
                    help=f"directory searched recursively for .mcf models (default {DEFAULT_MODELS_DIR})")
    ap.add_argument("--binary", default=DEFAULT_BINARY,
                    help=f"mantle binary to run (default {DEFAULT_BINARY})")
    ap.add_argument("--from-json", dest="from_json", default=None,
                    help="render from saved JSON instead of running mantle")
    ap.add_argument("--out-json", dest="out_json", default=None,
                    help="save raw profile JSON to this path")
    ap.add_argument("--output-html", dest="output_html", default="profile_report.html",
                    help="write the HTML report to this path")
    ap.add_argument("--open", action="store_true",
                    help="launch xdg-open on the generated HTML report")
    ap.add_argument("--temp", type=float, default=0.0,
                    help="sampling temperature recorded in the report (default 0.0)")
    ap.add_argument("--ctx", type=int, default=4096,
                    help="context length passed as -c and recorded in the summary (default 4096)")
    ap.add_argument("--steps", type=int, default=32,
                    help="decoded tokens per measured run (default 32)")
    ap.add_argument("--timeout", type=int, default=300,
                    help="per-run timeout in seconds (default 300)")
    return ap.parse_args(argv)


def load_records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "models" in data and isinstance(data["models"], list):
            return data["models"]
        if "results" in data and isinstance(data["results"], list):
            return data["results"]
        return [data]
    if isinstance(data, list):
        return data
    raise SystemExit(f"profile_report: unsupported JSON shape in {path}")


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.from_json:
        records = load_records(Path(args.from_json))
    else:
        records = profile_models(args, Path(args.models_dir))

    if not records:
        print("profile_report: no records to report", file=sys.stderr)
        return 1

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    lines = [stat_line(r, args.ctx, args.steps, args.temp) for r in records]
    for line in lines:
        print(line)

    html_path = Path(args.output_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(
        render_html(records, args.ctx, args.steps, args.temp), encoding="utf-8"
    )
    print(f"profile_report: wrote {html_path}", file=sys.stderr)

    if args.open:
        try:
            subprocess.Popen(["xdg-open", str(html_path.resolve())])
        except OSError as exc:
            print(f"profile_report: could not open {html_path}: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
