#!/usr/bin/env python3
"""Quantise a BF16/unquantised MCF model across active Tier 1 formats and produce a
speed & quality comparison matrix (Size, BPW, Mean KL, Top-1, PPL, CUDA/CPU/Vulkan tok/s).

Examples:
  scripts/quant_matrix.py /work/models/mcf/Qwen3.5-0.8B/Qwen3.5-0.8B.mcf
  scripts/quant_matrix.py /path/to/Model-BF16.mcf --out /work/models/quant/model-matrix
  scripts/quant_matrix.py /path/to/MoE-BF16.mcf --methods q8,nq4-32,nq4-64,tc3-128,tc2-64,tq-128
  scripts/quant_matrix.py /path/to/Model-BF16.mcf --backends cuda,cpu,vulkan --delete-quants
  scripts/quant_matrix.py --format-only /work/models/quant/qwen3.5-0.8b-matrix/bench_compare.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_METHODS = [
    "q8",
    "k6",
    "k4",
    "nq4-32",
    "nq4-64",
    "nq4-128",
    "tc3-64",
    "tc3-128",
    "tc2-64",
    "tc2-128",
    "tq-64",
    "tq-128",
    "tq-256",
]

CALIBRATED_PREFIXES = ("k4", "k6", "nq4-", "tc3-", "tc2-", "tq-")
GPTQ_PREFIXES = ("nq4-", "tc3-", "tc2-", "tq-")


def needs_calibration(method: str) -> bool:
    return method.startswith(CALIBRATED_PREFIXES)


def needs_gptq_hessian(method: str) -> bool:
    return method.startswith(GPTQ_PREFIXES)


def resolve_mantle_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (
        ROOT / "target" / "release" / "mantle-cuda",
        ROOT / "target" / "release" / "mantle",
    ):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("mantle")
    if found:
        return found
    raise FileNotFoundError(
        "could not find mantle binary; pass --mantle <PATH> or run `just build-cuda` / `just build`"
    )


def resolve_vulkan_bin(explicit: str | None, fallback: str) -> str:
    if explicit:
        return explicit
    candidate = ROOT / "target" / "release" / "mantle-vulkan"
    if candidate.is_file():
        return str(candidate)
    return fallback


def git_short_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def parse_rate(tok: str) -> float:
    tok = tok.strip().lower()
    if tok.endswith("k"):
        return float(tok[:-1]) * 1000.0
    return float(tok)


def parse_avg_line(output: str) -> dict[str, float]:
    for line in output.splitlines():
        m = re.match(r"^\s*Avg\s+([0-9.]+k?)\s+([0-9.]+k?)\s+([0-9.]+k?)\s*$", line)
        if m:
            return {
                "prompt_tps": round(parse_rate(m.group(1)), 2),
                "gen_tps": round(parse_rate(m.group(2)), 2),
                "total_tps": round(parse_rate(m.group(3)), 2),
            }
    raise RuntimeError(
        f"could not parse Avg row from `mantle benchmark` output:\n{output[-800:]}"
    )


def run_logged(cmd: list[str], *, allow_fail: bool = False) -> tuple[int, str, str, float]:
    print(f"+ {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=allow_fail, text=True)
    elapsed = time.monotonic() - t0
    if not allow_fail and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc.returncode, proc.stdout or "", proc.stderr or "", elapsed


def capture_calibration(
    mantle: str,
    src: Path,
    cal_dir: Path,
    corpus: str,
    tokens: int,
    chunk: int,
    backend: str,
) -> tuple[Path, Path, float]:
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_path = cal_dir / "cal.safetensors"
    imp_path = cal_dir / "imp.safetensors"
    if cal_path.exists() and imp_path.exists():
        print(f"Reusing existing calibration files in {cal_dir}", flush=True)
        return cal_path, imp_path, 0.0

    cmd = [
        mantle,
        "probe",
        str(src),
        "--capture-only",
        "--backend",
        backend,
        "--corpus",
        corpus,
        "--tokens",
        str(tokens),
        "--chunk",
        str(chunk),
        "--calibration-out",
        str(cal_path),
        "--importance-out",
        str(imp_path),
    ]
    _, _, _, secs = run_logged(cmd)
    return cal_path, imp_path, round(secs, 2)


def quantise_formats(
    mantle: str,
    src: Path,
    models_dir: Path,
    methods: list[str],
    recipes: list[str],
    cal_path: Path | None,
    imp_path: Path | None,
    calib_backend: str,
    pins: list[str],
    keeps: list[str],
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    src_bytes = src.stat().st_size
    built: dict[str, dict[str, object]] = {}
    skipped: dict[str, str] = {}
    multi_recipe = len(recipes) > 1

    for recipe in recipes:
        for method in methods:
            if recipe == "mixed" and method in ("q8", "k6"):
                continue
            label = f"{method}-mixed" if (recipe == "mixed" and multi_recipe) else method
            suffix = f"{method}.mixed" if recipe == "mixed" else method
            dst = models_dir / f"{stem}.{suffix}.mcf"
            if dst.exists():
                print(f"Reusing existing {dst.name}", flush=True)
                secs = 0.0
            else:
                cmd = [
                    mantle,
                    "quantize",
                    str(src),
                    str(dst),
                    "--method",
                    method,
                    "--recipe",
                    recipe,
                ]
                if needs_calibration(method) and imp_path is not None:
                    cmd += ["--importance", str(imp_path)]
                if (needs_gptq_hessian(method) or recipe == "mixed") and cal_path is not None:
                    cmd += [
                        "--calibration",
                        str(cal_path),
                        "--backend",
                        calib_backend,
                    ]
                if recipe == "uniform":
                    for pin in pins:
                        cmd += ["--pin", pin]
                    for keep in keeps:
                        cmd += ["--keep", keep]

                rc, stdout, stderr, secs = run_logged(cmd, allow_fail=True)
                if rc != 0:
                    reason = (
                        (stderr.strip() or stdout.strip()).splitlines()[-1]
                        if (stderr or stdout)
                        else f"exit {rc}"
                    )
                    print(f"  WARNING: skipping {label}: {reason}", file=sys.stderr, flush=True)
                    if dst.exists():
                        dst.unlink()
                    skipped[label] = reason
                    continue

            size = dst.stat().st_size
            built[label] = {
                "path": str(dst),
                "bytes": size,
                "mib": round(size / (1024 * 1024), 2),
                "ratio_vs_bf16": round(size / src_bytes, 4),
                "quantize_secs": round(secs, 2),
                "recipe": recipe,
            }
            print(
                f"  -> {label:<14} {size / (1024 * 1024):8.2f} MiB  ({secs:.1f}s)",
                flush=True,
            )

    return built, skipped


def run_compare(
    mantle: str,
    src: Path,
    ref_cache: Path,
    method_paths: list[tuple[str, Path]],
    corpus: str,
    max_tokens: int,
    backend: str,
    *,
    record: bool = True,
) -> dict[str, dict[str, object]]:
    if not method_paths:
        return {}
    ref_cache.mkdir(parents=True, exist_ok=True)
    by_name = {p.name: method for method, p in method_paths}
    cmd = [
        mantle,
        "compare",
        "--ref",
        str(src),
        "--corpus",
        corpus,
        "--max-tokens",
        str(max_tokens),
        "--backend",
        backend,
        "--ref-cache",
        str(ref_cache),
        "--jsonl",
    ]
    if record:
        cmd.append("--record")
    for _, path in method_paths:
        cmd += ["-m", str(path)]
    print(f"+ {' '.join(cmd[:12])} ... ({len(method_paths)} models)", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out: dict[str, dict[str, object]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        fname = Path(str(obj.get("model", ""))).name
        key = by_name.get(fname, fname)
        out[key] = obj
    return out


def run_bench(
    binary: str,
    model_path: Path,
    backend: str,
    steps: int,
    runs: int,
    warmup: int,
) -> dict[str, float]:
    cmd = [
        binary,
        "benchmark",
        str(model_path),
        "--backend",
        backend,
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "-n",
        str(steps),
    ]
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_avg_line(proc.stdout + "\n" + proc.stderr)


def render_markdown_table(
    title: str,
    entries: dict[str, dict[str, object]],
    backends: list[str],
    skipped: dict[str, str] | None = None,
) -> str:
    has_compare = any("compare" in v for v in entries.values())
    ref_ppl = None
    for v in entries.values():
        cmp = v.get("compare")
        if isinstance(cmp, dict) and "ref_ppl" in cmp:
            ref_ppl = float(cmp["ref_ppl"])
            break

    cols = ["Format", "Size (MiB)"]
    align = [":---", "---:"]
    if has_compare:
        cols += ["BPW", "Mean KL", "Median KL", "P99 KL", "Top-1", "PPL"]
        align += ["---:", "---:", "---:", "---:", "---:", "---:"]
    for b in backends:
        label = b.upper()
        cols += [f"{label} Gen (tok/s)", f"{label} PP (tok/s)"]
        align += ["---:", "---:"]

    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(align) + " |",
    ]

    for fmt, data in entries.items():
        mib = float(data.get("mib", 0.0))
        row = [f"`{fmt}`", f"{mib:,.2f}"]
        if has_compare:
            cmp = data.get("compare")
            if isinstance(cmp, dict):
                bpw = float(cmp.get("bpw", 0.0))
                kl = float(cmp.get("mean_kl", 0.0))
                med_kl = float(cmp.get("median_kl", 0.0))
                p99_kl = float(cmp.get("p99_kl", 0.0))
                top1 = float(cmp.get("top1_agree", 0.0)) * 100.0
                ppl = float(cmp.get("model_ppl", 0.0))
                row += [
                    f"{bpw:.2f}",
                    f"{kl:.4f}",
                    f"{med_kl:.4f}",
                    f"{p99_kl:.4f}",
                    f"{top1:.1f}%",
                    f"{ppl:.2f}",
                ]
            elif fmt == "bf16":
                ppl_s = f"{ref_ppl:.2f}" if ref_ppl is not None else "-"
                row += ["16.00", "0.0000", "0.0000", "0.0000", "100.0%", ppl_s]
            else:
                row += ["-", "-", "-", "-", "-", "-"]
        for b in backends:
            bstats = data.get(b)
            if isinstance(bstats, dict):
                gen = float(bstats.get("gen_tps", 0.0))
                pp = float(bstats.get("prompt_tps", 0.0))
                row += [f"{gen:.1f}", f"{pp:,.0f}"]
            else:
                row += ["-", "-"]
        lines.append("| " + " | ".join(row) + " |")

    if skipped:
        lines.append("")
        lines.append("Skipped formats:")
        for m, reason in skipped.items():
            lines.append(f"- `{m}`: {reason}")

    return "\n".join(lines) + "\n"


def format_existing_json(json_path: Path) -> int:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if "entries" in raw and isinstance(raw["entries"], dict):
        entries = raw["entries"]
        backends = raw.get("backends", [])
        title = raw.get("title", f"{json_path.parent.name} Speed & Quality Matrix")
        skipped = raw.get("skipped", {})
    else:
        # Compatible with ad-hoc bench_compare.json files
        entries = raw
        backends = [
            b
            for b in ("cuda", "cpu", "vulkan")
            if any(isinstance(v, dict) and b in v for v in entries.values())
        ]
        title = f"{json_path.parent.name} Speed & Quality Matrix"
        skipped = {}
    print(render_markdown_table(title, entries, backends, skipped), end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quantise a model across active Tier 1 formats and generate a speed & quality matrix."
    )
    parser.add_argument("model", nargs="?", help="Path to BF16/unquantised .mcf model")
    parser.add_argument("--out", help="Output directory (default: /work/models/quant/<stem>-matrix or ./<stem>-matrix)")
    parser.add_argument("--mantle", help="Path to mantle binary (defaults to target/release/mantle-cuda or mantle)")
    parser.add_argument("--mantle-vulkan", help="Path to Vulkan mantle binary (defaults to target/release/mantle-vulkan)")
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated quantisation methods (default: all 13 active Tier 1 formats)",
    )
    parser.add_argument(
        "--recipe",
        default="mixed",
        choices=["uniform", "mixed", "both"],
        help="Allocation recipe for sub-6-bit formats: mixed (default, protects control gates/routers/heads), uniform, or both",
    )
    parser.add_argument("--pin", action="append", default=[], help="Forward --pin PATTERN=METHOD to uniform mantle quantize runs (repeatable)")
    parser.add_argument("--keep", action="append", default=[], help="Forward --keep GLOB to mantle quantize (repeatable)")
    parser.add_argument("--calib-corpus", default="mixed", help="Calibration corpus preset (default: mixed)")
    parser.add_argument("--calib-tokens", type=int, default=1024, help="Calibration token count (default: 1024)")
    parser.add_argument("--calib-chunk", type=int, default=256, help="Calibration chunk size (default: 256)")
    parser.add_argument("--calib-backend", default="auto", choices=["auto", "cuda", "cpu"], help="Calibration & tc encoder backend")
    parser.add_argument("--compare-corpus", default="mixed", help="Compare corpus preset (default: mixed)")
    parser.add_argument("--compare-tokens", type=int, default=512, help="Compare token count (default: 512)")
    parser.add_argument("--compare-backend", default="auto", choices=["auto", "cuda", "cpu", "vulkan"], help="Compare forward backend")
    parser.add_argument(
        "--backends",
        default="cuda,cpu",
        help="Comma-separated benchmark backends (cuda,cpu,vulkan or none; default: cuda,cpu)",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Benchmark warmup runs (default: 1)")
    parser.add_argument("--cuda-steps", type=int, default=128)
    parser.add_argument("--cuda-runs", type=int, default=3)
    parser.add_argument("--cpu-steps", type=int, default=64)
    parser.add_argument("--cpu-runs", type=int, default=2)
    parser.add_argument("--vulkan-steps", type=int, default=128)
    parser.add_argument("--vulkan-runs", type=int, default=3)
    parser.add_argument("--skip-quantize", action="store_true", help="Reuse existing models in --out/models without quantising")
    parser.add_argument("--skip-compare", action="store_true", help="Skip `mantle compare`")
    parser.add_argument("--skip-bench", action="store_true", help="Skip `mantle benchmark`")
    parser.add_argument(
        "--delete-quants",
        action="store_true",
        help="Delete generated quantised .mcf files after measurements finish (source BF16 is never touched)",
    )
    parser.add_argument(
        "--format-only",
        metavar="JSON",
        help="Render a Markdown table from an existing matrix.json or bench_compare.json and exit",
    )
    args = parser.parse_args()

    if args.format_only:
        return format_existing_json(Path(args.format_only))

    if not args.model:
        parser.error("the following arguments are required: model (or pass --format-only JSON)")

    src = Path(args.model).resolve()
    if not src.is_file():
        print(f"ERROR: model not found: {src}", file=sys.stderr)
        return 1

    mantle = resolve_mantle_bin(args.mantle)
    mantle_vk = resolve_vulkan_bin(args.mantle_vulkan, mantle)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    backends = (
        []
        if args.skip_bench or args.backends.strip().lower() in ("", "none")
        else [b.strip().lower() for b in args.backends.split(",") if b.strip()]
    )

    if args.out:
        out_root = Path(args.out).resolve()
    elif Path("/work/models/quant").is_dir():
        out_root = Path("/work/models/quant") / f"{src.stem.lower()}-matrix"
    else:
        out_root = Path.cwd() / f"{src.stem.lower()}-matrix"

    cal_dir = out_root / "cal"
    models_dir = out_root / "models"
    ref_cache = out_root / "compare-ref-cache"
    out_root.mkdir(parents=True, exist_ok=True)

    cal_secs = 0.0
    cal_path: Path | None = None
    imp_path: Path | None = None
    skipped: dict[str, str] = {}

    recipes = ["uniform", "mixed"] if args.recipe == "both" else [args.recipe]
    if args.skip_quantize:
        built: dict[str, dict[str, object]] = {}
        multi_recipe = len(recipes) > 1
        for recipe in recipes:
            for method in methods:
                if recipe == "mixed" and method in ("q8", "k6"):
                    continue
                label = f"{method}-mixed" if (recipe == "mixed" and multi_recipe) else method
                suffix = f"{method}.mixed" if recipe == "mixed" else method
                dst = models_dir / f"{src.stem}.{suffix}.mcf"
                if not dst.is_file() and recipe == "mixed":
                    fallback = models_dir / f"{src.stem}.{method}.mcf"
                    if fallback.is_file():
                        dst = fallback
                if dst.is_file():
                    size = dst.stat().st_size
                    built[label] = {
                        "path": str(dst),
                        "bytes": size,
                        "mib": round(size / (1024 * 1024), 2),
                        "ratio_vs_bf16": round(size / src.stat().st_size, 4),
                        "quantize_secs": 0.0,
                        "recipe": recipe,
                    }
                else:
                    skipped[label] = "missing (--skip-quantize)"
    else:
        if any(needs_calibration(m) for m in methods):
            cal_path, imp_path, cal_secs = capture_calibration(
                mantle,
                src,
                cal_dir,
                args.calib_corpus,
                args.calib_tokens,
                args.calib_chunk,
                args.calib_backend,
            )
        built, skipped = quantise_formats(
            mantle,
            src,
            models_dir,
            methods,
            recipes,
            cal_path,
            imp_path,
            args.calib_backend,
            args.pin,
            args.keep,
        )

    method_paths = [(m, Path(str(info["path"]))) for m, info in built.items()]
    compare_results: dict[str, dict[str, object]] = {}
    if not args.skip_compare and method_paths:
        compare_bin = mantle_vk if args.compare_backend == "vulkan" else mantle
        compare_results = run_compare(
            compare_bin,
            src,
            ref_cache,
            method_paths,
            args.compare_corpus,
            args.compare_tokens,
            args.compare_backend,
            record=not args.delete_quants,
        )

    entries: dict[str, dict[str, object]] = {}
    all_runs: list[tuple[str, Path]] = [("bf16", src)] + method_paths
    step_map = {
        "cuda": (mantle, args.cuda_steps, args.cuda_runs),
        "cpu": (mantle, args.cpu_steps, args.cpu_runs),
        "vulkan": (mantle_vk, args.vulkan_steps, args.vulkan_runs),
    }

    for fmt, path in all_runs:
        size = path.stat().st_size
        entry: dict[str, object] = {
            "path": str(path),
            "bytes": size,
            "mib": round(size / (1024 * 1024), 2),
        }
        if fmt in built:
            entry["quantize_secs"] = built[fmt]["quantize_secs"]
            entry["ratio_vs_bf16"] = built[fmt]["ratio_vs_bf16"]
        if fmt in compare_results:
            entry["compare"] = compare_results[fmt]
        for b in backends:
            if b not in step_map:
                raise ValueError(f"unsupported backend {b!r} (use cuda, cpu, or vulkan)")
            b_bin, b_steps, b_runs = step_map[b]
            entry[b] = run_bench(b_bin, path, b, b_steps, b_runs, args.warmup)
        entries[fmt] = entry

    rev = git_short_rev()
    title = (
        f"{src.stem} Speed & Quality Matrix "
        f"({args.compare_tokens}-token {args.compare_corpus} corpus, rev {rev})"
    )
    table_md = render_markdown_table(title, entries, backends, skipped)

    payload = {
        "title": title,
        "git_rev": rev,
        "source": str(src),
        "source_bytes": src.stat().st_size,
        "calibration_secs": cal_secs,
        "backends": backends,
        "skipped": skipped,
        "entries": entries,
    }
    json_out = out_root / "matrix.json"
    md_out = out_root / "matrix.md"
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(table_md, encoding="utf-8")

    if args.delete_quants:
        for _, path in method_paths:
            if path.is_file():
                path.unlink()
        print(f"Deleted {len(method_paths)} quantised .mcf files (--delete-quants).", flush=True)

    print("\n" + table_md, flush=True)
    print(f"Saved {json_out} and {md_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
