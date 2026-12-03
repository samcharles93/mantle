#!/usr/bin/env python3
"""Reusable evaluation runner, Markdown report renderer, and baseline diff tool.

Replicates and generalises the issue-14 performance/size/quality analysis for
Mantle (Rust) against llama.cpp and historical baselines.

Usage:
  scripts/eval_report.py run --suite scripts/eval-suites/lfm3-1.7b.json --out spike/issue-14-rust
  scripts/eval_report.py render spike/issue-14-rust --baseline scripts/eval-suites/baselines/go-issue-14.json
  scripts/eval_report.py diff scripts/eval-suites/baselines/go-issue-14.json spike/issue-14-rust
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ALL_SECTIONS = ("cpu", "pairs", "cuda", "cache", "quantize", "quality")


def resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    raw_str = str(raw)
    if raw_str.startswith("./") or raw_str.startswith("../") or (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return (ROOT / p).resolve()


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    with path.open() as fh:
        header_line = fh.readline()
        if not header_line:
            return []
        header = header_line.rstrip("\n").split("\t")
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != len(header):
                continue
            rows.append(dict(zip(header, parts)))
    return rows


def write_tsv_header(path: Path, cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("\t".join(cols) + "\n")


def append_tsv_row(path: Path, values: list[Any]) -> None:
    with path.open("a") as fh:
        fh.write("\t".join(str(v) for v in values) + "\n")


def parse_load_s(text: str) -> float:
    m = re.search(r"^Load:\s*([^\s]+)", text, flags=re.M)
    if not m:
        return 0.0
    val = m.group(1).strip()
    if val.endswith("ms"):
        return float(val[:-2]) / 1000.0
    if val.endswith("us"):
        return float(val[:-2]) / 1e6
    if val.endswith("s"):
        return float(val[:-1])
    if ":" in val:
        parts = [float(p) for p in val.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
    return 0.0


def parse_mantle_benchmark(text: str) -> tuple[float, float, float]:
    load_s = parse_load_s(text)
    pp, tg = 0.0, 0.0
    for line in text.splitlines():
        if line.startswith("Avg"):
            parts = line.split()
            if len(parts) >= 3:
                pp = float(parts[1])
                tg = float(parts[2])
            break
    return load_s, pp, tg


def parse_llama_bench(text: str) -> tuple[float, float]:
    pp, tg = 0.0, 0.0
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 4:
            continue
        test_col = cells[-3] if len(cells) >= 3 else ""
        rate_col = cells[-2]
        rate_val = rate_col.replace(" ", "").split("±")[0]
        if re.fullmatch(r"pp[0-9]+", test_col):
            pp = float(rate_val)
        elif re.fullmatch(r"tg[0-9]+", test_col):
            tg = float(rate_val)
    return pp, tg


def parse_time_v(text: str) -> dict[str, Any]:
    rss_m = re.search(r"Maximum resident set size \(kbytes\):\s*([0-9]+)", text)
    user_m = re.search(r"User time \(seconds\):\s*([0-9.]+)", text)
    sys_m = re.search(r"System time \(seconds\):\s*([0-9.]+)", text)
    pct_m = re.search(r"Percent of CPU this job got:\s*([0-9]+)%", text)
    el_m = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", text)
    wall_s = 0.0
    if el_m:
        parts = [float(p) for p in el_m.group(1).split(":")]
        if len(parts) == 2:
            wall_s = parts[0] * 60.0 + parts[1]
        elif len(parts) == 3:
            wall_s = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        elif len(parts) == 1:
            wall_s = parts[0]
    user_s = float(user_m.group(1)) if user_m else 0.0
    sys_s = float(sys_m.group(1)) if sys_m else 0.0
    return {
        "rss_kb": int(rss_m.group(1)) if rss_m else 0,
        "user_s": user_s,
        "sys_s": sys_s,
        "cpu_s": user_s + sys_s,
        "cpu_pct": pct_m.group(1) if pct_m else "0",
        "wall_s": wall_s,
    }


def read_loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return ""


def check_load(skip: bool) -> float:
    raw = read_loadavg()
    load1 = float(raw.split()[0]) if raw else 0.0
    if not skip and load1 >= 3.0:
        raise RuntimeError(
            f"1-min loadavg is {load1:.2f} (>= 3.0); wait for machine to settle or pass --skip-load-check"
        )
    return load1


def cmd_output(args: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.STDOUT, text=True).strip()
    except Exception:
        return ""


def collect_env(suite: dict[str, Any]) -> dict[str, Any]:
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gib = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                mem_gib = kb / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    gpu_raw = cmd_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"]
    )
    gpu_info = gpu_raw
    if gpu_raw and "," in gpu_raw:
        parts = [p.strip() for p in gpu_raw.split(",")]
        if len(parts) == 3:
            gpu_info = f"{parts[0]} ({parts[1]} total, {parts[2]} free)"
    llama_repo = Path("/work/ai/llama.cpp")
    llama_commit = cmd_output(["git", "-C", str(llama_repo), "rev-parse", "--short", "HEAD"]) if llama_repo.exists() else ""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "cpu_model": cpu_model,
        "cpus": os.cpu_count() or 1,
        "ram_gib": round(mem_gib, 1),
        "gpu": gpu_info,
        "git_sha": cmd_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT),
        "git_branch": cmd_output(["git", "branch", "--show-current"], cwd=ROOT),
        "git_dirty": bool(cmd_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "llama_commit": llama_commit,
        "suite": suite.get("name", ""),
        "model": suite.get("model", {}),
    }


def run_timed(cmd: list[str], env_extra: dict[str, str] | None = None) -> tuple[int, str, dict[str, Any]]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["/usr/bin/time", "-v", *cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return proc.returncode, proc.stdout, parse_time_v(proc.stdout)


def run_cuda_timed(
    cmd: list[str], env_extra: dict[str, str] | None = None
) -> tuple[int, str, dict[str, Any], int]:
    samples: list[int] = []
    stop_ev = threading.Event()

    def sampler() -> None:
        while not stop_ev.is_set():
            out = cmd_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            )
            for tok in out.splitlines():
                tok = tok.strip()
                if tok.isdigit():
                    samples.append(int(tok))
            stop_ev.wait(0.1)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        rc, out, tv = run_timed(cmd, env_extra=env_extra)
    finally:
        stop_ev.set()
        th.join(timeout=2.0)
    peak_vram = max(samples) if samples else 0
    return rc, out, tv, peak_vram


def section_log(run_dir: Path, name: str, msg: str) -> None:
    log_path = run_dir / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as fh:
        fh.write(msg.rstrip("\n") + "\n")
    print(msg, flush=True)


def run_cpu_section(suite: dict[str, Any], run_dir: Path, repeats_override: int | None) -> dict[str, Any]:
    cfg = suite["cpu"]
    repeats = repeats_override or cfg["repeats"]
    steps = cfg["steps"]
    warmup = cfg["warmup"]
    runs = cfg["runs"]
    threads = cfg["threads"]
    prompt = suite["prompts"]["default"]
    bin_mantle = str(resolve_path(suite["binaries"]["mantle_cpu"]))
    bin_llama = str(resolve_path(suite["binaries"]["llama_cpu"]))
    out_tsv = run_dir / "out" / "cpu-matrix.tsv"
    write_tsv_header(
        out_tsv, ["config", "rep", "engine", "size_bytes", "load_s", "pp_tps", "tg_tps", "peak_rss_kb"]
    )

    items = cfg["items"]
    count = len(items)
    load_start = read_loadavg()
    section_log(run_dir, "cpu-matrix", f"=== cpu start load={load_start} ===")
    for rep in range(1, repeats + 1):
        offset = (rep - 1) % count
        for i in range(count):
            item = items[(offset + i) % count]
            path = Path(item["path"])
            if not path.exists():
                section_log(run_dir, "cpu-matrix", f"SKIP missing {path}")
                continue
            if item["engine"] == "mantle":
                rc, out, tv = run_timed(
                    [
                        bin_mantle,
                        "benchmark",
                        "--model",
                        str(path),
                        "--backend",
                        "cpu",
                        "--prompt",
                        prompt,
                        "--steps",
                        str(steps),
                        "--warmup",
                        str(warmup),
                        "--runs",
                        str(runs),
                    ]
                )
                load_s, pp, tg = parse_mantle_benchmark(out)
            else:
                rc, out, tv = run_timed(
                    [
                        bin_llama,
                        "-m",
                        str(path),
                        "-p",
                        str(steps),
                        "-n",
                        str(steps),
                        "-r",
                        str(runs),
                        "-t",
                        str(threads),
                        "-ngl",
                        "0",
                    ]
                )
                load_s = 0.0
                pp, tg = parse_llama_bench(out)
            if rc != 0:
                section_log(run_dir, "cpu-matrix", f"FAIL {item['config']} rep={rep} rc={rc}\n{out[-500:]}")
                continue
            append_tsv_row(
                out_tsv,
                [
                    item["config"],
                    rep,
                    item["engine"],
                    path.stat().st_size,
                    f"{load_s:.4f}",
                    f"{pp:.2f}",
                    f"{tg:.2f}",
                    tv["rss_kb"],
                ],
            )
            section_log(
                run_dir,
                "cpu-matrix",
                f"rep={rep} {item['config']} load={load_s:.4f}s pp={pp:.2f} tg={tg:.2f} rss={tv['rss_kb']}kB",
            )
    load_end = read_loadavg()
    section_log(run_dir, "cpu-matrix", f"=== cpu end load={load_end} ===")
    return {"load_start": load_start, "load_end": load_end, "repeats": repeats, "steps": steps}


def run_pair_group(
    group: dict[str, Any],
    out_tsv: Path,
    suite: dict[str, Any],
    run_dir: Path,
    threads: int,
    repeats_override: int | None,
) -> None:
    repeats = repeats_override or group["repeats"]
    steps = group["steps"]
    warmup = group["warmup"]
    runs = group["runs"]
    prompt = suite["prompts"][group["prompt_key"]]
    bin_mantle = str(resolve_path(suite["binaries"]["mantle_cpu"]))
    bin_llama = str(resolve_path(suite["binaries"]["llama_cpu"]))
    write_tsv_header(out_tsv, ["pair", "rep", "engine", "config", "pp_tps", "tg_tps", "peak_rss_kb"])

    for item in group["items"]:
        label = item["pair"]
        mcf = Path(item["mantle"])
        gguf = Path(item["llama"])
        for rep in range(1, repeats + 1):
            order = ("mantle", "llama") if rep % 2 == 1 else ("llama", "mantle")
            for who in order:
                if who == "mantle":
                    rc, out, tv = run_timed(
                        [
                            bin_mantle,
                            "benchmark",
                            "--model",
                            str(mcf),
                            "--backend",
                            "cpu",
                            "--prompt",
                            prompt,
                            "--steps",
                            str(steps),
                            "--warmup",
                            str(warmup),
                            "--runs",
                            str(runs),
                        ]
                    )
                    _, pp, tg = parse_mantle_benchmark(out)
                    cfg_name = mcf.stem
                else:
                    rc, out, tv = run_timed(
                        [
                            bin_llama,
                            "-m",
                            str(gguf),
                            "-p",
                            str(steps),
                            "-n",
                            str(steps),
                            "-r",
                            str(runs),
                            "-t",
                            str(threads),
                            "-ngl",
                            "0",
                        ]
                    )
                    pp, tg = parse_llama_bench(out)
                    cfg_name = gguf.stem
                if rc != 0:
                    section_log(run_dir, "cpu-pairs", f"FAIL {label} rep={rep} {who} rc={rc}")
                    continue
                append_tsv_row(out_tsv, [label, rep, who, cfg_name, f"{pp:.2f}", f"{tg:.2f}", tv["rss_kb"]])
                section_log(
                    run_dir,
                    "cpu-pairs",
                    f"{label} rep={rep} {who} pp={pp:.2f} tg={tg:.2f} rss={tv['rss_kb']}kB",
                )


def run_pairs_section(suite: dict[str, Any], run_dir: Path, repeats_override: int | None) -> dict[str, Any]:
    cfg = suite["pairs"]
    threads = cfg["threads"]
    load_start = read_loadavg()
    section_log(run_dir, "cpu-pairs", f"=== pairs start load={load_start} ===")
    run_pair_group(
        cfg["pairs_64"],
        run_dir / "out" / "cpu-pairs-64.tsv",
        suite,
        run_dir,
        threads,
        repeats_override,
    )
    run_pair_group(
        cfg["matched_96"],
        run_dir / "out" / "cpu-matched-pp96.tsv",
        suite,
        run_dir,
        threads,
        repeats_override,
    )
    load_end = read_loadavg()
    section_log(run_dir, "cpu-pairs", f"=== pairs end load={load_end} ===")
    return {"load_start": load_start, "load_end": load_end}


def run_cuda_section(suite: dict[str, Any], run_dir: Path, repeats_override: int | None) -> dict[str, Any]:
    cfg = suite["cuda"]
    repeats = repeats_override or cfg["repeats"]
    steps = cfg["steps"]
    warmup = cfg["warmup"]
    runs = cfg["runs"]
    prompt_default = suite["prompts"]["default"]
    prompt_64 = suite["prompts"]["matched_64"]
    bin_cuda = str(resolve_path(suite["binaries"]["mantle_cuda"]))
    bin_llama = str(resolve_path(suite["binaries"]["llama_cuda"]))

    out_matrix = run_dir / "out" / "cuda-matrix.tsv"
    out_matched = run_dir / "out" / "cuda-matched-pp64.tsv"
    out_small = run_dir / "out" / "cuda-qwen06b.tsv"
    out_mma = run_dir / "out" / "cuda-mma.tsv"
    err_log = run_dir / "logs" / "cuda-errors.log"
    err_log.parent.mkdir(parents=True, exist_ok=True)
    err_log.write_text("")

    cols = ["config", "rep", "engine", "size_bytes", "load_s", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"]
    write_tsv_header(out_matrix, cols)
    write_tsv_header(out_matched, cols)
    write_tsv_header(out_small, cols)
    write_tsv_header(out_mma, ["config", "mma", "rep", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"])

    load_start = read_loadavg()
    section_log(run_dir, "cuda-matrix", f"=== cuda start load={load_start} ===")
    skipped: dict[str, str] = {}

    def one(
        tsv: Path, rep: int, engine: str, label: str, path: Path, prompt: str, extra_env: dict[str, str] | None = None
    ) -> bool:
        if not path.exists():
            skipped[label] = f"missing file: {path}"
            return False
        if engine == "mantle":
            rc, out, tv, vram = run_cuda_timed(
                [
                    bin_cuda,
                    "benchmark",
                    "--model",
                    str(path),
                    "--backend",
                    "cuda",
                    "--prompt",
                    prompt,
                    "--steps",
                    str(steps),
                    "--warmup",
                    str(warmup),
                    "--runs",
                    str(runs),
                ],
                env_extra=extra_env,
            )
            if rc != 0:
                pre_time = out.split("Command exited with non-zero status")[0].strip()
                err_lines = [l.strip() for l in pre_time.splitlines() if l.strip()]
                err_detail = next(
                    (l for l in reversed(err_lines) if l.startswith("mantle:") or "error" in l.lower()),
                    err_lines[-1] if err_lines else "",
                )
                msg = f"exit={rc}: {err_detail}"
                with err_log.open("a") as fh:
                    fh.write(f"=== ERROR {label} rep={rep} rc={rc} ===\n{out}\n")
                skipped[label] = msg
                section_log(run_dir, "cuda-matrix", f"ERROR {label}: {msg}")
                return False
            if "backend cuda: using CPU" in out:
                fallback_line = next(
                    (l.strip() for l in out.splitlines() if "backend cuda: using CPU" in l),
                    "backend cuda: using CPU",
                )
                with err_log.open("a") as fh:
                    fh.write(f"=== UNSUPPORTED_ON_CUDA {label} rep={rep} ===\n{fallback_line}\n")
                skipped[label] = fallback_line
                section_log(run_dir, "cuda-matrix", f"UNSUPPORTED {label}: {fallback_line}")
                return False
            load_s, pp, tg = parse_mantle_benchmark(out)
        else:
            rc, out, tv, vram = run_cuda_timed(
                [bin_llama, "-m", str(path), "-ngl", "999", "-p", str(steps), "-n", str(steps), "-r", str(runs)],
                env_extra=extra_env,
            )
            if rc != 0:
                tail = " | ".join(out.strip().splitlines()[-3:]) if out.strip() else ""
                with err_log.open("a") as fh:
                    fh.write(f"=== ERROR {label} rep={rep} rc={rc} ===\n{out}\n")
                skipped[label] = f"exit={rc}: {tail}"
                section_log(run_dir, "cuda-matrix", f"ERROR {label}: exit={rc}")
                return False
            load_s = 0.0
            pp, tg = parse_llama_bench(out)

        append_tsv_row(
            tsv,
            [label, rep, engine, path.stat().st_size, f"{load_s:.4f}", f"{pp:.2f}", f"{tg:.2f}", vram, tv["rss_kb"]],
        )
        section_log(
            run_dir,
            "cuda-matrix",
            f"rep={rep} {label} load={load_s:.4f}s pp={pp:.2f} tg={tg:.2f} vram={vram}MiB rss={tv['rss_kb']}kB",
        )
        return True

    items = cfg["items"]
    count = len(items)
    for rep in range(1, repeats + 1):
        offset = (rep - 1) % count
        for i in range(count):
            item = items[(offset + i) % count]
            label = item["config"]
            if label in skipped:
                continue
            one(out_matrix, rep, item["engine"], label, Path(item["path"]), prompt_default)

    section_log(run_dir, "cuda-matrix", "=== CUDA matched 64-token prompt ===")
    for rep in range(1, repeats + 1):
        for item in cfg.get("matched_64", []):
            label = item["config"]
            if label in skipped:
                continue
            one(out_matched, rep, item["engine"], label, Path(item["path"]), prompt_64)

    section_log(run_dir, "cuda-matrix", "=== CUDA small model ===")
    for rep in range(1, repeats + 1):
        for item in cfg.get("small_model", []):
            one(out_small, rep, item["engine"], item["config"], Path(item["path"]), prompt_default)

    section_log(run_dir, "cuda-matrix", "=== CUDA MANTLE_CUDA_MMA A/B ===")
    for entry in cfg.get("mma_ab", []):
        cpath = Path(entry["path"])
        if not cpath.exists():
            continue
        for rep in range(1, repeats + 1):
            order = ("1", "0") if rep % 2 == 1 else ("0", "1")
            for mma in order:
                rc, out, tv, vram = run_cuda_timed(
                    [
                        bin_cuda,
                        "benchmark",
                        "--model",
                        str(cpath),
                        "--backend",
                        "cuda",
                        "--prompt",
                        prompt_64,
                        "--steps",
                        str(steps),
                        "--warmup",
                        str(warmup),
                        "--runs",
                        str(runs),
                    ],
                    env_extra={"MANTLE_CUDA_MMA": mma},
                )
                if rc == 0 and "backend cuda: using CPU" not in out:
                    _, pp, tg = parse_mantle_benchmark(out)
                    append_tsv_row(
                        out_mma, [entry["label"], mma, rep, f"{pp:.2f}", f"{tg:.2f}", vram, tv["rss_kb"]]
                    )
                    section_log(
                        run_dir,
                        "cuda-matrix",
                        f"MMA={mma} {entry['label']} rep={rep} pp={pp:.2f} tg={tg:.2f} vram={vram}MiB",
                    )

    load_end = read_loadavg()
    section_log(run_dir, "cuda-matrix", f"=== cuda end load={load_end} ===")
    return {"load_start": load_start, "load_end": load_end, "skipped": skipped}


def run_cache_section(suite: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    cfg = suite["cache"]
    bin_mem = str(resolve_path(suite["binaries"]["mem_report"]))
    bin_tp = str(resolve_path(suite["binaries"]["token_profile"]))
    bin_cpu = str(resolve_path(suite["binaries"]["mantle_cpu"]))

    load_start = read_loadavg()
    mem_rows: list[dict[str, Any]] = []
    mem_log_lines: list[str] = []
    for target in cfg.get("mem_report_targets", []):
        path = Path(target["path"])
        if not path.exists():
            continue
        out = cmd_output([bin_mem, str(path), *target.get("extra_args", [])])
        mem_log_lines.append(f"--- {target['label']} ---\n{out}\n")
        rss_m = re.search(r"rss=([0-9.]+)GB", out)
        anon_m = re.search(r"anonymous\(heap\)=([0-9.]+)GB", out)
        file_m = re.search(r"pss_file=([0-9.]+)GB", out)
        batch_m = re.search(r"can_batch\(64\)=(\w+)", out)
        file_sz_m = re.search(r"file=([0-9.]+)GB", out)
        mem_rows.append(
            {
                "label": target["label"],
                "file_gb": float(file_sz_m.group(1)) if file_sz_m else 0.0,
                "rss_gb": float(rss_m.group(1)) if rss_m else 0.0,
                "anon_gb": float(anon_m.group(1)) if anon_m else 0.0,
                "pss_file_gb": float(file_m.group(1)) if file_m else 0.0,
                "can_batch_64": batch_m.group(1) if batch_m else "",
            }
        )
    (run_dir / "logs" / "mem-report.log").write_text("\n".join(mem_log_lines))

    ab_cfg = cfg["token_profile_ab"]
    ab_rows: list[dict[str, Any]] = []
    ab_log_lines: list[str] = []
    tp_path = Path(ab_cfg["path"])
    if tp_path.exists():
        for rep in range(1, ab_cfg["pairs"] + 1):
            order = ("0", "1") if rep % 2 == 1 else ("1", "0")
            for cache_q8 in order:
                env = os.environ.copy()
                env["MANTLE_CACHE_Q8"] = cache_q8
                out = subprocess.check_output(
                    [
                        bin_tp,
                        str(tp_path),
                        str(ab_cfg["tokens"]),
                        str(ab_cfg["warmup"]),
                        str(ab_cfg["prefix"]),
                    ],
                    env=env,
                    stderr=subprocess.STDOUT,
                    text=True,
                ).strip()
                ab_log_lines.append(f"rep={rep} MANTLE_CACHE_Q8={cache_q8}: {out}")
                ms_m = re.search(r"=\s*([0-9.]+)\s*ms/token\s*=\s*([0-9.]+)\s*tok/s", out)
                if ms_m:
                    ab_rows.append(
                        {
                            "rep": rep,
                            "cache_q8": cache_q8,
                            "ms_per_tok": float(ms_m.group(1)),
                            "tok_s": float(ms_m.group(2)),
                        }
                    )
    (run_dir / "logs" / "q8-cache-ab.log").write_text("\n".join(ab_log_lines) + "\n")

    inspect_summary = ""
    iq_path = Path(cfg["inspect_quant"]) if cfg.get("inspect_quant") else None
    if iq_path and iq_path.exists():
        inspect_out = cmd_output([bin_cpu, "inspect", "--quant", str(iq_path)])
        (run_dir / "logs" / "inspect-k4m.log").write_text(inspect_out + "\n")
        inspect_summary = inspect_out

    cache_data = {
        "mem_report": mem_rows,
        "token_profile_ab": ab_rows,
        "inspect_quant": inspect_summary,
    }
    (run_dir / "out" / "cache-ab.json").write_text(json.dumps(cache_data, indent=2) + "\n")
    load_end = read_loadavg()
    return {"load_start": load_start, "load_end": load_end}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_quantize_section(
    suite: dict[str, Any], run_dir: Path, tmp_quant_dir: Path
) -> dict[str, Any]:
    cfg = suite["quantize"]
    bin_cpu = str(resolve_path(suite["binaries"]["mantle_cpu"]))
    src = Path(suite["model"]["bf16_ref"])
    out_tsv = run_dir / "out" / "quantize.tsv"
    write_tsv_header(
        out_tsv, ["method", "output_file", "size_bytes", "wall_s", "user_s", "sys_s", "cpu_s", "cpu_pct", "peak_rss_kb"]
    )

    tmp_quant_dir.mkdir(parents=True, exist_ok=True)
    load_start = read_loadavg()
    produced: dict[str, Path] = {}
    for entry in cfg["methods"]:
        name = entry["name"]
        dst = tmp_quant_dir / f"{suite['model']['name']}.{name}.mcf"
        if dst.exists():
            dst.unlink()
        rc, out, tv = run_timed([bin_cpu, "quantize", "--input", str(src), "--output", str(dst), *entry["args"]])
        (run_dir / "logs" / f"quantize.{name}.log").write_text(out)
        if rc != 0:
            section_log(run_dir, "quantize", f"FAIL quantize {name} rc={rc}")
            continue
        sz = dst.stat().st_size
        append_tsv_row(
            out_tsv,
            [
                name,
                dst.name,
                sz,
                f"{tv['wall_s']:.2f}",
                f"{tv['user_s']:.2f}",
                f"{tv['sys_s']:.2f}",
                f"{tv['cpu_s']:.2f}",
                tv["cpu_pct"],
                tv["rss_kb"],
            ],
        )
        produced[name] = dst
        section_log(
            run_dir,
            "quantize",
            f"{name}: size={sz} wall={tv['wall_s']:.2f}s cpu={tv['cpu_s']:.2f}s ({tv['cpu_pct']}%) rss={tv['rss_kb']}kB",
        )

    retired_lines = ["=== retired / deprecated method checks ==="]
    for m in cfg.get("retired_methods", []):
        probe_out = tmp_quant_dir / f"retired-{m}.mcf"
        proc = subprocess.run(
            [bin_cpu, "quantize", "--input", str(src), "--output", str(probe_out), "--method", m],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        retired_lines.append(f"--- --method {m} (exit={proc.returncode}) ---")
        retired_lines.append(proc.stdout.strip())
    (run_dir / "logs" / "retired-methods.log").write_text("\n".join(retired_lines) + "\n")
    load_end = read_loadavg()
    return {"load_start": load_start, "load_end": load_end, "produced": {k: str(v) for k, v in produced.items()}}


def run_quality_section(
    suite: dict[str, Any], run_dir: Path, tmp_quant_dir: Path, ref_cache_dir: Path
) -> dict[str, Any]:
    cfg = suite["quality"]
    bin_cpu = str(resolve_path(suite["binaries"]["mantle_cpu"]))
    ref_mcf = suite["model"]["bf16_ref"]
    eval_txt = suite["model"]["eval_text"]
    max_toks = str(cfg["max_tokens"])

    ref_cache_dir.mkdir(parents=True, exist_ok=True)
    load_start = read_loadavg()

    parity_paths = [c["path"] for c in cfg["candidates"] if Path(c["path"]).exists()]
    parity_jsonl = run_dir / "out" / "compare-parity.jsonl"
    if parity_paths:
        parity_args = [arg for p in parity_paths for arg in ("-m", p)]
        proc = subprocess.run(
            [
                bin_cpu,
                "compare",
                "--ref",
                ref_mcf,
                "--text-file",
                eval_txt,
                "--max-tokens",
                max_toks,
                "--backend",
                "cpu",
                "--ref-cache",
                str(ref_cache_dir),
                "--jsonl",
                *parity_args,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        parity_jsonl.write_text(proc.stdout)
        (run_dir / "logs" / "compare-parity.log").write_text(proc.stderr)

    rust_quant_paths: list[str] = []
    parity_by_name = {c["label"]: Path(c["path"]) for c in cfg["candidates"]}
    diff_rows: list[dict[str, Any]] = []
    for c in cfg["candidates"]:
        lbl = c["label"]
        qp = tmp_quant_dir / f"{suite['model']['name']}.{lbl}.mcf"
        if qp.exists():
            rust_quant_paths.append(str(qp))
            pp = parity_by_name[lbl]
            q_sha = sha256_file(qp)
            p_sha = sha256_file(pp) if pp.exists() else ""
            diff_rows.append(
                {
                    "label": lbl,
                    "rust_bytes": qp.stat().st_size,
                    "parity_bytes": pp.stat().st_size if pp.exists() else 0,
                    "same_bytes": qp.stat().st_size == (pp.stat().st_size if pp.exists() else -1),
                    "same_sha256": q_sha == p_sha,
                    "rust_sha256": q_sha[:12],
                    "parity_sha256": p_sha[:12],
                }
            )

    rust_jsonl = run_dir / "out" / "compare-rust-quant.jsonl"
    rust_quant_error = ""
    if rust_quant_paths:
        rust_args = [arg for p in rust_quant_paths for arg in ("-m", p)]
        proc = subprocess.run(
            [
                bin_cpu,
                "compare",
                "--ref",
                ref_mcf,
                "--text-file",
                eval_txt,
                "--max-tokens",
                max_toks,
                "--backend",
                "cpu",
                "--ref-cache",
                str(ref_cache_dir),
                "--jsonl",
                *rust_args,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        (run_dir / "logs" / "compare-rust-quant.log").write_text(proc.stderr)
        if proc.returncode == 0:
            rust_jsonl.write_text(proc.stdout)
        else:
            err_lines = [l.strip() for l in proc.stderr.splitlines() if l.strip()]
            rust_quant_error = err_lines[-1] if err_lines else f"exit={proc.returncode}"
            if rust_jsonl.exists():
                rust_jsonl.unlink()
    (run_dir / "out" / "quant-parity-diff.json").write_text(json.dumps(diff_rows, indent=2) + "\n")
    load_end = read_loadavg()
    out_meta: dict[str, Any] = {"load_start": load_start, "load_end": load_end}
    if rust_quant_error:
        out_meta["rust_quant_error"] = rust_quant_error
    return out_meta


def agg_rows(rows: list[dict[str, str]], key: str, metrics: list[str]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        grouped.setdefault(r[key], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for k, grp in grouped.items():
        entry: dict[str, Any] = {"n": len(grp), "rows": grp}
        for m in metrics:
            vals = []
            for r in grp:
                try:
                    v = float(r[m])
                    if not math.isnan(v):
                        vals.append(v)
                except (KeyError, ValueError):
                    pass
            if vals:
                entry[m] = (statistics.median(vals), min(vals), max(vals), len(vals))
        out[k] = entry
    return out


def fmt_stat(stat: tuple[float, float, float, int] | None, digits: int = 2, spread: bool = True) -> str:
    if not stat:
        return "-"
    med, lo, hi, n = stat
    if not spread or n < 2 or (hi - lo) < 0.05 * max(med, 1e-9):
        return f"{med:.{digits}f}"
    return f"{med:.{digits}f} ({lo:.{digits}f}-{hi:.{digits}f})"


def fmt_speedup_slower(a: float, b: float) -> str:
    if a <= 0 or b <= 0:
        return "-"
    if a >= b:
        return f"{a / b:.2f}x faster"
    return f"{b / a:.2f}x slower"


def build_summary_dict(suite: dict[str, Any], run_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    out_dir = run_dir / "out"
    cpu_agg = agg_rows(
        read_tsv(out_dir / "cpu-matrix.tsv"),
        "config",
        ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_rss_kb"],
    )
    cuda_agg = agg_rows(
        read_tsv(out_dir / "cuda-matrix.tsv"),
        "config",
        ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"],
    )
    quant_rows = read_tsv(out_dir / "quantize.tsv")

    def pack_perf(agg: dict[str, dict[str, Any]], has_vram: bool = False) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for k, v in agg.items():
            d: dict[str, Any] = {
                "size_mib": round(v["size_bytes"][0] / (1024 * 1024), 1) if "size_bytes" in v else 0,
                "pp_tps": round(v["pp_tps"][0], 2) if "pp_tps" in v else 0,
                "tg_tps": round(v["tg_tps"][0], 2) if "tg_tps" in v else 0,
                "peak_rss_mib": round(v["peak_rss_kb"][0] / 1024.0) if "peak_rss_kb" in v else 0,
            }
            if "load_s" in v:
                d["load_s"] = round(v["load_s"][0], 3)
            if has_vram and "peak_vram_mib" in v:
                d["peak_vram_mib"] = round(v["peak_vram_mib"][0])
            res[k] = d
        return res

    quant_dict: dict[str, Any] = {}
    for r in quant_rows:
        quant_dict[r["method"]] = {
            "size_bytes": int(r["size_bytes"]),
            "size_mib": round(int(r["size_bytes"]) / (1024 * 1024), 1),
            "wall_s": float(r["wall_s"]),
            "cpu_s": float(r["cpu_s"]),
            "cpu_pct": r["cpu_pct"],
            "peak_rss_mib": round(int(r["peak_rss_kb"]) / 1024.0),
        }

    compare_parity = [
        json.loads(line)
        for line in (out_dir / "compare-parity.jsonl").read_text().splitlines()
        if line.strip()
    ] if (out_dir / "compare-parity.jsonl").exists() else []

    qual_dict: dict[str, Any] = {}
    if compare_parity:
        qual_dict["positions"] = compare_parity[0]["positions"]
        qual_dict["ref_ppl"] = round(compare_parity[0]["ref_ppl"], 4)
        for r in compare_parity:
            lbl = Path(r["model"]).name.split(".")[-2]
            qual_dict[lbl] = {
                "mean_kl": round(r["mean_kl"], 6),
                "top1_pct": round(r["top1_agree"] * 100.0, 2),
                "model_ppl": round(r["model_ppl"], 4),
            }

    return {
        "name": f"{meta.get('git_branch', 'main')}@{meta.get('git_sha', 'unknown')}",
        "git": {"commit": meta.get("git_sha", ""), "branch": meta.get("git_branch", "")},
        "cpu": pack_perf(cpu_agg),
        "cuda": pack_perf(cuda_agg, has_vram=True),
        "quantize": quant_dict,
        "quality": qual_dict,
    }


def load_baseline(path: Path) -> dict[str, Any]:
    if path.is_dir():
        summary_path = path / "out" / "summary.json"
        if summary_path.exists():
            return json.loads(summary_path.read_text())
        raise FileNotFoundError(f"no out/summary.json in baseline directory {path}")
    return json.loads(path.read_text())


def render_pair_table(rows: list[dict[str, str]]) -> list[str]:
    by_pair: dict[str, dict[str, list[dict[str, str]]]] = {}
    for r in rows:
        by_pair.setdefault(r["pair"], {}).setdefault(r["engine"], []).append(r)
    lines = [
        "| pair | mantle pp | llama pp | pp ratio | mantle tg | llama tg | tg ratio | mantle RSS MiB | llama RSS MiB | n |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for pair, engines in by_pair.items():
        m_rows = engines.get("mantle", [])
        l_rows = engines.get("llama", [])
        m_pp = statistics.median([float(r["pp_tps"]) for r in m_rows]) if m_rows else 0.0
        l_pp = statistics.median([float(r["pp_tps"]) for r in l_rows]) if l_rows else 0.0
        m_tg = statistics.median([float(r["tg_tps"]) for r in m_rows]) if m_rows else 0.0
        l_tg = statistics.median([float(r["tg_tps"]) for r in l_rows]) if l_rows else 0.0
        m_rss = statistics.median([float(r["peak_rss_kb"]) for r in m_rows]) / 1024.0 if m_rows else 0.0
        l_rss = statistics.median([float(r["peak_rss_kb"]) for r in l_rows]) / 1024.0 if l_rows else 0.0
        lines.append(
            f"| {pair} | {m_pp:.2f} | {l_pp:.2f} | {fmt_speedup_slower(m_pp, l_pp)} | "
            f"{m_tg:.2f} | {l_tg:.2f} | {fmt_speedup_slower(m_tg, l_tg)} | "
            f"{m_rss:.0f} | {l_rss:.0f} | {min(len(m_rows), len(l_rows))} |"
        )
    return lines


def render_diff_section(base: dict[str, Any], cur: dict[str, Any]) -> list[str]:
    lines = [
        f"## Comparison against baseline (`{base.get('name', 'baseline')}` -> `{cur.get('name', 'current')}`)\n"
    ]
    base_cpu = base.get("cpu", {})
    cur_cpu = cur.get("cpu", {})
    shared_cpu = [k for k in cur_cpu if k in base_cpu and k.startswith("mantle-")]
    if shared_cpu:
        lines.append("### CPU delta\n")
        lines.append("| config | base pp | cur pp | pp delta | base tg | cur tg | tg delta | base RSS MiB | cur RSS MiB | RSS ratio |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |")
        for k in shared_cpu:
            b, c = base_cpu[k], cur_cpu[k]
            pp_d = fmt_speedup_slower(c["pp_tps"], b["pp_tps"])
            tg_d = fmt_speedup_slower(c["tg_tps"], b["tg_tps"])
            rss_r = f"{c['peak_rss_mib'] / b['peak_rss_mib']:.2f}x" if b.get("peak_rss_mib") else "-"
            lines.append(
                f"| {k} | {b['pp_tps']:.2f} | {c['pp_tps']:.2f} | {pp_d} | "
                f"{b['tg_tps']:.2f} | {c['tg_tps']:.2f} | {tg_d} | "
                f"{b['peak_rss_mib']} | {c['peak_rss_mib']} | {rss_r} |"
            )
        lines.append("")

    base_cuda = base.get("cuda", {})
    cur_cuda = cur.get("cuda", {})
    shared_cuda = [k for k in cur_cuda if k in base_cuda and k.startswith("mantle-")]
    if shared_cuda:
        lines.append("### CUDA delta\n")
        lines.append("| config | base pp | cur pp | pp delta | base tg | cur tg | tg delta | base VRAM MiB | cur VRAM MiB | base RSS MiB | cur RSS MiB |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        for k in shared_cuda:
            b, c = base_cuda[k], cur_cuda[k]
            lines.append(
                f"| {k} | {b['pp_tps']:.1f} | {c['pp_tps']:.1f} | {fmt_speedup_slower(c['pp_tps'], b['pp_tps'])} | "
                f"{b['tg_tps']:.1f} | {c['tg_tps']:.1f} | {fmt_speedup_slower(c['tg_tps'], b['tg_tps'])} | "
                f"{b.get('peak_vram_mib', 0)} | {c.get('peak_vram_mib', 0)} | "
                f"{b.get('peak_rss_mib', 0)} | {c.get('peak_rss_mib', 0)} |"
            )
        lines.append("")

    base_q = base.get("quantize", {})
    cur_q = cur.get("quantize", {})
    shared_q = [k for k in cur_q if k in base_q]
    if shared_q:
        lines.append("### Quantize delta\n")
        lines.append("| method | base wall s | cur wall s | speedup | base RSS MiB | cur RSS MiB |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: |")
        for k in shared_q:
            b, c = base_q[k], cur_q[k]
            spd = f"{b['wall_s'] / c['wall_s']:.2f}x faster" if c.get("wall_s") else "-"
            lines.append(
                f"| {k} | {b['wall_s']:.2f} | {c['wall_s']:.2f} | {spd} | "
                f"{b.get('peak_rss_mib', 0)} | {c.get('peak_rss_mib', 0)} |"
            )
        lines.append("")
    return lines


def render_report(
    suite: dict[str, Any],
    run_dir: Path,
    baseline_path: Path | None,
    out_md: Path,
    notes_path: Path | None,
) -> None:
    out_dir = run_dir / "out"
    run_json = out_dir / "run.json"
    meta = json.loads(run_json.read_text()) if run_json.exists() else collect_env(suite)
    params = suite["model"]["params"]
    summary = build_summary_dict(suite, run_dir, meta)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines: list[str] = []
    lines.append(f"# {suite.get('title', suite['name'])}\n")
    lines.append(
        f"Hardware: {meta.get('cpu_model', 'CPU')} ({meta.get('cpus', 16)} threads), "
        f"{meta.get('ram_gib', 0)} GiB RAM, {meta.get('gpu', 'GPU')}."
    )
    dirty_tag = " (dirty)" if meta.get("git_dirty") else ""
    lines.append(
        f"Mantle (Rust): `{meta.get('git_branch', 'main')}@{meta.get('git_sha', 'unknown')}`{dirty_tag}, "
        f"CPU binary `rust/target/release/mantle`, CUDA binary `rust/target/release/mantle-cuda`."
    )
    lines.append(
        f"Model: `{suite['model']['name']}` ({params:,} parameters). "
        f"llama.cpp: commit `{meta.get('llama_commit', 'unknown')}` "
        "(CPU-only build `/work/tmp/llama-cpu/bin/llama-bench` with `-ngl 0`, CUDA build `/work/ai/llama.cpp/build/bin/llama-bench` with `-ngl 999`)."
    )
    lines.append(
        "All Mantle figures come from `mantle benchmark`; llama.cpp figures from `llama-bench`. "
        "Peak RSS from `/usr/bin/time -v`, peak VRAM from 100 ms `nvidia-smi` sampling.\n"
    )

    sec_meta = meta.get("sections", {})
    if sec_meta:
        lines.append("Load averages recorded per section:\n")
        for sname, sinfo in sec_meta.items():
            if "load_start" in sinfo or "load_end" in sinfo:
                lines.append(
                    f"- `{sname}`: start `{sinfo.get('load_start', '-')}` -> end `{sinfo.get('load_end', '-')}`"
                )
        lines.append("")

    # CPU Matrix
    cpu_rows = read_tsv(out_dir / "cpu-matrix.tsv")
    if cpu_rows:
        cpu_agg = agg_rows(cpu_rows, "config", ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_rss_kb"])
        bf16_bytes = cpu_agg.get("mantle-bf16", {}).get("size_bytes", (0,))[0]
        lines.append("## CPU\n")
        lines.append(
            f"Mantle: `{suite['cpu']['warmup']}` warmup + `{suite['cpu']['runs']}` runs per invocation, "
            f"`{suite['cpu']['repeats']}` rotating-order repeats, `{suite['cpu']['steps']}` generated tokens, "
            f"default prompt (~{suite['prompts'].get('default_tokens', 25)} tokens with chat template). "
            f"llama.cpp: `-ngl 0 -t {suite['cpu']['threads']}`, `-p {suite['cpu']['steps']} -n {suite['cpu']['steps']} -r {suite['cpu']['runs']}`.\n"
        )
        lines.append("| container | size MiB | % of bf16 | bpw | load s | prompt tok/s | gen tok/s | peak RSS MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in suite["cpu"]["items"]:
            cfg = item["config"]
            e = cpu_agg.get(cfg)
            if not e:
                continue
            sz = e["size_bytes"][0]
            sz_mib = sz / (1024 * 1024)
            pct = f"{100.0 * sz / bf16_bytes:.1f}%" if bf16_bytes else "-"
            bpw = sz * 8.0 / params
            rss = e["peak_rss_kb"][0] / 1024.0
            load_cell = "-" if item["engine"] == "llama" else fmt_stat(e.get("load_s"), 2, False)
            lines.append(
                f"| {cfg} | {sz_mib:.0f} | {pct} | {bpw:.2f} | {load_cell} | "
                f"{fmt_stat(e.get('pp_tps'), 2)} | {fmt_stat(e.get('tg_tps'), 2)} | {rss:.0f} |"
            )
        lines.append("\nMedian shown (min-max in brackets where spread exceeds 5%).\n")

        lines.append("Ratios (Mantle median vs llama.cpp median):\n")
        lines.append("| pair | prefill | decode | RSS |")
        lines.append("| --- | --- | --- | ---: |")
        for r in suite["cpu"].get("ratios", []):
            a, b = cpu_agg.get(r["a"]), cpu_agg.get(r["b"])
            if not a or not b:
                continue
            pp_r = fmt_speedup_slower(a["pp_tps"][0], b["pp_tps"][0])
            tg_r = fmt_speedup_slower(a["tg_tps"][0], b["tg_tps"][0])
            rss_r = a["peak_rss_kb"][0] / b["peak_rss_kb"][0]
            lines.append(f"| {r['name']} | {pp_r} | {tg_r} | {rss_r:.2f}x |")
        lines.append("")

    # Tightly paired 64-step & matched 96-token runs
    p64_rows = read_tsv(out_dir / "cpu-pairs-64.tsv")
    if p64_rows:
        lines.append("### Tightly paired 64-step CPU runs (default ~25-token prompt vs llama `-p 64`)\n")
        lines.extend(render_pair_table(p64_rows))
        lines.append("")

    p96_rows = read_tsv(out_dir / "cpu-matched-pp96.tsv")
    if p96_rows:
        lines.append("### Matched 96-token prompt CPU runs (`eval.txt` 96-token prefix vs llama `-p 96 -n 96`)\n")
        lines.append(
            "Because `mantle benchmark`'s default prompt tokenizes to 25 tokens (with chat template) while "
            "`llama-bench` measures `-p 96`, this check uses an exact 96-token excerpt of `eval.txt` on Mantle "
            "for an apples-to-apples prefill comparison:\n"
        )
        lines.extend(render_pair_table(p96_rows))
        lines.append("")

    # Parity set slice
    if cpu_rows:
        cpu_agg = agg_rows(cpu_rows, "config", ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_rss_kb"])
        parity_cfgs = [item["config"] for item in suite["cpu"]["items"] if item.get("parity")]
        if parity_cfgs:
            lines.append("## Parity set throughput against llama.cpp (CPU)\n")
            lines.append("| config | size MiB | bpw | load s | prompt tok/s | gen tok/s | peak RSS MiB |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for cfg in parity_cfgs:
                e = cpu_agg.get(cfg)
                if not e:
                    continue
                sz = e["size_bytes"][0]
                load_cell = "-" if cfg.startswith("llama") else fmt_stat(e.get("load_s"), 2, False)
                lines.append(
                    f"| {cfg} | {sz / (1024 * 1024):.0f} | {sz * 8.0 / params:.2f} | "
                    f"{load_cell} | {fmt_stat(e.get('pp_tps'), 2)} | "
                    f"{fmt_stat(e.get('tg_tps'), 2)} | {e['peak_rss_kb'][0] / 1024.0:.0f} |"
                )
            lines.append("")

    # CUDA Matrix
    cuda_rows = read_tsv(out_dir / "cuda-matrix.tsv")
    if cuda_rows:
        cuda_agg = agg_rows(
            cuda_rows, "config", ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"]
        )
        lines.append("## CUDA\n")
        lines.append(
            f"Mantle: `--backend cuda`, `{suite['cuda']['warmup']}` warmup + `{suite['cuda']['runs']}` runs, "
            f"`{suite['cuda']['repeats']}` rotating-order repeats, `{suite['cuda']['steps']}` tokens, default prompt. "
            f"llama.cpp: `-ngl 999 -p {suite['cuda']['steps']} -n {suite['cuda']['steps']} -r {suite['cuda']['runs']}`.\n"
        )
        lines.append("| config | size MiB | load s | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in suite["cuda"]["items"]:
            cfg = item["config"]
            e = cuda_agg.get(cfg)
            if not e:
                continue
            load_cell = "-" if item["engine"] == "llama" else fmt_stat(e.get("load_s"), 2, False)
            lines.append(
                f"| {cfg} | {e['size_bytes'][0] / (1024 * 1024):.0f} | {load_cell} | "
                f"{fmt_stat(e.get('pp_tps'), 1)} | {fmt_stat(e.get('tg_tps'), 1)} | "
                f"{e['peak_vram_mib'][0]:.0f} | {e['peak_rss_kb'][0] / 1024.0:.0f} |"
            )
        lines.append("")

        lines.append("Ratios (Mantle CUDA median vs llama.cpp CUDA median):\n")
        lines.append("| pair | prefill | decode | VRAM | host RSS |")
        lines.append("| --- | --- | --- | ---: | ---: |")
        for r in suite["cuda"].get("ratios", []):
            a, b = cuda_agg.get(r["a"]), cuda_agg.get(r["b"])
            if not a or not b:
                continue
            lines.append(
                f"| {r['name']} | {fmt_speedup_slower(a['pp_tps'][0], b['pp_tps'][0])} | "
                f"{fmt_speedup_slower(a['tg_tps'][0], b['tg_tps'][0])} | "
                f"{a['peak_vram_mib'][0] / b['peak_vram_mib'][0]:.2f}x | "
                f"{a['peak_rss_kb'][0] / b['peak_rss_kb'][0]:.2f}x |"
            )
        lines.append("")

        skipped = sec_meta.get("cuda", {}).get("skipped", {})
        if skipped:
            lines.append("Containers excluded from CUDA table (OOM or unsupported on device):\n")
            for k, reason in skipped.items():
                lines.append(f"- `{k}`: `{reason}`")
            lines.append("")

    cuda_matched = read_tsv(out_dir / "cuda-matched-pp64.tsv")
    if cuda_matched:
        cm_agg = agg_rows(
            cuda_matched, "config", ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"]
        )
        lines.append("### CUDA matched 64-token prompt check\n")
        lines.append("| config | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for item in suite["cuda"].get("matched_64", []):
            e = cm_agg.get(item["config"])
            if not e:
                continue
            lines.append(
                f"| {item['config']} | {fmt_stat(e.get('pp_tps'), 1)} | {fmt_stat(e.get('tg_tps'), 1)} | "
                f"{e['peak_vram_mib'][0]:.0f} | {e['peak_rss_kb'][0] / 1024.0:.0f} |"
            )
        lines.append("")

    cuda_small = read_tsv(out_dir / "cuda-qwen06b.tsv")
    if cuda_small:
        cs_agg = agg_rows(
            cuda_small, "config", ["size_bytes", "load_s", "pp_tps", "tg_tps", "peak_vram_mib", "peak_rss_kb"]
        )
        lines.append("### Small-model CUDA comparison (`Qwen3-0.6B` k4 vs bf16)\n")
        lines.append("| config | size MiB | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for item in suite["cuda"].get("small_model", []):
            e = cs_agg.get(item["config"])
            if not e:
                continue
            lines.append(
                f"| {item['config']} | {e['size_bytes'][0] / (1024 * 1024):.0f} | "
                f"{fmt_stat(e.get('pp_tps'), 1)} | {fmt_stat(e.get('tg_tps'), 1)} | "
                f"{e['peak_vram_mib'][0]:.0f} | {e['peak_rss_kb'][0] / 1024.0:.0f} |"
            )
        lines.append("")

    cuda_mma = read_tsv(out_dir / "cuda-mma.tsv")
    if cuda_mma:
        lines.append("### CUDA batched prefill path (`MANTLE_CUDA_MMA=1` vs `0`, 64-token prompt)\n")
        lines.append("| dtype | MMA | prompt tok/s | gen tok/s | peak VRAM MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        mma_grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for r in cuda_mma:
            mma_grouped.setdefault((r["config"], r["mma"]), []).append(r)
        for (dtype_name, mma_val), grp in mma_grouped.items():
            pp = statistics.median([float(r["pp_tps"]) for r in grp])
            tg = statistics.median([float(r["tg_tps"]) for r in grp])
            vram = statistics.median([float(r["peak_vram_mib"]) for r in grp])
            lines.append(f"| {dtype_name} | {mma_val} | {pp:.1f} | {tg:.1f} | {vram:.0f} |")
        lines.append("")

    # Zero-copy q8 & cache
    cache_json = out_dir / "cache-ab.json"
    if cache_json.exists():
        cdata = json.loads(cache_json.read_text())
        lines.append("## Zero-copy `q8` and the int8 cache\n")
        if cdata.get("mem_report"):
            lines.append("`mem_report` after 8 decode tokens (`/proc/self/smaps_rollup`):\n")
            lines.append("| config | file GB | RSS GB | anonymous (heap) GB | file-backed PSS GB | `can_batch(64)` |")
            lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for r in cdata["mem_report"]:
                lines.append(
                    f"| {r['label']} | {r['file_gb']:.2f} | {r['rss_gb']:.2f} | "
                    f"{r['anon_gb']:.2f} | {r['pss_file_gb']:.2f} | `{r['can_batch_64']}` |"
                )
            lines.append("")
        ab_rows = cdata.get("token_profile_ab", [])
        if ab_rows:
            arm0 = [r for r in ab_rows if r["cache_q8"] == "0"]
            arm1 = [r for r in ab_rows if r["cache_q8"] == "1"]
            if arm0 and arm1:
                lines.append("Alternating `token_profile` decode A/B on `LFM3-1.7B.q8.mcf` (5 pairs, 64 tokens):\n")
                lines.append("| arm | min ms/tok | median ms/tok | min-run tok/s | median tok/s |")
                lines.append("| --- | ---: | ---: | ---: | ---: |")
                lines.append(
                    f"| `MANTLE_CACHE_Q8=0` (default zero-copy) | {min(r['ms_per_tok'] for r in arm0):.3f} | "
                    f"{statistics.median([r['ms_per_tok'] for r in arm0]):.3f} | "
                    f"{max(r['tok_s'] for r in arm0):.2f} | {statistics.median([r['tok_s'] for r in arm0]):.2f} |"
                )
                lines.append(
                    f"| `MANTLE_CACHE_Q8=1` (resident int8 cache) | {min(r['ms_per_tok'] for r in arm1):.3f} | "
                    f"{statistics.median([r['ms_per_tok'] for r in arm1]):.3f} | "
                    f"{max(r['tok_s'] for r in arm1):.2f} | {statistics.median([r['tok_s'] for r in arm1]):.2f} |"
                )
                lines.append("")
        if cdata.get("inspect_quant"):
            k6_lines = [l.strip() for l in cdata["inspect_quant"].splitlines() if "k6" in l or "Total" in l or "quant" in l.lower()]
            if k6_lines:
                lines.append("`mantle inspect --quant` excerpt for `k4m` (showing why `k4m` still allocates the int8 cache):\n")
                lines.append("```")
                lines.extend(k6_lines[:15])
                lines.append("```\n")

    # Quality
    parity_jsonl = out_dir / "compare-parity.jsonl"
    if parity_jsonl.exists():
        crows = [json.loads(l) for l in parity_jsonl.read_text().splitlines() if l.strip()]
        if crows:
            lines.append("## Quality against llama.cpp's own KL\n")
            ref_ppl = crows[0]["ref_ppl"]
            positions = crows[0]["positions"]
            llama_ref = suite["quality"].get("llama_reference", {})
            lines.append(
                f"Rust `mantle compare --max-tokens {suite['quality']['max_tokens']}` over `eval.txt`: "
                f"{positions} positions, reference bf16 PPL **{ref_ppl:.4f}**.\n"
            )
            q8_row = next((r for r in crows if Path(r["model"]).name.endswith(".q8.mcf")), None)
            llama_q8 = next((r for r in llama_ref.get("rows", []) if r["name"] == "Q8_0"), None)
            kl_scale = (q8_row["mean_kl"] / llama_q8["mean_kl"]) if (q8_row and llama_q8 and llama_q8["mean_kl"]) else 1.0
            top1_offset = (llama_q8["top1_pct"] - q8_row["top1_agree"] * 100.0) if (q8_row and llama_q8) else 0.0

            lines.append("| container | bpw | mean KL | median KL | p99 KL | top-1 | model PPL | adj KL (Q8-cal) | adj top-1 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in crows:
                lbl = Path(r["model"]).name.split(".")[-2]
                t1 = r["top1_agree"] * 100.0
                lines.append(
                    f"| mantle {lbl} | {r['bpw']:.2f} | {r['mean_kl']:.5f} | {r['median_kl']:.5f} | "
                    f"{r['p99_kl']:.5f} | {t1:.2f}% | {r['model_ppl']:.4f} | "
                    f"{r['mean_kl'] / kl_scale:.5f} | {t1 + top1_offset:.2f}% |"
                )
            for lr in llama_ref.get("rows", []):
                lines.append(
                    f"| llama {lr['name']} | {lr['bpw']:.2f} | {lr['mean_kl']:.5f} | - | - | "
                    f"{lr['top1_pct']:.1f}% | - | {lr['mean_kl']:.5f} | {lr['top1_pct']:.1f}% |"
                )
            lines.append(
                f"\nCalibration note: mantle `q8` reads `{kl_scale:.2f}x` llama `Q8_0`'s mean KL and "
                f"`{top1_offset:+.2f}` percentage points on top-1 (`ref PPL` {ref_ppl:.4f} vs llama {llama_ref.get('ref_ppl', 0):.4f}).\n"
            )

        rust_jsonl = out_dir / "compare-rust-quant.jsonl"
        diff_json = out_dir / "quant-parity-diff.json"
        rust_quant_error = sec_meta.get("quality", {}).get("rust_quant_error", "")
        rrows = [json.loads(l) for l in rust_jsonl.read_text().splitlines() if l.strip()] if rust_jsonl.exists() else []
        diffs = {d["label"]: d for d in json.loads(diff_json.read_text())} if diff_json.exists() else {}
        if rrows or diffs or rust_quant_error:
            lines.append("### Freshly Rust-quantized containers (`mantle quantize` at current tree)\n")
            if rust_quant_error:
                lines.append(f"Evaluation failed to load freshly quantized container: `{rust_quant_error}`\n")
            if rrows:
                lines.append("| method | bytes | same bytes as Go parity | same sha256 | mean KL | top-1 | model PPL |")
                lines.append("| --- | ---: | --- | --- | ---: | ---: | ---: |")
                for r in rrows:
                    lbl = Path(r["model"]).name.split(".")[-2]
                    d = diffs.get(lbl, {})
                    lines.append(
                        f"| {lbl} | {r['bytes']} | {d.get('same_bytes', '-')} | {d.get('same_sha256', '-')} | "
                        f"{r['mean_kl']:.5f} | {r['top1_agree'] * 100.0:.2f}% | {r['model_ppl']:.4f} |"
                    )
                lines.append("")
            elif diffs:
                lines.append("| method | rust bytes | Go parity bytes | delta bytes | same bytes |")
                lines.append("| --- | ---: | ---: | ---: | --- |")
                for lbl, d in diffs.items():
                    delta = d["rust_bytes"] - d["parity_bytes"]
                    lines.append(
                        f"| {lbl} | {d['rust_bytes']} | {d['parity_bytes']} | {delta:+} | {d['same_bytes']} |"
                    )
                lines.append("")

    # Quantize timing
    q_rows = read_tsv(out_dir / "quantize.tsv")
    if q_rows:
        lines.append("## Quantize timing\n")
        lines.append("| method | wall s | CPU s | CPU % | peak RSS MiB | output MiB |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r in q_rows:
            sz_mib = int(r["size_bytes"]) / (1024 * 1024)
            rss_mib = int(r["peak_rss_kb"]) / 1024.0
            lines.append(
                f"| {r['method']} | {r['wall_s']} | {r['cpu_s']} | {r['cpu_pct']}% | {rss_mib:.0f} | {sz_mib:.0f} |"
            )
        lines.append("")

    retired_log = run_dir / "logs" / "retired-methods.log"
    if retired_log.exists():
        lines.append("## Retired formats (`q4`, `uq5..uq8`)\n")
        lines.append("```")
        lines.extend(retired_log.read_text().strip().splitlines())
        lines.append("```\n")

    if baseline_path:
        base_data = load_baseline(baseline_path)
        lines.extend(render_diff_section(base_data, summary))

    # Automated findings
    findings: list[str] = []
    if cuda_rows:
        cu = summary["cuda"]
        if "mantle-k4" in cu and "mantle-q8" in cu:
            k4c, q8c = cu["mantle-k4"], cu["mantle-q8"]
            findings.append(
                f"- **CUDA 4-bit VRAM & decode ordering:** `k4` peaks at {k4c['peak_vram_mib']} MiB VRAM vs `q8`'s "
                f"{q8c['peak_vram_mib']} MiB, and `k4` decodes at {k4c['tg_tps']:.1f} tok/s vs `q8`'s {q8c['tg_tps']:.1f} tok/s."
            )
        if "mantle-bf16" in cu and "mantle-k4" in cu:
            bfc, k4c = cu["mantle-bf16"], cu["mantle-k4"]
            findings.append(
                f"- **CUDA batched quant prefill vs bf16:** `bf16` prefills at {bfc['pp_tps']:.1f} tok/s vs "
                f"`k4` at {k4c['pp_tps']:.1f} tok/s (while `k4` decodes at {k4c['tg_tps']:.1f} vs `bf16` {bfc['tg_tps']:.1f} tok/s)."
            )
    if cpu_rows:
        cp = summary["cpu"]
        if "mantle-q8" in cp and "llama-Q8_0" in cp:
            q8p, l8p = cp["mantle-q8"], cp["llama-Q8_0"]
            findings.append(
                f"- **CPU `q8` zero-copy footprint:** `mantle-q8` peaks at {q8p['peak_rss_mib']} MiB RSS "
                f"vs `llama-Q8_0` at {l8p['peak_rss_mib']} MiB."
            )
        if "mantle-k4m" in cp and "mantle-k4" in cp:
            k4mp, k4p = cp["mantle-k4m"], cp["mantle-k4"]
            findings.append(
                f"- **Mixed recipe `k6` cache cost:** `mantle-k4m` peaks at {k4mp['peak_rss_mib']} MiB RSS "
                f"(load {k4mp.get('load_s', 0):.2f}s) vs `mantle-k4` at {k4p['peak_rss_mib']} MiB "
                f"(load {k4p.get('load_s', 0):.2f}s)."
            )
    if findings:
        lines.append("## Automated findings\n")
        lines.extend(findings)
        lines.append("")

    if notes_path and notes_path.exists():
        lines.append(notes_path.read_text().strip())
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines).rstrip() + "\n")
    print(f"wrote {out_md}")


def cmd_run(args: argparse.Namespace) -> int:
    suite_path = resolve_path(args.suite)
    suite = json.loads(suite_path.read_text())
    run_dir = resolve_path(args.out)
    (run_dir / "out").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    run_json = run_dir / "out" / "run.json"
    meta = json.loads(run_json.read_text()) if run_json.exists() else collect_env(suite)
    meta.update({k: v for k, v in collect_env(suite).items() if k != "sections"})
    meta["suite_path"] = str(suite_path.relative_to(ROOT)) if suite_path.is_relative_to(ROOT) else str(suite_path)
    meta.setdefault("sections", {})

    if args.sections == "all":
        sections = list(ALL_SECTIONS)
    else:
        sections = [s.strip() for s in args.sections.split(",") if s.strip()]
        for s in sections:
            if s not in ALL_SECTIONS:
                raise ValueError(f"unknown section {s!r}; choose from {', '.join(ALL_SECTIONS)}")

    if any(s in sections for s in ("cpu", "pairs", "cache", "quantize")):
        check_load(args.skip_load_check)

    tmp_quant_dir = Path(tempfile.gettempdir()) / f"mantle-eval-quant-{os.getpid()}"
    ref_cache_dir = Path(tempfile.gettempdir()) / f"mantle-eval-refcache-{os.getpid()}"
    try:
        for sec in sections:
            if sec == "cpu":
                meta["sections"]["cpu"] = run_cpu_section(suite, run_dir, args.repeats)
            elif sec == "pairs":
                meta["sections"]["pairs"] = run_pairs_section(suite, run_dir, args.repeats)
            elif sec == "cuda":
                meta["sections"]["cuda"] = run_cuda_section(suite, run_dir, args.repeats)
            elif sec == "cache":
                meta["sections"]["cache"] = run_cache_section(suite, run_dir)
            elif sec == "quantize":
                meta["sections"]["quantize"] = run_quantize_section(suite, run_dir, tmp_quant_dir)
            elif sec == "quality":
                meta["sections"]["quality"] = run_quality_section(suite, run_dir, tmp_quant_dir, ref_cache_dir)
            run_json.write_text(json.dumps(meta, indent=2) + "\n")
    finally:
        if not args.keep_quant_tmp:
            shutil.rmtree(tmp_quant_dir, ignore_errors=True)
            shutil.rmtree(ref_cache_dir, ignore_errors=True)

    baseline = resolve_path(args.baseline) if args.baseline else None
    notes = run_dir / "NOTES.md"
    render_report(suite, run_dir, baseline, run_dir / "RESULTS.md", notes if notes.exists() else None)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    run_dir = resolve_path(args.run_dir)
    run_json = run_dir / "out" / "run.json"
    suite_path = Path(args.suite) if args.suite else None
    if suite_path is None and run_json.exists():
        meta = json.loads(run_json.read_text())
        if meta.get("suite_path"):
            suite_path = resolve_path(meta["suite_path"])
    if suite_path is None:
        suite_path = ROOT / "scripts" / "eval-suites" / "lfm3-1.7b.json"
    else:
        suite_path = resolve_path(suite_path)
    suite = json.loads(suite_path.read_text())
    baseline = resolve_path(args.baseline) if args.baseline else None
    out_md = resolve_path(args.out) if args.out else (run_dir / "RESULTS.md")
    notes = resolve_path(args.notes) if args.notes else (run_dir / "NOTES.md")
    render_report(suite, run_dir, baseline, out_md, notes if notes.exists() else None)
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    base = load_baseline(resolve_path(args.baseline))
    cur = load_baseline(resolve_path(args.target))
    print("\n".join(render_diff_section(base, cur)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Mantle evaluation suite runner and report generator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run evaluation sections and render RESULTS.md")
    p_run.add_argument("--suite", required=True, help="Path to suite JSON")
    p_run.add_argument("--out", required=True, help="Output run directory")
    p_run.add_argument("--sections", default="all", help="Comma-separated sections or 'all'")
    p_run.add_argument("--repeats", type=int, default=None, help="Override repeat count")
    p_run.add_argument("--baseline", default=None, help="Optional baseline JSON or run dir")
    p_run.add_argument("--skip-load-check", action="store_true", help="Proceed even if loadavg >= 3")
    p_run.add_argument("--keep-quant-tmp", action="store_true", help="Keep temporary quantized .mcf files")
    p_run.set_defaults(func=cmd_run)

    p_ren = sub.add_parser("render", help="Render RESULTS.md from existing run directory")
    p_ren.add_argument("run_dir", help="Run directory containing out/")
    p_ren.add_argument("--suite", default=None, help="Override suite JSON path")
    p_ren.add_argument("--baseline", default=None, help="Optional baseline JSON or run dir")
    p_ren.add_argument("--out", default=None, help="Output markdown path")
    p_ren.add_argument("--notes", default=None, help="Optional NOTES.md to append")
    p_ren.set_defaults(func=cmd_render)

    p_diff = sub.add_parser("diff", help="Print Markdown diff between two baselines or run dirs")
    p_diff.add_argument("baseline", help="Baseline JSON or run directory")
    p_diff.add_argument("target", help="Target JSON or run directory")
    p_diff.set_defaults(func=cmd_diff)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
