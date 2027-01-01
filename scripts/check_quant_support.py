#!/usr/bin/env python3
"""Report active MCF quantised formats that are missing backend support.

Inspects the real Rust dtype definitions and backend validators rather than
hardcoding a static table:
  - Active formats: mcf/src/{dtype,nq,tq,tc,aq}.rs
  - Tier 1 vs Tier 2: app/src/quantize.rs (`parse_quant_method` / `parse_table_method`)
  - CPU 2D: kernels/src/gemm/layout.rs (`quant_layout`) + native experts
  - CUDA 2D & routed MoE: cuda/src/device/validate.rs + cuda/src/moe/native.rs
  - Vulkan 2D & stacked MoE: vulkan/src/model/validate.rs
  - Stacked MoE (MCF/CPU/CUDA): mcf/src/quant_payload.rs (`is_stacked_quant_dtype`)

By default this check is advisory: it prints warnings for missing or partial
backend coverage and exits 0 so it never blocks merges. Pass `--strict-tier1`
to exit 1 if any Tier 1 format is missing CPU, CUDA, or Vulkan 2D support.

Usage:
  scripts/check_quant_support.py                # warn on gaps, exit 0
  scripts/check_quant_support.py --verbose      # print full coverage table
  scripts/check_quant_support.py --strict-tier1 # fail if Tier 1 2D has gaps
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NATIVE_EXPERT_FORMATS = {"nvfp4", "mxfp8", "mxfp4"}


@dataclass(frozen=True)
class QuantFormat:
    name: str
    family: str  # "q8", "k6", "k4", "nq", "tq", "tc", "aq", "nvfp4", "mxfp8", "mxfp4"
    tier: str  # "tier1" or "tier2"


def extract_fn_body(text: str, signature: str) -> str:
    """Return the brace-delimited body of the first function matching `signature`."""
    match = re.search(signature, text)
    if not match:
        raise ValueError(f"could not find function matching {signature!r}")
    brace_start = text.find("{", match.end())
    if brace_start == -1:
        raise ValueError(f"no opening brace after {signature!r}")
    depth = 0
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : idx + 1]
    raise ValueError(f"unbalanced braces in {signature!r}")


def discover_active_formats() -> list[tuple[str, str]]:
    """Return `(name, family)` pairs for every active quantised format in `mcf`."""
    formats: list[tuple[str, str]] = []

    dtype_src = (ROOT / "mcf" / "src" / "dtype.rs").read_text(encoding="utf-8")
    for name, hex_code in re.findall(
        r"pub const ([A-Z0-9_]+):\s*Self\s*=\s*Self\(0x([0-9A-Fa-f]+)\);",
        dtype_src,
    ):
        if int(hex_code, 16) >= 0x0020:
            lower = name.lower()
            formats.append((lower, lower))

    nq_src = (ROOT / "mcf" / "src" / "nq.rs").read_text(encoding="utf-8")
    nq_body = extract_fn_body(nq_src, r"pub fn nq_dtype\b")
    for group in re.findall(r"\b(\d+)\s*=>\s*Ok\(", nq_body):
        formats.append((f"nq4-{group}", "nq"))

    tc_src = (ROOT / "mcf" / "src" / "tc.rs").read_text(encoding="utf-8")
    tc_body = extract_fn_body(tc_src, r"pub fn tc_dtype\b")
    for bits, group in re.findall(r"\((\d+),\s*(\d+)\)\s*=>", tc_body):
        formats.append((f"tc{bits}-{group}", "tc"))

    tq_src = (ROOT / "mcf" / "src" / "tq.rs").read_text(encoding="utf-8")
    tq_body = extract_fn_body(tq_src, r"pub fn tq_dtype\b")
    for group in re.findall(r"\b(\d+)\s*=>\s*Ok\(", tq_body):
        formats.append((f"tq-{group}", "tq"))

    aq_src = (ROOT / "mcf" / "src" / "aq.rs").read_text(encoding="utf-8")
    offset_group = re.search(r"pub const AQ4_OFFSET_GROUP:\s*u32\s*=\s*(\d+);", aq_src)
    min_group = re.search(r"pub const AQ4_MIN_GROUP:\s*u32\s*=\s*(\d+);", aq_src)
    if offset_group:
        formats.append((f"aq4-{offset_group.group(1)}", "aq"))
    if min_group:
        formats.append((f"aq4m-{min_group.group(1)}", "aq"))

    return formats


def discover_tier1_families() -> set[str]:
    """Return families accepted by `mantle quantize` (Tier 1 per ADR-036)."""
    src = (ROOT / "app" / "src" / "quantize.rs").read_text(encoding="utf-8")
    parse_body = extract_fn_body(src, r"pub\(crate\) fn parse_quant_method\b")
    table_body = extract_fn_body(src, r"fn parse_table_method\b")

    families: set[str] = set()
    for token in re.findall(r"DType::(Q8|K6|K4|NVFP4|MXFP8|MXFP4)\b", parse_body):
        families.add(token.lower())
    if "nq_dtype(" in table_body:
        families.add("nq")
    if "tq_dtype(" in table_body:
        families.add("tq")
    if "tc_dtype(" in table_body:
        families.add("tc")
    if "aq_dtype(" in table_body:
        families.add("aq")
    return families


def families_in_expr(body: str, prefix: str = "DType") -> set[str]:
    """Parse supported quant families from a Rust validator body."""
    supported: set[str] = set()
    for token in re.findall(rf"{prefix}::(Q8|K6|K4|NVFP4|MXFP8|MXFP4)\b", body):
        supported.add(token.lower())
    for method, family in (
        ("is_nq", "nq"),
        ("is_tq", "tq"),
        ("is_tc", "tc"),
        ("is_aq", "aq"),
    ):
        if f".{method}()" in body:
            supported.add(family)
    return supported


def collect_backend_support() -> dict[str, dict[str, str]]:
    """Inspect backend validator source files and return per-family support maps."""
    layout_src = (ROOT / "kernels" / "src" / "gemm" / "layout.rs").read_text(
        encoding="utf-8"
    )
    layout_body = extract_fn_body(layout_src, r"pub fn quant_layout\b")
    cpu_2d_families = families_in_expr(layout_body, "DType") | NATIVE_EXPERT_FORMATS

    cuda_val_src = (ROOT / "cuda" / "src" / "device" / "validate.rs").read_text(
        encoding="utf-8"
    )
    cuda_req_body = extract_fn_body(cuda_val_src, r"fn require_device_weight\b")
    cuda_2d_families = families_in_expr(cuda_req_body, "ModelDType")

    cuda_native_src = (ROOT / "cuda" / "src" / "moe" / "native.rs").read_text(
        encoding="utf-8"
    )
    cuda_routed_body = extract_fn_body(cuda_native_src, r"fn routed_matvec_inner\b")
    mxfp4_routed_rejected = "MXFP4 is not supported by routed MoE" in cuda_routed_body

    vulkan_val_src = (ROOT / "vulkan" / "src" / "model" / "validate.rs").read_text(
        encoding="utf-8"
    )
    vulkan_2d_body = extract_fn_body(vulkan_val_src, r"pub fn validate_weight_dtype\b")
    vulkan_2d_families = families_in_expr(vulkan_2d_body, "DType")

    vulkan_moe_body = extract_fn_body(vulkan_val_src, r"fn validate_moe\b")
    stacked_quant_match = re.search(
        r"StackedMat::Quant\(_\)\s*=>\s*\{(.*?)\}", vulkan_moe_body, re.S
    )
    vulkan_stacked_families = (
        families_in_expr(stacked_quant_match.group(1), "DType")
        if stacked_quant_match
        else set()
    )

    quant_payload_src = (ROOT / "mcf" / "src" / "quant_payload.rs").read_text(
        encoding="utf-8"
    )
    stacked_body = extract_fn_body(
        quant_payload_src, r"pub fn is_stacked_quant_dtype\b"
    )
    mcf_stacked_families = families_in_expr(stacked_body, "DType")

    all_families = {
        "q8",
        "k6",
        "k4",
        "nq",
        "tc",
        "tq",
        "aq",
        "nvfp4",
        "mxfp8",
        "mxfp4",
    }

    support: dict[str, dict[str, str]] = {}
    for fam in all_families:
        cpu_2d = "yes" if fam in cpu_2d_families else "no"
        if fam in cuda_2d_families:
            cuda_2d = "yes"
        elif fam in ("nvfp4", "mxfp8"):
            cuda_2d = "yes"
        elif fam == "mxfp4":
            cuda_2d = "partial" if mxfp4_routed_rejected else "yes"
        else:
            cuda_2d = "no"

        vulkan_2d = "yes" if fam in vulkan_2d_families else "no"

        cpu_stacked = (
            "yes" if (fam in mcf_stacked_families or fam in NATIVE_EXPERT_FORMATS) else "no"
        )
        if fam in mcf_stacked_families or fam in ("nvfp4", "mxfp8"):
            cuda_stacked = "yes"
        elif fam == "mxfp4":
            cuda_stacked = "partial" if mxfp4_routed_rejected else "yes"
        else:
            cuda_stacked = "no"

        if fam in vulkan_stacked_families and fam in mcf_stacked_families:
            vulkan_stacked = "yes"
        elif fam in vulkan_stacked_families:
            vulkan_stacked = "partial"
        else:
            vulkan_stacked = "no"

        support[fam] = {
            "cpu_2d": cpu_2d,
            "cuda_2d": cuda_2d,
            "vulkan_2d": vulkan_2d,
            "cpu_stacked": cpu_stacked,
            "cuda_stacked": cuda_stacked,
            "vulkan_stacked": vulkan_stacked,
        }
    return support


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Warn on active MCF quantised formats missing backend support."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print the full per-format backend coverage table.",
    )
    parser.add_argument(
        "--strict-tier1",
        action="store_true",
        help="Exit 1 if any Tier 1 format is missing CPU, CUDA, or Vulkan 2D support.",
    )
    args = parser.parse_args()

    tier1_families = discover_tier1_families()
    raw_formats = discover_active_formats()
    formats = [
        QuantFormat(
            name=name,
            family=family,
            tier="tier1" if family in tier1_families else "tier2",
        )
        for name, family in raw_formats
    ]
    support = collect_backend_support()

    if args.verbose:
        print(
            f"{'format':<12} {'tier':<6} {'cpu2d':<7} {'cuda2d':<8} "
            f"{'vk2d':<7} {'cpu_moe':<8} {'cuda_moe':<9} {'vk_moe':<8}"
        )
        for fmt in formats:
            cov = support[fmt.family]
            print(
                f"{fmt.name:<12} {fmt.tier:<6} {cov['cpu_2d']:<7} {cov['cuda_2d']:<8} "
                f"{cov['vulkan_2d']:<7} {cov['cpu_stacked']:<8} "
                f"{cov['cuda_stacked']:<9} {cov['vulkan_stacked']:<8}"
            )

    tier1_2d_gaps: list[str] = []
    warnings: list[str] = []
    for fmt in formats:
        cov = support[fmt.family]
        missing_2d = [
            f"{label}({cov[key]})" if cov[key] == "partial" else label
            for label, key in (
                ("cpu", "cpu_2d"),
                ("cuda", "cuda_2d"),
                ("vulkan", "vulkan_2d"),
            )
            if cov[key] != "yes"
        ]
        missing_stacked = [
            f"{label}({cov[key]})" if cov[key] == "partial" else label
            for label, key in (
                ("cpu", "cpu_stacked"),
                ("cuda", "cuda_stacked"),
                ("vulkan", "vulkan_stacked"),
            )
            if cov[key] != "yes"
        ]
        if fmt.tier == "tier1" and missing_2d:
            tier1_2d_gaps.append(f"{fmt.name}: missing 2D on {', '.join(missing_2d)}")
        parts: list[str] = []
        if missing_2d:
            parts.append(f"2D missing/partial: {', '.join(missing_2d)}")
        if missing_stacked:
            parts.append(f"stacked MoE missing/partial: {', '.join(missing_stacked)}")
        if parts:
            warnings.append(f"  WARNING [{fmt.tier}] {fmt.name}: {'; '.join(parts)}")

    tier1_count = sum(1 for fmt in formats if fmt.tier == "tier1")
    tier2_count = len(formats) - tier1_count
    print(
        f"quant-support: {len(formats)} active formats "
        f"({tier1_count} tier1, {tier2_count} tier2); "
        f"{len(tier1_2d_gaps)} tier1 2D gap(s), {len(warnings)} format(s) with gaps"
    )
    for line in warnings:
        print(line)

    if args.strict_tier1 and tier1_2d_gaps:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
