#!/usr/bin/env python3
"""Check the Rust crate dependency direction against the table below.

mantle's analogue of the archie repos' `depguard` rules: architecture held by a
check rather than by prose. `rust/MAP.md` documents the direction, and this
script is what makes it a gate, so a new edge fails the build instead of being
noticed in review.

The table is `crate -> (normal dependencies it may have)`. Dev-dependencies are
not policed beyond the workspace members, since a test needing `mantle-testkit`
is not an architectural edge.

Usage:
  scripts/check_layering.py            # exit 1 on a violation
  scripts/check_layering.py --verbose  # print the graph it read
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST = ROOT / "rust"

# Members of the `rust/` workspace. A crate appearing or disappearing is a
# decision, so the check refuses to pass on a set it does not know.
MEMBERS = {
    "mantle-app",
    "mantle-audio",
    "mantle-decoding",
    "mantle-engine",
    "mantle-graph",
    "mantle-kernels",
    "mantle-model",
    "mantle-ops",
    "mantle-testkit",
    "mantle-tokenizer",
    "mcf",
    "tplparser",
}

# Normal dependencies each member may declare. Keep in step with `rust/MAP.md`.
ALLOWED = {
    "mcf": set(),
    "tplparser": set(),
    "mantle-audio": set(),
    "mantle-model": set(),
    "mantle-testkit": set(),
    "mantle-kernels": {"mcf"},
    "mantle-tokenizer": {"mcf"},
    "mantle-graph": {"mcf"},
    "mantle-ops": {"mantle-model"},
    "mantle-decoding": {"mantle-ops"},
    "mantle-engine": {
        "mcf",
        "mantle-audio",
        "mantle-decoding",
        "mantle-kernels",
        "mantle-model",
        "mantle-ops",
        "mantle-tokenizer",
    },
    "mantle-app": {
        "mcf",
        "tplparser",
        "mantle-cuda",
        "mantle-decoding",
        "mantle-engine",
        "mantle-kernels",
        "mantle-tokenizer",
    },
}

# The crate folded away in the 2026-12 consolidation. Anyone re-adding one of
# these as a package or a dependency is undoing that.
FOLDED = {"mantle-gemm", "mantle-attn"}

# The device crate lives outside the workspace on purpose.
CUDA_MEMBERS = {"mantle-engine", "mantle-kernels", "mcf"}


def cargo_metadata(manifest: Path) -> dict:
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--offline", "--format-version", "1"],
        cwd=manifest.parent,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        print(f"layering: cargo metadata failed: {out.stderr.strip()}", file=sys.stderr)
        raise SystemExit(2)
    return json.loads(out.stdout)


def workspace_names(meta: dict) -> set[str]:
    return {p["name"] for p in meta["packages"]}


def normal_deps(package: dict, known: set[str]) -> set[str]:
    return {
        dep["name"]
        for dep in package["dependencies"]
        if dep.get("kind") is None and dep["name"] in known
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    meta = cargo_metadata(RUST / "Cargo.toml")
    known = workspace_names(meta)
    violations: list[str] = []

    if known != MEMBERS:
        missing = sorted(MEMBERS - known)
        unexpected = sorted(known - MEMBERS)
        if missing:
            violations.append(f"workspace members missing: {', '.join(missing)}")
        if unexpected:
            violations.append(
                "workspace member(s) not in the layering table: "
                + ", ".join(unexpected)
                + " (add the crate to MEMBERS and ALLOWED, and to rust/MAP.md)"
            )

    folded = sorted(known & FOLDED)
    if folded:
        violations.append(f"folded crate(s) back in the workspace: {', '.join(folded)}")

    for package in sorted(meta["packages"], key=lambda p: p["name"]):
        name = package["name"]
        deps = normal_deps(package, known | {"mantle-cuda"})
        if args.verbose:
            print(f"{name:18} -> {sorted(deps)}")
        if name not in ALLOWED:
            continue
        extra = deps - ALLOWED[name]
        if extra:
            violations.append(
                f"{name} depends on {', '.join(sorted(extra))}, which the layering "
                f"does not allow (allowed: {', '.join(sorted(ALLOWED[name])) or 'nothing'})"
            )
        for stale in FOLDED & deps:
            violations.append(f"{name} depends on the folded crate {stale}")

    # The workspace manifest must keep the device crate out, and that crate must
    # still be the only thing `mantle-app` reaches it through.
    workspace_manifest = (RUST / "Cargo.toml").read_text(encoding="utf-8")
    if 'exclude = ["cuda"]' not in workspace_manifest:
        violations.append('rust/Cargo.toml must keep `exclude = ["cuda"]`')

    cuda = cargo_metadata(RUST / "cuda" / "Cargo.toml")
    cuda_names = workspace_names(cuda)
    if "mantle-cuda" not in cuda_names:
        violations.append("rust/cuda must still be a `mantle-cuda` package")
    for package in cuda["packages"]:
        if package["name"] != "mantle-cuda":
            continue
        deps = normal_deps(package, cuda_names | known)
        extra = deps - CUDA_MEMBERS
        if extra:
            violations.append(
                f"mantle-cuda depends on {', '.join(sorted(extra))}, outside "
                f"{', '.join(sorted(CUDA_MEMBERS))}"
            )
        if "mantle-cuda" in deps:
            violations.append("mantle-cuda must not depend on itself")

    if violations:
        for violation in violations:
            print(f"layering: {violation}", file=sys.stderr)
        return 1
    print(f"layering: {len(known)} crates, direction holds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
