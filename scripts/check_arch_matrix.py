#!/usr/bin/env python3
"""Verify that every `*_spec` in model/src/modelspec.rs is listed in
docs/architecture-matrix.md with valid [x]/[ ] capability checkboxes.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELSPEC = ROOT / "model" / "src" / "modelspec.rs"
MATRIX = ROOT / "docs" / "architecture-matrix.md"

EXPECTED_COLS = 7


def parse_modelspec_fns() -> list[str]:
    text = MODELSPEC.read_text(encoding="utf-8")
    return re.findall(r"pub fn ([a-z0-9_]+_spec)\s*\(", text)


def parse_matrix_rows() -> dict[str, list[str]]:
    text = MATRIX.read_text(encoding="utf-8")
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("| `"):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if len(parts) < 1 + EXPECTED_COLS:
            raise ValueError(f"row has too few columns: {line}")
        name = parts[0].strip("`")
        checks = parts[1 : 1 + EXPECTED_COLS]
        for c in checks:
            if c not in ("[x]", "[ ]"):
                raise ValueError(f"invalid checkbox {c!r} in row `{name}`")
        if name in rows:
            raise ValueError(f"duplicate row `{name}` in {MATRIX}")
        rows[name] = checks
    return rows


def main() -> int:
    specs = parse_modelspec_fns()
    rows = parse_matrix_rows()

    missing = [s for s in specs if s not in rows]
    extra = [r for r in rows if r not in specs]

    if missing or extra:
        if missing:
            print(
                f"ERROR: specs in {MODELSPEC.relative_to(ROOT)} missing from {MATRIX.relative_to(ROOT)}: {missing}",
                file=sys.stderr,
            )
        if extra:
            print(
                f"ERROR: rows in {MATRIX.relative_to(ROOT)} not found in {MODELSPEC.relative_to(ROOT)}: {extra}",
                file=sys.stderr,
            )
        return 1

    print(f"arch-matrix: {len(specs)} specs verified in {MATRIX.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
