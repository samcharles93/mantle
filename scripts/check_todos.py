#!/usr/bin/env python3
"""Reject TODO/FIXME/HACK/BUG markers in source.

The repo rule is that tracked work lives in the issue tracker, not in a comment,
so this is mantle's `godox`. Prose files are exempt (a spec may quote one), and
`shortcut:` comments are exempt because they record a deliberate limit with the
condition that ends it, which is the opposite of a placeholder.

A marker that has to stay goes in `scripts/todo-allow.txt` as `path:line`, with
the reason above it.

Usage:
  scripts/check_todos.py          # exit 1 on an unlisted marker
  scripts/check_todos.py --list   # report only, exit 0
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# A marker only counts at the start of a comment: a usage line such as
# `-run XXX`, a docstring or this file's own pattern is not a placeholder.
MARKER = re.compile(r"(?://|#|/\*|\*|<!--)[!<\-\s]*(TODO|FIXME|HACK|XXX)\b")
SKIP_DIRS = {
    ".git",
    ".crew",
    "target",
    "node_modules",
    "scratchpad",
    "spike",
    "work",
    "traces",
    "bin",
    "dist",
}
SUFFIXES = {".go", ".rs", ".py", ".sh", ".cu", ".toml", ".yaml", ".yml", ".sql"}
ALLOW = ROOT / "scripts" / "todo-allow.txt"


def allowed() -> set[str]:
    out: set[str] = set()
    if not ALLOW.exists():
        return out
    for line in ALLOW.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="report only, exit 0")
    args = parser.parse_args()

    allow = allowed()
    hits: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if not path.is_file() or path.suffix not in SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if "shortcut:" in line or not MARKER.search(line):
                continue
            key = f"{rel.as_posix()}:{number}"
            if key in allow:
                continue
            hits.append(f"{key}: {line.strip()}")

    for hit in hits:
        print(f"todo: {hit}", file=sys.stderr)
    if hits:
        return 0 if args.list else 1
    print("todos: no unlisted TODO/FIXME/HACK markers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
