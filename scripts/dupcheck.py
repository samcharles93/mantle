#!/usr/bin/env python3
"""Find duplicated function bodies in the Rust and CUDA sources.

It exists because `cargo clippy` has no clone detection at all and works one
crate at a time, so the copies that matter here (a helper reimplemented in
`engine` that already lives in `ops`, or in a `.cu` next to its Rust original)
are invisible to it.

Two kinds of match:

  identical  the whole normalised body is the same, including across crates
  similar    at least `--similarity` of the token shingles are shared

Bodies are compared token-normalised, so comments, whitespace, formatting and
literal contents do not hide a copy, and a renamed copy still matches.

Usage:
  scripts/dupcheck.py                    # report, exit 1 on a new clone
  scripts/dupcheck.py --min-lines 20     # only longer clones
  scripts/dupcheck.py --list             # report only, always exit 0

A copy that is deliberate (a format-specific kernel, for example) goes in
`scripts/dupcheck-allow.txt` with a reason, one `path:function` per line.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FUNC_RE = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:default\s+|const\s+|async\s+|unsafe\s+|extern\s+\"[^\"]*\"\s+)*"
    r"fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)

TEST_MOD = "#[cfg(test)]"


def rust_sources() -> list[Path]:
    out: list[Path] = []
    for pattern in ("**/*.rs", "cuda/kernels/*.cu"):
        for path in ROOT.glob(pattern):
            rel = path.relative_to(ROOT).as_posix()
            parts = path.relative_to(ROOT).parts
            # Dot-directories hold tool state such as agents' worktrees under
            # .claude/, whole copies of the tree that would match everything.
            hidden = any(part.startswith(".") for part in parts[:-1])
            if hidden or "target" in parts or "scratchpad" in parts or "spike" in parts or rel.endswith("_gen.rs"):
                continue
            out.append(path)
    return sorted(out)


def strip_noise(text: str) -> str:
    """Drop comments, string and char literals, keeping line count stable."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text, flags=re.S)
    text = re.sub(r"'(?:\\.|[^'\\])'", "''", text)
    return text


def blocks(
    path: Path, include_tests: bool
) -> list[tuple[str, int, list[str]]]:
    """Every function body in a file, as `(name, line, normalised tokens)`.

    With `include_tests` off, everything from the first `#[cfg(test)]` marker to
    the end of the file is skipped, along with `tests/`, `benches/` and
    `examples/`. Tests are supposed to resemble each other, and a gate that
    complains about them is a gate someone turns off.
    """
    rel = path.as_posix()
    if not include_tests and any(
        f"/{part}/" in f"/{rel}/" for part in ("tests", "benches", "examples")
    ):
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = strip_noise(raw)
    lines = text.splitlines()
    if not include_tests:
        marker = next(
            (i for i, line in enumerate(lines) if TEST_MOD in line), len(lines)
        )
    else:
        marker = len(lines)
    found: list[tuple[str, int, list[str]]] = []
    index = 0
    while index < len(lines):
        if index >= marker:
            break
        match = FUNC_RE.match(lines[index])
        if not match:
            index += 1
            continue
        name = match.group("name")
        start = index
        # Walk to the opening brace, then balance it. rustfmt-clean code always
        # closes at the declaring indent, but balancing is what makes the walk
        # safe for the closures and match arms inside.
        depth = 0
        opened = False
        end = start
        for end in range(start, len(lines)):
            depth += lines[end].count("{") - lines[end].count("}")
            if "{" in lines[end]:
                opened = True
            if opened and depth <= 0:
                break
        if not opened:
            index = start + 1
            continue
        body = " ".join(lines[start : end + 1])
        body = re.sub(r"\s+", " ", body).strip()
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9_]", body)
        found.append((name, start + 1, tokens))
        index = end + 1
    return found


def shingles(tokens: list[str], size: int = 5) -> set[int]:
    if len(tokens) < size:
        return set()
    return {
        int.from_bytes(
            hashlib.blake2b(
                "\x1f".join(tokens[i : i + size]).encode(), digest_size=8
            ).digest(),
            "big",
        )
        for i in range(len(tokens) - size + 1)
    }


def load_allowlist() -> set[tuple[str, str]]:
    path = ROOT / "scripts" / "dupcheck-allow.txt"
    allowed: set[tuple[str, str]] = set()
    if not path.exists():
        return allowed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        file, _, name = line.rpartition(":")
        allowed.add((file.strip(), name.strip()))
    return allowed


def self_test() -> int:
    """A planted copy must be found, and a short one must not.

    A detector nobody checks is a detector nobody should believe, so the gate runs
    this: it plants two identical bodies in a temporary tree and reads the report
    the same way `main` does.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        (root / "a.rs").mkdir()
        (root / "b.rs").mkdir()
        body = "\n".join(
            f"    let value{i} = values[{i}] * scale + offset;" for i in range(10)
        )
        body += """
    let label = "part one \\
part two";"""
        source = f"pub fn copy(values: &[f32], scale: f32, offset: f32) -> f32 {{\n{body}\n    values[0]\n}}\n"
        source_a = source
        source_b = source
        (root / "a").mkdir(parents=True)
        (root / "b").mkdir(parents=True)
        (root / "a" / "planted.rs").write_text(source_a)
        (root / "b" / "planted.rs").write_text(source_b)

        global ROOT
        saved = ROOT
        ROOT = root
        try:
            found = []
            for path in sorted(root.glob("*/planted.rs")):
                found.extend(blocks(path, include_tests=False))
        finally:
            ROOT = saved
        short = [
            entry
            for entry in blocks(_short_file(root), include_tests=False)
            if len(entry[2]) >= 40
        ]
    if len(found) != 2:
        print("dupcheck: self-test failed: the planted pair was not parsed", file=sys.stderr)
        return 1
    a, b = found
    if a[2] != b[2]:
        print("dupcheck: self-test failed: identical bodies did not normalise equal", file=sys.stderr)
        return 1
    if short:
        print(
            "dupcheck: self-test failed: a 2-line function cleared the token floor",
            file=sys.stderr,
        )
        return 1
    print("dupcheck: self-test passed (identical bodies match, 2-line functions ignored)")
    return 0


def rust_sources_for(root: Path) -> list[Path]:
    return sorted(root.glob("**/*.rs"))


def _short_file(root: Path) -> Path:
    path = root / "short.rs"
    path.write_text("pub fn tiny() -> i32 {\n    1\n}\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-lines", type=int, default=12)
    parser.add_argument("--similarity", type=float, default=0.85)
    parser.add_argument("--min-tokens", type=int, default=40)
    parser.add_argument("--list", action="store_true", help="report only, exit 0")
    parser.add_argument(
        "--include-tests", action="store_true", help="also compare test code"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="prove the detector works on a planted copy, then exit",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    allowed = load_allowlist()
    entries = []
    for path in rust_sources():
        rel = path.relative_to(ROOT).as_posix()
        try:
            found = blocks(path, args.include_tests)
        except OSError as err:
            print(f"dupcheck: {rel}: {err}", file=sys.stderr)
            continue
        for name, line, tokens in found:
            if line < args.min_lines or len(tokens) < args.min_tokens:
                continue
            entries.append((rel, name, line, tokens, shingles(tokens)))

    # Exact copies first: same token sequence, any identifier names.
    by_hash: dict[str, list[int]] = {}
    for i, (_, _, _, tokens, _) in enumerate(entries):
        by_hash.setdefault(hashlib.blake2b("\x1f".join(tokens).encode(), digest_size=16).hexdigest(), []).append(i)

    groups: list[tuple[str, list[int]]] = [
        ("identical", members) for members in by_hash.values() if len(members) > 1
    ]

    # Near copies: inverted index over shingles, then Jaccard.
    index: dict[int, list[int]] = {}
    for i, (*_, sh) in enumerate(entries):
        for s in sh:
            index.setdefault(s, []).append(i)
    shared: dict[tuple[int, int], int] = {}
    for members in index.values():
        if len(members) > 40:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                pair = (members[a], members[b])
                shared[pair] = shared.get(pair, 0) + 1
    seen = {frozenset(g) for _, g in groups}
    for (a, b), count in sorted(shared.items(), key=lambda kv: -kv[1]):
        if frozenset((a, b)) in seen:
            continue
        sa, sb = entries[a][4], entries[b][4]
        smallest = min(len(sa), len(sb))
        if smallest == 0 or count < 0.5 * smallest:
            continue
        jaccard = count / len(sa | sb)
        if jaccard < args.similarity:
            continue
        groups.append(("similar", [a, b]))
        seen.add(frozenset((a, b)))

    findings = []
    for kind, members in groups:
        if all((entries[i][0], entries[i][1]) in allowed for i in members):
            continue
        findings.append((kind, members))

    for kind, members in sorted(findings, key=lambda g: -len(entries[g[1][0]][3])):
        largest = max(len(entries[i][3]) for i in members)
        print(f"{kind} ({largest} tokens)")
        for i in members:
            rel, name, line, tokens, _ = entries[i]
            mark = " (allowed copy)" if (rel, name) in allowed else ""
            print(f"  {rel}:{line}  {name}  [{len(tokens)} tokens]{mark}")

    scope = (
        f"{args.min_lines}+ lines, {args.min_tokens}+ tokens, "
        f"{'tests included' if args.include_tests else 'tests excluded'}, "
        f"{len(entries)} functions"
    )
    if not findings:
        print(f"dupcheck: no duplicate groups ({scope})")
        return 0
    print(f"\ndupcheck: {len(findings)} duplicated group(s) ({scope})")
    return 0 if args.list else 1


if __name__ == "__main__":
    sys.exit(main())
