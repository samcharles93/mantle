#!/usr/bin/env python3
"""Find duplicated function bodies across Rust, CUDA, and Vulkan shader sources.

It exists because `cargo clippy` has no clone detection and works one crate at
a time, so duplicated helpers across crates, CUDA kernels/headers, or Vulkan
compute shaders go unnoticed.

Three kinds of match:

  identical            the exact body token sequence matches (ignoring signature,
                       comments, whitespace, and string/char literal contents)
  identical (renamed)  exact match after canonical alpha-renaming of local
                       identifiers ($0, $1, ...) while preserving keywords,
                       types, callees, paths, and field/method names
  similar              exact token-shingle Jaccard similarity >= `--similarity`
                       via lossless prefix filtering (zero frequency-cap drops)

Usage:
  scripts/dupcheck.py                     # report, exit 1 on an unallowed clone
  scripts/dupcheck.py --min-lines 20      # only longer clones
  scripts/dupcheck.py --list              # report only, always exit 0
  scripts/dupcheck.py --lang rust,cuda    # restrict scanned languages
  scripts/dupcheck.py --self-test         # run end-to-end detector self-tests

A copy that is deliberate (a format-specific kernel, for example) goes in
`scripts/dupcheck-allow.txt` with a reason, one `path:function` per line.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = frozenset({"target", "scratchpad", "spike", "node_modules"})
TEST_DIRS = frozenset({"tests", "benches", "examples"})
ALL_LANGS = ("rust", "cuda", "glsl")

# --- Lexical strippers (single-pass, line-number preserving) -----------------

_RUST_LEX_SIMPLE = re.compile(
    r"//[^\n]*"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'"
)

_RUST_LEX_RAW = re.compile(
    r"//[^\n]*"
    r'|\br(?P<hashes>#*)"[\s\S]*?"(?P=hashes)'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'"
)

_RUST_LEX_NESTED = re.compile(
    r"(?P<lcom>//[^\n]*)"
    r"|(?P<bcom>/\*)"
    r'|(?P<rstr>\br(?P<hashes>#*)"[\s\S]*?"(?P=hashes))'
    r'|(?P<str>"(?:\\[\s\S]|[^"\\])*")'
    r"|(?P<chr>'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])')"
)

_CLIKE_LEX_SIMPLE = re.compile(
    r"//(?:\\\n|[^\n])*"
    r"|/\*[\s\S]*?\*/"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\\n])*'"
)

_CLIKE_LEX_RAW = re.compile(
    r"//(?:\\\n|[^\n])*"
    r"|/\*[\s\S]*?\*/"
    r'|\bR"(?P<delim>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delim)"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\\n])*'"
)

_PP_RE = re.compile(r"^[ \t]*#(?:\\\n|[^\n])*", re.M)


def _repl_rust(m: re.Match[str]) -> str:
    s = m.group(0)
    c = s[0]
    if c == "/":
        return ""
    if c == "'":
        return "''"
    nl = s.count("\n")
    return '""' + ("\n" * nl if nl else "")


def strip_rust(text: str) -> str:
    """Drop Rust comments, string and char literal contents, keeping line numbers."""
    if "/*" not in text:
        rx = _RUST_LEX_RAW if ('r"' in text or "r#" in text) else _RUST_LEX_SIMPLE
        return rx.sub(_repl_rust, text)

    # Rust allows nested /* /* ... */ */ block comments; scan with explicit depth.
    out: list[str] = []
    pos = 0
    n = len(text)
    search = _RUST_LEX_NESTED.search
    while pos < n:
        m = search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        s, e = m.span()
        if s > pos:
            out.append(text[pos:s])
        kind = m.lastgroup
        if kind == "lcom":
            pos = e
        elif kind == "bcom":
            depth = 1
            i = e
            nl = 0
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        nl += 1
                    i += 1
            if nl:
                out.append("\n" * nl)
            pos = i
        elif kind in ("rstr", "str"):
            nl = text.count("\n", s, e)
            out.append('""' + ("\n" * nl if nl else ""))
            pos = e
        else:
            out.append("''")
            pos = e
    return "".join(out)


def _repl_clike(m: re.Match[str]) -> str:
    s = m.group(0)
    c = s[0]
    nl = s.count("\n")
    if c == "/":
        return "\n" * nl
    if c == "'":
        return "''"
    return '""' + ("\n" * nl if nl else "")


def strip_clike(text: str) -> str:
    """Drop C++/CUDA/GLSL comments, literals, and preprocessor lines, keeping line numbers."""
    rx = _CLIKE_LEX_RAW if 'R"' in text else _CLIKE_LEX_SIMPLE
    cleaned = rx.sub(_repl_clike, text)
    return _PP_RE.sub(lambda m: "\n" * m.group(0).count("\n"), cleaned)


# --- Tokenisation & selective canonical alpha-renaming -----------------------

_RUST_TOK_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?[A-Za-z0-9_]*"
    r'|""|\'\'|::|->|=>|<<=|>>=|<<|>>|==|!=|<=|>=|&&|\|\|'
    r"|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\.\.=|\.\."
    r"|[^\sA-Za-z0-9_]"
)

_CLIKE_TOK_LINE_RE = re.compile(
    r"\n"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?[A-Za-z0-9_]*"
    r'|""|\'\'|<<<|>>>|::|->|<<=|>>=|<<|>>|==|!=|<=|>=|&&|\|\|'
    r"|\+=|-=|\*=|/=|%=|&=|\|=|\^="
    r"|[^\sA-Za-z0-9_]"
)

_RUST_KEYWORDS = frozenset(
    {
        "as", "async", "await", "break", "const", "continue", "crate", "dyn",
        "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
        "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
        "self", "Self", "static", "struct", "super", "trait", "true", "type",
        "unsafe", "use", "where", "while", "yield",
        "bool", "char", "str", "f32", "f64", "i8", "i16", "i32", "i64", "i128",
        "isize", "u8", "u16", "u32", "u64", "u128", "usize",
    }
)

_CUDA_KEYWORDS = frozenset(
    {
        "alignas", "alignof", "auto", "bool", "break", "case", "catch", "char",
        "class", "const", "constexpr", "continue", "default", "delete", "do",
        "double", "else", "enum", "explicit", "extern", "false", "float", "for",
        "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
        "new", "noexcept", "nullptr", "operator", "private", "protected",
        "public", "register", "return", "short", "signed", "sizeof", "static",
        "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
        "struct", "switch", "template", "this", "throw", "true", "try",
        "typedef", "typename", "union", "unsigned", "using", "virtual", "void",
        "volatile", "while",
        "__global__", "__device__", "__host__", "__shared__", "__constant__",
        "__forceinline__", "__noinline__", "__restrict__", "__syncthreads",
        "__syncwarp", "threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize",
        "dim3", "cudaStream_t", "int8_t", "int16_t", "int32_t", "int64_t",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t", "size_t", "ptrdiff_t",
        "half", "half2", "float2", "float4", "int2", "int4", "uint2", "uint4",
        "__nv_bfloat16", "__nv_bfloat162",
    }
)

_GLSL_KEYWORDS = frozenset(
    {
        "bool", "break", "case", "const", "continue", "default", "discard", "do",
        "double", "else", "false", "float", "for", "if", "int", "return",
        "struct", "switch", "true", "uint", "void", "while",
        "in", "out", "inout", "uniform", "buffer", "readonly", "writeonly",
        "coherent", "restrict", "flat", "layout", "shared", "highp", "mediump",
        "lowp", "precision", "invariant", "precise",
        "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3",
        "uvec4", "bvec2", "bvec3", "bvec4", "mat2", "mat3", "mat4",
        "float16_t", "f16vec2", "f16vec4", "int8_t", "uint8_t", "int16_t",
        "uint16_t", "int64_t", "uint64_t",
        "barrier", "memoryBarrierShared", "groupMemoryBarrier",
        "gl_WorkGroupID", "gl_LocalInvocationID", "gl_GlobalInvocationID",
        "gl_LocalInvocationIndex", "gl_NumWorkGroups",
        "gl_SubgroupInvocationID", "gl_SubgroupID", "gl_NumSubgroups",
        "gl_SubgroupSize",
    }
)

_LANG_KEYWORDS = {
    "rust": _RUST_KEYWORDS,
    "cuda": _CUDA_KEYWORDS,
    "glsl": _GLSL_KEYWORDS,
}


def alpha_normalise(tokens: list[str], lang: str) -> tuple[str, ...]:
    """Canonical alpha-renaming ($0, $1, ...) of local/value identifiers.

    Keeps language keywords, UpperCase types/constants, callees (including
    CUDA `kernel<<<...>>>` launches and C++ template calls), path segments,
    field/method accesses, and Rust struct-literal field labels intact so
    distinct calls/fields never collapse into false positives.
    """
    kw = _LANG_KEYWORDS[lang]
    is_rust = lang == "rust"
    mapping: dict[str, str] = {}
    map_get = mapping.get
    out: list[str] = []
    out_append = out.append
    n = len(tokens)
    last = n - 1
    for i, t in enumerate(tokens):
        c0 = t[0]
        if ("a" <= c0 <= "z" or c0 == "_") and t != "_" and t not in kw:
            prev = tokens[i - 1] if i > 0 else ""
            if prev in (".", "->", "::"):
                out_append(t)
                continue
            nxt = tokens[i + 1] if i < last else ""
            if nxt in ("(", "::", "<<<"):
                out_append(t)
                continue
            if is_rust:
                if nxt == "!" or (nxt == ":" and prev in ("{", ",")):
                    out_append(t)
                    continue
            elif nxt == "<" and _looks_like_template_call(tokens, i + 1):
                out_append(t)
                continue
            v = map_get(t)
            if v is None:
                v = f"${len(mapping)}"
                mapping[t] = v
            out_append(v)
        else:
            out_append(t)
    return tuple(out)


def _looks_like_template_call(tokens: list[str], lt_idx: int) -> bool:
    """Return True if `<...>` starting at `lt_idx` ends with `>(` or `><<<`."""
    depth = 0
    limit = min(len(tokens), lt_idx + 24)
    for j in range(lt_idx, limit):
        tok = tokens[j]
        if tok == "<":
            depth += 1
        elif tok == ">":
            depth -= 1
            if depth == 0:
                return j + 1 < len(tokens) and tokens[j + 1] in ("(", "<<<")
        elif tok in (";", "{", "}", "&&", "||", "==", "!="):
            return False
    return False


# --- Function extraction -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class FuncEntry:
    path: str
    name: str
    line: int
    line_count: int
    lang: str
    raw_tokens: tuple[str, ...]
    norm_tokens: tuple[str, ...]


_RUST_FUNC_RE = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:default\s+|const\s+|async\s+|unsafe\s+|extern\s+(?:\"[^\"]*\"\s+)?)*"
    r"fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)

_RUST_TEST_ATTR_RE = re.compile(
    r"#\[\s*(?:cfg\s*\(\s*(?:test|all\s*\([^)]*\btest\b[^)]*\))\s*\)|test)\s*\]"
)

_RUST_MACRO_RULES_RE = re.compile(r"^[ \t]*macro_rules!\s+[A-Za-z_][A-Za-z0-9_]*")


def _skip_rust_item(lines: list[str], start: int) -> int:
    """Skip a single Rust item (plus leading attributes) starting at `start`."""
    n = len(lines)
    j = start
    while j < n:
        stripped = lines[j].strip()
        if not stripped or stripped.startswith("#["):
            j += 1
            continue
        break
    depth = 0
    opened = False
    while j < n:
        line = lines[j]
        if not opened:
            semi = line.find(";")
            brace = line.find("{")
            if semi != -1 and (brace == -1 or semi < brace):
                return j + 1
        if "{" in line:
            opened = True
        depth += line.count("{") - line.count("}")
        j += 1
        if opened and depth <= 0:
            return j
    return n


def extract_rust(
    path: Path,
    rel: str,
    *,
    include_tests: bool,
    alpha_rename: bool,
    min_lines: int = 1,
    min_tokens: int = 1,
) -> list[FuncEntry]:
    """Extract every Rust function body in `path` meeting the size floor."""
    if not include_tests and any(part in TEST_DIRS for part in Path(rel).parts[:-1]):
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = strip_rust(raw).splitlines()
    found: list[FuncEntry] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not include_tests and "test" in line and _RUST_TEST_ATTR_RE.search(line):
            i = _skip_rust_item(lines, i + 1)
            continue
        if "macro_rules!" in line and _RUST_MACRO_RULES_RE.match(line):
            i = _skip_rust_item(lines, i)
            continue
        if "fn " not in line:
            i += 1
            continue
        match = _RUST_FUNC_RE.match(line)
        if not match:
            i += 1
            continue
        name = match.group("name")
        start = i
        depth = 0
        opened = False
        bodyless = False
        end = start
        for end in range(start, n):
            cur = lines[end]
            if not opened:
                semi = cur.find(";")
                brace = cur.find("{")
                if semi != -1 and (brace == -1 or semi < brace):
                    bodyless = True
                    break
            if "{" in cur:
                opened = True
            depth += cur.count("{") - cur.count("}")
            if opened and depth <= 0:
                break
        if not opened or bodyless or depth != 0:
            i = end + 1
            continue
        line_count = end - start + 1
        if line_count < min_lines:
            i = end + 1
            continue
        chunk = "\n".join(lines[start : end + 1])
        brace_pos = chunk.find("{")
        raw_list = _RUST_TOK_RE.findall(chunk[brace_pos:])
        if len(raw_list) < min_tokens:
            i = end + 1
            continue
        raw_toks = tuple(raw_list)
        norm_toks = alpha_normalise(raw_list, "rust") if alpha_rename else raw_toks
        found.append(
            FuncEntry(
                path=rel,
                name=name,
                line=start + 1,
                line_count=line_count,
                lang="rust",
                raw_tokens=raw_toks,
                norm_tokens=norm_toks,
            )
        )
        i = end + 1
    return found


_CLIKE_NON_FN = frozenset(
    {
        "if", "for", "while", "switch", "catch", "else", "do", "try", "return",
        "sizeof", "alignof", "decltype", "static_assert", "__launch_bounds__",
        "__attribute__", "layout", "namespace", "extern", "struct", "class",
        "union", "enum", "typedef", "using", "template", "operator",
    }
)

_CLIKE_TRAILING_KW = frozenset(
    {"const", "volatile", "noexcept", "override", "final", "->"}
)


def extract_clike(
    path: Path,
    rel: str,
    lang: str,
    *,
    alpha_rename: bool,
    min_lines: int = 1,
    min_tokens: int = 1,
) -> list[FuncEntry]:
    """Extract every C++/CUDA or GLSL function definition body in `path`."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_clike(raw)
    toks: list[tuple[str, int]] = []
    line_no = 1
    for m in _CLIKE_TOK_LINE_RE.finditer(cleaned):
        t = m.group(0)
        if t == "\n":
            line_no += 1
        else:
            toks.append((t, line_no))

    found: list[FuncEntry] = []
    i = 0
    n = len(toks)
    while i < n:
        t, ln = toks[i]

        # Descend into `namespace ... {` and `extern "C" {`.
        if t == "namespace":
            i += 1
            while i < n and toks[i][0] not in ("{", ";"):
                i += 1
            i += 1
            continue
        if t == "extern" and i + 1 < n and toks[i + 1][0] == '""':
            i += 2
            if i < n and toks[i][0] == "{":
                i += 1
            continue

        # Skip enum blocks entirely (cannot contain functions).
        if t == "enum":
            while i < n and toks[i][0] not in ("{", ";"):
                i += 1
            if i < n and toks[i][0] == "{":
                d = 0
                while i < n:
                    if toks[i][0] == "{":
                        d += 1
                    elif toks[i][0] == "}":
                        d -= 1
                        if d <= 0:
                            i += 1
                            break
                    i += 1
            else:
                i += 1
            continue

        # Skip GLSL `layout(...) ... { ... };` interface blocks.
        if t == "layout" and i + 1 < n and toks[i + 1][0] == "(":
            i = _skip_parens(toks, i + 1)
            continue

        # Look for `<ident> ( ... ) [qualifiers] { ... }`.
        if (
            (t[0].isalpha() or t[0] == "_")
            and t not in _CLIKE_NON_FN
            and i + 1 < n
            and toks[i + 1][0] == "("
        ):
            prev = toks[i - 1][0] if i > 0 else ""
            if prev in (".", "->", "=", ",", "(", "return", "case"):
                i += 1
                continue
            j = _skip_parens(toks, i + 1)
            if j <= i + 1:
                i += 1
                continue
            k = j
            while k < n and toks[k][0] not in ("{", ";"):
                tk = toks[k][0]
                if tk in _CLIKE_TRAILING_KW:
                    k += 1
                    if k < n and toks[k][0] == "(":
                        k = _skip_parens(toks, k)
                    continue
                if tk == "[" and k + 1 < n and toks[k + 1][0] == "[":
                    while k < n and not (
                        toks[k][0] == "]" and k + 1 < n and toks[k + 1][0] == "]"
                    ):
                        k += 1
                    k += 2
                    continue
                break
            if k < n and toks[k][0] == "{":
                body_start = k
                d = 0
                while k < n:
                    if toks[k][0] == "{":
                        d += 1
                    elif toks[k][0] == "}":
                        d -= 1
                        if d == 0:
                            break
                    k += 1
                if d == 0:
                    line_count = toks[k][1] - ln + 1
                    tok_count = k - body_start + 1
                    if line_count >= min_lines and tok_count >= min_tokens:
                        raw_list = [toks[x][0] for x in range(body_start, k + 1)]
                        raw_toks = tuple(raw_list)
                        norm_toks = (
                            alpha_normalise(raw_list, lang)
                            if alpha_rename
                            else raw_toks
                        )
                        found.append(
                            FuncEntry(
                                path=rel,
                                name=t,
                                line=ln,
                                line_count=line_count,
                                lang=lang,
                                raw_tokens=raw_toks,
                                norm_tokens=norm_toks,
                            )
                        )
                    i = k + 1
                    continue
            i = j
            continue
        i += 1
    return found


def _skip_parens(toks: list[tuple[str, int]], open_idx: int) -> int:
    """Return index immediately after the matching `)` for `toks[open_idx]`."""
    n = len(toks)
    depth = 0
    j = open_idx
    while j < n:
        if toks[j][0] == "(":
            depth += 1
        elif toks[j][0] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return open_idx


# --- Source discovery --------------------------------------------------------


def discover_sources(
    root: Path, langs: set[str]
) -> list[tuple[Path, str, str]]:
    """Pruned walk returning sorted `(abs_path, rel_posix, lang)` tuples."""
    out: list[tuple[Path, str, str]] = []
    want_rust = "rust" in langs
    want_cuda = "cuda" in langs
    want_glsl = "glsl" in langs
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS
        )
        dp = Path(dirpath)
        rel_dir = "" if dp == root else dp.relative_to(root).as_posix()
        in_cuda_kernels = rel_dir == "cuda/kernels" or rel_dir.startswith("cuda/kernels/")
        for fn in sorted(filenames):
            if want_rust and fn.endswith(".rs") and not fn.endswith("_gen.rs"):
                rel = f"{rel_dir}/{fn}" if rel_dir else fn
                out.append((dp / fn, rel, "rust"))
            elif want_cuda and (
                fn.endswith((".cu", ".cuh")) or (in_cuda_kernels and fn.endswith(".h"))
            ):
                rel = f"{rel_dir}/{fn}" if rel_dir else fn
                out.append((dp / fn, rel, "cuda"))
            elif want_glsl and fn.endswith((".comp", ".glsl")):
                rel = f"{rel_dir}/{fn}" if rel_dir else fn
                out.append((dp / fn, rel, "glsl"))
    return out


def _scan_batch(
    task: tuple[list[tuple[Path, str, str]], int, int, bool, bool],
) -> tuple[list[FuncEntry], list[str]]:
    """Worker entry point for parallel file scanning."""
    batch, min_lines, min_tokens, include_tests, alpha_rename = task
    entries: list[FuncEntry] = []
    errors: list[str] = []
    for path, rel, lang in batch:
        try:
            if lang == "rust":
                entries.extend(
                    extract_rust(
                        path,
                        rel,
                        include_tests=include_tests,
                        alpha_rename=alpha_rename,
                        min_lines=min_lines,
                        min_tokens=min_tokens,
                    )
                )
            else:
                entries.extend(
                    extract_clike(
                        path,
                        rel,
                        lang,
                        alpha_rename=alpha_rename,
                        min_lines=min_lines,
                        min_tokens=min_tokens,
                    )
                )
        except OSError as err:
            errors.append(f"dupcheck: {rel}: {err}")
    return entries, errors


def scan_tree(
    root: Path,
    *,
    langs: set[str],
    min_lines: int,
    min_tokens: int,
    include_tests: bool,
    alpha_rename: bool,
    jobs: int = 0,
) -> list[FuncEntry]:
    """Parse all eligible source files under `root` and filter by size floor."""
    sources = discover_sources(root, langs)
    workers = jobs if jobs > 0 else min(os.cpu_count() or 1, 8)
    if os.name != "posix" or len(sources) < 64 or workers <= 1:
        entries, errors = _scan_batch(
            (sources, min_lines, min_tokens, include_tests, alpha_rename)
        )
        for msg in errors:
            print(msg, file=sys.stderr)
        return entries

    # Round-robin sharding spreads large files evenly across workers while
    # sorting the merged output keeps results 100% deterministic.
    chunks = [sources[i::workers] for i in range(workers)]
    tasks = [
        (chunk, min_lines, min_tokens, include_tests, alpha_rename)
        for chunk in chunks
        if chunk
    ]
    entries = []
    errors = []
    try:
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            for part_entries, part_errors in pool.map(_scan_batch, tasks):
                entries.extend(part_entries)
                errors.extend(part_errors)
    except OSError:
        entries, errors = _scan_batch(
            (sources, min_lines, min_tokens, include_tests, alpha_rename)
        )
    for msg in errors:
        print(msg, file=sys.stderr)
    entries.sort(key=lambda e: (e.path, e.line, e.name))
    return entries


# --- Exact & prefix-filtered Jaccard matching --------------------------------


@dataclass(frozen=True, slots=True)
class DupGroup:
    kind: str
    members: tuple[int, ...]
    min_sim: float
    max_sim: float


def find_duplicates(
    entries: list[FuncEntry],
    *,
    similarity: float,
    shingle_size: int = 5,
) -> list[DupGroup]:
    """Find identical and near-identical function bodies with zero false negatives."""
    if len(entries) < 2:
        return []

    # Intern tokens to dense integer IDs for fast deterministic hashing/shingling.
    tok_ids: defaultdict[str, int] = defaultdict(itertools.count().__next__)
    intern = tok_ids.__getitem__
    norm_seqs: list[tuple[int, ...]] = [
        tuple(map(intern, entry.norm_tokens)) for entry in entries
    ]

    # Pass 1: exact matches on normalised token sequences.
    classes: dict[tuple[int, ...], list[int]] = {}
    for idx, seq in enumerate(norm_seqs):
        classes.setdefault(seq, []).append(idx)

    groups: list[DupGroup] = []
    class_list: list[list[int]] = list(classes.values())
    for members in class_list:
        if len(members) > 1:
            raw_distinct = len({entries[i].raw_tokens for i in members})
            kind = "identical" if raw_distinct == 1 else "identical (renamed)"
            groups.append(
                DupGroup(kind=kind, members=tuple(members), min_sim=1.0, max_sim=1.0)
            )

    if len(class_list) < 2 or similarity > 1.0:
        return groups

    # Pass 2: exact all-pairs Jaccard over one representative per equivalence class
    # using lossless prefix filtering (Bayardo et al., AllPairs).
    raw_shingles: list[set[tuple[int, ...]]] = []
    df: Counter[tuple[int, ...]] = Counter()
    for members in class_list:
        seq = norm_seqs[members[0]]
        if len(seq) < shingle_size:
            raw_shingles.append(set())
            continue
        if shingle_size == 5:
            sh = set(zip(seq, seq[1:], seq[2:], seq[3:], seq[4:]))
        else:
            sh = {seq[k : k + shingle_size] for k in range(len(seq) - shingle_size + 1)}
        raw_shingles.append(sh)
        df.update(sh)

    # Shingles with df == 1 appear in only one class so they can never be shared.
    # For a class of size m, any match with Jaccard >= t requires at least
    # ceil(t * m) shared shingles, so at most max_miss = m - ceil(t * m)
    # unshared shingles. If a class already has > max_miss unique (df == 1)
    # shingles, it cannot reach Jaccard >= t with any other class. Otherwise,
    # those unique shingles occupy the start of the rarest-first prefix, so we
    # only remap and index the remaining `prefix_len - u` rarest df >= 2 shingles.
    ordered_shared = sorted((count, sh) for sh, count in df.items() if count >= 2)
    shingle_to_id = {sh: sid for sid, (_, sh) in enumerate(ordered_shared)}
    sid_get = shingle_to_id.get

    rep_total_len: list[int] = [len(sh) for sh in raw_shingles]
    rep_shared: list[set[int] | None] = [None] * len(class_list)
    inv: dict[int, list[int]] = {}

    for ci, sh in enumerate(raw_shingles):
        m = len(sh)
        if m == 0:
            continue
        prefix_len = m - math.ceil(similarity * m) + 1
        shared_ids = {sid for s in sh if (sid := sid_get(s)) is not None}
        unique_count = m - len(shared_ids)
        need = prefix_len - unique_count
        if need <= 0:
            continue
        rep_shared[ci] = shared_ids
        for sid in heapq.nsmallest(need, shared_ids):
            inv.setdefault(sid, []).append(ci)

    candidates: set[tuple[int, int]] = set()
    for postings in inv.values():
        lp = len(postings)
        if lp < 2:
            continue
        for a in range(lp):
            ca = postings[a]
            la = rep_total_len[ca]
            for b in range(a + 1, lp):
                cb = postings[b]
                lb = rep_total_len[cb]
                if (la < similarity * lb) if la < lb else (lb < similarity * la):
                    continue
                pair = (ca, cb) if ca < cb else (cb, ca)
                candidates.add(pair)

    edges: list[tuple[int, int, float]] = []
    for ca, cb in sorted(candidates):
        sa = rep_shared[ca]
        sb = rep_shared[cb]
        assert sa is not None and sb is not None
        inter = len(sa & sb)
        jacc = inter / (rep_total_len[ca] + rep_total_len[cb] - inter)
        if jacc >= similarity:
            edges.append((ca, cb, jacc))

    if not edges:
        return groups

    # Cluster similar equivalence classes into connected components so a 4-way
    # family reports as one group instead of 6 redundant pairs.
    parent: dict[int, int] = {}

    def find_root(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for ca, cb, _ in edges:
        ra, rb = find_root(ca), find_root(cb)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    comp_classes: dict[int, set[int]] = {}
    comp_sims: dict[int, list[float]] = {}
    for ca, cb, jacc in edges:
        r = find_root(ca)
        comp_classes.setdefault(r, set()).update((ca, cb))
        comp_sims.setdefault(r, []).append(jacc)

    for r in sorted(comp_classes):
        members_expanded = sorted(
            idx for ci in comp_classes[r] for idx in class_list[ci]
        )
        sims = comp_sims[r]
        groups.append(
            DupGroup(
                kind="similar",
                members=tuple(members_expanded),
                min_sim=min(sims),
                max_sim=max(sims),
            )
        )

    return groups


# --- Allowlist & reporting ---------------------------------------------------


def load_allowlist(root: Path) -> set[tuple[str, str]]:
    path = root / "scripts" / "dupcheck-allow.txt"
    allowed: set[tuple[str, str]] = set()
    if not path.exists():
        return allowed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        file, _, name = line.rpartition(":")
        if file and name:
            allowed.add((file.strip(), name.strip()))
    return allowed


def filter_allowed(
    groups: list[DupGroup],
    entries: list[FuncEntry],
    allowed: set[tuple[str, str]],
) -> list[DupGroup]:
    """Keep groups where at least one member is not allowlisted."""
    out: list[DupGroup] = []
    for group in groups:
        if all((entries[i].path, entries[i].name) in allowed for i in group.members):
            continue
        out.append(group)
    return out


def sort_findings(groups: list[DupGroup], entries: list[FuncEntry]) -> list[DupGroup]:
    def key(g: DupGroup) -> tuple[int, str, int, str]:
        largest = max(len(entries[i].raw_tokens) for i in g.members)
        first = entries[g.members[0]]
        return (-largest, first.path, first.line, first.name)

    return sorted(groups, key=key)


# --- Self-test (exercises the full scan -> match -> allowlist pipeline) ------


def self_test() -> int:
    """Verify every guarantee end-to-end against a synthetic multi-language tree."""
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "crates" / "a" / "src").mkdir(parents=True)
        (root / "crates" / "b" / "src").mkdir(parents=True)
        (root / "cuda" / "kernels").mkdir(parents=True)
        (root / "vulkan" / "shaders").mkdir(parents=True)
        (root / "scripts").mkdir(parents=True)

        # 1. Exact copy starting on line 1 (proves --min-lines measures function
        #    length, not starting line number) + renamed local variables copy.
        rust_a = """pub fn copy_line_one(values: &[f32], scale: f32, offset: f32) -> f32 {
    let mut acc = offset;
    for i in 0..values.len() {
        let v = values[i] * scale + offset;
        let clamped = if v > 1.0 { 1.0 } else { v };
        acc += clamped * 0.5;
    }
    let note = "http://example.com // not a comment /* not a block */ {";
    let raw = r#"raw { brace // inside string"#;
    let _ = (note, raw);
    acc + values[0]
}

// Early #[cfg(test)] item MUST NOT hide production code below it.
#[cfg(test)]
use std::collections::HashMap;

#[cfg(test)]
fn test_only_helper() {
    let _ = HashMap::<usize, usize>::new();
}

pub trait Runner {
    fn bodyless_decl(&self, x: f32) -> f32;
}

// Production function after both #[cfg(test)] and a bodyless trait decl.
pub fn after_cfg_and_trait(xs: &[f32], gain: f32, bias: f32) -> f32 {
    let mut total = bias;
    for idx in 0..xs.len() {
        let scaled = xs[idx] * gain + bias;
        let clipped = if scaled > 1.0 { 1.0 } else { scaled };
        total += clipped * 0.5;
    }
    let msg = "different string literal";
    let raw2 = r#"another raw string"#;
    let _ = (msg, raw2);
    total + xs[0]
}

// Short function below min_lines / min_tokens floor.
pub fn tiny(x: i32) -> i32 {
    x + 1
}

// Distinct callees with identical shape MUST NOT match as identical.
pub fn call_alpha(xs: &[f32]) -> f32 {
    let mut sum = 0.0;
    for &v in xs {
        let a = alpha_step(v);
        let b = alpha_mix(a, v);
        let c = alpha_clamp(b);
        sum += c;
    }
    alpha_finish(sum)
}
"""
        rust_b = """pub fn call_beta(xs: &[f32]) -> f32 {
    let mut sum = 0.0;
    for &v in xs {
        let a = beta_step(v);
        let b = beta_mix(a, v);
        let c = beta_clamp(b);
        sum += c;
    }
    beta_finish(sum)
}

// Allowlisted pair (only one side listed later -> must still report if half-listed;
// we test full allowlist with two dedicated functions below).
pub fn allowed_one(xs: &[f32], k: f32) -> f32 {
    let mut out = 0.0;
    for &x in xs {
        let t = (x + k) * (x - k);
        if t > 0.0 {
            out += t * 0.25;
        } else {
            out -= t * 0.25;
        }
    }
    out * 2.0 + 1.0
}

pub fn allowed_two(xs: &[f32], k: f32) -> f32 {
    let mut out = 0.0;
    for &x in xs {
        let t = (x + k) * (x - k);
        if t > 0.0 {
            out += t * 0.25;
        } else {
            out -= t * 0.25;
        }
    }
    out * 2.0 + 1.0
}
"""
        # 2. High-frequency shingle stress test: 50 distinct functions sharing heavy
        #    common boilerplate, plus one genuine ~92% similar pair using that
        #    exact boilerplate. A broken `len(members) > 40` cap misses this pair.
        boilerplate_lines = [
            "    if xs.is_empty() { return 0.0; }",
            "    let mut acc = 0.0f32;",
            "    for i in 0..xs.len() {",
            "        let v = xs[i];",
            "        if v.is_finite() {",
            "            acc += v;",
            "        }",
            "    }",
        ]
        bp = "\n".join(boilerplate_lines)
        stress_parts = []
        for idx in range(50):
            stress_parts.append(
                f"pub fn common_bp_{idx}(xs: &[f32]) -> f32 {{\n{bp}\n"
                f"    let tag = unique_op_{idx}(acc, {idx}.0);\n"
                f"    tag + unique_fin_{idx}(acc)\n}}\n"
            )
        # Near-identical pair (90%+ similar) built on the same high-df boilerplate.
        stress_parts.append(
            f"pub fn near_pair_a(xs: &[f32]) -> f32 {{\n{bp}\n"
            "    let y = acc * 3.0 + 1.0;\n"
            "    y.max(0.0) + y.min(10.0) + 1.0\n}\n"
        )
        stress_parts.append(
            f"pub fn near_pair_b(xs: &[f32]) -> f32 {{\n{bp}\n"
            "    let y = acc * 3.0 + 1.0;\n"
            "    y.max(0.0) + y.min(10.0) + 2.0\n}\n"
        )

        # 3. CUDA .cu kernels (with __launch_bounds__ and <<<>>> launches)
        cuda_a = """#include <cuda_runtime.h>
__global__ void __launch_bounds__(256)
cu_clone_a(const float* __restrict__ x, float* __restrict__ y, int n, float s) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float v = x[idx] * s;
    float w = v * v + 1.0f;
    float z = w > 0.0f ? w : -w;
    y[idx] = z + v * 0.5f;
}
"""
        cuda_b = """#include <cuda_runtime.h>
__global__ void
cu_clone_b(const float* __restrict__ inp, float* __restrict__ out, int len, float scale) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= len) {
        return;
    }
    float a = inp[tid] * scale;
    float b = a * a + 1.0f;
    float c = b > 0.0f ? b : -b;
    out[tid] = c + a * 0.5f;
}
"""
        # 4. Vulkan GLSL compute shaders
        glsl_src = """#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Buf { float data[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    float x = data[i];
    float y = x * 2.0 + 1.0;
    if (y > 4.0) {
        y = 4.0;
    } else {
        y = y * 0.5;
    }
    float z = y + x * 0.25;
    data[i] = z;
}
"""
        (root / "crates" / "a" / "src" / "lib.rs").write_text(rust_a)
        (root / "crates" / "b" / "src" / "lib.rs").write_text(rust_b)
        (root / "crates" / "b" / "src" / "stress.rs").write_text("\n".join(stress_parts))
        (root / "cuda" / "kernels" / "a.cu").write_text(cuda_a)
        (root / "cuda" / "kernels" / "b.cu").write_text(cuda_b)
        (root / "vulkan" / "shaders" / "a.comp").write_text(glsl_src)
        (root / "vulkan" / "shaders" / "b.comp").write_text(glsl_src)
        (root / "scripts" / "dupcheck-allow.txt").write_text(
            "crates/b/src/lib.rs:allowed_one\ncrates/b/src/lib.rs:allowed_two\n"
        )

        entries = scan_tree(
            root,
            langs=set(ALL_LANGS),
            min_lines=10,
            min_tokens=40,
            include_tests=False,
            alpha_rename=True,
        )
        all_groups = find_duplicates(entries, similarity=0.85)
        allowed = load_allowlist(root)
        findings = filter_allowed(all_groups, entries, allowed)

        entry_names = {(e.path, e.name) for e in entries}
        found_sets = [
            (g.kind, {(entries[i].path, entries[i].name) for i in g.members})
            for g in findings
        ]

        def expect(cond: bool, msg: str) -> None:
            if not cond:
                failures.append(msg)

        expect(
            ("crates/a/src/lib.rs", "tiny") not in entry_names,
            "short function `tiny` cleared the size floor",
        )
        expect(
            ("crates/a/src/lib.rs", "test_only_helper") not in entry_names,
            "#[cfg(test)] helper leaked into production scan",
        )
        expect(
            any(
                kind == "identical (renamed)"
                and members
                == {
                    ("crates/a/src/lib.rs", "copy_line_one"),
                    ("crates/a/src/lib.rs", "after_cfg_and_trait"),
                }
                for kind, members in found_sets
            ),
            f"line-1 + post-cfg(test)/trait renamed Rust clone not matched; got {found_sets}",
        )
        expect(
            not any(
                ("crates/a/src/lib.rs", "call_alpha") in members
                and ("crates/b/src/lib.rs", "call_beta") in members
                for _, members in found_sets
            ),
            "distinct callees `call_alpha` / `call_beta` falsely matched",
        )
        expect(
            not any(
                ("crates/b/src/lib.rs", "allowed_one") in members
                for _, members in found_sets
            ),
            "fully allowlisted pair was not suppressed",
        )
        expect(
            any(
                kind == "similar"
                and members
                == {
                    ("crates/b/src/stress.rs", "near_pair_a"),
                    ("crates/b/src/stress.rs", "near_pair_b"),
                }
                for kind, members in found_sets
            ),
            f"high-frequency-shingle near pair was dropped; got {found_sets}",
        )
        expect(
            any(
                kind == "identical (renamed)"
                and members
                == {
                    ("cuda/kernels/a.cu", "cu_clone_a"),
                    ("cuda/kernels/b.cu", "cu_clone_b"),
                }
                for kind, members in found_sets
            ),
            f"CUDA renamed clone not matched; got {found_sets}",
        )
        expect(
            any(
                kind == "identical"
                and members
                == {
                    ("vulkan/shaders/a.comp", "main"),
                    ("vulkan/shaders/b.comp", "main"),
                }
                for kind, members in found_sets
            ),
            f"Vulkan GLSL identical clone not matched; got {found_sets}",
        )

    if failures:
        for msg in failures:
            print(f"dupcheck: self-test failed: {msg}", file=sys.stderr)
        return 1
    print(
        "dupcheck: self-test passed "
        "(line-1 floor, cfg(test)/trait isolation, raw strings, alpha-renaming, "
        "high-df Jaccard, CUDA, GLSL, allowlist)"
    )
    return 0


# --- CLI ---------------------------------------------------------------------


def parse_langs(raw: str) -> set[str]:
    if raw == "all":
        return set(ALL_LANGS)
    langs = {part.strip().lower() for part in raw.split(",") if part.strip()}
    unknown = langs - set(ALL_LANGS)
    if unknown:
        raise SystemExit(
            f"dupcheck: unknown language(s): {', '.join(sorted(unknown))} "
            f"(expected subset of {', '.join(ALL_LANGS)})"
        )
    return langs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-lines", type=int, default=12)
    parser.add_argument("--similarity", type=float, default=0.85)
    parser.add_argument("--min-tokens", type=int, default=40)
    parser.add_argument(
        "--lang",
        default="all",
        help="comma-separated languages to scan: rust, cuda, glsl, or all (default)",
    )
    parser.add_argument(
        "--no-alpha-rename",
        action="store_true",
        help="compare raw body tokens without canonical local-variable renaming",
    )
    parser.add_argument("--list", action="store_true", help="report only, exit 0")
    parser.add_argument(
        "--include-tests", action="store_true", help="also compare test code"
    )
    parser.add_argument(
        "--check-allowlist",
        action="store_true",
        help="report stale entries in scripts/dupcheck-allow.txt",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=0,
        help="worker processes for file parsing (0 = auto, 1 = single-process)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="prove the detector end-to-end on synthetic clones, then exit",
    )
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    langs = parse_langs(args.lang)
    entries = scan_tree(
        ROOT,
        langs=langs,
        min_lines=args.min_lines,
        min_tokens=args.min_tokens,
        include_tests=args.include_tests,
        alpha_rename=not args.no_alpha_rename,
        jobs=args.jobs,
    )
    all_groups = find_duplicates(entries, similarity=args.similarity)
    allowed = load_allowlist(ROOT)
    findings = sort_findings(filter_allowed(all_groups, entries, allowed), entries)

    for group in findings:
        largest = max(len(entries[i].raw_tokens) for i in group.members)
        if group.kind == "similar":
            sim_label = (
                f"{group.min_sim:.2f}"
                if abs(group.max_sim - group.min_sim) < 0.005
                else f"{group.min_sim:.2f}..{group.max_sim:.2f}"
            )
            header = f"{group.kind} ({sim_label}, {largest} tokens)"
        else:
            header = f"{group.kind} ({largest} tokens)"
        print(header)
        for i in group.members:
            e = entries[i]
            mark = " (allowed copy)" if (e.path, e.name) in allowed else ""
            print(
                f"  {e.path}:{e.line}  {e.name}  "
                f"[{e.line_count} lines, {len(e.raw_tokens)} tokens]{mark}"
            )

    if args.check_allowlist and allowed:
        in_any_group = {
            (entries[i].path, entries[i].name)
            for g in all_groups
            for i in g.members
        }
        stale = sorted(allowed - in_any_group)
        if stale:
            print(f"\nstale allowlist entries ({len(stale)}):")
            for path, name in stale:
                print(f"  {path}:{name}")

    lang_counts = Counter(e.lang for e in entries)
    lang_summary = ", ".join(
        f"{lang}={lang_counts[lang]}" for lang in ALL_LANGS if lang in langs
    )
    scope = (
        f"{args.min_lines}+ lines, {args.min_tokens}+ tokens, "
        f"sim>={args.similarity:.2f}, "
        f"{'tests included' if args.include_tests else 'tests excluded'}, "
        f"{len(entries)} functions ({lang_summary})"
    )
    if not findings:
        print(f"dupcheck: no duplicate groups ({scope})")
        return 0
    print(f"\ndupcheck: {len(findings)} duplicated group(s) ({scope})")
    return 0 if args.list else 1


if __name__ == "__main__":
    sys.exit(main())
