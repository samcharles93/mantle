#!/usr/bin/env python3
"""Regenerates the tokenizer parity fixture ids from Hugging Face.

The gate is HF: RE2-style regex engines without lookahead substitute a
llama.cpp-compatible pattern for `(?!\\S)`, which mis-splits leading and
repeated whitespace, punctuation and single-digit runs. That substitution is
visible in older fixtures (for example a `decimal` case whose decoded text was
missing its period).

For every case in the existing fixture file this script:

- extracts the model's `tokenizer.json` (section 0x0102) straight from its MCF,
- loads it with the `tokenizers` library (`/work/models/ref-venv/bin/python`),
- re-encodes the case text with `add_special_tokens=False`, then applies the
  model's `add_bos`/`add_eos` flags the way the Rust loader does,
- rewrites `ids`, `decoded`, `decoded_bytes`.

Error cases and non-UTF-8 inputs are left as they are. Model entries (paths and
BOS/EOS expectations) are untouched.

Usage:

    /work/models/ref-venv/bin/python tools/gen_hf_fixtures.py \
        fixtures/tokenizer_cases.json

Run from `tokenizer`. Requires the model corpus the fixture paths point at.
"""

import json
import struct
import sys

from tokenizers import Tokenizer

SECTION_TOKENIZER_JSON = 0x0102
HEADER = 40


def read_section(path: str, wanted: int) -> bytes:
    with open(path, "rb") as f:
        header = f.read(HEADER)
        if header[:4] != b"MCF\0":
            raise SystemExit(f"bad magic in {path}")
        count = struct.unpack("<I", header[12:16])[0]
        directory_offset = struct.unpack("<Q", header[16:24])[0]
        f.seek(directory_offset)
        directory = f.read(count * 24)
        for i in range(count):
            kind = struct.unpack("<I", directory[i * 24 : i * 24 + 4])[0]
            if kind != wanted:
                continue
            offset = struct.unpack("<Q", directory[i * 24 + 8 : i * 24 + 16])[0]
            size = struct.unpack("<Q", directory[i * 24 + 16 : i * 24 + 24])[0]
            f.seek(offset)
            return f.read(size)
    raise SystemExit(f"section 0x{wanted:04x} absent from {path}")


def to_hex(data: bytes) -> str:
    return data.hex()


def main() -> None:
    fixture_path = sys.argv[1] if len(sys.argv) > 1 else "fixtures/tokenizer_cases.json"
    with open(fixture_path, encoding="utf-8") as f:
        fixtures = json.load(f)

    models = {m["model"]: m for m in fixtures["models"]}
    tokenizers = {}
    for name, entry in models.items():
        if entry.get("tokenizer_json"):
            with open(entry["tokenizer_json"], encoding="utf-8") as tf:
                tokenizers[name] = Tokenizer.from_str(tf.read())
        else:
            payload = read_section(entry["path"], SECTION_TOKENIZER_JSON)
            tokenizers[name] = Tokenizer.from_str(payload.decode("utf-8"))

    rewritten = skipped = 0
    for case in fixtures["cases"]:
        if case.get("error"):
            continue
        data = (
            bytes.fromhex(case["text_bytes"])
            if case.get("text_bytes")
            else case["text"].encode("utf-8")
        )
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            skipped += 1
            continue
        entry = models[case["model"]]
        tok = tokenizers[case["model"]]
        ids = list(tok.encode(text, add_special_tokens=False).ids)
        if entry.get("add_bos") and entry.get("bos_id", -1) >= 0:
            ids.insert(0, int(entry["bos_id"]))
        if entry.get("add_eos") and entry.get("eos_id", -1) >= 0:
            ids.append(int(entry["eos_id"]))
        decoded = tok.decode(ids, skip_special_tokens=False)
        case["ids"] = ids
        if decoded.encode("utf-8") == data:
            case["decoded"] = text
            case.pop("decoded_bytes", None)
        else:
            case["decoded"] = ""
            case["decoded_bytes"] = to_hex(decoded.encode("utf-8"))
        rewritten += 1

    with open(fixture_path, "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False, indent=1)
    print(f"rewrote {rewritten} cases, left {skipped} non-UTF-8 cases untouched")


if __name__ == "__main__":
    main()
