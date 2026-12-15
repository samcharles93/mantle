#!/usr/bin/env python3
"""Sigma-distill-spec greedy autoregressive fixture (`ar_greedy.json`).

The decisive-spec checkpoint carries `ar_head.weight`, so the encoder plus that
head is the model's own autoregressive readout; it is what self-speculative
decoding must return (S3) and what the dense token path matches (S0). The run
is deterministic: f32 CPU, argmax, no sampling.

    /work/models/ref-venv-qwen35/bin/python ar.py

Output: `ar_greedy.json` next to this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ref_model import REPO_ROOT, load_checkpoint  # noqa: E402

MODEL = "Nemotron-Labs-Sigma-distill-spec-3B"
PROMPTS = [
    "The capital of France is",
    "In one sentence, explain why the sky is blue:",
    "def fibonacci(n):",
]
STEPS = 16


def greedy_ar(modeling, model, prompt_ids: list[int], steps: int) -> list[int]:
    cache = modeling.KVCache(model.config.num_hidden_layers)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    length = ids.shape[1]
    position_ids = torch.arange(length)[None, :]
    key_valid = torch.ones(1, length, dtype=torch.bool)
    with torch.no_grad():
        hidden = model._encode_clean(ids, 0, position_ids, key_valid, cache)
        out = []
        position = length
        for _ in range(steps):
            token = int(model.ar_head(hidden[:, -1]).float().argmax(dim=-1))
            out.append(token)
            key_valid = torch.cat([key_valid, torch.ones(1, 1, dtype=torch.bool)], dim=1)
            hidden = model._encode_clean(
                torch.tensor([[token]], dtype=torch.long),
                position,
                torch.tensor([[position]]),
                key_valid,
                cache,
            )
            position += 1
    return out


def main() -> int:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config, model = load_checkpoint(MODEL, torch.float32)
    model = model.eval()
    modeling = sys.modules["sigma_ref"].modeling
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / MODEL / "tokenizer.json"))
    cases = []
    for prompt in PROMPTS:
        prompt_ids = tokenizer.encode(prompt).ids
        ids = greedy_ar(modeling, model, prompt_ids, STEPS)
        cases.append(
            {
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "expected_ids": ids,
                "expected_text": tokenizer.decode(ids, skip_special_tokens=True),
            }
        )
        print(f"{prompt!r} -> {cases[-1]['expected_text']!r}")
    fixture = {
        "source": "HF f32 reference, modeling_nemotron_labs_sigma.py encoder + ar_head, argmax, 16 tokens",
        "model": MODEL,
        "nfe_per_block": int(getattr(config, "native_nfe", 0) or 2),
        "cases": cases,
    }
    (HERE / "ar_greedy.json").write_text(json.dumps(fixture, indent=2))
    print(f"wrote ar_greedy.json: {len(cases)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
