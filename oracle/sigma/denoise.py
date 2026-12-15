#!/usr/bin/env python3
"""Sigma one-step denoiser fixture (`denoise_fixture.json`, `denoise_fixture_f32.json`).

Dumps from the reference `_denoise_block`: the projected input rows `h`, the
encoder output, the conditional logits, `cond_mean` and `x_guided`, for a fixed
noise state `z`, a fixed gamma and a causally encoded prompt prefix, with CFG 3
so both branches run. The run happens twice, with the checkpoint's bf16 weights
and with every weight widened to f32: the f32 dump is the gate (the numeric
contract is bf16 weights widened to f32, see `research/looped-and-diffusion.md`
5.8 and ADR-011); the bf16 dump is the checkpoint's own dtype noise, printed as
information.

    /work/models/ref-venv-qwen35/bin/python denoise.py

Output: both files next to this script. Deterministic: fixed seed, CPU.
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
PROMPT = "The capital of France is"
ROWS = 32
GUIDANCE = 3.0
Z_SEED = 20261218


def f32(tensor):
    return tensor.detach().to(torch.float32).cpu()


def nested(tensor):
    return f32(tensor).numpy().tolist()


def row_stats(row: torch.Tensor):
    row = row.detach().to(torch.float32)
    order = torch.argsort(row, descending=True)
    top5 = order[:5]
    return {
        "argmax": int(order[0]),
        "top5": [int(i) for i in top5],
        "top5_values": [float(row[i]) for i in top5],
        "sum": float(row.double().sum()),
        "max": float(row.max()),
        "min": float(row.min()),
    }


def capture(mode: str, dtype: torch.dtype):
    config, model = load_checkpoint(MODEL, dtype)
    modeling = sys.modules["sigma_ref"].modeling
    model = model.eval()
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / MODEL / "tokenizer.json"))
    prompt_ids = tokenizer.encode(PROMPT).ids
    cache = modeling.KVCache(config.num_hidden_layers)
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    key_valid = torch.ones(1, len(prompt_ids), dtype=torch.bool)
    with torch.no_grad():
        model._encode_clean(
            ids,
            0,
            torch.arange(len(prompt_ids))[None, :],
            key_valid,
            cache,
        )
        gamma_0, _gamma_1 = (float(x) for x in model.gamma_bounds())
        generator = torch.Generator().manual_seed(Z_SEED)
        z = torch.randn(1, ROWS, config.embed_dim, dtype=torch.float64, generator=generator)
        block_positions = torch.tensor([len(prompt_ids)])[:, None] + torch.arange(ROWS)[None, :]
        matrix = model.replaid_embedding_matrix().float()
        calls = []

        def hook(module, args, output):
            # The batch axis is always 1; the fixture stores `[rows, hidden]`.
            calls.append({"h": nested(args[0][0]), "hidden": nested(output[0])})

        handle = model.encoder.register_forward_hook(hook)
        try:
            logits, x_guided, cond_mean, nfe = model._denoise_block(
                z,
                torch.tensor([gamma_0]),
                cache,
                key_valid,
                block_positions,
                matrix,
                None,
                GUIDANCE,
            )
        finally:
            handle.remove()
    if nfe != 2 or len(calls) != 2:
        raise SystemExit(f"guidance {GUIDANCE} must run both encoder branches, got nfe={nfe}")
    return {
        "source": "HF reference _denoise_block, single conditional+unconditional pass",
        "model": MODEL,
        "mode": mode,
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
        "rows": ROWS,
        "gamma": gamma_0,
        "guidance": GUIDANCE,
        "embed_dim": config.embed_dim,
        "z": [[float(v) for v in row] for row in z[0]],
        "h": calls[0]["h"],
        "hidden": calls[0]["hidden"],
        "logits": [row_stats(logits[0, r]) for r in range(ROWS)],
        "x_cond": nested(cond_mean[0]),
        "x_guided": nested(x_guided[0]),
    }


def main() -> int:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    f32_fixture = capture("f32", torch.float32)
    (HERE / "denoise_fixture_f32.json").write_text(
        json.dumps(f32_fixture, separators=(",", ":"))
    )
    bf16_fixture = capture("bf16", torch.bfloat16)
    (HERE / "denoise_fixture.json").write_text(json.dumps(bf16_fixture, separators=(",", ":")))
    print(
        f"wrote denoise fixtures: gamma {f32_fixture['gamma']}, guidance {GUIDANCE}, "
        f"rows {ROWS}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
