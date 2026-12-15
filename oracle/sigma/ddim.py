#!/usr/bin/env python3
"""Sigma DDIM + CFG fixture (`ddim_fixture.json`).

DDIM with guidance adds no sampling noise after the initial `z`, so a whole run
is reproducible from the prompt ids and one `z` per block. This dumps exactly
that from the instruct checkpoint (whose contract is DDIM-32, CFG 3, score
temperature 0.3; the distilled checkpoint is trained for exactly 2 NFE and
refuses the grid): the gamma grid, one recorded `z` per block, per-NFE
conditional-logit summaries and `x_cond`/`x_guided` estimates, and the
committed tokens. The Rust gate replays the same `z` through `InjectedNoise`
and must commit the same tokens.

    /work/models/ref-venv-qwen35/bin/python ddim.py

Output: `ddim_fixture.json` next to this script. Deterministic: fixed seed, f32
CPU, one block per 32 tokens.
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

MODEL = "Nemotron-Labs-Sigma-3B-instruct"
PROMPT = "The capital of France is"
STEPS = 32
BLOCK = 32
NEW = 64
CFG = 3.0
SCORE_TEMP = 0.3
GEN_SEED = 20261219


def estimate(values: torch.Tensor):
    values = values.detach().to(torch.float64)
    return {"sum": float(values.sum()), "absmax": float(values.abs().max())}


def row_stats(row: torch.Tensor):
    row = row.detach().to(torch.float32)
    order = torch.argsort(row, descending=True)
    return {
        "argmax": int(order[0]),
        "top5": [int(i) for i in order[:5]],
        "sum": float(row.double().sum()),
        "max": float(row.max()),
    }


def nested(tensor):
    return tensor.detach().to(torch.float32).cpu().numpy().tolist()


def main() -> int:
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    # The instruct config omits `schedule_parameterization`, which the reference
    # class defaults to `legacy`; the checkpoint stores the projected-Bernstein
    # tensors (`noise_schedule.increment_values`,
    # `gamma_bounds.endpoint_values`), so the schedule is set explicitly here to
    # load the gamma bounds the weights were trained with.
    config, model = load_checkpoint(
        MODEL,
        torch.float32,
        {"schedule_parameterization": "projected_bernstein", "schedule_degree": 32},
    )
    modeling = sys.modules["sigma_ref"].modeling
    model = model.eval()
    tokenizer = Tokenizer.from_file(str(REPO_ROOT / MODEL / "tokenizer.json"))
    prompt_ids = tokenizer.encode(PROMPT).ids

    calls_per_block = STEPS + 1
    recorded = []
    original = model._denoise_block

    def wrapped(z, gamma_t, cache, key_valid, block_position_ids, matrix, x_selfcond, guidance):
        logits, x_guided, cond_mean, nfe = original(
            z, gamma_t, cache, key_valid, block_position_ids, matrix, x_selfcond, guidance
        )
        index = len(recorded)
        block = index // calls_per_block
        i = index % calls_per_block
        entry = {
            "i": i,
            "gamma": float(gamma_t.reshape(-1)[0]),
            "x_cond": estimate(cond_mean),
            "x_guided": estimate(x_guided),
        }
        if i == 0:
            entry["z0"] = [[float(v) for v in row] for row in z[0]]
            entry["x_guided_rows"] = nested(x_guided[0])
        if block == 0:
            entry["logits"] = [row_stats(logits[0, r]) for r in range(z.shape[1])]
        recorded.append(entry)
        return logits, x_guided, cond_mean, nfe

    model._denoise_block = wrapped
    generator = torch.Generator().manual_seed(GEN_SEED)
    try:
        ids, nfe = model.generate(
            torch.tensor([prompt_ids], dtype=torch.long),
            max_new_tokens=NEW,
            steps=STEPS,
            block_length=BLOCK,
            sampler="ddim",
            score_temp=SCORE_TEMP,
            time_schedule="log_snr",
            guidance_scale=CFG,
            last_step_sampling="argmax",
            generator=generator,
        )
    finally:
        model._denoise_block = original

    committed = ids[0].tolist()[len(prompt_ids):]
    blocks = []
    for block in range(NEW // BLOCK):
        chunk = committed[block * BLOCK:(block + 1) * BLOCK]
        steps_out = []
        z0 = None
        for entry in recorded[block * calls_per_block:(block + 1) * calls_per_block]:
            if "z0" in entry:
                z0 = entry.pop("z0")
            steps_out.append(entry)
        blocks.append({"index": block, "z0": z0, "steps": steps_out, "tokens": chunk})

    gamma_0, gamma_1 = model.gamma_bounds()
    grid = model._log_snr_gamma_grid(STEPS, gamma_0, gamma_1, torch.device("cpu")).tolist()
    fixture = {
        "source": "HF reference generate(), DDIM + CFG, log_snr grid, projected_bernstein bounds",
        "model": MODEL,
        "mode": "f32",
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
        "steps": STEPS,
        "block_length": BLOCK,
        "cfg": CFG,
        "score_temp": SCORE_TEMP,
        "embed_dim": config.embed_dim,
        "gamma_bounds": [float(gamma_0), float(gamma_1)],
        "grid": grid,
        "blocks": blocks,
        "committed": committed,
        "text": tokenizer.decode(committed, skip_special_tokens=True),
    }
    (HERE / "ddim_fixture.json").write_text(json.dumps(fixture, separators=(",", ":")))
    print(
        f"wrote ddim_fixture.json: {len(committed)} tokens in {len(blocks)} blocks, "
        f"{nfe} NFE, text {fixture['text']!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
