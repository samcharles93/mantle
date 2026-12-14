# Qwen3.5 fixtures

`tiny.json` + `tiny-model/tiny.mcf` gate the default tier. `gen_tiny.py` builds a
random 4-layer Qwen3.5 text model and runs it in float32 on a 16-token prompt. The
model has hidden 64, three Gated DeltaNet layers and one gated full-attention layer
(the published 3:1 pattern), and a tied head. It exercises:

- the DeltaNet conv, decayed delta rule and gated output norm, with two key heads
  shared by four value heads;
- the attention output gate with a quarter-width interleaved rotary;
- the one-centred RMSNorms.

The published checkpoints are not committed. The 0.8B and 2B containers in the model
directory gate the same paths at full shape where they exist (see
`qwen3_5_checkpoint_batches_against_the_token_path`).

## Contents

- `layers[]`: every decoder layer's input and output (the residual stream), at every
  position.
- `mixers[]`: every layer's token-mixer output (DeltaNet or attention) before the
  residual add, so a failure says which mixer broke.
- `logits`: the full-sequence logits.
- `config`: the shape the Rust side has to derive, and how many tensors were
  perturbed.

Reference: transformers 5.27.1, torch 2.15.0, in `/work/models/ref-venv-qwen35`. The
forward takes transformers' reference PyTorch paths for the causal conv and the chunked
delta rule (no fused kernels installed).

## Perturbation

The reference initialiser leaves these flat, so `perturb_learned_constants` changes
them from a separate seed and touches nothing else:

- every RMSNorm weight (14): the one-centred norms start at 0 and gain
  `0.1 * N(0, 1)`; the DeltaNet output norms start at 1 and are scaled by
  `1 + 0.1 * N(0, 1)`;
- every DeltaNet `dt_bias` (3): starts at 1 in every layer and gains `N(0, 1)`.
  A 10% scale moved the model by only 1.4e-6 when one layer read another's
  `dt_bias`, which is under any useful tolerance. Unit noise moves it by 1.7e-5.

## Naming

`tiny-model/` is laid out like a published checkpoint: a
`Qwen3_5ForConditionalGeneration` config with the text model under `text_config`, and
tensors under `model.language_model.` with no `lm_head` (tied). No vision tower is
saved. The script reloads the saved tensors into a fresh text model and refuses to
write the fixture unless the logits match exactly (diff 0).

## Expected numbers

`cargo test -p mantle-engine --lib qwen3_5_matches_the_tiny_oracle -- --nocapture`:

```
qwen3_5 tiny: residual 2.794e-8, mixer 2.608e-8, logits 2.384e-7
qwen3_5 tiny: sigmoid output gate 1.126e-2, layer 1 dt_bias 1.737e-5
```

The residual and mixer are gated at 1e-6 and the logits at 1e-5. The second line is
the gate failing on purpose: a sigmoid in place of the DeltaNet output gate, and
layer 1's `dt_bias` read in layer 0.

## What the fixture cannot see

- bfloat16 or quantised weights: the fixture is float32. The checkpoint test covers
  the published dtype.
- Multimodal rotary positions: a text prompt gives every section the same position,
  so the interleaved sections reduce to plain partial rotary.
- Long-context behaviour: the prompt is 16 tokens, shorter than any chunked-kernel
  boundary on the device.

## Regenerate

```sh
uv venv /work/models/ref-venv-qwen35 --python 3.12
VIRTUAL_ENV=/work/models/ref-venv-qwen35 uv pip install torch transformers safetensors
/work/models/ref-venv-qwen35/bin/python -I oracle/qwen3_5/gen_tiny.py
mantle pack --input oracle/qwen3_5/tiny-model --output oracle/qwen3_5/tiny-model/tiny.mcf --dedup
```

Then rerun the gate, read the diff, and update the numbers above.
