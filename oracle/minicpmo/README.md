# minicpmo oracle

Tiny float32 reference fixture for MiniCPM-o 5.5's text decoder: the
Qwen3.5-MoE stack under the wrapper's `llm.` prefix with one gate/up/down
weight per routed expert.

- 4 decoder layers: 3 `linear_attention` (Gated DeltaNet) + 1 `full_attention`
  (gated Q output + 0.25 partial RoPE + 1-centred Q/K norm), all with
  softmax-routed separate per-expert MoE (`num_experts = 6`,
  `num_experts_per_tok = 2`, `moe_intermediate_size = 16`) and a gated shared
  expert (`shared_expert_intermediate_size = 24`,
  `shared_expert_gate.weight`).
- `tiny-model/config.json` uses the published flat `MiniCPMO` wrapper shape:
  `model_type = "minicpmo"`, `text_model_type = "qwen3_5_moe_text"`,
  `mrope_mode = "canvas"`, and the text fields at the top level.
- `tiny-model/model.safetensors` stores the decoder under `llm.model.` and
  splits each stacked expert stack into `experts.<E>.{gate,up,down}_proj.weight`,
  matching the compressed-tensors checkpoint naming. The generator reloads the
  written files into a fresh reference model and refuses to write the fixture
  unless the reload reproduces the logits exactly.
- Generated with
  `/work/models/ref-venv-qwen35/bin/python -I oracle/minicpmo/gen_tiny.py`
  (`transformers 5.27.1`, `torch 2.15.0+cu132`).
- Packed into `oracle/minicpmo/tiny-model/tiny.mcf` with `mantle pack`.

The real published checkpoint uses `mrope_interleaved` positions. With text
only, all three MRoPE position rows are the same 1D position, so the reference's
interleaved recomposition is the identity and plain 1D RoPE matches it.

## Measured gates (tiny, float32)

`cargo test -p mantle-engine --lib minicpmo_matches_the_tiny_oracle -- --nocapture`:

| Check | Max abs diff |
| --- | --- |
| Residual stream over every layer and position | 4.455e-06 |
| Token-mixer output over every layer and position | 3.189e-06 |
| Final logits | 3.934e-06 |
| Swapped expert gate/up weights (layout discrimination) | 3.848e-01 |
| Dropped shared-expert output gate (discrimination) | 7.282e-01 |

## Media fixture (image, audio, canvas MRoPE)

`media_tiny.json` + `media-model/` cover the multimodal side at tiny scale:
the MiniCPMV4_7 vision tower with its window-attention merger after layer 1,
the two-stage 2x2 resampler, a MiniCPM Whisper encoder plus ReLU projector and
AvgPool1d(5), and the canvas MRoPE position assignment for unsliced, sliced,
portrait and two-image prompts. `test_image.png` (32x16 patches) and
`test_audio.wav` (0.475 s, 16 kHz mono) are the fixtures' inputs.
Generate with `/work/models/ref-venv-qwen35/bin/python oracle/minicpmo/gen_media.py`.

Measured gates (`cargo test -p mantle-engine --test minicpmo_media -- --nocapture`):

| Check | Max abs diff |
| --- | --- |
| Image patch rows, unsliced and sliced | 0 (bit exact) |
| Vision tower projected rows | 4.768e-07 |
| Whisper log-mel | 8.945e-07 |
| Audio tower pooled rows | 1.192e-07 |
| Canvas MRoPE positions, all five cases | exact |

The tiny media model stores float32 towers only. The published int4 checkpoint
is exercised live with `--image` / `--audio` (see the repo tests and the
packed container).

## What the tiny fixture cannot see

- The compressed-tensors import: the tiny model is float32 separate experts.
  `mantle pack`'s `compressed-tensors` `pack-quantized` transcode to
  GPU-native `aq4m-32` and the loader's quantised per-expert path are gated by
  the pack tests and the real checkpoint, not by this fixture.
- Vision, audio and TTS towers: the text slice ignores `vpm`, `apm` and `tts`.
- MRoPE with distinct temporal/height/width positions (images/video).
- bfloat16 accumulation and the published 256-expert router width.
