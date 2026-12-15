# Nemotron-Labs-Sigma fixtures

Nemotron-Labs-Sigma is a continuous diffusion LM: a dense 26-layer `encoder.*`
backbone with a diffusion head, a clean-embedding table and an optional
`ar_head.weight` for autoregressive reading. Its checkpoints ship their own
`configuration_nemotron_labs_sigma.py` and `modeling_nemotron_labs_sigma.py`
(transformers has no native port), and everything here calls those files.

Two tiers, two jobs:

- `tiny.json` + `tiny-model/tiny.mcf`: the default tier's gate, built by
  `gen_tiny.py`. A random 4-layer model (hidden 64, 4 heads, 2 KV heads, vocab
  64, embed_dim 16, block 8) run in float32 on CPU. It gates the spec, config
  and rope overrides, the causal path layer by layer, one guided
  self-conditioned denoiser call, a two-block DDIM run replayed from its noise,
  and self-speculative decoding with one and two denoiser calls per round.
- Real-checkpoint fixtures, `full-parity` tier, no container committed; each
  test skips when the container or fixture is absent:
  - `ar_greedy.json` (`ar.py`): greedy tokens of `Nemotron-Labs-Sigma-distill-spec-3B`
    on three prompts, through `encoder` + `ar_head` in f32. Gated by
    `engine/tests/sigma_ar.rs` (the dense token path) and `sigma_spec.rs`
    (self-speculative decoding must return the same ids).
  - `denoise_fixture_f32.json` and `denoise_fixture.json` (`denoise.py`): one
    `_denoise_block` call with CFG 3 on the distilled checkpoint, weights
    widened to f32 and in the checkpoint's bf16. `sigma_denoise.rs` gates on the
    f32 dump and prints the bf16 one as the dtype-noise comparison.
  - `ddim_fixture.json` (`ddim.py`): a 32-step DDIM CFG-3 score-temperature-0.3
    run over two 32-token blocks on `Nemotron-Labs-Sigma-3B-instruct`, with one
    recorded `z` per block. `sigma_ddim.rs` replays the same `z` and must commit
    the same tokens.

Containers expected by the `full-parity` tests, in `MANTLE_MCF_DIR` (default
`/work/models/mcf`): `Nemotron-Labs-Sigma-distill-spec-3B.mcf` and
`Nemotron-Labs-Sigma-3B-instruct.mcf`. `mantle pack --input <hf repo> --output
<container>` builds them from the published checkpoints; the f32 control tensors
(`replaid_embedding_matrix.matrix`, `gamma_bounds.endpoint_values`,
`noise_schedule.increment_values`) stay f32.

## The tiny fixture

`gen_tiny.py` builds the config from the reference class, seeds the weights,
perturbs the learned constants, and writes `tiny.json` plus `tiny-model/`
(`save_pretrained`, so the tensor names are the checkpoint's own). It reloads
the saved file into a fresh model and refuses to write the fixture unless the
greedy AR logits reproduce (measured: delta 0).

Numbers that deliberately are not the published model's, because each makes a
mechanism an identity no gate can see:

- `max_position_embeddings: 64` with `original_max_position_embeddings: 8` and a
  nominal YaRN `factor: 4.0`. The effective factor the reference uses is the
  ratio 64/8 = 8, so a port that takes the explicit factor is wrong; and the
  llama 4 query scale, `1 + beta * ln(1 + floor(pos / 8))`, is active from
  token 8, which the 12-token prompt and both 8-token blocks reach.
- `llama_4_scaling_beta: 0.25` (checkpoints ship 0.1).
- `rope_theta: 100000` (class default 1e4, published 1e6).
- `schedule_parameterization: "projected_bernstein"`, `schedule_degree: 8`, so
  `gamma_bounds.endpoint_values` exists as it does in all three published
  checkpoints (whose configs omit `schedule_parameterization` and therefore load
  the tensor as an unexpected key).
- `gamma_bounds.endpoint_values = (-4.2, 3.7)`, not the class default (-3, 6).

Perturbed after initialisation, from their own seed (11 tensors): every
`*norm.weight` becomes `1 + 0.1 * N(0, 1)`, the gamma endpoints are set to
(-4.2, 3.7), and `noise_schedule.increment_values` gets 2% jitter renormalised
to sum 1. Every other tensor keeps its initialiser values.

Contents of `tiny.json`:

- `layers[]`: each decoder layer's residual input and output for a causal encode
  of the 12-token prompt; `prompt_hidden`: the post-norm hidden state. Gated
  through `Model::set_hidden_tap_layers` (layer -1 is the embedding row).
- `ar` and `ar_short`: greedy `ar_head` logits and ids for the 12-token prompt
  and for the 5-token prompt the speculative decoder uses.
- `denoise`: a two-call sequence; the second is self-conditioned on the first
  call's conditional mean, with gamma at the midpoint of the endpoints and CFG
  3. It records `h`, `hidden`, `h_uncond`, `hidden_uncond` (both encoder
  branches), conditional logits rows, `x_cond` and `x_guided`.
- `ddim`: 4-step DDIM, CFG 3, score temperature 0.3, `log_snr` grid, two 8-token
  blocks: per block its initial `z0`, per step gamma, `x_cond`/`x_guided`
  estimates (rows kept for block 0), logits summaries for block 0, and the
  committed tokens.
- `spec`: `generate_speculative` tokens with 1 and with 2 denoiser calls per
  round (both equal `ar_short.ids`, the reference's own invariance).

`tiny-model/tiny.mcf` is built from that directory with:

```sh
mantle pack --input oracle/sigma/tiny-model --output oracle/sigma/tiny-model/tiny.mcf --dedup
```

### Expected numbers

`cargo test -p mantle-engine --test sigma_tiny -- --nocapture` (f32, bounds in
the test):

```
causal: embedding 0, worst residual 9.5e-7, final hidden 0
denoise: h 1.4e-6, encoder output 2.1e-6, logits 1.3e-6, x_cond 7.8e-8,
         x_guided 1.9e-7, uncond hidden 8.3e-7
ddim:    block-0 rows x_cond 1.3e-5, x_guided 1.2e-5, logit sums 1.4e-5
discrimination: prior off moves logits 5.8, self-conditioning dropped 0.25,
         guidance off moves x_guided 6.1e-2, against bounds 1e-5 and 1e-4
```

### What the fixture cannot see

- **The phased-DMD contract.** The tiny config carries `projected_bernstein`
  tensors but no `native_family`, so the fixture itself never runs a distilled
  checkpoint. `sigma_tiny.rs` sets `native_family = phased_dmd` on the loaded
  instance and asserts the contract (`steps == native_nfe`, `fresh_x0` native
  only, `steps == 0` and an oversized block refused); the real checkpoint's
  self-speculative path is gated by `sigma_spec.rs`.
- **Transition variants not sampled.** The tiny DDIM run exercises the
  deterministic transition only. The DDPM and `fresh_x0` transitions and the
  softmax readout live in `diffusion.rs` unit tests with hand-computed values,
  and the distill-spec native `fresh_x0` path is a real-checkpoint run in the
  CLI, not a fixture.
- **Weights other than f32.** Quantised or bf16 weights, the f16/q8 KV caches
  and the CUDA path are outside this fixture; the real-checkpoint gates run f32
  KV on CPU.
- **The llama 4 scale at a real context.** Both published contexts (4096, 8192)
  are below `original_max` 16384, where the scale is exactly 1. The tiny
  fixture's `original_max` of 8 makes the scale visible, and
  `engine/tests/llama4_scaling.rs` adds the crafted on/off and token-path
  checks; the CUDA layer upload refuses the scale past `original_max` because
  the device kernels do not apply it.

## Regenerating

The reference scripts load the published checkpoints (`/work/models/hf_repos`)
with their own modeling code and run on CPU. They need torch and transformers,
plus `tokenizers` (present in this venv):

```sh
PY=/work/models/ref-venv-qwen35/bin/python
cd oracle/sigma
$PY gen_tiny.py     # tiny.json + tiny-model/, then re-pack tiny.mcf
$PY ar.py           # ar_greedy.json
$PY denoise.py      # denoise_fixture_f32.json + denoise_fixture.json
$PY ddim.py         # ddim_fixture.json (f32 3B, 132 denoiser calls)
```

`gen_tiny.py` needs only seconds; `ar.py` and `denoise.py` take a minute or two
on CPU; `ddim.py` takes minutes. Regenerating is a deliberate step: rerun the
gates, read the diff, and update the numbers above.
