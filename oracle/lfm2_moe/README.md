# LFM2-MoE (LFM2.5-8B-A1B) fixtures

Two fixtures, one per tier:

- `tiny.json` + `tiny-model/tiny.mcf`: the default tier's gate. A random
  4-layer `Lfm2MoeConfig` (hidden 64, 6 experts, top-2, one dense layer) run in
  float32 on a 12-token prompt by `gen_tiny.py`. It exercises both mixing layer
  types (short-conv and full attention), the dense FFN below `num_dense_layers`,
  the routed block above it, a nonzero `routed_scaling_factor` and a nonzero
  expert bias.
- `real_greedy.json`: the `full-parity` tier's gate. The published checkpoint's
  greedy continuation for one prompt, with the top eight logits of each step, by
  `real_parity.py`. No checkpoint is committed; the test skips when
  `/work/models/mcf/LFM2.5-8B-A1B.mcf` is absent.

## The tiny fixture

Contents of `tiny.json`:

- `layers[]`: every decoder layer's input and output (the residual stream), for
  every position.
- `ffn[]`: every layer's feed-forward input (already normed) and output, so the
  routed block can be gated on its own from a tensor the layer diff cannot hide.
- `routers[]`: per routed layer, the router logits and the selected experts with
  their weights, as the reference selects them.
- `logits`: full-sequence logits (vocab 64).
- `config`: the values the Rust side is expected to derive, including
  `routed_scaling_factor` and `num_dense_layers`.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference sets every RMSNorm weight to 1 and
every expert bias to 0, which would hide a dropped norm weight and the bias's
selection-only role. The norm weights become `1 + 0.1 * N(0, 1)`, the bias
`0.5 * N(0, 1)`, and nothing else changes.

`tiny-model/` holds the same weights as a loadable checkpoint, written by
`save_pretrained` in the published checkpoint's naming
(`feed_forward.gate.weight`, `feed_forward.expert_bias`,
`feed_forward.experts.E.w1/w2/w3.weight`), so the fixture also gates the loader's
spec. The script reloads the directory through `from_pretrained` and refuses to
write `tiny.json` unless the reloaded model reproduces the captures, so the
container and the reference cannot drift apart.

`tiny-model/tiny.mcf` is the committed container, built from that directory with:

```sh
mantle pack --input oracle/lfm2_moe/tiny-model --output oracle/lfm2_moe/tiny-model/tiny.mcf --dedup
```

## The real checkpoint

`real_greedy.json` is float32 on CPU, not the checkpoint's own bfloat16.
bfloat16 output rounding moves the residual stream ~0.4% per layer and the model
amplifies that: by layer 18 the reference and Mantle's f32 arithmetic differ in
the tens of a logit, which reorders ranks 2..8 while leaving the top-1 alone. In
float32 the two agree to 1.1e-5 per layer and 5.7e-5 on the final logits, which
is the regime where a numeric gate means something. Measured per layer, float32
against Mantle (`mantle trace` on the same prompt):

| layer | float32 diff | bfloat16 diff | scale |
| ----- | ------------ | ------------- | ----- |
| -1    | 0            | 0             | 0.13  |
| 0     | 1.3e-7       | 1.3e-3        | 0.30  |
| 6     | 4.5e-7       | 1.7e-2        | 0.43  |
| 13    | 1.7e-6       | 7.2e-2        | 0.94  |
| 18    | 6.1e-6       | 5.0e-1        | 1.99  |
| 22    | 8.1e-6       | 5.2e-1        | 5.19  |

Layer 24 of a trace dump is not comparable: HF appends the state *after*
`model.norm` as the last entry, and the raw residual is what Mantle records.

The prompt is `The capital of France is` (5 ids) and greedy decoding repeats
`France is` for as long as it is asked to. The top-1 margin is at least 0.8
logits at every step, so the token gate does not sit on a tie. The gate is 16
greedy tokens, the top eight of every step in the same order, and those logits
within 1e-3 (measured 3.5e-5).

## What the gates cannot see

- **The router's normalisation epsilon.** It moves the tiny fixture's routing
  weights by 1.4e-6, which is below that gate's 1e-5 tolerance, and its effect on
  the real model is far below 1e-3. It is gated by
  `norm_eps_enters_the_denominator_like_the_reference` in `ops/src/routing.rs`.
- **The exact sigmoid against the fast one.** On the tiny fixture's router
  (6 experts, logits inside [-1, 1]) the two agree to f32. On the real model the
  fast approximation moves the top-8 logits by 5e-6 and the greedy tokens not at
  all, so neither gate can see the choice. It is gated by
  `the_two_sigmoids_separate_only_where_the_fast_one_clamps`, on the logits where
  the fast path clamps to exactly 1.
- **The selection bias is visible and asserted**: zeroing it moves the tiny
  fixture's routed block by 6.5e-3 to 8.2e-3 against a 1e-5 tolerance.
- Nothing here reaches the 32-expert, top-4 shape of the published checkpoint at
  the fixture level; only the real-model gate does.

## Regenerating

Both scripts need a venv with `Lfm2Moe` (transformers 5.5 or later):

```sh
/work/models/ref-venv/bin/python gen_tiny.py      # tiny.json + tiny-model/
mantle pack --input tiny-model --output tiny-model/tiny.mcf --dedup
/work/models/ref-venv/bin/python real_parity.py   # real_greedy.json
```

Both runs are deterministic: one seed, float32 CPU, eager attention.
