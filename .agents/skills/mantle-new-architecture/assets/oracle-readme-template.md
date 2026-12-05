# <Architecture> fixtures

Two fixtures, one per tier. Replace every `<angle>` bracket.

- `tiny.json` + `tiny-model/tiny.mcf`: the default tier's gate. A random
  `<N>`-layer `<Config>` (hidden `<h>`, `<k>` experts, top-`<t>`, `<d>` dense
  layers) run in float32 on a `<n>`-token prompt by `gen_tiny.py`. It exercises
  `<both mixing layer types, the dense FFN below num_dense_layers, the routed block
  above it, a nonzero routed scale and a nonzero expert bias>`.
- `real_greedy.json`: the `full-parity` tier's gate. The published checkpoint's greedy
  continuation for one prompt, with the top eight logits of every step, by
  `hf_greedy_fixture.py`. No checkpoint is committed; the test skips when
  `<container path>` is absent.

## The tiny fixture

Contents of `tiny.json`:

- `layers[]`: every decoder layer's input and output (the residual stream), for every
  position.
- `ffn[]`: every layer's feed-forward input (already normed) and output, so the routed
  block can be gated on its own from a tensor the layer diff cannot hide.
- `routers[]`: per routed layer, the router logits and the selected experts with their
  weights, as the reference selects them.
- `logits`: full-sequence logits.
- `config`: the values the Rust side is expected to derive, including
  `<routed scale alias>` and `num_dense_layers`.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference sets every RMSNorm weight to 1 and every
expert bias to 0, which would hide a dropped norm weight and the bias's selection-only
role. The norm weights become `1 + 0.1 * N(0, 1)`, the bias `0.5 * N(0, 1)`, and
nothing else changes (`<count>` norm weights, `<count>` biases).

`tiny-model/` holds the same weights as a loadable checkpoint, written by
`save_pretrained` in the published checkpoint's naming (`<names>`), so the fixture also
gates the loader's spec. The script reloads the directory through `from_pretrained` and
refuses to write `tiny.json` unless the reloaded model reproduces the captures, so the
container and the reference cannot drift apart.

`tiny-model/tiny.mcf` is the committed container, built from that directory with:

```sh
mantle pack --input oracle/<arch>/tiny-model --output oracle/<arch>/tiny-model/tiny.mcf --dedup
```

### Expected numbers

`cargo test -p mantle-engine --lib <arch> -- --nocapture`, tolerance 1e-5:

```
<route logits 6.0e-8, weights 1.2e-7, block 7e-9, residual 3.3e-8, final logits 1.5e-7>
```

## The real checkpoint

`real_greedy.json` is `<dtype>` on CPU because `<reason: float32 unless the model's own
dtype is trustworthy here>`. `<If a bf16 comparison exists, put the per-layer table here
and say why the gate uses f32.>`

The prompt is `<prompt>` (`<n>` ids) and greedy decoding `<what it does>`. The top-1
margin is at least `<margin>` logits at every step, so the token gate does not sit on a
tie. The gate is `<steps>` greedy tokens, the top eight of every step in the same order,
and those logits within `<tolerance>` (measured `<measurement>`).

## What the gates cannot see

- **<Mechanism>**: <why the fixture cannot see it, measured>, gated by
  `<test name>` in `<crate>`.
- **The <other mechanism> is visible and asserted**: <what happens when it is removed,
  measured> against a 1e-5 tolerance.
- <Anything about model shape the fixtures do not reach>.

## Regenerating

```sh
/work/models/ref-venv/bin/python gen_tiny.py      # tiny.json + tiny-model/
mantle pack --input tiny-model --output tiny-model/tiny.mcf --dedup
/work/models/ref-venv/bin/python ../../../scripts/hf_greedy_fixture.py <hf-dir> \
    --prompt "<prompt>" --out real_greedy.json
```

Both runs are deterministic: one seed, float32 CPU, eager attention. Regenerating is a
deliberate step: rerun the gates, read the diff, and put the new numbers in this file.
