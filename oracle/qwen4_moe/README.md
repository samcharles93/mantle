# Qwen4 MoE fixtures

One fixture so far, for the default tier:

- `tiny.json` + `tiny-model/tiny.mcf`: a random 8-layer `Qwen4MoeConfig` run
  in float32 on a 24-token prompt by `gen_tiny.py`, with transformers
  5.27.0.dev0 (`main` at `e021188`, installed in `/work/models/ref-venv-main`;
  5.22.2 in `ref-venv` predates the indexer and conv changes).

The real-checkpoint tier comes later; the published checkpoint is 106 GiB and
a float32 reference forward does not fit on helix in one piece.

## The tiny model

Layers `[linear, linear, linear, full] x 2` (the published 3:1 pattern), hidden
64, four hyper-connection streams (rank 16), 4 query and 2 key/value heads of
16 with half of each head rotated, DeltaNet with 2 key and 4 value heads of 16
and a sigmoid output gate, 8 experts top-2 of width 16 with a sigmoid-gated
shared expert of width 24, PLE on layer index 1 (1-based id 2) with 2-gram and
3-gram heads (2 each, 8 dims), a QSA indexer with 8 heads of 16, budget 8
tokens in blocks of 4, and a one-block vision tower that only fixes the
naming. Vocab 64, EOS 1, untied head.

Numbers deliberately unlike the published model, because each would otherwise
be an identity or a coincidence:

- `seed: 4321`, not the class default 1234, so a hardcoded hash seed moves the
  n-gram ids.
- `rms_norm_eps: 1e-5`, not 1e-6.
- `rope_theta: 250000`, not 1e7.
- `shared_expert_intermediate_size: 24`, not the routed width 16.
- `indexer_n_heads: 8`, not 4. A block's score is a sum of per-head ReLUs, and
  with random weights every head goes negative for some block often enough to
  tie the top-k boundary at zero. A tie leaves the choice to the
  implementation: with 2 heads, the reference's own cached decode picked a
  different block from its full forward. The generator measures the smallest
  gap between the last kept and first dropped visible block and refuses a
  fixture below 1e-3; this one has 0.0385.

The prompt is 24 random ids in 2..63 with EOS forced at position 9, so the
n-gram history resets inside the prompt.

## What the fixture proves about the reference itself

The generator refuses to write unless all three hold:

- The directory reloads through `from_pretrained` to identical logits (diff 0).
- Token-by-token decode through the reference cache matches the full forward
  (4.8e-8), so the compressed-key tail, the PLE token history and conv state,
  and the DeltaNet state are all carried correctly by the reference.
- With an unbounded indexer budget and the same weights, positions 0..10 are
  bit-identical and later positions differ (4.3e-3). That is the dense
  threshold: a query at position `p` sees `(p + 1) / 4` complete blocks, and
  while that is at most `8 / 4 = 2` the indexer selects every causal token. So
  `dense_positions` (11) gates a port without the indexer, and the rest gate
  the indexer.

## Contents of `tiny.json`

All arrays are flat, row-major, rounded to 8 significant digits.

| key | contents |
| --- | --- |
| `embedding_streams` | `[24, 4 * 64]`: the embedding repeated over the four streams, the first layer's input |
| `layers[l]` | `[24, 256]`: the streams leaving layer `l` |
| `ple` | `[24, 256]`: the PLE output added to the streams at layer index 1, before its attention hyper-connection |
| `hc_in[2l]`, `hc_in[2l+1]` | the attention and MLP hyper-connections of layer `l`: `mixed [24, 64]` (the sublayer input) and `inject [24, 4]` |
| `mlp[l]` | `[24, 64]`: the MoE block output; its input is `hc_in[2l+1].mixed` |
| `routers[l]` | `logits [24, 8]`, softmax-renormalised `weights [24, 2]`, `indices [24, 2]` |
| `indexer[]` | per full layer, `indices [24, 11]`: the reference's selected key positions per query, `-1` padded (budget 8 plus up to 3 tail tokens) |
| `final_mix` | `[24, 64]`: the final hyper-connection mixer output, which feeds the head with no norm in between |
| `logits` | `[24, 64]` |
| `config`, `dense_positions`, `indexer_selection_margin`, `perturbed` | what the Rust side derives, and the provenance numbers above |

## Perturbation

The reference initialises every (1 + w) RMSNorm weight to 0, the DeltaNet
gated norm and `dt_bias` to 1, and the PLE conv to 0. A fixture built on that
cannot see a dropped norm weight, a missing `1 +`, or a missing conv. After
initialisation, from a separate seed, 41 text tensors get additive noise: every
`*norm.weight` and every other tensor whose elements are all equal, at 0.1, and
the PLE conv at 0.3. The list is `perturbed` in `tiny.json`: the 17
hyper-connection `hc_norm` weights, 6 DeltaNet `norm` and 6 `dt_bias`, the
attention and indexer q/k norms (8), and the PLE conv and three PLE norms.
Nothing else changes.

## Naming

`tiny-model/` uses the published checkpoint's naming, which differs from what
`save_pretrained` writes in two places, both taken from the published
safetensors headers:

- Routed experts are stacked: `mlp.experts.gate_up_proj [E, 2I, H]` with the
  gate in rows `0..I` and the up projection in `I..2I`, and
  `mlp.experts.down_proj [E, H, I]`, both without a `.weight` suffix.
  `conversion_mapping.py` describes per-expert tensors; the published file
  does not use them.
- The n-gram table is split row-wise into `split_ngram_parts` (4 here, 128
  published) equal `ngram_embedding.shard_N.weight` tensors.

The I64 buffers `layer_multipliers`, `ngram_heads_vocab_sizes` and
`ngram_heads_offsets` are in the checkpoint and pack as `i64`; the loader
should derive them from the config and check against these.

## What the fixture cannot see

- Long-context behaviour of the indexer at the published budget (2048 tokens,
  512 blocks); the tiny budget exercises the same selection at 2 blocks.
- Padding and packed sequences: one unpadded sequence only.
- Vision and M-RoPE sections: text-only positions make interleaved M-RoPE
  plain partial rope (checked exactly on this config), so the sections are
  never exercised.
- The MTP block, which the reference skips on load.
- BF16 rounding of the published weights.

## Regenerating

```sh
/work/models/ref-venv-main/bin/python -I oracle/qwen4_moe/gen_tiny.py
mantle pack --input oracle/qwen4_moe/tiny-model --output oracle/qwen4_moe/tiny-model/tiny.mcf --dedup
```

Regenerating is deliberate: rerun the gates, read the diff, update the numbers
here.

## Real-checkpoint layer-major driver (`real_parity.py`)

`real_parity.py` runs the published 105.8 GiB checkpoint in `float32` on a
62 GiB host by building `Qwen4MoeForConditionalGeneration` on the `meta` device
and materialising one decoder layer at a time (~3 GiB in `float32`) over a
37-token teacher-forced sequence (dense-exact QSA, well under position 2,050).

- **PLE table stays on storage.** The 128 `ngram_embedding.shard_N.weight`
  tensors (38.1 GiB) are backed by mmap-ed `safetensors.safe_open(...,
  device="cpu")` slices; only the requested rows are read and upcast from BF16
  to F32. Because BF16-to-F32 widening is exact, the gathered embedding rows
  are bit-identical to loading the full table in F32.
- **Proof on `tiny-model`.** Running the same layer-major driver on
  `tiny-model` (`--tiny`) reproduces `tiny.json`'s per-layer stream outputs,
  router selections/weights, and all 24 positions' logits within `7.451e-09`
  (tol `1.0e-06`).

```sh
/work/models/ref-venv-main/bin/python -I oracle/qwen4_moe/real_parity.py --tiny
/work/models/ref-venv-main/bin/python -I oracle/qwen4_moe/real_parity.py
```
