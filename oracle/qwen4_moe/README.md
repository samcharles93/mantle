# Qwen4 MoE fixtures

Two parity tiers:

- `tiny.json` + `tiny-model/tiny.mcf`: a random 8-layer `Qwen4MoeConfig` run
  in float32 on a 24-token prompt by `gen_tiny.py`, with transformers
  5.27.0.dev0 (`main` at `e021188`, installed in `/work/models/ref-venv-main`;
  5.22.2 in `ref-venv` predates the indexer and conv changes).
- `Qwen4-35B-A3B.real_greedy.json` (generated outside git in `$MANTLE_MCF_DIR`,
  default `/work/models/mcf`, beside `Qwen4-35B-A3B.mcf`): layer-major float32
  reference captures from the published 105.8 GiB `Qwen4-35B-A3B` checkpoint
  (`real_parity.py`) across a 37-token teacher-forced sequence (`REAL_IDS`).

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

## The prediction block (`mtp.*`)

`gen_mtp.py` adds the 31 tensors of Qwen4's prediction block to the same
directory, at the published names: the two input norms and two projections
whose sum mixes the next token's embedding with the trunk's residual, one
full-attention QSA block, and the mixer that reduces the block's streams before
the shared head. The block carries no embedding and no output projection, so
they do not appear. Its values are copied from the fixture's own last
full-attention layer, except the two projections which are seeded noise: this
fixture pins the names, the shapes and the load path, not the arithmetic.

The block's own forward has no reference in this tree. The transformers Qwen4
model skips `mtp.*` on load (`_keys_to_ignore_on_load_unexpected`) and implements
no head, so a drafter port is gated against llama.cpp's `graph_mtp`
(`src/models/qwen4exp.cpp`) and hand-derived equations, never against a saved
reference here.

The equations, read from that graph (one block, `h` from the trunk's last layer
taken *before* its final mixer, never after):

```
h_norm = rms(h, hnorm)                 # one RMS over hc*hidden, not one per stream
e_norm = rms(embed(token), enorm)      # [hidden], repeated across the streams
res_hc = fc_embedding(e_norm) + fc_hidden(h_norm)   # per stream; the reference's
                                                    # fused eh_proj, unfused here
res_hc = hc_combine(res_hc, attn(hc_mix(res_hc, hc_attn)),  hc_attn.inject)
res_hc = hc_combine(res_hc, ffn(hc_mix(res_hc,  hc_ffn)),   hc_ffn.inject)
logits = lm_head(hc_mix(res_hc, nextn.hc_head))     # head mixer has no inject
```

The block's residual starts at `res_hc` above, not at the trunk's state, and the
next draft step reads the block's own `res_hc` as its `h`.

Run `gen_mtp.py` before packing, or the container loads without a block and
`--mtp` fails naming the first missing tensor:

```sh
python3 oracle/qwen4_moe/gen_mtp.py
mantle pack oracle/qwen4_moe/tiny-model oracle/qwen4_moe/tiny-model/tiny.mcf
```

## What the fixture cannot see

- Long-context behaviour of the indexer at the published budget (2048 tokens,
  512 blocks); the tiny budget exercises the same selection at 2 blocks.
- Padding and packed sequences: one unpadded sequence only.
- Vision and M-RoPE sections: text-only positions make interleaved M-RoPE
  plain partial rope (checked exactly on this config), so the sections are
  never exercised.
- The prediction block's arithmetic: `mtp.*` loads and is shape-checked here,
  but the reference skips it and nothing in this tree computes it.
- BF16 rounding of the published weights.

## Regenerating

```sh
/work/models/ref-venv-main/bin/python -I oracle/qwen4_moe/gen_tiny.py
python3 oracle/qwen4_moe/gen_mtp.py
mantle pack oracle/qwen4_moe/tiny-model oracle/qwen4_moe/tiny-model/tiny.mcf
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

Measured real-checkpoint parity against `Qwen4-35B-A3B.real_greedy.json`:

- **BF16 CPU (`Qwen4-35B-A3B.mcf`, `engine/tests/qwen4_real_parity.rs`)**: worst
  layer `rel_l2` `7.877e-6` (layer 39; `4.413e-7` at layer 0, vs `7.137e-1`
  wrong position and `2.598e-1` skipped layer), `40/40` router top-8 sets
  gated (`max weight drift 1.982e-6`), and `37/37` next-token argmax agreed
  (`worst top-16 logit drift 3.223e-4` vs `4.032e0` wrong position).
- **Shipped quant (`Qwen4-35B-A3B.nq4-32-q8.mcf` vs `Qwen4-35B-A3B.mcf`,
  `mantle compare` over 511 prose positions)**: mean KL `0.07131`, median KL
  `0.02175`, p99 KL `0.98151`, max KL `2.68864`, top-1 agreement `90.41%`,
  ref PPL `6.6486`, quant PPL `6.6029`.
- **CUDA vs CPU on `Qwen4-35B-A3B.nq4-32-q8.mcf`
  (`cuda/tests/qwen4_real_device.rs`, RTX 3060 12 GiB, `host_routed_experts`,
  `KvDtype::F16`)**:
  - Short 37 tokens (`Int8Decode::Fast`): `max_layer_l2 9.120e-3`, max
    residual `1.06e-1` (wrong pos `4.72e-1`), mean KL `0.0100` (wrong pos
    `11.6558`), argmax `36/37`.
  - Sparse QSA past threshold (2,060 tokens, checked 12 from pos 2,048,
    `Int8Decode::Fast`): max residual `1.48e-1` (wrong pos `5.68e-1`), mean KL
    `0.0001` (wrong pos `17.6448`), argmax `12/12`.
