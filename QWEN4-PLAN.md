# Qwen4 MoE requirements and plan

Written 2026-12-08. The reference is transformers `main` at `e021188`
(5.27.0.dev0): `models/qwen4_moe` is a thin subclass of `models/qwen4_exp`,
whose `modular_qwen4_exp.py` holds the arithmetic. The checkpoint says
`transformers_version: 5.26.0.dev0`. `/work/models/ref-venv` (5.22.2) has
`qwen4_exp` but an older revision (about 1,000 changed lines, including the
indexer and the conv helpers), so the runnable reference is
`/work/models/ref-venv-main`. llama.cpp maps every Qwen4 class to its
`qwen4exp` arch (`src/models/qwen4exp.cpp`, merged as #33626).

## The checkpoint

`/work/models/hf_repos/Qwen4-35B-A3B`: 33 shards, 105.8 GiB, 1,466 tensors,
all BF16 apart from three I64 buffers. `model_type` `qwen4_moe`, architecture
`Qwen4MoeForConditionalGeneration`, text config nested under `text_config`,
text tensors under `model.language_model.`.

| Part | Tensors | Size (BF16) |
| --- | --- | --- |
| Routed experts, 40 layers x 256 | stacked `gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]` | 60.0 GiB |
| PLE n-gram table, layer index 1 only | 128 shards `[1250028, 128]` | 38.1 GiB |
| Embedding and untied head | `[248320, 2048]` each | 1.9 GiB |
| Trunk (DeltaNet, attention, hyper-connections, shared experts, routers) | | about 3.4 GiB |
| MTP block (one layer with its own 256 experts) | `mtp.*` | about 1.9 GiB |
| Vision tower (Qwen3-VL ViT, 27 blocks) | 333 `model.visual.*` | under 1 GiB |

On-disk expert layout differs from `conversion_mapping.py`, which describes
per-expert `gate_proj/up_proj/down_proj`: the file stores them stacked and
fused. The file wins. `gate_up_proj` is split by `chunk(2, dim=-1)` on each
expert's output, so rows `0..512` are the gate and `512..1024` the up
projection: contiguous halves, not Mantle's `Interleaved` even/odd rows.

## Text config

hidden 2048; 40 layers, `layer_types` 3 x `linear_attention` then 1 x
`full_attention` (the class rewrites `full_attention` to `indexed_attention`);
attention 16 q heads, 2 kv heads, head_dim 256, partial rotary 0.25 (64 dims),
interleaved M-RoPE sections `[11, 11, 10]`, theta 1e7; DeltaNet 16 key heads
x 128, 32 value heads x 128, conv kernel 4; 256 experts, top 8,
`moe_intermediate_size` 512, one shared expert of 512; `hc_count` 4,
`hc_lowrank` 256; PLE on 1-based layer 2, `ngram_size` 3, 8 heads per n-gram,
`ple_embed_dim` 2048, conv kernel 4 with dilation 3, base 10,000,000,
divisor 512, 128 shards, seed from the class default 1234; QSA indexer 4
heads x 128, one key head, budget 2048 tokens, compress ratio 4;
`output_gate_type` sigmoid; `rms_norm_eps` 1e-6; vocab 248,320, untied.

## The arithmetic, step by step

Every `Qwen4ExpTextRMSNorm` is the Qwen3.5 norm: f32, `x * rsqrt(mean(x^2) + eps)
* (1 + w)`, optionally over groups of `hidden_size`. The DeltaNet output norm is
`Qwen3NextRMSNormGated`: plain `w`, norm then gate, and the gate activation is
`output_gate_type`, **sigmoid** here, not SiLU.

| Step | Reference | Mantle today |
| --- | --- | --- |
| Embed | `embed_tokens`, then repeat to `[hc_count * hidden]` (4 identical streams) | embed exists; streams new |
| PLE (layer index 1, before the attention mixer) | n-gram ids from the token history (below); embed 16 x 128 rows; `key = norm_key(key_proj(e))` grouped per stream; `value = value_proj(e)`; `gate = sum(key * norm_query(h)) / sqrt(hidden)` per stream; `gate = sign(g) * sqrt(max(abs(g), 1e-6))`; `gv = sigmoid(gate) * value` per stream; `out = gv + silu(dilated depthwise conv(norm_conv(gv)))`; `h += out` | new |
| Hyper-connection in (per sublayer) | `n = hc_norm(h)` grouped per stream; `w = sigmoid(up(silu(down(n) / hc_count)))` as `[4, hidden]`; `x = mean over streams of w * n`; `inject = 2 * sigmoid(block_inject(n) / hc_count)` `[4]` | new |
| Mixer, linear layers | Qwen3.5 GatedDeltaNet, output norm gate = sigmoid | exists (SiLU gate only) |
| Mixer, full layers | Qwen3.5 gated attention: `q_proj` yields q and gate per head, (1+w) q/k norms, partial M-RoPE, then attention over the indexer's selected keys, `out * sigmoid(gate)`, `o_proj` | dense gated attention exists; selection new |
| Hyper-connection out | `h = h + sublayer_out (x) inject`, so stream s gains `inject[s] * out` | new |
| MLP | softmax over 256 logits in f32, top 8, renormalise; experts `silu(gate) * up`, down; shared expert scaled by `sigmoid(shared_expert_gate(x))` | softmax router, stacked-halves layout and gated shared expert new |
| Final | `hyper_connection_mixer` (no `block_inject`) gives `x`; **no final norm**; `lm_head` | new |

There are no `input_layernorm` or `post_attention_layernorm` tensors: the
`hc_norm` inside each hyper-connection replaces both.

### QSA selection, and why dense attention is exact up to 2,051 tokens

The indexer scores compressed key blocks of 4 tokens and keeps the top
`budget / ratio = 512` *complete* blocks that are causally visible to the
query, plus the query's own unfinished block (up to 3 tokens) outside the
budget (`select_compression_indices`, `include_tail=True`). A query at
position `p` has `(p + 1) / 4` complete blocks. While that is at most 512, every
causal token is selected, so plain causal attention is the same computation.
For positions `p <= 2050` the indexer changes nothing, and its scores only
rank. Past that, attention is sparse and the indexer is required for parity.

Indexer arithmetic, for when it is needed: `index_qk_proj` gives 4 query heads
and 1 key head of 128; queries get a (1+w) norm and the attention's partial
rope; raw keys are grouped by 4 along with their cos/sin, each group is
`k_layernorm(mean(keys))` roped with the group's *first* position; scores are
`sum over heads of relu(q . k) / sqrt(128)`; top 512 groups by score.

### PLE n-gram ids

For n-gram order `n` in 2..3 and 8 heads each (16 heads), with `t[-j]` the
token `j` back in the same EOS-delimited segment (EOS id 248044 when the
history is shorter or crosses an EOS): `mixed = t[0]*m0 ^ t[-1]*m1 [^ t[-2]*m2]`
with wrapping i64 products, `id = mixed mod vocab_h + offset_h`. The
multipliers come from splitmix64 of `seed + 10007 * ple_layer_index`, the head
vocab sizes are the successive primes after `ngram_vocab_size_base - 1`, and
offsets are their running sum; the three are also stored as I64 buffers, which
the loader should derive and then check against, not trust. Total rows
160,003,584, padded to a multiple of 512, split into 128 equal shards, so row
`r` lives in shard `r / 1250028`. The PLE state across tokens is the last two
token ids and the conv tail of `(4 - 1) * 3 = 9` positions x 8192 channels.

## What fits where

Per token the model reads 8 of 256 experts per layer (about 1.0 B parameters
across 40 layers), the trunk and shared experts (about 1.8 B), and 16 rows of
128 from the PLE table: **4 KiB of a 38 GiB table**. The table is the clearest
case yet for not loading something: it should stay mapped (or read with
`read_at`) on storage and never enter VRAM or even RAM.

| Placement | Resident | Notes |
| --- | --- | --- |
| BF16, CPU (helix, 62 GiB RAM) | 67 GiB without PLE | does not fit; only usable streaming experts |
| 4-bit experts, BF16 trunk, PLE on disk | about 20 GiB RAM | fits helix and carina (47 GiB) |
| Same on carina's 3060 | trunk, attention/DeltaNet state and KV on device (about 4 GiB), experts in host RAM | the `host_routed_experts` path that LFM2.5 already uses |

## Mantle gaps, by mechanism

Shared, parameterised additions (each with an ops-tier test):

1. **Router score `Softmax`** with top-k renormalisation (f32 softmax, as the
   reference). Today `RouterScore` is sigmoid only.
2. **`MoEExpertLayout::StackedHalves`**: stacked `[E, 2I, H]` gate/up with the
   gate in the first half, plus the stacked `[E, H, I]` down. Same storage as
   `Interleaved`, different row map.
3. **Gated shared expert**: an optional `[1, hidden]` gate on `MoEShared`,
   output scaled by `sigmoid(gate . x)`.
4. **Gated RMSNorm activation**: `rms_norm_gated` takes the activation
   (SiLU or sigmoid) instead of hard-coding SiLU.
5. **Grouped (1+w) RMSNorm** over `hc_count` groups of `hidden`.
6. **Hyper-connection block** (`hc_in`, `hc_out`) as an op over `[streams,
   hidden]`; generic in `hc_count`, nothing Qwen-specific in it.
7. **Dilated causal depthwise conv** with SiLU (the existing short conv has
   dilation 1).
8. **Interleaved partial M-RoPE** needs nothing for text: with the three
   position rows equal it is ordinary NeoX-layout partial rope over the first
   `head_dim * partial_rotary_factor` dims (64 here). Measured on the tiny
   config: cos and sin match the plain formula exactly. The sections matter
   only once vision lands.

Model-specific (spec, loader, a forward driver in `engine/src/qwen4.rs` that
consumes the shared `Instance`, as `inkling.rs` does):

9. Spec `qwen4_moe` composed from `qwen35_spec()`, with hyper-connection, PLE
   and indexer names as optional mechanism-named blocks; config fields and
   detection for `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, and the HF class
   names (substring order: `qwen4_moe` and `qwen4_exp` before any `qwen4`).
10. PLE: n-gram hashing, sharded-table row lookup without concatenation, its
    two-token and conv state in the session.
11. QSA indexer and compressed key cache, selection, and attention over the
    selected rows (the decode and prefill attention ops take an index list).
12. **nq4 stacked experts. Done.** A rank-3 nq4 payload is coded row by
    row over `[experts * rows, cols]`, so `StackedMat::Quant` keeps it mapped
    and one expert is a row range decoded in the matvec, exactly what that
    expert alone as a rank-2 nq4 matrix gives. The batched MoE path falls
    back per position to the same kernel. `app/tests/qwen4_nq4_experts.rs`
    quantises the tiny container's gate/up stacks with `mantle quantize`:
    logits 1.6e-4 from the reference against 4.5e-8 in float32.
    `quantize --calibration` still codes rank-3 stacks without GPTQ.

## Workstreams and gates

**Q1. Tiny oracle. Done.** `oracle/qwen4_moe/` (see its README): a random
8-layer `Qwen4MoeForConditionalGeneration` in the published naming (stacked
experts, sharded n-gram table), packed to `tiny-model/tiny.mcf`. Positions
0..10 are dense-exact, 11..23 need the indexer.

**Q2. Shared ops 1 to 7. Done.** Each is gated in its own crate with a
discrimination assert. Softmax routing, the grouped norm, `GateActivation`,
`causal_conv_step` (dilated) and the stream-mixer steps (`ops/src/streams.rs`;
the caller runs the three matvecs) are in `mantle-ops`. Halves rows, the shared
output gate and the DeltaNet sigmoid gate are runtime fields
(`StackedRows`, `MoEShared::output_gate`, `DeltaNetLayer::output_gate`); the
device refuses all three. The residual form is a type (`Residual`,
`HeadInput`), so streams have a place on `Layer` and `Instance`.

**Q3. Spec, config, loader** through the shared path; the tiny MCF loads
with every tensor accounted for. Config, detection, `qwen4_moe_spec` and its
inventory are in (`model/src/qwen4.rs`); `engine/tests/qwen4_inventory.rs`
matches the tiny and the published checkpoints' text tensors exactly, by name
and shape. The inventory reads the spec's own name templates. The loader
builds the `Instance` (`engine/tests/qwen4_load.rs`): stream mixers, the
n-gram block with its hash buffers checked against the config, indexers on
the attention layers, and the one-centred norms shifted at load. The shared
decoder, prefill and device refuse streams by name, so a run fails cleanly
until Q4's driver exists. Done.

**Q4. Dense driver.** Hyper-connections, DeltaNet, dense gated attention, MoE,
PLE, final mixer. Gate: tiny fixture at sequence lengths under the indexer
threshold, per layer and logits, f32 tolerance.

Landed in the shared decoder, not a separate driver: `forward/streams.rs`
reads each sublayer's input from the streams into the same scratch a norm
fills, and writes its output back, so DeltaNet, attention and the routed
block are the shared ones. The n-gram block adds into the streams before
layer 1 reads them. `engine/tests/qwen4_parity.rs`: every stream row, every
routed output and the logits at positions 0..10 within 3.6e-7 (bound 2e-6),
against 0.12 for the neighbouring position and 3.2e-4 for a skipped layer;
prefill after a reset lands on the same logits. Before the context cap, the
dense run past the threshold sat 4.271e-3 from the reference, exactly the
fixture's own dense-versus-indexed figure.

The fixture exposed a shared DeltaNet bug: with more value than key heads,
the CPU token path L2-normalised each key head once per value head. The
epsilon makes a second pass move a key whose squared norm is near 1e-6; the
tiny model's are about 7e-6, the published model's far larger. Fixed by
normalising each key head once; the device path already did. Done.

**Q5. QSA.** Indexer, compressed cache, selected attention. Gate: tiny
fixture past the threshold, with the discrimination check that dense
attention fails it.

`forward/qsa.rs` runs in the shared attention: each position's raw indexer
key joins a block, a complete block is averaged, normalised, and rotated at
its first position, and past the threshold the query keeps the best
`budget / compress_ratio` blocks plus the incomplete block's tokens. The
selected rows are gathered from the layer cache in its own encoding
(`AttnCache::gather`) and the shared attention kernel reads them.
`qwen4_parity` now covers all 24 positions: every selection equals the
reference's, every capture within 3.6e-7, and the same weights with an
unbounded budget miss the sparse positions by 4.271e-3. Done.

**Q6. Real checkpoint. Done.**
- **Shipped container:** `/work/models/mcf/Qwen4-35B-A3B.nq4-32-q8.mcf`
  (`60.77 GiB`; `nq4-32` stacked experts `16.88 GiB`, `q8` trunk + `lm_head`
  `2.23 GiB`, routers / `shared_expert_gate` / embeddings / mmap-ed PLE `bf16`
  `41.64 GiB`) refreshed with `tokenizer-compat` via `mantle quantize --method
  keep --tokenizer-dir`; `mantle verify` passes full (`10` metadata sections,
  `3888/3888` TensorData chunks, root
  `blake3:501f904f67ce0a6210fd59bce1e57789d58c61117d972925bf1b720a45837771`,
  template `sha256:b5711e0f73c9cf59136b40c9faa2f746c707f238a18e3e94837268aad1`).
- **Smoke (`helix` CPU):** `"The capital of France is **Paris**."` (chat) and
  `" Paris. The capital of Germany is Berlin..."` (raw); Max RSS
  `9,768,952 KiB` (`9.32 GiB`, `27` prompt tok, `3.64` gen tok/s).
- **Tokenizer parity:** `tokenizer/tests/qwen4.rs` (2/2 pass against
  `ref-venv-main` `transformers` 5.27.0.dev0 across plain, multilingual, code,
  special tokens, rendered chat template, EOS `248044`).
- **Real BF16 parity:** `oracle/qwen4_moe/real_parity.py` (float32
  layer-major; `--tiny` diff `7.451e-09`) produced `real_greedy.json` across 37
  tokens. `engine/tests/qwen4_real_parity.rs` (`LAYER_TOL = 3e-5`): worst layer
  `rel_l2` `7.877e-6` (layer 39; layer 0 `4.413e-7`, vs `7.137e-1` wrong pos and
  `2.598e-1` skipped layer), `40/40` router top-8 sets (`max weight drift
  1.982e-6`), and `37/37` next-token argmax (`worst top-16 logit drift
  3.223e-4` vs `4.032e0` wrong pos).
- **Quant quality (`mantle compare`, 511 prose positions of `QWEN4-PLAN.md`):**
  mean KL `0.07131`, median KL `0.02175`, p99 KL `0.98151`, max KL `2.68864`,
  top-1 agreement `90.41%`, ref PPL `6.6486`, `nq4-32-q8` PPL `6.6029`.

**Q7. Device. Done.** Residual hyper-connection streams, DeltaNet sigmoid gate,
PLE n-gram injection, and full device QSA (`cub::DeviceTopK::MaxKeys` +
`DeviceRadixSort` + F16/Q8 KV gather) with `host_routed_experts: true` and
batched prefill across streams, PLE n-gram conv/gather, hybrid dense/sparse QSA,
and expert-grouped host `StackedMat::Quant` MoE (`matmat_quant_rows_serial`).
- **Tiny CUDA gate (`cuda/tests/qwen4_device.rs`, 24 tokens across QSA
  threshold):** dense residual `4.05e-5`, sparse QSA residual `1.49e-5`
  (dense-only diff `4.33e-2`, next pos `8.88e-1`), greedy argmax `24/24`; batched
  prefill `9.18e-6` (24-tok, dense diff `3.98e-2`), multi-chunk `1.41e-7`,
  prefill + decode `1.41e-7`.
- **Real CUDA gate (`cuda/tests/qwen4_real_device.rs`, carina RTX 3060 12 GiB,
  `KvDtype::F16`):**
  - Short 37 real tokens (`2d0f8f0`, `34.72s`, token-by-token + batched prefill):
    `Fast` `max_layer_l2 9.120e-3`, max residual `1.06e-1` (wrong pos `4.72e-1`),
    mean KL `0.0100` (wrong pos `11.6558`), argmax `36/37`, batched prefill
    (`chunks 1, chunk_rows 37`) `rel 8.39e-2` (wrong pos `7.32e-1`), KL `0.0244`
    (wrong pos `15.3449`), argmax `cpu=9284 prefill=9284`; `Exact` `max_layer_l2
    2.558e-2`, max residual `1.50e-1` (wrong pos `4.95e-1`), mean KL `0.0167`
    (wrong pos `11.6509`), argmax `35/37`, batched prefill `rel 8.38e-2` (wrong
    pos `7.31e-1`), KL `0.0251` (wrong pos `15.3050`), argmax `cpu=9284
    prefill=9284`.
  - Sparse QSA past threshold (2,060 tokens, checked 12 from pos 2,048,
    `0e09c21`, `Fast`): max residual `1.48e-1` (wrong pos `5.68e-1`), mean KL
    `0.0001` (wrong pos `17.6448`), argmax `12/12`.
- **Carina benchmarks** (commit `2d0f8f0` batched prefill, CUDA 13.5 binary
  `sha256:972b8972ef65f8286ef51ae10c8ac1f7b8cefcffc852f9f514722152b5552d5b`,
  `3.32 GiB` weights / `612` tensors on device, `17.04 GiB` experts on host,
  `11.54 GiB` free VRAM; prior non-batched `0e09c21` shown in parentheses):

| Run | Prompt | Decode | Context / KV | Max RSS | Speed (tok/s) |
| --- | --- | --- | --- | --- | --- |
| Mantle CPU (`-c 4096`) | 541 tok | 64 tok | — | 15.61 GiB | `4.74` prompt / `4.02` gen |
| Mantle CUDA F16 KV (`-c 4096`) | 541 tok | 64 tok | 85 MiB KV, 6.6 MiB scratch | 17.22 GiB | `65.32` prompt (was `11.63`) / `10.33` gen (was `9.91`) |
| Mantle CUDA Q8 KV (`-c 4096 --cache-type q8`) | 541 tok | 64 tok | 50 MiB KV, 4.8 MiB scratch | 17.23 GiB | `69.88` prompt (was `11.20`) / `11.37` gen (was `7.12`) |
| Mantle CUDA sparse QSA (`-c 8192`) | 2,211 tok | 32 tok | 170 MiB KV, 6.6 MiB scratch | 20.36 GiB | `62.11` prompt (was `9.33`) / `8.91` gen (was `9.21`) |
| `llama-bench` (`UD-IQ2_XXS`, `-ncmoe 40 -fa 1`) | 512 tok | 64 tok | 21.78 GiB GGUF | — | `pp512: 156.13 ± 7.02` / `tg64: 20.00 ± 0.56` |

Note on the yardstick: `llama.cpp` (`a4e5552dbb`) runs a smaller ~2.06 bpw
`UD-IQ2_XXS` GGUF (`21.78 GiB`), whereas Mantle runs the `60.77 GiB`
`nq4-32-q8` container (`16.88 GiB` `nq4-32` experts in host RAM) with host-routed
expert-grouped MoE prefill (`5.6x`–`6.7x` faster than token-by-token prefill).

Out of scope until asked: the MTP block (speculative decoding) and the vision
tower. Both load-skip cleanly by name.

## Open decisions

- Whether PLE rows stay BF16 on storage or get an 8-bit copy. The table is
  read 4 KiB per token, so BF16 on disk costs nothing measurable; quantising
  it only saves disk.
- Experts are nq4-32 (decided). 32.2 B expert parameters come to 16.9 GiB
  at nq4-32, against 16.0 GiB at nq4-64 and 15.5 GiB at nq4-128. All fit;
  the levels are fitted to 32-element blocks, and the other nq4 models in
  `/work/models/mcf` are nq4-32.
