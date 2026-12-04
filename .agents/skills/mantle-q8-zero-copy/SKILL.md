---
name: mantle-q8-zero-copy
description: Understand and extend the q8 (and other non-4-bit quantized) weight path in Mantle, including the int8 quant cache, why a q8 model used twice its file size in memory, how to read quantized weights from the mapping in place, and what still depends on the resident copy. Use when asked about memory use, RSS, heap, load time, the quant cache, build_quant_cache, cache_q8, uncached quantized matvec, or a q8 model that is slow to load or slow at prefill.
---

# The q8 weight path, and the copy that was removed

## What was wrong

`rust/engine/src/loader.rs` built an int8 "quant cache" for every quantized dtype
that is not a packed 4-bit family (`quant_cache_wanted`). `build_quant_cache`
(`rust/gemm/src/quant.rs:104`) decodes the on-disk blocks into a heap `Vec<i8>` plus
f32 block scales. The heap therefore held a full private copy of the model on top of
the mapping, and the mapping pages were re-read anyway.

Measured with `mem_report` after 8 decode tokens:

| model (file) | arm | RSS | heap (anonymous) |
|---|---|---|---|
| LFM3-1.7B.q8 (1.86 GB) | `--cache-q8` | 3.99 GB | 2.19 GB |
| | on disk | 1.80 GB | 0.01 GB |
| gemma-4-E2B-it.q8 (5.49 GB) | `--cache-q8` | 10.38 GB | 5.56 GB |
| | on disk | 2.38 GB | 0.01 GB |
| Qwen3-0.6B.k4 (0.42 GB) | either | 0.45 GB | 0.22 GB (the 4-bit repack) |

The k4 row is expected: the repack is about a third of the file and the packed
kernels need it. `q8` was the outlier.

## Why reading it in place is bit-identical

The Family::Q on-disk layout (`rust/gemm/src/layout.rs`) is, per row, `blocks * 32`
contiguous int8 followed by `blocks` f16 scales, and the scale region is
`rows * blocks` f16 contiguous. That is exactly the arrangement `matvec_cached`
already folds, with only the scale width differing. `fp16_to_f32` is exact and the
fold order is block order, so the products are the same numbers in the same order.

Proved, not assumed: LFM3-1.7B.q8 and gemma-4-E2B-it.q8 both report
`bit-identical true max|delta| 0.000e0` between the two arms, through `forward_token`
and, via the logits hash from `mem_report --prefill`, through the batched prefill too.

## The mechanism in the tree

- `LoadOptions::cache_q8` (default `false`) in `rust/engine/src/loader.rs` with the
  trade-off documented on the field.
- `rust/kernels/src/quant.rs` has `WScales::{F32, F16}` and one kernel body
  `matvec_with` behind both, so the cached and on-disk paths cannot drift.
- `rust/engine/src/forward.rs` `matvec` handles `Weight::QuantRaw` for a non-packed4
  dtype: it takes the layout, borrows the int8 blocks with `bytes_as_i8`, borrows the
  f16 scales with `bytes_as_u16`, quantises the activation once and calls
  `parallel::quant_matvec(.., WScales::F16(scales), ..)`. `quant_blocks_of` returns
  `cols/32` for that case so the activation scratch is sized.
- The f16 decoder is duplicated into `kernels::quant::fp16_to_f32` to keep the format
  crate out of the kernel crate's runtime deps; a test walks all 65536 patterns
  against `mcf::fp16_to_f32` and the crate takes `mcf` as a dev-dependency only.
- `QuantLayout` derives `Copy` so a group of matrices can hold one layout each.

## Speed, measured

- Decode: neutral to slightly faster, because 2 bytes per block of scales replace 4.
  LFM3-1.7B.q8 53.489 to 52.841 ms/token, gemma-4-E2B-it.q8 78.304 to 76.743 (min of
  5 alternating pairs).
- Prefill: level. The batched int8 GEMM (`rust/gemm/src/quant.rs`) takes an
  `Int8Weights` source, either the resident cache (f32 scales) or `raw_q8` (the
  payload viewed in place, f16 scales widened per row into a `blocks`-long scratch).
  `can_batch_quant` admits raw q8. LFM3-1.7B.q8 at 256 tokens: 108.5 raw vs 107.6
  cached tok/s, same logits hash. Before this it fell back to the dense GEMM at
  40 tok/s. Gate: `raw_q8_matches_cached_q8` in the gemm lib tests.

## Who still needs the resident copy

`rust/cuda/src/device.rs` uploads the int8 cache to the device and rejects raw quant
dtypes that are not q4 or k4, so it sets `cache_q8: true` when it loads. Its tests use
LFM3-1.7B.q8.mcf. Do not flip that off without porting the device kernels.

## Do not

- Do not assume an on-disk read changes results. It does not, so use the bit-identity
  gate (`greedy_dump compare`) before falling back to a logit-delta contract.
- Do not widen scales into a heap f32 array "to keep it simple": that is 12.5% of the
  weight bytes for q8 and buys nothing, `WScales::F16` already exists.
- Do not remove `cache_q8` from the CUDA loader options.
- Do not size the activation quant scratch from the cache only; `quant_blocks_of`
  must answer for the raw layout too or the matvec errors with "activation quant
  scratch too small".
