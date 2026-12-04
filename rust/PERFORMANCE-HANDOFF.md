# Performance handoff

Written 2026-12-03 for the incoming coordinator; numbers refreshed after the
split decode attention (`1fad8af`, merged as `34e1004`). `main` is at `34e1004`.
The gate was last run green on `1fad8af` before the merge, so re-run it on the
merged tree before trusting anything here.

Read `AGENTS.md`, `rust/AGENTS.md` and `rust/MAP.md` first. This document is the
optimisation state, not the project state.

## The gate

`just check` is the gate: rustfmt, clippy `-D warnings` on the workspace and the
cuda crate, the crate-layering check, the duplicate check, the TODO check, and
the default test tier. `just check-cuda` is the device tier and is not covered by
`check`. `just test-full` is the Go-parity tier.

Never report a gate result you did not produce on that exact tree. The cuda crate
is outside the workspace (`exclude = ["cuda"]`), so a green `just check` says
nothing about `rust/cuda`.

Build the profile you measure: `just build-cuda` for device numbers. A plain
`cargo build --release` produces a CPU-only binary. `run` now warns in that case
under `--backend auto`, but the warning is newer than most of the numbers in
circulation.

## Current numbers

Device, granite-4.2-3B.k4, ms per token, 40 layers, f16 KV (`MANTLE_PROFILE=1`).
Measured before the split decode attention, so the attention rows are stale. The
matvec and ffn rows still hold.

| phase | ctx 634 | ctx 2480 |
| --- | ---: | ---: |
| whole step | 50.97 | 155.16 |
| attention block | 75.5% | 91.9% |
| attention heads alone | 67.3% | 89.1% |
| every weight matvec | 24.0% | 6.7% |
| ffn block | 10.32 | 10.42 |

The matvec path does not degrade with context. Attention ate everything; the next
two tables are what it costs now.

End-to-end decode, greedy, interleaved A/B, binaries named
(`mantle-cuda-baseline-8720492` against `mantle-cuda-merged`):

| model / KV | prompt tokens | before | after |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B f16 | 1501 | 17.7 | 172.5 |
| Qwen3-0.6B f16 | 3501 | 7.86 | 124.7 |
| Qwen3-0.6B f16 | 7001 | 3.98 | 83.8 |
| Qwen3-0.6B q8 | 1501 | 20.19 | 152.17 |
| Qwen3-0.6B q8 | 3501 | 9.13 | 103.32 |
| granite-4.2-3B f16 | 1501 | 10.07 | 40.71 |

`attn heads` on Qwen3-0.6B at 1501 went from 92.2% of the decode step to 46.9%.
Attention is still the top cost, now against a step that is 9.7x shorter.

Decode attention in isolation, per launch, cache 8192, the two geometries this
corpus reaches:

| geometry | before | after | note |
| --- | ---: | ---: | --- |
| hd128 16/8 f16 | 10193.5 us | 287.9 us | ~60% of 192 GB/s |
| hd64 40/8 f16 | 11081.5 us | 1206.2 us | granite geometry, 9x |
| hd128 16/8 q8 | not measured | 407 us | one kernel body serves f16 and q8 |

Below about one KV chunk the launch stays single-pass, so short context pays no
reduce kernel.

## Why decode attention used to cost 1.34 us per position

Historical, kept because the numbers above only make sense against it.
`attention_inner_f16_cache_f32_kernel` (`softmax.cu:987`) ran one block per query
head, 64 of 256 threads carrying data, and each position paid a 64-element dot
through an 11-barrier tree plus a global read-modify-write of the output row. Flat
1.34 us per position above 1024, knee at 512-1024 (2 MB L2 against a 5-10 MB
working set). The pre-split sweep at contexts 128 / 512 / 1024 was 142-184 / 557 /
1376 us at 4-5% of the card; those rows were not re-measured after the rewrite.

CPU, Inkling-2-Mini, native NVFP4/MXFP8 experts decoded in place:

- routed block: 196.7 ms of a ~430 ms token, 48 calls/token (24 layers x 2).
- prefill 26 tokens: 3.16 s warm, 13.7 s cold. The cold cost is page faults on the
  18.8 GiB mapping: a small prompt touches nearly all 128 experts per layer, so
  the first pass faults in roughly 34 GB.

Synthetic kernel bench, 2304x1152 per expert matvec
(`cargo test --release -p mantle-engine --lib bench_native_expert_matvec -- --ignored --nocapture`):
NVFP4 95.9 us, MXFP8 152.0 us, so ~18% of AVX2 FMA peak and ~15 GB/s of the ~50
GB/s available. This CPU has `avx_vnni`.

Qwen3.5 (CPU only, see barriers): 0.8B 18.42 gen / 18.95 prompt tok/s, 2B.k4
21.05 / 21.43.

## Barriers, ordered

1. **Decode attention is still 46.9% of a token** at 1501 on Qwen3-0.6B, against
   92.2% before the split (`1fad8af`). The kernel is now one warp per (head, KV
   chunk) with the scan split into chunks merged by a reduce kernel, GQA groups
   reading each K/V row from L1. Two knobs in it are load-bearing and commented
   as such: `__launch_bounds__` pinning 12 blocks/SM (without it, 56 registers
   cost a third of the warps and 1.4x time at hd128), and a 2-way unroll of the
   position loop so two loads stay outstanding. The remaining gap is geometry,
   not the scan: **hd64 gains 9x where hd128 gains 35x**, because the 32-lane
   reduction is amortised over two dims per lane at head_dim 64 instead of four.
   Sub-warp splits close that and are not in this change. Do it against the
   differential harness in `rust/cuda/tests/decode_split.rs`, which already
   checks split against unsplit at the kernel level.
2. **CPU native expert matvec.** 196.7 ms of a 430 ms token at ~18% of FMA peak.
   The lever is int8 with AVX-VNNI (4 MACs per instruction against 1 f32 FMA).
   It requires quantising activations per 16-value block, so results change
   slightly and it needs a stated numeric bound before it becomes the default,
   in the shape of ADR-010. Keep the f32 path selectable.
3. **Qwen3.5 has no device path at all.** The device loader rejects `DeltaNet
   block`, so every qwen3.5 number is a CPU number. `deltanet_l2norm.cu` and
   `deltanet_recurrent.cu` are in the tree but nothing wires them. Sizing has not
   been done; treat it as a feature.
4. **Qwen3.5 `in_proj_a` quantises to k4 with bit-identical logits.** Cause found:
   the DeltaNet decay is `exp(-exp(a_log) * softplus(a + dt_bias))`
   (`forward.rs:2785`), which underflows to exactly 0 for the trained operating
   point, so the state is multiplied by zero and every perturbation is annihilated.
   Real but context-dependent. The count that settles it is per delta layer:
   `<saturated>/<total> heads decayed to exactly 0.0 at positions <first..last>`,
   whole-tensor verdict only (all heads means the tensor is free to quantise),
   surfaced through `engine::profile` as a count-only marker.
5. **Cold prefill on the CPU** is page faults, not arithmetic. Options are parallel
   first touch or `madvise(WILLNEED)` on the routed experts. The latter needs
   `libc`, which is a dependency decision, so it is not a quick win.
6. **Batched quantised prefill costs 1.45x** against bf16 while buying decode 1.9x
   (LFM3-1.7B bf16 1856 prefill / 35.4 gen, q8 1339 / 51.8, k4 1282 / 65.7). The
   serial loop shows no such penalty, so it is the batched quantised GEMM
   specifically. Unresolved whether that is addressable or format-bound.

## Ownership and mechanics

The split that worked, and that a new coordinator should keep:

| area | owner |
| --- | --- |
| `rust/cuda` | one agent, device kernels and instrumentation |
| `rust/app/src/{probe,allocate,quantize}.rs`, the quantisation sweep script, `QUANT-PLAN.md`, `INKLING-PLAN.md` | one agent |
| `rust/engine`, app display and compare files, `rust/cuda` excluded | coordinator, or a third agent |

Two peers coordinated over the `intercom` tool, each owning its files, with
requirements for another area sent as a written brief rather than an edit. That
worked: no collision, no lost work, and each report carried measurements with
provenance.

The mistake to avoid: the coordinator implementing because a gap was small. Work
that crosses into another owner's area, or that any agent could do, gets
dispatched. A brief is cheaper than a patch.

`subagent` is available for new children; the two existing peers are addressed by
session id in `intercom({action: "list"})`.

## Verified traps

Each of these cost real time. They are facts about this tree, not opinions.

- `MANTLE_PROFILE` used to print nothing: `profile::dump` was only reachable from
  `examples/token_profile`, and `inkling.rs` had no scopes. Both fixed
  (`4da1ee9`), but the device and CPU tables are not directly comparable: the CPU
  `calls/token` column is inflated by prompt tokens.
- `rust/cuda` keeps its own `PrefillStats` shape, separate from the engine's. Any
  trait method over prefill stats must be owned, not borrowed (`63f143d`).
- `mcf::File::section_data` is handle-backed hostile: it serves only in-memory and
  mapped backings, so anything reading a container opened by path must use
  `read_section` (`f4b2e55`).
- A CPU-only build under `--backend auto` used to fall back silently. It warns
  now, and `--backend cuda` still fails by design (ADR-015).
- The cuda crate needs `LIBRARY_PATH=/usr/local/cuda-13.2/lib64` to link here, and
  nvcc 13.2 rejects gcc 16, so `build.rs` picks a `g++-N` fallback.
- `just` loads `.env`, so a test that reads `MANTLE_*` passes or fails depending on
  the caller's shell. Scrub them in the test (`rust/app/tests/config_cmd.rs`).
- `dupcheck` is a 12-line, 40-token, tests-excluded scan compared as text. "No
  duplicates" from it is not a claim about duplication, and it cannot see the
  cross-language copies in `.cu` files. It runs a self-test in the gate.
- Attention rewrites used to be held to bit equality against the Go fixtures, and
  that is why an earlier warp-per-head attempt was reverted. Decode attention no
  longer is: splitting the KV scan over blocks reorders the softmax recurrence,
  so `rust/cuda/tests/parity.rs` compares it within `CPU_REFERENCE_ATOL` (1e-6)
  and `CPU_REFERENCE_RTOL` (1e-5), counting a NaN as a match only when both sides
  are NaN and still failing finite against NaN. Measured delta is 8.9e-8. Widening
  that bar is a decision, not a detail.
- Int index arithmetic in `kernels/*.cu` is guarded per argument, never per
  product: `dim()` (`src/lib.rs:804`) rejects an argument too big for an int, but
  `rows * cols`, `nRows * qDim`, `cache_pos * kv_stride`, strided loop bounds,
  and host `(n + block - 1) / block` grid rounding can still wrap while every
  argument is legal, and a `(size_t)` cast applied *after* the multiply
  (`q + (size_t)(row * bpr) * 32`) hides it. Every remaining `int` index
  product, strided loop, flat elementwise kernel, and host grid-rounding
  calculation across `rust/cuda/kernels/*.cu` is now `size_t`, including
  `quant_batch.cu` (2D grid over rows and blocks to avoid 64-bit div/mod),
  `quant_decode.cu`, `softmax.cu`, `shortconv.cu`, `fused_rmsnorm_matvec.cu`,
  and `rmsnorm.cu`. Interleaved A/B (min of five) for the quant changes stayed
  noise-flat: `quant_decode_dp4a` 30297 to 30152 ns (-0.48%), `quant_matvec_k4`
  29395 to 29489 ns (+0.32%), `quant_batch_cached/{f32,dp4a,mma,mma_hilo}`
  -3.31% / +0.85% / +0.90% / +1.19%, `quant_batch_q4/{f32,dp4a}` +0.59% /
  +0.23%, `quant_batch_k4/{f32,dp4a}` -0.03% / +0.90%.
- The q4 decode matvec bench moved 11% on a pure type change to `row_block_base`
  (43813 to 38758 ns, interleaved A/B, min of five). Its codegen is sensitive to
  index width, so A/B it within one session rather than against
  `fixtures/bench.txt`: that file is four days stale and untouched kernels read
  1.30x against it.
- Qwen3.5's `Qwen3.5-0.8B.mcf` is 246 two-dimensional float tensors with
  `linear_attn` layers, and the quantisation sweep runs on it unchanged.

## Open decisions

1. The numeric bound for an int8 activation path on the CPU, or stay f32.
2. Whether `libc` may be added for `madvise` on the cold prefill path.
3. Whether DeltaNet gets a device block, and if so what it costs.
4. Whether the batched quantised prefill regression is worth chasing or accepting.
5. Whether the Qwen3 + Q8 KV greedy flip at 7K is accepted. Its last token moved B
   to C under the split kernel. The pre-change binary already disagreed with
   itself on that prompt (C on f16 KV, B on Q8 KV), and the kernel's own
   split-versus-unsplit delta is 5.5e-6, so the tail is not stable to cache
   numerics at that position. Parity for this path is now tolerance-based, so
   nothing else catches a move like it.

## Where the last stage left off

Stage 1 report emailed 2026-12-03. Landed since: `MANTLE_PROFILE` printing for
both the looped decoder and the device, `just install` / `just install-cuda`,
device phase timing and the attention sweep (`b755c21`), the device prefill
notice (`63f143d`), the int64 index widening (`ac77fbf`), and the split decode
attention (`1fad8af`, merged `34e1004`). The two `install` targets live in the
`justfile`; there is deliberately no `Taskfile.yml`, because two runners is how a
gate gets half-run.

Not run for `1fad8af`: `just test-full`. The three-model greedy identity check
covered the same ground for this path, and no CPU kernel changed.
