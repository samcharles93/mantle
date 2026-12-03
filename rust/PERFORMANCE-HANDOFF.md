# Performance handoff

Written 2026-12-03 for the incoming coordinator. `main` is at `63f143d` and both
gates are green. Nothing is half-applied and no worktree is dirty.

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

Device, granite-4.2-3B.k4, ms per token, 40 layers, f16 KV (`MANTLE_PROFILE=1`):

| phase | ctx 634 | ctx 2480 |
| --- | ---: | ---: |
| whole step | 50.97 | 155.16 |
| attention block | 75.5% | 91.9% |
| attention heads alone | 67.3% | 89.1% |
| every weight matvec | 24.0% | 6.7% |
| ffn block | 10.32 | 10.42 |

The matvec path does not degrade with context. Attention eats everything.

Decode attention in isolation (`cargo run --release --manifest-path
cuda/Cargo.toml --example attn_contexts`), granite geometry, cache 8192:

| context | us/launch | GB/s | of 192 GB/s |
| --- | ---: | ---: | ---: |
| 128 | 142-184 | 7-9 | 4-5% |
| 512 | 557 | 9.4 | 5% |
| 1024 | 1376 | 7.6 | 4% |
| 8192 | 11023 | 7.6 | 4% |

Flat 1.34 us per position above 1024, knee at 512-1024 (2 MB L2 against a 5-10 MB
working set). That is latency, not bandwidth: the GQA-shared ideal is 1.5 GB/s,
so sharing is not the first win. The kernel (`attention_inner_f16_cache_f32_kernel`,
`softmax.cu:987`) runs one block per query head, 64 of 256 threads carry data, and
each of ~2480 positions pays a 64-element dot through an 11-barrier tree.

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

1. **Decode attention on the device.** 75-92% of a token and 4% of the card. A
   warp-per-head rewrite is 25-45% faster at short context but failed
   `attention_inner_f16_matches_go_bits` by 1-2 ULP at head_dim 128
   (1874/2048 elements on `hd128_h16_kv4_p31_s16_c16_ring`), so it was reverted.
   Order: differential harness (warp against the wide kernel on random inputs at
   head_dim 64/128/256, ring and non-ring) so bit-exactness is a fast local loop;
   fix the head_dim 128 fold; shared-memory staging with double buffering;
   GQA sharing last. Keep the wide kernel selectable for any head_dim the fold
   gets wrong.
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
- Attention rewrites are held to bit equality against Go fixtures. Any change to
  summation order fails, including one that reproduces the tree wrongly at
  head_dim 128.
- Int index arithmetic in `kernels/*.cu` is guarded per argument, never per
  product: `dim()` (`src/lib.rs:804`) rejects an argument too big for an int, but
  `rows * cols`, `nRows * qDim` and `cache_pos * kv_stride` can still wrap while
  every argument is legal, and a `(size_t)` cast applied *after* the multiply
  (`q + (size_t)(row * bpr) * 32`) hides it. Those three are `size_t` now, matching
  `transpose_3d_f32_kernel` and the KV writers in `attn_fused.cu` and
  `attn_prefill.cu`, which always were. `quant_batch.cu:280`,
  `quant_decode.cu:114`, `shortconv.cu:173` and `rmsnorm.cu`'s `head * head_dim`
  are still int: the largest value this corpus reaches is 3.2x to 8x under the
  wrap, so they were left alone rather than reflowed.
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

## Where the last stage left off

Stage 1 report emailed 2026-12-03. Landed since: `MANTLE_PROFILE` printing for
both the looped decoder and the device, `just install` / `just install-cuda`,
device phase timing and the attention sweep (`b755c21`), the device prefill
notice (`63f143d`). The two `install` targets live in the `justfile`; there is
deliberately no `Taskfile.yml`, because two runners is how a gate gets half-run.
