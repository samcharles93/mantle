# Mantle to Rust: port map

Engine order and object model: `ENGINE-PLAN.md`. Cutover criteria: `CUTOVER.md`. CUDA phases: `CUDA-PLAN.md`.

Goal: a pure Rust `mantle` that runs models from MCF files on CPU and CUDA, at least
as fast as the Go implementation, with the quantized CPU path using AVX-VNNI.
Decisions: `DECISIONS.md`. Terms: `GLOSSARY.md`. This file is the plan and the
claims; the code is the state.

A session claims a unit here before starting it, and marks it `done` only when its
parity test passes.

## Tiers

### T1 CPU kernels (`internal/backend/simd`) - in progress

| Unit | Go source | State |
| --- | --- | --- |
| BF16 matvec | `matvec.go:614` `matVecRangeBF16SIMD` | done 2026-11-29: 4/4 fixtures bit-exact, 1.15x serial, 1.65x at 12 threads |
| Quantized cached matvec (+ VNNI) | `matvec_quant.go:174` `matVecRangeQuantCached` | done 2026-11-29: 3/3 fixtures bit-exact, 4.19x serial, 3.86x at 12 threads; AVX-512 tier compile-only |
| Row-parallel matvec + core cap | `matvec.go` pool | done 2026-11-29: bit-identical, pool at physical cores |
| BF16 matvec, AVX-512 tier | `matvec.go:850` `matVecRangeBF16AVX512` | open; needs AVX-512 hardware to verify |
| Quantized uncached matvec (non-Packed4) | `matvec_quant.go:259` | open |
| Packed4 4-bit matvec | `matvec_packed4.go` `matVecRangePacked4` | done: 9 Go fixtures bit-exact, raw and repacked paths |
| Batched GEMM (BF16, quant, f32) + activation quantization | `matmat_bf16.go`, `matmat_quant.go`, `gemm*.go`, `quant_act.go` | done 2026-11-29: 86 cases bit-exact. BF16 10.4x, GEMM 5.5x, packed 1.27x, repacked 1.30-1.48x, cached 1.03-1.11x; some large all-core cases still 0.7-0.9x |
| Activation quantization | `quant_act.go` | done: shared by prefill and decode |
| Attention decode (`RunAttnHeads`, KV dtypes) | `attnpool.go`, `attn.go` | done 2026-11-29: 28/28 fixtures bit-exact; f32/f16 3.1-5.6x, q8 1.04-1.48x. Optimised under ADR-008 (backlog below): 29/29 + 12 bench outputs bit-exact, now f32 8.1-9.6x, f16 14.6-16.0x, q8 9.4-13.8x of pinned Go |
| Attention batched prefill | `attn_batch.go` | done 2026-11-29: `attn::prefill::run_attn_prefill`; bit-exact against the per-row kernel for f32/f16/q8, sliding windows, softcap and rings; rows run in parallel over the existing pool. f16 1.15x, q8 1.05x per tile of four rows; see NOTES.md |
| FFN and fused FFN | `ffn.go`, `fused_ffn.go` | open |
| Norms, activations, rope, softmax (fast exp) | `ops.go` | done 2026-11-29: 56/56 fixtures bit-exact; SIMD 1.2-9x, scalar fast_exp 0.76x |
| DotF16, DotQ8, StoreKV | `ops.go` neighbours | open |
| Mamba, DeltaNet, shortconv | `mamba.go`, `deltanet.go` | open |
| MoE | `moe.go` | open |
| Audio front end (WAV, Omni) | `audio_wav.go`, `audio_lfm3omni.go` | open |

### T2 Format and data

| Unit | Go source | State |
| --- | --- | --- |
| MCF reader/writer + quant codecs | `pkg/mcf` | done 2026-11-29: 66 tests, writer byte-identical to Go, 33/34 real files; read-only mmap added |
| MCF importers (pack, safetensors, gguf, compressed tensors, dedup) | `pkg/mcf` | open |
| MCF defect: UQ payload packing when cols is not a multiple of 32 | `pkg/mcf` | open; needs a versioned fix |
| Model load and tensor layout | `internal/model` | open; includes loader inference from tensor shapes |
| Graph: vision and audio config structs | `internal/graph` | open; omitted from the graph port |
| Tokenizer | `internal/tokenizer` | done 2026-11-29: 1235 cases, 13 models, ids and bytes identical; MCF section loading with path overrides |
| Chat template rendering | `internal/tplparser` | done 2026-11-29: 262 cases, 55 MCF files, 11 template configs, byte-identical. Rewritten 2026-12-03 in `app/src/template`: the model's own Jinja template is evaluated with `minijinja`, and the five ported renderers remain for prompts that arrive without one |
| Stop-token construction and generation defaults | `internal/inference/stop_tokens.go`, `loader.go:365` | done 2026-11-29: Go tests ported plus JSON edge cases |
| Chat template resolution (path override, tokenizer config, LFM2 default) | `internal/inference/render.go`, `model/chat_template.go` | done 2026-11-29: precedence and source labels unit-tested |
| Graph and architectures | `internal/graph`, `internal/graph/archs` | done 2026-11-29: 6 graphs field-identical, detection over 34 MCFs |
| Gemma 3 / Gemma 4 (text) | `simd/loader.go`, `forward.rs` | done 2026-11-29: 7 model/dtype combos bit-identical, 3,234 loader refs; batched prefill falls back |
| Qwen3.5 (text) and gated DeltaNet | `loader.go`, `deltanet.go` | done 2026-11-29: 3 model files bit-identical, 162 delta refs |
| Granite (dense and MoE-hybrid) | `loader.go`, MoE path | done 2026-11-29: bit-identical; MoE block implemented but unexercised (granite sets 0 local experts) |
| Falcon-H1 (Mamba hybrid) | `loader.go:1369`, `mamba.go` | done 2026-11-29: 387 refs, hidden/logits/KV/SSM bit-identical, 16/16 greedy |
| DSpark speculative decoding | `model/dspark.go`, `simd/dspark_*.go`, `inference/speculative.go` | done 2026-11-29: 3 fixtures (bf16, k4m draft, edge) bit-exact; `run --draft-model` text-identical to Go |
| Config parsing, arch specs, RoPE tables | `internal/model` | done 2026-11-29: 3,465 field comparisons, 46 rope profiles, 35 tests |
| Sampling and logits | `internal/logits` | done 2026-11-29: 256 calls bit-exact; RNG is not Go's |
| Reasoning splitter | `internal/reasoning` | done 2026-11-29: 208 cases, deltas and budgets identical |
| Model store and HF pull | `internal/mcfstore`, `internal/hf` | open |

### T3 Engine

| Unit | Go source | State |
| --- | --- | --- |
| Ops interface and instance state | `internal/backend/core` | open |
| KV cache (f32/f16/q8, ring, paged growth) | `core.AttnCache`, `DefaultOps.StoreKV` | done 2026-11-29: 6 cases bit-exact |
| Model file access (mmap, tensor table, MatRef) | `core.Mat`, `simd/loader.go` | done 2026-11-29: mapped vs file-backed identical on Qwen3-0.6B |
| Model loader, dense slice (llama/qwen3) | `simd/loader.go`, `core.Instance/Layer` | done 2026-11-29: 4 models, 1,384 tensor refs, 14 cache/repack checksums |
| Model loader, LFM2/LFM3 hybrid | `simd/loader.go`, `shortconv.go` | done 2026-11-29: 284 refs (LFM3), 146 (LFM2.5); text identical to Go end to end |
| Model loader, MoE/recurrent (MoE, DeltaNet, Mamba) | `simd/loader.go` | open |
| Forward pass, dense (llama/qwen3) | `runtime.go:68` `forwardTokenState` | done 2026-11-29: every hidden state and logit bit-identical on Qwen3-0.6B and MiniCPM5-2B; 16/16 greedy |
| Forward pass, LFM2/LFM3 hybrid | `runtime_decode.go`, `shortconv.go` | done 2026-11-29: hidden and logits bit-identical on LFM3-1.7B and LFM2.5-1.2B; 16/16 greedy |
| Token generation loop (stop sets, steps, reset, streaming) | `internal/inference/engine.go`, `speculative.go` | done 2026-11-29: 9 fake-model cases identical to Go |
| Batched prefill | `runtime_batch.go`, `attn_batch.go`, `runtime_prefill.go` | done 2026-11-29: bit-exact at lengths 1-257 on 4 models; prompt 112.8 vs Go 48.2 tok/s |
| Graph executor | `internal/inference/engine_impl.go:292`, `internal/backend/simd/graph.go` | graph is built only for llama, qwen2/qwen3, mistral, mamba, deltanet; every other arch runs the direct runtime |
| Speculative decoding (DSpark) | `internal/inference/speculative.go`, `simd/dspark*.go` | done 2026-11-29 (see above) |

### T4 CUDA

| Unit | Go source | State |
| --- | --- | --- |
| Kernel ownership, nvcc build, FFI, 3 kernels | `internal/backend/cuda/native` | done 2026-11-29: 20 `.cu` files copied into `rust/cuda/kernels`, 58 fixtures bit-exact |
| All 73 kernel entry points wrapped | `internal/backend/cuda/native` | done 2026-11-29: 372 fixtures bit-exact, SASS-identical benches |
| Host orchestration: weight upload, decode, prefill | `internal/backend/cuda` | milestone A done 2026-11-29: Qwen3-0.6B resident, f16 KV, one token per `forward_token` on one stream; bit-identical to Go CUDA on 28 layer residuals, logits and 16/16 greedy tokens, 99-105 vs 103 tok/s. Batched prefill, Q8 KV, quantized residency, Gemma 3/4 decode and static FFN graph replay done; streaming fallback is a non-goal |
| Reference kernel fixes (partial row block, softmax tail) | `cuda/kernels` | done 2026-11-29: valid shapes unchanged, 60 CPU-reference cases |
| Device decode, quantized weights and LFM3 hybrid | `internal/backend/cuda` | done 2026-11-29: q8/k4/bf16 bit-identical, 16/16 greedy; q8 62 vs Go 60, llama.cpp 75.3 |
| Device decode performance: graph capture, fast int8 kernel | `internal/backend/cuda` | fast int8 and static FFN graph replay done 2026-12-02 |

### T5 CLI

| Unit | Go source | State |
| --- | --- | --- |
| `run` (dense models) | `cmd/mantle/run.go` | done 2026-11-29: output text-identical to Go on Qwen3-0.6B CPU |
| `inspect` (all flags; byte-identical to Go, gated by `app/tests/inspect_parity.rs`) | `cmd/mantle/inspect.go` | done 2026-11-29 |
| `quantize` | `cmd/mantle/quantize.go`, `quantize_recipe.go` | done 2026-11-29: q8/k4/mixed/gq4 byte-identical to Go; encoders serial, slower than Go |
| `pack`, `trace`, `pull`, `benchmark`, `compare` | `cmd/mantle` | open |

### T6 Audio - open

## Crate dependencies

The direction is one-way and is enforced by `scripts/check_layering.py`, which
reads `cargo metadata` and fails on an edge this table does not allow (run it with
`just check-layering`, or as part of `just check`):

```
mcf                   (bottom: format, no crate siblings)
kernels  -> mcf
model    -> (nothing)
ops      -> model
decoding -> ops
audio    -> (nothing)
tokenizer-> mcf
graph    -> mcf
engine   -> kernels, ops, model, decoding, audio, tokenizer, mcf
app      -> engine, kernels, mcf, tokenizer (+ cuda behind `--features cuda`)
cuda     -> engine, kernels, mcf        (outside the workspace, see below)
```

Rules that follow from it:

- `engine` never depends on `cuda`. A device path is reached through `app`, which
  is the only crate that names `mantle-cuda`.
- `cuda` sits outside the `rust/` workspace (`exclude = ["cuda"]`), so a green
  workspace tier never covers it: build and test it with
  `--manifest-path cuda/Cargo.toml` (`just test-cuda`, `just lint`).
- `mantle-gemm` and `mantle-attn` no longer exist: the first is
  `mantle-kernels::gemm`, the second `mantle-ops::attn`. Fixtures live under the
  owning crate (`kernels/fixtures/gemm`, `ops/fixtures/attn`) and
  `oracle/run.sh` writes them there.
- The Go tree is the frozen parity oracle, not a dependency. Nothing under
  `rust/` imports it; `full-parity` tests and `oracle/run.sh` invoke
  `/work/apps/mantle-go` as a separate checkout, never at build time.

## Out of scope

`internal/api` and `serve` (redesigned later, not ported). `internal/webui`,
`cmd/logdiff`, `spike/`, `scratchpad/`, `work/` dropped. `examples/` rewritten.

## Open questions

- CUDA FFI: hand-written `extern "C"` surface or `cudarc`. Decide at T4.
- Batched prefill scheduling: rayon scoped threads against a persistent worker pool.
  Decide at T3 with the Go pool as the reference.
- `graph` defines `Instance`, `Layer`, `Config` and `ModelConfig`. Decide at engine
  time whether these become the canonical engine types or are split into a `core`
  crate, before adding a second copy.
- MCF tooling (`quantize`, `pack`) stays in the Rust binary, so the Go and Rust
  containers must read each other's files during the transition. Fixtures cover this.

## Checkpoints

After each tier. At a checkpoint: parity results, benchmark table, fallback rate of
ported units, and the next unit.

## Optimization backlog

From a review of the Go kernels against the ported ones. Ports land first; each
item below is then its own unit under ADR-008 (fixtures unchanged and passing, plus
a before/after benchmark). Ordered by expected value on LFM3.

Bit-exact, no ADR needed:

| Item | Detail |
| --- | --- |
| Attention GQA grouping | done 2026-11-29: up to 4 heads per KV row pass when `scores_buf` holds that many windows; f16 2.1-2.4x, q8 1.45-1.68x, f32 1.27-1.35x. See NOTES.md |
| F16C KV conversion | done 2026-11-29: f16 1.17-1.52x. Conversion differs from Go only on the 1022 sNaN patterns (quiet bit); outputs stay identical, `snan_f16_hd16` fixture added |
| Q8 KV vectorisation | done 2026-11-29: K across positions, V across `d`, per-lane order kept; q8 3.6-4.7x |
| Batched prefill attention | done 2026-11-29: tile query rows against key blocks instead of one decode pass per row, keeping the in-order V accumulation; see NOTES.md |
| VNNI quant GEMM | done: VEX `vpdpbusd` for repacked and cached weights, with an AVX2 fallback. Cached serial cases are 1.07-1.28x the AVX2 baseline |
| Packed4 decode matvec | done: raw AVX2/VNNI and repacked 8x1, with scalar fallback. Fusing raw unpack and dot is 1.20-1.38x the initial port on one core |
| Interleaved quant GEMM kernels | done: unsigned packed 2x2/2x4 and repacked 8x4/8x2/8x1. The repacked VNNI path uses VEX `vpdpbusd` |
| BF16 GEMM tile | done: 3x4 retains the Go lane layout and `hsum8` order; 16 fixtures bit-exact, 1.09-1.38x before/after |
| f32 GEMM micro-kernel | done: register-blocked 6x16 tile, 1.57-2.27x before/after with the alpha=0.5 WT control unchanged; 9 fixtures bit-exact |
| DeltaNet, Mamba scan, shortconv | vectorise over the contiguous axis; state layout changes are free, on-disk format untouched |
| SSE/AVX assists | LLVM emits VEX inside `#[target_feature]` and `vzeroupper` on exit; verify with `cpu_core/assists.sse_avx_mix` |

Needs its own ADR (changes numerics):

| Item | Why |
| --- | --- |
| Online-softmax (flash) attention | removes the score buffer but changes the arithmetic |
| Tree reductions in `DotQ8` or elsewhere | replaces a sequential sum |
| AVX-512 BF16 (`vdpbf16ps`) | flushes denormals and sums pairs; also absent on this machine |
