# CUDA backend plan

State: kernels are owned by `rust/cuda` (20 `.cu` files, nvcc `build.rs`, hand-written
`extern "C"` over `libcudart`), with `rmsnorm`, `add_vectors` and `round_bf16`
bit-exact and the remaining kernels being wrapped. There is no device runtime yet.

## Shape

The Go host layer is 16.8k lines (`internal/backend/cuda`), most of it scratch-buffer
lifecycle and fast-path bookkeeping. The port should not mirror that line for line.
Instead:

- `DeviceBuffer` owns a `cudaMalloc` allocation and its length; no bare pointers cross
  module boundaries.
- `DeviceWeights` preloads each `Mat` once at load time: dense f32/bf16 bytes as-is,
  quantized payloads plus their int8 cache and packed-4 repack where the kernels
  expect them. Residency is decided explicitly by a layer budget, not inferred from
  container contents.
- A per-token `DecodeGraph` runs one layer at a time on one stream: norm, Q/K/V
  projections, rope, KV store, fused attention, output projection, residual, FFN,
  residual. The host chooses the order explicitly.
- KV cache lives in device buffers with the same f32/f16/q8 layouts as
  `engine::kv::AttnCache`, so the decode attention kernel reads what the CPU model
  would have written.
- Prefill uses the batched kernels (`quant_batch`, the tensor-core GEMM) with the
  activation quantizer already ported for the CPU path.

## Milestone A: device decode

`DeviceModel` loads through `engine::loader::load_model`, plans resident bytes from
the mapped tensors, compares them with `cudaMemGetInfo`, and rejects a plan that
does not fit. It then uploads each matrix once (`DenseBf16` keeps the container
bytes; `DenseF32` keeps f32 bytes) and every norm, bias and RoPE table as an f32
buffer. Qwen3-0.6B is 1731 MiB resident plus 7 MiB of f16 KV at 64 positions.

One tensor changes layout: the BF16 embedding is widened to f32 once at upload, so
a token costs one device-to-device row copy and the weighted decode path performs
no host transfers except the logits download at the sampling boundary.

Per layer, with the same order as `engine::forward` and the Go CUDA fast paths:

| Step | Kernel |
| --- | --- |
| attention pre-norm | `mantleCudaRMSNormF32` |
| Q/K/V projections | `convert_f32_to_bf16` + `cublasGemmEx` (BF16 in, f32 out) |
| optional biases | `mantleCudaAddVectorsF32` |
| per-head Q/K norms | `mantleCudaRMSNormBatchedPairF32` (single heads use the batched kernel) |
| RoPE | `mantleCudaApplyRoPEPairF32` |
| KV store | `mantleCudaStoreKVPairsF16` |
| attention | `mantleCudaAttentionInnerF16CacheF32` |
| output projection | `convert_f32_to_bf16` + `cublasGemmEx` |
| residual | `mantleCudaAddVectorsF32` |
| FFN norm, gate/up, SiLU multiply, down | norm, two GEMMs from one BF16 conversion, `mantleCudaSiluMulF32`, GEMM |
| final norm, LM head, multiplier, softcap | norm, GEMM, `mantleCudaScaleF32InPlace`, `mantleCudaLogitSoftcapF32` |

The only host synchronisation in `forward_token` is the logits download. Launches
all go through the safe wrappers; `device.rs` has no `unsafe`.

## Milestones

1. **Weight upload and residency** for one dense model (Qwen3-0.6B bf16). Gate: device
   bytes for every tensor equal the host payload; a residency report matches Go's
   offload plan. Done 2026-11-29.
2. **Decode path** for that model: per-token logits on device equal the CPU path within
   the documented tolerance, and greedy tokens are identical to Go CUDA. Gate: 16
   tokens, same prompt. Done 2026-11-29: bit-identical to Go CUDA.
3. **Quantized decode**: q8/k4 weights on device, same gate, plus LFM3 shortconv.
4. **Batched prefill** on device, same gate as CPU prefill fixtures plus Go CUDA
   prompt logits. Done 2026-11-29: `DeviceModel::prefill` (`src/device/prefill.rs`)
   runs the whole prompt as one batch, as Go CUDA does (there is no chunk loop on
   CUDA), through `cublasGemmEx` (bf16/f32), the batched quant kernels (hi/lo
   tensor-core GEMM from 16 rows, f32 batch kernel below) and the tiled prefill
   attention, with the chunk's KV store after the attention launch. Dense Qwen3 and
   llama (bf16, k4, q8) and LFM3 shortconv + attention. Fallback to token by token
   follows Go's gate and records its reason (`last_prefill`). Gate: prompt logits
   bit-identical to Go CUDA and 16/16 greedy on Qwen3-0.6B bf16 and k4 and LFM3-1.7B
   q8 and k4, for a 100-token prompt, the same prompt split over two calls, a
   328-token prompt past LFM3's 256-slot sliding ring, and a one-token prompt.
   Warm prompt tok/s against Go: 5484 vs 4883 (Qwen3 bf16), 2796 vs 2786 (k4), 1172
   vs 1154 (LFM3 q8), 1169 vs 1149 (LFM3 k4). See NOTES.md.
5. **Graph capture** for the per-token path once the sequence is stable. Done
   2026-12-02 as an internal static quantized-FFN replay (`3fdfb36`), not a
   whole-token graph; see the status section.
6. Remaining layers in model-coverage order: Mamba, DeltaNet, MoE, vision.

## Constraints

- The RTX 3050 has 4 GB; residency must degrade to per-layer PCIe streaming rather
  than failing.
- Numeric contracts are the CPU ones: BF16 summation order, f16 truncation, q8
  round-half-away, integer-exact block dots.
- The backend must be feature-gated so a machine without a toolkit still builds and
  runs CPU.
- Cross-checks: Go CUDA fixtures are generated from the frozen reference and never
  changed to fit the port.

## Status

- Phase 1 (build, FFI, three kernels, 58 fixtures) done.
- Phase 2 done: all 73 entry points wrapped, 372 fixtures bit-exact, benches at
  SASS parity. Two reference kernel bugs found and fixed (see NOTES.md).
- Host milestone A done 2026-11-29 (`src/device.rs`, `src/blas.rs`): Qwen3-0.6B
  resident on device, one token per forward on a single stream, f16 KV. Parity
  against the Go CUDA fixture is bit-identical for the embedding, all 28 layer
  residuals, the prompt logits and 16/16 greedy tokens; decode is 99-105 tok/s
  against Go's 103 on the same 8-token prompt.
- Device prefill (milestone 4) done: bit-identical to Go CUDA, see milestone 4.
- Gemma 3/4 decode done 2026-12-02 (`db93f63`, `cd032e4`). The device path runs
  per-layer head dimensions and FFN widths, shared-KV consumers, the
  `value_from_key` value stream, the weightless V head norm, per-layer input
  (PLE) gated residuals, BF16 activation rounding, layer scales, GELU FFNs and
  prefix-length-safe elementwise wrappers. Batched prefill refuses these models
  and runs the exact token-by-token path, because the batch kernels run one SiLU
  FFN, one shared head geometry and one KV cache per layer. The gate in
  `tests/gemma_device.rs` compares device and CPU with the same f16 KV storage
  over a natural six-token prompt, pins <= `1e-1` relative per-layer and <=
  `2e-1` relative logits, and requires 8/8 greedy tokens, the exact prefill
  fallback and a consistent residency report. Verified on five containers:
  Gemma 3 270m bf16/k4 and Gemma 4 E2B k4 on the RTX 3050, plus Gemma 4 E2B q8
  and E4B k4 on `carina` (RTX 3060 12 GiB). Worst measured: `5.12e-2` per layer
  and `8.43e-2` relative logits (Gemma 3 270m k4); E4B k4 `2.52e-2` /
  `4.54e-2`. Wall-clock on `carina`: 76.64 gen tok/s (E2B q8), 57.71 gen tok/s
  (E4B k4), with byte-identical Rust CPU and Rust CUDA CLI output over 16 greedy
  tokens. Rust CUDA also matches Go CUDA exactly on Gemma 3 270m k4 over 16
  greedy tokens; Go CPU and Go CUDA disagree on that same prompt, so CPU parity
  here is a tolerance gate, not a bit-equality gate.
- The gate uses a natural prompt on purpose. Arbitrary token ids can create
  near-tie attention scores where one f16 KV ulp flips the greedy token; Go's
  CPU and CUDA binaries disagree on such prompts too. The device cannot be bit-
  identical to the CPU reference for these architectures, so the gate measures
  the divergence and pins greedy agreement instead of claiming exact equality.
- Streaming per-layer PCIe residency is not a requirement. ADR-015 sends the
  architectures without a device path to the CPU, and `--gpu-layers` managed or
  prefetch offload is a documented non-goal. A plan that does not fit fails with
  `DeviceError::InsufficientVram`; it does not silently stream.
- U4 done 2026-12-02 (`3fdfb36`). `cudaStreamBeginCapture` /
  `EndCapture` / `cudaGraphInstantiateWithFlags` / `cudaGraphLaunch` wrap the
  position-independent quantized FFN sequence for CachedInt8, RawQ4 and RawK4
  weights. Host embedding decode, H2D uploads, dynamic attention `pos`, argmax,
  logits download and host bookkeeping stay on the direct path. Replay is on by
  default, `MANTLE_CUDA_GRAPHS=0` disables it, and there is no CLI flag. A
  capture or launch failure disables replay for that model and records the
  reason. `tests/graph_replay.rs` proves f32 bit equality between graph-on and
  graph-off over prompt logits, 16 greedy steps, argmax, taps, prefill and reset;
  a strict run records 3332 graph launches, 28 warm-up direct launches and zero
  fallbacks. Wall-clock on `carina` over 64 greedy tokens: E2B q8 77.79 vs
  76.63 gen tok/s and E4B k4 58.18 vs 57.71 gen tok/s, graph-on vs off. Gemma
  prompt tok/s is lower with replay because its exact token-by-token prefill
  warms up the graph during the prompt phase. No output change was measured.
- Known numeric limit: the device fuses activation and multiply in one kernel
  and rounds the product to BF16, while the CPU reference rounds the activation
  before multiplying (`engine/src/forward.rs:1050`, `:1140`). Separating the two
  would need exact SiLU/GELU kernels plus a rounded multiply kernel. The Gemma
  gate measures the resulting divergence and pins greedy agreement instead of
  claiming bit equality; no text divergence showed up on the five containers
  tested. Whole-token graph capture and per-layer PCIe streaming are not
  requirements (see CUTOVER).
- Review fixes applied with U4: biased heterogeneous layers add only their own
  q/k/v prefix, and the batched-prefill width gate now runs before the recurrent
  layer branch, so a narrow short-conv FFN cannot reach whole-buffer kernels.
- Tiled prefill attention is kernel-complete: six fixtures bit-exact against Go
  CUDA (f16 cache, shared-KV consumers, sliding window, GQA 4:1), benched in
  `benches/kernels.rs` beside the per-row batch kernel. What a caller would have got
  wrong silently is now a refusal: `attention_prefill_f16` requires
  `start_pos + n <= cache_len` or a sliding window that fits the ring
  (`check_prefill_ring`, the reference host's `prefillAttentionOK` half), and the
  chunk's KV store must be issued after the attention launch on the same stream.
- Fast int8 decode (ADR-010) is in `kernels/quant_decode.cu` behind
  `DeviceOptions::int8_decode` (default `Fast`). Parity tests pin `Exact`. The
  `int8_fast.rs` ADR-010 gate passed at `b85d91f` on the local RTX 3050 (within
  the `0.08` relative `|logit delta|` bound): `LFM3-1.7B.k4.mcf` reached 128/128
  greedy identical (`0.000e0` max `|logit delta|`, 52.49 exact / 102.67 fast
  tok/s) and `LFM3-1.7B.q8.mcf` reached 37/128 greedy identical (`8.048e-1` max
  `|logit delta|`, `4.332e-2` of max `|logit|`, 46.69 exact / 76.76 fast tok/s).
  A dedicated quiet-machine benchmark against llama.cpp's 75.3 tok/s remains
  open.
- Load-time validation and strict parity gate (`1463e6e` / `b85d91f`, 2026-12-02):
  `DeviceModel` handles optional dense FFN weights (`ffn_up`/`ffn_gate`/`ffn_down`)
  with `DeviceError::Unsupported` and explicitly rejects unsupported mechanisms
  at load time (Inkling `inkling2_loop`, loop passes, block residuals, attention
  sinks/relative bias, L2 clip, log scaling, extra convs/norms; Gemma 4, MoE,
  Mamba, DeltaNet, non-SiLU activations, per-layer `head_count` mismatches,
  non-unit attention/SSM multipliers, trimmed `unpadded_vocab_size`, and zero
  KV cache capacity) while preserving text-only loading of multimodal containers
  (`declared_towers`/`audio`/`vision`). Verified on the local RTX 3050 (4 GiB):
  under `MANTLE_STRICT_FIXTURES=1`, 78/78 `full-parity` tests pass (0 failed,
  0 ignored, 0 skipped, 0 deferred, including 6 unit tests covering
  `rust/oracle/inkling/tiny-model/tiny.mcf` refusal) and 64/64 default CUDA
  tests pass; `cargo test -p mantle-app --features cuda` passes 55/55.
- Device Q8 KV cache and graceful `--backend cuda` CPU fallback (`b8e21fb` /
  `b4e06ba`, 2026-12-02): `DeviceKvType::Q8` (default `F16`) is supported in
  device decode (`store_kv_pairs_q8_row_broadcast` + `attention_inner_mixed_cache`)
  and non-wrapping/ring-wrapping prefill (`BatchRows` via
  `attention_inner_mixed_cache_batch`, `PerRow` on ring wrap), wired to
  `--cache-type q8` (`f32`/`f16` select `F16`), and verified against CPU Q8 in
  `tests/q8_kv_device.rs` at 56.25% (9/16) of F16 KV bytes (`Qwen3-0.6B.k4`:
  10/16 greedy, `9.000e-2` rel <= `0.15`, 3.41x below F16-vs-CPU-Q8;
  `LFM3-1.7B.k4`: 16/16 greedy, `2.336e-2` rel <= `0.05`, ring-wrap split vs
  whole `0.000e0`). Under `--backend cuda`, `DeviceError::Unsupported` prints
  `backend cuda: using CPU (<reason>)` on stderr and falls back to CPU per
  ADR-015 while keeping build, device, VRAM, and load failures fatal. Verified on
  the local RTX 3050: `66/66` default CUDA tests, `82/82` strict `full-parity`
  CUDA tests (0 failed, 0 ignored, 0 skipped, 0 deferred), `57/57` default
  `mantle-app`, and `58/58` `mantle-app --features cuda`.
