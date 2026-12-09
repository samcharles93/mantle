# Android / ARM64 (Pixel Tensor) Viability & Plan

This document records the initial Android `aarch64` bring-up for Mantle, measured on-device results, and the roadmap for further CPU and Vulkan compute work.

## Architecture Decision: NEON + Vulkan (Not LiteRT)

- **Why not LiteRT / Edge TPU:** Google does not expose a general-purpose compute SDK for the Pixel Edge TPU. Android NNAPI is deprecated (Android 15+), and LiteRT/TFLite vendor delegates require statically compiled `.tflite` graphs rather than Mantle's `mcf` container format, custom quantization codecs (`k4`, `gq4`, `q8`, `k6`, `nq4`, `tq`), and dynamic KV cache.
- **Target stack:**
  1. **ARM64 CPU (`std::arch::aarch64`):** NEON, `dotprod` (`sdot`), `i8mm`, and `fp16` intrinsics with Android NDK used only as the cross-compilation linker/C toolchain.
  2. **Vulkan 1.1+ Compute (`vulkan/`):** Portable GPU compute across Pixel 9's Arm Mali-G715, Pixel 10's Imagination PowerVR, and other Android GPUs, taking advantage of unified `DEVICE_LOCAL | HOST_VISIBLE` LPDDR memory.

## What Was Implemented

1. **Cross-compilation & CI checks (`justfile`):**
   - Added `just build-android` and `just check-android` targeting `aarch64-linux-android` via the installed Android NDK (`clang` + `llvm-ar`).
   - Cleaned up `x86_64`-only imports, helpers, tests, and `_rdtsc()` examples so `cargo clippy --target aarch64-linux-android --all-targets -- -D warnings` passes across all workspace crates.
2. **ARM64 feature detection & big.LITTLE affinity (`kernels/src/cpu.rs`, `kernels/src/parallel.rs`):**
   - Added runtime detection for `neon`, `dotprod`, `i8mm`, `fp16`, and `bf16`.
   - Added `performance_cpu_ids()` reading `cpufreq/cpuinfo_max_freq` (falling back to `cpu_capacity`) and pinning Rayon workers + calling thread via `sched_setaffinity` on Android `aarch64` so efficiency cores (e.g., Tensor G4's 4× Cortex-A520) do not stall barrier-synchronized matvec splits.
3. **ARM64 NEON / `dotprod` kernels:**
   - `kernels/src/f32.rs`: dual-accumulator NEON `vfmaq_f32` matvec.
   - `kernels/src/bf16.rs`: NEON BF16 widen + `vfmaq_f32` matvec.
   - `kernels/src/quant.rs`: NEON `dot_blocks` (`i8 × i16`).
   - `kernels/src/gemm/quant_act.rs`: NEON activation block quantization (`vrndaq_f32` round-half-away-from-zero).
   - `kernels/src/gemm/quant.rs`: parallel fused in-register 4-row `k4` `dotprod` matvec, `matvec_packed4_group` (shared activation quantization for `gate|up` and `q|k|v`), and batched 4-token `k4_tile4_dotprod` prefill GEMM (`can_batch_quant`), refactored to an 8-block superblock register-only inner loop to eliminate stack store-to-load forwarding stalls.
   - `ops/src/`: added `aarch64` feature detection (`cpu.rs`) and NEON paths for `elementwise` (`add`, `add_scaled`), `reduce` (`dot`), `norm` (`rms_norm`), and `fastmath` (`fast_exp_vec`, `sigmoid_vec`, `silu_vec`, `gelu_vec`).
4. **Vulkan compute prototype (`vulkan/`):**
   - Standalone `mantle-vulkan` crate (excluded from default workspace alongside `cuda/`) using dynamic `ash` (`libvulkan.so`) loading and `glslc`-compiled SPIR-V (`shaders/f32_matvec.comp`).
   - End-to-end `f32_matvec` verified on host Vulkan GPU and clippy-clean for `aarch64-linux-android`.

## Measured On-Device Results

Model: `LFM3-1.7B.k4.mcf` (`906.4 MiB`, `k4` quantized, `--backend cpu --warmup 1 --runs 1 --steps 32`).
Greedy output parity (`--temp 0 --prompt "Hello"`) matched across all runs.

| Device | Configuration | Prompt (tok/s) | Gen (tok/s) | Load | RSS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Tablet (MediaTek Dimensity 6300, 2× A76 + 6× A55, 8 GB RAM) | Initial NEON (8 cores, scalar unpack) | 1.19 | 1.10 | 1.32s | 70.8 MiB |
| Pixel 9 Pro XL (Tensor G4, 1× X4 + 3× A720 + 4× A520, 16 GB RAM) | Initial NEON (8 cores, scalar unpack) | 1.63 | 1.46 | 500.5ms | 72.4 MiB |
| Pixel 9 Pro XL (Tensor G4) | Initial NEON (`taskset f0`, 4 big+prime cores) | 2.80 | 2.34 | 470.7ms | 65.2 MiB |
| Pixel 9 Pro XL (Tensor G4) | Fused 4-row `k4` `dotprod` + `group` (`taskset f0`) | 7.10 | 7.56 | 476.6ms | 68.6 MiB |
| Pixel 9 Pro XL (Tensor G4) | + Auto big-core affinity, NEON `silu_vec`, 4-token prefill GEMM (no `taskset`) | 9.05–10.8 | 5.74–5.95\* | 473.4ms | 73.4 MiB |

\* *Note:* The dip from `7.56` to `5.95 tok/s` was traced to a per-block stack array store-to-load forwarding stall (`[u32; 4]` -> `vld1q_u32`) introduced in the intermediate `vpaddq_s32` refactor. That stall has since been removed in favor of a register-resident 8-block superblock loop (compile-verified; awaiting next on-device run).

### Key Takeaways from `MANTLE_PROFILE=1` (Pixel 9 Pro XL)
- **Memory footprint:** `65–73 MiB RSS` for a `906.4 MiB` `.k4.mcf` model confirms `mmap` streaming keeps RAM pressure minimal on mobile.
- **Auto big-core pinning:** Bare `mantle` (`5.74 gen / 9.05 prompt`) matched `taskset f0` (`5.79 gen / 9.36 prompt`) within 1%.
- **NEON `silu_vec`:** Cut `silu + mul` by **11.4×** (`13.45 ms/tok → 1.18 ms/tok`, now `0.7%` of step).
- **Remaining hot path:** ~85–90% of step time is still `k4` matvecs (`gate|up`, `down`, `lm_head`, `q|k|v`, `o_proj`).

## Next Steps

1. **Re-benchmark the superblock `k4` fix on Pixel 9 Pro XL:** Confirm decode recovers past `7.56 tok/s` and measure prompt prefill on longer contexts (128–512 tokens).
2. **ARMv8.6-A `i8mm` prefill GEMM:** Add `vmmlaq_s32` (2×8 × 8×2 int8 matrix multiply, supported on Tensor G4/G5) for high-throughput prompt prefill.
3. **Remaining `aarch64` CPU kernels:**
   - `ops/src/attn/simd.rs`: NEON + `fp16` (`vcvt_f32_f16`) GQA decode attention for long contexts.
   - `ops/src/rope.rs`: NEON RoPE.
   - `kernels/src/quant.rs`: NEON/`dotprod` paths for `k6`, `gq4`, `nq4`, `tq`.
4. **Vulkan Compute Backend (`vulkan/`):**
   - Add persistent unified-memory (`DEVICE_LOCAL | HOST_VISIBLE`) weight and KV buffers.
   - Add compute shaders for `k4`/`q8`/`bf16` matvec + tiled GEMM, RMSNorm, RoPE, SiLU+mul, and GQA attention.
   - Wire `--features vulkan` into `mantle-app` and `mantle-engine` behind `--backend vulkan` (mirroring `cuda/`).
5. **Android App Packaging:** Wrap `mantle-engine` in a thin `cdylib` (UniFFI or JNI) or foreground service running `mantle serve` for on-device UI integration.
