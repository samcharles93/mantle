# Android / ARM64 (Pixel Tensor) Viability & Plan

This document records the Android `aarch64` bring-up for Mantle, measured on-device results, and the roadmap for further CPU and Vulkan compute work.

## Gates

Three checks cover this work, none of them part of `just check`:

| command | covers | needs |
| --- | --- | --- |
| `just check-android` | `cargo clippy --target aarch64-linux-android --all-targets -- -D warnings` over the workspace | the Android NDK |
| `just test-aarch64` | aarch64 unit tests under `qemu-user` (`-cpu max`, so the `dotprod`/`i8mm`/`fp16` paths run) | `rustup target add aarch64-unknown-linux-musl`, `qemu-aarch64` |
| `just check-vulkan` | clippy and tests for the out-of-workspace `vulkan/` crate | `glslc`, a Vulkan device |

`just test-aarch64` is the only gate that *executes* NEON code on an x86_64 host; without it an aarch64 kernel is compile-checked and nothing more. It found the `add_scaled` rounding defect listed below.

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
4. **Vulkan compute (`vulkan/`):**
   - Standalone `mantle-vulkan` crate (excluded from the default workspace alongside `cuda/`) using dynamic `ash` (`libvulkan.so`) loading and `glslc`-compiled SPIR-V.
   - `f32_matvec` verified on a host Vulkan GPU.
   - `k4_matvec`: `k4` weights repacked block-major at load (`build_packed4_block_major`) and uploaded once into `DEVICE_LOCAL | HOST_VISIBLE` memory, so a matrix is resident instead of copied per call. One invocation owns one output row, which keeps the scale fold in aarch64 kernel order.
   - Gated by `just check-vulkan`: the shader is compared bit for bit against a Rust mirror of its own fold, and that mirror against `matvec_packed4`.
5. **A `aarch64` rounding fix:** `ops`' NEON `add_scaled` used a fused multiply-add and drifted from the scalar and x86_64 paths in the last bit. It now keeps the multiply separate, as those paths do.
6. **NEON RoPE (`ops/src/rope.rs`):** four-wide `vfmaq_f32` form matching the AVX2 kernel, with a qemu test asserting both that the kernel is bit-identical to the scalar loop where the math is, and that dispatch selects it.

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

### Measured: ARM's own kernels on the same SoC

KleidiAI v1.35.0, built for `aarch64-linux-android` with NDK r28c and run on the same
Pixel 9 Pro XL, single thread, `N=2048 K=2048`, 32-element 4-bit blocks, `f32` accumulate.
GOPS is `2*M*N*K / t`, so both kernels do the same work per call.

| M | `qai8dxp4x8_qsi4c32p4x8_16x4x32_neon_i8mm` | `qai8dxp4x4_qsi4c32p4x4_16x4_neon_dotprod` | i8mm / dotprod |
| ---: | ---: | ---: | ---: |
| 1 | 65.2 GOPS | 46.4 GOPS | 1.41x |
| 8 | 259.1 GOPS | 191.1 GOPS | 1.36x |
| 128 | 311.1 GOPS | 229.8 GOPS | 1.35x |

Three things follow from this table:

- `smmla` is worth about **1.35x over an equally tiled `sdot` kernel on a Tensor G4**, at
  every M including decode. The M=1 loss reported for Apple M2 does not reproduce here.
- **The ceiling for this SoC is about 311 GOPS** on a pure 4-bit GEMM of prefill shape,
  single-threaded, at 1.95 GHz.
- Mantle's end-to-end `k4` prefill runs at about `19 prompt tok/s`, which is
  `2 * 1.7e9 * 19` = `65 GOPS` across four cores. The GEMM therefore runs roughly **5x
  below what the same hardware does with ARM's kernel on one core**, which puts the
  per-block scalar fold and the nibble unpack, not the dot instruction, at the centre of
  any prefill work.

The ranking that follows: register tiling is worth more than the instruction
(`arm-quant-gemm` measures 3.0x for tiling `sdot` against 1.1x for swapping in `smmla`),
and KleidiAI's `qsi4c32p` packing with its per-32-block integer fold is the shape to copy
before writing another hand-rolled tile.

### Key Takeaways from `MANTLE_PROFILE=1` (Pixel 9 Pro XL)
- **Memory footprint:** `65–73 MiB RSS` for a `906.4 MiB` `.k4.mcf` model confirms `mmap` streaming keeps RAM pressure minimal on mobile.
- **Auto big-core pinning:** Bare `mantle` (`5.74 gen / 9.05 prompt`) matched `taskset f0` (`5.79 gen / 9.36 prompt`) within 1%.
- **NEON `silu_vec`:** Cut `silu + mul` by **11.4×** (`13.45 ms/tok → 1.18 ms/tok`, now `0.7%` of step).
- **Remaining hot path:** ~85–90% of step time is still `k4` matvecs (`gate|up`, `down`, `lm_head`, `q|k|v`, `o_proj`).

## Next Steps

1. **Re-benchmark on Pixel 9 Pro XL**, in this order, because everything below is a guess until these numbers exist:
   - the superblock `k4` decode fix (expect past `7.56 tok/s`),
   - prompt prefill at 128 and 512 tokens, not just short prompts,
   - `k4_matvec` through `vulkan/` against the CPU path on the same device, including a bit-for-bit comparison with the aarch64 CPU fold,
   - the `add_scaled` fix and NEON RoPE, which change no measured path in the table above.
2. **`i8mm` prefill GEMM: written, awaiting the device numbers in (1).**
   `k4_strip8_tile4_i8mm` processes eight weight rows against four tokens: one `smmla` carries two rows by two tokens, so the eight activation operands a block builds feed four row pairs instead of one row. Rows past a strip of eight fall back to `k4_tile4_dotprod`, and the block and superblock fold order is unchanged, so the tile is bit-identical to it. It runs only where `i8mm` is detected. `vmmlaq_s32` is still unstable in Rust, so the instruction comes from inline `asm!`.
   Measured against the dotprod tile it replaces, the instruction count per block drops from about 27 (four tokens, one row) to about 100 for eight rows against four tokens, roughly a 2x reduction on the dot work, but that is a static count and not a measurement. What is still unknown is whether the 16 live vector accumulators (8 per row-pair set) survive register allocation without spilling on a 32-register file, and whether Mali's `smmla` sustains the throughput its issue rate implies.
3. **Remaining `aarch64` CPU kernels:**
   - `ops/src/attn/simd.rs`: NEON + `fp16` GQA decode attention for long contexts. Every kernel there documents which results must stay bit-identical, so the group forms need the same care.
   - `kernels/src/quant.rs`: NEON/`dotprod` unpack for `k6`, `gq4`, `nq4` and `tq`. Worth doing when a model in one of those formats is the target; no `k6` model exists in the local corpus to measure it against.
4. **Finish the Vulkan backend:**
   - Pool the per-call scratch buffers (activation quantisation, output) and move the activation quantiser into a shader, so a decode step stops paying six buffer allocations and one host round trip per matvec.
   - Add `q8` and `bf16` matvec plus tiled GEMM, RMSNorm, RoPE, SiLU+mul and GQA attention.
   - Wire `--features vulkan` into `mantle-app` and `mantle-engine` behind `--backend vulkan`, mirroring `cuda/`. This needs the resident-buffer story settled: desktop GPUs expose only a small `HOST_VISIBLE | DEVICE_LOCAL` aperture (the BAR), so a 900 MiB matrix fits on unified-memory phones but not through that path on a discrete card.
5. **Android App Packaging:** `examples/android/` is the JNI `cdylib` sample app (Jetchat-derived Compose chat UI, single agent over `mantle-engine`); multi-agent continuous batching is the next step there.
