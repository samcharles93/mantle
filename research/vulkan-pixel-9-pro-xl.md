# Vulkan on Pixel 9 Pro XL

These are dated hardware, baseline and follow-up records. They don't describe
current merge status.

## Hardware observations, 2026-12-21

Device: Pixel 9 Pro XL with Mali-G715, Vulkan 1.4 driver `v1.r54p3`.

- Subgroup size was 16, not 32.
- Reported F16 cooperative matrix shapes were 4x8x8 and 16x32x32.
- Packed 4x8-bit integer dot product was accelerated.
- Measured device read bandwidth roof was approximately 31 GB/s. Decode matvec
  reached approximately 27 GB/s.
- Memory type 0 was uncached coherent. A 512 KiB logits readback cost about
  20 ms/token. The recorded staging-buffer choice was
  `HOST_VISIBLE | HOST_CACHED` with explicit invalidate and flush operations.

## Baseline `f2465e8`, 2026-12-21

Base: `d19749e`. Device: Pixel 9 Pro XL Mali-G715. The benchmark used three
interleaved pairs, Hello, `--warmup 1` and 32 steps.

| Metric | Base `d19749e` | Candidate `f2465e8` | Recorded speedup |
| --- | ---: | ---: | ---: |
| Prompt | 2.55 tok/s | 78.0 tok/s | 30.6x |
| Generation | 14.4 tok/s | 21.8 tok/s | 1.51x |
| Total | 4.90 tok/s | 19.9 tok/s | Not recorded |

A separate 570-token prefill measured 14.5 to 86.3 tok/s, recorded as 5.95x.
K4 and NQ4 fixed-prompt, three-token greedy smoke tests both matched CPU output
exactly.

The baseline record found five `GL_EXT_integer_dot_product` shader registrations
that checked `subgroup_arithmetic` without also checking
`integer_dot_product`. Devices without integer-dot support could therefore fail
eager pipeline creation or model load.

The record reports that `just check`, `just check-vulkan` and
`just build-android` exited 0. A clean Android `--features vulkan` rebuild had a
different whole-file hash from debug and symbol metadata, while all 21 allocated
ELF sections, including `.text` and `.rodata`, matched the device binary.

## Follow-up amendment `6d22e36`, 2026-12-22

An independent clean-worktree record reports:

- Integer-dot registration required both `subgroup_arithmetic` and
  `integer_dot_product`. No integer-dot-absent hardware was available, so that
  fallback was source-verified only.
- The 4x8 cooperative shaders and references were deleted. `dispatch_gemm` and
  `probe_coop_matrix` were byte-identical to base `d19749e`.
- `just check`, `just check-vulkan`, `just build-android` and the exact Android
  `--features vulkan` build exited 0.
- Vulkan ran 5 unit tests and 13 kernel tests. The new sg16 d128
  GQA/split/softcap/ring test also ran standalone on the host sg32 Vulkan device
  in 0.36 s.
- K4 and NQ4 generated stdout matched CPU exactly in a three-token smoke test.
  All 21 allocated ELF sections matched between clean host and device builds;
  whole-file hashes differed in debug metadata.

The follow-up Pixel benchmark used three interleaved Hello pairs with warmup 1.

| Metric | Base median | Candidate median | Candidate minimum | Recorded speedup |
| --- | ---: | ---: | ---: | ---: |
| Prompt | 2.51 tok/s | 80.3 tok/s | 78.1 tok/s | 32.0x |
| Generation | 14.5 tok/s | 21.9 tok/s | 21.2 tok/s | 1.51x |
| Total | 4.85 tok/s | 20.0 tok/s | 19.5 tok/s | 4.12x |

Candidate weighted CPU frequency was about 13% higher during that comparison.

## Current source boundary, checked 2026-12-30

- `vulkan/src/ops/mod.rs` gates cooperative GEMM registration on a
  16x16x16 cooperative matrix shape. The historical 4x8x8 recommendation is not
  carried forward.
- `vulkan/src/memory.rs` prefers `HOST_CACHED` for unified-memory I/O and
  flushes or invalidates the relevant non-coherent mapped ranges.
- `examples/android/engine` still constructs the CPU `Runner` and `BatchEngine`.
  It doesn't construct `VulkanModel`.
