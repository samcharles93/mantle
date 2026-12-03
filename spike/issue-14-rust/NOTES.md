## Scorecard against `spike/issue-14` recommendations

1. **Fused 4-bit dot product on CPU and batched prefill through packed weights — FIXED (`q4`/`k4`/`gq4`), plus zero-copy `q8`.**
   - `mantle-k4` CPU decode jumped from `13.90` tok/s (`main@043ab6a`) to `34.20` tok/s (`2.46x` faster), beating `llama-Q4_K_M` (`25.40` tok/s, `1.35x` faster; `27.10` vs `21.24` tok/s in matched 96-token pairs).
   - `mantle-k4` CPU prefill rose from `43.75` to `163.70` tok/s (`162.40` vs `143.70` tok/s on matched 96-token prompts, `1.13x` faster than `llama-Q4_K_M`).
   - `mantle-q8` now reads the mmap'd payload in place (`cache_q8: false`): peak RSS dropped `2.25x` from `4151` to `1844` MiB (matching `llama-Q8_0`), and `mem_report` confirms `1.80` GB RSS with `0.01` GB anonymous heap vs `3.99` GB / `2.19` GB under `--cache-q8`. Alternating `token_profile` runs show decode is neutral-to-slightly-faster (`51.654` ms/tok min vs `51.656`, `51.744` vs `52.217` median).
   - Remaining gap: `k6` is still not on a packed/raw path, so `k6` (`3567` MiB RSS, `14.13` s load) and `k4m` (`2474` MiB RSS, `5.99` s load, due to 18 `k6` tensors totalling `343.24` MiB) still build the int8 cache. `k4` also holds a `0.72` GB anonymous 4-bit repack (`1682` MiB RSS vs Go `043ab6a`'s `1139` MiB).

2. **Stop holding two copies of 4-bit weights in VRAM — FIXED (`q4`/`k4`).**
   - `mantle-k4` peak VRAM dropped `2.85x` from `3129` MiB (Go) to `1098` MiB (Rust), now `0.87x` of `llama-Q4_K_M` (`1262` MiB). `mantle-q4` dropped from `3175` to `1138` MiB.
   - CUDA decode ordering is fixed: `mantle-k4` decodes at `104.9` tok/s vs `mantle-q8` at `78.7` tok/s (Go was `37.9` vs `57.6`), narrowing the gap to `llama-Q4_K_M` (`129.8` tok/s) from `3.5x` slower to `1.24x` slower.
   - `mantle-bf16` now fits natively on the 4 GB RTX 3050 (`3468` MiB VRAM, `2331.0` tok/s 64-token prefill, `44.9–46.3` tok/s decode).

3. **Prefill throughput — FIXED on CPU 4-bit, PARTIAL on CPU `bf16`/`q8` and CUDA.**
   - On CPU, `k4` (`162.4`) beats `llama-Q4_K_M` (`143.7`), while `q8` (`87.0` vs `103.1`) and `bf16` (`57.9` vs `99.4`) remain behind.
   - On CUDA (matched 64-token prompt), `MANTLE_CUDA_MMA=1` delivers `5.96x` prefill speedup on `k4` (`1142.0` vs `191.6`) and `7.42x` on `q8` (`1108.0` vs `149.3`), and `mantle-bf16` hits `2331.0` tok/s (`96%` of `llama-BF16`'s `2429.4` tok/s). However, `mantle-k4` (`1206.0`) and `mantle-q8` (`1179.0`) are ~`2x` slower than `mantle-bf16` (`2331.0`) and `2.7–2.9x` behind `llama.cpp`.
   - Note on the `issue-14` prompt-length confound: `mantle benchmark`'s default prompt tokenizes to `25` tokens with LFM3's chat template vs `llama-bench`'s `-p 64` / `-p 96`, which made CUDA `k4` look `6.32x` slower on the default prompt (`559.6` vs `3537.3`) when the matched 64-token gap is `2.88x`.

4. **Per-tensor recipes (`k4m`) — STILL BLOCKED BY `k6` CACHE & CUDA `k6` SUPPORT.**
   - Quality matches Go `043ab6a` closely (`k4m` mean KL `0.09818` vs Go `0.09898`, calibrated `0.05593` vs `llama-Q4_K_M` `0.06351`; `ref PPL` `14.9127`).
   - On CPU, `k4m` still pays `k6`'s int8 cache (`2474` MiB RSS, `5.99` s load, `18.60` vs `k4`'s `27.10` tok/s decode in matched 96-token pairs).
   - On CUDA, `k4m` and `k6` fail (`row dequant for dtype k6 is outside the device subset`) and `gq4` falls back to CPU (`raw quantized dtype gq4-128 is not q4 or k4`).

5. **Retire `uq5..uq8` (and `q4`) — FIXED.**
   - `mantle quantize` rejects `q4` and `uq5..uq8` with explicit errors while still reading legacy `q4` containers on both CPU and CUDA.
   - `mantle quantize` peak RSS also dropped `2.3x` from `~3465` MiB (Go) to `1505` MiB (Rust), and wall time improved `1.17x–1.30x` on `k4`/`q8`.

## What to fix next

1. **Do not quantize 2D short-conv weights (`conv.conv.weight`, `cols < 32`) in `rust/app/src/quantize.rs`.**
   Rust `mantle quantize` currently quantizes every 2D/3D float tensor (`matches!(info.shape.len(), 2 | 3)`), including `model.layers.*.conv.conv.weight` (`cols = 3` padded to 32-element blocks, adding `107–533` KiB vs Go's parity containers). Loading any freshly Rust-quantized `LFM3-1.7B` container fails with `read_f32: unsupported dtype q8`.
2. **CUDA batched quantized prefill (`1206` tok/s `k4` vs `2331` `bf16` and `3470` `llama-Q4_K_M`).**
   Quantized batched prefill costs ~`2x` against `bf16` on the same GPU (also tracked in `rust/PERFORMANCE-HANDOFF.md`).
3. **Raw/packed `k6` kernel on CPU and `k6`/`gq4` support on CUDA.**
   Removes the `2.19` GB (`k6`) / `1.42` GB (`k4m`) int8 cache and `6–14` s load cost on CPU, and unblocks mixed `k4m` and `gq4` containers on CUDA.
4. **Drop `cache_q8: true` from `rust/cuda/src/device.rs`.**
   CUDA `mantle-q8` still holds `4561` MiB host RSS (`2.05x` `llama-Q8_0`'s `2225` MiB) because the device loader requests the host int8 cache instead of uploading directly from the mmap.
5. **CPU `bf16` (`57.9` vs `99.4`) and `q8` (`87.0` vs `103.1`) prefill.**
   4-bit already beats `llama.cpp`; `bf16` and `q8` are the remaining CPU prefill gaps.

## Not measured

- Long-context decode attention scaling (`ctx 512..8192`), MoE native `NVFP4`/`MXFP8` (`Inkling-2-Mini`), and DeltaNet (`Qwen3.5`) — tracked in `rust/PERFORMANCE-HANDOFF.md`.
- Note: `mem_report` reports `can_batch(64)=false` because `mem_report` uses `ForwardModel::new` without allocating batch scratch (`max_batch == 0`), unlike `Runner::load_with_passes` used by `mantle benchmark`.
