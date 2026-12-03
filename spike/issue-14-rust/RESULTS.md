# Quantised performance, size, and quality — LFM3-1.7B

Hardware: 12th Gen Intel(R) Core(TM) i5-12500H (16 threads), 62.5 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB total, 3769 MiB free).
Mantle (Rust): `main@ac77fbf` (dirty), CPU binary `rust/target/release/mantle`, CUDA binary `rust/target/release/mantle-cuda`.
Model: `LFM3-1.7B` (1,728,801,536 parameters). llama.cpp: commit `f7591a6a0` (CPU-only build `/work/tmp/llama-cpu/bin/llama-bench` with `-ngl 0`, CUDA build `/work/ai/llama.cpp/build/bin/llama-bench` with `-ngl 999`).
All Mantle figures come from `mantle benchmark`; llama.cpp figures from `llama-bench`. Peak RSS from `/usr/bin/time -v`, peak VRAM from 100 ms `nvidia-smi` sampling.

Load averages recorded per section:

- `cpu`: start `1.84 1.93 1.14 21/3956 2549310` -> end `12.80 10.07 5.68 1/3988 2565678`
- `pairs`: start `2.64 7.13 5.09 3/3917 2567353` -> end `14.65 12.45 9.01 1/4020 2583930`
- `cuda`: start `2.49 8.52 7.98 2/4009 2586242` -> end `2.03 5.20 6.75 3/3962 2594875`
- `cache`: start `2.03 5.20 6.75 3/3962 2594875` -> end `7.21 6.01 6.92 1/3956 2596628`
- `quantize`: start `2.40 7.09 7.51 1/3996 2602436` -> end `12.54 9.55 8.38 1/3969 2605164`
- `quality`: start `12.54 9.55 8.38 1/3969 2605164` -> end `-`

## CPU

Mantle: `1` warmup + `2` runs per invocation, `3` rotating-order repeats, `96` generated tokens, default prompt (~25 tokens with chat template). llama.cpp: `-ngl 0 -t 16`, `-p 96 -n 96 -r 2`.

| container | size MiB | % of bf16 | bpw | load s | prompt tok/s | gen tok/s | peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mantle-bf16 | 3315 | 100.0% | 16.08 | 0.35 | 45.50 (45.20-52.60) | 11.20 | 3389 |
| mantle-q8 | 1769 | 53.4% | 8.58 | 0.32 | 74.40 (74.40-85.20) | 18.20 (16.10-18.60) | 1844 |
| mantle-k6 | 1319 | 39.8% | 6.40 | 14.13 | 87.20 (83.40-87.90) | 17.40 (17.30-19.10) | 3567 |
| mantle-k4m | 1015 | 30.6% | 4.93 | 5.99 | 137.50 (113.70-150.50) | 28.20 (21.90-29.60) | 2474 |
| mantle-k4 | 906 | 27.3% | 4.40 | 0.73 | 163.70 (143.50-168.00) | 34.20 (27.20-35.40) | 1682 |
| mantle-q4 | 945 | 28.5% | 4.59 | 0.97 | 152.60 | 26.30 (26.20-27.70) | 1720 |
| mantle-gq4 | 868 | 26.2% | 4.21 | 0.89 | 147.80 (139.50-156.10) | 30.80 (30.10-33.30) | 1642 |
| llama-BF16 | 3306 | 99.7% | 16.04 | - | 107.34 | 10.01 (9.71-10.24) | 3390 |
| llama-Q8_0 | 1761 | 53.1% | 8.54 | - | 83.64 (68.65-106.26) | 17.23 (15.98-18.74) | 1844 |
| llama-Q4_K_M | 1049 | 31.6% | 5.09 | - | 142.59 (135.34-153.23) | 25.40 (25.00-29.74) | 1812 |

Median shown (min-max in brackets where spread exceeds 5%).

Ratios (Mantle median vs llama.cpp median):

| pair | prefill | decode | RSS |
| --- | --- | --- | ---: |
| k4 vs Q4_K_M | 1.15x faster | 1.35x faster | 0.93x |
| k4m vs Q4_K_M | 1.04x slower | 1.11x faster | 1.37x |
| gq4 vs Q4_K_M | 1.04x faster | 1.21x faster | 0.91x |
| q8 vs Q8_0 | 1.12x slower | 1.06x faster | 1.00x |
| bf16 vs BF16 | 2.36x slower | 1.12x faster | 1.00x |

### Tightly paired 64-step CPU runs (default ~25-token prompt vs llama `-p 64`)

| pair | mantle pp | llama pp | pp ratio | mantle tg | llama tg | tg ratio | mantle RSS MiB | llama RSS MiB | n |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| k4_vs_Q4_K_M | 157.90 | 159.53 | 1.01x slower | 29.70 | 22.57 | 1.32x faster | 1681 | 1812 | 5 |
| k4m_vs_Q4_K_M | 145.10 | 153.82 | 1.06x slower | 23.40 | 25.00 | 1.07x slower | 2477 | 1812 | 5 |
| q8_vs_Q8_0 | 76.00 | 99.18 | 1.31x slower | 15.50 | 14.06 | 1.10x faster | 1844 | 1843 | 5 |

### Matched 96-token prompt CPU runs (`eval.txt` 96-token prefix vs llama `-p 96 -n 96`)

Because `mantle benchmark`'s default prompt tokenizes to 25 tokens (with chat template) while `llama-bench` measures `-p 96`, this check uses an exact 96-token excerpt of `eval.txt` on Mantle for an apples-to-apples prefill comparison:

| pair | mantle pp | llama pp | pp ratio | mantle tg | llama tg | tg ratio | mantle RSS MiB | llama RSS MiB | n |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| k4_vs_Q4_K_M | 162.40 | 143.70 | 1.13x faster | 27.10 | 21.24 | 1.28x faster | 1684 | 1812 | 3 |
| k4m_vs_Q4_K_M | 136.50 | 142.44 | 1.04x slower | 18.60 | 21.70 | 1.17x slower | 2477 | 1812 | 3 |
| q8_vs_Q8_0 | 87.00 | 103.13 | 1.19x slower | 15.10 | 16.12 | 1.07x slower | 1846 | 1845 | 3 |
| bf16_vs_BF16 | 57.90 | 99.37 | 1.72x slower | 8.94 | 8.33 | 1.07x faster | 3390 | 3391 | 3 |

## Parity set throughput against llama.cpp (CPU)

| config | size MiB | bpw | load s | prompt tok/s | gen tok/s | peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mantle-q8 | 1769 | 8.58 | 0.32 | 74.40 (74.40-85.20) | 18.20 (16.10-18.60) | 1844 |
| mantle-k6 | 1319 | 6.40 | 14.13 | 87.20 (83.40-87.90) | 17.40 (17.30-19.10) | 3567 |
| mantle-k4m | 1015 | 4.93 | 5.99 | 137.50 (113.70-150.50) | 28.20 (21.90-29.60) | 2474 |
| mantle-k4 | 906 | 4.40 | 0.73 | 163.70 (143.50-168.00) | 34.20 (27.20-35.40) | 1682 |
| mantle-gq4 | 868 | 4.21 | 0.89 | 147.80 (139.50-156.10) | 30.80 (30.10-33.30) | 1642 |
| llama-Q8_0 | 1761 | 8.54 | - | 83.64 (68.65-106.26) | 17.23 (15.98-18.74) | 1844 |
| llama-Q4_K_M | 1049 | 5.09 | - | 142.59 (135.34-153.23) | 25.40 (25.00-29.74) | 1812 |

## CUDA

Mantle: `--backend cuda`, `1` warmup + `2` runs, `3` rotating-order repeats, `64` tokens, default prompt. llama.cpp: `-ngl 999 -p 64 -n 64 -r 2`.

| config | size MiB | load s | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mantle-bf16 | 3315 | 0.74 | 973.6 | 46.3 | 3468 | 3911 |
| mantle-q8 | 1769 | 1.42 | 557.4 | 78.7 | 2104 | 4561 |
| mantle-q4 | 945 | 0.93 | 542.5 | 48.4 | 1138 | 2020 |
| mantle-k4 | 906 | 0.86 | 559.6 | 104.9 | 1098 | 1981 |
| llama-Q4_K_M | 1049 | - | 3537.3 | 129.8 | 1262 | 1513 |
| llama-Q8_0 | 1761 | - | 3203.2 | 89.4 | 1894 | 2225 |
| llama-BF16 | 3306 | - | 2429.4 | 51.0 | 3462 | 3770 |

Ratios (Mantle CUDA median vs llama.cpp CUDA median):

| pair | prefill | decode | VRAM | host RSS |
| --- | --- | --- | ---: | ---: |
| k4 vs Q4_K_M | 6.32x slower | 1.24x slower | 0.87x | 1.31x |
| q8 vs Q8_0 | 5.75x slower | 1.14x slower | 1.11x | 2.05x |

Containers excluded from CUDA table (OOM or unsupported on device):

- `mantle-k4m`: `exit=1: mantle: unsupported on device: model.embed_tokens.weight: row dequant for dtype k6 is outside the device subset`
- `mantle-k6`: `exit=1: mantle: unsupported on device: model.embed_tokens.weight: row dequant for dtype k6 is outside the device subset`
- `mantle-gq4`: `backend cuda: using CPU (model.layers.0.feed_forward.w3.weight: raw quantized dtype gq4-128 is not q4 or k4)`

### CUDA matched 64-token prompt check

| config | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| mantle-bf16 | 2331.0 | 44.9 | 3478 | 3911 |
| mantle-q8 | 1179.0 | 75.0 | 2112 | 4561 |
| mantle-k4 | 1206.0 | 98.0 | 1108 | 1981 |
| llama-Q4_K_M | 3469.9 | 128.2 | 1262 | 1513 |
| llama-Q8_0 | 3203.0 | 89.1 | 1896 | 2225 |

### Small-model CUDA comparison (`Qwen3-0.6B` k4 vs bf16)

| config | size MiB | prompt tok/s | gen tok/s | peak VRAM MiB | peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b-k4 | 402 | 1042.0 | 165.5 | 874 | 919 |
| qwen3-0.6b-bf16 | 1449 | 1983.0 | 94.9 | 1702 | 1743 |

### CUDA batched prefill path (`MANTLE_CUDA_MMA=1` vs `0`, 64-token prompt)

| dtype | MMA | prompt tok/s | gen tok/s | peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: |
| k4 | 1 | 1142.0 | 94.4 | 1106 |
| k4 | 0 | 191.6 | 92.9 | 1108 |
| q8 | 1 | 1108.0 | 74.2 | 2112 |
| q8 | 0 | 149.3 | 74.1 | 2112 |

## Zero-copy `q8` and the int8 cache

`mem_report` after 8 decode tokens (`/proc/self/smaps_rollup`):

| config | file GB | RSS GB | anonymous (heap) GB | file-backed PSS GB | `can_batch(64)` |
| --- | ---: | ---: | ---: | ---: | --- |
| q8 (default) | 1.86 | 1.80 | 0.01 | 1.80 | `false` |
| q8 (--cache-q8) | 1.86 | 3.99 | 2.19 | 1.80 | `false` |
| k4 | 0.95 | 1.64 | 0.72 | 0.91 | `false` |
| k4m | 1.06 | 2.44 | 1.42 | 1.02 | `false` |
| k6 | 1.38 | 3.53 | 2.19 | 1.33 | `false` |

Alternating `token_profile` decode A/B on `LFM3-1.7B.q8.mcf` (5 pairs, 64 tokens):

| arm | min ms/tok | median ms/tok | min-run tok/s | median tok/s |
| --- | ---: | ---: | ---: | ---: |
| `MANTLE_CACHE_Q8=0` (default zero-copy) | 51.654 | 51.744 | 19.36 | 19.33 |
| `MANTLE_CACHE_Q8=1` (resident int8 cache) | 51.656 | 52.217 | 19.36 | 19.15 |

`mantle inspect --quant` excerpt for `k4m` (showing why `k4m` still allocates the int8 cache):

```
dtype_k6:                18 (343.24 MiB)
quant_records:           154
```

## Quality against llama.cpp's own KL

Rust `mantle compare --max-tokens 512` over `eval.txt`: 511 positions, reference bf16 PPL **14.9127**.

| container | bpw | mean KL | median KL | p99 KL | top-1 | model PPL | adj KL (Q8-cal) | adj top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mantle q8 | 8.58 | 0.00251 | 0.00157 | 0.01122 | 95.89% | 14.8303 | 0.00143 | 97.80% |
| mantle k6 | 6.40 | 0.01898 | 0.01178 | 0.06508 | 92.76% | 15.0972 | 0.01081 | 94.67% |
| mantle k4m | 4.93 | 0.09818 | 0.06299 | 0.56522 | 83.37% | 15.7937 | 0.05593 | 85.28% |
| mantle k4 | 4.40 | 0.17077 | 0.12851 | 0.84150 | 76.32% | 17.6195 | 0.09730 | 78.23% |
| mantle gq4 | 4.21 | 0.23349 | 0.18071 | 1.10887 | 73.58% | 18.1398 | 0.13303 | 75.49% |
| llama Q8_0 | 8.54 | 0.00143 | - | - | 97.8% | - | 0.00143 | 97.8% |
| llama Q4_K_M | 5.09 | 0.06351 | - | - | 88.4% | - | 0.06351 | 88.4% |

Calibration note: mantle `q8` reads `1.76x` llama `Q8_0`'s mean KL and `+1.91` percentage points on top-1 (`ref PPL` 14.9127 vs llama 15.1374).

### Freshly Rust-quantized containers (`mantle quantize` at current tree)

Evaluation failed to load freshly quantized container: `mantle: model.layers.0.conv.conv.weight: read_f32: unsupported dtype q8`

| method | rust bytes | Go parity bytes | delta bytes | same bytes |
| --- | ---: | ---: | ---: | --- |
| q8 | 1855702952 | 1855170160 | +532792 | False |
| k6 | 1382903464 | 1382557040 | +346424 | False |
| k4 | 950587048 | 950453616 | +133432 | False |
| k4m | 1064619688 | 1064486256 | +133432 | False |
| gq4 | 910050728 | 909943920 | +106808 | False |

## Quantize timing

| method | wall s | CPU s | CPU % | peak RSS MiB | output MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| q8 | 17.69 | 200.29 | 1132% | 1505 | 1770 |
| k6 | 38.12 | 503.34 | 1320% | 1505 | 1319 |
| k4 | 36.66 | 465.73 | 1270% | 1505 | 907 |
| k4m | 37.39 | 488.11 | 1305% | 1505 | 1015 |
| gq4 | 33.09 | 444.09 | 1341% | 1505 | 868 |

## Retired formats (`q4`, `uq5..uq8`)

```
=== retired / deprecated method checks ===
--- --method q4 (exit=1) ---
mantle: quantize: method "q4" is retired: k4 runs on the same 4-bit kernels at 4.31 bits per weight instead of 4.50; use k4
--- --method uq5 (exit=1) ---
mantle: quantize: method "uq5" is deprecated: a uq5 codebook costs more than it saves; use k6, q8 or gq5
--- --method uq6 (exit=1) ---
mantle: quantize: method "uq6" is deprecated: a uq6 codebook costs more than it saves; use k6, q8 or gq6
--- --method uq7 (exit=1) ---
mantle: quantize: method "uq7" is deprecated: a uq7 codebook costs more than it saves; use k6, q8 or gq7
--- --method uq8 (exit=1) ---
mantle: quantize: method "uq8" is deprecated: a uq8 codebook costs more than it saves; use k6, q8 or gq8
```

## Comparison against baseline (`go-issue-14` -> `main@ac77fbf`)

### CPU delta

| config | base pp | cur pp | pp delta | base tg | cur tg | tg delta | base RSS MiB | cur RSS MiB | RSS ratio |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| mantle-bf16 | 11.20 | 45.50 | 4.06x faster | 6.81 | 11.20 | 1.64x faster | 3568 | 3389 | 0.95x |
| mantle-q8 | 46.14 | 74.40 | 1.61x faster | 12.40 | 18.20 | 1.47x faster | 4151 | 1844 | 0.44x |
| mantle-k4m | 44.33 | 137.50 | 3.10x faster | 12.55 | 28.20 | 2.25x faster | 2064 | 2474 | 1.20x |
| mantle-k4 | 43.75 | 163.70 | 3.74x faster | 13.90 | 34.20 | 2.46x faster | 1139 | 1682 | 1.48x |
| mantle-q4 | 33.00 | 152.60 | 4.62x faster | 10.01 | 26.30 | 2.63x faster | 3328 | 1720 | 0.52x |

### CUDA delta

| config | base pp | cur pp | pp delta | base tg | cur tg | tg delta | base VRAM MiB | cur VRAM MiB | base RSS MiB | cur RSS MiB |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| mantle-q8 | 535.0 | 557.4 | 1.04x faster | 57.6 | 78.7 | 1.37x faster | 2343 | 2104 | 4636 | 4561 |
| mantle-q4 | 565.0 | 542.5 | 1.04x slower | 44.3 | 48.4 | 1.09x faster | 3175 | 1138 | 1913 | 2020 |
| mantle-k4 | 558.0 | 559.6 | 1.00x faster | 37.9 | 104.9 | 2.77x faster | 3129 | 1098 | 1866 | 1981 |

### Quantize delta

| method | base wall s | cur wall s | speedup | base RSS MiB | cur RSS MiB |
| --- | ---: | ---: | --- | ---: | ---: |
| q8 | 22.95 | 17.69 | 1.30x faster | 3465 | 1505 |
| k6 | 41.53 | 38.12 | 1.09x faster | 3460 | 1505 |
| k4 | 42.96 | 36.66 | 1.17x faster | 3465 | 1505 |
| k4m | 35.94 | 37.39 | 0.96x faster | 3456 | 1505 |
| gq4 | 33.72 | 33.09 | 1.02x faster | 3488 | 1505 |

## Automated findings

- **CUDA 4-bit VRAM & decode ordering:** `k4` peaks at 1098 MiB VRAM vs `q8`'s 2104 MiB, and `k4` decodes at 104.9 tok/s vs `q8`'s 78.7 tok/s.
- **CUDA batched quant prefill vs bf16:** `bf16` prefills at 973.6 tok/s vs `k4` at 559.6 tok/s (while `k4` decodes at 104.9 vs `bf16` 46.3 tok/s).
- **CPU `q8` zero-copy footprint:** `mantle-q8` peaks at 1844 MiB RSS vs `llama-Q8_0` at 1844 MiB.
- **Mixed recipe `k6` cache cost:** `mantle-k4m` peaks at 2474 MiB RSS (load 5.99s) vs `mantle-k4` at 1682 MiB (load 0.73s).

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
