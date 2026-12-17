# Three-tier SpeCache proxy KV and host-RAM paging on 4 GiB VRAM

Written 2026-12-18 on `helix` (Intel i5-12500H, 64 GiB RAM, NVIDIA RTX 3050 Laptop `sm_86`, 4 GiB VRAM / 3.7 GiB usable / 3.6 GiB free). Covers the CPU prototype (`0495fe7`, merged at `1b5f441`), the CUDA kernels (`3c43d42`), the three-tier CUDA runtime and tiled prefill (`20f7af8`), and command-line and benchmark integration (`89a506e`) on `main`.

## Problem

Dense KV caches scale linearly with context length and exhaust small GPUs before model weights do. On `Qwen3-1.7B.k4.mcf` (28 full-attention layers, 8 KV heads, `head_dim = 128`), dense F16 KV requires `112 KiB/token`, or `4.38 GiB` at the checkpoint's native `40,960`-token window. On a 4 GiB RTX 3050 Laptop (`885 MiB` weights), dense F16 KV caps out at `21.5K` tokens.

Compressing the KV cache aggressively in place does not solve the problem. In the CPU study (`0495fe7`, `engine/examples/specache_exp.rs`) on 4,096-token multi-turn trajectories with four embedded needles (`K = 128`), pure 1-bit and 2-bit KV without exact host fetch failed retrieval completely:

| Method (`L = 4096`, `K = 128`) | `Qwen3-1.7B` MeanKL / Top-1 | Qwen3 Needles | `Granite-3B` MeanKL / Top-1 | Granite Needles |
| --- | ---: | ---: | ---: | ---: |
| Pure 1-bit KV (no fetch) | `16.92` / `0.0%` | `0/4` | `10.26` / `6.2%` | `0/4` |
| Pure 2-bit KV (no fetch) | `0.671` / `84.4%` | `0/4` | `4.177` / `37.5%` | `0/4` |
| Oracle Top-K (exact F32 score) | `0.00033` / `100%` | `4/4` | `0.0043` / `100%` | `4/4` |
| 1-bit calibrated proxy + exact fetch | `0.00888` / `100%` | `4/4` | `0.0087` / `100%` | `4/4` |
| 2-bit calibrated proxy + exact fetch | `0.00057` / `100%` | `4/4` | `0.0050` / `100%` | `4/4` |

At `K = 64` on `Qwen3-1.7B`, the 2-bit channel-calibrated proxy with exact host fetch still reached `0.00036` MeanKL, `100%` Top-1, and `4/4` needles. Irreversible eviction fails on multi-turn agent workloads because later turns attend to earlier tool outputs that looked cold during warmup. Keeping the exact F16 or Q8 KV in host RAM makes sparse selection reversible on every decode step.

## Algorithm and memory layout

Mantle implements the SpeCache (arXiv:2503.16163) proxy-and-fetch split across both CPU (`engine/src/specache.rs`) and CUDA (`cuda/kernels/specache.cu`, `cuda/src/device/specache.rs`).

### Channel-calibrated 1-bit and 2-bit key proxies

Attention keys have strong per-channel bias and variance across dimensions. Calibrating each channel once removes those outliers before quantisation:

1. Over the initial prefill keys (`calib_n >= 16`, or lazily when short prompts cross `S + W`), compute per-channel `mean[c]`, `rms[c]`, and `inv_rms[c]`.
2. Normalise each key before packing: `k_norm[c] = (k[c] - mean[c]) * inv_rms[c]`.
3. At score time, fold `rms[c]` into the query: `q_eff[c] = q[c] * rms[c]`. Because `-q · mean` is constant across every cached position `t`, dropping it leaves softmax weights and Top-K order unchanged.

Proxies pack `PROXY_BLOCK = 32` elements per block:

| Proxy width | Block layout (`32` elements) | Bytes / block | Effective bits / elem | Compression vs dense F16 K+V |
| --- | --- | ---: | ---: | ---: |
| `TwoBit` (default) | `2 × u32` 4-level asymmetric codes + `f16` scale + `f16` zero point | `12 B` | `3.0` | `10.67×` |
| `OneBit` | `u32` sign bitmask + MSE-optimal absmean `f16` scale | `6 B` | `1.5` | `21.33×` |

On `Qwen3-1.7B.k4` (`28` layers, `8` KV heads, `head_dim = 128`), 2-bit key proxies cost `10.75 KiB/token` (`420.3 MiB` at `40,960` context), and 1-bit proxies cost `5.375 KiB/token` (`210.3 MiB`).

### Three-tier CUDA storage

Every full-attention KV-owning layer holds three tiers (sliding-window layers retain their dense rings, and shared-KV consumer layers read their owner's cache):

1. **Tier 1, Paged Host KV (exact F16 or Q8):** lazily allocated `1024`-token pages in host RAM. Memory grows only as tokens enter the sequence, so requesting `-c 40960` does not commit gigabytes of host RAM on a short prompt.
2. **Tier 2, VRAM Key Proxy:** contiguous packed 1-bit or 2-bit keys `[max_ctx, kv_heads, blocks * block_bytes]` plus `[mean | rms | inv_rms]` in VRAM.
3. **Tier 3, Head-Major VRAM Exact Cache (`[kv_heads, S + W + C, head_dim]`):**
   - Slots `0..S`: pinned attention sinks (default `S = 4`).
   - Slots `S..S+W`: recent sliding ring (default `W = 128`).
   - Slots `S+W..S+W+C`: two-pass epoch-pinned CLOCK/LRU hot cache (default `C = 1024`). Epoch tags prevent positions selected for the current step from evicting one another.

Storing Tier 3 in head-major order cuts PCIe miss traffic by `kv_heads×` (`8×` on `Qwen3-1.7B`): each KV head transfers only its own missed `(K, V)` head-rows (`512 B` per F16 miss at `head_dim = 128`) rather than full multi-head token rows.

## CUDA kernels and execution flow

All device code for SpeCache lives in `cuda/kernels/specache.cu` and `cuda/src/device/specache.rs`. The dense attention kernel (`cuda/kernels/softmax.cu`) is untouched, keeping standard AR decode performance unchanged when `--specache` is off.

Six kernels handle the lifecycle:

| Kernel | Purpose |
| --- | --- |
| `specache_calib_stats` | Computes per-channel `mean`, `rms`, and `inv_rms` from prefill keys. |
| `specache_quantize_keys` | Packs `n_rows >= 1` F32 keys into 1-bit or 2-bit proxy blocks in VRAM. |
| `specache_score_proxy_topk` | Scores middle positions `[S .. pos + 1 - W)` against `q_eff`, sums softmax probability mass across each GQA group, and returns deterministic sorted Top-K indices per KV head. |
| `specache_append_kv` / `specache_scatter_misses` | Writes the active token into its sink/ring slot and batch-scatters missed F16 or Q8 `(K, V)` head-rows from pinned H2D staging into head-major Tier 3. |
| `specache_attend_gathered` | Runs exact GQA online-softmax attention over head-major Tier 3 indexed by `slot_table[kv_h, 0..attended_len]` (supports F16, Q8, and logit softcap). |
| `specache_prefill_tile_merge` | Merges streamed host-KV tiles into running `(acc_out, row_max, row_sum)` states during chunked long prefill. |

Score scratch stays O(1)-bounded (`specache_score_scratch_bytes <= ~545 KiB` at 64 heads / 8 KV heads / `K = 128`, even at `256K+` context).

### Exact chunked long prefill

Prompts larger than Tier 3 must still produce exact prefill states without allocating a dense KV cache in VRAM. For each prefill chunk `[start_pos .. start_pos + n_rows)`:

1. Chunk 0 calibrates `ChannelStats` in VRAM when `n_rows >= 16`.
2. Post-RoPE keys pack directly into Tier 2 (`k_proxy`) in VRAM while exact F16 or Q8 `(K, V)` rows copy to Tier 1 host pages via reusable `PinnedBuffer` staging.
3. Historical prefixes `[0 .. start_pos)` stream from Tier 1 through a single model-wide **double-buffered `2048`-row VRAM tile** (`~16 MiB` total). `aux_stream` performs async H2D on tile `i + 1` while the primary stream runs `specache_prefill_tile_merge` on tile `i`, synchronized with `StreamEvent`.
4. The chunk merges its own causal diagonal and seeds Tier 3 sinks `[0..S)` and recent ring `[pos - W .. pos)`.

### Decode step and state management

- **Short context (`pos < S + W`):** decode skips proxy scoring and host lookups, attending directly over a pre-populated `identity_slot_table` in Tier 3.
- **Long context (`pos >= S + W`):** decode appends the new token to Tier 3, quantises its key into Tier 2, mirrors its exact `(K, V)` to Tier 1, runs `specache_score_proxy_topk`, downloads the compact `[kv_heads, K]` index table into reusable pinned memory, resolves hits in the host O(1) slot table, packs and scatters only misses, and runs `specache_attend_gathered`.
- **Budgeting and rewind:** `planned_kv_rounded` (`cuda/src/device/budget.rs`) includes proxy, calibration, Tier 3 exact cache, score scratch, and shared prefill tiles so `fit_context` unlocks long contexts while preserving exact allocation accounting (`debug_assert_eq!(kv_bytes, actual_kv_bytes)`). `rewind_kv_only` and `restore_snapshot` invalidate hot slots `>= pos` and reload wrapped recent rings `[max(S, pos - W) .. pos)` from intact Tier 1 host pages.

## RTX 3050 (4 GiB) measurements

All measurements below were collected on `helix` with the release `--features cuda` binary at `ed8bab6` / `89a506e` (`Qwen3-1.7B.k4.mcf`, `885 MiB` weights, `3.6 GiB` free VRAM).

### Context budget (`--show-plan`, `-c 40960`)

| Configuration | Fits `40,960` ctx | VRAM KV total | Breakdown | Max Tier-1 Host KV |
| --- | --- | ---: | --- | ---: |
| Dense F16 (`-ct f16`) | No (caps at `21.5K`) | `4.38 GiB` needed | `2.3 GiB` at `21.5K` cap | `0` |
| `--specache -ct f16` (2-bit) | Yes (`40,960`) | `563.9 MiB` | `420.3 MiB` proxy + `126.4 MiB` cache | `4.38 GiB` |
| `--specache --specache-bits 1 -ct f16` | Yes (`40,960`) | `353.9 MiB` | `210.3 MiB` proxy + `126.4 MiB` cache | `4.38 GiB` |
| `--specache -ct q8` (2-bit) | Yes (`40,960`) | `501.3 MiB` | `420.3 MiB` proxy + `71.1 MiB` cache | `2.46 GiB` |

### Four-needle NIAH retrieval (`--specache -c 40960 --no-thinking --temp 0`)

Four needles (`INC-48291`, `7f4c9a2e`, `8473`, `mira-sre`) embedded across the prompt. All six runs retrieved `4/4` needles:

| Context tokens | KV type | Needles | Prompt tok/s | Gen tok/s |
| ---: | --- | ---: | ---: | ---: |
| `5,040` | `f16` | `4/4` | `667.41` | `43.35` |
| `19,802` | `f16` | `4/4` | `192.61` | `16.96` |
| `39,499` (`39,553` total) | `f16` | `4/4` | `97.32` | `9.56` |
| `5,040` | `q8` | `4/4` | `569.00` | `42.29` |
| `19,802` | `q8` | `4/4` | `160.48` | `16.71` |
| `39,499` (`39,553` total) | `q8` | `4/4` | `81.91` | `9.52` |

Combining `--specache` with `-ct q8` matches F16 decode throughput and `4/4` needle retrieval while cutting Tier-3 exact cache VRAM and Tier-1 host RAM (plus H2D miss volume) by `44%`. Prefill is `~15%` slower under Q8 due to per-row Q8 quantisation and dequantisation in tiled prefill.

### Throughput and cache telemetry (`mantle benchmark`, `--steps 64 --runs 2`)

| Run (`Qwen3-1.7B.k4.mcf`) | Prompt tok/s | Gen tok/s | VRAM | LRU hit rate | H2D fetched | Host KV allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense F16, 4K (`-c 8192`) | `4,250.0` | `114.4` | `2.03 GiB` | n/a | `0` | `0` |
| SpeCache 2b F16, 4K (`-c 40960`) | `825.6` | `53.0` | `1.82 GiB` | `89.0%` | `541.85 MiB` | `448.00 MiB` |
| SpeCache 2b F16, 16K (`-c 40960`) | `232.2` | `20.6` | `1.82 GiB` | `84.0%` | `4,558.91 MiB` | `1,792.00 MiB` |
| SpeCache 2b F16, 32K (`-c 40960`) | `118.8` | `11.3` | `1.82 GiB` | `79.8%` | `12,592.63 MiB` | `3,584.00 MiB` |
| `--preset chat-4k --specache` (warm prefix, 5,777 + 87) | `261.6` | `42.6` | `1.82 GiB` | `88.2%` | `2,944.85 MiB` | `672.00 MiB` |

In a live two-turn interactive check (`-c 40960 --specache`), turn 1 stored `ALPHA-9421` (`30/40960`) and turn 2 retrieved `ALPHA-9421` (`64/40960`) at `1,672` prompt / `138.6` gen tok/s using warm prefix reuse.

### Dense AR zero-regression check (`LFM3-1.7B.k4.mcf`, `--steps 64 --warmup 1 --runs 3`)

| Commit | Prompt tok/s | Gen tok/s | VRAM |
| --- | ---: | ---: | ---: |
| `dde4117` (pre-SpeCache) | `1,066` | `167.0` | `1.08 GiB` |
| `89a506e` (SpeCache off) | `1,057` | `166.7` | `1.08 GiB` |

## Verification

- `just check` at `89a506e`: `1,240 passed, 0 failed, 8 ignored` (workspace + CUDA `rustfmt`, `clippy -D warnings`, crate layering, `0` duplicates across `3,143` functions, `0` TODOs).
- `RUST_TEST_THREADS=1 just check-cuda`: `197 passed, 0 failed, 3 ignored`.
- CUDA clippy (`--all-targets --features full-parity` on `cuda/` and `--all-targets --features cuda -p mantle-app`): clean.
- `compute-sanitizer --error-exitcode 1` (`memcheck` and `racecheck`) on both `specache` kernel unit tests (`6/6`) and `specache_device` integration tests (`6/6`): `0` errors, `0` hazards.
- Device parity gates in `cuda/tests/specache_device.rs`:
  - Multi-tile prefill (`2,304` tokens across `2,048`-row tiles, whole and split `1,100 + 1,204`) vs dense CUDA: `3.13e-6` abs (`6.50e-7` rel) F16, `5.09e-4` abs Q8, wrong-prompt control `6.11e0`.
  - `rewind_kv_only` and `reset` across a wrapped recent ring: `0.00e0` max abs error vs `1.11e0` stale-ring control.
  - Synthetic tight `vram_budget` context fit: `3,072` dense F16 vs `26,417` SpeCache (`8.60×`).
  - Shared-KV consumer layer parity: `7.15e-7`.

## Command-line usage

`--specache` works on `run`, `benchmark`, and `serve` (and via `MANTLE_SPECACHE=1`), orthogonal to `--cache-type f16|q8`:

```sh
# Inspect VRAM budget and host KV ceiling without loading weights
mantle run -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache -ct q8 --show-plan

# Long-context interactive or one-shot run on 4 GiB VRAM
mantle run -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache --specache-k 128 --specache-cache 1024 --specache-bits 2 -ct f16

# Benchmark with LRU hit rate and H2D telemetry
mantle benchmark -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache -ct q8 --prompt-tokens 16384 --steps 64 --runs 2
```

## Limits and next work

- **Per-layer host sync during decode:** `run_specache_decode_attention` synchronises `topk_done` once per layer per token so host code can probe the CLOCK/LRU map and stage only cache misses. Overlapping layer `l + 1` prefetch from `q_{t-1}` on `aux_stream` or moving the CLOCK/LRU slot map onto the GPU would remove this host round-trip and raise 4K–32K decode tok/s.
- **Double conversion of the active decode token:** each decode step converts the current token's `(K, V)` once for head-major Tier 3 (`specache_append_kv`) and once for token-major async D2H to Tier 1 (`~4 KiB/layer`). Fusing both writes into one kernel avoids redundant work.
- **Prefill PCIe bandwidth at 32K+:** exact tiled prefill streams historical Tier-1 KV across PCIe per prefill chunk (`118.8 tok/s` at 32K F16). Larger prefill chunks reduce the number of full-history passes; Q8 cuts transfer bytes by `44%`.
- **Single-sequence scope:** whole-token CUDA graphs, continuous batching (`--batch > 1`), KV excision, and looped, block-residual, or Sigma diffusion models stay off or return `DeviceError::Unsupported` when `--specache` is active.
