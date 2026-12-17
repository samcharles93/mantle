---
title: "Running 40K Context on a 4 GiB Laptop GPU with Three-Tier Proxy KV"
subtitle: "How I built a reversible, host-paged SpeCache CUDA backend in Mantle and hit 4/4 needle retrieval at 39.5K tokens on an RTX 3050"
author: "Sam Catlow"
date: "2026-12-18"
tags: ["cuda", "kv-cache", "llm-inference", "rust", "mantle", "long-context"]
---

# Running 40K context on a 4 GiB laptop GPU with three-tier proxy KV

My daily development machine is a laptop with an Intel i5-12500H, 64 GiB of system RAM, and a 4 GiB NVIDIA RTX 3050 (`sm_86`, ~3.6 GiB free VRAM once the desktop takes its cut). Most inference setups treat 4 GiB of VRAM as a hard ceiling: once your weights and KV cache cross that line, you either chop the context window in half or give up on the GPU.

Take `Qwen3-1.7B` quantised to K4 (`885 MiB` of weights, 28 full-attention layers, 8 KV heads, `head_dim = 128`). Its native context window is `40,960` tokens, and at `112 KiB/token` a dense F16 KV cache needs `4.38 GiB` on its own. On my laptop, dense F16 hits the VRAM wall at `21.5K` tokens while 64 GiB of host RAM sits right across the PCIe bus doing nothing.

So I stopped treating "the whole KV cache must live in VRAM" as a rule. In [Mantle](https://github.com/samcharles93/mantle), I implemented a three-tier CUDA version of **SpeCache** (arXiv:2503.16163) that stores full exact F16 or Q8 KV in lazily paged host RAM, keeps only 1-bit or 2-bit channel-calibrated key proxies plus a small head-major exact working set in VRAM, and fetches only cache misses on demand.

The result on the 4 GiB RTX 3050:

- **Full `40,960`-token context fits with over `2.1 GiB` of VRAM to spare** (`563.9 MiB` KV for 2-bit F16, `501.3 MiB` for 2-bit Q8, `353.9 MiB` for 1-bit F16, down from `4.38 GiB` dense).
- **`6/6` four-needle retrieval runs passed (`4/4` needles)** across `5,040`, `19,802`, and **`39,499` tokens** on both F16 and Q8 KV (`9.56` and `9.52` gen tok/s at `39.5K`, nearly double the `21.5K` dense limit).
- **Zero regression on standard dense decode** when `--specache` is off, and **0 errors / 0 hazards** under `compute-sanitizer` (`memcheck` and `racecheck`).

Here is what failed first, how the three-tier CUDA design works, and where the remaining bottlenecks sit.

---

## Why pure 1-bit and 2-bit KV caches fail

Before writing a line of CUDA, I built a CPU prototype (`engine/src/specache.rs`, `engine/examples/specache_exp.rs`) to test whether aggressive in-place KV quantisation could survive multi-turn agent trajectories. I ran 4,096-token trajectories with four needles buried in the middle on `Qwen3-1.7B` and `Granite-3B` (`K = 128`).

![Why pure low-bit KV fails and calibrated proxy + exact host fetch matches Oracle](figures/fig1-pure-vs-proxy.png)

Pure 1-bit and 2-bit KV without exact host fetch collapsed completely:

| Method (`L = 4096`, `K = 128`) | `Qwen3-1.7B` MeanKL / Top-1 | Qwen3 needles | `Granite-3B` MeanKL / Top-1 | Granite needles |
| --- | ---: | ---: | ---: | ---: |
| Pure 1-bit KV (no fetch) | `16.92` / `0.0%` | `0/4` | `10.26` / `6.2%` | `0/4` |
| Pure 2-bit KV (no fetch) | `0.671` / `84.4%` | `0/4` | `4.177` / `37.5%` | `0/4` |
| Oracle Top-K (exact F32 score) | `0.00033` / `100%` | `4/4` | `0.0043` / `100%` | `4/4` |
| 1-bit calibrated proxy + exact fetch | `0.00888` / `100%` | `4/4` | `0.0087` / `100%` | `4/4` |
| 2-bit calibrated proxy + exact fetch | `0.00057` / `100%` | `4/4` | `0.0050` / `100%` | `4/4` |

At `K = 64` on `Qwen3-1.7B`, the 2-bit channel-calibrated proxy with exact host fetch still held `0.00036` MeanKL, `100%` greedy Top-1 agreement, and `4/4` needles.

The takeaway was simple: **1-bit and 2-bit quantised keys are terrible as attention values, but accurate as a search index** once you calibrate out per-channel bias and variance. Irreversible KV eviction has the opposite failure mode on multi-turn agent sessions: a tool output that looks cold on turn 2 often becomes critical on turn 8. Keeping exact F16 or Q8 KV in host RAM makes sparse attention reversible on every single token.

---

## Inside the three-tier CUDA design

Once the math held up on CPU, I ported the full stack to CUDA (`cuda/kernels/specache.cu` and `cuda/src/device/specache.rs`) without touching Mantle's dense attention hot path (`cuda/kernels/softmax.cu`).

![Mantle three-tier CUDA SpeCache architecture](figures/fig2-three-tier-architecture.png)

### 1. Per-channel calibration and 32-element proxy blocks

Attention keys carry strong static outliers along specific channels. Calibrating each channel once over the initial prefill keys (`calib_n >= 16`, or lazily when a short prompt grows past `S + W`) removes those outliers before packing:

1. Compute per-channel `mean[c]`, `rms[c]`, and `inv_rms[c]`.
2. Pack normalised keys: `k_norm[c] = (k[c] - mean[c]) * inv_rms[c]`.
3. At score time, fold `rms[c]` into the query: `q_eff[c] = q[c] * rms[c]`. Because `-q · mean` is constant across every cached position `t`, dropping it leaves softmax weights and Top-K rankings unchanged.

Each proxy packs `PROXY_BLOCK = 32` elements:

- **`TwoBit` (default):** asymmetric 4-level uniform codes (`2 × u32` + `f16` scale + `f16` zero point) = **`12 B / 32 elems`** (`3.0 bits/elem`, **`10.67×`** smaller than dense F16 K+V). On `Qwen3-1.7B`, that is `10.75 KiB/token` (`420.3 MiB` at `40,960` context).
- **`OneBit`:** sign bitmask (`u32`) + MSE-optimal absmean `f16` scale = **`6 B / 32 elems`** (`1.5 bits/elem`, **`21.33×`** smaller than dense F16 K+V), or `210.3 MiB` at `40,960` context.

### 2. Three storage tiers (and why head-major layout matters)

Every full-attention KV-owning layer splits state across three tiers (sliding-window layers keep their tiny dense rings, and shared-KV consumer layers read their owner's cache):

- **Tier 1, Paged Host KV (exact F16 or Q8):** lazily allocated `1,024`-token pages in host RAM. Asking for `-c 40960` does not commit gigabytes of host RAM on a short prompt; pages allocate only as context grows.
- **Tier 2, VRAM Key Proxy:** contiguous packed 1-bit or 2-bit keys plus `[mean | rms | inv_rms]` in VRAM.
- **Tier 3, Head-Major VRAM Exact Cache (`[kv_heads, S + W + C, head_dim]`):**
  - `0..S`: pinned attention sinks (default `S = 4`).
  - `S..S+W`: recent sliding ring (default `W = 128`).
  - `S+W..S+W+C`: two-pass epoch-pinned CLOCK/LRU hot cache (default `C = 1024`). Epoch tags stop positions selected on the current step from evicting each other.

Making Tier 3 **head-major** instead of token-major turned out to be a huge win on PCIe. Because Top-K selection runs per KV head, a cache miss on KV head 3 only fetches that one head's `(K, V)` row (`512 B` in F16 at `head_dim = 128`) rather than all 8 KV heads. On `Qwen3-1.7B`, that cuts miss transfer volume by **`8×`**.

### 3. Six dedicated kernels and exact chunked prefill

All device work runs through six kernels in `cuda/kernels/specache.cu`:

1. `specache_calib_stats`: computes per-channel `mean`, `rms`, and `inv_rms`.
2. `specache_quantize_keys`: packs `n_rows >= 1` F32 keys straight into Tier 2.
3. `specache_score_proxy_topk`: scores `[S .. pos + 1 - W)` against `q_eff`, sums softmax probability mass across each GQA group, and returns deterministic sorted Top-K indices per KV head using an O(1)-bounded scratch buffer (`<= 545 KiB` even at `256K+` context).
4. `specache_append_kv` and `specache_scatter_misses`: writes the active token into Tier 3 and batch-scatters missed `(K, V)` head-rows from reusable pinned H2D staging (`PinnedBuffer`).
5. `specache_attend_gathered`: runs exact GQA online-softmax attention over `sinks ∪ Top-K ∪ recent` (`~260` rows per head regardless of context length) for both F16 and Q8 KV.
6. `specache_prefill_tile_merge`: merges streamed host-KV tiles during long prefill.

Long prefill is where naive offloading implementations OOM. To keep prefill states **100% exact** on prompts larger than Tier 3 without ever allocating a dense KV cache in VRAM, Mantle uses a single model-wide **double-buffered `2,048`-row tile in VRAM** (`~16 MiB` total). For each prefill chunk, `aux_stream` copies tile `i + 1` from Tier 1 host RAM while the primary stream merges tile `i` with `specache_prefill_tile_merge`, then merges the chunk's causal diagonal and seeds Tier 3 sinks and the recent ring.

In `cuda/tests/specache_device.rs`, a `2,304`-token multi-tile prefill (`> 2,048` tile boundary, tested both whole and split `1,100 + 1,204`) matched dense CUDA to **`3.13e-6` max abs (`6.50e-7` rel)** in F16 and **`5.09e-4`** in Q8 (against a `6.11e0` wrong-prompt control). `rewind_kv_only` and `reset` across a wrapped recent ring reload intact host rows and match a fresh prefill to **`0.00e0`** (against a `1.11e0` stale-ring control).

---

## Breaking the 4 GiB VRAM wall (and what Q8 KV adds)

Mantle's `--show-plan` flag computes exact VRAM placement without loading weights. Here is `Qwen3-1.7B.k4.mcf` targeting `-c 40960` on my RTX 3050 (`3.6 GiB` free):

![Breaking the 4 GiB VRAM wall on RTX 3050 Laptop](figures/fig3-vram-budget-40k.png)

| Configuration (`-c 40960`) | Fits `40,960` ctx | VRAM KV total | Breakdown | Max Tier-1 host KV |
| --- | --- | ---: | --- | ---: |
| Dense F16 (`-ct f16`) | No (caps at `21.5K`) | `4.38 GiB` needed | `2.3 GiB` at `21.5K` cap | `0` |
| `--specache -ct f16` (2-bit) | Yes (`40,960`) | `563.9 MiB` | `420.3 MiB` proxy + `126.4 MiB` cache | `4.38 GiB` |
| `--specache --specache-bits 1 -ct f16` | Yes (`40,960`) | `353.9 MiB` | `210.3 MiB` proxy + `126.4 MiB` cache | `4.38 GiB` |
| `--specache -ct q8` (2-bit) | Yes (`40,960`) | `501.3 MiB` | `420.3 MiB` proxy + `71.1 MiB` cache | `2.46 GiB` |

Keeping `--cache-type` orthogonal to `--specache` pays off immediately: pairing `--specache` with `-ct q8` trims another `62.6 MiB` of VRAM (`-44%` on the exact cache) and cuts both Tier-1 host RAM and PCIe miss bytes by **`44%`** (`4.38 GiB -> 2.46 GiB` at 40K).

---

## Real RTX 3050 numbers: 6/6 NIAH up to 39.5K and scaling

I verified the release `--features cuda` build (`89a506e`) on live retrieval, multi-turn prefix reuse, and long-context benchmarks on `Qwen3-1.7B.k4.mcf` (`-c 40960`).

![RTX 3050 4 GiB live results: 6/6 four-needle NIAH and benchmark scaling](figures/fig4-niah-and-scaling.png)

### Four-needle NIAH (`INC-48291`, `7f4c9a2e`, `8473`, `mira-sre`)

Every single run across `5,040`, `19,802`, and **`39,499` tokens** (finishing at `39,553` total context, nearly `2×` past the dense F16 wall) retrieved all `4/4` needles on both F16 and Q8 KV:

| Context tokens | KV type | Needles | Prompt tok/s | Gen tok/s |
| ---: | --- | ---: | ---: | ---: |
| `5,040` | `f16` | `4/4` | `667.41` | `43.35` |
| `19,802` | `f16` | `4/4` | `192.61` | `16.96` |
| `39,499` (`39,553` total) | `f16` | `4/4` | `97.32` | `9.56` |
| `5,040` | `q8` | `4/4` | `569.00` | `42.29` |
| `19,802` | `q8` | `4/4` | `160.48` | `16.71` |
| `39,499` (`39,553` total) | `q8` | `4/4` | `81.91` | `9.52` |

Notice how Q8 KV tracks F16 decode throughput almost token-for-token (`9.52` vs `9.56` tok/s at `39.5K`) while using `44%` less host RAM and PCIe traffic. The only trade-off is `~15%` slower tiled prefill from per-row Q8 quantisation and dequantisation.

### Benchmark scaling, warm multi-turn chat, and dense zero-regression

| Run (`Qwen3-1.7B.k4.mcf`, `--steps 64 --runs 2`) | Prompt tok/s | Gen tok/s | VRAM | LRU hit rate | H2D fetched | Host KV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense F16, 4K (`-c 8192`) | `4,250.0` | `114.4` | `2.03 GiB` | n/a | `0` | `0` |
| SpeCache 2b F16, 4K (`-c 40960`) | `825.6` | `53.0` | `1.82 GiB` | `89.0%` | `541.85 MiB` | `448.00 MiB` |
| SpeCache 2b F16, 16K (`-c 40960`) | `232.2` | `20.6` | `1.82 GiB` | `84.0%` | `4,558.91 MiB` | `1,792.00 MiB` |
| SpeCache 2b F16, 32K (`-c 40960`) | `118.8` | `11.3` | `1.82 GiB` | `79.8%` | `12,592.63 MiB` | `3,584.00 MiB` |
| `--preset chat-4k --specache` (warm 5,777 + 87) | `261.6` | `42.6` | `1.82 GiB` | `88.2%` | `2,944.85 MiB` | `672.00 MiB` |

VRAM stayed flat at **`1.82 GiB`** all the way from 4K to 32K. On a live two-turn interactive check (`-c 40960 --specache`), turn 1 stored `ALPHA-9421` (`30/40960`) and turn 2 answered `ALPHA-9421` (`64/40960`) at `1,672` prompt / `138.6` gen tok/s via warm prefix reuse.

And with `--specache` off, `LFM3-1.7B.k4.mcf` measured `1,057` prompt / `166.7` gen tok/s (`1.08 GiB` VRAM) against `1,066 / 167.0` before SpeCache landed. Every test gate passed as well: `just check` (`1,240/0`), `just check-cuda` (`197/0`), and `compute-sanitizer` (`memcheck` and `racecheck`, `0` errors / `0` hazards across both kernel unit tests and `specache_device`).

---

## Cross-checking on a 12 GiB desktop GPU (RTX 3060)

Because a 4 GiB GPU cannot run dense F16 at `32K-40K` for a direct side-by-side comparison, I ran the same suite on my desktop server (`carina`, Intel i7-6700K, 12 GiB RTX 3060, `11.65 GiB` usable VRAM) and pushed two larger checkpoints past the 12 GiB dense wall.

### Exact dense parity at 34.5K and breaking 12 GiB at 128K-262K

- **Token-for-token identical NIAH at `34,456` tokens (`Qwen3-1.7B.k4`, `-c 40960`):** `specache_f16` (`210.8` prompt / `17.24` gen tok/s) and `specache_q8` (`190.2` / `16.98` tok/s) produced **the exact same output tokens** as full `dense_f16` (`3,298.6` / `57.68` tok/s), retrieving all `4/4` needles (`INC-48291`, `7f4c9a2e`, `8473`, `mira-sre`).
- **`granite-4.2-3b.nq4-32-gptq` at `131,072` tokens (40 full-attention layers):** dense F16 KV needs `10.0 GiB`, forcing `12/40` FFN layers off to host RAM and failing capture under tight VRAM. With `--specache`, **all 40/40 layers stay in VRAM** with `1.03 GiB` KV (`960.2 MiB` proxy + `90.3 MiB` exact cache) or `1,016.3 MiB` under `-ct q8` (`5.63 GiB` max host KV vs `10.0 GiB`).
- **`Qwen3.5-2B.k4` at `262,144` tokens (hybrid DeltaNet + global attention):** SpeCache activates per layer only on global full-attention layers, shrinking `262K` KV VRAM from `3.0 GiB` dense down to **`310.0 MiB`** (`288 MiB` proxy + `13.5 MiB` exact cache, **`9.9×` smaller**).

### Carina RTX 3060 scaling (`Qwen3-1.7B.k4.mcf`, `--steps 64 --runs 2`)

| Run (`carina`, RTX 3060 12 GiB) | Prompt tok/s | Gen tok/s | VRAM | LRU hit | H2D | Host KV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense F16, 4K (`-c 8192`) | `7,784` | `182.6` | `2.03 GiB` | n/a | `0` | `0` |
| Dense F16, 16K (`-c 40960`) | `4,932` | `98.9` | `5.53 GiB` | n/a | `0` | `0` |
| Dense F16, 32K (`31,146` tok) | `3,425` | `62.3` | `5.53 GiB` | n/a | `0` | `0` |
| SpeCache 2b F16, 4K (`3,900` tok) | `1,541` | `66.6` | `1.83 GiB` | `86.6%` | `561 MiB` | `448 MiB` |
| SpeCache 2b F16, 16K (`15,585` tok) | `454.3` | `31.4` | `1.83 GiB` | `82.7%` | `1,874 MiB` | `1,792 MiB` |
| SpeCache 2b F16, 32K (`31,146` tok) | `234.1` | `19.3` | `1.83 GiB` | `80.7%` | `3,594 MiB` | `3,472 MiB` |
| SpeCache 2b Q8, 32K (`31,146` tok) | `209.3` | `19.0` | `1.71 GiB` | `81.3%` | `2,019 MiB` | `1,953 MiB` |
| SpeCache 2b F16, `chat-4k` (warm `5,777 + 87`) | `380.0` | `62.1` | `1.83 GiB` | `88.2%` | `2,945 MiB` | `672 MiB` |

At `32K` on Carina, `-ct q8` held `19.0` vs `19.3` gen tok/s while dropping H2D traffic by `44%` (`3,594 -> 2,019 MiB`), host KV by `44%` (`3,472 -> 1,953 MiB`), and total process RSS from `5.01 GiB` down to `3.48 GiB`. Warm `chat-4k` hit `229 ms` TTFT (`1,027 tok/s` seed), and `LFM3-1.7B.k4` without `--specache` ran at `1,606` prompt / `270.3` gen tok/s (`1.08 GiB` VRAM).

---

## Try it yourself

`--specache` is wired across `mantle run`, `mantle benchmark`, and `mantle serve` (or via `MANTLE_SPECACHE=1`):

```sh
# Check the VRAM and host RAM budget without loading weights
mantle run -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache -ct q8 --show-plan

# Run 40K context on a 4 GiB GPU
mantle run -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache --specache-k 128 --specache-cache 1024 --specache-bits 2 -ct f16

# Benchmark with LRU hit rate and H2D telemetry
mantle benchmark -m /work/models/mcf/Qwen3-1.7B.k4.mcf \
  -c 40960 --specache -ct q8 --preset chat-4k --steps 64 --runs 2
```

---

## What is still slow (and what I want to fix next)

I am happy with the accuracy and VRAM headroom, and the benchmark numbers make the next optimisation targets obvious:

1. **Per-layer host sync on decode:** right now `run_specache_decode_attention` synchronises `topk_done` once per layer per token so host code can probe the CLOCK/LRU map and stage only misses. Moving the CLOCK/LRU slot map onto the GPU, or overlapping layer `l + 1` prefetch from `q_{t-1}` on `aux_stream`, should recover a large chunk of the gap between `53 tok/s` and dense `114 tok/s` at 4K.
2. **Double conversion of the active decode token:** each step converts the new token's `(K, V)` once for head-major Tier 3 (`specache_append_kv`) and once for token-major async D2H into Tier 1 (`~4 KiB/layer`). Fusing both writes into one kernel is straightforward.
3. **Exact tiled prefill PCIe bandwidth at 32K+:** streaming full host history across PCIe per chunk caps 32K F16 prefill at `118.8 tok/s`. Larger prefill chunks cut the number of full-history passes, and `-ct q8` cuts transfer bytes by `44%`.
4. **Scope limits:** this path currently targets single-sequence decode (`--batch > 1`, continuous batching, whole-token CUDA graphs, KV excision, and looped, block-residual, or Sigma diffusion models stay off when `--specache` is active).

---

*This article is part 1 of a short series on pushing past textbook VRAM limits on a 4 GiB laptop GPU in Mantle. Next up: streaming `Qwen4-35B-A3B`'s 11.5 GiB Engram table off NVMe with an 8 MiB VRAM cache (`5.3×` faster cold prefill), and bringing `Nemotron-Labs-Sigma`'s diffusion and self-speculative kernels to CUDA.*
