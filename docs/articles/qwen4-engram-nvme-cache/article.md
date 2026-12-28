---
title: "Streaming an 11.5 GiB Engram Table off NVMe with an 8 MiB VRAM Cache"
subtitle: "Cutting Qwen4 cold prefill from 1 minute 50 seconds down to 20 seconds on a 4 GiB RTX 3050 laptop GPU"
author: "Sam Catlow"
date: "2026-12-18"
tags: ["cuda", "nvme", "madvise", "qwen4", "rust", "mantle", "llm-inference"]
---

# Streaming an 11.5 GiB Engram table off NVMe with an 8 MiB VRAM cache

In [part 1](../specache-4gb-vram/article.md), I tackled the KV cache ceiling on my 4 GiB RTX 3050 laptop GPU (`helix`, i5-12500H, 64 GiB RAM). The second problem I ran into was weirder: a single lookup table inside `Qwen4-35B-A3B` that is nearly three times larger than my entire GPU.

`Qwen4-35B-A3B` ships a Per-Layer Embedding (PLE) table (`per_layer_token_embd.weight`) injected into layer 1. It is a flat n-gram table with **160,003,584 rows** (`128` elements wide), taking `40.96 GiB` in BF16 and **`11.52 GiB` even quantised to `IQ4_NL`**. Every token hashes its bigram (`n = 2`) and trigram (`n = 3`) token window across 16 prime-sized head vocabularies (~10M rows each) and reads 16 scattered rows: `1,152` bytes total.

At 170 tok/s, `1,152` bytes per token is `196 KB/s`. **Bandwidth is not the problem. Latency is.** Each token triggers up to 16 random 4 KiB page faults across an 11.52 GiB `mmap`'d file. On a cold OS page cache, running a 3,318-token agent prompt (`--preset agent-2k --cold`) on my laptop took **1 minute 50 seconds** just to get the first token (`30.1 tok/s` prefill).

By building a three-tier **NVMe -> Host RAM -> 8 MiB VRAM** pipeline in [Mantle](https://github.com/samcharles93/mantle) (`1112a46` and `781f853`), I dropped that exact cold-SSD TTFT from **1:50 down to 20.4 seconds (`5.1-5.3×` faster)** for **`+8 MiB` of VRAM**, with **`0.000e0` bit-identical outputs**.

![Qwen4 cold NVMe TTFT and throughput on RTX 3050 4 GiB](figures/fig1-cold-ssd-ttft.png)

---

## Why naive `mmap` stalls on cold NVMe

Before writing any CUDA, I measured what actually happened inside the Linux page cache when `Qwen4-35B-A3B` read its `11.52 GiB` table synchronously on demand:

1. **Sequential readahead wastes I/O:** by default, Linux reads ahead `128 KiB` around each fault. When you need `72` bytes at a random offset inside an `11.52 GiB` table, reading `128 KiB` around every miss burns NVMe queue depth and evicts useful pages.
2. **Synchronous faults serialize NVMe:** reading rows one token at a time inside layer 1 blocks the thread on one 4 KiB NVMe round-trip after another. On a single cold token (`B = 1`, 16 rows), that took **`87.42 ms`**. On a 256-token prefill chunk (`4,096` rows), it took **`1,900.9 ms`** and triggered `5,992` major page faults (`ru_majflt`).

The fix on the storage side (`1112a46`, `engine/src/forward/streams.rs`) has three parts:

- Call `madvise(MADV_RANDOM)` on every mapped engram shard at load to kill `128 KiB` sequential readahead.
- Derive exact per-row byte ranges through `RowByteLayout` (covering dense and every Mantle quantised payload family: `Q`, `K`, `GQ`, `NQ`, `TQ`, `TC`), hash every upcoming token in the batch **before layer 0 starts**, and coalesce adjacent 4 KiB pages.
- Issue one `madvise(MADV_WILLNEED)` pass so NVMe fills the OS page cache concurrently with layer 0 compute.

![Isolated cold gather speedup and kernel VMA lock contention](figures/fig3-cold-gather-and-vma-lock.png)

### The kernel `mmap_lock` surprise

My first instinct was to parallelize the `madvise(MADV_WILLNEED)` loop across Rayon threads. That made prefetching **`1.66×` slower** (`111 ms` across 4 Rayon threads vs **`67 ms` single-threaded**). Every `madvise` call takes the Linux kernel's per-process VMA lock (`mmap_lock`), so fanning out across threads just piled workers onto the same lock.

Switching to a single-threaded page-coalesced `madvise` pass eliminated the contention and drove `ru_majflt` to **0** on every workload:

| Workload (`Qwen4-35B-A3B`, `11.52 GiB` mmap) | Without prefetch | With coalesced `MADV_WILLNEED` | Speedup / impact |
| --- | ---: | ---: | --- |
| Isolated cold gather (`B = 1`, 16 rows) | `87.42 ms` | **`1.59 ms`** | **`54.8×` faster**, `ru_majflt -> 0` |
| Isolated cold gather (`B = 256`, 4,096 rows) | `1,900.9 ms` | **`130.7 ms`** | **`14.5×` faster**, `ru_majflt -> 0` |
| Warm cache prefetch overhead (`B = 1` / `B = 256`) | n/a | `0.014 ms` / `5.12 ms` | `< 0.02%` warm overhead |
| E2E CPU `prefill(256)` (`RAYON_NUM_THREADS=4`) | `5,992` majflt | **`0` majflt (`-3.90s`)** | `+8.4%` E2E, `0.000e0` bit-exact |

---

## Scaling it to CUDA: three tiers from NVMe to 8 MiB VRAM

CPU `madvise` fixed the NVMe stall, but Mantle's CUDA path was still doing synchronous pageable host gathers for every token and copying every row across PCIe every time it appeared.

In `781f853`, I built a three-tier CUDA pipeline (`cuda/src/device/engram_cache.rs`, `cuda/kernels/streams.cu`) that reuses the exact same `madvise` planner from `mantle-engine`:

![Mantle three-tier Engram pipeline from NVMe to 8 MiB VRAM](figures/fig2-three-tier-engram-pipeline.png)

1. **Tier 1, NVMe SSD -> Host Page Cache:** sets `MADV_RANDOM` at CUDA load and issues exact-history **chunk `c + 1` lookahead `madvise(MADV_WILLNEED)`** ahead of layer 0 during batched prefill, plus per-miss lookahead during decode and speculative `prefetch_tokens` hooks wired into `Generator::run_lookup`.
2. **Tier 2, Host RAM -> Event-Tracked Pinned Staging:** probes the VRAM cache map first, deduplicates repeated row IDs inside a batch, dequantizes **only cache misses** in parallel with `gather_engram_rows_into`, and copies them through a `PinnedBuffer` synchronised with `StreamEvent`.
3. **Tier 3, CLOCK `VramRowCache` + Fused Kernel:** stores hot `f32` engram rows in VRAM managed by a CLOCK eviction policy. One `float4`-vectorized CUDA kernel (`mantleCudaGatherEngramRowsF32` in `cuda/kernels/streams.cu`) assembles both cache hits and incoming misses into the layer 1 PLE buffer **and** inserts misses into disjoint victim slots in a single launch.

---

## The 64 MiB cache trap on a 4 GiB GPU

The first version of `VramRowCache` grabbed `64 MiB` of VRAM by default. Sixty-four MiB sounds tiny on paper, until I ran the warm-cache A/B benchmark on my 4 GiB RTX 3050 and watched prefill **regress by 31%**.

Here is what happened:

![The 64 MiB vs 8 MiB VRAM reserve trap on 4 GiB RTX 3050](figures/fig4-vram-sizing-trap.png)

After loading `Qwen4-35B-A3B`'s active GPU layers and KV cache, the 4 GiB card only had `390 MiB` of free VRAM left. Taking `64 MiB` for the engram cache pushed `free_after` down to `326 MiB`, crossing the threshold where `Batch::new` halved prefill `chunk_rows`. Halving `chunk_rows` nearly doubled the number of MoE weight streaming passes (`400 -> 720`), wiping out every millisecond the cache saved.

The fix was straightforward: auto-sizing now **reserves `512 MiB` of free VRAM** before growing past a compact **`8 MiB` tier (`16,384` hot rows)**, with `MANTLE_ENGRAM_VRAM_MB` available if you want to override it manually. On a 4 GiB card, `8 MiB` leaves `382 MiB` free, keeps `chunk_rows` at full size (`400` MoE passes), and still holds the hot n-gram working set. On a 12 GiB card (like my desktop RTX 3060 on Carina), it scales up automatically once headroom clears `512 MiB`.

---

## Real RTX 3050 (4 GiB) interleaved A/B results

Measured on `Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf` (`11.52 GiB` `IQ4_NL` engram shard) with `--cache-type q8 --preset agent-2k --cold` (`3,318` prompt tokens, `64` generated tokens), alternating OFF and ON with `POSIX_FADV_DONTNEED` before each cold run (`781f853`). Every run produced **`0.000e0` bit-identical outputs**:

| Condition | Arm | Prefill tok/s (Run 1 / Run 2) | TTFT (Run 1 / Run 2) | Decode tok/s | VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **Cold SSD** (`FADV_DONTNEED`) | OFF (`PREFETCH=0, VRAM=0`) | `30.1` / `31.8` | `1:50.1` / `1:44.4` | `26.2` / `26.7` | `3.31 / 3.7 GiB` |
| **Cold SSD** (`FADV_DONTNEED`) | **ON (auto `8 MiB` + prefetch)** | **`159.3` / `162.3`** | **`20.83s` / `20.44s`** | `26.6` / `27.0` | `3.32 / 3.7 GiB` |
| **Warm page cache** | OFF (`PREFETCH=0, VRAM=0`) | `194.8` / `192.8` | `17.03s` / `17.21s` | `27.4` / `27.3` | `3.31 / 3.7 GiB` |
| **Warm page cache** | **ON (auto `8 MiB` + prefetch)** | `192.4` / `191.1` | `17.24s` / `17.36s` | `27.0` / `27.3` | `3.32 / 3.7 GiB` |

Cold NVMe prefill jumped **`5.1-5.3×`** (`30.1/31.8 -> 159.3/162.3 tok/s`), reaching **`84%` of warm-RAM prefill speed straight off a cold SSD** while adding only `8 MiB` of VRAM and keeping warm throughput flat.

---

## Try it yourself

Engram prefetching and auto-sized VRAM caching are enabled by default in Mantle:

```bash
MODEL=/mnt/fast_models/Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf

# Default (ON: MADV_RANDOM + chunk c+1 lookahead + auto VRAM row cache)
mantle benchmark -m "$MODEL" --backend cuda --cache-type q8 \
  --preset agent-2k --cold --steps 64 --warmup 0 --runs 1

# Compare against OFF (disable both prefetch and VRAM row cache)
MANTLE_ENGRAM_PREFETCH=0 MANTLE_ENGRAM_VRAM_MB=0 \
  mantle benchmark -m "$MODEL" --backend cuda --cache-type q8 \
  --preset agent-2k --cold --steps 64 --warmup 0 --runs 1

# Override VRAM cache size explicitly on a 12 GiB+ GPU (e.g. 64 MiB)
MANTLE_ENGRAM_VRAM_MB=64 \
  mantle benchmark -m "$MODEL" --backend cuda --cache-type q8 \
  --preset agent-2k --cold --steps 64 --warmup 0 --runs 1
```

To reproduce the cold-SSD numbers cleanly without rebooting, evict the model file from the Linux page cache between runs (`python3 -c 'import os; fd=os.open("/mnt/fast_models/Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf", os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)'`).

---

## Open limits and next ideas

- **Still 16 random page reads per token on cold misses:** all 8 heads of each n-gram order (`n = 2` and `n = 3`) share the same 64-bit hash `mixed`, differing only by prime modulus and offset. Re-laying out the shard in MCF so heads of the same order sit closer on disk could cut random page reads further, though it requires an explicit format conversion step.
- **Decode speedup is modest on warm cache:** once hot rows sit in RAM or the 8 MiB VRAM cache, MoE weight streaming dominates decode (`~27 tok/s` on 4 GiB), so the engram pipeline's biggest visible win is cold TTFT (`1:50 -> 20s`) and eliminating stutter when new n-grams touch cold regions of the `11.52 GiB` table.
- **Lookahead prefetching:** Unix uses `madvise`; Windows batches the same coalesced ranges through `PrefetchVirtualMemory`. Other platforms read on demand. These are hints only; set `MANTLE_ENGRAM_PREFETCH=0` to disable them.

---

*This article is part 2 of a three-part series on rethinking what fits on a 4 GiB laptop GPU in Mantle. Part 1 covered [three-tier SpeCache proxy KV](../specache-4gb-vram/article.md). Part 3 covers bringing diffusion and self-speculative kernels for `Nemotron-Labs-Sigma` to CUDA (`0.40 -> 16.7 tok/s` diffusion and `53.9-103 tok/s` self-speculative).*
