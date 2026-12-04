---
name: mantle-cpu-profiling
description: Profile a Mantle CPU decode step. Use when a request says profile, where does the time go, why is decode slow, which phase dominates, measure attention, measure matvec, MANTLE_PROFILE, token_profile, greedy_dump, attn_bench, inline_audit, act_cycles, mem_report, or when you need a before/after logits check on Qwen3, LFM3 or Gemma.
---

# Mantle CPU profiling

Instrumentation already exists in the tree. Do not add a profiler and do not reach
for `perf`: `perf_event_paranoid` is 2 on this box and `perf record` fails with
"Failure to open any events".

## Tools and how to run them

All are release examples under `rust/engine/examples/`, built with
`nice -n 10 cargo build --release --offline -p mantle-engine --example <name> -j 4`.

| tool | command | gives |
|---|---|---|
| `token_profile` | `MANTLE_PROFILE=1 ./target/release/examples/token_profile <model.mcf> [tokens] [warmup] [prefix] [f32\|f16\|q8]` | per-phase table for N decode steps |
| `greedy_dump` | `greedy_dump <model> <out.bin>` then `greedy_dump compare a.bin b.bin` | 16 greedy ids + every logit row, bit-identity and max delta |
| `attn_bench` | `attn_bench [f32\|f16\|q8\|all] [contexts...]` | `run_attn_heads` alone, us and GB/s per context |
| `inline_audit` | `inline_audit` | rdtsc cycles for the per-row attn kernels and the activation quantiser |
| `act_cycles` | `act_cycles` | rdtsc cycles for silu/gelu/softmax-style loops, with a de-normal control |
| `mem_report` | `mem_report <model> [--cache-q8] [--tokens N] [--prefill N]` | smaps_rollup split into heap vs file-backed, plus prefill rate and a logit hash |

Phase switches that exist in the tree: `MANTLE_PROFILE=1` turns timing on,
`MANTLE_ATTN_MIN_WINDOW` overrides the attention split threshold,
`MANTLE_CACHE_Q8=1` restores the resident int8 q8 copy (token_profile and
greedy_dump only). Everything off by default costs one branch per phase.

## Reading the phase table

Columns are total ms, ms per token, calls per token, percent of the step. Rows whose
name ends in `(count)` are markers, not durations: `attn split`, `attn serial`,
`matvec calls`, `matvec groups` tell you which code path ran. Check them before
believing any speedup.

Reference decode for Qwen3-0.6B.k4 at 128 context (12 threads, f32 KV), 17.40
ms/token: all matvecs 14.33 (82.4%), attention heads 2.41 (13.8%), kv store 0.21,
q/k norm + rope 0.15, ffn activation 0.12 after the fastmath fix (1.53 before),
norms 0.04, logits clone 0.08.

## The matvec cost model, which is what the numbers mean

Per token Qwen3-0.6B streams 596M weights = 321.3MB and issues 197 matvec
dispatches (now 113 with the fused groups). Two independent facts:

- One big matvec (`lm_head`, 83.9MB) streams at **45.3 GB/s**. That is the ceiling.
- The whole 197 matrix sweep runs at **29.9 GB/s** (10.751 ms best), so the gap is
  not bandwidth, it is per-call cost.
- Fitted fixed cost per dispatch: **8.5 us** (cache-warm scan of 1024/2048/3072
  rows gave 12/16/20 us; cold fit 8.55 us plus 41 GB/s). 197 calls x 8.5 us =
  1.67 ms/token of dead time.
- Cache-resident compute for the 4-bit kernel is 2.86 us per M weights against
  24.4 us per M streamed, so cutting per-block arithmetic cannot pay: the kernel
  is memory bound with 4x headroom.

Use the model before proposing anything: if a change does not reduce bytes or
dispatches it will not move tok/s on this machine.

## Traps hit here

**Per-token figures inflated by warmup.** `dump(tokens)` divides by the argument you
pass, but the counters also hold warmup tokens. Symptom: `calls/tok` reads 1.1 and
the phase total exceeds wall time (2320 ms of phases against 2164 ms wall). Fix:
pass `prefix > 0`, which calls `profile::reset()` after the prefix, or divide by the
true call count.

**Phases include work you did not attribute.** `matvec_group` marks `MatvecGroup`
before splitting, and `run_attention` marks `AttnSplit`/`AttnSerial` per layer, so
calls/token should be 28 for the per-layer markers on a 28-layer model. A number
that is not a multiple of the layer count means a guard is in the wrong place.

**Enabled profiling costs 1 to 3%** (two clock reads per phase). Unset it is below
the noise floor: an A/B of stripped versus shipped guards straddled zero (min 13.217
versus 12.856 ms/token, median 14.261 versus 14.587).

## Do not

- Do not run `perf record`, it cannot open events here.
- Do not quote absolute ms from a single run; see mantle-ab-measurement.
- Do not add a new timer to `forward.rs` when a `Phase` variant already exists;
  `rust/engine/src/profile.rs` has 24 slots including count-only markers.
