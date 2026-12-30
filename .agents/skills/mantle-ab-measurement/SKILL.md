---
name: mantle-ab-measurement
description: Measure a performance change on Mantle (or any CPU benchmark on this laptop) so the number is evidence rather than noise. Use when asked to benchmark, A/B, compare before and after, show the speedup, is this faster, measure tok/s, or when a measurement looks unstable, surprising, or contradicts an obvious win.
---

# Measurement discipline for Mantle on this laptop

One i5-12500H, 12 physical cores, 16 logical, DDR4, no AVX-512, thermally unstable
and shared with the user's other work. A single run of anything is not evidence.

## Smoke-test model preference

For chat/reasoning smoke checks, prefer `gemma-4` E2B/E4B, `gemma-3n` or
`gemma-3-1b`. `gemma-3-270m` targets function calling and isn't a good general
test. This preference guides smoke-test selection and makes no support-matrix
claim.

## Identify the binary and worktree

`/work/apps/mantle` is a shared checkout. Concurrent sessions can rebuild its
`target/` directory and replace one backend's binary with another's. A path alone
doesn't identify the measured binary.

1. Build and measure in a clean `/work/worktrees/<name>` worktree at a recorded
   commit. Require an empty `git status --short` before building.
2. Record the commit, exact binary path, binary `SHA-256` digest, and enabled
   backend features with every result. A source commit doesn't identify a binary
   built from uncommitted changes.
3. Use the binary produced by the matching root `justfile` recipe:

   | Recipe | Binary |
   | --- | --- |
   | `just build` | `target/release/mantle` (CPU) |
   | `just build-cuda` | `target/release/mantle-cuda` |
   | `just build-vulkan` | `target/release/mantle-vulkan` |

4. Record `sha256sum <binary>` after the build and again after the measurement
   block if other sessions can access the worktree. An installed
   `~/.local/bin/mantle` is usable only when you record its hash and build
   features too.

## Before measuring

1. `cat /proc/loadavg` and take the first field. **Under 3 or do not measure.**
2. `ps -eo pcpu,comm --sort=-pcpu | head -3`. A `python` (torch job) at 900%+ CPU, or
   `kworker/*-btrfs-endio` plus `firefox`, means the machine is busy. The user's torch
   jobs appear and disappear, they are not under your control, and they invalidate
   parallel-path measurements worst.
3. Re-check load at the end of a block. Record it next to the numbers.

## The method

- **Interleave.** Alternate the two arms inside each round, never AAAA then BBBB.
  Five pairs minimum, nine for a change expected under 5%.
- **Report min and median of each arm.** The minimum is the best estimator of the
  uncontended cost; the median tells you what a user would feel. Never report a mean,
  contention spikes dominate it.
- **Prefer one binary with a switch** over two builds: no codegen difference, no
  build-order effect. Switches that exist: `MANTLE_ATTN_MIN_WINDOW=32` versus
  `999999999` (split versus single-threaded attention), `MANTLE_CACHE_Q8=1` (resident
  int8 q8 copy), `MANTLE_PROFILE=1`.
- **Ratios are the evidence, absolutes are indicative.** An alternating pair shares
  the machine state; two numbers from different hours do not. Absolutes drift 5 to
  15% across a session at the same code.

## Worked number sets

Attention split, `token (whole)` untouched by anything else, min of 5:

```
window     32     64    128    256   2048
f32 one  1.011  2.194  3.924  7.453  65.734 ms/token heads phase
f32 pool 0.745  1.101  1.868  3.315  24.679
```

q8 weight layout, min of 5, decode: LFM3-1.7B.q8 53.489 to 52.841 ms/token, E2B q8
78.304 to 76.743. A 1 to 2% effect needs the min, the medians disagree in sign.

## Contention and drift signatures

- A single arm showing 41.888 and 56.824 ms/token among 14.6, 14.6, 14.9: another
  process took the machine mid-loop. Distrust the whole block, rerun when load is low.
- Both arms uniformly worse than an hour ago, with untouched phases up by the same
  10 to 15%: thermal or background drift, not a regression. Check a phase your change
  does not touch as a control.
- Base repeats disagreeing with each other by 50% (20.6, 26.4, 17.6 ms/token): the
  box is not measurable, take the min and say so in the report.

## Do not

- Do not compare an earlier session's absolute number with today's unless the code
  and the command are identical, and say which it is.
- Do not average across a load spike to "smooth" it.
- Do not run two cargo builds, or a benchmark and a build, at the same time. One
  cargo process at a time, `nice -n 10 -j 4`.
- Do not conclude anything from a phase that is under about 0.5 ms/token: that is
  inside this machine's noise.
