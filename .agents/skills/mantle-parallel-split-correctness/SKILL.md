---
name: mantle-parallel-split-correctness
description: Split a per-token kernel across the rayon pool in Mantle without changing a single bit. Use when parallelising attention, matvec or norm loops, when asked to use more cores, when results differ only after a threshold is crossed, when greedy tokens diverge between a serial and parallel path, or when a split appears to do nothing above some context length.
---

# Parallel splits that stay bit-identical

The pool is `rust/kernels/src/parallel.rs`. Rules: rows and heads are independent,
each worker writes only its own slice, and every per-element arithmetic order stays
exactly as the serial version had it. Then the fast path must be proved, not assumed.

## Recipe that worked for decode attention

`run_attn_heads` (`rust/attn/src/lib.rs`) takes a head range `rs..re`. To run chunks
concurrently:

1. Split by **whole KV heads**, since heads sharing a KV head are the kernel's
   grouping unit: `per_unit = n_head / kv_heads`, chunk = `ceil(kv_heads / workers) *
   per_unit`.
2. Give each worker its own `attn_out` chunk and its own score rows, taken with
   `par_chunks_mut` so the borrows are disjoint: no unsafe, no shared scratch.
3. Build one `AttnContext` per worker (`build_attn_ctx`, `rust/engine/src/forward.rs`)
   over the shared cache and the chunk's output.
4. Size the scores scratch for the split. In the `Dims` initialiser in
   `rust/engine/src/forward.rs` it is
   `max_q_dim / max_head_dim.max(1) * instance.max_context`, that is one window row
   per head. It used to be `group * max_context`, two rows on Qwen3-0.6B, which is
   what made the split impossible above window 128.

## The two bugs this cost, and their symptoms

**KV head taken from the chunk-relative index.** `run_group` derives the KV head as
`h * kv_heads / n_head`, so chunk 1 onwards read another head's cache rows. Symptom:
greedy ids matched for 16 tokens and then diverged at exactly the token where the
window crossed the parallel threshold. Fix: `run_attn_heads_slice(ctx, scores,
head_base, heads)` passing the absolute base, and `(head_base + h) * kv_heads /
n_head` inside.

**`ctx.q` not sliced per chunk.** Every chunk computed head 0's queries against its
own KV rows. Identical symptom, ids differing at the same threshold token. Fix: slice
`q[chunk * chunk_heads * head_dim..]` into the per-worker context.

**A split that silently never ran.** The scores scratch was `group * max_context`
(2 x 1024 floats on Qwen3-0.6B) while the split needs `n_head * window` (16 x 512
floats).
The guard failed and every "parallel" run was serial. Symptom: context 2048 measured
65.7 versus 65.2 ms/token, no difference at all. Fix: size the scratch for the split,
add a `debug_assert!` on the guard, and mark `Phase::AttnSplit` / `Phase::AttnSerial`
(`rust/engine/src/profile.rs`) so `calls/token` shows which path ran.

## Threshold, with the measurement behind it

`PARALLEL_MIN_WINDOW = 32` in `forward.rs`. `attn heads` ms/token, min of 5, Qwen3-0.6B.k4:

```
window      8     16     32     64    128    256   2048
f32 one  0.457  0.606  1.011  2.194  3.924  7.453  65.734
f32 pool 0.461  0.586  0.745  1.101  1.868  3.315  24.679
f16 one  0.353  0.482  0.766  1.265  2.520  4.996      -
f16 pool 0.361  0.505  0.626  0.891  1.384  2.351      -
q8  one  0.446  0.576  0.810  1.339  2.381  4.213      -
q8  pool 0.450  0.581  0.689  0.917  1.392  2.343      -
```

Below 32 the 28 handoffs per token cancel the win; at 32 all three dtypes win by 1.18x
to 1.36x, rising to 2.2x to 2.8x at 2048. Re-derive with `attn_bench` and
`MANTLE_ATTN_MIN_WINDOW` if the pool cap or the machine changes.

Structured matvec splits, for reference: destination slices are chunked *before* the
dispatch so rayon gets disjoint `&mut` (`matvec_group` in `forward.rs`, and
`parallel::bf16_matvec_group`, `parallel::quant_matvec_group`,
`gemm::quant::matvec_packed4_group`). The packed 4-bit kernel needs chunk starts on
8-row boundaries, so force `per` to a multiple of 8.

## Gate

Bit identity, not tolerance. `greedy_dump <model> out.bin` before and
`greedy_dump compare before.bin after.bin` after, on Qwen3-0.6B.k4,
LFM3-1.7B.q8 and one Gemma. A split that changes scheduling but not order must print
`bit-identical true max|delta| 0.000e0`. Anything else means the split moved work,
not just workers.

## Do not

- Do not split by head without fixing the KV head mapping, and do not pass a
  full-length `q` to a chunked context.
- Do not use a threshold that a dtype loses at. q8 moves four times fewer bytes and
  is the limiting case.
- Do not assume a split helps a model without checking its shape: LFM3-1.7B has 11
  attention layers, 1.7% of the step, and Gemma-3-270m has one KV head, so there is
  nothing to split. Both measured as a wash, correctly.
