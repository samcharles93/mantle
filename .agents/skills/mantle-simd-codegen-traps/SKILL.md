---
name: mantle-simd-codegen-traps
description: Diagnose a Rust SIMD kernel that is far slower than its instruction count allows, on Mantle or anywhere with intrinsics. Use when a vectorised helper measures 10x to 50x off expectations, when silu/gelu/exp/tanh loops are hot, when asked does this inline, why is this call out of line, target_feature, inline(always), vzeroupper, or when reading objdump output for cycles per element.
---

# SIMD codegen traps in this tree

## Symptom first

A helper that should cost a few cycles per element costs 30 to 60. Measure with
`rdtsc`, not wall clock, so the answer does not depend on a drifting clock:
`rust/engine/examples/act_cycles.rs` and `inline_audit.rs` are the patterns
(`_mm_lfence` then `_mm_rdtsc`).

## The two rules that bite

**1. `#[target_feature]` callees do not inline into a caller without those features.**
So a feature-gated kernel called from a plain function stays an out-of-line call at
every call site. When that call site is inside a per-row or per-block loop, the call
and its argument spills are the whole cost.

**2. `#[inline(always)]` cannot be combined with `#[target_feature]`.**
`rustc` refuses with "cannot use `#[inline(always)]` with `#[target_feature]`" (tested
on 1.100.0). Plain `#[inline]` on a target_feature function is accepted and is only a
hint.

## What it looks like in objdump

The signature of a non-inlined vector helper:

```
vmovaps %ymm1,(%rsp)        ; spill an argument
vmovaps %ymm0,0x20(%rsp)
vzeroupper
call    ...fast_exp8...
vaddps  0x40(%rsp),%ymm1,%ymm0   ; reload the result
```

Detector that found the one real case here:

```
objdump -d --no-show-raw-insn <binary> | python3 - <<'EOF'
import re,sys
lines=[l for l in sys.stdin]
for i,l in enumerate(lines):
    m=re.search(r'call\s+[0-9a-f]+ <([^>]+)>',l)
    if not m: continue
    back=lines[max(0,i-20):i]
    if any(re.search(r'vmovap[sd]\s+%ymm\d+,0x[0-9a-f]*\(%rsp\)',b) for b in back):
        print(m.group(1))
EOF
```

## The case that mattered, and the case that did not

**Fixed: `fast_exp8` in `rust/ops/src/fastmath.rs:181`, reached from `silu8`
(`rust/ops/src/fastmath.rs:229`) inside `silu_chunks`
(`rust/ops/src/fastmath.rs:296`).** It had `#[inline]` and no `#[target_feature]` of its
own, yet rustc emitted it out of line, so every 8 elements paid a call, two spills, a
reload and a `vzeroupper`. `silu_vec` over 3072 elements measured 157,218 cycles
(51.2 per element); `gelu_vec` 204,569. Changing four helpers to `#[inline(always)]`
(`fast_exp8`, `sigmoid8`, `silu8`, `gelu8`) gave 5,013 and 9,014 cycles (31x and 22x)
and 13.7% end to end (17.628 to 15.222 ms/token, best of three alternating pairs).
This is safe because those helpers carry no `#[target_feature]`: they are only ever
instantiated inside an AVX2 caller.

**Reverted: the grouped attention kernels in `rust/attn/src/simd.rs`.** Eight
`#[target_feature]` kernels (`dot_f32_group`, `dot_f16_group`, `dot_f16_group_f16c`,
`dot_q8_x8_group`, `accumulate_scaled_{f32,f16,f16c,q8}_group`) are called once per KV
row. Matching features on a new caller (`run_group_avx2`) plus `#[inline]` on the
kernels plus `#[inline(always)]` on the safe wrappers did inline them, confirmed in
objdump, and made things **slower**: f32 +3.8%, f16 +7.7%, q8 +1.0% (`attn_bench`,
best of three). Those kernels are stride bound, not call bound, so removing the call
changed nothing while the duplicated body cost I-cache.

Lesson: inline hints are worth testing per kernel, never assumed, and a call that
costs 40 of 53 cycles in isolation can cost nothing inside a memory-bound loop.

## mul_add

`f32::mul_add` compiles to a single `vfmadd` when the enclosing function has FMA
enabled; it becomes a libm call when it does not. Check the binary rather than the
source:

```
objdump -d <binary> | grep -c "call.*fmaf"   # want 0
objdump -d <binary> | grep -c vfmadd          # want > 0
```

Measured here: 0 and 24. The repo uses `mul_add` only where FMA is required for bit parity, so keep
that pairing: swapping `a * b + c` for `mul_add` changes the last bits.

## Do not

- Do not add `#[inline(always)]` to a `#[target_feature]` function, it will not
  compile.
- Do not assume a matched-feature caller is a win. A/B it (`attn_bench`, `act_cycles`).
- Do not duplicate a target_feature body into a baseline function to force inlining:
  the emitted code would run AVX2 in a function compiled for the baseline target.
