# Rust port notes

Traps found while porting, with the evidence and the fix. Keep this file for things
that cost time and are not obvious from the code.

## AVX-VNNI intrinsics emit EVEX and SIGILL on Alder Lake

Status: fixed, verified on the i5-12500H (avx2, avxvnni, no avx512).

Rust's `_mm256_dpwssd_epi32` and `_mm256_dpbusd_epi32` compile to the EVEX form:

```
62 f2 75 28 52 c2    vpdpwssd %ymm2,%ymm1,%ymm0
```

`62` is the EVEX prefix. Alder Lake has AVX-VNNI (VEX) but no AVX-512, so executing
it raises `#UD`; a test binary died with SIGILL. Inline asm without a prefix makes the
same choice, so writing `"vpdpwssd ..."` in `asm!` is not a workaround.

The fix is the `{vex}` pseudo-prefix, with literal braces escaped for Rust's asm
parser:

```rust
asm!(
    "{{vex}} vpdpwssd {acc}, {a}, {b}",
    acc = inout(ymm_reg) acc,
    a = in(ymm_reg) a,
    b = in(ymm_reg) b,
    options(pure, nomem, nostack),
);
```

This produces `c4 e2 75 52 d0`, the 3-byte VEX form, and runs.

Guard: any new VNNI use must be checked with `objdump -d | grep vpdp` and must start
with `c4`. The wrapper is `quant::vnni::dpwssd`.

This is not a restriction to VEX. The quant block dot dispatches in this order:

1. `avx512f && avx512bw && avx512vnni`: 32 int16 per zmm, one `vpdpwssd` per block
   (`quant::avx512`). Native EVEX; correct on CPUs that have AVX-512.
2. `avxvnni`: 256-bit VEX `vpdpwssd` per 16 elements (`quant::vnni`). This is the
   only correct encoding when AVX-512 is absent.
3. `avx2`: `vpmaddwd` plus add.
4. scalar.

The AVX-512 tier is compile-verified only: the development machine has no AVX-512,
so it has not executed. `avx512_path_matches_scalar_when_present` runs it wherever
the features exist.

## Kernel benchmark against Go

Fixtures are byte-identical inputs; both sides time one call at a time, best of N.
Go numbers come from `go run ./tools/mcf-fixtures -procs 12`; Rust caps its rayon
pool at 12 physical cores. Machine: i5-12500H, 4 P-cores plus 8 E-cores, 16 logical
CPUs.

| Case | Go 1 core | Rust 1 core | Ratio | Go 12 | Rust 12 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 2048x2048 | 210377 | 183688 | 1.15x | 67950 | 41105 | 1.65x |
| bf16 37x37 | 269 | 153 | 1.76x | 1055 | 154 | 6.85x |
| q8 2048x2048 | 781008 | 186433 | 4.19x | 126396 | 32775 | 3.86x |
| q8 5x96 | 667 | 55 | 12.13x | 861 | 57 | 15.11x |

Best-of wall clock varies 10 to 20% between runs; treat single digits as noise.

The large quant case is the meaningful one: the 4x is the VEX `vpdpwssd` path plus
LLVM's reduction of the per-block store-and-add. Small cases mostly measure Go's
per-call overhead.

BF16 serial reads 8 MB of weights at about 45 GB/s, so it is bandwidth-bound on
one core. At 12 threads it reaches roughly 200 GB/s from L3, and both
implementations approach that ceiling, which is why the gap narrows there.

## Cap the pool at physical cores

SMT siblings cost rather than help on these kernels. Measured on the same
fixtures, Rust only, by forcing `RAYON_NUM_THREADS`:

| Threads | bf16 2048x2048 | q8 2048x2048 |
| --- | ---: | ---: |
| 4 | 101291 ns | 95985 ns |
| 8 | 69333 ns | 66828 ns |
| 12 (physical) | 60934 ns | 56917 ns |
| 16 (logical) | 70023 ns | 73972 ns |

`parallel::init` builds the rayon pool once with `cpu::physical_cores()`, which on
Linux counts unique `topology/thread_siblings_list` groups and clamps the result to
the affinity-aware logical count. It must run before any other rayon call.

## Parity discipline

Every kernel is checked bit-for-bit against a Go-produced output, not against a
recomputed Rust expectation. The fixture generator lives in the reference tree at
`/work/apps/mantle-go/tools/mcf-fixtures` and writes into `rust/fixtures`:

```sh
cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/mcf-fixtures \
    -out /work/apps/mantle/rust/fixtures
cd /work/apps/mantle/rust && cargo test --release
```

Integer reordering is safe (exact); float summation order is not. The quant kernel
keeps the Go order: per-block int32 dot, then `sum += dot * (w_scale * x_scale)` in
block order, chunked only at 256-block boundaries so the order is unchanged.

## MCF: latent UQ writer defect (preserved on purpose)

Go's UQ payload encoder packs indices as one continuous bit stream even when
`cols` is not a multiple of 32. The block-based decoder reads whole 32-element
blocks, so such a payload cannot be read back. The Rust writer reproduces this
byte for byte, because porting a bug and fixing a bug are separate changes.

Fix needs a versioned format change plus a reader that accepts both layouts.
Tracked in `MAP.md`. No shipped model in `/work/models/mcf` hits the path.

## Sampler RNG is not Go's

Go samples with `math/rand`'s lagged-Fibonacci source. Porting it would mean
carrying Go's 607-entry `rngCooked` table. The Rust sampler instead takes an
injected `Rng` and ships SplitMix64 for production. Parity is proved by replaying
the exact `Float64` stream Go consumed: 8 configurations, 32 calls each, selected
index and post-penalty logits identical. Seeded stochastic output is deterministic
in Rust but will not reproduce a Go run; greedy output is identical.

## Reasoning splitter advances by the matched span

Go lowercases the whole buffer and indexes the raw buffer with the lowercased
offsets. When a rune lowercases to a different byte length (U+0130, Kelvin sign),
those offsets shift and Go can slice mid-rune. The Rust port matches tags
case-insensitively and advances by the matched source span. It recognises U+0130 as
`i` and U+212A as `k` so such spellings still parse. Byte-wise chunking is not
fixtured because a token decoder never splits inside a rune; chunkings use rune
boundaries.

## KV cache writes: f16 truncates, it does not round

Go's `core.Float32ToFloat16` shifts the mantissa right by 13 with no rounding,
flushes f32 subnormals to signed zero, and turns f16 overflow into infinity.
`half::f16::from_f32` rounds to nearest even and would differ on most values, so
the engine ports the bit twiddling (`kv::f32_to_f16_trunc`). q8 is
round-half-away-from-zero via `int32(v*inv +/- 0.5)` then clamped to +/-127, and an
all-zero vector yields a zero scale with zero codes. Six fixture cases cover f32,
f16 specials (NaN, Infinity, subnormal, overflow), q8 mixed and all-zero, plus
ring-cache variants for each, all compared at raw bit equality.

## MCF now maps the file read-only

`mcf::File::map` adds a third backing next to in-memory and file-handle: a read-only
`memmap2` mapping. Section and tensor payloads are then borrowed slices into the
mapping, which is what lets a matvec read weight rows with no copy. `File::open`
still preads each requested section and is the right choice for inspection;
`from_bytes` copies the whole container and is for tests. The engine checks mapped
and file-backed reads agree byte for byte on `Qwen3-0.6B.mcf`.

## Generation loop quirks

- Go's `Generator.Run` returns a slice aliasing `ContextTokens`, so a later run
  overwrites an earlier result. The Rust loop returns an owned copy. The fixture
  dump hit this: every earlier run showed the last run's context.
- After the last committed token the Go loop still forwards once more and samples
  once more before the loop condition fails. That advances the KV cache and consumes
  an RNG draw, so a following run continues correctly. The port keeps both.
- Go streaming batches by 32 tokens, 128 decoded characters, or 40 ms once at least
  16 characters are pending. The port emits per token; concatenated output is the
  same and only chunk boundaries differ, which are wall-clock dependent anyway.

## Attention decode optimisations (ADR-008)

Three bit-exact changes to `mantle-attn`, each gated on the Go fixtures (29 cases
plus the 12 bench outputs, every case rerun at four scores-buffer sizes) and an
alternating A/B pinned to CPU 4.

- **q8 across positions.** `DotQ8` is a sequential scalar sum, so the K dot puts one
  cache position per lane (8x8 transpose of the converted rows) and keeps each
  lane's order. Multiply then add, never FMA: `DotQ8` rounds the product.
- **GQA grouping needs scratch.** Heads sharing a KV head run in one pass only when
  `scores_buf` holds a window per head. Size it at
  `min(n_head / kv_heads, MAX_GROUP) * max_window`; with exactly one window the
  kernel runs per head, as before. Go never reads the buffer back.
- **F16C quiets signalling NaNs.** `vcvtph2ps` sets the quiet bit on the 1022 sNaN
  halves where Go's `fp16ToF32` keeps it clear; every other pattern is identical.
  Outputs do not change because each converted value feeds a multiply or FMA,
  which quiets the operand the same way in both. `snan_f16_hd16` puts one sNaN in
  K (through softmax) and one in V (one lane only) and matches Go bit for bit.
- **Pin the Go benchmark too.** The first `go_ns` in `attn/fixtures/meta.json` came
  from an unpinned run and was 1.2 to 1.4x slower than Go pinned to the same core.
  It is now the best of three runs under `taskset -c 4`, stable to 1-3%. Only the
  timings changed: all 182 existing fixture files regenerated byte-identical.

| Case (ns, CPU 4) | Go | Port | Optimised | Gain | vs Go |
| --- | ---: | ---: | ---: | ---: | ---: |
| hd128 full f32 | 577367 | 104715 | 71509 | 1.46x | 8.07x |
| hd128 full f16 | 1116355 | 264190 | 75395 | 3.50x | 14.81x |
| hd128 full q8 | 1078319 | 623971 | 77908 | 8.01x | 13.84x |
| hd64 full q8 | 547229 | 324480 | 56369 | 5.76x | 9.71x |
