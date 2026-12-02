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

## Batched prefill is chunk-dependent in Go for BF16

Go picks `MatMatBF16` at 16 rows or fewer and `GemmParWT` above, and the two order
one output's summation differently. Its own batched path is therefore not
bit-identical to its token-by-token path above 16 rows: chunk 1 versus 17 at length
17 moves logits by 2.885e-5 (Qwen3) and 1.779e-4 (LFM3), with no greedy token
changed. Quantized K4 is exactly chunk-invariant. The port matches Go's batched
output, which means keeping Go's threshold; a "chunk boundaries cannot change the
result" rule would have contradicted parity.

## Two CUDA reference kernels are wrong outside their usual shapes

Both are fixed (2026-11-29) under ADR-009. `fused_rmsnorm_matvec` now runs the
`row >= rows` return after the block reduction, so a partial final block contributes
the same partial sums a full block would. Reproducer (rows 1, cols 95, identical
inputs): before the fix the first output was 29.922931671 cold and 0.067804486 after
an unrelated rmsnorm launch; after the fix every run is 5.245689392 and bit-identical
to the CPU reference. `softmax_rows` gates its `float4` loads on row alignment and a
four-element tail, so cols 31, 33 and 257 no longer fault with CUDA 716. All 372
valid-shape fixtures still pass bit-exactly; 60 new CPU-reference fixtures cover the
previously undefined shapes at atol 1e-6, rtol 1e-5, worst measured 3.6e-7.

- `fused_rmsnorm_matvec` executes `if (row >= rows) return;` before the
  shared-memory reduction, so a final block of fewer than 256 rows folds
  uninitialised shared memory. Identical buffers produced first outputs of 9.979649,
  4.958986 and 5.162273 depending on the previously launched kernel;
  `compute-sanitizer` reports no global-memory error. Fixtures use rows % 256 == 0.
- `softmax_rows` loads `float4` at `row * cols`, so any `cols` not a multiple of 4
  faults with CUDA 716 (misaligned address). Fixtures use multiples of four.

Both only change behaviour that was already undefined. Valid shapes must stay
bit-identical, and each fix needs a fixture with arbitrary rows/cols checked against
the CPU reference.

## Device decode reproduces Go CUDA bit-for-bit

The first device-resident decode path (`cuda/src/device.rs`, milestone A) matches
the Go CUDA fixture with a max-abs difference of exactly zero on the embedding, all
28 Qwen3-0.6B layer residuals, the prompt logits and the logits after each of 16
greedy tokens. 16/16 greedy ids match. The fixture is regenerated with:

```sh
cd /work/apps/mantle-go
GOEXPERIMENT=simd CGO_LDFLAGS="-L/usr/local/cuda-13.2/lib64" \
    go run -tags cuda ./tools/cuda-fixtures \
    -out /work/apps/mantle/rust/cuda/fixtures -only device_decode
```

What makes it exact, and is easy to break:

- Dense projections must go through `cublasGemmEx`, not `fused_rmsnorm_matvec_bf16`.
  The Go host layer leaves `MANTLE_CUDA_FUSE` off, so it runs `RMSNormF32` and then
  cuBLAS over a BF16 conversion of the f32 activation (`CUBLAS_GEMM_DEFAULT`,
  BF16 inputs, f32 accumulate). A different GEMM changes the last bits.
- `DeviceRMSNorm` in Go prefetches the norm with the same `rmsnorm_f32_kernel`, so
  the device path uses that kernel rather than folding normalization into the
  projection.
- Go's FFN fast path converts the normalized input to BF16 once and runs up and
  gate from it. Converting separately is numerically identical here, but the fixture
  test keeps the single conversion.
- The Go fixture disables hidden taps before its timed greedy loop. With taps on,
  `captureTapRow` synchronises the residual once per layer and the measured figure
  is about 78 tok/s instead of 103. The fixture's `decode_tps` is the tap-free
  number so it compares with `mantle run --backend cuda` (97-101 tok/s on the same
  prompt) and with the Rust path (99-105 tok/s).
- The token embedding is widened to f32 at load. Copying the raw BF16 row into an
  f32 buffer would be wrong, and there is no BF16-to-f32 kernel in the preserved
  kernel set. Widening costs 311 MiB of f32 residency but keeps the token path a
  device-to-device copy with no host transfer.
- Qwen3-0.6B declares `hidden_act: silu`, but the engine loader leaves
  `ffn_activation` empty. The device loader treats empty as SiLU, matching the
  engine's `contains("gelu")` test; rejecting empty would reject the model.
- The safe `rmsnorm_batched` wrappers require a weight of `heads * head_dim`
  elements while the kernel reads a `head_dim` prefix. The device path uploads the
  head norm repeated per head, which satisfies the wrapper and is read identically.

## CUDA shortconv: Go runs dense short-conv on the host

Go's `ShortConvBlock` CUDA fast path only accepts quantized projections; with a dense
BF16 in/out projection `ensureQuantMat` fails and Go falls back to the host depthwise
conv with separate multiply and add. The preserved CUDA kernel is FMA-contracted, so
a naive device port matched the prompt taps but diverged at greedy step 14 on LFM3
BF16. `mantleCudaShortConvDepthwiseExact` pins `__fmul_rn`/`__fadd_rn` and keeps
dense short-conv on device with no mid-token syncs; quantized LFM3 keeps the FMA
kernel, which matches Go's device path.

## Prefill attention: a tile of rows shares one K/V row read, and stays bit-exact

A prompt chunk is a run of consecutive positions, so almost every row of a tile
reads the same cache rows. The per-row loop called `run_attn_heads` once per row and
therefore loaded and converted each K and V row again for every row of the chunk.
`attn::prefill::run_attn_prefill` runs up to `MAX_TILE_ROWS` (4) rows together:
positions are visited in ascending order, and at each position the rows that reach
it form a contiguous interval (window starts and query positions both rise with the
row index). That interval's `rows * group` query vectors share one K-row conversion
and one V-row read.

Bit-exactness with the per-row kernel is not approximate, and it constrains the
design:

- Key dots go through the same grouped kernels (`dot_f32_group`, `dot_f16_group`,
  `dot_q8_x8_group`), whose per-query-vector reduction order does not depend on how
  many vectors share a call, so a lane's bits are unchanged.
- Softcap and softmax still touch one query vector's row at a time.
- The value loop only ever accumulates positions inside a query vector's own window:
  the interval excludes rows whose window has not opened or has already closed. That
  matters because a `p * v` term added outside a window would add `+0.0` to a lane
  that could be exactly `-0.0`, and the negative-zero test in `attn/src/prefill.rs`
  pins it.
- A tile may not straddle the attention ring, and a chunk that wraps the ring keeps
  the per-row store-and-attend order: a later row's store can overwrite a slot an
  earlier row still reads.

q8 keeps the decode kernel's eight-positions-per-call shape, one position per lane,
because the participating row set changes within a block of eight; f32 and f16 share
one converted K row across the interval.

Measured on the i5-12500H, single core, `cargo bench -p mantle-attn --bench attn`,
GQA 4:1 (16 query heads over 4 KV heads), head_dim 128, 512-position window, best of
200 (machine under load, so treat as ±10%):

| KV cache | rows | per-row | tiled | ratio |
| --- | ---: | ---: | ---: | ---: |
| f16 | 1 | 219014 ns | 214285 ns | 1.02x |
| f16 | 2 | 436750 ns | 374441 ns | 1.17x |
| f16 | 4 | 896043 ns | 777713 ns | 1.15x |
| q8 | 1 | 204490 ns | 226838 ns | 0.90x |
| q8 | 2 | 408382 ns | 408857 ns | 1.00x |
| q8 | 4 | 807302 ns | 768916 ns | 1.05x |

The gain is smaller than the row count suggests because the grouped kernels already
amortise one KV row over four query heads, and a 256-byte K row is L1-resident once
the first row of the tile touches it. Two rows per call (eight query vectors) is the
sweet spot; four rows split into two calls and lose a little. What the tile really
buys is that rows no longer serialise: the engine runs tiles in parallel over the
physical-core-capped rayon pool, which the port previously did not do at all on this
path.

Score memory is the tile's cost: `rows * group * window` floats per worker, capped at
`TILE_SCORE_BUDGET` (65536 floats). A window wider than that budget lowers the row
count rather than growing the buffer, so a 32k-token full-attention prompt runs one
row per tile and keeps only the parallelism.

## Device prefill: Go CUDA batches the whole prompt, there are no chunks

`GraphRuntime.PrefillTokens` (`internal/backend/cuda/prefill_batch.go`) builds one
plan with `n = len(tokens)` and runs every layer once over `[n, hidden]`. The 64-row
chunk loop and the 16-row BF16 threshold belong to the CPU path (above). On CUDA the
shape-dependent choices are the cuBLAS algorithm (picked from `n`) and the quant
kernel: `n >= 16` selects the hi/lo tensor-core GEMM when the weight and scratch are
16-byte aligned, anything smaller the f32-activation batch kernel, and the n = 1
output head always takes the f32 batch kernel. Splitting the prompt would change
which of these runs, so `DeviceModel::prefill` is one batch per call and a second call
is a second batch at the new start position, as in Go.

Gate, as ported: refuse (token by token, reason in `DeviceModel::last_prefill`) for
fewer than two tokens, a KV row that is not a multiple of 32, a `NoRoPE` layer or a
RoPE table longer than half the head dimension, and a batch scratch that does not
allocate. Go also refuses a prompt that passes the context length; the port returns
`ContextExceeded` up front instead, since the token-by-token path it would fall back
to fails midway with state already written. Out-of-range tokens are likewise an error
before any state changes.

Ring: LFM3-1.7B has `sliding_window = 256` on every second attention layer, so those
layers hold a 256-slot ring (`cache_len = 256`) inside a 512-position context. A
328-token prompt wraps that ring and Go still runs it tiled, through the
`windowRing` branch of `prefillAttentionOK` (the window fits the ring), storing only
the last 256 rows. The wrapper refusal (`check_prefill_ring`) therefore never fires on
a model both hosts accept: a full-attention layer cannot wrap because Go's gate has
already required `pos + n <= max_context`, and a sliding layer is the window case. No
real container reaches Go's two untiled attention branches either, so those ports
(`BatchRows`, `PerRow`) have no Go fixture; `untiled_attention_fallbacks_agree_with_tiled`
holds them to the tiled result (same argmax, max |diff| 1.5e-3 on the ring prompt,
128k differing bits, as expected for a different kernel) and is explicitly not a bit
gate.

Result: prompt logits are bit-identical to Go CUDA for every case (multi, split,
ring, single) on Qwen3-0.6B bf16 and k4 and LFM3-1.7B q8 and k4, and all 16 greedy
tokens match. No case was order-dependent, so nothing here loosens a fixture. Warm
prompt throughput on the RTX 3050 (100 tokens, one call, Rust against Go): Qwen3 bf16
5484 against 4883 tok/s, Qwen3 k4 2796 against 2786, LFM3 q8 1172 against 1154, LFM3
k4 1169 against 1149; the 328-token ring prompt runs 1264 against 1260 (q8) and 1244
against 1227 (k4). Both sides pay the same per-call scratch allocation, and a cold
first call is slower on both (Qwen3 bf16 2305 against 1469).

## Trace sink: captures, disabled cost, and the Gemma 4 gap

`runtime::TraceSink` plus `Model::forward_token_with_trace` are the per-token
capture the `trace` subcommand needs, ported from Go's `tokenTrace` in
`internal/backend/simd/trace.go`. The forward pass already had one tap path, the
residual-stream closure behind `forward_token_with_taps` and `HiddenTaps`; that
closure is now one small `TraceSink` implementation (`HiddenTapSink`), so there is
one capture mechanism rather than two.

What a sink receives, per token, in call order:

| Method | Go field | Taken at |
| --- | --- | --- |
| `hidden_state(-1)` | `inputs_embeds` / `hidden_states[0]` | after the embedding |
| `attention_output(l)` | `attention_outputs[l]` | attention branch after any post-attention norm, before its residual add |
| `ffn_output(l)` | `ffn_outputs[l]` | FFN block after any post-FFN norm, before its residual add |
| `post_ffn_hidden(l)` | `post_ffn_hidden_states[l]` | residual after the FFN add, before the Gemma 4 PLE residual and layer scale |
| `hidden_state(l)` | `hidden_states[l+1]` | after the whole layer |

That is the whole surface, and it is exactly Go's trace. The residual *between*
the two adds is not captured, so the gate checks the two residual identities
composed: `(residual_before + attention_output) + ffn_output` against
`post_ffn_hidden`. A fifth arrow for the middle residual would exist only for the
test.

Disabled cost: `forward_token` passes `None`, so each capture site is one
`Option` test (four per layer: attention output, FFN output, post-FFN residual,
layer output; plus one for the embedding) and nothing else. No allocation, no
copy, no data-dependent branch. The arithmetic is untouched, which the
self-baseline gate confirms: regenerating `testdata/greedy_qwen3-0.6b-k4.json`
after this change rewrites the file with identical bytes, so the pinned logits
hashes still match without being regenerated.

Gate: `engine/tests/trace_capture.rs` records one Qwen3-0.6B.k4 forward and
checks the composed identity per layer, plus `post_ffn_hidden ==
hidden_states[layer+1]`. Both are **exact-bit** on this model: all 28 layers, 0 of
1024 lanes differ, max|diff| 0. It is exact because the test repeats the same two
f32 adds in the forward's operand order on a model with `residual_scale` 1 and no
BF16 rounding.

What the check cannot see, and the numbers behind it:

- One lane of the attention branch moved by one ULP is absorbed by the residual
  add: the composed value is bit-identical, so the check passes. That is a limit
  of the composed form, not of the sink. Every lane moved by one ULP is caught:
  650 of 1024 lanes differ, max|diff| 1.19e-7.
- Capturing `attention_output` or `ffn_output` after its residual add instead of
  before it is caught at 1024 of 1024 lanes, max|diff| 5.5e-1 and 9.6e-1, which
  is the size of the branch the wrong capture adds twice.
- Qwen3-0.6B has no post-attention norm and no post-FFN norm, so the gate cannot
  tell which side of those norms a capture sits on, and it has no MoE, short-conv
  or DeltaNet layer to speak for those branches.

Two gaps, both deliberate:

- **Gemma 4 per-layer inputs are not captured.** `per_layer_residual_outputs`,
  `per_layer_inputs_raw` and `per_layer_inputs_projected` are absent from the
  sink, so a Gemma 4 trace is missing them rather than reporting empty rows.
  They belong to a later unit.
- **Gemma 4 residual identities are rounding-limited.** A Gemma 4 block rounds
  every residual add to BF16, so the composed identity holds only up to that
  rounding, and `post_ffn_hidden` is not the layer output there because the PLE
  residual and the layer scale follow it. The gate runs on Qwen3-0.6B for exactly
  this reason and says nothing about Gemma 4.

## The trace JSON is written by hand, because Go's bytes are not serde's

`mantle trace` writes Go's `json.MarshalIndent(v, "", "  ")` output plus the
newline `writeJSON` appends, and it has to be the same bytes. `serde` gets three
things differently, so `app/src/trace.rs` emits the document itself: field order
from the Go struct, the two-space layout, and each value spelled the way Go
spells it.

- **Escaping.** Go's encoder is HTML-safe by default: `<`, `>` and `&` become
  `\u003c`, `\u003e` and `\u0026`, and U+2028/U+2029 are escaped unconditionally.
  Both reachable in practice — every ChatML rendered prompt opens with
  `<|im_start|>`, and an ampersand only needs a prompt to contain one. `serde`
  leaves them raw. Control characters other than `\n`, `\r` and `\t` are
  `\u00XX` with lowercase hex; `serde` writes `\b` and `\f` instead. Non-ASCII
  stays raw (`Ċ`, the Qwen byte-level escape for a newline, appears in every
  `tokens` array).
- **Float spelling.** Go uses `strconv.AppendFloat` at the value's own width:
  shortest round-trip digits, `f` form unless the magnitude is below 1e-6 or at
  least 1e21, and in `e` form a two-digit padded exponent except that Go drops a
  leading zero on a negative one (`1e-07` prints as `1e-7`). The cutoffs compare
  as `float32` for an `f32` field, so the nearest `f32` to 1e-6 stays positional.
- **Float ties.** Rust's shortest spelling rounds an exact decimal tie away from
  zero and Go's Ryu rounds it to even, so `1.39453125f32` is `1.3945313` from
  `Display` and `1.3945312` from Go, and `202.974029541015625f64` is
  `202.97402954101563` against `202.97402954101562`. These are not rare: one
  9-token Qwen3 prompt hits both. The writer therefore takes the digit count from
  Rust's shortest form and the digits from one `{:.N e}` format at that length,
  which is correctly rounded with ties to even and agrees with Ryu.

The summary file is the same writer over Go's `traceSummary`, including its
`omitempty` set (the three per-layer fields, and the three capture arrays when
they are empty) and its default path: Go's `filepath.Ext` stops at the last
separator, so only a dot in the file name is an extension, and `.x` counts.

Gate, one Qwen3-0.6B.k4 run against `cmd/mantle`'s `trace`: the trace JSON
(23,290,654 bytes) and its summary (26,634 bytes) are byte-identical, and so are
the same pair for gemma-3-270m-it.k4, Falcon-H1-Tiny-90M-Instruct, `--system`,
`--no-template` with `<`, `>` and `&` in the prompt, a non-ASCII prompt,
`--summary-out` and a nested `--out` that has to be created. `app/src/trace.rs`
pins the field order, the escaping and the tie spelling on a hand-built trace so
the gate survives the Go binary.

What the port does not do:

- **Gemma 4 per-layer vectors are printed as a reason, not as arrays.**
  `per_layer_residual_outputs`, `per_layer_inputs_raw` and
  `per_layer_inputs_projected` are outside the sink (above), so a model with
  per-layer inputs gets one stderr line naming them as not captured and the JSON
  omits them, which is also what Go's `omitempty` does for every model without
  them. Go cannot trace `gemma-4-E2B-it.k4` at all without `--text-only`, so the
  two sides cannot be diffed on it here.
- **`--hf-config` is not ported.** Go's loader applies it before the model is
  built; the Rust loader reads the config section from the container itself, so
  the flag needs a loader seam rather than a flag. `--no-quant-cache` is absent
  for the same reason it is absent from the ported `run`.
- **The CUDA refusal names a Rust type.** The wording is Go's
  (`error: trace requires CPU SIMD runtime, got %T`) but `%T` prints
  `mantle_cuda::DeviceModel` where Go prints `*cuda.GraphRuntime`, and this build
  has no `cuda` feature, so the message it reaches first is `load mcf model: this
  binary was built without CUDA`.
- **Chatter is plainer.** Go logs four INFO lines through its logger; this binary
  prints `loading MCF model path=...` and the `trace saved ...` summary on stderr
  and nothing on stdout, which is the shape Go's terminal output has.

## The config file is written in yaml.v3's scalar style

`config init` and `config show` write `serde_yaml_ng`'s document, then restyle the
scalars in `config::go_yaml`, because serde and yaml.v3 disagree in two places a
config file reaches:

- an empty string is `''` for serde and `""` for yaml.v3, which every `config init`
  hits on `tooldefs_dir` and `system_prompt_template`;
- an integral float keeps its fraction for serde (`1.0`) and loses it for yaml.v3
  (`1`), which a hand-edited `temperature: 1` reaches.

A float big enough for exponent notation still spells differently (`1e20` against
yaml.v3's `1e+20`); the comment on `go_yaml` says so and every config float is a
small probability or penalty.

Gate, both binaries against a throwaway `XDG_CONFIG_HOME`, stdout and the written
file diffed: `config path`, `config show` with no file, `config init`, `config show`
after `init`, `config init` over an existing file, `config show` on a hand-written
file (comment, unknown key, integral float, quoted `"true"`, `:` in a value), `config
show` on a malformed file, and no `HOME`/relative `XDG_CONFIG_HOME`: zero
differences in every case. Exit codes agree too: `init` overwriting is 1, everything
else 0. `init`'s stderr matches Go's `config:` messages; Go also emits an INFO log
line on stderr there, which this binary has no logger for yet, and an I/O failure's
text is Rust's, not Go's (`os error 13` against `permission denied`).

`log_level`, `log_format`, `tooldefs_dir`, `system_prompt_template` and
`server_address` are written and read by nothing outside `serve`, which is out of
scope, so they are inert keys the port still prints. `stream_mode` is inert for the
same reason in `run`: Go's `applyRunConfig` sets it, but this `run` streams
unconditionally and has no stream-mode flag to apply it to. The four sampling keys
and `min_p` are the next section.

`run`'s precedence is Go's: a config value applies only where the flag was not set,
where "set" is `ArgMatches::value_source` being `CommandLine` or `EnvVariable`, the
same set urfave/cli marks when it fills a flag from its environment. `Option::is_some`
would be wrong for `steps`, `seed`, `max_context` and `backend`, which all carry
defaults. `models_dir` therefore resolves flag, then `MANTLE_MODELS_DIR`, then the
config file, which is Go's order because `applyRunConfig` skips a flag the environment
already set.

## Four config sampling keys are inert in `run`, and that is Go's behaviour

`temperature`, `top_k`, `top_p` and `repeat_penalty` are written by `config init` and
read by `run`, and in both binaries they then do nothing. Go's `applyRunConfig`
assigns them into `temp`/`topK`/`topP`/`repeatPenalty`, but `run` next calls
`inference.ResolveRequest(baseOpts, genDefaults)` with those four in `baseOpts` only
when the flag was explicitly set, and reassigns `temp = previewReq.Temperature` and
friends from the result. So the config's values are overwritten by the model's
`generation_config` before any sampler sees them. The port preserves that: `run`
reads the keys and does not apply them. This is a Go defect kept on purpose, not an
unfinished port; fixing it here would make `--show-config` describe a run that did not
happen.

`min_p` is the exception and is applied from the config file when `--min-p` is absent.
Go does that inline in the action, after the `ResolveRequest` that discards the other
four, and the guard is `IsSet("min-p")`, which is false when the flag is absent.

Evidence, on gemma-3-270m-it.k4, a config file holding `temperature: 0.3`, `top_k: 5`,
`top_p: 0.4`, `repeat_penalty: 1.7`, `steps: 7`, `seed: 11`, `max_context: 2048`,
`backend: cpu` and `--show-config`:

```
kv cache config cache_type_k=f16 cache_type_v=f16 max_context=2048
sampling config temp=0.8 temp_source=default top_k=64 top_k_source=generation_config
  top_p=0.95 top_p_source=generation_config repeat_penalty=1.1 repeat_penalty_source=default
```

`max_context` followed the file (4096 without it) while the four sampling values are
the ones a run with no config file prints. The Rust tests hold both halves: one
asserts the four are left unset and the sampler keeps Go's defaults, one asserts the
config's `min_p` is used and that it falls back to the port's own default.

`min_p`'s default is a separate, older difference: Go's `--min-p` default is 0.05 and
`SamplerConfig::default()` here is 0.0, so a run with no flag and no config samples
without a min-p cut-off on the Rust side. Unchanged by this unit and not gated by it.

## A declared multimodal tower is not a load error

`LFM3-Omni-2B` declares both `audio_encoder_config` and `vision_config` in one
container, and carries the tensors for both: it is the VL checkpoint with an
audio encoder merged in. The loader builds every tower it can construct and
records the rest in `Instance::declared_towers`; `Instance::require_tower` then
refuses a request that needs an unbuilt tower with the model and the tower named:

```
gemma4: vision tower declared but not built in this binary
```

What decides whether this build constructs the vision tower is
`vision_config.model_type`, not the presence of tensor names: `lfm3_vl_vision` is
built, and `gemma4_vision` (which `gemma-4-E2B-it` declares) is only recorded. A
container declaring no vision encoder is refused with `no vision tower`.

Two rules follow:

- Never fail the load because of a tower the build cannot construct. A checkpoint
  whose text decoder runs is worth loading; Go reaches the same state with
  `--text-only`, and defers the failure to the request.
- Never answer a media request with text. The refusal is named at request time,
  never an empty result and never a silent fallback.

Gate: `engine/tests/vision_tower.rs` loads `gemma-4-E2B-it.k4` (declared, not
built) and `Qwen3-0.6B.k4` (nothing declared) and asserts both refusals;
`engine/tests/audio_tower.rs` asserts the Omni container builds both towers it
declares.

## The audio projector is not the FFN activation

Go's `Gelu` (`ops.go:142`) is the `gelu_pytorch_tanh` approximation every decoder
FFN uses. The multimodal projectors use the exact erf form instead
(`geluExact`, `vision_lfm3vl.go:654`), exposed here as
`mantle_ops::activations::gelu_exact`. The two differ by up to 4.4e-4, which is
above the 5e-3 feature tolerance only by a factor of ten, so swapping one for the
other looks like accumulated noise rather than a wrong function. Go's
`math.Erf` is ported (`ops::gomath::go_erf`) so the value matches Go's, not
glibc's.

The projector's LayerNorm also uses `nn.LayerNorm`'s default eps of 1e-5, not the
`projector_layer_norm_eps: 1e-6` that the Omni config carries; the fixture cannot
tell them apart at 5e-3, and this port follows Go. The vision projector is the
other way round: it does read the config's epsilon, so the two towers must not
share one projector struct's constants.

The SiLU is the exact division form (`x / (1 + exp(-x))` with the exponential in
f64 narrowed to f32), not `mantle_ops::activations::silu`, which is Go's fast
approximation.

## The audio feature fixture has two useful residuals

`engine/tests/audio_tower.rs` reports two numbers for the same comparison against
`lfm3omni_feats.f32`, because they measure different things:

| Input to the tower | max abs diff | What it isolates |
| --- | ---: | --- |
| the reference log-mel (`lfm3omni_mel.f32`) | 7.7e-7 | the tower and projector alone |
| the front end's own log-mel from the WAV | 5.0e-4 | the port end to end, front end included |

Go's reference test reports the second number only, because it feeds the tower the
mel it just computed. Feeding the reference mel is the sharper gate: a structural
tower bug lands between 0.07 and 0.9, and the wrong-input variant in the test (the
same mel with every frame rotated by one) measures 0.22, and the log-mel itself
matches the reference to 2.5e-2.

## The processor's feature_extractor block has no serde type in mantle-audio

`mantle-audio` depends on nothing, deliberately, so `FeatureExtractorConfig` there
has no `Deserialize`. The JSON block is parsed in `mantle_model::processor`
(`ProcessorFeatureExtractor`) and converted once, in the engine's audio config
build. Do not add serde to `mantle-audio` to remove the copy: the conversion is
also where a block that disagrees with the tower's `num_mel_bins` is refused.

A block replaces the whole front-end configuration rather than merging with the
canonical defaults, which is what Go's unmarshal into a zeroed struct does: a
block missing `log_floor` decodes to 0 and is rejected, not defaulted to -12.

## The vision payload order is the tower's index space

The patch payload `mantle_ops::vision` produces is merge-block-major, and that
order is what the vision tower indexes everything by: the axial RoPE position of
a patch, the merge the projector folds, and the sequence the attention layers run
over. Only the depthwise convolution reindexes onto the raster grid, because a
3x3 window needs spatial neighbours; it maps back before multiplying the output
gate. So a payload in raster order gives a finite, plausible-looking feature set
that is entirely wrong: 0.25 on the 256 image, 0.21 on the 100x70 one.

Gate, `engine/tests/vision_tower.rs`, against the HF reference features, Go's
tolerance of 1e-4:

| Case | max abs diff | raster-ordered payload |
| --- | ---: | ---: |
| 256x256 image, grid [1 16 16] | 1.3e-6 | 2.5e-1 |
| 100x70 image resized to 320x224, grid [1 14 20] | 2.3e-6 | 2.1e-1 |

The second case is the one that matters: it runs the resize path and a
non-square, non-256 grid, so a positional table built for a square grid or a
raster walk that assumes a power-of-two width fails there and passes on the
square image.

Attention never crosses a frame, so a video is exactly as many single-frame
encodes as it has temporal slots, and the test asserts that at zero difference on
the four-frame fixture (grid `[2 16 16]`), whose two slots' own rows differ by
0.19. That equality is the only gate on the temporal axis: no fixture carries
reference video features, because HF's reference for video is the logits, not the
tower output.

## One scoring path and one softmax path for attention

`ops::attention` now holds everything three callers share:

- `scaled_dot` is the only score: a head-width dot at the caller's scale.
- `attention_softmax` is the only softmax: max, `f32::exp`, one reciprocal, weights
  in place. A masked-out score arrives as `-inf` and leaves as weight zero.
- `cached_attention` adds the causal and window masks, the sink logit and the
  per-distance bias on top of those two.
- `encoder_attention` adds nothing: every query of a segment scores every key of
  that segment, in both directions.

The encoder form is a separate function, not a third `AttentionMask` mode, because
its segment boundary is the slice it is handed: a mode would have to carry a
per-query segment index, and the vision tower's caller already has the bounds. Do
not fold it into the mask enum.

The audio tower calls `cached_attention` per token. Its window is exactly the
cached form's: `first = t + 1 - window.min(t + 1)` is "distance < window", and an
absent window (`usize::MAX`) is the plain causal mask. Its Q/K RMSNorm and 1D RoPE
stay in `engine::audio`, as the vision tower's per-head norms and axial 2D RoPE stay
in `engine::vision`; those are tower-specific and the op takes post-RoPE Q/K.

Both towers used to softmax through `ops::softmax` (`fast_exp`); the shared path
uses `f32::exp`, which is what HF computes. That is a change in arithmetic, not a
rounding move, so the tower gates were measured on both sides of it:

| Gate | before | after | tolerance |
| --- | ---: | ---: | ---: |
| vision 256x256 features | 1.3e-6 | 1.6e-6 | 1e-4 |
| vision 100x70 features | 2.3e-6 | 2.0e-6 | 1e-4 |
| vision whole-video against per-slot rows | 0 | 0 | bit equality |
| audio features, reference log-mel | 7.7e-7 | 9.5e-7 | 5e-3 |
| audio features, from the WAV | 5.0455e-4 | 5.0457e-4 | 5e-3 |

Do not "restore" `fast_exp` here to make a diff smaller: `cached_attention` is
bit-identical to what it computed before the extraction, which is the contract the
decoder is held to.

## LFM3-VL did not load at all before the tower landed

`ensure_supported_arch` listed `lfm3` and `lfm3_omni` but not `lfm3_vl`, so
`LFM3-VL-2B.mcf` was refused as outside the text slice. There is therefore no
before/after logit number for that container: the gate is the HF reference's
text-only prompt (top-10 logits at 2e-3 and eight greedy tokens), which pins the
decoder independently of either implementation, plus the parity tier for every
other model. What the loader change must not do is change the text path, and it
does not: the tower is built after the decoder and nothing in the forward reads
`Instance::vision`.

## Two short-conv step forms, and why they are not one

`ops::short_conv_static_step` / `short_conv_dynamic_step` (the Inkling path) and
`forward::short_conv_token` (the decoder and the audio tower) both step a
depthwise causal convolution with a shift register, and they stay apart because
their arithmetic differs:

- The `ops` form returns `(sum + x) / scale`, with `scale = sqrt(kernel + 1)` for
  the static case: Inkling's post-conv normalisation.
- The decoder's returns `sum`, adding nothing and dividing by nothing.

Sharing the loop would mean a scale parameter and a tap-order parameter, to save
about ten lines. Two parameters that only one caller ever sets is a worse API than
the duplication, so the loops stay separate until a third caller wants one of them.

The shared part is the glue, not the arithmetic: `short_conv_token` holds the
in-projection, the gate multiply, the third-chunk multiply and the out-projection,
and both the decoder and the audio tower call it.

If the loops are ever merged and the last bits move, that is not a blocked path:
under ADR-010 the gate becomes a measured bound rather than bit equality.

## The media expansion is not gated where the reference fixtures start

Go's `TestLFM3VLReferenceLogits` and the Omni equivalent begin from the fixture's
already-expanded `tokens` and splice feature rows at the media ids. Neither runs
the placeholder expansion, so a wrong timestamp format, a wrong per-segment row
count or a wrong audio token count passes both of them: the fixture's tokens are
the input, not the output, of the code under test.

`engine/tests/multimodal.rs` therefore starts one step earlier. Each case's prompt
is the fixture's tokens with the block between the outermost vision markers
collapsed to its single placeholder, which is what the chat template renders from
the media content blocks, and expansion has to reproduce the fixture's tokens
exactly before any logit is compared. That is the only place the expansion's
output is checked against a reference at all.

## A video segment's timestamp is text, and the tokenizer is the caller's

One segment per temporal patch pair, and the segment's timestamp is
`<{(4k+1)/(2*fps)}.1f seconds>`: the mean of its first and last frame's time, each
at `index/fps`. The engine holds no tokenizer, so `expand_prompt` takes the
encoder from the caller, and the binary passes its own `Tokenizer::encode`.

- `video_processor.fps` is where the rate comes from, defaulted to 2 when the
  processor declares nothing; it is this expansion's only consumer. At 2 fps the
  four-frame fixture's two segments read `<0.2 seconds>` and `<1.2 seconds>`, so a
  port that timed the segments per frame or at 1 fps lands on different tokens.
- `Tokenizer::encode` prepends BOS when `add_bos_token` is set. LFM3's is false,
  so a timestamp tokenizes to the six ids the fixture holds. A checkpoint that
  sets the flag would splice a BOS mid-prompt, and nothing in the corpus exercises
  that; the timestamp would then need encoding without BOS.

## The splice lives in both prefill paths, not just the batched one

The batched chunk initialises its rows in one place, and it is tempting to treat
that as the whole splice. A single-token prompt never reaches it: the batch gate
refuses one position, so the per-token loop runs and reads its row through
`Model::embed`. Both take the override, and the default tier's
`input_rows_override_the_token_embedding_in_both_paths` shows it: substituting a
row for another position's token gives the logits that token gives, `0` difference
on the batched path and `0` on the per-token path, while ignoring the override
moves the same logits by 6.67.

The count checks are the same kind of thing. An embed slice shorter than the
prompt, or a row that is not the hidden width, is refused before any position
runs; a placeholder count that disagrees with the media count is refused before
any tower runs. Neither truncates.
## The config file is written in yaml.v3's scalar style

`config init` and `config show` write `serde_yaml_ng`'s document, then restyle the
scalars in `config::go_yaml`, because serde and yaml.v3 disagree in two places a
config file reaches:

- an empty string is `''` for serde and `""` for yaml.v3, which every `config init`
  hits on `tooldefs_dir` and `system_prompt_template`;
- an integral float keeps its fraction for serde (`1.0`) and loses it for yaml.v3
  (`1`), which a hand-edited `temperature: 1` reaches.

A float big enough for exponent notation still spells differently (`1e20` against
yaml.v3's `1e+20`); the comment on `go_yaml` says so and every config float is a
small probability or penalty.

Gate, both binaries against a throwaway `XDG_CONFIG_HOME`, stdout and the written
file diffed: `config path`, `config show` with no file, `config init`, `config show`
after `init`, `config init` over an existing file, `config show` on a hand-written
file (comment, unknown key, integral float, quoted `"true"`, `:` in a value), `config
show` on a malformed file, and no `HOME`/relative `XDG_CONFIG_HOME`: zero
differences in every case. Exit codes agree too: `init` overwriting is 1, everything
else 0. `init`'s stderr matches Go's `config:` messages; Go also emits an INFO log
line on stderr there, which this binary has no logger for yet, and an I/O failure's
text is Rust's, not Go's (`os error 13` against `permission denied`).

`log_level`, `log_format`, `tooldefs_dir`, `system_prompt_template` and
`server_address` are written and read by nothing outside `serve`, which is out of
scope, so they are inert keys the port still prints. `stream_mode` is inert for the
same reason in `run`: Go's `applyRunConfig` sets it, but this `run` streams
unconditionally and has no stream-mode flag to apply it to. The four sampling keys
and `min_p` are the next section.

`run`'s precedence is Go's: a config value applies only where the flag was not set,
where "set" is `ArgMatches::value_source` being `CommandLine` or `EnvVariable`, the
same set urfave/cli marks when it fills a flag from its environment. `Option::is_some`
would be wrong for `steps`, `seed`, `max_context` and `backend`, which all carry
defaults. `models_dir` therefore resolves flag, then `MANTLE_MODELS_DIR`, then the
config file, which is Go's order because `applyRunConfig` skips a flag the environment
already set.

## Four config sampling keys are inert in `run`, and that is Go's behaviour

`temperature`, `top_k`, `top_p` and `repeat_penalty` are written by `config init` and
read by `run`, and in both binaries they then do nothing. Go's `applyRunConfig`
assigns them into `temp`/`topK`/`topP`/`repeatPenalty`, but `run` next calls
`inference.ResolveRequest(baseOpts, genDefaults)` with those four in `baseOpts` only
when the flag was explicitly set, and reassigns `temp = previewReq.Temperature` and
friends from the result. So the config's values are overwritten by the model's
`generation_config` before any sampler sees them. The port preserves that: `run`
reads the keys and does not apply them. This is a Go defect kept on purpose, not an
unfinished port; fixing it here would make `--show-config` describe a run that did not
happen.

`min_p` is the exception and is applied from the config file when `--min-p` is absent.
Go does that inline in the action, after the `ResolveRequest` that discards the other
four, and the guard is `IsSet("min-p")`, which is false when the flag is absent.

Evidence, on gemma-3-270m-it.k4, a config file holding `temperature: 0.3`, `top_k: 5`,
`top_p: 0.4`, `repeat_penalty: 1.7`, `steps: 7`, `seed: 11`, `max_context: 2048`,
`backend: cpu` and `--show-config`:

```
kv cache config cache_type_k=f16 cache_type_v=f16 max_context=2048
sampling config temp=0.8 temp_source=default top_k=64 top_k_source=generation_config
  top_p=0.95 top_p_source=generation_config repeat_penalty=1.1 repeat_penalty_source=default
```

`max_context` followed the file (4096 without it) while the four sampling values are
the ones a run with no config file prints. The Rust tests hold both halves: one
asserts the four are left unset and the sampler keeps Go's defaults, one asserts the
config's `min_p` is used and that it falls back to the port's own default.

`min_p`'s default is a separate, older difference: Go's `--min-p` default is 0.05 and
`SamplerConfig::default()` here is 0.0, so a run with no flag and no config samples
without a min-p cut-off on the Rust side. Unchanged by this unit and not gated by it.

## A declared multimodal tower is not a load error

`LFM3-Omni-2B` declares both `audio_encoder_config` and `vision_config` in one
container. The loader builds what this build can construct (the audio tower) and
records the rest in `Instance::declared_towers`; `Instance::require_tower` then
refuses a request that needs an unbuilt tower with the model and the tower named:

```
lfm3_omni: vision tower declared but not built in this binary
```

Two rules follow, and the vision lane has to match them when its tower lands:

- Never fail the load because of a tower the build cannot construct. A checkpoint
  whose text decoder runs is worth loading; Go reaches the same state with
  `--text-only`, and defers the failure to the request.
- Never answer a media request with text. The refusal is named at request time,
  never an empty result and never a silent fallback.

Gate: `engine/tests/audio_tower.rs` asserts the audio tower loads through
`load_model` and that the vision request is refused by name.

## The audio projector is not the FFN activation

Go's `Gelu` (`ops.go:142`) is the `gelu_pytorch_tanh` approximation every decoder
FFN uses. The multimodal projectors use the exact erf form instead
(`geluExact`, `vision_lfm3vl.go:654`), exposed here as
`mantle_ops::activations::gelu_exact`. The two differ by up to 4.4e-4, which is
above the 5e-3 feature tolerance only by a factor of ten, so swapping one for the
other looks like accumulated noise rather than a wrong function. Go's
`math.Erf` is ported (`ops::gomath::go_erf`) so the value matches Go's, not
glibc's.

The projector's LayerNorm also uses `nn.LayerNorm`'s default eps of 1e-5, not the
`projector_layer_norm_eps: 1e-6` that the Omni config carries; the fixture cannot
tell them apart at 5e-3, and this port follows Go.

The SiLU is the exact division form (`x / (1 + exp(-x))` with the exponential in
f64 narrowed to f32), not `mantle_ops::activations::silu`, which is Go's fast
approximation.

## The audio feature fixture has two useful residuals

`engine/tests/audio_tower.rs` reports two numbers for the same comparison against
`lfm3omni_feats.f32`, because they measure different things:

| Input to the tower | max abs diff | What it isolates |
| --- | ---: | --- |
| the reference log-mel (`lfm3omni_mel.f32`) | 7.7e-7 | the tower and projector alone |
| the front end's own log-mel from the WAV | 5.0e-4 | the port end to end, front end included |

Go's reference test reports the second number only, because it feeds the tower the
mel it just computed. Feeding the reference mel is the sharper gate: a structural
tower bug lands between 0.07 and 0.9, and the wrong-input variant in the test (the
same mel with every frame rotated by one) measures 0.22, and the log-mel itself
matches the reference to 2.5e-2.

## The processor's feature_extractor block has no serde type in mantle-audio

`mantle-audio` depends on nothing, deliberately, so `FeatureExtractorConfig` there
has no `Deserialize`. The JSON block is parsed in `mantle_model::processor`
(`ProcessorFeatureExtractor`) and converted once, in the engine's audio config
build. Do not add serde to `mantle-audio` to remove the copy: the conversion is
also where a block that disagrees with the tower's `num_mel_bins` is refused.

A block replaces the whole front-end configuration rather than merging with the
canonical defaults, which is what Go's unmarshal into a zeroed struct does: a
block missing `log_floor` decodes to 0 and is rejected, not defaulted to -12.
