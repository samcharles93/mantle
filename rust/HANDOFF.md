# Handoff

State as of 2026-11-29. Read `MAP.md` for the plan, `DECISIONS.md` for the ADRs,
`CUTOVER.md` for what must be true before the Go tree is replaced, `CUDA-PLAN.md`
for the device backend phases, and `NOTES.md`
for traps and measurements.

## Where the port stands

The Rust workspace passed 419 release tests, including the real-model corpus.
Two timing tests are ignored by default.

- `kernels`: BF16 matvec, quantized cached matvec (AVX2, VEX VNNI, AVX-512 VNNI),
  row-parallel wrappers, physical-core pool cap.
- `ops`: RMSNorm, LayerNorm, softmax, fast exp, SiLU, GELU, softplus, dot, add,
  add_scaled, RoPE, with AVX2 and AVX-512 tiers.
- `tokenizer`: BPE, specials, byte fallback, config loader, and tokenizer payloads
  from MCF sections with path overrides.
- `decoding`: sampler (repetition penalty, greedy, top-k, min-p, top-p), the
  `<think>` reasoning splitter, and `generation_config.json` defaults plus
  stop-token construction.
- `attn`: decode attention (`run_attn_heads`) for f32, f16 and q8 KV, ring and
  sliding windows, softcap, GQA, pluggable softmax.
- Template rendering lives in the app (`app/src/template`), not a crate of its own:
  the model's own Jinja template is evaluated with `minijinja`, and the five
  hand-written renderers (ChatML, Gemma, Qwen3, Mistral3 plus the architecture
  dispatch) remain for a prompt that arrives without a template. It also resolves
  which template to use: flag override, tokenizer config, LFM2 default, `:file`
  suffix.
- `graph`: node graph, liveness allocator, fusers, HF config parsing, architecture
  detection and the llama/mistral/qwen3/mamba/deltanet builders.
- `gemm`: batched BF16, quantized and f32 GEMM, Packed4 decode matvec, activation
  quantization, quant cache construction and layout decoding.
- `engine`: KV cache storage and writes (f32, f16, q8, ring, paged growth), read-only
  model file access over a shared mmap (`Mat` views are two pointers plus a range),
  the token generation loop (stop sets, steps, context reuse, streaming), a dense
  loader (`runtime::Instance`, `loader::load_model`) matching Go on four models, and
  a dense forward pass (`forward::Model`) that is bit-identical to Go per layer and
  on logits for Qwen3-0.6B and MiniCPM5-2B.
- `model`: `HFConfig` (105 fields), architecture detection, every `ArchSpec` and
  `ArchNames` table, and bit-exact load-time RoPE tables.
- `quantize` is byte-identical to Go for q8, k4, mixed and gq4; the mcf encoders
  are single-threaded, so Rust wall clock is 2-5x Go's (LFM3 q8 112s vs 33s).
- `cuda` (excluded from the root workspace; build with `--manifest-path cuda/Cargo.toml`):
  owns the 20 `.cu` kernels, builds them with nvcc, wraps all 73 entry points
  (432 fixtures), and has a device decode for dense BF16: Qwen3-0.6B matches Go
  CUDA bit for bit at every layer and runs at 112 vs 103 tok/s.
- `app`: the `mantle` binary with `run`, `inspect`, `quantize`, `pack` and
  `benchmark`, matching Go's CLI shape. `run` is wired end to end and
  text-identical to Go on Qwen3-0.6B, LFM3-1.7B and the quantized variants;
  `inspect` prints header, sections, tensor index with filter and limit, quant
  records, the chat template, raw tokenizer/config/vocab payloads, the model info
  section and a hex tensor dump; `pack` and `quantize` are byte-identical; see
  `CUTOVER.md` for their gates. `trace`, `pull` and `config` are open.

`mcf` is integrated too: reader, writer, tensor index, quant metadata, and the
q/k/uq/gq payload codecs. 66 tests, writer byte-identical to Go, 33 of 34 real
containers parse (the 34th is a corrupt file, skipped with a message).

## Tokeniser audit (2026-12-01)

The Inkling-2-Mini tokenizers were validated first: `tokenizer.json` and
`tiktoken/tokenizer.model` hold the same 200,058 entries once `tokenizer.json`'s
byte-level alphabet is decoded, and the container carries `tokenizer.json`
unchanged; `tokenizer/tests/inkling.rs` pins ids from HF for plain, unicode,
space, newline and special-token inputs, from both the HF files and the MCF.

The audit then found that the shared tokeniser differed from HF for model
patterns needing lookahead: Go substituted a llama.cpp-compatible pattern, so
leading/repeated whitespace, punctuation runs and `\p{N}` splits were wrong
(e.g. a fixture whose decode lost its period), and `<0xNN>` byte-fallback
tokens decoded as literal text. The Rust tokeniser now compiles the original
pattern (`\s+(?!\S)` becomes a captured greedy whitespace run adjusted by one
character when more text follows), implements the `Punctuation` pretokenizer,
and decodes byte fallback to bytes. Fixtures are regenerated from HF by
`tokenizer/tools/gen_hf_fixtures.py`; 35 cases remain listed in `HF_GAPS`
(`tokenizer/tests/parity.rs`) as tracked work.

## Remote testing (carina)

Carina (`ssh sam@carina`, Debian 13, i7-6700K, 47 GiB RAM, RTX 3060 12 GiB with
CUDA 13.5) runs the larger models. The local binary cannot be copied (carina's
glibc is 2.41, the local one 2.44), so build there: rsync `rust/` to
`~/mantle/rust`, `PATH=/usr/local/cuda-13.5/bin:$PATH` and
`LIBRARY_PATH=/usr/local/cuda-13.5/lib64` for the cuda feature; models live in
`/mnt/ai_models/mcf`. CPU builds take about 45 s and the CUDA build about 60 s.
2026-12-01, CPU: granite-4.2-3b bf16 3.56 gen / 3.33 prompt TPS, gemma-4-E4B-it.k4
5.27 gen / 4.43 prompt TPS, granite answered correctly. CUDA (full-VRAM, 32-token
runs): Qwen3-1.7B.k4 142 gen / 578 prompt TPS, LFM3-1.7B.q8 128 / 656,
granite-4.2-3b bf16 41 gen / 580 prompt (11.5x its CPU rate). Text is identical
between CPU and CUDA on Qwen3-1.7B.k4 and LFM3-1.7B.q8; gemma-4 is refused on
the device ("Gemma 4 per-layer input model"), as designed.

## Commands

```sh
cd /work/apps/mantle/rust
cargo test -j 4                               # default tier, 60 s, one small model
cargo test -j 4 --release --features full-parity   # every Go-parity model gate, 11 min
cargo test -j 4 --manifest-path cuda/Cargo.toml                        # CUDA kernels
LIBRARY_PATH=/usr/local/cuda-13.2/lib64 \
  cargo test -j 4 --release --manifest-path cuda/Cargo.toml --features full-parity
cargo clippy --release --all-targets -- -D warnings
cargo fmt --check
cargo bench --bench kernels     # needs kernels fixtures
cargo bench --manifest-path ops/Cargo.toml --bench ops
```

The two tiers are defined in [CUTOVER.md](CUTOVER.md#verification-gates-for-the-cutover-itself).
Model-loading parity is the `full-parity` feature, not `#[ignore]`, and a missing
fixture or model prints why it skipped (`cargo test -- --nocapture` to see it on a
passing run). Set `MANTLE_STRICT_FIXTURES=1` to turn those skips into failures,
which is what stops CI reporting green for a test that never ran.

Shared test helpers live in [testkit/src/lib.rs](testkit/src/lib.rs), because
Cargo compiles each `tests/*.rs` into its own crate and a helper cannot be shared
by `mod` alone. Use it rather than retyping `read_f32`, `argmax`, `model_dir` or
the meta-fixture reader. Helpers only the engine parity suites need are in
[engine/tests/common/mod.rs](engine/tests/common/mod.rs).

Where a call site needed a different shape, the shared helper is imported under
the old name (`argmax_i32 as argmax`, `max_abs_diff_checked as max_abs_diff`), so
no call site changed. The shared readers assert a whole-element file length: the
engine parity suites checked that before the helpers merged and it is the case
that catches a truncated or half-regenerated fixture.

### Residuals from the helper merge

The `max_abs_diff` residual is closed; the `argmax` behaviour change remains
pinned by unit tests.

**`max_abs_diff` in `cuda` is now verified (closed at `b85d91f`).** Because
`rust/Cargo.toml` excludes `cuda`, workspace runs never compiled the CUDA tests
after `max_abs_diff` became equal-length across seven call sites in three files
(`device_decode.rs` 3, `lfm3_device.rs` 2, `prefill_device.rs` 2). Verified on
the local RTX 3050 (4 GiB):

- `MANTLE_STRICT_FIXTURES=1 cargo test --manifest-path cuda/Cargo.toml`: 64
  passed, 0 failed, 0 ignored, 0 skipped (6 unit, 58 kernel parity).
- `MANTLE_STRICT_FIXTURES=1 cargo test --release --manifest-path cuda/Cargo.toml --features full-parity`:
  78 passed, 0 failed, 0 ignored, 0 skipped, 0 deferred (`device_decode` 2,
  `generate_device` 1, `int8_fast` 2, `lfm3_device` 3, `prefill_device` 6,
  `parity` 58, unit 6). All seven `max_abs_diff` call sites (and the equal-length
  `bit_mismatches` checks in `lfm3_device.rs` and `prefill_device.rs`) passed
  with no trailing fixture data.
- `cargo test -p mantle-app --features cuda`: 55 passed, 0 failed, 0 ignored.

See `rust/AGENTS.md` Rule 8 for the CUDA compile/lint gate that prevents future
silent breakage across the workspace exclusion.

**`argmax` on an empty slice now returns 0 instead of panicking** in
`cuda/tests/generate_device.rs` and `engine/tests/gemma_prefill.rs`, whose
`f32::NEG_INFINITY` folds returned 0. The leading-NaN tie-break changed for those
two files as well: the seed freezes at index 0 where the fold let a later finite
value win. Both are pinned by `testkit/src/lib.rs` tests rather than by the
suites that call it, so a future edit there should keep the unit tests green.

The default tier pins the forward pass against the last committed Rust run, not
against Go: `rust/testdata/greedy_qwen3-0.6b-k4.json` holds the greedy tokens and
one logits hash per row. Regenerate it only when the arithmetic changed on
purpose, in the same commit:

```sh
cargo test -p mantle-engine --test self_baseline -- --ignored
```

See [oracle/README.md](oracle/README.md) to regenerate the ignored fixtures from
Go commit `599c250`. See [gemm/benchmarks.csv](gemm/benchmarks.csv) for timings.

## Inkling-2-Mini

Requirements, the expert-format decision and the unit breakdown are in
[INKLING-PLAN.md](INKLING-PLAN.md) and, for the container, [QUANT-PLAN.md](QUANT-PLAN.md). Short version: the architecture is about 90
percent of the work and format-independent. Quantisation starts from the
trained precision map (f32 control tensors, bf16 dense path, NVFP4 experts in
layers 0-19, MXFP8 experts in layers 20-23), never from a uniform method: the
faithful container is the native one (B2, 17.59 GiB text decoder, CPU until the
card is larger), and the 12 GiB card needs a measured GSQ-RCO search (B4) that
keeps the control tensors frozen and lowers experts below trained precision
only where measured. B1 (bf16 then uniform k4) is retired and B3 (IQ3_S import)
rejected. The Go tree's GGUF reader transcodes Q8_0 only and is
unwired; the assignment/codebook/budget flags exist in both quantizers, the
search that produces their input does not.

## Next units, in order

1. Batched attention and engine prefill scheduling. The GEMM kernels are ready;
   the Rust CLI still prefills one token at a time.
2. Fused FFN and uncached non-Packed4 quantized matvec.
3. MoE, DeltaNet and Mamba layers.
4. CUDA host layer (kernels stay `.cu`).
5. Remaining CLI and MCF tooling. Then audio. `serve` is out of scope.

## Open issues

- AVX-512 tiers are compile-verified only; this machine has no AVX-512.
- BF16 matvec has no AVX-512 tier yet (Go has `matVecRangeBF16AVX512`).
- Scalar `fast_exp`, `sigmoid` and `gelu` are 0.76x to 0.87x of Go because the port
  reproduces Go's saturating float-to-int NaN semantics. SIMD paths are the hot ones.
- `gemma-3-270m-it.uq8.mcf` in `/work/models/mcf` starts with 16 zero bytes instead
  of the MCF magic. It is not a valid container; 633 MB of zeros.
- Latent MCF writer defect: UQ payloads for rows whose `cols` is not a multiple of
  32 are packed as one bit stream but read as whole blocks, so they cannot be
  decoded. Preserved by the port; needs a versioned fix.
- Sampler RNG: Rust uses SplitMix64, not Go's `math/rand`. Selection logic is
  proved identical on replayed draws; seeded sampling does not reproduce Go.
- Attention q8 KV is only 1.04x to 1.48x of Go because the port keeps Go's scalar
  left-to-right `DotQ8`. Vectorising across cache positions (each dot still
  sequential) is the first backlog item; see MAP.md.
- Mistral rendering takes an explicit `today`; when unset it falls back to the
  current UTC date, where Go used local time. Recorded fixtures pass a fixed date.
- Fixtures for every crate are gitignored and regenerated from the Go reference;
  the template fixtures are 2.2 MB, so they are not committed.
- Graph parity is fixture-driven for llama (MiniCPM5) and dense qwen3 only. Mistral,
  Mamba and DeltaNet have no model in the corpus and are unit-tested; Qwen3 MoE,
  sliding windows and non-empty rope tables are unit-tested. Loader inference from
  tensor shapes (`internal/model`) is still unported.
- The graph is a fast path, not the general runtime. `engine_impl.go:292` builds a
  graph only for llama, qwen2/qwen3, mistral, mamba and deltanet; every other arch
  (gemma3/4, lfm2, lfm3, qwen3_5, granite, falcon_h1) returns early and runs the
  direct per-token runtime. So the direct runtime is the priority for LFM3 and
  Gemma, and the graph covers the models with the least tuning pressure.
- Falcon-H1 is arch `falcon_h1` with Mamba layers, not arch `mamba`; LFM3 is arch
  `lfm3` with shortconv plus attention, not `deltanet`. That is why the mamba and
  deltanet builders have no fixtures despite hybrid models existing.
- Two MiniCPM5-DSpark models fail detection and need the speculative runtime,
  which is unported.
- Dense and LFM2/LFM3 hybrid models run end to end in Rust: loader, forward and
  generation loop. Hidden states and logits are bit-identical to Go on Qwen3-0.6B,
  MiniCPM5-2B, LFM3-1.7B and LFM2.5-1.2B, and the binary's text output is identical
  to Go's on Qwen3-0.6B and LFM3-1.7B with f32 KV on CPU.
- Batched prefill is ported and bit-exact against Go's batched path at lengths 1, 2,
  7, 17, 64 and 257 on Qwen3 bf16/k4, MiniCPM5 and LFM3. Falls back to the exact
  token-by-token path for any layer kind it cannot batch and reports the reason.
  Prompt throughput on 31 tokens: 112.8 vs Go 48.2 tok/s; on 257 tokens 124.3 vs
  57.3 for Qwen3 and 52.3 vs 19.0 for LFM3.
- Quantized models run too: `Packed4` decode and quantized embeddings landed, so
  Qwen3-0.6B.k4, LFM3-1.7B.q8 and LFM3-1.7B.k4 produce text identical to Go.
- Generation speed against Go on CPU, f32 KV, 32 greedy tokens, same prompt:
  Qwen3-0.6B 26.2 vs 24.8 (1.06x), Qwen3-0.6B.k4 64.9 vs 37.2 (1.74x),
  LFM3-1.7B 10.1 vs 9.9 (1.02x), LFM3-1.7B.q8 16.9 vs 13.4 (1.26x),
  LFM3-1.7B.k4 29.6 vs 22.1 (1.34x). The CLI now reports generation TPS separately
  from prompt TPS, which the earlier 6 tok/s figure did not.
- Packed4 decode and quantized embedding lookup match Go bit for bit on the K4
  Qwen3-0.6B, LFM3-1.7B, LFM2.5-1.2B-Instruct and K4M MiniCPM5-2B models.
  MiniCPM5-K4M also exercises the cached K6 matvec. All four produced identical
  CLI text over 16 greedy tokens with f32 KV.
- The loader still rejects MoE, DeltaNet and Mamba layers, UQ caches, multimodal
  towers and dense interleaved fused Q+gate splits with typed errors.
- `mcf::File::map` maps the container read-only; section and tensor payloads are
  borrowed, so weights are read with no copy. The mapping must not be modified while
  open.
- Attention decode is optimised under ADR-008: 29 fixtures plus the 12 bench outputs
  bit-exact, grouped GQA scoring, Q8 across positions, F16C. Against pinned Go the
  final kernel is 8.1-9.6x for f32, 14.6-16.0x for f16 and 9.4-13.8x for q8. The
  forward pass must size the scores buffer at
  `min(n_head / kv_heads, 4) * max_window` for grouping to engage; a single window
  still works, one head at a time.
- All 86 GEMM and 9 Packed4 decode cases match the pinned Go oracle bit for bit.
  On one P-core, signed cached GEMM is 1.07-1.28x the AVX2 baseline, BF16 tiling is
  1.09-1.38x, and the f32 micro-kernel is 1.57-2.27x (the alpha=0.5 WT control is
  unchanged). All 73 `vpdpbusd` instructions in the bench binary use VEX.
- Fusing unpack and dot speeds up the raw Packed4 decode port by 1.20-1.38x on
  one core. Large raw K4 cases still trail Go there (0.73-0.75x) but reach
  1.01-1.61x on 12 cores. These timings don't establish CLI throughput parity.

## Text parity sweep (2026-11-29)

Rust `mantle run` versus the Go binary, CPU, f32 KV, greedy, same prompt. Every
model below produced identical text:

| Model | Format |
| --- | --- |
| Qwen3-0.6B, Qwen3-0.6B.k4 | bf16, k4 |
| Qwen3-1.7B, Qwen3-1.7B.k4 | bf16, k4 |
| MiniCPM5-2B, MiniCPM5-2B.k4m | bf16, k4 |
| LFM2.5-1.2B-Instruct, .k4 | bf16, k4 |
| LiquidAI--LFM2.5-350M | bf16 |
| LFM3-1.7B, .q8, .k4 | bf16, q8, k4 |
| gemma-3-270m-it, .k4 | bf16, k4 |
| gemma-4-E2B-it, E2B.q8, E4B.k4 | bf16, q8, k4 (Go needs `--text-only`) |
| functiongemma-270m-it | bf16 |
| LFM2.5-1.2B-Thinking | bf16 |
| Qwen3.5-0.8B, 2B, 2B.k4 | bf16, k4 |
| granite-4.0-350M | bf16 |
| Falcon-H1-Tiny-90M-Instruct | bf16 |

Generation TPS on 12-token samples ranged from 7.1 (MiniCPM5-2B bf16) to 97.0
(gemma-3-270m k4); prompt TPS from 9.7 (gemma-4-E4B k4) to 186.8 (LFM2.5-350M).
Twenty-three model files are verified text-identical. Every text architecture in the corpus now runs. Gemma 3/4 are bit-identical per layer and end to end, but their batched prefill
falls back to token-by-token for Gemma 4. Gemma 3 batches since 2026-11-30:
256-token prompt 65 to 584-746 tok/s bf16, 145 to 1540 k4 (gemma-3-270m-it). On a quiet
machine Gemma 3 decode is 59.0 gen TPS unpinned and 32.4 pinned to one core, against
Go's 50.7 and 25.9; an earlier table showing Rust behind was taken while CUDA and
quantize agents were compiling.
Not yet runnable:
Qwen3.5, Granite, Falcon-H1, LFM3-VL/Omni and DSpark.

## Session 2026-11-29/30 (Claude, coordinating; Pi did the CPU work)

State at hand-off:
- Committed (5 commits, rust/ only): CUDA crate (kernels, device decode, batched
  prefill bit-identical to Go CUDA, fast dp4a int8 decode), engine (DSpark, tiled
  prefill, all text archs), mcf parallel encoders, app (inspect parity 596/596,
  quantize byte-identical, `run --draft-model`), docs.
- Uncommitted, reviewed: Pi's parallel decode attention (`PARALLEL_MIN_WINDOW` 32,
  2.2x at 512, 2.8x at 2048), same-input matvec fusion (197 to 113 dispatches,
  -5%), fastmath `#[inline(always)]` (silu 31x), profiler (`MANTLE_PROFILE=1`,
  `engine/examples/token_profile`), `kernels/src/f32.rs` (f32 checkpoints 4.8 to
  79.5 tok/s on Supra), review fixes in `gemm::matvec_packed4_group` (Err instead
  of expect; mixed 4-bit codecs fall back). Qwen3-0.6B.k4 CPU 60 to 75 tok/s.
- In progress (Pi): q8 zero-copy (drop the int8 quant-cache heap copy). Decode is
  level (52.8 vs 53.5 ms/token LFM3 q8); prefill is 2.7x slower without the cache
  until a batched q8 kernel reads the on-disk block layout.
- Decisions: ADR-010 amended. Bit-exactness against Go is a porting tool, not a
  requirement; speed paths are gated on a measured error bound. No Go-equivalence
  tests for new Rust-only work.
- Research: `rust/research/looped-and-diffusion.md` (Dory, LFM3-Looped,
  SenseNova-Loop, Inkling-2-Mini, Sigma). Open owner decision: NVFP4/MXFP8 MCF
  dtype codes (proposed 0x80/0x81) before Inkling.
- New MCFs packed (Go pack, `--dedup`): LFM3-1.7B-Looped, granite-4.2-3b,
  Supra2.5-Pro-Instruct, Loom-Swift-Mini-3, NVIDIA-Nemotron-3.5-Bolt-E4B-BF16; all
  run in Rust with Go-identical text (Loom's gibberish is the model).

Traps learned:
- `#[inline]` on a `#[target_feature]` SIMD helper is ignored across feature
  boundaries; `#[inline(always)]` cannot combine with `#[target_feature]`. Check
  disassembly for `call` plus `vzeroupper` in hot loops.
- `f32::mul_add` without compile-time FMA lowers to a libm `fmaf` call per element.
- Never run heavy jobs (packing, torch, test suites) while another agent is timing
  A/B: it invalidates the measurements. `/tmp` is tmpfs (RAM).
- `token_profile` feeds its prefix token by token; long-context runs take minutes.
- The full workspace suite takes ~12 min, dominated by model-loading parity tests
  (gemma_parity 376 s, 14 GB RSS from loading E2B bf16/q8/k4 in turn).

## Sigma (parked 2026-11-30)

Nemotron-Labs-Sigma work is parked on branch `park/sigma` and is not on `main`:
the arch spec and YaRN override, `engine/src/diffusion.rs`, continuous-row block
attention in `prefill.rs` (`block_bidirectional`, `block_without_prefix`,
`encode_clean`), the `--mode`/diffusion flags on `run` (which renamed `--steps`
to `--max-tokens`), the `sigma_*` tests and `oracle/sigma/`. Design notes stay in
`research/looped-and-diffusion.md` section 5 and the policy in ADR-011. The
packed containers are in `/work/models/mcf/Nemotron-Labs-Sigma-*.mcf`.
