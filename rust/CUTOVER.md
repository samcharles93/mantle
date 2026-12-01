# Cutover checklist

What must be true before the Go tree is replaced. Ordered by dependency, with the
gate that proves each item. Decisions live in `DECISIONS.md`; this file is the
completion criteria.

## Supported today

- **Architectures:** llama, qwen2/qwen3, lfm2, lfm3 (text). Verified text-identical
  to the Go binary on twelve model files covering bf16, q8 and k4.
- **Engine:** dense and hybrid forward, batched prefill, KV cache f32/f16/q8 with
  ring and sliding windows, per-token and batched paths.
- **Decoding:** sampler (greedy, top-k, top-p, min-p, repetition penalty), reasoning
  splitter, stop tokens, generation defaults, streaming.
- **Formats and data:** MCF reader/writer and every quant codec, tokenizers, chat
  templates, config and arch specs, rope tables, graph metadata.
- **CLI:** `run`, `inspect` (raw payload inspection), `quantize`, `pack`
  (byte-identical to Go on gemma-3-270m, Qwen3 W4A16 compressed-tensors,
  LFM3-1.7B, LFM3-Omni-2B, LFM3-VL-2B and MiniCPM5-2B, plus f16/bf16 casts)
  `benchmark` (same header, table and average as Go; see the memory-line
  deviation below), `compare`, `show`, `list-models` (aliases `ls`, `models`)
  and `version`.
- **CUDA:** kernels owned and built in `rust/cuda`; device decode and batched
  prefill for dense and LFM3 models, reachable from `mantle run --backend
  auto|cpu|cuda` in a binary built with `--features cuda` (`just build-cuda`).

## Remaining

| Item | Gate |
| --- | --- |
| Gemma 3 / Gemma 4 loader and forward | per-layer hidden taps and logits bit-exact, 16-token greedy, loader refs |
| MoE beyond the Granite path (AFMoE) | same gate; the MoE block exists but is unexercised |
| CUDA remaining kernels | every fixture bit-exact against Go CUDA |
| CUDA host layer: weight upload, decode graph, prefill, KV | done for dense and LFM3 decode and batched prefill; graph capture and streaming residency open |
| CUDA partial offload (`--gpu-layers`) and `--cuda-weight-mode` | not planned: the Go PCIe/CPU-layer offload was too slow to be worth porting; the device path keeps full-VRAM residency |
| ~~CUDA q8 decode at llama.cpp parity~~ | done 2026-11-29: 77.4 tok/s vs 75.3, logit delta 4.3% within the ADR-010 bound |
| LFM3-VL / Omni, Qwen3.5 vision tower, Gemma vision/audio | multimodal fixtures match Go |
| ~~DSpark speculative decoding~~ | done 2026-11-29: fixtures bit-exact, CLI text-identical on both drafts |
| `trace`, `pull`, `config` | see the notes below; `trace` needs forward-pass capture, `config` needs run's flag precedence, `pull` needs an HTTP client or the `hf` CLI |
| ~~Batched prefill on CUDA~~ | done 2026-11-29: Qwen3 bf16/k4 and LFM3 q8/k4 prompt logits bit-identical to Go CUDA, 16/16 greedy; warm tok/s 0.99x to 1.12x of Go |
| ~~Fix the two CUDA reference kernel bugs~~ | done 2026-11-29: 60 CPU-reference cases, 372 valid-shape fixtures unchanged |

## Verification gates for the cutover itself

Tests run in two tiers, selected by a feature rather than by `#[ignore]`, so the
tier a file belongs to is visible in the source and a skip cannot be mistaken for
a pass.

| Tier | Command | Contents |
| --- | --- | --- |
| default | `cargo test` | unit, kernel and format tests, one end-to-end model (Qwen3-0.6B.k4) and the weight-residency check. 451 tests, 28 s wall measured in a debug build. |
| parity | `cargo test --features full-parity` | every model-loading parity test: engine `forward`, `lfm`, `gemma`, `qwen35_granite`, `falcon`, `dspark`, `prefill`, plus `inspect_parity`. 491 tests, 11 min wall measured in release; `inspect_parity` alone is 6 min of it. |
| cuda default | `cargo test --manifest-path cuda/Cargo.toml` | the 58 kernel fixture tests, under a second. Needs `nvcc` and `LIBRARY_PATH=/usr/local/cuda-13.2/lib64` here. |
| cuda parity | `cargo test --manifest-path cuda/Cargo.toml --features full-parity` | the kernel fixtures plus 13 device tests (device decode, LFM3 device, prefill device, int8 fast). 26 s measured, and it needs the model corpus and a GPU. |

`rust/cuda` is excluded from the workspace, so its tier is a second manifest
rather than a second feature.

The cutover gates:

1. `cargo test -j 4` at the workspace root: green, under 60 s (28 s here).
2. `cargo test -j 4 --release --features full-parity` at the workspace root, and
   the `cuda` manifest at both tiers, with CUDA present and absent.
3. Text parity sweep: every model in `/work/models/mcf` that the Go binary runs on
   CPU and CUDA produces identical text from Rust.
4. `cargo clippy --release --all-targets -- -D warnings` and `cargo fmt --check` in
   every crate, in both tiers.
5. Bench table per model against Go on CPU and CUDA, generation and prompt TPS.
6. No fixture is skipped silently; every skip prints the path that is missing and
   the generator that writes it (`-- --nocapture` shows them on a passing run).
7. `rust/testdata/greedy_qwen3-0.6b-k4.json` matches, which is what proves the
   forward pass still produces the numbers it produced before.

### Numeric contracts

Bit-exactness against Go is a porting tool, not a requirement (ADR-010). A change
that keeps the arithmetic keeps every bit, and gate 7 catches it when it does not.
A change that intentionally alters float order, such as the fast int8 decode or the
untiled attention fallbacks, is gated on a measured bound instead: `max |logit
delta| / max |logit|` is a named constant in the test, the measurement that set it
is in the constant's doc comment, and greedy agreement is printed for information.
`Int8Decode::Fast` is the worked example: 4.3% measured against an 8% bound.

## Cutover mechanics

1. Move the Rust tree to the repository root: `rust/*` to the root, workspace
   member paths updated, `cuda` either a member or kept excluded with a feature
   gate so a machine without nvcc still builds.
2. Delete the Go tree. The frozen reference at `/work/apps/mantle-go` remains the
   only copy of the old implementation; `/work/models/mcf` is unaffected.
3. Point the `justfile` recipes at cargo, and rewrite `README.md`, `AGENTS.md`
   and `STATUS.md` for the Rust project. Keep `model-container-file.md`; it is the
   format spec and stays language-neutral.
4. Port or drop the CI: build, lint, test, and the CUDA build on a runner with a
   toolkit.
5. History reset is the owner's step, after the checks above pass.

## Known deviations

- `compare`'s stdout is identical to Go's; its `--json` differs in the last
  bits (Go's pure-Go `math.Exp` against the platform libm), so compare it by
  value.
- `show`/`list-models`/`version` match Go for everything but the version number
  (the Rust crate carries its own until the cutover) and the absence of the
  interactive model chooser, where both binaries print the same non-TTY error.
- `benchmark` prints one `Memory:` line with process RSS; Go prints its
  runtime's alloc/sys. Go's `GOMAXPROCS` line is replaced by the CPU count.
  The `Total` column is tokens over prompt plus generation time; Go's repeats
  the generation rate. On Qwen3-0.6B.k4 (CPU, 32 steps): Rust 82.5 gen TPS
  against Go's 41.5, load 280 ms against 425 ms.
- `mantle pack --quant-embed` accepts only `none`: Go's int8/int4 embedding
  output drops the scale, so nothing can read it. A relative
  `--model-safetensors` is joined to `--input` once (Go joins it twice).
- The CUDA backend keeps an f16 KV cache whatever `--cache-type` says, and runs
  only when the whole model fits on the device; `auto` falls back to the CPU and
  prints why. DSpark drafting is CPU-only.
- The tokeniser follows HF where the Go reference approximated it. Go's
  `regexp` lacks lookahead, so patterns with `(?!\S)` were replaced by a
  llama.cpp-compatible pattern; leading and repeated whitespace, punctuation
  runs and single-digit splits differed, and `<0xNN>` byte-fallback tokens
  decoded to literal text. Both are now HF behaviour (verified on the real
  checkpoints and on Inkling). 35 fixture cases still differ and are listed in
  `tokenizer/tests/parity.rs` (`HF_GAPS`): emoji/ZWJ/variation selectors,
  combining marks, backslash and symbol runs, Gemma newline/tab handling.
  Generation text parity with Go was measured on prompts that do not hit these
  edges; a prompt sweep that does would now diverge from Go by design.
- `mantle quantize` no longer produces `q4` (Go does); k4 is smaller on the same
  kernels. The reader still loads `q4` containers, so the format is unchanged.
- `mantle inspect`: stdout, exit code and the `error: ...` lines match Go. Not
  matched: clap's usage text for a missing `--model` or a bad flag (Go prints
  urfave help), single-dash long flags (`-model`), and Go's `(tensor index parse
  error: ...)` detail text for corrupt indexes beyond the sentinel messages.
  `%q` printing of non-ASCII special tokens approximates `unicode.IsPrint`
  without Unicode tables. Duplicate vocab ids print one token, where Go picks
  at random. Tensor names that are not UTF-8 are skipped in listings.
- Sampler RNG is SplitMix64, not Go's `math/rand`; selection logic is proven on
  replayed draws. Seeded stochastic output will not reproduce a Go run.
- Streaming emits per token rather than Go's count/length/latency batching; the
  concatenated text is identical.
- Go's BF16 batched prefill is not bit-identical to its own token-by-token path
  above 16 rows; the port matches the batched output.
- Gemma 3/4 checkpoints with vision or audio configs load text-only without a
  flag; the Go CLI refuses without `--text-only`. Rust keeps the text path.
- Gemma 4 prefill is token-by-token (Go's is too). Gemma 3 batches, within
  `gemma_prefill.rs`'s measured bound of the per-token path (k4 bit-exact).
- CPU tiled prefill attention (`attn::prefill`) shares K/V rows across up to 4
  rows per tile and runs tiles in parallel; ring-wrapping chunks keep the per-row
  store-and-attend order.
- AVX-512 paths are compile-verified only on this machine.
- CUDA small-kernel timings carry host-wrapper overhead the Go cgo layer does not
  always pay; large kernels match.
