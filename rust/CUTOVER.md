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
- **CLI:** `run` and `inspect`, with raw payload inspection.
- **CUDA:** kernels owned and built in `rust/cuda`; `rmsnorm`, `add_vectors`,
  `round_bf16` wrapped and bit-exact. No device runtime yet.

## Remaining

| Item | Gate |
| --- | --- |
| Gemma 3 / Gemma 4 loader and forward | per-layer hidden taps and logits bit-exact, 16-token greedy, loader refs |
| MoE beyond the Granite path (AFMoE) | same gate; the MoE block exists but is unexercised |
| CUDA remaining kernels | every fixture bit-exact against Go CUDA |
| CUDA host layer: weight upload, decode graph, prefill, KV | done for dense and LFM3 decode and batched prefill; graph capture and streaming residency open |
| ~~CUDA q8 decode at llama.cpp parity~~ | done 2026-11-29: 77.4 tok/s vs 75.3, logit delta 4.3% within the ADR-010 bound |
| LFM3-VL / Omni, Qwen3.5 vision tower, Gemma vision/audio | multimodal fixtures match Go |
| ~~DSpark speculative decoding~~ | done 2026-11-29: fixtures bit-exact, CLI text-identical on both drafts |
| `quantize`, `pack`, `trace`, `pull`, `benchmark`, `compare` | quantize byte-identical output; the rest text/output parity |
| ~~Batched prefill on CUDA~~ | done 2026-11-29: Qwen3 bf16/k4 and LFM3 q8/k4 prompt logits bit-identical to Go CUDA, 16/16 greedy; warm tok/s 0.99x to 1.12x of Go |
| ~~Fix the two CUDA reference kernel bugs~~ | done 2026-11-29: 60 CPU-reference cases, 372 valid-shape fixtures unchanged |

## Verification gates for the cutover itself

1. `cargo test --release` at the workspace root, and in `rust/cuda` with CUDA
   present and absent.
2. Text parity sweep: every model in `/work/models/mcf` that the Go binary runs on
   CPU and CUDA produces identical text from Rust.
3. `cargo clippy --release --all-targets -- -D warnings` and `cargo fmt --check` in
   every crate.
4. Bench table per model against Go on CPU and CUDA, generation and prompt TPS.
5. No fixture is skipped silently; every skip names its reason.

## Cutover mechanics

1. Move the Rust tree to the repository root: `rust/*` to the root, workspace
   member paths updated, `cuda` either a member or kept excluded with a feature
   gate so a machine without nvcc still builds.
2. Delete the Go tree. The frozen reference at `/work/apps/mantle-go` remains the
   only copy of the old implementation; `/work/models/mcf` is unaffected.
3. Replace `Taskfile.yml` with cargo tasks, and rewrite `README.md`, `AGENTS.md`
   and `STATUS.md` for the Rust project. Keep `model-container-file.md`; it is the
   format spec and stays language-neutral.
4. Port or drop the CI: build, lint, test, and the CUDA build on a runner with a
   toolkit.
5. History reset is the owner's step, after the checks above pass.

## Known deviations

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
- Gemma 3/4 prefill is token-by-token; Go batches Gemma 3.
- CPU tiled prefill attention (`attn::prefill`) shares K/V rows across up to 4
  rows per tile and runs tiles in parallel; ring-wrapping chunks keep the per-row
  store-and-attend order.
- AVX-512 paths are compile-verified only on this machine.
- CUDA small-kernel timings carry host-wrapper overhead the Go cgo layer does not
  always pay; large kernels match.
