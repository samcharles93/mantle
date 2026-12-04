# Cutover checklist

What must be true before the Go tree is replaced. Ordered by dependency, with the
gate that proves each item. Decisions live in `DECISIONS.md`; this file is the
completion criteria.

## Supported today

- **Architectures (text):** llama, qwen2/qwen3, qwen3.5 (DeltaNet), gemma 3, gemma 4,
  granite, falcon-h1 (Mamba hybrid), lfm2, lfm3, afmoe. Verified text-identical to the
  Go binary on 23 model files covering bf16, q8 and k4. Qwen3.5, Granite and Falcon-H1
  run; the `HANDOFF.md` line saying they do not is stale.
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

## Closeout: parity minus `serve`

Scope for the last stretch: the Rust binary does everything the Go binary does,
except `serve`. `internal/api` and `internal/webui` stay out of scope (ADR-002).

Research on 2026-12-01 found four items that are **not** parity gaps, because the
Go tree cannot do them either. They are new capability, not porting, and are out
of scope here: Qwen3.5-VL and Gemma vision/audio towers (no vision path exists in
Go outside `vision_lfm3vl.go`), `qwen3_moe`/`mixtral`/`granitemoe` (refused by
`internal/model/arch.go:785`; Go's MoE surface is exactly `afmoe` plus `gemma4`),
and Omni speech output (Go has constants, an FSQ quantiser and a stored codec
payload, no decoder).

| # | Unit | Gate | Proof exists locally |
| --- | --- | --- | --- |
| ~~C1~~ done `1957432` | `config` subcommand (`init`/`show`/`path`) plus `run` flag precedence | YAML byte-identical to Go, and `run --show-config` diff | Go binary at `/work/apps/mantle-go/bin/mantle` |
| ~~C2~~ done `4ef8996` | `trace` subcommand: forward hooks (attention out, FFN out), `--chat-template`, Go-style trace JSON | trace JSON identical to a fresh Go trace on Qwen3-0.6B, HTML escaping included | needs one Go trace run (cheap, Qwen3-0.6B only) |
| C3 | `pull` subcommand (network, then `pack`) | recorded HF API JSON to file list, packed `.mcf` hash equal to a Go `pull` of the same repo | open decision: HTTP transport |
| ~~A1~~ done `9335f78` | `mantle-audio` crate: WAV, FFT, STFT, mel, constants | byte/float equal to `internal/audio` fixtures (`logmel_fixtures.json`, `mel_filters_*.json`) | yes, committed in the Go tree |
| ~~A2~~ done `bebe56e` | Omni audio tower plus projector (`engine`) | `lfm3omni_{mel,feats}.f32` and `lfm3omni_reference.json` | `LFM3-Omni-2B.mcf` |
| ~~A3~~ done `5f27fd2` / `e545343` | Audio placeholder expansion, embed splice, `run --audio` | `engine/tests/multimodal.rs`: prompt tokens and `prefill_embeds` rows; app `--audio` flag tests | same checkpoint plus `lfm3omni_test.wav` |
| ~~V1~~ done `099a378` | `ProcessorConfig`, vision config build (`model`) | unit tests on the two JSON blobs | yes |
| ~~V2~~ done `66cd178` | Image decode, `smart_resize`, bicubic AA, patchify, video frames (`ops`) | `lfm3vl_resized_*.u8`, `lfm3vl_image_*_pixels.f32`, `lfm3vl_video_pixels.f32` | yes, no model needed |
| ~~V3~~ done `ed91133` | LFM3-VL vision tower plus projector (`engine`) | `lfm3vl_image_*_feats.f32`: 1.3e-6 and 2.3e-6 against Go's 1e-4 tolerance | `LFM3-VL-2B.mcf` |
| ~~V4~~ done `5f27fd2` / `e545343` | Vision placeholder expansion and splice, `run --image`/`--video` | `engine/tests/multimodal.rs`: `expand_prompt` and `prefill_embeds`; app `--image`/`--video` flag tests | same checkpoint |
| M1 (deferred) | `afmoe` MoE wiring: delete the refusal at `loader.rs:1046`, make `load_moe_layer` live | synthetic tiny afmoe container, greedy equal to Go | open decision: build the container |
| M2 (deferred) | `gemma4` MoE block (softmax router, stacked 3-D experts, two extra norms, dense+MoE) | synthetic tiny gemma4-MoE container, greedy equal to Go | open decision: same |
| ~~U1~~ done `b8e21fb` | Device q8 KV cache (`DeviceKvType::Q8` decode + prefill, wired to `--cache-type q8` in `b4e06ba`) | `q8_kv_device.rs` within ADR-010 bounds: Qwen3-0.6B.k4 rel `9.000e-2` <= `0.15` (10/16 greedy, 3.41x below F16-vs-CPU-Q8), LFM3-1.7B.k4 rel `2.336e-2` <= `0.05` (16/16 greedy), 56.25% of F16 KV bytes | RTX 3050 (`82/82` strict `full-parity` CUDA) |
| ~~U2~~ done `db93f63` / `cd032e4` | Gemma 3/4 on the device: shared KV, `value_from_key`, V head norm, per-layer head/FFN widths, GELU FFN, BF16 activation rounding, layer scale and per-layer inputs | `gemma_device.rs`: f16 CPU/device KV, 6-token natural prompt, <= `1e-1` relative per-layer and <= `2e-1` relative logits, 8/8 greedy, exact token-by-token prefill fallback and residency accounting. Five containers: Gemma 3 270m bf16/k4, Gemma 4 E2B k4/q8, E4B k4 | RTX 3050 and `carina` (RTX 3060 12 GiB) |
| ~~U3~~ done `b4e06ba` | Graceful device refusal for unsupported architectures (MoE, DeltaNet, Mamba, Inkling, etc.; ADR-015) | `--backend cuda` prints `backend cuda: using CPU (<reason>)` on stderr and falls back to CPU on `DeviceError::Unsupported` while keeping hard failures fatal; `58/58` `mantle-app --features cuda` | RTX 3050 + CPU (`57/57` default, `58/58` cuda) |
| ~~U4~~ done `3fdfb36` | Internal static FFN graph replay, no CLI flag | `graph_replay.rs`: graph-on/graph-off f32 bit equality on prompt logits, 16 greedy steps, argmax, taps, prefill and reset; 3332 graph launches, 28 warm-up direct launches, 0 fallbacks. `carina` gen tok/s graph-on vs off: 77.79 vs 76.63 (E2B q8), 58.18 vs 57.71 (E4B k4) | RTX 3050 and `carina` |
| X1 | Move `rust/*` to the root, delete Go, rewrite CI and docs | `cargo test`, clippy, fmt green at the root; CI green | gate 1-7 below |

Owner decisions, 2026-12-01: image decoding uses `png` plus `jpeg-decoder`; `pull`
shells out to `curl` instead of linking TLS (ADR-014); CUDA parity is behaviour
parity, not device coverage (ADR-015); MoE is **deferred past the cutover**, so M1
and M2 are not closeout blockers.

Status 2026-12-02: the CUDA list is closed. U1 (`b8e21fb`), U2 (`db93f63` /
`cd032e4`), U3 (`b4e06ba`) and U4 (`3fdfb36`) are done. Final gates on the
consolidated head: `637` passed / `0` failed / `5` ignored workspace default,
`200` passed / `0` failed / `7` ignored strict Go-parity, `68/68` default CUDA,
`88/88` strict `full-parity` CUDA, `61/61` `mantle-app --features cuda`, and
clippy plus rustfmt clean. The Gemma device gate ran on five containers across
the RTX 3050 and `carina`. A3 and V4 are done at `5f27fd2` / `e545343`; C3 and
X1 remain on the list.

Ordering: C1 and A1 and V1-V2 first because they need no checkpoint and no GPU;
then V3-V4 and A2-A3 (one checkpoint each); C2 and C3; then U1-U3; M1-M2 last
because their gate has to be manufactured; X1 when the list is empty.

### Why the CUDA list is short

Go CUDA is not a device forward. It loads the SIMD runtime and swaps in a device
`core.Ops`, so every architecture "runs" on CUDA with per-op host fallback that
is only visible in `MANTLE_CUDA_TRACE` counters (`cuda.go:61,81`; `ops.go:397`).
Rust reimplemented the forward, so it has to earn each architecture. Matching Go
on MoE, DeltaNet and Mamba would mean writing device paths Go does not really
have, to reach a speed Go does not reach. U3 is the honest substitute.

Dropped from the Go port (not permanent limits on what CUDA can do): Go's old
`--gpu-layers` managed/prefetch offload (that specific mechanism was too slow to
carry over; split GPU/host placement remains open for future work), `--use-graph`,
the quant-prefill A/B switches, `--cuda-weight-mode dequant`, `--tile-*`, and the
unified-memory fallback. U4 is an internal static FFN replay with no CLI surface;
it does not reinstate the dropped `--use-graph` software DAG path.

## Verification gates for the cutover itself

Tests run in two tiers, selected by a feature rather than by `#[ignore]`, so the
tier a file belongs to is visible in the source and a skip cannot be mistaken for
a pass.

| Tier | Command | Contents |
| --- | --- | --- |
| default | `cargo test` | unit, kernel and format tests, one end-to-end model (Qwen3-0.6B.k4) and the weight-residency check. 506 tests, 28 s wall measured in a debug build. |
| parity | `cargo test --features full-parity` | every model-loading parity test: engine `forward`, `lfm`, `gemma`, `qwen35_granite`, `falcon`, `dspark`, `prefill`, plus `inspect_parity`. 552 tests, 11 min wall measured in release; `inspect_parity` alone is 6 min of it. |
| cuda default | `cargo test --manifest-path cuda/Cargo.toml` | the 58 kernel fixture tests, under a second. Needs `nvcc` and `LIBRARY_PATH=/usr/local/cuda-13.2/lib64` here. |
| cuda parity | `cargo test --manifest-path cuda/Cargo.toml --features full-parity` | the kernel fixtures plus 14 device tests (device decode, LFM3 device, prefill device, int8 fast). 26 s measured, and it needs the model corpus and a GPU. |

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

- **The towers' attention softmax is `f32::exp`, not `fast_exp`.** Unifying the
  scoring path put both tower attentions and the decoder's `cached_attention` on
  one softmax, which uses `f32::exp` because that is what HF computes. The towers
  previously went through `ops::softmax`'s `fast_exp`, so their features and
  logits moved by 1e-7 to 3e-7: vision 1.34e-6 to 1.65e-6 and 2.32e-6 to
  2.05e-6 against a 1e-4 tolerance, audio 7.75e-7 to 9.54e-7 and 5.05e-4 to
  5.05e-4 against 5e-3. `rust/NOTES.md` has the before/after table under "One
  scoring path and one softmax path for attention". This is the documented
  cause of that shift; it is not drift and nothing should restore `fast_exp` to
  shrink the numbers.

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
- The current CUDA backend supports `f16` KV cache (used for `--cache-type f16`
  and the default `f32`) and native `q8` KV cache (`--cache-type q8`). Today it
  requires full-VRAM residency (the loaded model and KV cache must fit on the
  device; hybrid host/VRAM placement isn't implemented yet), and falls back
  cleanly to CPU with a one-line stderr explanation for unsupported
  architectures under both `auto` and `cuda` (ADR-015); hard build, device,
  VRAM, or container failures still error under `cuda` and fall back under
  `auto`. DSpark drafting is CPU-only.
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
