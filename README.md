# Mantle

A model execution runtime and container tooling built around the Model Container Format (**MCF**), running on CPU, CUDA and Vulkan.

There are two halves to this repository:
- **Mantle**: the execution engine, kernels, tokenizers, and CLI (`app/`, `engine/`, `cuda/`, `vulkan/`, `kernels/`, `ops/`, `model/`, `decoding/`, `audio/`, `tokenizer/`).
- **MCF** (`mcf/`, [model-container-file.md](model-container-file.md)): a single-file, random-access container format for model weights (raw or quantised), configs, and tokenizers.

## Setup

Prebuilt binaries for Linux x86_64 (CPU, CUDA with bundled CUDA runtime libraries, and Vulkan), Linux ARM64 (CPU), macOS Apple Silicon (CPU), and Windows x86_64 (CPU and Vulkan) are attached to [GitHub Releases](https://github.com/samcharles93/mantle/releases). Extract the archive and run `mantle` directly (for the CUDA archive, keep the `lib/` directory alongside the `mantle` binary), or upgrade an existing install in place with `mantle self-update` (`--variant cpu|cuda|vulkan`).

Quickstart from a fresh binary:

```sh
mantle pull samcharles93/LFM3-1.7B-MCF --file k4 -y
mantle show LFM3-1.7B
mantle run LFM3-1.7B "Explain KV caches in three sentences."
```

To build from source:

```sh
just build          # CPU binary  -> target/release/mantle
just build-cuda     # + CUDA      -> target/release/mantle (and target/release/mantle-cuda)
just build-vulkan   # + Vulkan    -> target/release/mantle (and target/release/mantle-vulkan)
just install        # install CPU binary to ~/.local/bin/mantle
just install-cuda   # install CUDA binary to ~/.local/bin/mantle

# Without `just`:
cargo build --release -p mantle-app                  # CPU-only
cargo build --release -p mantle-app --features cuda  # + CUDA (MANTLE_CUDA_ARCH=all for portable fatbins)
cargo build --release -p mantle-app --features vulkan  # needs glslc on PATH

mantle config init   # then set models_dir in the file it prints
mantle ls            # the models, grouped by family
```

CPU support is always built in. `--backend auto` tries available GPU backends before falling back to CPU. Select `--backend vulkan` to request Vulkan explicitly. Building it requires the Shaderc `glslc` compiler (included in the Vulkan SDK); running it requires a Vulkan driver.

On Windows you can use an unpacked Vulkan SDK without installing it. Set `$env:VULKAN_SDK` to the SDK folder containing `Bin\glslc.exe` in the PowerShell session used for the build.

Vulkan runs supported dense, hybrid recurrent and routed MoE text decoders. TC2, TC3, TQ, AQ4 and AQ4M weights stay packed on device, including embedding tables and output heads. These paths use f32 activations, so logits can differ from CPU kernels that quantise activations. Router projections and expert matrices run on device. Host top-k selection requires a synchronization per routed layer. Native NVFP4/MXFP8 expert blocks, parallel MoE, ZAYA EDA routing and continuous batching are not supported.

On supported decoders, Vulkan runs the LFM3-VL and Qwen3.5 image/video towers and the LFM3-Omni audio tower. Preprocessing and prompt expansion run on the host; the learned encoders, projectors and decoder run on device. Video frames are encoded independently and audio clips start with fresh state. Qwen3.5 uses three-axis positions during prefill and the resulting RoPE offset during decode. Media requiring other towers (including Muse-Glimmer and Gemma3 vision) or bidirectional decoder image attention is rejected rather than silently answered as text.

## Container layout compared with GGUF

| Dimension | MCF (`.mcf`) | GGUF (`ggml`) |
| :--- | :--- | :--- |
| **On-disk quantised layout** | 64-byte-aligned Structure of Arrays (SoA) separating scales, biases, and packed codes | Interleaved Array of Structures (AoS) blocks such as 18-byte `block_q4_0` and 144-byte `block_q4_K` |
| **CPU and GPU load path** | Zero-copy `mmap` on `q8`, nibble-only CPU 8-row repack, and direct 16-byte GPU `cp.async` without persistent layout lock-in | Load-time AoS-to-AoSoA RAM copy on CPU or per-tile register-staged de-interleaving in CUDA shared memory |
| **Sub-4-bit and native formats** | `nq4` lookup tables, 2-bit and 3-bit Fast Walsh-Hadamard Transform Viterbi trellis (`tc2`, `tc3`), ternary (`tq`), and native `NVFP4`/`MXFP8`/`MXFP4` | Legacy, K-quant, and I-quant block matrix |
| **Integrity and provenance** | 16 MiB chunked BLAKE3 manifest (`integrity.v1`), pinned upstream commit (`provenance.v1`), and Ed25519 signatures | External file checksums |
| **Embedded quality receipts** | `quality.v1` in `0x0108 AuxData` recording measured KL divergence, top-1 agreement, perplexity, and per-role dtype summary (`mantle show`) | External benchmark notes |

## Run a model

```sh
mantle                                  # pick a model from a menu, then talk to it
mantle run granite                      # pick one of granite's variants, then talk
mantle run --models-path ./LFM3-1.7B-MCF  # pick from a directory of .mcf files
mantle run granite-4.2-3b.k4            # talk to that model
mantle run granite-4.2-3b.k4 "Hello"    # one answer, then exit (also -p "Hello")
echo "Hello" | mantle run granite-4.2-3b.k4
mantle run granite-4.2-3b.k4 --continue "And then?"   # carry on the last conversation
mantle run -m LFM3-1.7B -m LFM3-1.7B.k4 "Explain KV caches"   # same prompt, both models, a table
```

A model is named by its container metadata (`MODEL_INFO` model name plus the quantisation recorded in `QuantInfo`/`provenance.v1`), the start of one, or a path. Containers without `MODEL_INFO` fall back to the file name without `.mcf`. Pass `--models-path <dir>` to override `models_dir` for one command, and `--cache-type q8` (`-ct q8`) for half-size 8-bit KV cache on CUDA.
When a name matches several files, a terminal shows a menu with each file's
size, quantisation and whether it fits in memory; a script gets exit status 2
and the list. `default_model` in the config file is used when no model is given
and nobody is at a terminal.

In a conversation, `/help` (or `/?`) lists the commands (`/model`, `/retry`,
`/system`, `/tools`, `/clear`, `/save`, `/exit`). Esc or Ctrl-C stops a reply;
you can type your next message while it streams, and Enter sends it when the
reply ends. `/exit`, Ctrl-D or Ctrl-C twice leaves. Conversations save
themselves under `~/.local/state/mantle/chats/` in the `--messages-json` format.

Pass `--agent` (or `--tools read,grep,find,ls`) to give the model read-only workspace tools and run a tool-calling loop in either one-shot or interactive mode. Tools run automatically by default; pass `--confirm` to prompt before each call, `--workdir` to confine built-in tools to a root directory, or `--max-tool-turns` to cap rounds. Pass `--lookup <n>` to draft tokens from earlier in the context, and `--lookup-index <dir>` with it to also draft from the tokenized text files in a workspace directory.

For scripts: the answer is the only thing on stdout. `-q` drops thinking, stats
and notices; `--stats json` prints one JSON line on stderr; `--seed` repeats a
run (the stats show the seed used). `-v` adds engine warnings.

```sh
# Looped models take an explicit pass count
mantle run LFM3-1.7B-Looped --loops 3 "Name three primary colours."

# Greedy sampling with a system message
mantle run Inkling-2-Mini --temp 0 --system "You are a helpful assistant." "Name three primary colours."
```

### Example output

Running [`Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf`](https://huggingface.co/samcharles93/Qwen4-35B-A3B-MCF) (33.35 GiB) on an RTX 3050 (4 GiB VRAM) + Core i5-12500H laptop (64 GiB RAM) with `mantle 1.1.0`:

```text
$ mantle run -m ./Qwen4-35B-A3B.nq4-32-q8-plenq4.mcf -p "This is just a test to determine the current state of the application"
context 34.8k of 1048.6k tokens fits in free VRAM; -c sets it
The user has sent a message that says "This is just a test to determine the current state of the application" — but there's no actual application, code, or context here. This appears to be the start of a conversation with no prior context.

I should respond helpfully and ask what they'd like me to do or check. There's no system prompt indicating I'm embedded in some app. So this is just a user message claiming it's a test.

The most useful response: acknowledge, note that there's nothing here yet for me to inspect, and ask what they want tested/checked — maybe offer suggestions about what I can help with (e.g., if they're testing an integration, they could paste logs, code, etc.). Keep it brief.
  ✓ thought · 157 tok · 10.48s

Got it — though from my side this looks like a fresh conversation with no prior context: no files, code, logs, or system information has come through yet.

A few possibilities for what you might be doing:

- **Testing whether I'm connected/responding:** I am — messages are coming through fine.
- **Checking if some integration is passing data along (files, tool output, etc.):** Nothing else arrived with your message, so if you expected attachments or context to appear, that pipeline may not be wired up.
- **Wanting me to review something specific:** Paste the code, error messages, config, or describe what you'd like evaluated and I'll dig in.

What would you like me to look at?

──────────────────────────────────────────────────────────
  prefill   20.1 tok/s           35 tok   1.74s to first token
  generate  16.9 tok/s          310 tok  18.36s incl 157 think
  wall                                            20.11s total
  context               345 / 34816 tok
```

## Serve

Start an OpenAI-compatible HTTP server backed by local `.mcf` models:

```sh
mantle serve --models-path "$MANTLE_MODELS_DIR" --model granite-4.2-3b.k4
mantle serve --models-path "$MANTLE_MODELS_DIR" --decide-model gemma-3-270m-it.k4 --model granite-4.2-3b.k4
```

Endpoints:
- `GET /healthz` — server and slot residency status
- `GET /v1/models` — discovered `.mcf` catalog and active slots
- `POST /v1/responses`, `GET /v1/responses/{id}`, `POST /v1/responses/{id}/cancel`, `DELETE /v1/responses/{id}` — Responses API (SSE streaming, `background: true` async polling and resumable streams, tool calls, reasoning, `previous_response_id` KV reuse)
- `POST /v1/chat/completions` — Chat Completions (SSE streaming, `stream_options.include_usage`)
- `POST /v1/decisions` — zero-decode logit scoring for `predicate`, `choice`, and `score` questions (uses native calibrated System One inference when backed by a Decision Model such as `LiquidAI/d1-2B`)
- `POST /v1/systemone` — native Decision Model System One endpoint (`noul`, `choice`, `multiple` choice, `score`, pointer `text`/`number`/`date` extraction, and grid `number` estimation with packed `set` attention and embedded `calibration.json`)

Requests run in a dynamic Main Slot (unloaded before loading a replacement, with optional `--idle-unload <seconds>`) with continuous batching up to 16 concurrent sequences on CPU and CUDA (attention, `short_conv`, and `delta_net` architectures). On CPU, `--prefix-cache-tokens <n>` (default 1024, 0 disables) keeps up to n tokens of one recent prompt's KV so concurrent requests sharing a system prompt and tool schema copy its rows instead of prefilling them again. Pass `--lookup <n>` with `--lookup-index <dir>` to draft from earlier context and indexed workspace files (served one request at a time while lookup is on). Pass `--decide-model` to pin a separate model for `/v1/decisions` and `/v1/systemone` without evicting the Main Slot. Use `--host`, `--port` (default `127.0.0.1:6268`), `--backend`, `--max-context`, `--queue-limit`, and `--max-responses` to configure serving limits.

## Pack & quantise containers

Pack a Hugging Face Safetensors directory into a single `.mcf` container (weights, `config.json`, tokenizer, chat template, and a BLAKE3 integrity manifest):

```sh
mantle pack /path/to/model /work/models/mcf/MyModel.mcf
```

### Quantisation methods & CUDA VRAM

| Method | Approx. size | Uses GPTQ / importance | Stacked MoE experts | CUDA VRAM layout |
| :--- | :--- | :--- | :--- | :--- |
| `q8` | ~8.5 bpw | No | Yes | Block int8 (`CachedInt8` ~9.0 bpw; `TableFormat::Q8` ~8.5 bpw for stacked experts) |
| `k6` | ~6.5 bpw | No | No | Packed 6-bit (`RawK6`, ~6.31 bpw in VRAM) |
| `nq4-32` / `nq4-64` / `nq4-128` | ~4.5 / 4.25 / 4.13 bpw | Yes | Yes | Packed 4-bit (`RawTable`) |
| `k4` | ~4.31 bpw | No | No | Packed 4-bit (`RawK4`) |
| `tc3-64` / `tc3-128` | ~3.25 / 3.13 bpw | Yes | Yes | Packed 3-bit FWHT trellis (`RawTable`) |
| `tc2-64` / `tc2-128` | ~2.25 / 2.13 bpw | Yes | Yes | Packed 2-bit FWHT trellis (`RawTable`) |
| `tq-64` / `tq-128` / `tq-256` | ~1.88 / 1.75 / 1.69 bpw | Yes | Yes | Packed ternary (`RawTable`) |

Only `nq4`, `tq`, and `tc` consume `--calibration` and `--importance`. Legacy `q4` and early `k2`, `k3`, `uq*`, `gq*`, `int4`, and `int8` formats have been removed (their dtype codes remain reserved; see [DECISIONS.md](DECISIONS.md) ADR-034, ADR-035, and ADR-037). Importing `compressed-tensors` `pack-quantized` checkpoints via `mantle pack` transcodes 4-bit weights to GPU-native `aq4m-32`/`aq4-256` and 8-bit weights to `q8` (pass `--dequant-compressed-tensors` to unpack to `BF16`).

### Single-command mixed-precision quantisation

`mantle quantize --budget` runs activation probing, budget allocation, GPTQ calibration, integrity verification, and an optional `--compare` check in one command. On CUDA builds, `--backend` defaults to `auto` (runs probing and `--compare` on CUDA and falls back to CPU if unavailable):

```sh
mantle quantize "$MANTLE_MODELS_DIR/MyModel.mcf" "$MANTLE_MODELS_DIR/MyModel.tc3-nq4-q8.mcf" \
    --budget 2.5GiB \
    --methods tc3-64,nq4-32,k6,q8 \
    --calibrate --act-order \
    --corpus mixed --calib-tokens 2048 --calib-chunk 256 --calib-rows 128 \
    --save-calibration ./cal-out \
    --compare
```

For uniform quantisation without a budget:

```sh
mantle quantize "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" ./LFM3-1.7B.k6.mcf --method k6
```

### Explicit 3-step pipeline (reusable captures, `--score kl`, Stage-2 refinement)

Use the engine tools `probe`, `allocate`, and `quantize` when you want reusable row captures, `--score kl`, or Stage-2 joint-KL swaps. For large MoE models where you already know the target stack precision, such as `tc2-64` or `tc3-128`, you can capture calibration once with `probe --capture-only` and run `quantize` directly with `--calibration`, `--importance`, `--pin`, and `--keep` to skip scoring:

```sh
mantle probe -m "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --corpus mixed --tokens 4096 --chunk 256 --rows 128 \
    --methods tc2-64,tc3-64,nq4-32,nq4-64,k6,q8 \
    --expert-calibration auto --probe-experts 16 \
    --importance-out ./cal/importance.safetensors \
    --calibration-out ./cal/cal.safetensors \
    --capture-out ./cal/rows.safetensors \
    --out ./cal/probe.json
mantle allocate ./cal/probe.json ./cal/alloc.json \
    --model "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --budget 1.1GiB \
    --pin "model.embed_tokens.weight=q8"
mantle quantize "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" ./LFM3-1.7B.mixed.mcf \
    --assignments ./cal/alloc.json \
    --importance ./cal/importance.safetensors \
    --calibration ./cal/cal.safetensors --damp 0.3 --act-order
```

`probe`, `quantize`, `compare`, and `allocate --refine-backend` default `--backend` to `auto`, using CUDA when built with CUDA and falling back to CPU otherwise. Pass `--backend cpu` or `--backend cuda` to override. On CUDA builds, `quantize` and `probe` also run `tc2-*` and `tc3-*` trellis encoding on CUDA in bounded scratch tiles of GPU memory, falling back to CPU when you pass `--act-order` or when calibrated column widths aren't multiples of `64`. For forward captures on CUDA, `probe` keeps routed experts on the CPU by default and copies selected projection inputs back in batches of up to 256 tokens without clearing context. Only `--chunk` resets context within a sample. Both backends support `--importance-out` and `--calibration-out` with the default output score.

With output scoring, `probe` saves requested importance and calibration files before scoring starts. Pass `--capture-only` with any combination of `--calibration-out`, `--importance-out`, and `--capture-out` to stop after capture without writing a probe table. You only need `--capture-out` when saving sampled rows for `--capture-in` replay. To restart scoring or change methods without another forward pass, pass the same source container:

```sh
mantle probe -m "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --capture-in rows.safetensors --methods tc3-64,nq4-32,nq4-64,k6,q8 --out rescored.json
```

Replay starts scoring from the first tensor without loading the text or tokeniser. Under `--backend auto` or `cuda` on CUDA builds, `tc2` and `tc3` stacked candidates still run on CUDA, while all other scoring runs on CPU. Pass `--calibration` or `--importance` explicitly to score with external statistics. Neither file alone contains the sampled rows. Treat the row file as sensitive as the original text.

For rank-3 stacked MoE tensors, `--probe-experts <N>` defaults to `16`, or `0` to score all active experts, and limits decoding and scoring to the `N` highest-call active experts per stack while still reporting exact full-stack byte sizes. Native stacked containers such as `MXFP4`, `NVFP4`, and `MXFP8` decode one expert slice at a time during probing and quantisation without materialising full `f32` stacks. See [docs/quantization.md](docs/quantization.md) for standalone capture, `--expert-calibration auto`, and large-MoE examples.

For floating-point stacked experts, `--capture-precision q8` (on CUDA) converts
as many complete expert layers as fit in free VRAM after reserving space for
execution. Each cached layer runs both expert projections on CUDA with temporary
block-int8 weights. Uncached layers run on the CPU at source precision. The CPU
routes tokens and collects statistics in both cases. Check the logged placement:
available VRAM can change which layers use Q8 and therefore the captured rows.
Reuse the same checkpoint for comparable scoring runs. Scoring reads the
original weights. No intermediate MCF is written.

`probe` scores every weight (2-D matrices and rank-3 stacked experts) under each method on the inputs it actually received. `--rows` sets how many inputs each weight keeps, sampled evenly across the whole text, so a longer sample helps every weight and not just the rarely picked experts. In a mixture-of-experts model, an expert the router never picks on the sample is scored on *off-route* inputs instead, meaning the inputs it would have received had it been picked, and the table lists those tensors under `off_route`. A tensor the forward pass never reaches at all is left out of the table, and `allocate` assigns it from its architecture role (or `--default` with `--no-arch-defaults`).

That score only sees a matrix's own output, not what the error does further down the model, so it can rank a sensitive tensor such as the output head as cheap. `--score kl` measures the whole model instead: for each matrix and method, it quantises just that matrix and records the KL divergence from the unquantised model, exactly as `compare` would on that container. It costs one forward pass per candidate, so narrow it with `--tensors` on a big model. All experts of one layer and role count as one entry unless you pass `--per-expert`. `allocate` uses the KL column when the table has one.

To verify actual VRAM residency and pair quantised weights with low-VRAM KV cache options, inspect the runtime plan:

```sh
mantle run ./MyModel.tc3-nq4-q8.mcf --cache-type q8 --show-plan -n 1 "Hello"
# Other KV options on CUDA: --cache-type fp4 (-ct fp4), or --specache for long context on 4 GiB GPUs
```

## Verify & sign containers

`mantle pack` and `mantle quantize` write a BLAKE3 integrity manifest (`integrity.v1`) into section `0x0108 AuxData` by default. `mantle run` verifies the header and metadata sections on load (`--verify auto`, under 2 ms, zero inference overhead); `--verify full` also hashes every 16 MiB weight chunk in parallel before running, and `--verify-key` requires a matching Ed25519 signature.

```sh
# Pack with upstream Hugging Face provenance pinned to a commit SHA
mantle pack /path/to/model ./out/MyModel.mcf \
    --source-repo org/MyModel --source-rev <40-char-commit-sha>

# Generate an Ed25519 keypair with OpenSSL and write a detached signature (.mcf.sig.json)
openssl genpkey -algorithm ED25519 -out ~/.config/mantle/publisher.pem
openssl pkey -in ~/.config/mantle/publisher.pem -pubout -out ~/.config/mantle/publisher.pub.pem
mantle sign ./out/MyModel.mcf --key ~/.config/mantle/publisher.pem

# Verify container structure, weights, SHA-256 (HF LFS/Xet), template, and signature
mantle verify ./out/MyModel.mcf --sha256 --audit-template --key ~/.config/mantle/publisher.pub.pem

# Run with full weight verification and mandatory signature check
mantle run ./out/MyModel.mcf --verify full --verify-key ~/.config/mantle/publisher.pub.pem "Hello"
```

See [docs/security-hosting.md](docs/security-hosting.md) for Hugging Face and external registry publishing guidelines.

## Eval, trace, benchmark, inspect

`mantle quantize --compare` automatically embeds a `quality.v1` receipt into section `0x0108 AuxData`. Existing containers can be scored and stamped in place with `mantle compare --record` (without rehashing `TensorData`), including candidate KV-cache and tiering modes via `--cache-type q8|fp4` and `--specache`, and inspected with `mantle show`.

```sh
# Compare next-token distributions against a reference container and stamp quality.v1
mantle compare --ref "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    -m "$MANTLE_MODELS_DIR/LFM3-1.7B.nq4-64.mcf" \
    --corpus mixed --max-tokens 512 --record

# Measure long-context candidate KV quantisation or SpeCache divergence against F16 KV
mantle compare --ref "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    -m "$MANTLE_MODELS_DIR/LFM3-1.7B.nq4-64.mcf" \
    --backend cuda --cache-type q8 --max-tokens 8192 \
    --json /tmp/lfm3-nq4-q8kv.json

# Per-layer activation trace
mantle trace -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" \
    --prompt "Name three primary colours." \
    --out /tmp/trace.json \
    --summary-out /tmp/summary.json

# Benchmark throughput (single-sequence, realistic multi-turn preset, continuous batching, per-op GPU profile)
mantle benchmark -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" -n 128 --runs 3 --warmup 1
mantle benchmark -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" --backend cuda --preset chat-2k --cold
mantle benchmark -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" --backend cuda -b 16 -n 128
mantle benchmark -m "$MANTLE_MODELS_DIR/granite-4.2-3b.k4.mcf" --backend cuda --cache-type q8 --profile

# Container inspection and embedded quality.v1 receipt display
mantle inspect -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf" | head -20
mantle show -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf"
```

Representative `Qwen3.5-0.8B` speed and quality figures across formats (`--corpus mixed`, 512 tokens):

| Format | Size (MiB) | BPW | Mean KL | Top-1 | PPL | CUDA Gen (tok/s) | CUDA PP (tok/s) | CPU Gen (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 1,687.85 | 16.00 | 0.000 | 100.0% | 8.47 | 143.2 | 1,623 | 19.9 |
| `q8` | 910.14 | 8.74 | 0.061 | 92.6% | 8.21 | 238.6 | 2,477 | 36.5 |
| `k6` | 683.31 | 6.56 | 0.331 | 84.0% | 8.29 | 292.8 | 2,311 | 29.5 |
| `nq4-64` | 469.43 | 4.51 | 1.072 | 75.5% | 8.35 | 368.5 | 3,557 | 57.5 |
| `k4` | 475.92 | 4.57 | 2.178 | 63.6% | 16.36 | 364.2 | 3,541 | 52.5 |
| `tc3-128` | 352.78 | 3.39 | 1.965 | 65.2% | 8.27 | 277.4 | 2,488 | 29.3 |
| `tc2-128` | 249.08 | 2.39 | 2.424 | 56.4% | 22.38 | 306.6 | 2,692 | 30.2 |

## Documentation & models

- [Configuration reference (`docs/configuration.md`)](docs/configuration.md) — `config.yaml`, `MANTLE_*` environment variables, and built-in runtime defaults (including `CPU_SPEC_DRAFT_WIDTH`)
- [Quantisation and calibration](docs/quantization.md): standalone `--capture-only`, bounded MoE probing, and CUDA `tc2` and `tc3` encoding
- [Architecture capability matrix](docs/architecture-matrix.md) — supported specs across CPU/CUDA prefill, continuous batching, CUDA graphs, and MTP
- [Model Container Format (`model-container-file.md`)](model-container-file.md) — binary layout, sections, alignment, and security invariants
- [Profiling (`docs/profiling.md`)](docs/profiling.md) — `--profile`, `nsys`, `ncu`, and llama.cpp comparisons
- [Long-context decode (`docs/long-context-decode.md`)](docs/long-context-decode.md) & [Decode GQA investigation (`docs/decode-gqa-investigation.md`)](docs/decode-gqa-investigation.md)
- [Security & hosting (`docs/security-hosting.md`)](docs/security-hosting.md) — BLAKE3 manifests, Ed25519 signing, and registry verification
- Pre-packed `.mcf` models on Hugging Face: [`huggingface.co/models?other=mantle`](https://huggingface.co/models?other=mantle)

## Checks & tests

```sh
just check            # fmt, clippy, layering, dupcheck, todo check, default workspace tests
just test-full        # slow model-loading engine tests (needs MANTLE_MCF_DIR)
just check-cuda       # CUDA crate clippy + kernel tests (needs nvcc + GPU)
just check-vulkan     # Vulkan crate clippy + kernel and model tests (needs glslc + GPU)
just test-cuda-full   # CUDA device tests against the model corpus (needs nvcc + GPU)
```
