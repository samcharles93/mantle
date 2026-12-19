# Mantle

A model execution runtime and container tooling built around the Model Container Format (**MCF**), running on CPU (x86_64 SIMD) and CUDA.

There are two halves to this repository:
- **Mantle**: the execution engine, kernels, tokenizers, and CLI (`app/`, `engine/`, `cuda/`, `kernels/`, `ops/`, `model/`, `decoding/`, `audio/`, `tokenizer/`).
- **MCF** (`mcf/`, [model-container-file.md](model-container-file.md)): a single-file, random-access container format for model weights (raw or quantised), configs, and tokenizers.

## Setup

Prebuilt binaries for Linux x86_64 (CPU and CUDA, with bundled CUDA runtime libraries) and Windows x86_64 (CPU) are attached to [GitHub Releases](https://github.com/samcharles93/mantle/releases). Extract the archive and run `mantle` directly (for the CUDA archive, keep the `lib/` directory alongside the `mantle` binary).

To build from source:

```sh
just build          # CPU binary  -> target/release/mantle
just build-cuda     # + CUDA      -> target/release/mantle (and target/release/mantle-cuda)
just install        # install CPU binary to ~/.local/bin/mantle
just install-cuda   # install CUDA binary to ~/.local/bin/mantle

# Without `just`:
cargo build --release -p mantle-app                  # CPU-only
cargo build --release -p mantle-app --features cuda  # + CUDA (MANTLE_CUDA_ARCH=all for portable fatbins)

mantle config init   # then set models_dir in the file it prints
mantle ls            # the models, grouped by family
```

CPU-only and CUDA builds are selected at compile time (`--features cuda`). Passing `--backend cuda` on a CPU-only build returns an error; `--backend auto` selects CUDA when built in and the model fits, otherwise falls back to CPU with a notice on stderr.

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

A model is named by its file name without `.mcf`, the start of one, or a path. Pass `--models-path <dir>` to override `models_dir` for one command, and `--cache-type q8` (`-ct q8`) for half-size 8-bit KV cache on CUDA.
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
- `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` — Responses API (SSE streaming, tool calls, reasoning, `previous_response_id` KV reuse)
- `POST /v1/chat/completions` — Chat Completions (SSE streaming, `stream_options.include_usage`)
- `POST /v1/decisions` — zero-decode logit scoring for `predicate`, `choice`, and `score` questions (uses native calibrated System One inference when backed by a Decision Model such as `LiquidAI/d1-2B`)
- `POST /v1/systemone` — native Decision Model System One endpoint (`noul`, `choice`, `multiple` choice, `score`, pointer `text`/`number`/`date` extraction, and grid `number` estimation with packed `set` attention and embedded `calibration.json`)

Requests run in a dynamic Main Slot (unloaded before loading a replacement, with optional `--idle-unload <seconds>`) with continuous batching up to 16 concurrent sequences on CPU and CUDA (attention, `short_conv`, and `delta_net` architectures). On CPU, `--prefix-cache-tokens <n>` (default 1024, 0 disables) keeps up to n tokens of one recent prompt's KV so concurrent requests sharing a system prompt and tool schema copy its rows instead of prefilling them again. Pass `--lookup <n>` with `--lookup-index <dir>` to draft from earlier context and indexed workspace files (served one request at a time while lookup is on). Pass `--decide-model` to pin a separate model for `/v1/decisions` and `/v1/systemone` without evicting the Main Slot. Use `--host`, `--port` (default `127.0.0.1:8080`), `--backend`, `--max-context`, `--queue-limit`, and `--max-responses` to configure serving limits.

## Pack & quantise containers

```sh
# Pack a Hugging Face Safetensors directory into .mcf
mantle pack --input /path/to/model --output /work/models/mcf/MyModel.mcf

# Quantise an existing .mcf container (k4, k6, k3, k2, q8, gqN-G, nq4-G, tq-G, uq2..uq4, or mixed via --assignments)
mantle quantize --input "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --output /tmp/LFM3-1.7B.k4.mcf \
    --method k4

# Mixed-precision + GPTQ Hessian calibration pipeline
mantle probe -m "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --text-file cal.txt --tokens 4096 --chunk 256 --rows 128 \
    --methods nq4-32,q8 \
    --calibration-out /tmp/cal.safetensors \
    --out /tmp/probe.json
mantle allocate --probe /tmp/probe.json --budget-bytes 1153433600 \
    --allow nq4-32,q8 \
    --pin "model.embed_tokens.weight=q8" \
    --out /tmp/alloc.json
mantle quantize --input "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --output /tmp/LFM3-1.7B.nq4-32-q8.mcf \
    --assignments /tmp/alloc.json \
    --calibration /tmp/cal.safetensors --damp 0.3 --act-order
```

`probe` runs the sample text on the CPU by default. With a CUDA build, `--backend cuda` runs the forward pass on the GPU but keeps routed experts on the CPU by default. It copies selected projection inputs back in batches of up to 256 tokens without clearing context. Only `--chunk` resets context within a sample. Both backends support `--importance-out` and `--calibration-out` with the default output score.

With output scoring, `probe` saves requested importance and calibration files
before scoring starts. Add `--capture-out rows.safetensors` to save sampled
inputs, expert call counts and importance too. Add `--capture-only` and omit
`--out` to stop there. To restart scoring or change methods without another
forward pass, use the same source MCF:

```sh
mantle probe -m "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --capture-in rows.safetensors --methods nq4-32,nq4-64,q8 --out rescored.json
```

Replay runs on the CPU and starts scoring from the first tensor. It doesn't
need the text, tokenizer or CUDA. Pass `--calibration` or `--importance`
explicitly to score with external statistics. Neither file alone contains
the sampled rows. Treat the row file as sensitive as the original text.

For floating-point stacked experts, `--backend cuda --capture-precision q8` converts
as many complete expert layers as fit in free VRAM after reserving space for
execution. Each cached layer runs both expert projections on CUDA with temporary
block-int8 weights. Uncached layers run on the CPU at source precision. The CPU
routes tokens and collects statistics in both cases. Check the logged placement:
available VRAM can change which layers use Q8 and therefore the captured rows.
Reuse the same checkpoint for comparable scoring runs. Scoring reads the
original weights. No intermediate MCF is written.

`probe` scores every weight (2-D matrices and rank-3 stacked experts) under each method on the inputs it actually received. `--rows` sets how many inputs each weight keeps, sampled evenly across the whole text, so a longer sample helps every weight and not just the rarely picked experts. In a mixture-of-experts model, an expert the router never picks on the sample is scored on *off-route* inputs instead, meaning the inputs it would have received had it been picked, and the table lists those tensors under `off_route`. A tensor the forward pass never reaches at all is left out of the table, and `allocate` assigns it from its architecture role (or `--default` with `--no-arch-defaults`).

That score only sees a matrix's own output, not what the error does further down the model, so it can rank a sensitive tensor such as the output head as cheap. `--score kl` measures the whole model instead: for each matrix and method, it quantises just that matrix and records the KL divergence from the unquantised model, exactly as `compare` would on that container. It costs one forward pass per candidate, so narrow it with `--tensors` on a big model. All experts of one layer and role count as one entry unless you pass `--per-expert`. `allocate` uses the KL column when the table has one.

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

```sh
# Compare next-token distributions against a reference container (KL, top-1, PPL)
mantle compare --ref "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" \
    --text-file prose.txt \
    --max-tokens 256 \
    --json /tmp/lfm3-k4.json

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

# Container inspection
mantle inspect -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf" | head -20
mantle show -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf"
```

## Documentation & models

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
just test-cuda-full   # CUDA device tests against the model corpus (needs nvcc + GPU)
```
