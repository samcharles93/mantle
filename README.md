# Mantle

A model execution runtime and container tooling built around the Model Container Format (**MCF**), running on CPU (x86_64 SIMD) and CUDA.

There are two halves to this repository:
- **Mantle**: the execution engine, kernels, tokenizers, and CLI (`app/`, `engine/`, `cuda/`, `kernels/`, `ops/`, `model/`, `decoding/`, `audio/`, `tokenizer/`).
- **MCF** (`mcf/`, [model-container-file.md](model-container-file.md)): a single-file, random-access container format for model weights (raw or quantised), configs, and tokenizers.

## Setup

```sh
just build          # CPU binary  -> target/release/mantle
just build-cuda     # + CUDA      -> target/release/mantle (and target/release/mantle-cuda)
just install        # install CPU binary to ~/.local/bin/mantle
just install-cuda   # install CUDA binary to ~/.local/bin/mantle

export MANTLE_MODELS_DIR=/work/models/mcf
mantle list-models
```

CPU-only and CUDA builds are selected at compile time (`--features cuda`). Passing `--backend cuda` on a CPU-only build returns an error; `--backend auto` selects CUDA when built in and the model fits, otherwise falls back to CPU with a notice on stderr.

## Run a model

```sh
# CPU
mantle run -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" \
    -n 64 \
    --show-tokens \
    --prompt "Name three primary colours."

# CUDA
mantle run -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" \
    --backend cuda \
    -n 64 \
    --show-tokens \
    --prompt "Name three primary colours."

# Looped models take an explicit pass count
mantle run -m "$MANTLE_MODELS_DIR/LFM3-1.7B-Looped.mcf" --loops 3 -n 32

# Inkling-2-Mini (CPU), greedy sampling
mantle run -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf" \
    -n 32 \
    --temp 0 \
    --show-tokens \
    --system "You are a helpful assistant." \
    --prompt "Name three primary colours."
```

## Pack & quantise containers

```sh
# Pack a Hugging Face Safetensors directory into .mcf
mantle pack --input /path/to/model --output /work/models/mcf/MyModel.mcf

# Quantise an existing .mcf container (k4, k6, k3, k2, q8, uq2..uq8, or mixed via --assignments)
mantle quantize --input "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" \
    --output /tmp/LFM3-1.7B.k4.mcf \
    --method k4

# Mixed-precision allocation pipeline
mantle probe -m "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" --text-file prose.txt --tokens 128 --out /tmp/probe.json
mantle allocate --probe /tmp/probe.json --budget-bytes 900000000 --out /tmp/alloc.json
mantle quantize --input "$MANTLE_MODELS_DIR/LFM3-1.7B.mcf" --output /tmp/LFM3.mixed.mcf --assignments /tmp/alloc.json --recipe mixed
```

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

# Benchmark throughput
mantle benchmark -m "$MANTLE_MODELS_DIR/LFM3-1.7B.k4.mcf" -n 128 --runs 3 --warmup 1

# Container inspection
mantle inspect -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf" | head -20
mantle show -m "$MANTLE_MODELS_DIR/Inkling-2-Mini.mcf"
```

## Checks & tests

```sh
just check            # fmt, clippy, layering, dupcheck, todo check, default workspace tests
just test-full        # slow model-loading engine tests (needs MANTLE_MCF_DIR)
just check-cuda       # CUDA crate clippy + kernel tests (needs nvcc + GPU)
just test-cuda-full   # CUDA device tests against the model corpus (needs nvcc + GPU)
```
