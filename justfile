set dotenv-load
set shell := ["bash", "-euo", "pipefail", "-c"]
set working-directory := "rust"

mcf_dir := env("MCF_DIR", "/work/models/mcf")
bin := "target/release/mantle"

default: build

# Build the mantle binary (rust/target/release/mantle)
build:
    cargo build --release -p mantle-app

# Build the mantle binary with the CUDA backend (needs nvcc)
build-cuda:
    cargo build --release -p mantle-app --features cuda

# Default test tier (one small model)
test *args:
    cargo test -j 4 {{ args }}

# Every model parity gate (slow, needs the model corpus)
test-full *args:
    cargo test -j 4 --release --features full-parity {{ args }}

# CUDA kernel tests (needs a GPU)
test-cuda *args:
    cargo test -j 4 --manifest-path cuda/Cargo.toml {{ args }}

# CUDA device parity (needs a GPU and the model corpus)
test-cuda-full *args:
    cargo test -j 4 --release --manifest-path cuda/Cargo.toml --features full-parity {{ args }}

# Kernel and ops benchmarks
bench:
    cargo bench --bench kernels
    cargo bench --manifest-path ops/Cargo.toml --bench ops

# Format the workspace and the CUDA crate
fmt:
    cargo fmt --all
    cargo fmt --manifest-path cuda/Cargo.toml

# Format check and clippy, workspace and CUDA crate
lint:
    cargo fmt --all --check
    cargo fmt --manifest-path cuda/Cargo.toml --check
    cargo clippy --release --all-targets -- -D warnings
    cargo clippy --release --all-targets --manifest-path cuda/Cargo.toml -- -D warnings

# lint, then the default test tier
check: lint test

# Run a test prompt (suffix selects a variant, e.g. `.k4`)
run model suffix="": build
    {{ bin }} run -m "{{ mcf_dir }}/{{ model }}{{ suffix }}.mcf" --steps 128 --show-tokens \
        --system "You are a helpful assistant." --prompt "In 100 words, tell me about you."

# Quantize an MCF model
quantize model method="k4": build
    {{ bin }} quantize --input "{{ mcf_dir }}/{{ model }}.mcf" --output "{{ mcf_dir }}/{{ model }}.{{ method }}.mcf" --method {{ method }}

# Inspect an MCF file
inspect file: build
    {{ bin }} inspect -m "{{ file }}"
