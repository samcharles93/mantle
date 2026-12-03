set dotenv-load
set shell := ["bash", "-euo", "pipefail", "-c"]
set working-directory := "rust"

mcf_dir := env("MCF_DIR", "/work/models/mcf")
bin := "target/release/mantle"
# The CUDA build lands on its own path: `build` writes `bin` without the feature,
# so a shared `target/` would otherwise swap a measuring binary for a CPU one
# between runs.
bin_cuda := "target/release/mantle-cuda"

# A bare `just` used to build, so asking what the file offered replaced whichever
# binary was being measured.
#
# List the recipes
default:
    @just --list

# Build the mantle binary (rust/target/release/mantle)
build:
    cargo build --release -p mantle-app

# Build and put `mantle` on PATH (~/.local/bin), so a bare `mantle` works
install: build
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @echo "installed $HOME/.local/bin/mantle"

# The same, with the CUDA backend compiled in
install-cuda:
    cargo build --release -p mantle-app --features cuda
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @echo "installed $HOME/.local/bin/mantle (cuda)"

# `build-cuda` also leaves a copy on `bin_cuda`, which no cuda-less recipe
# writes, so a measurement cannot be silently served by a CPU binary.
#
# Build with the CUDA backend (needs nvcc), and keep a copy on `bin_cuda`
build-cuda:
    cargo build --release -p mantle-app --features cuda
    cp target/release/mantle {{ bin_cuda }}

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

# Crate dependency direction, from `cargo metadata` (rust/MAP.md as a gate)
check-layering:
    python3 ../scripts/check_layering.py

# Duplicated function bodies across the Rust and CUDA sources (the `dupl` gate).
# The self-test runs first: it plants a copy and a short function and checks the
# detector finds one and ignores the other, so a silently broken check fails the
# gate instead of reporting zero.
#
# Duplicate scan, with its self-test first
check-dupes:
    python3 ../scripts/dupcheck.py --self-test
    python3 ../scripts/dupcheck.py

# TODO/FIXME/HACK markers in source, allowlist in scripts/todo-allow.txt
check-todos:
    python3 ../scripts/check_todos.py

# The default gate: format, lint, architecture, duplication, placeholders, tests.
# Run this before every commit; it is what CI would run if CI ran anything.
check: lint check-layering check-dupes check-todos test

# The device tier, which needs a GPU and is never covered by `check`
check-cuda:
    cargo test --release --manifest-path cuda/Cargo.toml
    cargo clippy --release --all-targets --manifest-path cuda/Cargo.toml -- -D warnings

# Fast loop: lint and test the crates whose sources changed since main, named as
# directories (just wt-check app kernels). The full gate still runs once, on the
# merged tree, because a crate's own tests do not cover the crates that call it.
wt-check *args:
    #!/usr/bin/env bash
    set -euo pipefail
    base="$(git merge-base HEAD main 2>/dev/null || echo main)"
    if [ -n "{{ args }}" ]; then
        dirs="{{ args }}"
    else
        dirs="$( { git diff --name-only "$base"; git ls-files --others --exclude-standard; } \
            | grep -E '^rust/[^/]+/' | cut -d/ -f2 | sort -u)"
    fi
    if [ -z "$dirs" ]; then
        echo "wt-check: nothing changed since $base"
        exit 0
    fi
    cargo fmt --all
    for dir in $dirs; do
        if [ ! -f "$dir/Cargo.toml" ]; then
            continue
        fi
        if [ "$dir" = cuda ]; then
            # Outside the workspace, and its tests need a GPU: not this loop.
            echo "wt-check: skipping rust/cuda, use \`just check-cuda\`"
            continue
        fi
        echo "wt-check: $dir"
        cargo clippy --release --all-targets --no-deps --manifest-path "$dir/Cargo.toml" -- -D warnings
        cargo test --manifest-path "$dir/Cargo.toml"
    done

# Run a test prompt on the GPU (suffix selects a variant, e.g. `.k4`)
run-cuda model suffix="": build-cuda
    {{ bin_cuda }} run -m "{{ mcf_dir }}/{{ model }}{{ suffix }}.mcf" --steps 128 --show-tokens \
        --backend cuda --system "You are a helpful assistant." \
        --prompt "In 100 words, tell me about you."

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

# Run an evaluation suite and write RESULTS.md (note: cwd is rust/; build-cuda first so `bin` stays CPU-only)
eval suite="scripts/eval-suites/lfm3-1.7b.json" out="spike/issue-14-rust" *args: build-cuda build
    python3 ../scripts/eval_report.py run --suite "{{ suite }}" --out "{{ out }}" {{ args }}

# Re-render RESULTS.md from an existing eval run directory
eval-render run_dir="spike/issue-14-rust" *args:
    python3 ../scripts/eval_report.py render "{{ run_dir }}" {{ args }}
