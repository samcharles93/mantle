set dotenv-load
set shell := ["bash", "-euo", "pipefail", "-c"]

python := if os() == "windows" { "python" } else { "python3" }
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

# Build the mantle binary (target/release/mantle)
build:
    cargo build --release -p mantle-app

# Build for Android aarch64 (Pixel Tensor / ARMv9) using the Android NDK
build-android api="35":
    #!/usr/bin/env bash
    set -euo pipefail
    ndk="${ANDROID_NDK_HOME:-}"
    if [ -z "$ndk" ] || [ ! -d "$ndk" ]; then
        sdk="${ANDROID_HOME:-$HOME/Android/Sdk}"
        ndk="$(ls -d "$sdk"/ndk/* 2>/dev/null | sort -V | tail -n 1)"
    fi
    if [ -z "$ndk" ] || [ ! -d "$ndk" ]; then
        echo "Android NDK not found; set ANDROID_NDK_HOME or install under ~/Android/Sdk/ndk" >&2
        exit 1
    fi
    bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
    clang="$bin/aarch64-linux-android{{ api }}-clang"
    CC_aarch64_linux_android="$clang" \
    AR_aarch64_linux_android="$bin/llvm-ar" \
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$clang" \
        cargo build --release --target aarch64-linux-android -p mantle-app

# Typecheck and clippy for Android aarch64
check-android api="35":
    #!/usr/bin/env bash
    set -euo pipefail
    ndk="${ANDROID_NDK_HOME:-}"
    if [ -z "$ndk" ] || [ ! -d "$ndk" ]; then
        sdk="${ANDROID_HOME:-$HOME/Android/Sdk}"
        ndk="$(ls -d "$sdk"/ndk/* 2>/dev/null | sort -V | tail -n 1)"
    fi
    if [ -z "$ndk" ] || [ ! -d "$ndk" ]; then
        echo "Android NDK not found; set ANDROID_NDK_HOME or install under ~/Android/Sdk/ndk" >&2
        exit 1
    fi
    bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
    clang="$bin/aarch64-linux-android{{ api }}-clang"
    CC_aarch64_linux_android="$clang" \
    AR_aarch64_linux_android="$bin/llvm-ar" \
    CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$clang" \
        cargo clippy --target aarch64-linux-android --all-targets -- -D warnings

# aarch64 unit tests under qemu-user (-cpu max): needs the musl target and qemu
test-aarch64 *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! command -v qemu-aarch64 >/dev/null; then
        echo "qemu-aarch64 not found; install qemu-user" >&2
        exit 1
    fi
    # blake3 builds a C NEON kernel on aarch64 and there is no musl cross cc
    # here; the portable Rust path hashes identically.
    CARGO_FEATURE_NO_NEON=1 \
    RUSTFLAGS="-C linker=rust-lld" \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="qemu-aarch64 -cpu max" \
        cargo test --target aarch64-unknown-linux-musl {{ args }}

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

# Slow model-loading tests (needs the model corpus)
test-full *args:
    cargo test -j 4 --release -p mantle-engine --features full-parity {{ args }}

# CUDA kernel tests (needs a GPU)
test-cuda *args:
    cargo test -j 4 --manifest-path cuda/Cargo.toml {{ args }}

# CUDA device tests (needs a GPU and the model corpus)
test-cuda-full *args:
    cargo test -j 4 --release --manifest-path cuda/Cargo.toml --features full-parity {{ args }}

# Ops benchmarks
bench:
    cargo bench --manifest-path ops/Cargo.toml --bench routing

# Format the workspace and the CUDA crate
fmt:
    cargo fmt --all
    cargo fmt --manifest-path cuda/Cargo.toml

# Format check on the workspace and the CUDA crate; clippy on the workspace
# only, the CUDA crate's clippy is in the check-cuda device tier
lint:
    cargo fmt --all --check
    cargo fmt --manifest-path cuda/Cargo.toml --check
    cargo clippy --release --all-targets -- -D warnings

# The Vulkan crate sits outside the workspace, so lint and test it by manifest
check-vulkan:
    cargo clippy --manifest-path vulkan/Cargo.toml --all-targets -- -D warnings
    cargo test --manifest-path vulkan/Cargo.toml

# Crate dependency direction, from `cargo metadata`
check-layering:
    {{ python }} scripts/check_layering.py

# Duplicated function bodies across the Rust and CUDA sources (the `dupl` gate).
# The self-test runs first: it plants a copy and a short function and checks the
# detector finds one and ignores the other, so a silently broken check fails the
# gate instead of reporting zero.
#
# Duplicate scan, with its self-test first
check-dupes:
    {{ python }} scripts/dupcheck.py --self-test
    {{ python }} scripts/dupcheck.py

# TODO/FIXME/HACK markers in source, allowlist in scripts/todo-allow.txt
check-todos:
    {{ python }} scripts/check_todos.py

# Architecture capability matrix completeness check
check-arch:
    {{ python }} scripts/check_arch_matrix.py

# Model cards (docs/models.html) data shape and spec names
check-cards:
    {{ python }} scripts/model_cards.py check

# The default gate: format, lint, architecture, duplication, placeholders, tests.
# Run this before every commit; it is what CI runs.
check: lint check-layering check-dupes check-todos check-arch check-cards test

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
            | cut -d/ -f1 | sort -u)"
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
            echo "wt-check: skipping cuda/, use \`just check-cuda\`"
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

# Run an evaluation suite and write RESULTS.md (build-cuda first so `bin` stays CPU-only)
eval suite="scripts/eval-suites/lfm3-1.7b.json" out="out/eval-run" *args: build-cuda build
    python3 scripts/eval_report.py run --suite "{{ suite }}" --out "{{ out }}" {{ args }}

# Re-render RESULTS.md from an existing eval run directory
eval-render run_dir="out/eval-run" *args:
    python3 scripts/eval_report.py render "{{ run_dir }}" {{ args }}
