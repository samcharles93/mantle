set dotenv-load
set shell := ["bash", "-euo", "pipefail", "-c"]

python := if os() == "windows" { "python" } else { "python3" }
# The CUDA build lands on its own path: `build` writes `target/release/mantle`
# without the feature, so a shared `target/` would otherwise swap a measuring
# binary for a CPU one between runs.
bin_cuda := "target/release/mantle-cuda"
bin_metal := "target/release/mantle-metal"
bin_vulkan := "target/release/mantle-vulkan"

# A bare `just` lists recipes instead of building and clobbering the binary.
[private]
default:
    @just --list --unsorted

# Build the CPU binary (target/release/mantle)
[group('build')]
build:
    cargo build --release -p mantle-app

# Build with CUDA and keep a copy at target/release/mantle-cuda (needs nvcc)
[group('build')]
build-cuda:
    cargo build --release -p mantle-app --features cuda
    cp target/release/mantle {{ bin_cuda }}

# Build with Metal and keep a copy at target/release/mantle-metal (needs macOS/Xcode)
[group('build')]
build-metal:
    cargo build --release -p mantle-app --features metal
    cp target/release/mantle {{ bin_metal }}

# Build with Vulkan and keep a copy at target/release/mantle-vulkan (needs glslc)
[group('build')]
build-vulkan:
    cargo build --release -p mantle-app --features vulkan
    cp target/release/mantle {{ bin_vulkan }}

# Build and install CPU `mantle` to ~/.local/bin
[group('build')]
install: build
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @just install-completions
    @echo "installed $HOME/.local/bin/mantle"

# Build and install CUDA `mantle` to ~/.local/bin
[group('build')]
install-cuda:
    cargo build --release -p mantle-app --features cuda
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @just install-completions
    @echo "installed $HOME/.local/bin/mantle (cuda)"

# Build and install Metal `mantle` to ~/.local/bin
[group('build')]
install-metal:
    cargo build --release -p mantle-app --features metal
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @just install-completions
    @echo "installed $HOME/.local/bin/mantle (metal)"

# Build and install Vulkan `mantle` to ~/.local/bin
[group('build')]
install-vulkan:
    cargo build --release -p mantle-app --features vulkan
    install -Dm755 target/release/mantle "$HOME/.local/bin/mantle"
    @just install-completions
    @echo "installed $HOME/.local/bin/mantle (vulkan)"

# Install shell completions for the current $SHELL
[private]
install-completions:
    #!/usr/bin/env bash
    set -euo pipefail
    shell_name="$(basename "${SHELL:-}")"
    case "$shell_name" in
        bash)
            dir="${XDG_DATA_HOME:-$HOME/.local/share}/bash-completion/completions"
            dest="$dir/mantle"
            ;;
        zsh)
            dir="${ZDOTDIR:-$HOME}/.zfunc"
            dest="$dir/_mantle"
            ;;
        fish)
            dir="${XDG_CONFIG_HOME:-$HOME/.config}/fish/completions"
            dest="$dir/mantle.fish"
            ;;
        elvish)
            dir="${XDG_CONFIG_HOME:-$HOME/.config}/elvish/lib"
            dest="$dir/mantle.elv"
            ;;
        pwsh|powershell)
            shell_name="powershell"
            dir="${XDG_CONFIG_HOME:-$HOME/.config}/powershell/completions"
            dest="$dir/_mantle.ps1"
            ;;
        *)
            echo "skipping completions: unsupported or unset SHELL='${SHELL:-}'"
            exit 0
            ;;
    esac
    install -d "$dir"
    target/release/mantle completions "$shell_name" > "$dest"
    echo "installed $shell_name completions to $dest"

# Run the merge gate (fmt, clippy, layering/dupes, default tests)
[group('check')]
check: lint check-layering check-dupes test

# Fast loop: fmt, clippy, and test only crates changed since main
[group('check')]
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
        cargo clippy --all-targets --no-deps --manifest-path "$dir/Cargo.toml" -- -D warnings
        cargo test --manifest-path "$dir/Cargo.toml"
    done

# Format the workspace, CUDA crate, Metal crate, and Vulkan crate
[group('check')]
fmt:
    cargo fmt --all
    cargo fmt --manifest-path cuda/Cargo.toml
    cargo fmt --manifest-path metal/Cargo.toml
    cargo fmt --manifest-path vulkan/Cargo.toml

# Default test tier (workspace)
[group('check')]
test *args:
    cargo test {{ args }}

# Slow model-loading tests (needs /work/models)
[group('check')]
test-full *args:
    cargo test --release -p mantle-engine --features full-parity {{ args }}

# CUDA crate clippy (fail fast) and GPU tests (needs a GPU; .cu kernels always compile -O3)
[group('gpu')]
check-cuda:
    cargo clippy --all-targets --manifest-path cuda/Cargo.toml -- -D warnings
    cargo test --manifest-path cuda/Cargo.toml

# CUDA kernel tests (needs a GPU)
[group('gpu')]
test-cuda *args:
    cargo test --manifest-path cuda/Cargo.toml {{ args }}

# CUDA device tests against the model corpus (needs a GPU and /work/models)
[group('gpu')]
test-cuda-full *args:
    cargo test -j 4 --release --manifest-path cuda/Cargo.toml --features full-parity {{ args }}

# Clippy and tests for the out-of-workspace Vulkan crate
[group('gpu')]
check-vulkan:
    cargo clippy --release --manifest-path vulkan/Cargo.toml --all-targets -- -D warnings
    cargo test --release --manifest-path vulkan/Cargo.toml -- --test-threads=1

# Build for Android aarch64 using the Android NDK
[group('android')]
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
[group('android')]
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

# Run aarch64 unit tests under qemu-user (-cpu max)
[group('android')]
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

# Tag HEAD with v<commit-count> and atomically push the branch and tag to origin
[group('release')]
release:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "$(git status --porcelain)" ]; then
        echo "working tree is dirty; commit or stash changes before releasing" >&2
        exit 1
    fi
    if [ "$(git rev-parse --is-shallow-repository)" = "true" ]; then
        echo "cannot release from a shallow clone; fetch full history first" >&2
        exit 1
    fi
    branch="$(git symbolic-ref --quiet --short HEAD || true)"
    if [ -z "$branch" ]; then
        echo "HEAD is detached; check out a branch before releasing" >&2
        exit 1
    fi
    count="$(git rev-list --count HEAD)"
    tag="v${count}"
    head_sha="$(git rev-parse HEAD)"
    if git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
        tag_sha="$(git rev-parse -q --verify "refs/tags/${tag}^{commit}")"
        if [ "$tag_sha" != "$head_sha" ]; then
            echo "tag ${tag} already exists on ${tag_sha:0:7}, not HEAD (${head_sha:0:7})" >&2
            exit 1
        fi
        echo "reusing tag ${tag} on ${head_sha:0:7}"
    else
        git tag -a "$tag" -m "Mantle $tag"
        echo "created tag ${tag} on ${head_sha:0:7}"
    fi
    git push --atomic origin "$branch" "$tag"

# --- Internal steps composed by `check` (still callable directly by name) ---

# Format check on workspace + CUDA + Metal + Vulkan crates; clippy on workspace (dev profile, shared with `test`)
[private]
lint:
    cargo fmt --all --check
    cargo fmt --manifest-path cuda/Cargo.toml --check
    cargo fmt --manifest-path metal/Cargo.toml --check
    cargo fmt --manifest-path vulkan/Cargo.toml --check
    cargo clippy --all-targets -- -D warnings

[private]
check-layering:
    {{ python }} scripts/check_layering.py

[private]
check-dupes:
    {{ python }} scripts/dupcheck.py --self-test
    {{ python }} scripts/dupcheck.py

[private]
check-arch:
    {{ python }} scripts/check_arch_matrix.py

[private]
check-cards:
    {{ python }} scripts/model_cards.py check
