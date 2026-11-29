set dotenv-load
set shell := ["bash", "-euo", "pipefail", "-c"]

export GOEXPERIMENT := "simd"

models_dir := env("MODELS_DIR", "/work/models")
mcf_dir := env("MCF_DIR", models_dir / "mcf")
raw_dir := env("RAW_MODELS_DIR", models_dir / "raw")

export MANTLE_MODELS_DIR := mcf_dir
export MANTLE_PACK_OUT_DIR := mcf_dir

pkg := "github.com/samcharles93/mantle/internal/version"
cuda_home := env("CUDA_HOME", `command -v nvcc >/dev/null && dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")" || true`)
cuda_lib := cuda_home / "lib64"

default: build

# Build bin/mantle (CPU/SIMD backend)
build:
    go build -ldflags="-w -s" -trimpath -o bin/mantle ./cmd/mantle

# Build bin/mantle with version, commit and build time stamped in
release version="dev":
    go build -trimpath -o bin/mantle \
        -ldflags="-w -s -X '{{ pkg }}.Version={{ version }}' -X '{{ pkg }}.Commit=$(git rev-parse HEAD)' -X '{{ pkg }}.BuildTime=$(date -u +%Y%m%dT%H%M%SZ)'" \
        ./cmd/mantle

# Build the CUDA kernel library
cuda-kernels: _cuda-check
    bash scripts/build_cuda.sh

# Build bin/mantle with the CUDA backend
build-cuda: cuda-kernels
    CGO_LDFLAGS="-L{{ cuda_lib }}" LD_LIBRARY_PATH="{{ cuda_lib }}:${LD_LIBRARY_PATH:-}" \
        go build -tags cuda -ldflags="-w -s" -trimpath -o bin/mantle ./cmd/mantle

_cuda-check:
    @[ -f "{{ cuda_lib }}/libcudart.so" ] && [ -f "{{ cuda_lib }}/libcublas.so" ] \
        || { echo "CUDA libraries not found under '{{ cuda_lib }}'. Set CUDA_HOME or put nvcc on PATH." >&2; exit 1; }

# Build bin/logdiff
logdiff:
    go build -ldflags="-w -s" -trimpath -o bin/logdiff ./cmd/logdiff

# Format Go code with gofumpt
fmt:
    gofumpt -w cmd internal pkg

# Fail if any Go file is not gofumpt-clean
fmt-check:
    test -z "$(gofumpt -l cmd internal pkg | tee /dev/stderr)"

# Run golangci-lint against the simd toolchain
lint:
    GOROOT="$(go env GOROOT)" PATH="$(go env GOROOT)/bin:$PATH" golangci-lint run

# Vet both the default and CUDA builds
vet:
    go vet ./...
    go vet -tags cuda ./...

# Report unreachable functions in the default and CUDA builds
deadcode:
    deadcode ./cmd/...
    deadcode -tags cuda ./cmd/...

# Run Go tests (pass packages to narrow, e.g. `just test ./pkg/mcf`)
test *pkgs="./...":
    go test {{ pkgs }}

# Parity gate: simd and cmd tests, rebuild bin/mantle
parity: && build
    go test ./internal/backend/simd ./cmd/mantle

# Run SIMD vs scalar benchmarks
bench-simd:
    go test -bench='(SIMD|Scalar)$' -benchtime=3s ./internal/backend/simd/

# fmt-check, lint, vet and tests
check: fmt-check lint vet test

# Pack a raw model directory into MCF
pack model:
    @[ -d "{{ raw_dir }}/{{ model }}" ] || { echo "{{ raw_dir }}/{{ model }} does not exist" >&2; exit 1; }
    bin/mantle pack -in "{{ raw_dir }}/{{ model }}" -out "{{ mcf_dir }}/{{ model }}.mcf" --dedup --cast keep

# Quantize an MCF model
quantize model method="k4":
    bin/mantle quantize -in "{{ mcf_dir }}/{{ model }}.mcf" -out "{{ mcf_dir }}/{{ model }}.{{ method }}.mcf" --method {{ method }}

# Run a test prompt (suffix selects a variant, e.g. `.k4`)
run model suffix="" backend="auto":
    bin/mantle run --backend "{{ backend }}" -m "{{ mcf_dir }}/{{ model }}{{ suffix }}.mcf" \
        --steps 128 --show-config --show-tokens \
        --system "You are a helpful assistant." --prompt "In 100 words, tell me about you."

# Interactive chat
chat backend="auto":
    bin/mantle run --backend "{{ backend }}" --system "You are a helpful AI assistant."

# Inspect an MCF file
inspect file:
    bin/mantle inspect -m "{{ file }}"

# Build the Rust binary (rust/target/release/mantle)
rs-build:
    cargo build --release --manifest-path rust/Cargo.toml -p mantle-app

# Run Rust tests
rs-test *args:
    cargo test --manifest-path rust/Cargo.toml --workspace {{ args }}

# Rust fmt check and clippy
rs-check:
    cargo fmt --manifest-path rust/Cargo.toml --all -- --check
    cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
