#!/usr/bin/env bash
set -euo pipefail

rust=$(cd "$(dirname "$0")/.." && pwd)
ref=${MANTLE_GO_REF:-$rust/../../mantle-go}
models=${MANTLE_MCF_DIR:-/work/models/mcf}
cd "$ref"
if [[ $(git rev-parse HEAD) != 599c2501255eb476c2214134d5e321e286f9af34 ]] || ! git diff --quiet HEAD --; then
    echo 'The Go oracle must be a clean checkout of 599c250.' >&2
    exit 1
fi

name=${1:?Usage: run.sh <oracle name> [generator options]}
shift
args=()
case "$name" in
    attn) out=$rust/ops/fixtures/attn ;;
    gemm) out=$rust/kernels/fixtures/gemm ;;
    ops|tokenizer) out=$rust/$name/fixtures ;;
    forward|lfm) out=$rust/engine/fixtures/$name; args=(-models "$models") ;;
    graph|model) out=$rust/$name/fixtures; args=(-models "$models") ;;
    tpl) out=$rust/tplparser/fixtures; args=(-models "$models") ;;
    loader) out=$rust/fixtures/loader; args=(-models "$models") ;;
    generate|kv) out=$rust/engine/fixtures ;;
    reasoning|sampler) out=$rust/decoding/fixtures ;;
    mcf) out=$rust/fixtures ;;
    mcf-golden) out=$rust/mcf/fixtures ;;
    *) printf 'Unknown oracle: %s\n' "$name" >&2; exit 2 ;;
esac

# Go's internal-package imports require the generator to live in the reference tree.
scratch=$(mktemp -d .mantle-oracle.XXXXXX)
trap 'rm -f -- "$scratch/main.go"; rmdir -- "$scratch"' EXIT
cp "$rust/oracle/$name/main.go" "$scratch/main.go"
GOEXPERIMENT=simd go run -mod=readonly "./$scratch/main.go" -out "$out" "${args[@]}" "$@"
