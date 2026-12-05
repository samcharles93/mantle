#!/usr/bin/env bash
# Pack a checkpoint and prove the container kept what matters.
#
# Usage: pack_and_check.sh <hf-dir> <out.mcf> [expectation ...]
#   pack_and_check.sh /work/models/hf_repos/LFM2.5-8B-A1B /work/models/mcf/LFM2.5-8B-A1B.mcf \
#       expert_bias:f32:22
#
# An expectation is <tensor-name-substring>:<dtype>[:<count>]. The count is the number
# of tensors whose name contains the substring, which is how a per-layer buffer is
# checked for completeness: 22 expert biases for a 24-layer model with 2 dense layers.
#
# Dtypes come from `mantle inspect --tensors`, so the check is on the packed container,
# not on the source safetensors: f32 control buffers among bf16 weights staying f32 is
# the thing that silently goes wrong.
set -euo pipefail

[ $# -ge 2 ] || { echo "usage: $0 <hf-dir> <out.mcf> [<substring>:<dtype>[:<count>] ...]" >&2; exit 2; }

input="$1"; output="$2"; shift 2
root="$(git rev-parse --show-toplevel)"
bin="$root/target/release/mantle"

if [ ! -x "$bin" ]; then
    echo "building $bin"
    ( cd "$root" && cargo build --release -p mantle-app )
fi

echo "== packing $input"
"$bin" pack --input "$input" --output "$output"

echo
echo "== container"
"$bin" inspect "$output" | sed -n '/--- Parameters ---/,/^$/p;/Tensor Summary/,$p'

status=0
for expectation in "$@"; do
    IFS=':' read -r needle dtype count <<< "$expectation"
    listing="$("$bin" inspect "$output" --tensors --tensors-limit 0 --tensor-filter "$needle")"
    found="$(grep -c "dtype=$dtype" <<< "$listing" || true)"
    total="$(grep -c "dtype=" <<< "$listing" || true)"
    line="  $needle as $dtype: $found of $total"
    if [ -n "${count:-}" ]; then
        line="$line (want $count)"
    fi
    if [ "$found" = "0" ]; then
        echo "$line  FAIL missing"
        status=1
        continue
    fi
    if [ -n "${count:-}" ] && [ "$found" != "$count" ]; then
        echo "$line  FAIL count"
        status=1
        continue
    fi
    echo "$line  ok"
done

[ "$status" = 0 ] || { echo; echo "packed container failed a check"; exit 1; }
echo
echo "ok: $(du -h "$output" | cut -f1) at $output"
