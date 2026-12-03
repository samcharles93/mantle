#!/usr/bin/env bash
# Leave-one-out sensitivity for quantisation allocation (QUANT-PLAN Q4b).
#
# The allocation `mantle allocate` solves is only as good as its cost column. A
# per-tensor reconstruction error is not that column: measured on Qwen3-0.6B it
# cut summed local error 93% while making end-to-end KL six times worse
# (QUANT-PLAN, "Measured: a per-tensor local objective does not allocate well").
# This script measures the column that does carry downstream sensitivity: how
# much KL one tensor costs on its own, against the untouched source.
#
# Method. For each tensor and each candidate method, build a container whose
# assignment is `default: keep` with just that tensor quantised, score it with
# `mantle compare` against the source, and keep the mean KL. Then hand the KL
# values to `mantle allocate` as the cost column, which solves the knapsack, and
# compare the result against a uniform container at the same payload bytes.
#
# Cost. One quantize (under a second) plus one compare (2 to 10 s) per tensor per
# method on 0.6B. Two methods over 198 tensors is roughly an hour.
#
# Usage:
#   scripts/leave_one_out_allocation.sh score   # per-tensor containers and KL
#   scripts/leave_one_out_allocation.sh table   # KL plus byte costs as JSON
#   scripts/leave_one_out_allocation.sh alloc   # knapsack, build, compare
#   scripts/leave_one_out_allocation.sh all     # all three, in order
#
# Environment (defaults target the small Qwen3 bring-up container):
#   MANTLE_LOO_MODEL    source container      (/work/models/mcf/Qwen3-0.6B.mcf)
#   MANTLE_LOO_TEXT     held-out text file    (/work/loo/heldout.txt)
#   MANTLE_LOO_DIR      scratch directory     (<repo>/scratchpad/loo)
#   MANTLE_LOO_METHODS  candidate methods     ("k3 k4")
#   MANTLE_LOO_BATCH    candidates per compare run (20)
#   MANTLE_LOO_TOKENS   evaluation positions  (256)
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BIN=${MANTLE_BIN:-$here/rust/target/release/mantle}
MODEL=${MANTLE_LOO_MODEL:-/work/models/mcf/Qwen3-0.6B.mcf}
TEXT=${MANTLE_LOO_TEXT:-/work/loo/heldout.txt}
# Scratch stays inside the checkout, under the gitignored scratchpad/, so a run
# never drops container copies or result files into a shared directory.
DIR=${MANTLE_LOO_DIR:-$here/scratchpad/loo}
METHODS=${MANTLE_LOO_METHODS:-"k3 k4"}
BATCH=${MANTLE_LOO_BATCH:-20}
TOKENS=${MANTLE_LOO_TOKENS:-256}

CAND=$DIR/cand
CACHE=$DIR/cache
mkdir -p "$CAND" "$CACHE"

die() { echo "leave_one_out: $*" >&2; exit 1; }

[ -x "$BIN" ] || die "no binary at $BIN (build with: cargo build --release -p mantle-app)"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$TEXT" ] || die "no text file at $TEXT (point MANTLE_LOO_TEXT at held-out prose)"

# The evaluation positions and the text are fixed for the whole run: every
# candidate must be scored on the same positions, and the reference cache key is
# derived from the reference path, the text and the token count.
COMPARE=(compare --ref "$MODEL" --text-file "$TEXT" --max-tokens "$TOKENS" --ref-cache "$CACHE")

# 2-D float tensors are the only ones `quantize` can act on; everything else is
# copied through whatever the assignment says.
list_tensors() {
  "$BIN" inspect -m "$MODEL" --tensors --tensors-limit 0 2>/dev/null |
    awk '/dtype=(f32|bf16|f16)/ && /shape=\[[0-9]+ [0-9]+\]/ {print $1}'
}

score() {
  local methods method batch models name out rows=0
  read -r -a methods <<<"$METHODS"
  [ -f "$DIR/tensors.txt" ] || list_tensors > "$DIR/tensors.txt"
  local total
  total=$(wc -l < "$DIR/tensors.txt")
  [ "$total" -gt 0 ] || die "no 2-D float tensors in $MODEL"

  : > "$DIR/loo.jsonl"
  # `split` writes files and prints nothing, so the batches are the files it
  # leaves behind, not its output.
  shopt -s nullglob
  for method in "${methods[@]}"; do
    echo "leave_one_out: scoring $total tensors at $method" >&2
    rm -f "$DIR"/batch.*
    split -l "$BATCH" "$DIR/tensors.txt" "$DIR/batch."
    for batch in "$DIR"/batch.*; do
      models=()
      while IFS= read -r name; do
        [ -z "$name" ] && continue
        printf '{"default":"keep","tensors":{"%s":"%s"}}' "$name" "$method" > "$CAND/a.json"
        out=$CAND/$name.$method.mcf
        # One quantize per tensor: `keep` makes every other tensor a byte copy,
        # so the container differs from the source in exactly one tensor.
        "$BIN" quantize --input "$MODEL" --assignments "$CAND/a.json" --output "$out" >/dev/null 2>&1 ||
          die "quantize failed for $name at $method"
        models+=(-m "$out")
      done < "$batch"
      if [ "${#models[@]}" -gt 0 ]; then
        # One compare run per batch, so the reference is scored once and the
        # cache is reused for every candidate in it.
        "$BIN" "${COMPARE[@]}" "${models[@]}" --jsonl >> "$DIR/loo.jsonl" ||
          die "compare failed for batch $(basename "$batch") at $method"
        rows=$(wc -l < "$DIR/loo.jsonl")
        echo "leave_one_out: $rows rows scored" >&2
      fi
      rm -f "$CAND"/*.mcf
    done
  done
  shopt -u nullglob
  rm -f "$DIR"/batch.*
  [ "$rows" -gt 0 ] || die "no candidate was scored"
}

table() {
  [ -s "$DIR/loo.jsonl" ] || die "no measurements in $DIR/loo.jsonl, run 'score' first"
  # Container names encode <tensor>.<method>: the method is the last dot field.
  "$BIN" inspect -m "$MODEL" --tensors --tensors-limit 0 2>/dev/null > "$DIR/inspect.txt"
  python3 - "$DIR" "$METHODS" <<'PY'
import json, os, sys

directory, methods = sys.argv[1], sys.argv[2].split()

# Untouched source bytes per tensor, from the container's own index: the `keep`
# option needs a real byte cost, and inspect reports shape and dtype exactly.
elem = {"f32": 4, "f16": 2, "bf16": 2}
source_bytes, cols_of = {}, {}
for line in open(os.path.join(directory, "inspect.txt")):
    parts = line.split()
    if len(parts) < 4 or "dtype=" not in line or "shape=[" not in line:
        continue
    name, dtype = parts[0], parts[1].split("=", 1)[1]
    shape = line.split("shape=[", 1)[1].split("]", 1)[0].split()
    if dtype not in elem or len(shape) != 2:
        continue
    rows, cols = int(shape[0]), int(shape[1])
    source_bytes[name] = rows * cols * elem[dtype]

kl = {}
for line in open(os.path.join(directory, "loo.jsonl")):
    if not line.strip():
        continue
    row = json.loads(line)
    stem = os.path.basename(row["model"])[: -len(".mcf")]
    name, _, method = stem.rpartition(".")
    if name in source_bytes:
        kl[(name, method)] = row["mean_kl"]

tensors, missing = [], 0
for name, keep_bytes in source_bytes.items():
    candidates = {"keep": {"bytes": keep_bytes, "abs_mse": 0.0}}
    for method in methods:
        if (name, method) in kl:
            candidates[method] = {"abs_mse": kl[(name, method)]}
    measured = [m for m in methods if m in candidates]
    if not measured:
        missing += 1
        continue
    # Byte costs come from the probe, which measures them without a forward.
    tensors.append({"name": name, "bytes": keep_bytes, "candidates": candidates, "measured": measured})

json.dump({"methods": ["keep"] + methods, "tensors": tensors},
          open(os.path.join(directory, "loo_kl.json"), "w"), indent=1)
print(f"{len(tensors)} tensors with KL measurements, {missing} without")
PY

  # Byte costs for the quantised options, measured by probe (no forward needed).
  "$BIN" probe -m "$MODEL" --text-file "$TEXT" --methods "$(echo "$METHODS" | tr ' ' ',')" \
    --rows 1 --tokens 4 --out "$DIR/bytes.json" >/dev/null 2>&1 ||
    die "probe failed; byte costs are needed for the knapsack"

  python3 - "$DIR" "$METHODS" <<'PY'
import json, os, sys

directory, methods = sys.argv[1], sys.argv[2].split()
kl = json.load(open(os.path.join(directory, "loo_kl.json")))
probe = {t["name"]: t for t in json.load(open(os.path.join(directory, "bytes.json")))["tensors"]}

out = {"methods": ["keep"] + methods, "tensors": []}
for tensor in kl["tensors"]:
    name = tensor["name"]
    candidates = {"keep": {"bytes": tensor["bytes"], "abs_mse": 0.0}}
    for method in tensor["measured"]:
        candidates[method] = {
            "bytes": probe[name]["candidates"][method]["bytes"],
            "abs_mse": tensor["candidates"][method]["abs_mse"],
        }
    out["tensors"].append({"name": name, "rows": probe[name]["rows"],
                           "cols": probe[name]["cols"], "candidates": candidates})

path = os.path.join(directory, "loo_table.json")
json.dump(out, open(path, "w"), indent=1)
print(f"wrote {path}: {len(out['tensors'])} tensors, methods {out['methods']}")
PY
}

alloc() {
  [ -f "$DIR/loo_table.json" ] || die "no cost table, run 'table' first"
  read -r -a methods <<<"$METHODS"
  local budget allow
  # The gate is equal bytes against the most expensive uniform method measured.
  budget=$(python3 -c "
import json, sys
table = json.load(open('$DIR/loo_table.json'))
method = sorted('${methods[*]}'.split())[-1]
print(sum(t['candidates'][method]['bytes'] for t in table['tensors']))")
  allow="keep,$(echo "${methods[*]}" | tr ' ' ',')"
  echo "leave_one_out: budget $budget bytes, allow $allow" >&2

  "$BIN" allocate --probe "$DIR/loo_table.json" --budget-bytes "$budget" \
    --allow "$allow" --out "$DIR/assign_loo.json"

  for method in "${methods[@]}"; do
    "$BIN" quantize --input "$MODEL" --method "$method" --output "$DIR/uniform_$method.mcf" >/dev/null 2>&1
  done
  "$BIN" quantize --input "$MODEL" --assignments "$DIR/assign_loo.json" \
    --output "$DIR/alloc_loo.mcf" >/dev/null 2>&1

  # Equal bytes, so the comparison is about where the bits went.
  local args=()
  for method in "${methods[@]}"; do args+=(-m "$DIR/uniform_$method.mcf"); done
  args+=(-m "$DIR/alloc_loo.mcf")
  "$BIN" "${COMPARE[@]}" "${args[@]}" --jsonl | tee "$DIR/alloc_result.jsonl"
  rm -f "$DIR"/uniform_*.mcf "$DIR/alloc_loo.mcf"
}

case "${1:-}" in
  score) score ;;
  table) table ;;
  alloc) alloc ;;
  all) score && table && alloc ;;
  *) echo "usage: $0 score|table|alloc|all" >&2; exit 2 ;;
esac
