#!/usr/bin/env bash
# Live locations of every switch site an architecture integration touches.
#
# Usage: integration_map.sh
#
# Line numbers drift; the anchors do not. Run this instead of trusting a number in
# a document, then read the function you are about to change.
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"

find_anchor() {
    local file="$1" pattern="$2"
    if [ ! -f "$file" ]; then
        printf '  %-46s MISSING FILE\n' "$pattern"
        return
    fi
    local hits
    hits="$(grep -n -F -- "$pattern" "$file" | head -2 || true)"
    if [ -z "$hits" ]; then
        printf '  %-46s MISSING (renamed?)\n' "$pattern"
        return
    fi
    while IFS= read -r line; do
        printf '  %s\n' "$line"
    done <<< "$hits"
}

echo "spec table"
find_anchor model/src/modelspec.rs "pub struct ArchNames"
find_anchor model/src/modelspec.rs "pub struct ArchSpec"
find_anchor model/src/modelspec.rs "fn n2("
find_anchor model/src/modelspec.rs "pub fn prefix_arch_names"
find_anchor model/src/modelspec.rs "pub fn inkling2_spec"

echo
echo "config and detection"
find_anchor model/src/arch.rs "pub struct HFConfig"
find_anchor model/src/arch.rs "fn normalize_config_aliases"
find_anchor model/src/arch.rs "fn merge_text_config_missing"
find_anchor model/src/arch.rs "pub fn detect_arch"
find_anchor model/src/arch.rs "pub fn has_moe"
find_anchor model/src/inventory.rs "pub trait TensorInventory"

echo
echo "loader"
find_anchor engine/src/loader.rs "fn ensure_supported_arch"
find_anchor engine/src/loader.rs "fn load_layer("
find_anchor engine/src/loader.rs "fn load_moe_layer("
find_anchor engine/src/loader.rs "fn has_dense_ffn"
find_anchor engine/src/loader.rs "let num_dense_layers"
find_anchor engine/src/loader.rs "fn build_layer_load_configs"

echo
echo "runtime shapes"
find_anchor engine/src/runtime.rs "pub enum Weight"
find_anchor engine/src/runtime.rs "pub enum MoEExperts"
find_anchor engine/src/runtime.rs "pub struct MoELayer"
find_anchor engine/src/runtime.rs "pub struct Layer {"
find_anchor engine/src/runtime.rs "pub trait TraceSink"

echo
echo "forward"
find_anchor engine/src/forward.rs "fn decoder_layer"
find_anchor engine/src/forward.rs "pub fn moe_block("
find_anchor engine/src/forward.rs "pub(crate) fn moe_block_seq"
find_anchor engine/src/forward.rs "fn ffn_project("
find_anchor engine/src/forward.rs "fn validate("

echo
echo "prefill, app, cuda"
find_anchor engine/src/prefill.rs "fn ineligible_reason"
find_anchor app/src/pack.rs "pub fn pack("
find_anchor app/src/template/render.rs "fn render_by_arch_default"
find_anchor app/src/template/resolve.rs "fn infer_chat_template"
find_anchor cuda/src/device.rs "layer.moe.is_some()"
find_anchor cuda/src/moe.rs "pub fn routed_ffn"

echo
echo "gates"
find_anchor testkit/src/lib.rs "pub fn model_dir"
find_anchor justfile "check:"
find_anchor justfile "test-full"
