# Integration points

Every place a new architecture reaches. Function names are stable, line numbers are
not: `scripts/integration_map.sh` prints the live locations.

| file | function / item | what belongs here |
| --- | --- | --- |
| `model/src/modelspec.rs` | `ArchNames`, `ArchSpec` | the field a new tensor or behaviour needs, with a doc comment saying which architecture uses it |
| | `n`, `nl`, `nl2`, `n2`, `ng`, `outputs`, `standard_outputs`, `empty_list` | name-function constructors; `n2` is `(layer, expert)`, `ng` is `(layer, gate name)` |
| | `<arch>_spec()` | the naming table and behaviour flags, composed from the nearest sibling |
| | `prefix_arch_names` | any new `NameFn`/`ExpertFn` field, or nested-prefix archs lose it |
| `model/src/arch.rs` | `HFConfig` | the config fields, `null_or`, and a `default = "..."` where HF's default is not `false`/`0` |
| | `merge_text_config_missing` | a `fill_*!` line for every field a nested `text_config` can carry |
| | `normalize_config_aliases` | `json_alias` for every second name the checkpoint uses |
| | `detect_arch` | the MoE allowlist, then one ordered dispatch arm |
| | `has_moe` | extend only if the model names its routing somewhere new |
| `model/src/inventory.rs` | `TensorInventory` | optional: complete-set validation for an architecture whose tensor set is closed |
| `engine/src/loader.rs` | `ensure_supported_arch` | the allowlist that decides whether the arch can run at all |
| | `load_layer` | per-layer decisions: `is_moe_layer` before the early returns, dense FFN optional, mixing block choice |
| | `load_moe_layer` | router shape, expert bias, shared expert, expert layout, activation, route scale |
| | `has_dense_ffn` | tensor-presence probe used only for routed layers |
| | `build_layer_load_configs`, `resolve_layer_configs` | head counts, windows, rope per layer |
| | `validate_spec_inventory` | inventory checks, expert companion rejection |
| `engine/src/runtime.rs` | `Layer` | the per-layer struct; add a field only when the block needs data the existing fields cannot express |
| | `MoELayer`, `MoEExperts`, `MoEShared`, `MoEActivation`, `StackedExperts`, `Weight`, `LoadedVec`, `ShortConvLayer` | the shared block shapes |
| `engine/src/forward/mod.rs` | `decoder_layer` | norm, mixing, residual, `moe` or `ffn` |
| | `moe`, `moe_block`, `moe_block_seq`, `moe_scratch_widths`, `MoeScratch` | the routed block, token and grouped paths |
| | `ffn`, `ffn_project`, `activated`, `activate_slots` | dense and per-slot activations |
| | `validate` | shape and presence rules; a layer needs a dense FFN, a routed block, or both |
| `engine/src/prefill.rs` | `ineligible_reason`, `can_batch` | whether the batched path can express the block; refusals fall back to per-token prefill |
| `app/src/pack.rs` | `pack`, `PackOptions` | no architecture gate; expert and quant import paths live here |
| `app/src/template/render.rs` | `render_by_arch_default` | the hand-written fallback renderer |
| `app/src/template/resolve.rs` | `infer_chat_template` | the default template when the container has none |
| `app/src/template/mod.rs` | module doc | the renderer table |
| `cuda/src/device.rs` | layer support loop | refuses `moe`, `mamba`, `gemma4_moe`, block residuals and more |
| `cuda/src/moe.rs` | `routed_ffn` | the device routed block, native-expert layouts only |
| `engine/tests/`, `oracle/<arch>/` | | the gates |

## `modelspec.rs`

`ArchNames` is a flat table of optional name functions plus a few plain strings
(`embedding`, `embedding_norm`, `output_norm`, `per_layer_embedding`, …). A field is
`Option<NameFn>` when the tensor is per layer, `Option<ExpertFn>` when it is per
layer and per expert, `Option<NameListFn>` when the loader should try candidates in
order (norm names spelled differently across releases), and `Option<GateNameFn>` for
a tensor whose name depends on a sub-gate name.

Compose, do not copy:

```rust
pub fn lfm2_moe_spec() -> ArchSpec {
    let mut spec = lfm2_spec();
    spec.name = "lfm2_moe".to_string();
    spec.moe_router_score = RouterScoreKind::ExactSigmoid;
    spec.moe_router_norm_eps = 1e-6;
    spec.names.moe_router = n("model.layers.%d.feed_forward.gate.weight");
    spec.names.moe_expert_bias = n("model.layers.%d.feed_forward.expert_bias");
    spec.names.moe_expert_gate = n2("model.layers.%d.feed_forward.experts.%d.w1.weight");
    spec.names.moe_expert_up = n2("model.layers.%d.feed_forward.experts.%d.w3.weight");
    spec.names.moe_expert_down = n2("model.layers.%d.feed_forward.experts.%d.w2.weight");
    spec
}
```

`ArchSpec` defaults are meaningful: `MoEExpertLayout::Separate`,
`MoEActivationKind::Silu`, `RouterScoreKind::FastSigmoid`, `moe_router_norm_eps: 0.0`.
Say what stays at its default in a comment when the default is a claim about the
reference, and assert it in a test; the tiny fixture will not catch a wrong default
that happens to match the numbers.

`inkling2_spec()` lists every `ArchSpec` field instead of spreading the default, so a
new field breaks it. That is deliberate: it forces you to decide the value.

## `arch.rs`

`HFConfig` fields carry `#[serde(default, deserialize_with = "null_or")]`, which
turns JSON `null` into the zero value the way Go's `encoding/json` does. Add
`default = "..."` when the HF class default is not the zero value, and remember that
`null_or` wins for an explicit `null`.

`detect_arch` runs the MoE rejection first:

```rust
if has_moe(cfg)
    && !has_arch("afmoe")
    && !has_arch("gemma4")
    && !has_arch("inkling2_loop")
    && !has_arch("lfm2_moe")
    && !has_arch("lfm2moe")
{
    return Err(ModelError::MoeUnsupported);
}
```

Then the arms, in substring-prone order. `has_arch` matches `model_type` or any entry
of `architectures`, case-insensitively, as a substring, so:

- `lfm3_omni` before `lfm3`, `lfm3_vl` before `lfm3`.
- `lfm2_moe` before `lfm` (it contains `lfm`; it does not contain `lfm3`, so it can
  come after the lfm3 arms).
- Give the arm both spellings the ecosystem uses (`lfm2_moe`, `lfm2moe`) and let the
  HF class name (`Lfm2MoeForCausalLM`) match through `architectures`.

Config aliasing happens in the JSON pass, before deserialisation, on both the top
level and `text_config`:

```rust
json_alias(object, "routed_scaling_factor", "route_scale");
```

`json_alias` returns early when the target key exists, so an explicit canonical value
always wins. Do not use serde's `alias` for this: with both keys present it fails with
`duplicate field`.

## `loader.rs`

`load_layer` is a long function with two early `return Ok(Layer { … })` branches (DeltaNet
and short-conv) plus the final one. Order matters:

1. norms and candidate lists,
2. `is_moe_layer` (`names.moe_router.is_some() && cfg.num_experts > 0 && index >= num_dense_layers`),
3. the architecture-specific refusal (afmoe refuses routed layers entirely),
4. dense FFN, skipped when it is a routed layer with no FFN tensors,
5. **the routed block**, before the mixing-layer branches,
6. the mixing-layer branches, each carrying the block,
7. the attention path and the final `Layer`.

`num_dense_layers` is clamped to the block count once, in `load_opened_model`, and
passed down: `cfg.num_dense_layers.clamp(0, block_count as i64) as usize`.

`load_moe_layer` refuses rather than guesses: a non-positive `num_experts` or
`moe_intermediate_size`, `top_k > num_experts`, a router whose shape disagrees with
`[num_experts, hidden]`, an expert bias whose length disagrees, and `norm_topk_prob:
false` (which the shared router cannot express). A missing expert bias is an error
only when the config asks for one, because an architecture may legitimately route
without a bias.

Presence rules are the load-bearing part of an integration:

- Dense FFN tensors on a routed layer: optional, probed with `has_dense_ffn`.
- Expert bias: required when `use_expert_bias`, else the zeros fallback.
- Everything else the spec names: required. A missing name surfaces as
  `LoadError::MissingTensor` carrying the tensor, which is the fastest diagnostic
  you get. Read it literally: it is a naming bug, not a routing bug.

The validation in `forward.rs::validate` then refuses a layer with a partial dense
FFN, so a container carrying two of `w1/w2/w3` fails loudly rather than running.

## `forward.rs`

`decoder_layer` is already generic:

```
pre-norm -> mamba? -> attention | deltanet | short_conv -> residual
        -> ffn norm -> gemma4 block? -> moe | ffn -> residual -> post-ffn norm
```

`moe_block` implements the shared contract: router matvec, `select_routed_experts`,
then the per-slot expert forward for `MoEExperts::Separate` or the grouped path for
`Interleaved`. `moe_scratch_widths` sizes the buffers from the block itself, so a new
arch needs nothing here unless its block has a new mechanism.

`validate` sizes the scratch from the loaded weights (`max_ffn`, `quant_blocks`,
head dims) and checks the presence rules. A new config-derived width that scratch
sizing needs goes here and in `ModelConfig`.

## `prefill.rs`

`ineligible_reason` refuses the batched path for anything it cannot express in a
non-causal block, including `mixture-of-experts FFN on the batched path`. The
fallback is correct and slower. Report the cost (the worked example: 2.1 to 12 prompt
tok/s against 10.5 decode tok/s with everything warm) instead of leaving the reader to
discover it.

## `cuda/`

`cuda/src/device.rs` admits a routed layer only when `DeviceOptions::host_routed_experts`
is set; the router and experts then stay in host memory and the engine's `moe_block` runs
on the CPU between the device FFN norm and residual, with prefill falling back to the
token path for those layers. `cuda/src/moe.rs` separately has a device routed block for
native expert formats. Either way the CPU forward stays the reference.
