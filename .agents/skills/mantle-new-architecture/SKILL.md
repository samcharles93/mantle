---
name: mantle-new-architecture
description: Integrate a model architecture into Mantle end to end, from reading the HF reference to a gated, packed, greedy-parity-clean model. Use when asked to add support for a model or architecture, to port one to Mantle, when a checkpoint fails to load with MoeUnsupported, a missing tensor, or "dense FFN weights are incomplete", when asked for an oracle fixture, or when a Mantle run has to be compared against transformers output.
---

# Adding an architecture to Mantle

"Integrated" means three things, in this order, and none of them can be skipped:

1. It loads through the shared loader with the checkpoint's own tensor names.
2. It runs through the shared forward, reusing the existing ops and kernels.
3. It is gated: an in-repo oracle fixture for the default tier, a real-checkpoint
   fixture for the full-parity tier, and an ops-level test for every formula a
   fixture provably cannot see.

The worked example is LFM2.5-8B-A1B (`lfm2_moe`), commit `f349f43`. Read
`references/worked-example-lfm2-moe.md` before starting something similar: it has
the full diff, the numbers, and the one bug that cost the most time.

## What does not bend

- **Model-specific code lives in the model's own layer.** Name templates go in a
  `*_spec()` in `model/src/modelspec.rs`; config defaults and detection go in
  `model/src/arch.rs`. Nothing about one model's naming appears in `engine/`.
- **Reusable machinery stays shared.** A routed block is `moe_block`, an FFN is
  `ffn_project`, a norm is `rms_norm`. If the new model needs a mechanism the tree
  lacks, add it to the shared crate (`ops/`, `kernels/`), parameterised, not as a
  private copy in the arch's path. `just check` runs `scripts/dupcheck.py` and will
  find a renamed copy.
- **The runtime decides behaviour, not the container.** A missing tensor or a
  config flag never silently changes the path. Whether a layer is routed comes from
  the config and the spec, never from "the router tensor happens to exist".
- **No format change.** If you think you need one, stop and say so; `model-container-file.md`
  and a version bump are a separate, explicit decision.

## Order of work

### 0. Mine the reference before writing anything

`references/hf-reference-reading.md` has the method. The short version: the HF
model file is the arithmetic, `conversion_mapping.py` is the on-disk naming, and
the HF config class is the defaults. Fill in a table of on-disk tensor names,
arithmetic steps and config defaults before touching Rust, because every surprise
later traces back to one of the three.

### 1. The spec

`model/src/modelspec.rs`. Compose from the nearest sibling (`let mut spec =
lfm2_spec(); spec.name = ...`) and override only what differs. `ArchNames` fields
are `Option<NameFn>`/`Option<ExpertFn>` built by `n`, `nl`, `nl2`, `n2`, `ng`.
`ArchSpec` carries the behaviour flags: `moe_expert_layout`, `moe_activation`,
`moe_router_score`, `moe_router_norm_eps`, `no_rope`, `zero_tail_partial_rope`,
`inventory`.

### 2. Config and detection

`model/src/arch.rs`. Four edits, always the same four:

- `HFConfig` fields, every one `#[serde(default, deserialize_with = "null_or")]`,
  with a `default = "..."` function whenever the HF default is not the Rust default.
- A line in `merge_text_config_missing` (`fill_int!`, `fill_positive_float!`,
  `fill_true!`, `fill_vec!`) for any field a nested `text_config` may carry.
- A JSON alias in `normalize_config_aliases` when the checkpoint uses a second name
  for the field. `json_alias` is idempotent and leaves an explicit canonical key
  alone; serde `alias` is not (it errors on "duplicate field").
- `detect_arch`: the MoE allowlist first (it runs before every dispatch arm), then
  one dispatch arm. `has_arch` is a *substring* test on `model_type` and
  `architectures`, so order the arms longest-first and put the new arm before any
  shorter name it contains.

### 3. The loader

`engine/src/loader.rs`. `ensure_supported_arch` is the allowlist that decides
whether the architecture can run at all.

`load_layer` is where the per-layer decisions live, and it is the place integrations
break. Read `references/integration-points.md` for the full map, but the two hard
rules are:

- Compute `is_moe_layer` before every early return. `load_layer` has branches that
  return a `Layer` directly (DeltaNet, short-conv). A routed block built after them
  is a block that never loads for the recurrent layers, which is most of a
  hybrid model.
- A routed layer's dense FFN is optional (`has_dense_ffn`). The reference replaces
  the FFN, so the checkpoint omits `feed_forward.w1/w2/w3` on those layers.

### 4. The forward path

Normally nothing to write. `decoder_layer` already does norm, mixing, residual,
`moe` or `ffn`, and `moe_block` covers both expert layouts. Look here only when the
new model's block genuinely differs, and then add a shared, parameterised op.

Two things to state out loud when you finish:

- Whether the batched prefill path supports the model. `ineligible_reason` in
  `engine/src/prefill.rs` refuses anything it cannot express (MoE on the batched
  path, gated attention, sliding windows in non-causal blocks). A refusal means
  per-token prefill: measure it and report it, do not let it be a surprise.
- Where the weights live on a GPU. A routed layer is admitted by `cuda/src/device.rs`
  when `DeviceOptions::host_routed_experts` is set: the trunk runs on the device and the
  router plus experts stay mapped in host memory, with the engine's `moe_block` between
  them, and prefill falls back to the token path for those layers. LFM2.5-8B-A1B runs
  that way in 1.33 GiB of device memory with 14.4 GiB of experts in host RAM, 13.8 tok/s
  decode against 9.8 on the CPU. Read `--show-plan` rather than the file size.

### 5. Gates, in three tiers

`references/parity-in-practice.md` has the mechanics and the tolerances. The doctrine:

- **Ops tier.** Every formula a fixture cannot see gets a unit test in the crate
  that owns it. Measured example: on a 6-expert router the fast and exact sigmoid
  agree to f32, and the `sum + 1e-6` normalisation moves weights by 1.4e-6, both
  below a 1e-5 fixture tolerance. Those two are gated by
  `ops/src/routing.rs` tests, not by the model fixture.
- **Tiny tier.** `oracle/<arch>/gen_tiny.py` builds a random tiny checkpoint,
  captures the reference, and packs it with `mantle pack`. The Rust gate feeds the
  production loader and the production token loop. Contents and shape of the
  fixture: `references/oracle-fixtures.md`. Template:
  `assets/tiny_fixture_template.py`, `assets/parity_gate_template.rs`.
- **Real tier.** A committed greedy fixture for the published checkpoint, generated
  by `scripts/hf_greedy_fixture.py`, gated by a `--features full-parity` test that
  skips when the container is absent. Use `scripts/pack_and_check.sh` to pack and
  to prove the control tensors survived (`f32` expert biases among `bf16` weights).

Every gate also shows its own discrimination: remove the mechanism and assert the
gate fails. Numbers from the worked example: zeroing the expert bias moves the
  routed block by 6.5e-3 against a 1e-5 tolerance, so that assert is real; the
  exact-sigmoid choice moves nothing at fixture scale, so it is asserted in ops
  instead. A gate you did not try to break is a gate you do not have.

### 6. Pack, run, look at it

`mantle pack`, `mantle inspect`, `mantle ls`, `mantle show`, then `mantle run` on a
real prompt. Loading and matching logits is not the same as being right: read the
generation. A model that answers "The user asks: ... Straight" and then loops is a
model with a broken chat template or a mis-scaled head, not a model that passes.

### 7. Quantise it (the usual next step)

`references/quantising-an-integrated-model.md` has the flow with the numbers from the
first model it was run on: `probe`, size the options from the probe table, `allocate`
under a budget, **pin the router gates to `keep`**, `quantize`, `verify`, `compare`
against the bf16 container, then `run --show-plan` and read where the weights landed.

A routed model has one trap here that the tooling cannot see: `allocate` treats the
router like any other matrix, and a quantised router selects different experts. Patch
the assignments JSON so every `feed_forward.gate.weight` stays at full precision, and
judge the result by top-1 agreement and KL, never by perplexity (quantisation noise can
lower PPL while raising KL).

## Traps that have bitten

Each is a symptom you will actually see, and the check that settles it.

1. **A routed block loaded after the recurrent branch.** Symptom: `MissingTensor:
   model.layers.N.feed_forward.w1` or `layer N ffn: dense FFN weights are
   incomplete` on the conv layers of a hybrid model. Check: `grep -n "moe: None"
   engine/src/loader.rs`; `load_layer` should have none, every branch carries the
   block.
2. **`has_arch` substring collisions.** `lfm3_omni` contains `lfm3`, `lfm2_moe`
   contains `lfm2`. Symptom: the model loads with the wrong spec and fails on a
   tensor name. Check: a detection test per spelling, including the HF class name
   in `architectures` (see `model/tests/config_edges.rs`).
3. **serde `alias` next to the canonical key.** Symptom: `Json("duplicate field
   route_scale")` on a checkpoint that sets both names. Fix: `json_alias` in the
   JSON pass, which prefers the canonical key.
4. **A serde default that disagrees with the HF config class.** HF's `use_expert_bias`
   and `norm_topk_prob` default to `true`; a `bool` field without `default = "..."`
   defaults to `false`, and then a missing key silently drops behaviour. Check: read
   the HF config class, then write the test that pins it.
5. **`null_or` beats `default = "..."`.** An explicit JSON `null` goes through
   `null_or` and lands on `T::default()`, not on the default function. Fine for
   Go compatibility, but do not rely on the default function for `null`.
6. **Merged vs on-disk naming.** The HF model class holds `experts.gate_up_proj`;
   the checkpoint holds `experts.E.w1/w2/w3`. The spec follows the checkpoint. The
   merge order matters: `w1` is the gate (first half of `gate_up_proj`), `w3` the up
   projection.
7. **Interleaved expert rows.** A stacked `[experts, 2*intermediate, hidden]`
   tensor whose rows are (gate, up) per unit, not (all gates, all ups), is
   `MoEExpertLayout::Interleaved`; getting it wrong is a plausible-looking forward
   with garbage logits. Check: the reference's `chunk(2, dim=-1)` on the *per-expert*
   slice.
8. **`ArchSpec` and `MoELayer` literals that list every field.** Adding a field
   breaks `inkling2_spec()` and every test that builds a `MoELayer` by hand.
   `cargo check` names them all; do not add `..Default::default()` to hide the
   omission.
9. **`prefix_arch_names`.** A new `NameFn` field that the function does not rewrite
   silently keeps its `model.` prefix, so a nested-prefix arch (`model.language_model.`)
   fails to load while the flat one passes.
10. **`route_scale` falls back to 1.0 when unread.** `load_moe_layer` maps
    `cfg.route_scale == 0.0` to `1.0`. A fixture with `routed_scaling_factor: 1.0`
    therefore cannot tell you whether the alias works; use a value like 2.5.
11. **HF `hidden_states[-1]` is post-norm.** Comparing a `mantle trace` dump against
    HF layer by layer, the last entry differs by the norm's whole effect (17.8
    against a scale of 5.4 in the worked example). Exclude the final pair, or you
    will chase a bug that isn't there.
12. **A bf16 reference for a numeric gate.** bf16 output rounding moves the residual
    stream ~0.4% per layer and the model amplifies it ~1.2x per layer; by layer 18
    two correct implementations differ by ~0.5 logit and reorder ranks 2..8. Gate on
    float32 and say so in the fixture.
13. **`tie_word_embeddings`.** The output candidates must include the embedding when
    the checkpoint ties them (`lfm2_moe` does), or the model loads and predicts noise.
14. **Control tensors that are not bf16.** Expert biases are `f32 [experts]` among
    thousands of bf16 tensors. Check they survive packing:
    `mantle inspect <mcf> --tensors --tensors-limit 0 --tensor-filter expert_bias`.
15. **Clippy's `too_many_arguments` on a shared op.** Small parameter additions
    push a router or block signature past seven. Prefer a parameter struct; a bare
    `#[allow]` is acceptable for a block whose arguments are all scalars it already
    owns, and the CUDA crate has precedent.
16. **Assuming a routed model is CPU-only.** It is not: the device path keeps the
    experts in host memory and runs the routed block on the CPU beside a device trunk.
    Check with `mantle run --show-plan`, which names what is on the device.
17. **A quantised router.** `allocate` will happily pick k4 for `feed_forward.gate.weight`
    and the model then routes tokens to different experts. Patch the assignments JSON
    to `"keep"` every router gate before `quantize`.
18. **`probe --rows` samples the start of the corpus only.** Probe keeps the first N
    activations per matrix, so on a chat-templated corpus a dense matrix never sees past
    the system prompt however long the text is. Experts the router never picks are
    covered (off-route rows, listed under `off_route`), the dense matrices are not.
19. **A broken HF environment.** `/work/models/ref-venv` has transformers 5.22.2 and
    torch 2.15 (CPU). Some uv-managed environments here have a `bin/python` symlink
    pointing at a different interpreter than their site-packages; if `import torch`
    fails in one, read the sources out of its `site-packages` and run the code in
    `ref-venv`.

## Definition of done

```sh
just check                      # the gate: fmt, clippy (workspace + cuda), layering, dups, todos, default tests
just test-full                  # the model-corpus tier, including the new real-checkpoint gate
cargo clippy --all-targets --features full-parity --manifest-path cuda/Cargo.toml -- -D warnings
cargo clippy --all-targets --features cuda -p mantle-app -- -D warnings
```

Report the numbers the gates produced on that tree: per-layer diff, top-k logit
diff, greedy token agreement, and the discrimination measurement. "Tests pass" is
not a result.

If the change touches anything about MCF structure, section semantics, alignment or
compatibility, `model-container-file.md` goes in the same commit. Supporting a new
model does not touch any of that.

## Files here

- `references/hf-reference-reading.md`: what to read in transformers, in order, and
  the arithmetic questions to answer before coding.
- `references/integration-points.md`: every switch site in the tree, by file and
  function, with what belongs there.
- `references/oracle-fixtures.md`: the fixture doctrine, what each tier must
  contain, and what a fixture cannot see.
- `references/parity-in-practice.md`: tolerances, the f32 rule, the per-layer diff
  procedure, greedy gates.
- `references/worked-example-lfm2-moe.md`: the LFM2-MoE integration with real
  numbers, including the bug and how it was found.
- `references/quantising-an-integrated-model.md`: the step after this one, probe
  through allocate, router pinning, compare and the capacity plan.
- `scripts/arch_switch_sites.sh`: every mention of an architecture name, to audit
  that no switch site was missed.
- `scripts/integration_map.sh`: the live locations of the switch sites themselves.
- `scripts/hf_dump_reference.py`: per-layer hidden states and logits from HF, for
  comparison with `mantle trace`.
- `scripts/compare_trace.py`: the diff, with the post-norm and amplification
  caveats applied.
- `scripts/hf_greedy_fixture.py`: the committed full-parity fixture.
- `scripts/pack_and_check.sh`: pack, then prove the dtype census and the control
  tensors.
- `assets/tiny_fixture_template.py`, `assets/parity_gate_template.rs`,
  `assets/real_parity_gate_template.rs`, `assets/oracle-readme-template.md`.

The templates mark their placeholders `FILL(`, not the repo's placeholder marker, because
`scripts/check_todos.py` rejects that marker in tracked source and everything under
`.agents/` is tracked and scanned. `scripts/dupcheck.py` also scans every `.rs` in the
tree, so the templates stay skeletons; if one trips the duplicate check it has become a
copy of a real gate.
