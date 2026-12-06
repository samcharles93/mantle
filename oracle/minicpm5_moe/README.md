# MiniCPM5-MoE (MiniCPM5-15B-A2.5B) fixtures

Two fixtures, one per tier:

- `tiny.json` + `tiny-model/tiny.mcf`: the default tier's gate. A random
  4-layer `MiniCPM5MoeConfig` (hidden 64, 6 experts, top-2, one dense layer) run
  in float32 on a 12-token prompt by `gen_tiny.py`. It exercises the gated
  grouped-query attention, the dense FFN below `first_k_dense_replace`, the
  shared expert and the routed block above it, group routing being absent, a
  nonzero `routed_scaling_factor` and a nonzero expert bias.
- `real_greedy.json`: the `full-parity` tier's gate. The published checkpoint's
  greedy continuation for one prompt, the top eight logits and the top-1 margin
  of each step, and the last position's residual after every decoder layer, by
  `real_parity.py`. No checkpoint is committed; the test skips when
  `/work/models/mcf/MiniCPM5-15B-A2.5B.mcf` is absent.

## The tiny fixture

Contents of `tiny.json`:

- `layers[]`: every decoder layer's input and output (the residual stream), for
  every position.
- `ffn[]`: every layer's feed-forward input (already normed) and output, so the
  routed block can be gated on its own from a tensor the layer diff cannot hide.
- `routers[]`: per routed layer, the router logits and the selected experts with
  their weights, as the reference selects them.
- `logits`: full-sequence logits (vocab 64).
- `config`: the values the Rust side is expected to derive, including
  `routed_scaling_factor`, `num_dense_layers` and `attn_output_gate`.

Four numbers in the fixture are deliberately not the published model's, because
each one makes a mechanism an identity that no gate could see:

- `n_shared_experts: 2`, where the checkpoint has 1, so the shared width
  `moe_intermediate_size * n_shared_experts` is a real multiply.
- `routed_scaling_factor: 2.5`, where the checkpoint has 3.66, so a port that
  ignores the field cannot match by accident.
- `rope_parameters.rope_theta: 250000`, far from both the 1e4 fallback and the
  published 5e6, so a hardcoded theta moves the fixture.
- `rms_norm_eps: 1e-5`, not the class default 1e-6.

The prompt starts at token 2, not token 1: token 1 is this config's pad and eos
id, the reference zeroes the embedding row of every special token, and a zero row
makes position 0 a vacuous comparison at every layer.

The learned constants are perturbed after initialisation (see
`perturb_learned_constants`): the reference sets every RMSNorm weight to 1 and
every expert bias to 0, which would hide a dropped norm weight and the bias's
selection-only role. The norm weights become `1 + 0.1 * N(0, 1)` and the bias
`0.5 * N(0, 1)`; nothing else changes.

`tiny-model/` holds the same weights as a loadable checkpoint, written in the
published checkpoint's naming (`self_attn.q_proj.weight` for the fused query and
gate, `mlp.gate.weight`, `mlp.gate.e_score_correction_bias`,
`mlp.shared_experts.*`, `mlp.experts.E.{gate,up,down}_proj.weight`), so the
fixture also gates the loader's spec. The script reloads the directory through
`from_pretrained`, which applies the reference's own `conversion_mapping.py`
(`q_proj` to `q_gate_proj`, each expert's gate and up split out of the stacked
`gate_up_proj`), and refuses to write `tiny.json` unless the reloaded model
reproduces the captures. Measured reload diff: 1.5e-7.

Two details of the saved `config.json` are deliberate. It carries
`mlp_layer_types` and no `first_k_dense_replace`, which is what
`save_pretrained` writes, so the gate covers the derived spelling the loader
folds into `num_dense_layers`. It also carries `use_gated_attention`, added by
the script: the flag is not a declared field of the config class (which reads it
with a default of true), so `save_pretrained` drops it, and it is what makes the
loader split the fused query projection at load time. The published checkpoint
sets it.

`tiny-model/tiny.mcf` is the committed container, built from that directory with:

```sh
mantle pack --input oracle/minicpm5_moe/tiny-model --output oracle/minicpm5_moe/tiny-model/tiny.mcf --dedup
```

Measured against the reference at a 1e-5 tolerance: per-layer residual 3.5e-8,
final logits 1.0e-7, routed block 5.6e-9, router logits 1.2e-7, routing weights
1.2e-7.

## The real checkpoint

`real_greedy.json` is **bfloat16**, not float32, and that is the main limitation
of this tier. The checkpoint's float32 weights are 60 GB and this host does not
have them, so unlike the LFM2-MoE fixture there is no exact reference available.
bfloat16 output rounding moves the residual stream ~0.4% per layer and the model
amplifies that, so two correct implementations disagree in the tenths of a logit
by mid-depth. What the gate does about that:

- It compares the last position's residual after every decoder layer, relative to
  that layer's own L2 norm. Measured, bf16 against Mantle: 5.5e-3 at layer 0,
  1.4e-2 at layer 15, 8.1e-2 at layer 27, against a 2e-1 bound. The growth in
  step with the layer's own scale is the bf16 floor; a structural error moves one
  layer by tens of percent.
- It compares a greedy token only where the reference's own top-1 margin is wider
  than the logit drift it actually measured at that step. Measured: twelve of the
  sixteen steps qualify (margins 0.125 to 5.125 against drifts 0.10 to 0.66) and
  all twelve pick the reference's token. The four that do not qualify have
  margins of 0.375, 0.0, 0.0 and 0.125 against drifts of 0.89, 0.30, 0.25 and
  0.30; they are printed and skipped, not tolerated.
- It asserts how many steps were gated, so a prompt that compares nothing fails
  rather than passing quietly.

The prompt is `The capital of France is` and greedy decoding continues
`Paris. Paris is not only the largest city in France but also a global center`.
The tokenizer prepends `0` (`<s>`), which is part of the recorded ids.

The 27 expert biases are `f32` among 13242 `bf16` tensors, and the packing keeps
them: `mantle inspect --tensors-limit 0 --tensor-filter e_score_correction_bias`
lists all 27, and the summary reports `dtype_f32: 27`.

## What the gates cannot see

- **The exact arithmetic of the published checkpoint.** See above: the real tier
  is a shape and integration gate. The float32 tiny fixture carries the numeric
  gate, so it is the one that would catch a mis-scaled term.
- **A routing decision that changes no ranking, or a route scale wrong by a few
  percent.** `real_greedy.json` records no router logits, so a different expert
  among equally scored candidates moves a layer by less than the bfloat16 floor.
  The tiny fixture sees both: dropping the route scale moves it 6.1e-3 against a
  1e-5 tolerance, and its tightest score margin is 5e-4.
- **Long positions.** The fixture's `max_position_embeddings` is 64, so nothing
  tests RoPE past position 12 and a theta error is provable only at 3.6x the
  tolerance.
- **The router's normalisation epsilon.** The reference divides by
  `sum + 1e-20`, which is the bare sum in f32, so `moe_router_norm_eps` is 0 and
  there is nothing to distinguish. The claim is asserted in
  `minicpm5_detection_covers_every_spelling`, not measured.
- **The exact sigmoid against the fast one.** On the tiny fixture's router the
  two agree to f32, and on the real model the fast approximation changes no gated
  token. It is gated in `ops/src/routing.rs` on logits where the fast path clamps
  to exactly 1.
- **The 16-of-160 shape at fixture scale.** `tiny.json` is top-2 of 6, because a
  6-expert router with top-16 has no room left to select into. The ops test
  `sixteen_way_selection_fills_every_slot` pins the width and the real tier would
  route to nothing at 16 if the cap were still 8.
- **Whether the bias and the shared expert are visible** is asserted: zeroing the
  bias moves the tiny fixture's routed block by 7.5e-3 to 8.7e-3 against a 1e-5
  tolerance, and dropping the shared expert moves it by 4.4e-3 to 6.8e-3.
- **A config that asks for more than the shared router holds.** `n_group` or
  `topk_group` above one is refused at load rather than routed from every expert;
  so is `num_experts_per_tok` above `ops::MAX_TOP_K`.

## Running the published checkpoint

`mantle run --show-plan` on this container reports `cpu · weights 27.96GiB mapped
from the file · KV cache up to 1.33GiB for 24.8k tokens`. The batched prefill
path refuses the model (`engine/src/prefill.rs`: gated attention and
mixture-of-experts both disqualify a layer), so prompt processing is per-token:
measured 0.72 prompt tok/s against 2.09 decode tok/s for an eight-token answer on
16 host cores. Nothing here is a device placement decision: the routed block
needs the experts in host memory, which is what `DeviceOptions::host_routed_experts`
exists for, and that path has not been run for this model.

## Regenerating

Both scripts need a venv with `MiniCPM5Moe`, which is transformers 5.25 or later:

```sh
PYTHONPATH=<transformers 5.25 site-packages> /work/models/ref-venv/bin/python gen_tiny.py
mantle pack --input tiny-model --output tiny-model/tiny.mcf --dedup
PYTHONPATH=<transformers 5.25 site-packages> /work/models/ref-venv/bin/python real_parity.py
```

The reference venv itself carries 5.22, which has no `MiniCPM5Moe`, and
`from_pretrained` on 5.25 wants the `kernels` package unless `use_kernels` is
false. `real_parity.py` passes the flag and records the versions it ran under.

Neither script is `scripts/hf_greedy_fixture.py`: that one records the greedy
steps and refuses a thin top-1 margin, which is right for a float32 reference,
but it does not record per-layer residuals, and bf16 needs the margin recorded
rather than refused because the gate uses it to decide which steps it can
compare.

`Real text` prompts are not the reference's input: HF's tokenizer prepends `<s>`
through a bare `TemplateProcessing` post-processor that Mantle's tokenizer does
not read, so `--no-template` runs start one token later. Templated prompts match,
because the chat template opens with `{{- bos_token }}`. The gate is unaffected:
it feeds literal ids.
