# Oracle fixtures

A fixture is a reference forward plus the checkpoint that produced it, committed
together, gated through the production loader and the production token loop. The
rule from `AGENTS.md` applies: no test-only `pub` entry points, no reference copy of
the algorithm beside the real one.

Two tiers, two jobs. The tiny tier localises; the real tier proves.

## Tier 1: the tiny fixture

Purpose: every mechanism in the architecture, at a scale that runs in milliseconds,
with enough captures to say *which* mechanism broke.

### The checkpoint

`oracle/<arch>/gen_tiny.py` builds a random model from the arch's HF config class and
saves it. Shape that works for a hybrid routed decoder:

| knob | value | why |
| --- | --- | --- |
| `hidden_size` | 64 | f32, small, still enough to break a scale bug |
| `num_hidden_layers` | 4 | both mixing layer types plus a dense and a routed layer |
| `layer_types` | `["conv", "full_attention", "conv", "conv"]` | the recurrent branch is where integrations break |
| `num_dense_layers` | 1 | one dense layer, so the dense path and the routed path are both live |
| `num_experts`, `num_experts_per_tok` | 6, 2 | selection with a real choice, not top-1 |
| `moe_intermediate_size` | 16 | narrow but non-trivial |
| `routed_scaling_factor` | 2.5 | not 1.0, so a port that ignores the field fails |
| `norm_topk_prob`, `use_expert_bias` | true, true | the reference defaults, and the bias has to matter |
| vocab | 64 | tiny head, untrimmed |
| prompt | 12 ids | longer than the conv kernel, long enough for real attention |

### Perturb the constants the initialiser leaves flat

HF initialises RMSNorm weights to 1 and router biases to 0. A fixture built on that
cannot see a dropped norm multiply or a mis-signed bias. Perturb, from a separate
seed, and only those parameters:

```python
for name, parameter in model.named_parameters():
    if name.endswith("norm.weight"):
        parameter.mul_(1.0 + 0.1 * torch.randn(parameter.shape, generator=g))
for name, buffer in model.named_buffers():
    if name.endswith("expert_bias"):
        buffer.copy_(0.5 * torch.randn(buffer.shape, generator=g))
```

Every other tensor stays exactly as initialisation made it. Say in the README how many
tensors were touched and what they were (inkling's does), so a future reader can tell
which value is a perturbation and which is the reference's own init.

### The captures

Hook, do not compute. Everything below is a `register_forward_hook` on an existing
module.

| key | hooked module | contents |
| --- | --- | --- |
| `layers[]` | the decoder layer class | `input`, `output`: the residual stream entering and leaving each layer, every position |
| `ffn[]` | the feed-forward module (dense MLP or routed block) | `input` (already normed), `output`: lets the block be gated on its own |
| `routers[]` | the router/gate module | `logits`, `weights`, `indices` straight from the reference's routing function |
| `logits` | the lm head | the full-sequence logits |
| `config` | the config object | the values the Rust side must derive: `num_dense_layers`, `num_experts_per_tok`, `routed_scaling_factor`, `norm_topk_prob`, `use_expert_bias` |

Record the transformers version in the file. When a version's module returns logits
only (no selection), refuse to write the fixture rather than reimplementing the
reference in the generator; a fixture whose reference is your own understanding of
the reference proves nothing.

### The checkpoint has to be in checkpoint naming

`save_pretrained` writes it, so assert on the header before you leave: the file must
contain the unmerged names (`feed_forward.experts.0.w1.weight`,
`feed_forward.expert_bias`) and the generator must reload the directory through
`from_pretrained` (which applies `conversion_mapping`) and reproduce the captures. The
reload check is what stops the container and `tiny.json` drifting apart, and it is
also the proof that your reading of the naming is the one transformers uses.

Then commit the container:

```sh
mantle pack --input oracle/<arch>/tiny-model --output oracle/<arch>/tiny-model/tiny.mcf --dedup
```

### The Rust gate

`assets/parity_gate_template.rs` is the skeleton. Four blocks, in this order, because
each one localises what the next cannot:

1. **Spec and config assertions.** `open_container`, then `assert_eq!(spec.name, ...)`,
   the router score, the expert layout, and the config values the alias pass fills
   (`route_scale` from `routed_scaling_factor`). This is the only place the alias is
   proven.
2. **Presence.** `load_model`, then for every layer: routed block present exactly on
   `index >= num_dense_layers`, dense FFN present exactly below it.
3. **The block in isolation.** `load_moe_layer` plus the production `moe_block` per
   position, fed the captured normed input, compared against the captured block output,
   the captured router logits, and the captured selection and weights.
4. **The whole loop.** `Model::new` plus `forward_token_with_trace` with a `TraceSink`
   that records `hidden_state`, one position at a time, compared per layer per position
   against `layers[].output`, and the final logits.

Tolerance: 1e-5 for a f32 tiny model. Observed on LFM2-MoE: router logits 6.0e-8,
routing weights 1.2e-7, block output 7e-9, per-layer residual 3.3e-8, final logits
1.5e-7. If a tiny f32 fixture needs more than 1e-5, something is wrong with the port,
not with the tolerance.

### And then try to break it

For each mechanism the fixture is supposed to gate, remove it and assert the gate
fails, with `max_abs_diff_checked` against the same reference:

```rust
let mut dropped = block.clone();
dropped.expert_bias.values = vec![0.0; experts];
let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
let bias_error = mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
assert!(TOL < bias_error, "the fixture cannot gate the bias");
```

LFM2-MoE: zeroing the bias moves the block by 6.5e-3 to 8.2e-3, so the assert is real.
Swapping the exact sigmoid for the fast one moves it by 6.5e-9, so there is no such
assert to write, and the sigmoid's unit test carries it instead. Both outcomes are
results; only an untried one is a gap.

## Tier 2: the real checkpoint

Purpose: prove the whole model, at the shape that ships.

- Reference: `scripts/hf_greedy_fixture.py` (float32, prompt ids, greedy ids, top-k
  logits per step). Float32 because a bf16 reference is not a reference: see
  `parity-in-practice.md`.
- Container: the published checkpoint packed with `scripts/pack_and_check.sh` into
  the model corpus (`/work/models/mcf`, `MANTLE_MCF_DIR` to override). Not committed.
- Test: `engine/tests/<arch>_parity.rs`, `#![cfg(feature = "full-parity")]`,
  `skip!` when the container is absent, assert the greedy ids, the top-k order, and a
  logit tolerance. Check the top-1 margin in the fixture: a gate that sits on a tie is
  a coin flip, and a repetitive greedy tail is fine as long as the margin is wide
  (LFM2-MoE: at least 0.8 logits at every step).

## Fixture hygiene

- Deterministic: one seed, f32 CPU, eager attention, `torch.use_deterministic_algorithms(True)`.
- Small: the LFM2-MoE directory is 1.4 MB in total (JSON 283 KB, safetensors 521 KB,
  container 522 KB). A 23 MB fixture is not a reference, it is a dump; if a capture is
  huge, store a hash or round the floats.
- `oracle/<arch>/README.md` states the contents, the perturbation, the numbers the
  gate is expected to produce, **what the fixture cannot see**, and the exact
  regeneration commands. `assets/oracle-readme-template.md`.
- Never let the fixture and the generator disagree. Regenerating is a deliberate step:
  rerun the gate, read the diff, and put the new numbers in the README.
