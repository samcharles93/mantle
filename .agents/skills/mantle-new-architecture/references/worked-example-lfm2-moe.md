# Worked example: LFM2.5-8B-A1B (`lfm2_moe`)

Commit `f349f43`. 23 files changed, +1563/-43: 13 in the crates, 10 new files (the two
gates, the fixture, and the container). It is the reference case for a
routed hybrid decoder, and it contains the bug that cost the most time.

## What the model is

`/work/models/hf_repos/LFM2.5-8B-A1B`, 16 GB bf16, 2302 tensors, `model_type:
lfm2_moe`, `architectures: [Lfm2MoeForCausalLM]`.

- 24 layers, `layer_types` alternating `conv` (18 layers) and `full_attention` (6).
- hidden 2048, 32 heads / 8 kv heads, head_dim 64, per-head `q_layernorm` /
  `k_layernorm`, short conv with `conv_L_cache: 3`, `norm_eps: 1e-5`,
  `rope_theta: 5e6`, tied embeddings, vocab 128000.
- `num_dense_layers: 2`: layers 0 and 1 are a dense `w1/w3/w2` SwiGLU of width 7168.
- Layers 2 to 23 route: 32 experts, top-4, `moe_intermediate_size: 1792`,
  `use_expert_bias: true`, `norm_topk_prob: true`, `routed_scaling_factor: 1.0`.
- On disk: `feed_forward.gate.weight` `[32, 2048]`, `feed_forward.expert_bias` `f32
  [32]`, `feed_forward.experts.E.w1/w3` `[1792, 2048]`, `w2` `[2048, 1792]`.

## The reference reading that mattered

- `route_tokens_to_experts`: `sigmoid(logits)`, `topk(sigmoid + expert_bias)` for the
  *selection*, weights gathered from the *unbiased* `sigmoid`, then
  `weights / (sum + 1e-6)`, then `* routed_scaling_factor`.
- `Lfm2MoeExperts` holds `gate_up_proj` (stacked, gate first) and `down_proj`;
  `conversion_mapping["lfm2_moe"]` merges `w1`+`w3` into it and `w2` into `down_proj`.
  The checkpoint is the unmerged form, so the spec names `w1/w3/w2` per expert and
  `MoEExpertLayout::Separate` describes it.
- `Lfm2MoeDecoderLayer.__init__` picks dense vs routed by `layer_idx <
  config.num_dense_layers`, and both go under `feed_forward`.
- The config class defaults `use_expert_bias` and `norm_topk_prob` to `true`, and
  `default_theta` to 1e6 (the checkpoint sets `rope_theta: 5e6` explicitly).

## The changes

| file | change | why |
| --- | --- | --- |
| `model/src/modelspec.rs` | `lfm2_moe_spec()` from `lfm2_spec()` + router/bias/expert names, `ExactSigmoid`, `moe_router_norm_eps = 1e-6` | the naming table and the three behaviour flags |
| `model/src/arch.rs` | allowlist `lfm2_moe`/`lfm2moe` in the MoE rejection, dispatch arm before `lfm`, `routed_scaling_factor` → `route_scale` alias, `norm_topk_prob` and `use_expert_bias` fields | without the allowlist it is `MoeUnsupported`; without the dispatch arm it is plain `lfm2` |
| `engine/src/loader.rs` | `lfm2_moe` in `ensure_supported_arch`; `is_moe_layer` computed from the spec before the early returns; block loaded before the mixing-layer branches; `has_dense_ffn`; expert bias required when configured; `norm_topk_prob: false` refused | see the bug below |
| `engine/src/runtime.rs`, `model/src/modelspec.rs` | `MoELayer::norm_eps`, `ArchSpec::moe_router_norm_eps` | the reference's `sum + 1e-6` |
| `ops/src/routing.rs` | `select_routed_experts(..., norm_eps, ...)` | one router for every architecture, with the denominator difference as a parameter instead of a fork |
| `app/src/template/*` | `lfm2_moe` renders ChatML, inherits LFM2's default template | the container has a template, the fallback should work too |
| `oracle/lfm2_moe/`, `engine/tests/lfm2_moe_parity.rs` | the two gates | |

## The bug

The routed block was built *after* the short-conv branch returned:

```rust
if layer.is_recurrent { /* short conv */ return Ok(Layer { moe: None, ffn_up, .. }) }
...
let moe = if names.moe_router.is_some() && ... { Some(load_moe_layer(..)?) } else { None };
```

With `num_dense_layers: 2`, layers 2 to 23 route, and 18 of those 22 are conv layers.
On those layers the loader asked for `feed_forward.w1` (a dense FFN the checkpoint
replaces) and, once that was made optional, would have returned a layer with neither a
routed block nor a dense FFN.

How it surfaced: the tiny fixture asserted `moe.is_some() == (layer >=
num_dense_layers)` and failed at layer 2, a conv layer, before any numeric comparison
ran. The real container failed separately with `layer 3 ffn: dense FFN weights are
incomplete`, which was a stale binary; rebuild before believing a load error.

Fix: compute `is_moe_layer` first, load the block once, and carry it into both the
DeltaNet and short-conv branches.

## The numbers

Tiny fixture, `cargo test -p mantle-engine --lib lfm2_moe`, tolerance 1e-5:

```
layer 1: logits 5.960e-8  weights 1.192e-7  block 6.519e-9
layer 2: logits 4.470e-8  weights 1.192e-7  block 3.725e-9
layer 3: logits 5.960e-8  weights 1.192e-7  block 2.328e-9
residual 3.329e-8  final logits 1.490e-7
bias removed: block moves 6.474e-3 .. 8.226e-3   (the gate can see it)
fast sigmoid: block moves 2.3e-9 .. 6.5e-9       (the gate cannot, ops test instead)
```

Real checkpoint, `cargo test -p mantle-engine --features full-parity --test
lfm2_moe_parity`, tolerance 1e-3:

```
greedy [3980, 355, 3980, ...] 16/16, top-8 in the same order, worst logit diff 3.529e-5
```

Runtime, CPU, 16 threads, 15.79 GiB container, `/work/models/mcf/LFM2.5-8B-A1B.mcf`:

- decode: 10.5 tok/s on a 167-token answer (8.2 tok/s on a short one before the page
  cache filled)
- prefill: 2.1 to 12.4 prompt tok/s, because `ineligible_reason` refuses MoE on the
  batched path (`just` this model: 19 tokens in 1.5 s once warm)
- thinking is separated by the harness: the template emits `<think>…</think>` and the
  model produces the answer after it.

## Container checks

```
mantle pack --input /work/models/hf_repos/LFM2.5-8B-A1B --output /work/models/mcf/LFM2.5-8B-A1B.mcf
mantle inspect <mcf>                                   # 2302 tensors, 15.77 GiB, 2280 bf16 + 22 f32
mantle inspect <mcf> --tensors --tensors-limit 0 --tensor-filter expert_bias
                                                       # 22 x f32 [32], layers 2..23
```

The 22 f32 tensors surviving among 2280 bf16 ones is the check that control buffers
are not silently quantised or dropped by packing.

## Afterwards: the mixed container

Quantisation came after the integration, on the `placement` worktree's binary with the
CUDA backend (`/work/worktrees/placement/target/release/mantle`), which is a different
tree from the one this commit landed in. The flow and its traps are in
`quantising-an-integrated-model.md`; the result:

- 4.70 GB of a 4.70 GB budget: experts k4, attention and the dense layers k6, 1.5 MB at
  q8, and every `feed_forward.gate.weight` pinned to `keep`.
- 511 positions against the bf16 container: mean KL 0.598, median 0.335, p99 3.36, max
  6.12, top-1 agreement 73.19%, PPL 44.04 reference against 39.42 mixed.
- 24 tok/s decode and 24 tok/s prompt on a 3.7 GB device, with 370 MB of weights on the
  device and 4.46 GB of experts resident in host memory.

The router pins are the part this integration makes necessary: `allocate` has no idea a
gate is a selection and will quantise it like any other matrix.

## What was deliberately left out

- CUDA at integration time: the tree this landed in had no device path for a routed
  layer, so the gate ran on the CPU. The device path followed (`host_routed_experts`:
  1.33 GiB trunk on a 4 GiB card, 14.4 GiB of bf16 experts in host memory, 13.8 tok/s
  decode against 9.8 on the CPU, greedy matching the CPU token for token), and the mixed
  container above runs on it.
- The batched prefill path: refusing MoE there is correct and slower, not a bug.
- Whether the expert tensors quantise *well*: the numbers above say they quantise
  acceptably at this budget, not that a smaller budget would hold.

## Commands, in the order they were useful

```sh
cargo check -p mantle-model -p mantle-engine                       # naming first
cargo test -p mantle-model                                         # detection and config tests
cargo test --release -p mantle-engine --lib lfm2_moe -- --nocapture # the tiny gate, with numbers
mantle pack --input <hf-dir> --output /work/models/mcf/<name>.mcf
mantle run <name> "Name the three primary colours, one word each." -n 250
mantle trace <name>.mcf --no-template --prompt "The capital of France is" --out trace.json
cargo test --release -p mantle-engine --features full-parity --test lfm2_moe_parity -- --nocapture
just check
```
