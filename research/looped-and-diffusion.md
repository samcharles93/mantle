# Looped and diffusion models in Mantle: research

Status: research only, no engine code changed. Written 2026-11-29, extended 2026-11-30 (Inkling-2-Mini, Sigma numerics). Scope rules come from
`/work/apps/mantle/AGENTS.md` (runtime behaviour is decided explicitly by the runtime and
caller, never inferred from container contents; format changes are versioned optional
sections) and `/work/apps/mantle/model-container-file.md` (the MCF spec at the
repository root).

Models covered, in the order of the brief:

1. NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (looped nGPT)
2. LFM3-1.7B-Looped (training-free duplicated layers)
3. SenseNova-Loop-9B (looped Qwen3.5 backbone with two-stream mHC)
4. Inkling-2-Mini (looped MoE with block attention residuals), section 4A
5. Nemotron-Labs-Sigma-3B, -3B-instruct, -distill-spec-3B (continuous diffusion LM)

## 0. Summary

| Model | New engine work | Format change | CPU cost vs non-looped | Main risk |
| --- | --- | --- | --- | --- |
| LFM3-1.7B-Looped | none; it is a plain 28-layer LFM3 and `/work/models/mcf/LFM3-1.7B-Looped.mcf` already exists, with the four copied layers aliased by MCF dedup | none | +14% weight bytes, +2 attention layers of KV | none found; verify only |
| Dory 4B | execution plan with per-loop caches, an nGPT block (no norms, slerp residual, output gate), per-row logit scale | none; the HF config section already carries the topology | L=2 reads 1.5x the weight bytes of L=1 (10.95 GB vs 7.28 GB in bf16) | nGPT numerics; `last_loop` results depend on prefill chunk size |
| SenseNova-Loop 9B | the same execution plan, plus per-visit DeltaNet state, an mHC router and merge, a loader gate and one output-head name fix | none | N=2 reads 1.65x the weight bytes of N=1 (26.3 GB vs 15.9 GB in bf16) | `qwen35_spec` omits root `lm_head.weight`, so an untied head would silently fall back to the embedding |
| Inkling-2-Mini | about ten new mechanisms (block attention residuals, no-RoPE relative bias, sinks, kv convolutions, softcapped 128-expert MoE, message gates) plus the shared execution plan | needs a decision: NVFP4 and MXFP8 experts have no MCF dtype (optional versioned dtypes 0x80 and 0x81 proposed, or lossy pack-time requant) | 3 passes read 1.7x the bytes of 1 pass (5.5 GB against 3.2 GB per token, fp4 experts) | scope, and the expert format; the reference conversion code is marked temporary |
| Sigma 3B | a block-diffusion sampler, a continuous-input forward, a custom YaRN geometry, a bidirectional block pass with no prefix (CFG) | none | DDIM-32 with CFG 3 is 453 GFLOP per generated token, 66x an AR token | the YaRN factor Mantle would compute (16) differs from the reference (0.25) |

Findings that change plans:

- No MCF format change is needed for four of the five. Topology and loop defaults are explicit keys in the HF
  config JSON section (0x0100); tensor aliasing for duplicated layers already exists in the tensor index and
  `pkg/mcf/pack.go:44` (`Dedup`). Loop count, KV mode, steps and sampler stay runtime flags. Inkling-2-Mini is the exception:
  its NVFP4 and MXFP8 experts have no MCF dtype, so section 7 proposes two optional versioned dtype codes (0x80, 0x81) that need
  explicit sign-off, with lossy pack-time requantisation as the no-format-change fallback. Section 7 also keeps one optional,
  deferrable schedule section (0x0108) for architecture-neutral execution plans, still not recommended.
- Dory, SenseNova and Inkling share one new abstraction, an execution plan that maps each execution step to a physical
  block, a cache slot and a recurrent-state slot. LFM3-Looped needs none because its duplicates are real checkpoint layers.
- LFM3-Looped dedup already gives the whole storage win: `LFM3-1.7B-Looped.mcf` is only 4,784 bytes larger than the 24-layer
  `LFM3-1.7B.mcf` although it has 28 layers. A native loop would add runtime control (loop count, damping alpha) but no
  further storage saving, though it does remove the second MCF file entirely (section 3.10).
- Sigma's "numerically degraded on CPU" claim does not reproduce with f32 compute. A seeded DDIM-32, CFG 3, score
  temperature 0.3 run on this machine's CPU with f32 compute produced fluent, mostly correct text, and the all-bf16 run
  produced repetitive wrong text (section 5.8). The code explains the sensitivity without any CPU-specific op: the
  reference is a mixed-precision contract (f64 state, f32 prior and embedding table, bf16 only in the transformer), the
  README's whole-module `.to(torch.bfloat16)` breaks it by rounding the F32 embedding table that feeds a logit prior with
  coefficient 225 at the clean end, and CFG and DDIM then amplify the backbone's bf16 noise. Whether keeping the F32 tensors
  in f32 restores quality end to end is unmeasured (that run did not complete). Section 5.8 gives the f32 contract for Rust
  and an experiment to run later.
- Inkling-2-Mini is not a small step after Dory and SenseNova. Looping itself is the cheap part (per-pass caches and a
  message gate over two 2304-vectors); the rest of the architecture is new and the expert weights are NVFP4 and MXFP8,
  which Mantle cannot store or run today (section 4A).
- The base and instruct Sigma configs omit `schedule_parameterization`, so the shipped HF code loads default
  gamma bounds (-3, 6) and ignores the checkpoint's learned `gamma_bounds.endpoint_values` (-5.415, 4.855).
  Only the distill-spec config sets `projected_bernstein`. Which one the published benchmark numbers used is not
  determinable offline (section 5.7).

Recommended order (reasoning in section 8):

1. LFM3-1.7B-Looped, validation only, zero code.
2. Sigma as a plain autoregressive model through `ar_head` (distill-spec only), also nearly zero code once
   the arch name and the YaRN override exist. Optional, can slot in at any point.
3. Dory, per-token path first (execution plan, nGPT block, L=1 equals a plain model), then `last_loop`,
   then batched prefill, then CUDA.
4. SenseNova-Loop, after the Dory plan lands, plus the head-name fix first because it is independent.
5. Inkling-2-Mini, after the plan and per-visit state exist: first a decision on the expert format, then the
   single-pass network (`--loops 1`), then the loop.
6. Sigma diffusion: self-speculative distill-spec first (it reuses the speculative framework), then the DDIM
   sampler with CFG, after the E1 to E3 numerics experiments in 5.8.

## 1. Mantle facts the plans depend on

All paths are under `/work/apps/mantle/rust` unless stated.

- Architecture and topology come from the HF `config.json` section, not from a structural MCF section. Detection is
  by `model_type` or architecture string in `model/src/arch.rs:837-851`; the engine then accepts only a
  fixed list of arch names (`engine/src/loader.rs:724`) and refuses vision or audio towers except for `gemma4` and
  `qwen3_5` (`engine/src/loader.rs:181`).
- The unit of execution is a `Layer` that couples one mixer (attention, short conv, DeltaNet or Mamba) with one dense or
  MoE FFN (`engine/src/runtime.rs:515-587`). `ffn_up`, `ffn_gate` and `ffn_down` are mandatory fields. The layer owns
  its `attn_cache: AttnCache` (`runtime.rs:586`) and its recurrent state (`DeltaNetLayer.conv_state` and
  `recurrent_state`, `runtime.rs:149-151`).
- The per-token loop is `for index in 0..self.instance.layers.len()` calling `decoder_layer`
  (`engine/src/forward/mod.rs:561`, `forward/mod.rs:733`). There is no notion of an execution step distinct from a layer index.
- `AttnCache` stores f32, f16 or q8 only (`engine/src/kv.rs:26-30`). Sliding-window layers get a ring of
  `min(max_context, window)` slots (`engine/src/loader.rs:1517-1521`).
- Cache sharing exists but is read-only: `shared_kv_source` (`runtime.rs:529`, built at `loader.rs:940-970`) lets later
  Gemma 4 layers read an earlier layer's cache. Neither Dory `last_loop` (store, then overwrite) nor per-loop caches
  can be expressed with it.
- `block_non_causal` (`engine/src/prefill.rs:663`) already implements "a block of rows attends to the cached context and
  to all block rows; the block's K/V are written to the cache but `Pos` does not advance, so the next store at those
  positions replaces them". That is the Sigma conditional pass. It refuses gated attention, sliding windows, post
  norms, recurrent and MoE layers (`prefill.rs:789-815`) and accepts 2 to `max_batch` rows (default 64,
  `prefill.rs:56`; DSpark caps at 16).
- Batched prefill refuses fused q gates, qkv bias and non-unit layer scales and falls back to token by token with a
  recorded reason (`prefill.rs:225-270`, `forward/mod.rs:484-512`). Qwen3.5 layers (fused q gate, DeltaNet) therefore
  already take the per-token path.
- `l2_norm_in_place` (`forward/mod.rs:3049`) computes `x * (1 / sqrt(sum(x^2) + 1e-6))`, which is exactly nGPT's `justnorm`
  as written in the vLLM Dory reference, including the epsilon inside the square root over the sum (not the mean).
  `apply_attn_output_gate` (`forward/mod.rs:2385`) is a per-element sigmoid gate on the attention output.
- YaRN: `apply_yarn_scaling` (`model/src/rope.rs:528-590`) uses the explicit `factor` from `rope_parameters` when set
  (`rope.rs:170-190`, `rope.rs:228-262`). That matches HF transformers, and is wrong for Sigma (section 5.4).
- `generate::Model` is token-logits oriented (`engine/src/generate.rs:28`) with an optional `speculative_draft` hook
  (`generate.rs:57`). A block-diffusion generator needs a new driver; it cannot be expressed as `forward_token`.
- CUDA coverage today: dense decode and prefill, LFM3 shortconv, plus kernels for rmsnorm, add, softmax, DeltaNet l2norm
  and recurrence (`cuda/kernels/*.cu`, `CUDA-PLAN.md:60-119`). The local GPU is an RTX 3050 with 4 GB, so all five
  models need quantised residency or streaming; none fit in bf16.
- Equivalence bar: ADR-003 (`DECISIONS.md:47-62`) is defined against the Go oracle. None of these four exists in Go, so
  a new ADR is needed for an HF or vLLM-reference oracle bar (section 8).
- MCF rules that constrain proposals: all references are absolute offsets, sections are optional, readers tolerate
  unknown sections (`model-container-file.md:8-26`); the current section list is at lines 37-55; `Dedup`
  aliases byte-identical tensor payloads (`pkg/mcf/pack.go:44-48`, `dedup.go`).

## 2. NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (looped nGPT)

### 2.1 Sources

- Local: `/work/models/hf_repos/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/{config.json,README.md,model.safetensors}`. There is no
  modeling code locally; `architectures` is `DoryForCausalLM`, `model_type` is `dory`.
- vLLM reference, PR vllm-project/vllm#60149 (merged): `vllm/model_executor/models/dory.py` (392 lines),
  `vllm/transformers_utils/configs/dory.py` (138 lines), `tests/models/test_dory.py`. Retrieved with
  `gh pr diff 60149 --repo vllm-project/vllm`. This is the authoritative forward in this document; cited as
  `dory.py:N`.
- llama.cpp reference, PR ggml-org/llama.cpp#30306 (open): `src/models/dory.cpp` (206 lines),
  `conversion/dory.py`, `gguf-py/gguf/constants.py`. It agrees with vLLM on every equation below, with one numeric
  difference (section 2.3, note on epsilon). Cited as `dory.cpp:N`.
- nGPT paper, arXiv 2410.01131, Sec. 2.2.2 (slerp-style update, eq. 8-11), Sec. 2.3.2 (q/k normalisation and
  `s_qk`, eq. 15-16), Sec. 2.4.2 (`s_u`, `s_nu`, eq. 20-21), Sec. 2.1 (logit scale `s_z`, eq. 3), Sec. 2.6 (summary recipe).
  Dory departs from the paper in the scale constants and adds an output gate and a final normalisation before each
  output projection (called "fngpt" in the code).

### 2.2 Topology

`config.json` counts attention and MLP as separate layers: `num_hidden_layers` 72, `layer_types` alternating
`sliding_attention` or `full_attention` (even index) and `mlp` (odd index), `n_input_layers` 16, `n_recurrent_layers` 40,
`n_output_layers` 16, `n_recurrent_loops` 2, `recurrent_kv_cache_mode` `per_loop`. In block terms (one attention
sublayer plus one MLP sublayer, which is Mantle's `Layer` shape): 8 input, 20 recurrent and 8 output blocks, 36 distinct
blocks, 4.0 B parameters (7.95 GB bf16). Full attention sits at `i % 8 == 6` (9 layers: 2 input, 5 recurrent, 2 output),
the other 27 attention layers use a 1024-token sliding window. Other fields: hidden 2560, MLP 7168, 16 query heads, 4 KV
heads, `head_dim` 256, vocab 131072, untied head, `max_position_embeddings` 262144, RoPE theta 10000 (sliding) and
10000000 (full), partial rotary factor 1.0, `ngpt_alpha_init` 0.05, `initializer_range` 0.0177,
`attention_output_gate_logit_scale_init` null (defaults to `sqrt(hidden)`).

The vLLM config class validates that input, recurrent and output counts sum to `num_hidden_layers`, loops are at least 1,
no biases, SiLU, untied embeddings, default RoPE (`configs/dory.py:79-138`). llama.cpp additionally caps loops at 4
(`dory.cpp:30`; the README tests 1 to 4).

### 2.3 Forward maths per token

Notation: `H` 2560, `F` 7168, `nh` 16, `nkv` 4, `hd` 256, `std` = `initializer_range` = 0.0177, `x . y` is the
element-wise product. All vector parameters are stored raw; the constants below are applied at run time
(`dory.py:50-199`), so a Mantle loader should fold them once into f32 vectors.

```
justnorm(x)        = x * rsqrt(sum_i x_i^2 + 1e-6)                    dory.py:38-42   (sum, not mean; fp32 accumulate)
alpha_eff          = | attn_alpha_or_mlp_alpha * (0.05 / std) |       dory.py:50-51,209   (vector of H)
slerp(a, b)        = justnorm( justnorm(a) + alpha_eff . (justnorm(b) - justnorm(a)) )     dory.py:45-47
```

Embedding: `h = E[token]`. Rows of `backbone.embeddings.weight` have unit norm (measured: 1.0, 0.9999, 1.0013, 1.0 for the
first four rows), and there is no embedding scale and no input norm.

Attention sublayer, input `h` (already unit norm, no pre-norm; `dory.py:135-162`):

```
q = Wq h (nh*hd)   k = Wk h (nkv*hd)   v = Wv h (nkv*hd)   g = Wg h (nh*hd)
q, k = rope(q, k)                         neox half-split rotation, full head_dim, theta by layer type
q_head = (sqk * sqrt(hd)/std)^2 . justnorm_head(q_head)       per head over hd, vector sqk has nh*hd entries
k_head = justnorm_head(k_head)                                no scale
o  = softmax(q k^T / sqrt(hd)) v          GQA group of nh/nkv = 4, causal, window 1024 on sliding layers
gate = sigmoid( g . (s_gate * sqrt(gate_init)/std)^2 )        gate_init = sqrt(H) when config value is null
o2 = justnorm( o . gate )                 over the whole nh*hd = 4096 vector
out = Wo o2
h  = slerp(h, out) with attn_alpha
```

MLP sublayer (`dory.py:165-197`):

```
gt = Wgate h . (suv_gate * sqrt(H))      u = Wup h . (suv_up * sqrt(H))
m  = justnorm( silu(gt) . u )            over F = 7168
out = Wdown m
h  = slerp(h, out) with mlp_alpha
```

Because RoPE is a rotation, the per-head L2 norm commutes with it; the order only matters for rounding. The attention
logit scale `1/sqrt(hd)` is unchanged (`dory.py:122`); the sharpness comes from `sq`. Measured scale magnitudes: `sqk`
about 0.029, so `sq` is about 640; `attn_alpha` mean 0.180 so `alpha_eff` about 0.51 (input and output blocks), 0.284 for
recurrent block 40 (`attn_alpha` mean 0.1006); `suv_gate` mean 1.99 and `suv_up` mean 1.56 (so about 100 and 79 after
`sqrt(H)`); `logit_scale` mean 2.02. Attention scores can therefore reach tens, which matters for softmax precision.

Loop structure (`dory.py:255-280`, `dory.cpp:152-196`):

```
h = embed(tok)
for block in input blocks:            h = block(h)
x_in = h                              output of the last input block, NOT the embedding
state = x_in
for i in 0..L:                        L = n_recurrent_loops
    h = justnorm(state + x_in)        reinjection: unit-sphere midpoint, no learned parameter; for i = 0 this is justnorm(2 x_in) = x_in
    for block in recurrent blocks:    h = block(h, loop_idx = i)       same weights every loop
    state = justnorm(h)
h = state
for block in output blocks:           h = block(h)
logits = (W_lm h) . (logit_scale / std)       no final norm; h is already unit norm   dory.py:324-330, dory.cpp:197-205
```

With L = 1 the loop is the identity wrapper, so the model reduces to the plain 36-block stack. That makes `L = 1` a
free oracle: the "1 loop" column of the README benchmark table is the plain model.

Note on epsilon: vLLM uses `rsqrt(sum + 1e-6)`; llama.cpp calls `build_gdn_l2_norm(x, 1e-6f)`, which is the ggml L2 norm
with its own clamp convention. They agree to well under bf16 resolution for vectors whose squared norm is not tiny, so the
vLLM form (identical to `l2_norm_in_place`) is the one to match.

### 2.4 Generation and KV semantics

Generation is ordinary autoregressive decoding (one token per step, all loops inside the step). The model card recommends
temperature 1.0, top_p 0.95, top_k 0, EOS ids 2 and 11 (`generation_config.json`). Loop count 1, 2 or 4 trades compute for
accuracy (README table: SWE-bench Verified 50.3, 59.5, 61.8 at 1, 2, 4 loops); two is the recommended default.

KV semantics (`dory.py:109-133,152-155`, `dory.cpp:73`):

- `per_loop`: each recurrent attention layer keeps one cache per loop (vLLM gives virtual layer index
  `loop * num_hidden_layers + layer`; llama.cpp `cache_layer[il] = il`). Cache memory grows with L. This is
  exactly a 56-block causal transformer whose layers share weights, so the result is independent of how the prompt is
  chunked.
- `last_loop`: one cache per recurrent attention layer. Every loop writes the current step's K/V into the same slots,
  overwriting the previous loop's. Loop i attends to loop-i K/V for the tokens of the current step and to final-loop K/V for
  all earlier tokens. Consequence, stated in the llama.cpp PR text: prefill chunk size changes predictions. A one-token
  step is the unambiguous definition (decode); a T-token chunk makes in-chunk tokens see loop-i K/V of their chunk mates.
  vLLM's test `test_last_loop_kv_matches_final_loop_history` pins the exact rule, and
  `test_chunked_prefill_and_decode_keep_loop_caches_separate` pins that `per_loop` is chunk-invariant to 2e-6 absolute
  (`tests/models/test_dory.py`).
- Sliding-window semantics: the reference mask is `key_pos > query_pos - window`, so the window includes the current token
  (`test_dory.py`, `ReferenceAttention.forward`).
- llama.cpp cannot shift context for Dory (post-RoPE normalisation, `get_can_shift` returns false). Mantle has no
  context shift for these rings either, so nothing to do.

Memory per token and per context (f16 KV, `2 * nkv * hd * 2 B = 4096 B` per attention layer per position). Sliding layers are
bounded at 1024 positions (4 MiB per layer per sequence) and only full-attention layers grow:

| Mode, loops | Full / sliding layers cached | Growth per token | 4k ctx | 32k ctx | 256k ctx |
| --- | --- | --- | --- | --- | --- |
| any, L=1 (plain model) | 9 / 27 | 36 KiB | 252 MiB | 1.2 GiB | 9.1 GiB |
| per_loop, L=2 | 14 / 42 | 56 KiB | 392 MiB | 1.9 GiB | 14.2 GiB |
| per_loop, L=4 | 24 / 72 | 96 KiB | 672 MiB | 3.3 GiB | 24.3 GiB |
| last_loop, any L | 9 / 27 | 36 KiB | 252 MiB | 1.2 GiB | 9.1 GiB |

f32 KV (Mantle's CPU default, `LoadOptions::default`, `loader.rs:136-143`) doubles these, q8 halves them.

### 2.5 Tensor inventory

From the safetensors header (507 tensors, all BF16, no metadata). Vector parameters have no `.weight` suffix. Layer
indices run 0..71 over sublayers; even indices are attention, odd are MLP.

| Name | Shape | Count |
| --- | --- | --- |
| `backbone.embeddings.weight` | [131072, 2560] | 1 |
| `lm_head.weight` | [131072, 2560] | 1 |
| `lm_head.logit_scale` | [131072] | 1 |
| `backbone.layers.N.attn_alpha` | [2560] | 36 |
| `backbone.layers.N.mixer.q_proj.weight` | [4096, 2560] | 36 |
| `backbone.layers.N.mixer.g_proj.weight` | [4096, 2560] | 36 |
| `backbone.layers.N.mixer.k_proj.weight`, `v_proj.weight` | [1024, 2560] | 36 each |
| `backbone.layers.N.mixer.o_proj.weight` | [2560, 4096] | 36 |
| `backbone.layers.N.mixer.sqk`, `s_gate` | [4096] | 36 each |
| `backbone.layers.N.mlp_alpha` | [2560] | 36 |
| `backbone.layers.N.mixer.gate_proj.weight`, `up_proj.weight` | [7168, 2560] | 36 each |
| `backbone.layers.N.mixer.down_proj.weight` | [2560, 7168] | 36 |
| `backbone.layers.N.mixer.suv_gate`, `suv_up` | [7168] | 36 each |

Measured properties: rows of the embedding, head, q, gate and up matrices have unit L2 norm (0.9996 to 1.0001); `o_proj`
rows have norm about 1.15 to 1.23 and `down_proj` rows about 1.48 to 1.59 (input-dimension normalisation is not applied
to the output projections). This is a property of the checkpoint, not something Mantle may assume at run time; the
vLLM loader does not renormalise either.

### 2.6 Mapping onto Mantle

| Dory element | Existing piece | Gap |
| --- | --- | --- |
| Embedding row lookup | `embed_row` (`forward/mod.rs:3751`) | none |
| q, k, v matvec group | `matvec_group` (`forward/mod.rs:3408`) | none |
| `g_proj` | `Layer.attn_gate` plus `apply_attn_output_gate` (`forward/mod.rs:2385`), element-wise sigmoid when `gate.len() == q_dim` | gate pre-scale `(s_gate*f)^2` is new |
| RoPE, two thetas by layer type | `layer_rope_for_config` reads per-layer-type `rope_parameters` (`model/src/rope.rs:272-324`); `Layer::rope` picks the local table for `sliding_attention` (`runtime.rs:595-606`) | confirm the `dory` spec routes `sliding_attention` to theta 1e4 and `full_attention` to 1e7 |
| Sliding ring and full cache | `AttnCache`, loader window rule (`loader.rs:1517`) | none |
| Per-head L2 norm | `l2_norm_in_place` (`forward/mod.rs:3049`) | add a per-head variant and the post-RoPE order |
| `sq` scaling of q | none | new element-wise multiply |
| Residual slerp | none (`add_residual` is `x += s*y`, `forward/mod.rs:1111`) | new op |
| MLP with `suv` scales and inner norm | `ffn` (`forward/mod.rs:3270`) | `suv` multiplies, `justnorm` before `down` |
| Output head | `output_head` (`forward/mod.rs:681`): rms norm, matvec, multiplier | no norm; per-row `logit_scale/std` vector |
| Per-loop caches, loop driver | none | execution plan (section 2.8) |
| Attn-only and MLP-only sublayers | `Layer` pairs both | pair sublayers 2b and 2b+1 into block b; validate alternation |
| Arch detect and tensor names | `ArchNames` (`model/src/modelspec.rs:22-97`) | add `dory`; new name hooks for alpha, sqk, s_gate, suv, logit_scale |

### 2.7 MCF versus runtime

MCF needs to describe structure only, and the existing sections already do:

- Tensors keep their HF names verbatim in the tensor index (`dtype` bf16, shapes above).
- The HF config section (0x0100) carries `layer_types`, `n_input_layers`, `n_recurrent_layers`, `n_output_layers`,
  `ngpt_alpha_init`, `initializer_range`, `attention_output_gate_logit_scale_init`, `rope_parameters`, `sliding_window`,
  `head_dim`. The loader gates on those named keys (permitted by `model-container-file.md:12-14`).
- `n_recurrent_loops` and `recurrent_kv_cache_mode` are also in that config. They are the declared defaults of the
  checkpoint; the runtime flag wins.

Runtime flags (never inferred; resolved plan printed once at load, not silently): `--loops N` (1 to 8, default the config
value), `--recurrent-kv per_loop|last_loop` (default the config value), `--prefill-chunk T` (required to be 1 or explicit
for `last_loop`, and logged). Stay out of the container: sampler settings, KV dtype.

No new section or field is proposed. A quantised MCF must keep every vector parameter and the `logit_scale` in f32 or bf16
(they are 1-D, so the existing matrix-only `QuantInfo` rules already exclude them), and the quality of Q4 or Q8 on
unit-norm nGPT weights must be measured, not assumed (the model ships in MXFP8, NVFP4 and Q5_K_M variants).

### 2.8 Implementation plan

New code, in dependency order:

1. `ExecPlan` in `engine/src/runtime.rs`: `Vec<ExecStep { block: usize, cache_slot: usize, phase: Input | Recurrent(loop) | Output }>`.
   The default plan is the identity (block i, slot i), so every existing model keeps bit-identical behaviour and the Go-parity
   fixtures are the regression guard. `Layer` gains `loop_caches: Vec<AttnCache>` for slots beyond the first (empty for
   existing archs), which keeps `layer.attn_cache` users (`prefill.rs`, `dspark.rs`, `forward/mod.rs`) untouched. `per_loop`
   allocates L caches per recurrent attention block; `last_loop` allocates one and every step maps to slot 0, which already
   gives store-then-overwrite semantics because `store_kv` replaces the slot at `pos`.
2. `run_token_with_taps` (`forward/mod.rs:530-577`) iterates the plan instead of `0..layers.len()` and calls the reinjection and
   state-normalisation hooks between phases. Hidden taps then index execution steps, as llama.cpp's virtual layers do.
3. `engine/src/ngpt.rs`: `ngpt_block` (attention and MLP sublayers as in 2.3), built from `matvec_group`, `apply_rope_checked`,
   `run_attention` with `scale = 1/sqrt(hd)` and the layer window, a per-head and a whole-vector justnorm, the gate and `suv`
   scalings, and `slerp_in_place(x, out, alpha_eff)`. All constants are pre-folded at load into f32 vectors:
   `alpha_eff`, `sq_eff = (sqk*sqrt(hd)/std)^2`, `sg_eff = (s_gate*sqrt(gate_init)/std)^2`, `suv_*_eff = suv*sqrt(H)`,
   `logit_eff = logit_scale/std`.
4. Loader and arch spec: `dory` entry in `model/src/arch.rs` and `modelspec.rs`, name hooks for the new vectors, a sublayer
   pairing validator (error, not fallback, when `layer_types` does not alternate attention, mlp), `LoadError::Unsupported`
   for loops outside 1 to 8, and the allow-list at `loader.rs:724`.
5. Output head variant without norm and with the per-row scale fused into the matvec epilogue.
6. Batched prefill (later): `per_loop` is chunk-invariant, so loop-major chunk processing is valid and exact; gate it with a
   reason string until written. `last_loop` batched prefill is allowed only with an explicit chunk size, and `T = 1` stays the
   reference definition.
7. Optional BF16 rounding mode reusing Gemma's `round_activations_bf16` plumbing (`runtime.rs`, `forward/mod.rs:1076-1093`) to
   match the vLLM bf16 intermediates when exact parity with the reference is required. f32 residuals are the default.

Concurrency note: items 1, 2 and 5 edit `forward/mod.rs` and `prefill.rs`, which another agent is changing now. Sequence them after
that work lands.

Test strategy (HF or vLLM oracle, since there is no Go implementation):

- Write a standalone torch reference of `dory.py` (about 150 lines, no vLLM import) under `oracle/dory/`. The vLLM test
  builds a tiny config (hidden 16, MLP 24, 2 heads, 1 KV head, `head_dim` 8, 8 layers, 3 loops, window 3, thetas 100 and
  10000) with `normal_(std=0.02)` weights; reuse that exact config so fixtures are small and reproducible.
- Fixtures per case: embedding row, every block output, loop state after each loop, logits, for L in 1, 2, 3, both KV modes,
  prefill chunks (3, 1, 3) versus one-by-one. Assertions copied from the vLLM tests: `per_loop` chunked equals sequential
  (absolute 2e-6, relative 2e-5 in f32); `last_loop` cache rows equal the reference's final-loop rows.
- Real checkpoint: f32 torch CPU forward over fixed prompts at L = 1, 2, 4, record greedy tokens and top-5 logits for 16
  steps. Commands: `uv venv /tmp/ref-venv`, `uv pip install --python /tmp/ref-venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu safetensors tokenizers numpy`,
  then `/tmp/ref-venv/bin/python -I oracle/dory/ref.py --model <dir> --loops 2 --kv per_loop --out <fixture>`. The
  bar is the proposed ADR in section 8: greedy-token equality for the first N tokens and a documented logit tolerance.
- Mantle-side invariants that need no oracle: `--loops 1` equals running the same weights through the plain path; per-loop
  versus sequential chunking; plan identity for existing archs (all existing fixtures still bit-identical).

### 2.9 Cost

Per decoded token, bf16 weights (the lm head is read once, `335.5 M` parameters, 0.67 GB):

| Loops | Block executions (attn, mlp) | Weight params read | bf16 bytes | q8 bytes (approx 1.03 B per param) | Decode GFLOP (2 per param) |
| --- | --- | --- | --- | --- | --- |
| 1 (plain 36 blocks) | 36, 36 | 3.64 B | 7.28 GB | 3.75 GB | 7.3 |
| 2 | 56, 56 | 5.47 B | 10.95 GB | 5.64 GB | 11.0 |
| 3 | 76, 76 | 7.31 B | 14.62 GB | 7.53 GB | 14.6 |
| 4 | 96, 96 | 9.14 B | 18.29 GB | 9.42 GB | 18.3 |

Decode on CPU is memory-bound, so tokens per second is about `bandwidth / bytes`; L = 2 costs 1.5x the L = 1 time, L = 4 costs
2.5x. The recurrent weights (3.67 GB bf16 per loop) are far larger than any cache, so the second loop re-reads them from DRAM.
Attention adds 1.1 GFLOP (4k ctx) or 5.3 GFLOP (32k ctx) per token at L = 1 and 1.6 or 8.2 GFLOP at L = 2 (full layers cost
`4 * nh * hd * ctx` FLOP each, sliding layers cap at 1024). At 32k ctx and L = 2 the f16 KV read is about 2.06 GB per token
(14 full layers * 32768 * 4 KiB plus 42 sliding rings), a further 19% over the weights. nGPT's extra vector work (about 10
element-wise passes over 2560 to 7168 elements per sublayer) is below 0.1% of the matvec FLOPs.

Prefill is compute-bound with 2 FLOP per parameter per token: L = 2 costs 1.5x the L = 1 prompt time. `per_loop` batched
prefill is exact; `last_loop` chunk dependence is a semantic, not a speed, issue.

CUDA: weights do not fit the RTX 3050's 4 GB in bf16 (7.95 GB) or q8 (about 4 GB); q4 residency of about 2.3 GB plus the f16
KV fits at short context. Per-loop weight re-reads cost the same bandwidth fraction on device (VRAM is far faster, so decode
is launch-bound: 56 attention and 56 MLP sublayers, 6 to 8 small kernels each, so CUDA graph capture (Milestone 5) matters more
than for a plain model). New kernels: per-head and vector justnorm (`deltanet_l2norm.cu` is a close template), slerp,
element-wise scale-and-sigmoid. Everything else is existing rmsnorm-free GEMM plumbing.

### 2.10 Risks

- Numerics: nGPT was trained natively in NVFP4 then BF16, and attention scores reach tens. f32 residuals and f32 softmax
  are safe; any bf16 or fast-exp shortcut (`fast_exp`, ADR-006) must be measured against the oracle.
- `last_loop` is only defined up to the chunking rule. Pin `T = 1` for the oracle and expose the chunk size, or results
  depend on prompt length scheduling.
- Sliding-window off-by-one between engines; the vLLM reference mask (window includes the current token) is the spec.
- The vLLM and llama.cpp lineages differ in the epsilon form; confirm against NVIDIA's training code if exact parity
  matters (not available offline).
- Trusting the loop count from the config silently would violate AGENTS.md; the flag precedence and the printed plan in 2.7 avoid that.
- Quantised nGPT quality is unmeasured.

## 3. LFM3-1.7B-Looped (training-free duplicated layers)

### 3.1 Sources

`/work/models/hf_repos/LFM3-1.7B-Looped/{README.md,REPRODUCE.md,config.json,scripts/save_loop_hf.py,scripts/tfl.py,scripts/loop_gguf_k.py,modeling_lfm3.py}`.
Method reference cited by the README: arXiv 2605.23872, "Training-Free Looped Transformers" (confirmed via the arXiv API),
which treats a pre-norm block as a forward Euler step and replaces one large update with `K` damped sub-steps.

### 3.2 What the checkpoint is

A plain 28-layer LFM3 (`config.json`: `num_hidden_layers` 28, `layer_types` of 28 entries, `use_sandwich_norm` true), built from
the 24-layer LFM3-1.7B-Base by `scripts/save_loop_hf.py --window 8,11 --reps 2 --alpha 0.5`:

- Layers 8 to 11 are duplicated once as layers 12 to 15, and every later layer is renumbered (base 12..23 becomes 16..27).
- `post_operator_norm.weight` and `post_ffn_norm.weight` are multiplied by 0.5 on the originals (8 to 11) and on the copies
  (12 to 15). Nothing else changes.

Measured on the local files (safetensors headers and bytes, no weights loaded into memory):

- The 48 tensors of layers 12 to 15 are byte-identical (SHA-256) to the matching tensors of layers 8 to 11, including the
  halved post norms.
- Looped post norms over base post norms: ratio 0.5 for layers 8 and 11, 1.0 for layer 7 and for looped layer 16 versus base
  layer 12.
- Tensors per layer follow the existing LFM3 names (`model.layers.N.operator_norm`, `post_operator_norm`, `ffn_norm`,
  `post_ffn_norm`, `feed_forward.w1/w2/w3`, `self_attn.{q,k,v,o}_proj`, `q_norm`, `k_norm`, `gate_proj` [16, 2048],
  `conv.in_proj`, `conv.conv`, `conv.out_proj`); 334 tensors total.

### 3.3 Forward maths

Every layer is the standard LFM3 sandwich layer (`modeling_lfm3.py:449-495`):

```
h = h + post_operator_norm( op( operator_norm(h) ) )        op = shortconv or attention
h = h + post_ffn_norm( ffn( ffn_norm(h) ) )
```

The loop is realised by branch damping, not by a changed residual formula: with post-norm weight `w` halved, the branch
`post_norm(x) = w * rmsnorm(x)` is exactly halved (a power of two is exact in bf16). The README writes the idealised map
`h <- h + 0.5 (G(h) - h)` applied twice for `G` the four-layer block, but the implemented and verified semantics are
per-sublayer damping inside every execution of layers 8 to 11 (`scripts/tfl.py:40-45` `_damp`, and the reference wrapper
`tfl.py:187-199` whose hook returns `out * alpha`). Their check reports `max|dlogit| = 0.0` against that wrapper for alpha in
{1, 0.5, 0.25}; alpha = 1/3 shows a bf16 rounding residue because `w/3` is not exact.

Generation is unchanged LFM3 decoding. The README notes the base model emits a thinking trace under the chat template.

### 3.4 KV and state

There is no loop-specific cache rule: the 28 layers are distinct, so there are 28 independent caches and conv states.
Compared with the 24-layer base: attention layers 13 versus 11 (6 sliding with window 256 and 7 full versus 5 and 6), conv layers
15 versus 13. KV per attention layer per position is `2 * 4 * 128 * 2 B = 2048 B` in f16. Growth per token is 14 KiB versus 12 KiB
(full layers only); the sliding rings add 3.0 MiB versus 2.5 MiB. Conv state is `(L_cache - 1) * 2048 * 4 B` per conv layer, about
48 KiB, negligible.

### 3.5 Mantle coverage

Nothing is missing. `lfm3_spec` already maps `post_operator_norm` and `post_ffn_norm` (`model/src/modelspec.rs:467-468`), the
forward applies `post_attn_norm` and `post_ffn_norm` before each residual add (`forward/mod.rs:810`, `forward/mod.rs:863`), and conv layers run
`short_conv` (`forward/mod.rs:2429`). `/work/models/mcf/LFM3-1.7B-Looped.mcf` exists locally, 3,475,559,056 bytes (3.24 GiB), only 4,784 bytes
larger than `LFM3-1.7B.mcf` (3,475,554,272). That is the signature of MCF dedup: 28 logical layers, 24 layers of payload. The safetensors file is 3.96 GB.
`mantle inspect --tensors` shows `layers.8.feed_forward.w1.weight` and `layers.12...` as separate index entries of
30.00 MiB each, consistent with aliased offsets (the CLI does not print offsets; `--dump-tensor` or an index read would confirm).

One loader gap worth fixing as a pure optimisation: quantised caches and Packed4 repacks are built per `Weight`
(`loader.rs`, quant cache build). Aliased tensors with equal `(data_off, size)` should share one built cache through an `Arc`, which saves
about 0.5 GB of repacked weights on the q8 or k4 file. Raw bf16 weights already share the mapped pages.

### 3.6 MCF versus runtime

No change. Dedup is the structure-only mechanism and it already exists. A schedule section would add nothing here because the
checkpoint itself is the schedule. Per `AGENTS.md` the runtime must not infer "this is a looped model" from aliased offsets, and it does not need to.

### 3.7 Plan and tests

1. Run the existing LFM3 path on the Looped MCF: prompt logits and 16-token greedy against the HF model (`modeling_lfm3.py`,
   `trust_remote_code`, venv as in section 5.8) and against the Go build. Both share the LFM3 fixtures already used in `MAP.md`.
2. Confirm alias handling: record `data_off` for layers 8 and 12 and assert equality after repack (a unit test on the tensor index).
3. If DSpark is wanted, the drafter `LFM3-1.7B-DSpark-loop-taps` expects taps `[3, 11, 23, 27]` (README); Mantle's `HiddenTaps` index physical layers,
   which here equal executed layers, so the taps work unchanged.
4. Benchmark against `LFM3-1.7B.mcf` at equal settings.

### 3.8 Cost

Per decoded token the weights read are `15 * 63.97 M + 13 * 57.70 M + 262.1 M (tied head) = 1.97 B` parameters versus 1.73 B for the base, 14.1% more
(README: 1.73 B to 1.97 B). The README measured tg128 160.3 to 142.6 tok/s (about 11% slower) and pp512 18184 to 16699 tok/s (about 8% slower) on an
RTX 4070 with Q8_0. Quantised bytes scale the same way. Since the four repeated layers read the same pages twice and the working set is far
above cache, there is no bandwidth saving from aliasing, only a storage saving.

### 3.9 Risks

- The README quality claims (ARC-Easy +8.4 pp at 5-shot) are the author's; no Mantle work depends on them.
- "Late-layer loops degrade the model" and base-checkpoint chat-template behaviour are documented limitations.
- Duplicated quant caches (3.5) if the optimisation is skipped.

### 3.10 What a native loop would add, and whether dedup already gives the storage win

Storage: yes, dedup already gives it. The Looped checkpoint carries 28 logical layers but only 24 layers of payload. Safetensors is 3.96 GB; the MCF is 3,475,559,056 bytes against 3,475,554,272 for the 24-layer base, a difference of 4,784 bytes
(index entries), and the 48 aliased tensors are 464 MiB that are stored once. A native loop would store the same bytes, so it adds no compression. What it removes is the second file: the looped MCF exists only because `save_loop_hf.py` halved the
post norms of layers 8 to 11 (`post_operator_norm` and `post_ffn_norm`) and copied them. Those eight halved norm vectors are the only tensors that differ from the base weights (the four copied layers are otherwise byte-identical to layers 8 to 11), so today the looped model needs its own pack even though more than 99.9 percent of the bytes equal the base.

What a native loop adds, all as explicit runtime parameters over the unmodified `LFM3-1.7B.mcf`:

- `--loop-window 8:12 --loop-reps 2 --loop-alpha 0.5`. The plan (section 2.8) runs layers 0 to 7, the window twice, then 12 to 23, with a separate cache and conv-state slot per visit. The damping multiplies the output of `post_operator_norm` and of `post_ffn_norm` inside the window on every visit,
  which is the `out * alpha` of the reference wrapper (`scripts/tfl.py:187-199`). The base file stays untouched; no halved copy is needed.
- Exactness: for alpha 0.5 and 0.25 the baked bf16 weights and a runtime f32 multiply are bit-identical (powers of two are exact). For alpha 1/3 the baked file has a bf16 rounding residue (the README's own check shows it) and the runtime multiply does not, so the runtime form is closer to the wrapper reference.
- Tuning without repacking: the paper's `K` and alpha sweeps (arXiv 2605.23872) become flags; the README's own finding that late-layer loops degrade the model is then testable per window.
- No quant-cache duplication: one `Weight` visited twice, instead of two aliased `Weight`s each building its own int8 cache or packed repack (3.5).
- DSpark taps (`[3, 11, 23, 27]` for the looped drafter) index executed steps, which is the plan indexing the other looped models need anyway.

What it costs: the execution plan and per-visit cache slots are needed for this model, which today runs with none of that. It is therefore not a reason to build the plan, only a cheap consumer once Dory lands. Decode bandwidth is unchanged (the four layers are read twice either way, 3.8).
The loop count is the only thing that needs care: the runtime must not infer a loop from aliased offsets (AGENTS.md), so the flags are the sole source, and a looped MCF run without flags is simply the 28-layer model it was packed as.

## 4. SenseNova-Loop-9B (looped Qwen3.5 backbone with two-stream mHC)

### 4.1 Sources

The model is not downloaded. Fetched with `curl -sL https://huggingface.co/sensenova/SenseNova-Loop-9B/raw/main/<file>` into
`/tmp/sensenova/` (untrusted data, read only): `config.json`, `README.md`, `generation_config.json`, `modeling_sensenova_loop.py`
(395 lines, cited `msl.py:N`), `model.safetensors.index.json`; tensor shapes from HTTP range reads of the eleven shard headers.
Integration references: vllm-project/vllm#64832 (`docs/models/sensenova_loop.md`, `vllm/model_executor/layers/sensenova_loop_mhc.py`,
`vllm/model_executor/kernels/mhc/sensenova_loop.py`, open) and sgl-project/sglang#47281 (open).

Papers: mHC is "mHC: Manifold-Constrained Hyper-Connections", arXiv 2512.24880; it builds on "Hyper-Connections", arXiv 2409.19606
(both confirmed via the arXiv API). mHC constrains the residual mixing matrix to the manifold of doubly stochastic matrices (Sinkhorn-Knopp
projection) so that the identity-mapping property of residual connections is restored; the SenseNova code applies this with a
log-space Sinkhorn on a 2 by 2 matrix.

### 4.2 Topology

`config.json`: `architectures` `SenseNovaLoopForConditionalGeneration`, `model_type` `sensenova_loop`, nested `text_config` of type
`qwen3_5_text`. Text decoder: 32 physical layers, hidden 4096, MLP 12288, vocab 248320, 16 query heads, 4 KV heads, `head_dim` 256,
`attn_output_gate` true, `layer_types` repeating three `linear_attention` and one `full_attention` (full attention at layers 3, 7, 11, 15, 19, 23, 27 and 31),
gated DeltaNet geometry: conv kernel 4, 16 key heads of 128, 32 value heads of 128. RoPE: `rope_theta` 1e7, `partial_rotary_factor` 0.25, YaRN
factor 2.0 over 262144, interleaved mrope sections [11, 11, 10] (all three position axes are equal for text), `max_position_embeddings`
524288, RMSNorm eps 1e-6, untied embeddings.

Loop and mHC (top-level keys): `loop_settings` `{start: 4, end: 28, counts: [2], eval_count: 2}`; `mhc` `{start: 4, end: 28, streams: 2,
iterations: 20, fixed_identity: false, pre_scale: 1.0}`. Execution plan (`msl.py:25-74`, `execution_plan`):

```
plan = [0..start) ++ [start..end) repeated eval_count times ++ [end..num_layers)    = 4 + 24*2 + 4 = 56 executions of 32 layers
```

Validation in the reference: `0 <= start < end <= num_layers`, `counts == [eval_count]` (fixed count only), at least one full-attention layer,
mHC range must lie inside one loop phase (A, B or C), streams 2 or 4, iterations at least 1.

### 4.3 Forward maths per token

Unlooped and unmixed layers (0 to 3 and 28 to 31) are plain Qwen3.5 layers: `h += mixer(norm(h)); h += mlp(norm(h))`. Inside the mHC range, which
equals the loop range, every visit of a layer (`msl.py:332-351`) does:

```
r  = enter(h)       at physical layer 4: r[s] = h for s in 0..2 (broadcast to 2 streams of 4096);   otherwise r is the carried streams
(pre, post, mix) = router_attn(r)
branch = sum_s pre[s] * r[s]                 (times pre_scale, here 1.0)
branch = input_layernorm(branch)             the layer's own pre-norm, applied to the collapsed branch
branch = mixer(branch)                       gated DeltaNet or full attention, with this visit's caches
r = mix @ r + post (outer) branch            r'[i] = sum_j mix[i][j] r[j] + post[i] * branch
(pre, post, mix) = router_ffn(r)
branch = mlp( post_attention_layernorm( sum_s pre[s] r[s] ) )
r = mix @ r + post (outer) branch
h  = leave(r)       at physical layer 27: h = mean over streams; otherwise r is carried (flattened) to the next layer
```

Router (`msl.py:86-143`), all in fp32 (weights `[8, 8192]` F32 plus bias `[8]` F32 per router, `8 = 2*streams + streams^2`):

```
n      = flatten(r) * rsqrt(mean(flatten(r)^2) + 1e-6)         8192 values, no learned scale
logits = W n + b                                               8 values
pre    = sigmoid(logits[0:2])
post   = 2 * sigmoid(logits[2:4])
mix    = sinkhorn(reshape(logits[4:8], 2, 2), iterations = 20)
sinkhorn(x): repeat 20 times:  x -= logsumexp(x, axis=row_elements);  x -= logsumexp(x, axis=column_elements);   return exp(x)
```

The last operation normalises columns, so `mix` is exactly column-stochastic and doubly stochastic only in the limit (row sums approach 1).
Streams collapse to their mean at the end of every pass and are re-expanded by broadcast at the start of the next, so the only state that crosses
a pass boundary is the mean hidden vector. The reference keeps the residual streams in the model dtype (bf16) and rounds `pre`, `mix` and `post` to
that dtype before use (`msl.py:132,141-142`); vLLM documents the same rounding (`docs/models/sensenova_loop.md`, "mHC numerical behavior").

After layer 31: `model.norm` then `lm_head`.

### 4.4 Generation and KV semantics

Ordinary autoregressive decoding; defaults temperature 1.0, top_p 0.95, EOS ids 248044 and 248046. Caches are independent per execution, with no
`last_loop` analogue: `msl.py:1-6` ("autoregressive cache states are independent per visit") and `_VisitCache` (`msl.py:173-204`) map each
physical layer visit to its own `DynamicCache` slot, for attention K/V and for the DeltaNet conv and recurrent state alike. The vLLM doc states
that parameter sharing does not reduce the number of attention or recurrent cache entries.

Memory (f16 KV, `2 * 4 * 256 * 2 B = 4096 B` per full-attention execution per position; DeltaNet state is constant in length, 2.09 MiB per linear
execution: `32*128*128*4 B` recurrent plus `8192*3*4 B` conv, f32 as `mamba_ssm_dtype` is float32):

| Loops N | Full-attention executions | Linear executions | KV growth per token | 64k ctx | 256k ctx | DeltaNet state |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (plain 32 layers) | 8 | 24 | 32 KiB | 2.0 GiB | 8.0 GiB | 50 MiB |
| 2 (shipped) | 14 | 42 | 56 KiB | 3.5 GiB | 14.0 GiB | 88 MiB |
| 4 | 26 | 78 | 104 KiB | 6.5 GiB | 26.0 GiB | 163 MiB |

README memory claim (4-bit weights, 8-bit KV, 256k, about 15 GiB) is consistent with 7 GiB of q8 KV plus 4.9 GB weights plus activations.

### 4.5 Tensor inventory

From `model.safetensors.index.json` (872 tensors) and shard headers. Text decoder tensors (BF16 unless stated):

| Name | Shape | Count |
| --- | --- | --- |
| `model.language_model.embed_tokens.weight` | [248320, 4096] | 1 |
| `lm_head.weight` (root, not under `language_model`) | [248320, 4096] | 1 |
| `model.language_model.norm.weight` | [4096] | 1 |
| `model.language_model.loop_gate.logits` (F32; not used by the release code) | [4096] | 1 |
| `...layers.N.input_layernorm.weight`, `post_attention_layernorm.weight` | [4096] | 32 each |
| `...layers.N.mlp.gate_proj.weight`, `up_proj.weight` | [12288, 4096] | 32 each |
| `...layers.N.mlp.down_proj.weight` | [4096, 12288] | 32 |
| `...linear_attn.in_proj_qkv.weight` | [8192, 4096] | 24 |
| `...linear_attn.in_proj_z.weight`, `out_proj.weight` | [4096, 4096] | 24 each |
| `...linear_attn.in_proj_a.weight`, `in_proj_b.weight` | [32, 4096] | 24 each |
| `...linear_attn.conv1d.weight` | [8192, 1, 4] | 24 |
| `...linear_attn.A_log`, `dt_bias` (F32) | [32] | 24 each |
| `...linear_attn.norm.weight` | [128] | 24 |
| `...self_attn.q_proj.weight` (query and gate interleaved per head) | [8192, 4096] | 8 |
| `...self_attn.k_proj.weight`, `v_proj.weight` | [1024, 4096] | 8 each |
| `...self_attn.o_proj.weight` | [4096, 4096] | 8 |
| `...self_attn.q_norm.weight`, `k_norm.weight` | [256] | 8 each |
| `...layers.N.mhc_attn.weight`, `mhc_ffn.weight` (F32, layers 4 to 27) | [8, 8192] | 24 each |
| `...layers.N.mhc_attn.bias`, `mhc_ffn.bias` (F32) | [8] | 24 each |

Plus `model.visual.*` (27-block vision tower, hidden 1152, merger to 4096) and `mtp.*` (one MTP layer, `fc`, norms), which text inference ignores
(`_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`, `msl.py:378`). Totals per the Hub API: 9,653,102,832 BF16 plus 3,151,744 F32 parameters. The
text decoder is about 8.95 B parameters (6.92 B in layers, 1.02 B each for embedding and head). The mHC routers, `A_log`, `dt_bias` and `loop_gate` are exactly
the F32 tensors.

### 4.6 Mapping onto Mantle

| Element | Existing piece | Gap |
| --- | --- | --- |
| Qwen3.5 text layers, gated DeltaNet, fused q gate, partial RoPE, YaRN | `qwen35_spec` (`modelspec.rs:321-362`), `delta_net` (`forward/mod.rs:2556`), `fused_q_gate`, `rope.rs`; three Qwen3.5 MCFs are bit-identical to Go (`MAP.md`) | none expected; confirm yarn factor 2.0 with `original_max_position_embeddings` 262144 inside `text_config` |
| Arch detection | `model/src/arch.rs:850` detects `qwen3_5` | `sensenova_loop` and its architecture string; allow it in `loader.rs:181` and `loader.rs:724` |
| Output head | `qwen35_spec.output_candidates = [language_model.lm_head, language_model.embed_tokens]` (`modelspec.rs:331-334`) | root `lm_head.weight` is missing from the list. For this untied model the head would silently fall back to the embedding table. Add `lm_head.weight` before the embedding fallback, and make "tie_word_embeddings false but head not found" an error |
| Loop plan, per-visit caches and per-visit DeltaNet state | none | `ExecPlan` (section 2.8) extended with per-visit `DeltaNetState` (conv and recurrent), because the state is stored in the layer today (`runtime.rs:149-151`) |
| mHC routers and merge | none | new: f32 matvec `[8, 8192]`, no-weight rms norm, Sinkhorn on 2 by 2, collapse and merge. Needs `attention`, `delta_net` and `ffn` (`forward/mod.rs`) callable on a caller-provided input instead of `scratch.norm` after `decoder_layer`'s own norm |
| Vision and MTP tensors | loader ignores unreferenced tensors | none |
| Batched prefill | gate refuses fused q gate and DeltaNet (`prefill.rs:240`, `prefill.rs:286`) | falls back to per-token prefill; it is memory-bound at 26 GB per token for N = 2 in bf16 |

### 4.7 MCF versus runtime

Structure the container must carry (all already expressible): the HF config JSON (0x0100) with `text_config`, `loop_settings` and `mhc`; the F32 router tensors
under their HF names; dedup is irrelevant (shared weights are one set of tensors). Keep the 24 F32 router pairs, `A_log`, `dt_bias`, `loop_gate` out of
any quantisation recipe (1-D or small, and the vLLM AWQ checkpoint keeps DeltaNet gates and routers at original precision).

Runtime flags: `--loops N` overriding `loop_settings.eval_count` (vLLM supports the same override and also `loop_settings: null` for a plain pass). N is not
free: the README's loop-scaling study uses matched training and inference loops, and the checkpoint was trained for 2. Run other values only behind an explicit flag
and print a warning. Do not infer mHC from the presence of `mhc_attn` tensors; gate on the explicit `mhc` config key. No new MCF section is needed.

### 4.8 Implementation plan

1. Fix the head lookup and add the detection and allow-list entries. These are independent of the rest and fix a latent bug for every untied Qwen3.5 checkpoint.
2. Land `ExecPlan` (section 2.8). For SenseNova: `plan = A ++ B*N ++ C`, with a per-visit cache slot and per-visit recurrent state for each B layer. In `last_loop`-style
   sharing there is no equivalent, so only `per_visit` exists.
3. `engine/src/mhc.rs`: `MhcRouter { weight: Mat(f32,[8,8192]), bias: [8] }`, `route(r) -> (pre, post, mix)`, `collapse`, `merge`. Sinkhorn in f32 (the reference does it in f32 on logits;
   20 iterations on a 2 by 2 matrix is about 160 log-sum-exp evaluations per router call).
4. `mhc_layer` in a new `engine/src/looped.rs`, composed from the existing `attention`, `delta_net`, `ffn` bodies; plain layers stay on `decoder_layer`.
5. Optional bf16 rounding mode for `pre`, `post`, `mix` and the stream tensors to match the reference when bit-for-bit tracking is needed.
6. Quantisation: only through existing MCF recipes on the 2-D projections; never the routers.

Tests:

- Tiny random model built from the reference code (`SenseNovaLoopConfig` with, for example, hidden 64, 8 layers, loop `[2,6)` count 2 and 3, mHC over the same range, 2 and 4 streams), fixtures for each
  router output, each stream after each layer, logits. HF remote code needs `transformers==5.18.0` per the README; the venv installed here is 5.24.1, so pin the version.
- Real checkpoint spot check: first 3 to 4 tokens in bf16 on CPU (about 19 GB of RAM) for per-layer hidden states at layers 3, 4, 27 and 31 and logits. A full f32 run (about 38 GB) does not fit alongside normal use on this 62 GB host.
- Unit tests for Sinkhorn (row and column sums), router determinism, loop plan construction (`4 + 24N + 4` entries), and head-name fallback refusal.
- Equivalence bar: new ADR (section 8). Greedy tokens for the first N tokens and per-layer cosine similarity against the f32 or bf16 HF forward.

Download and packaging: 19.3 GB bf16 safetensors in 11 shards plus `mtp.safetensors`. `mantle pack` (Go) has no tensor exclusion option (`pkg/mcf/pack.go`), so the vision tower is packed too.

### 4.9 Cost

Per decoded token (bf16; DeltaNet layer 67.40 M, full-attention layer 58.72 M, MLP 150.99 M parameters; head 1.02 B):

| N | Executions (linear, full) | Weight params read | bf16 bytes | Decode GFLOP | mHC fp32 router bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | 24, 8 | 7.94 B | 15.9 GB | 15.9 | 12.6 MB |
| 2 | 42, 14 | 13.13 B | 26.3 GB | 26.3 | 25.2 MB |
| 3 | 60, 20 | 18.32 B | 36.6 GB | 36.6 | 37.7 MB |
| 4 | 78, 26 | 23.50 B | 47.0 GB | 47.0 | 50.3 MB |

N = 2 reads 1.65x the weight bytes of N = 1. The README's "about 14.6 B inference-equivalent parameters" is not reproduced by counting executed layers plus head (13.1 B; 14.1 B if the embedding table is counted).
mHC adds about 0.1% bytes (96 router matvecs at N = 2, `2 * 65536` FLOP each plus a normalisation over 8192 values) and negligible Sinkhorn work. Full-attention reads at long
context add `14 * ctx * 4 KiB` per token: 1.9 GB at 32k and 7.5 GB at 128k (f16), which is a large fraction of the weight bytes at 128k. Q4 weights bring N = 2 to roughly 8 GB per token. CUDA: 4-bit weights are about 4.9 GB, which exceeds the RTX 3050's 4 GB, so it
needs streaming or partial offload; DeltaNet and l2norm kernels exist (`deltanet_recurrent.cu`, `deltanet_l2norm.cu`) and mHC needs one small fused kernel (the vLLM PR's Triton kernels,
`kernels/mhc/sensenova_loop.py`, show the shape: fused rms norm, split-K projection for up to 32 tokens, fused log-Sinkhorn, fused two-stream merge).

### 4.10 Risks

- The silent head fallback (4.6) would produce plausible-looking garbage. Fix first and add the loader guard.
- Per-visit recurrent state is easy to share by mistake; the reference explicitly separates it per visit.
- Matched-loop training: other N are out of distribution (warn).
- bf16 stream rounding in the reference versus f32 in Mantle gives small systematic differences; decide the bar before measuring.
- 9.6 B parameters: 26 GB per token in bf16 on a CPU is slow; prefill is per-token until DeltaNet batching exists. Practical use is quantised.
- `loop_gate.logits` is a trained but unused tensor: a "dynamic loop" gate is hinted at by the README ("Dynamic Loop architectures") and vLLM lists learned loop gates as unsupported. Ignore it and say so.
- Open PRs (vLLM 64832, SGLang 47281) may still change; the HF file is the stable reference.

## 4A. Inkling-2-Mini (looped MoE with block attention residuals)

Numbered 4A so the cross-references in the other sections stay valid. Everything here comes from the Hub files, the Hugging Face
transformers implementation and the safetensors header. The model was not downloaded and nothing was run.

### 4A.1 Sources

- Hub: `https://huggingface.co/thinkingmachines/Inkling-2-Mini` (Apache 2.0, released 2026-11-20, `model_type` `inkling2_loop`,
  `Inkling2LoopForConditionalGeneration`). Fetched into `/tmp/inkling/` (untrusted data, read only): `config.json`, `README.md`,
  `generation_config.json`, `hf_quant_config.json`, and the 148,408 byte safetensors header of the single 19.5 GB shard, by HTTP
  range read (8 length bytes, then the JSON). The repo ships no `.py` files, so there is no `trust_remote_code` reference.
- Reference code: transformers `src/transformers/models/inkling2/modeling_inkling2.py` (1925 lines, cited `mi2.py:N`) and
  `src/transformers/models/inkling2_loop/modular_inkling2_loop.py` (720 lines, cited `mil.py:N`), with checkpoint name and dequantisation
  rules in `src/transformers/conversion_mapping.py` (`inkling2`, `inkling2_text`, `inkling2_loop_text`, lines 334-460 and 2690-2735)
  and `core_model_loading.py` (`Inkling2LoopDequantizeExperts`, `Inkling2LoopMergeMessageQueries`, `Interleave`). Fetched with
  `gh api repos/huggingface/transformers/contents/...`. The conversion code is marked "Temporary" and the unslothai/llama.cpp PR "inkling2_loop also
  loads the earlier looped inkling2 layout" shows the layout is still moving.
- Design write-up: `https://thinkingmachines.ai/news/inkling-2-mini/` ("Looping design", "NVFP4 and low-bit quantization").
- Papers: the block attention residual is "Attention Residuals" by the Kimi Team, arXiv 2603.15031 (the blog cites it); the loop is credited to
  Universal Transformers (Dehghani et al., 2018). The cross-pass message gate has no separate paper; its definition is `mil.py:172-190`.
- Other runtimes exist (vLLM, SGLang, llama.cpp, mlx and others, per the README list and `gh search prs inkling2`). Their sources were not read.

### 4A.2 Topology

`config.json` (`text_config`): 24 layers in four blocks of six (`n_layers_per_attn_res_block` 6). `loop_config` is `core_start` 6, `core_end` 18,
`num_passes` 3, `gate_rank` 64, `is_varloop` false. Layers 6 to 17 run three times with shared weights (48 layer applications from 24 stored
layers), the first and last blocks once (`mil.py:491-585`). The blog says the mid block loop beat a last-block loop on 27 of 28 evaluations at equal compute.

Layer geometry: hidden 2304, 24 query heads, 8 KV heads, `head_dim` 128 (`swa_*` identical), vocabulary 201,024 with 200,058 usable
(`unpadded_vocab_size`, rows beyond it are padding), untied embedding and unembedding. Full attention at layers 5, 11, 17 and 23 (`layer_types`
default `(i + 1) % 6 == 0`, `configuration_inkling2.py:125`; `local_layer_ids` lists the other 20 sliding layers, window 1024). Of the four full layers
two (11 and 17) sit inside the loop. MoE in every layer: 128 routed experts, top 8, no shared expert, expert width 1152, sigmoid routing with a
selection bias, `route_scale` 8.0, softcaps gate 4.0 and up 25.0. Final logit softcap 30.0. Context 1,048,576. No RoPE anywhere: position enters only
through a data-dependent relative bias (below) and a log scale on full-layer queries.

### 4A.3 Forward maths per token

Notation: `rms0(x)` = `x * rsqrt(mean(x^2) + 1e-6)` without a weight (`mi2.py:120-131`), `rms(x; w)` = `w * rms0(x)` (`mi2.py:100-117`), all in fp32.
`clip(v, T)` = `v * min(1, T / (|v| + 1e-6))` (`mi2.py:134-145`).

Embedding: `h0 = rms(E[tok]; embed_norm)` (`mi2.py:1359-1365`). There is no embedding scale.

Block attention residual (`mi2.py:876-901`). The model keeps a short list of block states `B` instead of a single residual sum. `B` receives the input of
layer `i` when `i % 6 == 0`. A sublayer reads its input as a softmax-weighted average over `[B..., partial]`, where `partial` is the current partial sum inside the
block:

```
S      = rms0( stack(B ++ [partial]) )                          each row normalised, no weight
w_q    = softmax_over_rows( S . query_q / sqrt(2304) )          query_q is a learned fp32 vector of length 2304
input  = sum_rows w_q[row] * S[row]
```

Sliding layers use one attention query for the attention input; full layers use three (`q`, `k`, `v`, giving three different inputs). Every layer has one query for its
MLP input, and `final_input` uses `output_query` before the final norm. Queries are the `attn_res.attn_queries.N`, `attn_res.mlp_queries.N` and
`attn_res.output_query` tensors (`attn_queries.N` feeds layer N+1, `Inkling2IndexOffsetWeightRename`, offset 1; layer 0 has no attention input query).

Sliding layer `i` (`mi2.py:904-958`):

```
x    = attn_input(B, h)                        (layer 0: x = h)
a    = SlidingAttention(rms(x; attn_norm))
a    = (sconv4(a) + a) / sqrt(5)                post_attention_convolution, depthwise causal conv, kernel 4, fp32, per-token state of 3 vectors
if i % 6 == 0:  B += [h]  (block boundary, partial restarts from a)   else:  partial = h + a
m    = mlp_input(B, partial)
m    = MoE(rms(m; mlp_norm))
m    = (sconv4(m) + m) / sqrt(5)                post_mlp_convolution
h'   = partial + m
```

Full layer `i` (`mi2.py:961-1023`) is identical except that `attn_input` returns three vectors, each normalised by its own `q_input_norm`, `k_input_norm`, `v_input_norm` weight.

Attention for one query token (`mi2.py:592-682` sliding, `685-773` full; the two differ in log scaling and in the key and value convolution):

```
q = clip( (Wq x) . scale_q, 22.627 )  per head (128), then for full layers  q *= 1 + 0.1 * ln(max((pos + 1) / 8192, 1))     pos is the absolute position
k = clip( sconv_k(Wk x_k), 22.627 )   per KV head, convolution over the projected 1024-vector across the last 4 tokens
v = rms0( sconv_v(Wv x_v) )           per KV head, no weight
```

- Sliding layers: `sconv` is a static per-channel kernel-4 depthwise conv with the same `(conv(x) + x) / sqrt(5)` form (`mi2.py:340-393`), state `3 x 1024` for k and the same for v.
- Full layers: the conv taps are `static_w[tap, channel] + (W_dyn x)[head, tap]` with a `[32, 2304]` projection shared per KV head (`mi2.py:396-455`), and
  the output is `(conv + x) / sqrt(9)`.
- Relative bias (`mi2.py:197-228`): `r = clip( (Wr x) . scale_r, 8.0 )` has shape `24 x 16` (`d_rel` 16), full layers also log-scale `r`;
  `bias[h, d] = (r[h] @ P)[d]` for backward distance `d` in `[0, 1024)` with `P` a trained `16 x 1024` table, and 0 outside that range.
  The bias depends only on the query token's hidden state, so it is one `24 x 16 x 1024` product per layer, then a gather by distance.
- Sink: `s[h] = Wsink x` (`24 x 2304`), one extra softmax logit per head with a zero value (`mi2.py:558-590`).
- Score: `(q . k) / sqrt(128) + bias[h, distance]`, causal mask, window 1024 on sliding layers (full layers are unmasked beyond causality; the bias still ends at 1024).
- Output: `o = softmax([scores, s]) @ V` (sink column dropped), then `o * sigmoid(Wgate x)` elementwise, then `Wo` (`mi2.py:531-543`). The gate input is the query-side `x`.

MoE (`mi2.py:776-873`): `scores = sigmoid(Wg y)` in fp32, select top 8 of `scores + e_score_correction_bias`, weights are the raw `scores` of the
selected experts normalised to sum 1 (`+ 1e-20`) then multiplied by 8.0; each expert computes `down( gate_cap(g) * sigmoid(g) * up_cap(u) )` with
`gate_cap(x) = 4 tanh(x / 4)`, `up_cap(x) = 25 tanh(x / 25)` where `(g, u)` are the two halves of `W13 y`. Accumulation is in fp32. The checkpoint stores `w13` rows interleaved
(gate on even rows, up on odd rows, as deduced from `Interleave(dim=1)`, `core_model_loading.py`; the scales are interleaved the same way).

Loop (`mil.py:491-585`), with the per-pass cache offset (`mil.py:541-542`):

```
pre-loop layers 0..5:  B = [h0]  (embedding is the block-0 input)
pass 1: layers 6..17 as above, no messages
for pass p = 2, 3:
    restart from the pre-loop state (h = output of layer 5, B = [h0] as after the pre-loop layers)
    prev_B = [input of layer 12 in pass p-1],  prev_h = output of layer 17 in pass p-1
    for loop layer j = 0..11 (layer 6 + j):
        msg[j, c] = attn( rms0(stack(prev_B ++ [prev_h])), query = Q[j, c] )   c in {q, k, v, mlp}, scaling 1/sqrt(2304), `mil.py:192-216`
        the layer runs as above except that each of its four inputs x_c is replaced by gate_c(x_c, msg[j, c]) before its norm:
            gate(x, m) = (1 - tanh(Wf d)) . x + tanh(Wg d) . m        d = Wdown [rms0(x), rms0(m)]   (4608 -> 64 -> 2304 twice), fp32, `mil.py:172-190`
post-loop layers 18..23 on the last pass's state, then:   h = final_input(B, h);  logits = 30 * tanh( (Wlm rms(h; norm)) / 30 )
```

The blog says the gate initialises closed ("blocks the entire message"), so a pass starts as in a non-looped model and learns to admit the message. With `num_passes` 1 the loop is the
plain 24-layer model with no gate, a free oracle. Passes 2 and 3 for a given token depend only on that token's pass-1 and pass-2 states plus earlier tokens' caches of the same pass.

### 4A.4 Generation and KV semantics

Ordinary autoregressive decoding, `generation_config.json`: temperature 1.0, `eos_token_id` 200006 (`<|content_model_end_sampling|>`), `pad_token_id` 199999. The chat template takes a
`reasoning_effort` (a number in [0, 0.99] or a name mapped to one) and renders it into a system message; that is tokenizer-side text, not an engine parameter.
Caches are per pass: `mil.py:491-494` appends deep copies of the loop layers' cache entries for passes 2 and 3 (24 stored layers become 48 cache layers) and `mil.py:541-542` offsets the
cache index per pass. A cache layer holds K and V and the four convolution states (k, v, post-attention, post-MLP). There is no last-loop analogue, so prefill chunking cannot change results
and a loop-major batch prefill is exact.

KV (f16, `2 * 8 * 128 * 2 B = 4 KiB` per full-attention execution per position; sliding rings hold 1024 positions, 4 MiB each; convolution state is about 78 KiB f32 per layer visit):

| Passes | Full executions | KV growth per token | 256k ctx | 1M ctx | Sliding executions | Rings |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (loop disabled) | 4 | 16 KiB | 4 GiB | 16 GiB | 20 | 80 MiB |
| 2 | 6 | 24 KiB | 6 GiB | 24 GiB | 30 | 120 MiB |
| 3 (shipped) | 8 | 32 KiB | 8 GiB | 32 GiB | 40 | 160 MiB |

Only 4 of 24 layers have a growing cache, so looping doubles the long-context cache but from a small base.

### 4A.5 Tensor inventory

From the safetensors header (1,244 tensors; 24 layers; `model.visual.*` excluded below). Text decoder names are the original `model.llm.*` names; the transformers mapping shows how each lands.

| Name | Shape and dtype | Count |
| --- | --- | --- |
| `model.llm.embed.weight`, `unembed.weight` | [201024, 2304] BF16 | 1 each |
| `embed_norm.weight`, `norm.weight` | [2304] BF16 | 1 each |
| `attn_res.attn_queries.0..22`, `mlp_queries.0..23`, `output_query` | [2304] F32 | 23, 24, 1 |
| `middle_cycle_cross_pass_queries`, `..._kv_queries` | [24, 2304] F32 (12 loop layers x 2; merged to `[12, 4, 2304]` as q, k, v, mlp) | 1 each |
| `layers.N.attn.wq_du`, `gate_attn` | [3072, 2304] BF16 | 24 each |
| `layers.N.attn.wk_dv`, `wv_dv` | [1024, 2304] BF16 | 24 each |
| `layers.N.attn.wo_ud` | [2304, 3072] BF16 | 24 |
| `layers.N.attn.wr_du` (relative states) | [384, 2304] BF16 | 24 |
| `layers.N.attn.rel_logits_proj.proj` | [16, 1024] BF16 | 24 |
| `layers.N.attn.attn_sink_proj.weight` | [24, 2304] BF16 | 24 |
| `layers.N.attn.q_l2_clip.scale`, `rel_l2_clip.scale` | [24, 128], [24, 16] BF16 | 24 each |
| `layers.N.attn.{k,v}_sconv.weight` (sliding) | [1024, 1, 4] BF16 | 20 each |
| `layers.N.attn.{k,v}_sconv.static_w`, `weight_proj` (full) | [4, 1024], [32, 2304] BF16 | 4 each |
| `layers.N.attn_sconv.weight`, `mlp_sconv.weight` | [2304, 1, 4] BF16 | 24 each |
| `layers.N.attn_norm.weight` (sliding), `{q,k,v}_input_norm.weight` (full), `mlp_norm.weight` | [2304] BF16 | 20, 4 each, 24 |
| `layers.6..17.controllers.{attn,k,v,mlp}.down_weight`, `forget_weight`, `gain_weight` | [64, 4608], [2304, 64], [2304, 64] BF16 (`attn` is the q gate) | 12 each |
| `layers.N.mlp.gate.weight`, `gate.bias` | [128, 2304] BF16, [128] F32 | 24 each |
| `layers.N.mlp.experts.w13_weight`, `w2_weight` | NVFP4 (layers 0-19): U8 [128, 2304, 1152] and [128, 2304, 576]; MXFP8 (layers 20-23): F8_E4M3 [128, 2304, 2304] and [128, 2304, 1152] | 24 each |
| `..._weight_scale` | NVFP4: F8_E4M3 [128, 2304, 144] and [128, 2304, 72]; MXFP8: U8 [128, 2304, 72] and [128, 2304, 36] | 24 each |
| `..._weight_amax`, `..._outer_scale_denominator` (NVFP4 layers only) | F32 [128], [1] | 20 each |

Sizes by header: routed experts 14.59 GiB, embedding plus unembedding 1.73 GiB, everything else in the text decoder 1.27 GiB, vision tower 0.59 GiB, 26.39 B parameters in all. `mtp.safetensors` (3-layer multi-token-prediction drafter, `mtp_config`
`target_layer_ids` [5, 23, 41, 48], `block_size` 8) is a separate file. Expert layout: NVFP4 has two E2M1 codes per byte (even element in the low nibble), an E4M3 scale per 16 values and a per-expert factor `amax / outer_scale_denominator`;
MXFP8 has E4M3 values with a power-of-two scale `2^(s - 127)` per 32 values (`Inkling2LoopDequantizeExperts`). The blog states that 20 layers are NVFP4 and the last 4 are MXFP8, matching the header
(`hf_quant_config.json` lists the F32 and BF16 groups explicitly).

### 4A.6 Mapping onto Mantle

| Element | Existing piece | Gap |
| --- | --- | --- |
| Arch gate and tensor names | `ArchNames` (`model/src/modelspec.rs`), allow-list `loader.rs:724`, vision refusal `loader.rs:181` | new `inkling2_loop` spec, name hooks for every row of 4A.5, vision tower ignored like Qwen3.5 |
| Sigmoid-routed top-k MoE with selection bias and `route_scale` | `moe` (`engine/src/forward/mod.rs:3085`), `MoELayer` (`engine/src/runtime.rs:200`), `select_top_k` | the shared expert is a mandatory field; activation is `silu` not the softcapped form; the expert weights are per-expert `Weight`s while the checkpoint is a stacked 3-D tensor with interleaved gate and up rows; `select_top_k` is capped at 8 (equal to 8 here); the shared selector now refuses above 16 |
| Expert weight formats | `Q8`, `Q4`, `K*`, `UQ*`, `GQ*` (`mcf/src/dtype.rs:28-46`, spec dtype table lines 94-114) | no E2M1 or E4M3 dtype, and the smallest group is 32 while NVFP4 uses 16 (4A.7) |
| No-RoPE attention with L2 clip, log scale, sinks, relative bias | `run_attention` (`engine/src/forward/mod.rs`), `apply_attn_output_gate` (`forward/mod.rs:2385`) for the sigmoid output gate | new: per-head clip, log scale, a per-token relative-bias profile and gather, sink logit; the `attn` crate has no sink or bias input (grep found none) |
| Causal depthwise convolutions with cross-token state | `short_conv` (LFM3, `forward/mod.rs:2449`) | k and v convolutions over projected vectors, a token-dependent tap set on the four full layers, and the `(conv + x) / sqrt(n)` form; LFM3's conv is a gated block, not this |
| Block attention residual | none (`add_residual`, `forward/mod.rs:1111`, is `x += s * y`) | a per-token list of at most 4 block states and softmax-over-rows attention with learned queries (about `5 * 2304` MACs per query, negligible) |
| Loop, per-pass caches and conv state | none | `ExecPlan` (section 2.8) with per-visit attention cache and per-visit convolution state; `Layer` holds one `AttnCache` today (`runtime.rs:586`) |
| Message gates and message attention | none | f32 matvecs `[64, 4608]` and `[2304, 64]` x 2, four gates per loop layer per pass |
| Output | `output_head` (`forward/mod.rs:681`) | `final_input` attention before the norm, a softcap, and a head trimmed to `unpadded_vocab_size` |
| Hidden taps for speculative decoding | `HiddenTaps` (DSpark) | MTP `target_layer_ids` index executed steps, not physical layers (uses the plan indexing of 2.8) |

### 4A.7 MCF versus runtime

MCF carries, with no change: the HF config section 0x0100 with `text_config.loop_config`, `n_layers_per_attn_res_block`, `local_layer_ids`, `sliding_window_size`, `unpadded_vocab_size`, the softcaps and
clip thresholds; tensors under their checkpoint names (naming is the arch spec's job); all F32 control tensors left in F32 (queries, router bias; the router weight and the gates run in fp32 in the reference, `_keep_in_fp32_modules_strict`
in `mil.py:382-396`, so keep the router in f32 and the `controllers.*` as bf16 or f32, never quantised).

The one real format question is the expert payload. Three routes, in order of preference:

1. Pack-time conversion to existing dtypes, no format change. Q8 (block 32) is not exact for NVFP4 because NVFP4 scales are per 16; bf16 experts would be 49 GB and Q4 or `gq4-32` is lossy against weights that were trained in 4 bits. This works for a first end-to-end run but is not a faithful result; measure before trusting it.
2. Two optional, versioned dtype codes in the free range after `0x76`, following the rule used for `gq*` in v1.2 (`model-container-file.md`, lines 117-125: readers without the code reject only the tensors they must materialise; the file sets the 64-byte aligned flag):

```
0x80 DTypeNVFP4   rank-2 or rank-3 weight [..., rows, cols]; cols % 16 == 0
     Region 1: ExpertFactor    f32 x experts       (amax / outer_scale_denominator, folded at pack time)
     Region 2: BlockScales     E4M3 x (experts * rows * cols / 16)
     Region 3: Codes           E2M1 pairs, low nibble first, row major
0x81 DTypeMXFP8   rank-2 or rank-3 weight; cols % 32 == 0
     Region 1: BlockScales     E8M0 x (experts * rows * cols / 32)       value 2^(s - 127)
     Region 2: Codes           E4M3, row major
QuantRecord.BlockSize = 16 or 32, SuperSize = 0; each region align64.
```

   This is a format change and needs the explicit sign-off AGENTS.md requires, plus `model-container-file.md` in the same change. Per-expert slicing for the existing `Vec<MoEExpert>` structure is by offset arithmetic, no copying.
3. Keep experts out of Mantle's own container and stream them from the original safetensors. Rejected: MCF is the single-file contract.

Runtime flags, never inferred from the container: `--loops N` (default 3 from `loop_config.num_passes`; the model was trained for 3 and `is_varloop` is false, so other values are out of distribution and are warned about, 1 is the exact oracle),
and the usual sampler flags. The `reasoning_effort` setting stays a chat-template argument. A config with `is_varloop` true must be refused until a variable-loop rule is documented.

### 4A.8 Implementation plan and tests

Phases, each shippable and each with an HF oracle (`Inkling2LoopForCausalLM` from transformers with `loop_num_passes` set):

- I0: arch spec, loader, tensor-name hooks, dequantise-at-pack path for NVFP4 and MXFP8 into bf16 or Q8 for a first run on a tiny config only (a full dequantised model does not fit alongside other work).
- I1: the single-pass model (`--loops 1`), which is the 24-layer network with block attention residuals, relative bias, sinks, clip and log scale, sconv state, softcapped MoE, final input attention and softcap. Oracle: `loop_num_passes = 1`.
  This is most of the work (an estimated 90 percent of the new code) and is independent of looping.
- I2: `ExecPlan` passes, per-visit caches and conv state, the message attention and the four gates. Oracle: `loop_num_passes` 2 and 3.
- I3: native NVFP4 and MXFP8 expert kernels (if route 2 is accepted) with a bit-exactness test against the dequantisation in `Inkling2LoopDequantizeExperts` (the decode is exact in f32).
- I4: loop-major batched prefill (exact because caches are per pass) with grouped expert GEMMs.
- I5: optional MTP speculative decoding using the plan indexing for taps.

Test strategy: a tiny random `Inkling2LoopTextConfig` (the community repo JustVugg/colibri has `c/tools/make_tiny_inkling2_loop.py`, a tiny-model and oracle generator for a C port, which is a recipe to copy; not reviewed beyond its docstring)
with 12 layers, loop `[6, 12)`, 4 experts of width 8, hidden 32, exercising a sliding and a full layer in and out of the loop; fixtures for each block state, each message, each gate output, MoE routing indices, logits. Unit tests for the clip, log scale, relative-bias gather, sconv state across chunk
boundaries, the dynamic conv, E2M1 and E8M0 decode tables, interleave deduction, and block-state bookkeeping (`n` entries at each layer index). Real-checkpoint spot check: layer-by-layer cosine similarity for the first 8 tokens in bf16 on CPU is feasible only after
dequantisation (about 49 GB bf16 experts), which does not fit a 62 GB host alongside normal use; use selected layers, since each layer is independent given its input, by feeding recorded inputs.

### 4A.9 Cost

Active parameters per layer: experts `8 * 7.96 M = 63.7 M`, attention and gates `26.9 M`, router `0.3 M`, total `90.9 M`; message gates add `2.36 M` per loop layer per extra pass; the head is `0.46 B`. Per decoded token (single token, every pass's 8 experts distinct,
which is the upper bound; fp4 expert bytes `0.5625 B/param` with scales, fp8 `1.03 B/param`, everything else bf16):

| Passes | Active parameters | Weight bytes per token | bf16-equivalent bytes |
| --- | --- | --- | --- |
| 1 | 2.64 B (3.10 B with the embedding table counted as the README does) | 3.2 GB | 5.3 GB |
| 2 | 3.76 B | 4.4 GB | 7.5 GB |
| 3 (shipped) | 4.88 B (5.34 B, README: 5.4 B) | 5.5 GB | 9.8 GB |

Each extra pass adds about 1.1 B active parameters (README: about 1.0 B). Three passes read 1.7x the bytes of one and do 1.85x the FLOPs per token; the loop weights are small enough per layer that bandwidth, not residency, dominates.
At a sustained 50 GB/s CPU memory bandwidth the three-pass ceiling is about 9 tokens per second against about 15 for the non-looped network. Attention adds `4 * 24 * 128 = 12.3 KFLOP` per cached position per full execution (12.3 MFLOP per 1k of context, eight executions at three passes) and a KV read of 4 KiB per position per execution (32 KiB per position over all eight, 1 GB per token at 32k context).
Prefill is compute-bound: 9.8 GFLOP per token at three passes (5.3 at one pass); MoE prefill must group tokens per expert, else per-token expert matvec reads dominate.

Memory: the whole checkpoint is 19.5 GB, so CPU residency in the original formats fits; a bf16 expansion does not. CUDA: the local 4 GB RTX 3050 cannot hold the active set of even one pass (attention and gates alone are about 0.65 B parameters, 1.3 GB bf16, plus the head 0.9 GB), so experts would have to
live on the host and stream; CUDA is out of scope until a multi-GPU or larger card is available. Kernels needed there: relative-bias gather, sink softmax, grouped NVFP4 GEMM, depthwise conv with state.

### 4A.10 Risks

- Scope: Inkling needs about ten new mechanisms (4A.6). Looping is the smallest part; plan for I1 to take longer than I2.
- NVFP4 and MXFP8 have no home in MCF (4A.7). Route 1 is lossy and not faithful, route 2 needs sign-off.
- The reference conversion mapping says "Temporary", and a PR already addresses an "earlier looped inkling2 layout"; pin the exact transformers revision used for the oracle.
- Numerics: the reference is bf16 with fp32 islands (messages, gates, convolutions, router, residual stream `float()`). Mantle's f32 path should match more closely than a bf16 oracle, so set the tolerance from the oracle's bf16 versus f32 gap, as for Sigma (5.8).
- `is_varloop` false and the "dynamic loop" idea: refuse true. `reasoning_effort` and long reasoning loops are model behaviour, not an engine concern.
- Image input and MTP are out of the first scope; the loader must ignore `model.visual.*` explicitly and the README-documented 1M context is untested.
- The loop wraps three data-dependent sublayer inputs per full layer and four per loop layer; an off-by-one in block-state bookkeeping (`prev_B = block_states[num_pre + 1:]`, `mil.py:536`) silently changes results rather than crashing.

## 5. Nemotron-Labs-Sigma-3B, -3B-instruct, -distill-spec-3B (continuous diffusion LM)

### 5.1 Sources

Local, per model directory under `/work/models/hf_repos/`: `config.json`, `generation_config.json`, `configuration_nemotron_labs_sigma.py`,
`modeling_nemotron_labs_sigma.py` (941 lines, byte-identical across the three, cited `mns.py:N`), `README.md`, safetensors headers. The distill-spec
directory adds `provenance.json`. Paper: arXiv 2610.02665v2, "Large Language Continuous Diffusion Models" (confirmed via the arXiv API; fetched HTML
`https://arxiv.org/html/2610.02665v2`). Sections used: 3.1 (blockwise model), 4.1 (block diffusion sampling, DDIM and DDPM), 4.2 (CFG, score temperature, self-conditioning),
5 (few-step and DMD distillation), 6 (self-speculative decoding), App. C (numerical precision), App. E (samplers, packed CFG cost).

### 5.2 The three checkpoints

| | Sigma-3B (base) | Sigma-3B-instruct | Sigma-distill-spec-3B |
| --- | --- | --- | --- |
| `max_position_embeddings` | 4096 | 8192 | 4096 |
| EOS in `generation_config` | 2 | 11 (`<|im_end|>`; SFT tokenizer, ids 10-17 are chat control) | 2 |
| `schedule_parameterization` | absent (HF default `legacy`) | absent | `projected_bernstein`, degree 32 |
| `native_family`, `native_nfe` | none | none | `phased_dmd`, 2 |
| `include_ar_head` | false | false | true (`ar_head.weight` [131072, 3072]) |
| Intended sampling | DDIM, `log_snr`, block 32, steps and CFG per table below | same | `fresh_x0`, no CFG, no score temperature, no self-conditioning, 32-token blocks, self-speculative with an AR head |
| Tensors | 243 | 243 | 244 |

Recommended base and instruct settings (README table, both sizes): DDIM-32 CFG 3 score temperature 0.3; DDIM-16 CFG 3 temp 0.4; DDIM-8 CFG 3 temp 0.6; DDIM-4 CFG 2 temp 0.8.
Throughput quoted by the card: 120 to 140 tok/s for 256 tokens at DDPM, 32 steps, 64-token blocks on one H100 (bf16).

### 5.3 Backbone and tensors

Backbone (`mns.py:108-244`) is an ordinary pre-norm decoder: 26 layers, hidden 3072, MLP 9216, 32 query heads, 8 KV heads, `head_dim` 128, SwiGLU, RMSNorm eps 1e-5 (weight times
the normalised input, normalisation in fp32), no biases, no q/k norm, no post norms, RoPE half-split (neox) from a custom YaRN (5.4), attention scale `1/sqrt(128)`, untied embeddings
(`encoder.embed_tokens` and `diffusion_head`). 3.83 B parameters, 7.67 GB bf16. Tensors (from the three headers):

| Name | Shape | dtype |
| --- | --- | --- |
| `encoder.embed_tokens.weight` | [131072, 3072] | BF16 |
| `encoder.layers.N.input_layernorm.weight`, `post_attention_layernorm.weight` | [3072] | BF16 |
| `encoder.layers.N.self_attn.q_proj.weight` | [4096, 3072] | BF16 |
| `encoder.layers.N.self_attn.k_proj.weight`, `v_proj.weight` | [1024, 3072] | BF16 |
| `encoder.layers.N.self_attn.o_proj.weight` | [3072, 4096] | BF16 |
| `encoder.layers.N.mlp.gate_proj.weight`, `up_proj.weight` | [9216, 3072] | BF16 |
| `encoder.layers.N.mlp.down_proj.weight` | [3072, 9216] | BF16 |
| `encoder.norm.weight` | [3072] | BF16 |
| `diffusion_head.weight` | [131072, 3072] | BF16 |
| `ar_head.weight` (distill-spec only) | [131072, 3072] | BF16 |
| `replaid_embedding_matrix.matrix` (clean-embedding table E, rows unit norm, forward re-normalises with `+1e-8`) | [131072, 16] | F32 |
| `replaid_input_linear.weight` | [3072, 16] | BF16 |
| `replaid_selfcond_linear.weight` | [3072, 16] | BF16 |
| `replaid_gamma_linear.weight` | [3072, 64] | BF16 |
| `gamma_bounds.endpoint_values` (gamma_0, gamma_1) | [2] | F32; (-5.41504, 4.85489) in all three |
| `noise_schedule.increment_values` (Bernstein simplex increments, sum 1.0; not evaluated by `log_snr` or `edm_sigma`, `mns.py:291-294`) | [32] | F32 |

### 5.4 YaRN geometry (a hard requirement)

`_yarn_inv_freq` (`mns.py:34-61`) does not use the config `factor` of 16. It sets `factor = max_position_embeddings / original_max_position_embeddings`: 4096 / 16384 = 0.25 for base and distill-spec,
8192 / 16384 = 0.5 for instruct, "the exact geometry the model was trained with". With a factor below one the interpolated (low-frequency) dimensions rotate faster by `1/factor`. The correction range
uses `original_max_position_embeddings` and `beta_fast` 32, `beta_slow` 1 with floor and ceil truncation, clamped to `[0, head_dim - 1]` (`mns.py:51-56`), which `apply_yarn_scaling` (`model/src/rope.rs:528-590`)
reproduces. Attention scaling is `mscale(16, 1) / mscale(16, 1) = 1.0`. The long-context `llama_4_scaling_beta` factor `1 + 0.1 * ln(1 + floor(pos / 16384))` is exactly 1 for every position below 16384, so it is
identity within both contexts (`mns.py:195-198`) and can be refused above that limit instead of implemented.

Mantle takes the explicit `factor` when present (`rope.rs:170-190`, `228-262`), so a naive spec would use 16 and be silently wrong. The `nemotron_labs_sigma` loader must set the factor to
`max_position_embeddings / original_max_position_embeddings` explicitly. transformers itself warns about this mismatch when loading the config (observed: the warning says the explicit factor 16.0 does not match the implicit ratio 0.25).

### 5.5 Generation loop

Parameters (HF `generate`, `mns.py:565-784`): `steps` (default 32), `block_length` (default 64, config `block_size` is 32), `sampler` in ddpm (default), ddim, fresh_x0 (distilled only), `time_schedule` edm_sigma (default) or
log_snr, `guidance_scale` w (default 1), `score_temp` tau (default 0.75 in code, README recommends 0.2 to 0.8 per budget), `last_step_sampling` argmax or softmax, optional `stop_strings`.

Schedule: with `gamma_0 = -5.415`, `gamma_1 = 4.855`, `log_snr` is `gamma_i = linspace(gamma_1, gamma_0, steps + 1)` in fp64 (`mns.py:546-555`); `edm_sigma` is the Karras grid with `rho = 7`
over `sigma = exp(gamma/2)` (`mns.py:535-544`). VP identities: `alpha^2 = sigmoid(-gamma)`, `sigma^2 = sigmoid(gamma)`.

Per block (`mns.py:689-784`, state `z` float64 `[B, 16]`):

```
z      ~ N(0, I) float64
x_sc   = none
for i in 0..=steps:                                     steps + 1 denoiser calls per block
    (logits, x_hat, cond_mean) = denoise(z, gamma_i, x_sc, w)
    if i == steps: tokens = argmax(logits)  (or multinomial if softmax); commit; break
    x_sc   = cond_mean                                  raw conditional mean, never the guided one
    eps    = (z - alpha_i x_hat) / max(sigma_i, 1e-8)
    if tau != 1:  eps = eps / tau;  x_hat = (z - sigma_i eps) / max(alpha_i, 1e-8)
    ddim:    z = alpha_s x_hat + sigma_s eps
    ddpm:    c = -expm1(gamma_s - gamma_i);  z = (1-c) sqrt(alpha_s^2/alpha_i^2) z + c alpha_s x_hat + sqrt(max(c (1 - alpha_s^2), 0)) n
    fresh_x0 (distilled): z = alpha_s x_hat + sigma_s n          n fresh N(0, I)
```

Denoiser call (`_denoise_block`, `mns.py:436-535`), `ed = 16`, `E` the unit-norm `[V, 16]` table:

```
z_var  = alpha^2 / ed + sigma^2
x_in   = float32( z / sqrt(z_var) )                                  [B, 16]
h      = x_in @ W_in^T                                               fp32, W_in cast to f32;  [B, 3072]
h_unc  = h                                                           before self-conditioning
if x_sc: h += (x_sc * sqrt(ed)) @ W_sc^T                             cond branch only
t_emb  = [sin(f * gamma), cos(f * gamma)] @ W_g^T                    f = exp(linspace(-5, 5, 32)); both branches
h, h_unc = (h + t_emb), (h_unc + t_emb), cast to bf16 (or f32 when the model is f32)
cond:   hidden = encoder(h, positions P, mask = [all cached keys | all block keys])      block is bidirectional, cache read-only
logits  = diffusion_head(hidden) (float32) + ((alpha / sigma^2) * z) @ E^T               "output prior"; [B, V]
x_c     = softmax(logits) @ E
if w != 1:
    unc: hidden_u = encoder(h_unc, positions P, no cache, no mask)                       block attends only to itself
         logits_u = diffusion_head(hidden_u) + prior;  x_u = softmax(logits_u) @ E
         x_hat    = x_u + w (x_c - x_u)                                                  guidance in clean-embedding space
else: x_hat = x_c
return logits (conditional, unguided), x_hat, x_c
```

Per-block positions are `prompt_len + generated + j` (`mns.py:695-699`), the same for both branches. CFG and score temperature act only in embedding space; the discrete readout always uses the conditional logits.

KV cache semantics (`mns.py:132-167`, `416-434`, `773-782`): the cache holds K/V of committed tokens only, computed causally from token embeddings (`encoder.embed_tokens`, "clean AR embedding"). The prompt is
encoded once, causally, before the first block. Noisy blocks only read the cache (`cache_mode "read"`: cached keys are concatenated with the block's own, nothing is stored). After a block's final
argmax readout, its committed tokens are run through the encoder causally (`_encode_clean`, write mode, encoder only, no head) at the same positions, appending 32 positions of K/V; this is skipped after the last block. The paper packs this
into the next block's first diffusion step at no extra NFE (4.1); the HF reference does it as a separate forward. Stop strings are checked after each completed block; there is no EOS-token stopping, so the sampler always fills `max_new_tokens` unless a stop string appears.

NFE: `steps + 1` per block, doubled when `w != 1` (separate unconditional forward in the reference; the paper packs both branches in one forward at under 5% extra cost on H100 at block 32 or 64).

Self-speculative decoding (`generate_speculative`, `mns.py:789-941`; distill-spec only, batch 1, `diffusion_calls_per_round` 1, `draft_width` 32): each round (1) draws `z ~ N(0, I)` and runs one denoiser call at `gamma_1` with
no self-conditioning and no guidance, drafting `argmax(logits)` for 32 positions; (2) runs the 32 draft tokens through the encoder causally (writing their K/V) and scores them with `ar_head`; (3) accepts the longest prefix where `draft[j]` equals the AR head's greedy token
(the AR prediction for position 0 comes from the previous round's last hidden state) and appends the AR head's own token at the first mismatch; (4) trims the cache to the accepted prefix and, when everything was accepted, encodes the bonus token in a 1-token pass. The output
is exactly the model's greedy AR output; speed varies, not content. Paper Table 3 and Fig. 9: distill-spec-3B accepts 17 to 27% more draft tokens per round than NLD-3B and decodes up to 3.18x faster than AR on one GB200 (bf16, SGLang).

### 5.6 Mapping onto Mantle

| Sigma element | Existing piece | Gap |
| --- | --- | --- |
| Dense 26-layer backbone, GQA, SwiGLU, RMSNorm, KV | the dense `Layer` path, `llama` or `mistral` style spec | arch spec `nemotron_labs_sigma` with `encoder.*` names; output candidates `ar_head.weight` for AR mode |
| Custom YaRN | `apply_yarn_scaling` | override factor (5.4) |
| Causal prompt pass and block commit | `prefill` / batched chunks, 64-row chunks | none |
| Bidirectional block over cache, K/V written but `Pos` unchanged | `block_non_causal` (`prefill.rs:663`) | accepts token ids only; needs an embedding-row input mode. 32 rows is within `max_batch` 64. Refusals at `prefill.rs:789-815` do not trigger for this backbone |
| Unconditional pass (block only, no prefix) | none | `block_isolated`: same op on throw-away B-slot caches with the same position ids |
| Continuous input `h = W_in x + W_sc x_sc + W_g emb(gamma)` | none | three f32 matvecs per row (K = 16, 16, 64) |
| `diffusion_head` plus prior `((alpha/sigma^2) z) E^T` | `output_head` | head is a plain `[V, 3072]` matvec on the final-normed hidden; add the `[B,16] x [16,V]` term in f32 |
| `softmax(logits) @ E` (V = 131072 reduction into 16 dims) | none | f32 kernel, fused with the softmax |
| Sampler, schedule, RNG, f64 state | `decoding::sampler` is token sampling | new `diffusion` module; RNG will not match torch (fixtures inject noise) |
| Generation driver | `generate::Model` is one-token (`generate.rs:28`) | new block driver; the self-speculative path can reuse `SpeculativeDraft` (`generate.rs:57`) only partly, because acceptance compares to an AR head, not rejection sampling |

AR mode needs no new machinery for the distill-spec checkpoint: causal prompt and token passes through the existing dense path with `ar_head.weight` as the output projection reproduces what self-speculative decoding returns (greedy AR). The base and
instruct files have no AR head in the release (`ar_head.*` is in `_keys_to_ignore_on_load_unexpected`, `mns.py:373`).

### 5.7 MCF versus runtime

MCF structure: tensors under the names above; `config.json` (0x0100) carrying `embed_dim`, `block_size`, the `replaid_*` flags, `schedule_parameterization`, `native_family`, `native_nfe`, `include_ar_head`, `rope_parameters`. The F32 tensors
(`replaid_embedding_matrix.matrix`, `gamma_bounds.endpoint_values`, `noise_schedule.increment_values`) must stay F32 and out of quantisation; 8.4 MB for the matrix. The three `replaid_*` linears are small bf16.

Runtime flags (the sampler contract is runtime, not container): `--sampler ddim|ddpm|fresh_x0`, `--steps`, `--block-length`, `--time-schedule log_snr|edm_sigma`, `--cfg W`, `--score-temp T`, `--last-step argmax|softmax`, `--seed`, `--stop-string`. For distilled checkpoints the reference refuses
`steps != native_nfe`; Mantle should do the same, keyed on the explicit `native_family` and `native_nfe` config keys rather than on tensors.

Open question for the user, not decidable offline: which gamma bounds the published base and instruct numbers used. The shipped base and instruct `config.json` omit `schedule_parameterization`, so `NemotronLabsSigmaConfig` defaults to `legacy`
(`configuration_nemotron_labs_sigma.py:81`, `kwargs.pop("schedule_parameterization", "legacy")`; model side `mns.py:382`), which builds `NLCDGammaBounds` with constructor defaults (-3, 6) and parameter names `gamma_0` and `gamma_1`. The checkpoint stores `gamma_bounds.endpoint_values` (-5.415, 4.855), which then
loads as an unexpected key and is ignored. Only the distill-spec config sets `projected_bernstein`. This run used the checkpoint values; see 5.8 for how to test the alternative (`--bounds legacy`). Mantle should expose `--gamma-bounds checkpoint|legacy` explicitly and log the one in use.

No new MCF section or version is proposed.

### 5.8 Numerics: why the card says the sampler degrades on CPU, and what an f32 Rust path must do

The card (`README.md` lines 98-100, 115) says CPU inference is unsupported because "the diffusion sampler is numerically degraded on CPU" and gives no mechanism. This section derives what the code
can and cannot explain. The measurements come from an earlier attempt on this machine (i5-12500H, torch 2.15 CPU build, logs in `/tmp/sigma-exp/`, scripts `run.py` and `numdiff.py`); nothing was rerun for this document.

Precision map of the reference (`modeling_nemotron_labs_sigma.py`, cited `mns.py:N`), HF default path with the README's `model.cuda().to(torch.bfloat16)` (README line 126):

| Quantity | Precision in the reference | Where |
| --- | --- | --- |
| Diffusion state `z`, noise, schedule grid, `gamma`, `alpha`, `sigma`, DDIM and DDPM updates | float64 | `mns.py:539-556`, `702`, `726-765` |
| Input, self-conditioning and time projections (K = 16, 16, 64) | float32 matmuls with `weight.float()`, then cast to the encoder dtype | `mns.py:472-486` |
| Encoder (26 layers): matmuls, RoPE rotation, residual stream, softmax inputs, SDPA | model dtype (bf16 when cast), RMSNorm statistics in fp32 but the normalised value is rounded to bf16 before the weight multiply | `mns.py:115-118`, `186-205`, `220-224` |
| RoPE `cos` and `sin` tables | computed in fp32, then rounded to the encoder dtype | `mns.py:78-86` |
| Diffusion head matmul | bf16 matmul, result cast to float32 | `mns.py:490` |
| Output prior `(alpha / sigma^2) z E^T` | float32, with `E = replaid_embedding_matrix()` | `mns.py:492-494`, `354-356` |
| `softmax(logits) @ E`, CFG combine, score temperature | float32 on `[B, 16]` | `mns.py:500-535`, `720-745` |

Findings:

1. The reference is a mixed-precision contract, not a bf16 model. State, schedule, prior, embedding table and the softmax-to-embedding reduction are deliberately wider than the transformer. Any run that casts the whole module
   (the README's `.to(torch.bfloat16)`) converts parameters that are F32 on disk: `replaid_embedding_matrix.matrix` ([131072, 16]), `gamma_bounds.endpoint_values`, `noise_schedule.increment_values`. `NLCDEmbeddingMatrix.forward` calls
   `.float()` only after the damage (`mns.py:354`). The consequence is concentrated at the clean end of the schedule: at `gamma_0 = -5.415` the prior coefficient is `alpha / sigma^2` = 225, so a 2^-9 relative rounding of the unit-norm
   rows of `E` (bf16 has 8 bits of mantissa) becomes a logit error of order one. The gamma endpoint itself also rounds (4.855 to 4.844, -5.415 to -5.406 in bf16), which moves the first and last grid points.
2. Measured, bf16 weights and activations on this CPU against the f32 run, same seed and noise (`nd_bf16.log`, `nd_bf16keep.log`; 32 positions, 1 prompt, DDIM-32 CFG 3):

   | NFE index | mean logit abs diff, all params bf16 | same, F32 tensors kept in f32 |
   | --- | --- | --- |
   | 0 | 0.117 | 0.115 |
   | 12 | 0.226 | 0.216 |
   | 24 | 0.112 | 0.102 |
   | 30 | 0.518 | 0.051 |
   | 32 (readout) | 1.176 (max 6.8) | 0.113 (max 1.0) |

   Keeping the F32 tensors in f32 removes the order-of-magnitude error at the readout steps, which is the prior-term hazard of finding 1. It does not remove the early and middle step differences, which come from the bf16 encoder.
3. The remaining bf16 error is spread across the backbone. Forcing single op families back to f32 on the bf16 model helped little. Step-12 KL against the f32 run was 0.0573 unfixed; SDPA in f32 (`sdpa32`) gave 0.0598 and the head in f32 (`head32`) 0.0573 (no change),
   an f32 residual stream (`resid32`) 0.0498 (-13 percent) and RoPE in f32 (`rope32`) 0.0402 (-30 percent). All four together gave 0.0423 (-26 percent), argmax agreement 0.84 against 0.81, and a step-0 relative error of the guided estimate of 0.19 against 0.24. Matmul output rounding in the 26 layers dominates and cannot be patched piecemeal.
4. The sampler amplifies backbone noise. Guidance is an extrapolation, `x_hat = x_u + w (x_c - x_u)` with `w = 3`, which multiplies the conditional and unconditional discrepancy by up to 3 to 4 (measured relative error of the guided estimate is about twice that of the conditional one at the readout step: 0.022 against 0.011).
   The DDIM step divides by `sigma` (`eps = (z - alpha x_hat) / sigma`, `mns.py:733`), which is 0.067 at the clean end, so an `x_hat` error is multiplied by `alpha / sigma` = 15 before the next state; score temperature 0.3 divides `eps` by 0.3 on top.
5. End to end text, 64 new tokens, seed 0, DDIM-32 CFG 3 temperature 0.3, prompt "The capital of France is":
   - f32 (`s32_f32.log`, 113.5 s): fluent and mostly correct: " Paris. The capital of Germany is Berlin. The capital of the United Kingdom is London. The capital of Italy is Rome." and on through Spain, Portugal and the Netherlands.
   - bf16 everywhere (`s32_bf16all.log`, 320.8 s, 2.8x slower than f32 because this CPU has no native bf16 matrix unit): repetitive and wrong: "The capital of France is Amsterdam. The capital of France is Paris. The capital of the Netherlands is Amsterdam." repeated in a loop.
   - F32 tensors kept in f32 (`s32_bf16keep.full.log`): the run did not complete, so there is no text for it. Whether keeping the F32 tensors is enough to restore quality is open.
   - Legacy gamma bounds (-3, 6) in f32 (`s32_f32_legacy.full.log`): also fluent but with more factual errors ("Belgium is Amsterdam", "Switzerland is Vienna", "Spain is Warsaw"). One prompt and one seed is anecdote, not evidence, but it favours the checkpoint's own (-5.415, 4.855).
6. No CPU-only numerical mechanism appears in the code. Torch CPU bf16 GEMM and SDPA accumulate in fp32 and round the output, as GPU tensor cores do; the f32 SDPA patch changed nothing, and the one patch that helped noticeably (RoPE tables and rotation in f32) is also hardware independent; all float64 operations are device independent. The card's wording may describe the whole-module bf16 cast (finding 1) hitting a CPU-first
   workflow, or an unrelated CPU kernel issue. Confirming that needs a GPU bf16 run of the same graph, which this machine cannot do (RTX 3050, 4 GB against a 7.7 GB model).

What an f32 Rust implementation must do (the numeric contract; it is stricter than the reference, which is acceptable and measurable):

- Hold all activations in f32: residual stream, normalised values, q, k, v, attention scores, softmax, MLP intermediates, logits. Weights may stay bf16 (or Q8 after measurement) and widen to f32 inside the GEMM with f32 accumulation; no activation rounding to bf16 or f16 anywhere on this path (Mantle's `round_activations_bf16` mode must stay off).
- Build the YaRN cos and sin tables in f64 and store them as f32; use factor `max_position_embeddings / original_max_position_embeddings` (5.4).
- Use exact `exp` in the attention softmax for this path until `fast_exp` (ADR-006) is measured against the oracle: attention scores are not bounded as in a normalised model.
- Keep `replaid_embedding_matrix.matrix`, `gamma_bounds.endpoint_values` and `noise_schedule.increment_values` as f32 files in the container and never quantise them. Re-normalise the rows of `E` as the reference does (`m / (|m| + 1e-8)`).
- Keep `z`, the gamma grid, `alpha`, `sigma` and every sampler update in f64 (32 by 16 values, cost nil), converting to f32 only at the encoder input.
- Compute the prior `(alpha / sigma^2) z E^T` in f32 and add it to the head logits in f32. At the clean end the coefficient is 225, so error in `E` or `z` is amplified; do not fuse it into a lower-precision head epilogue.
- Compute `softmax(logits) @ E` with a max-subtracted f32 softmax and f64 accumulators for the 16 outputs (131,072 terms); then do the CFG combine and the temperature rescale in f64.
- Make reductions deterministic (fixed order, fixed chunking by thread count) so f32 fixtures reproduce.
- Parity targets are the per-NFE conditional logits, `x_cond` and `x_guided`, not only the final tokens; the sampler is chaotic enough that equal final tokens can hide a drift.

Proposed experiment (not run; to verify later, about two CPU hours on this machine and no new dependency in Mantle; the torch oracle uses the venv described in 5.9):

- E1, precision ladder. Prompts: 8 fixed prompts. Seeds: 3 per prompt (same initial `z` across modes, so the comparison is paired because DDIM has no later noise). Settings: DDIM-32 CFG 3 temperature 0.3 and DDIM-8 CFG 3 temperature 0.6. Modes: f32 reference; all-bf16 (the README path); bf16 with F32 tensors kept in f32;
  bf16 with F32 tensors and the head in f32. Metrics: per-NFE conditional-logit KL and `x_guided` relative error against the f32 run, final-token agreement, a 3-gram repetition rate, and the negative log likelihood of the generated text under the f32 model's own conditional pass.
  Decision rule: if the F32-kept mode matches f32 within seed variance, the degradation was the cast hazard and the f32 Rust path is already conservative; if not, the bf16 backbone is intrinsically too coarse for this sampler and Mantle's Q8 and Q4 recipes need an explicit error budget from E3.
- E2, bisect by op and by gamma band. On the f32 model, wrap one op family at a time (q, k, v, o, gate, up, down, head outputs, norm outputs, residual adds) with a round-to-nearest-even bf16 emulation (`x.bfloat16().float()`), device independent, and record the per-NFE error stratified by gamma. This identifies which rounding matters at the clean end and which at the noisy end.
- E3, amplification probe. Inject relative Gaussian noise of 1e-4, 1e-3 and 4e-3 into the f32 model's `x_hat` and into the head logits at each NFE separately; record token flips against the unperturbed run as a function of gamma, `w` and `tau`. The 4e-3 level is bf16 rounding. This yields the tolerance for Mantle's kernels (for example whether Q8 weights are acceptable).
- E4, CPU versus GPU. Run the same bf16 graph on a CUDA machine and compare per-NFE differences against f32 with the CPU bf16 results. Equal gaps mean the card's claim is about the cast hazard; a larger CPU gap would point at a CPU kernel. Needs a GPU of at least 16 GB, not available here.
- E5, Rust parity once implemented: per-NFE tolerance taken from E1 (the f32 against F32-kept gap) with identical injected noise, plus token equality in f32 mode.

### 5.9 Implementation plan

Phases, each independently shippable:

- S0, AR mode for distill-spec. Add the `nemotron_labs_sigma` arch spec (names in 5.3, output candidate `ar_head.weight`), the YaRN factor override (5.4, gated on `model_type`), and allow-list entries. Reuses the dense path entirely. Oracle: HF
  `encoder` plus `ar_head` greedy tokens, which equal the self-speculative result by construction. This also validates the backbone, RoPE and tokenizer before any diffusion code exists.
- S1, block forward. Generalise `prefill::run_chunks` (`prefill.rs`) to take an input of `Tokens` or `Rows` (continuous embeddings), expose `block_cond` (existing `block_non_causal` semantics with row input) and `block_isolated` (the same op on throw-away
  B-slot caches, same position ids; RoPE is relative so the offset cancels up to rounding). Both are within the 64-row chunk limit at B = 32. Add the diffusion head GEMM `[B, 3072] x [3072, V]`, the prior term `[B,16] x [16,V]` and the fused
  `softmax(logits) @ E` kernel (reduction over V = 131072 into 16 outputs, f32).
- S2, sampler. New `engine/src/diffusion.rs`: schedules (`log_snr`, `edm_sigma`), DDIM, DDPM, `fresh_x0`, CFG, score temperature, self-conditioning, f64 state `z` and f64 schedule arithmetic (32 by 16 values, so the cost is nil), a noise source trait
  with an injectable stream for fixtures, and the block driver (prompt prefill, block loop, commit pass, stop strings). CLI: `run` with sampler flags (AGENTS.md prefers `run`; a new verb would need a decision).
- S3, self-speculative decoding for distill-spec: draft call at `gamma_1`, causal verify pass with `ar_head` over 32 rows, longest-prefix acceptance, rollback by position (the same pattern DSpark already uses, `dspark.rs` module comment: "rolls both position counters back to the accepted prefix"), and the bonus-token pass.
- S4, packed CFG: cond and uncond rows in one 64-row weight pass with per-row visibility ranges, matching the paper's packed mask. Optional, pure speed.

Tests:

- Environment: `uv venv /tmp/sigma-venv`, `uv pip install --python /tmp/sigma-venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu`, `uv pip install --python /tmp/sigma-venv/bin/python "transformers>=4.55" safetensors numpy accelerate tokenizers`. AutoModel through `trust_remote_code` did
  not load cleanly with the current transformers (5.24.1; config validation raised in the tokenizer path), so the experiments here copy the two `.py` files into a scratch package (`/tmp/sigma-code/sigmapkg/`), build the model on the `meta` device, and
  `load_state_dict(..., assign=True)` from the safetensors; tokens come from `tokenizers.Tokenizer.from_file`. Scripts used: `/tmp/sigma-exp/run.py` and `numdiff.py`; they should be promoted to `oracle/sigma/`.
- Deterministic fixtures: DDIM with CFG has no sampling noise after the initial `z`. Dump `z0` (float64 `[32, 16]`), the grid, the prompt ids, and for each NFE the conditional logits (top-k plus a checksum), `x_guided` and `x_cond`. For DDPM and `fresh_x0`, also dump the per-step noise. Rust must consume the dumped noise (torch's generator is not reproducible
  outside torch). Bar: identical committed tokens in f32 mode and documented per-step tolerances (to be fixed in the ADR).
- Unit tests: schedule grids against closed forms, DDIM and DDPM updates against hand calculations at two gammas, softmax-times-E reduction against a naive f64 reference, acceptance-prefix logic with synthetic drafts, `block_isolated` equal to a cache-free causal-free reference at pos 0.
- Packed CFG (S4) must equal two separate passes to within f32 reordering.

### 5.10 Cost

Backbone plus head: 3.43 B parameters read per pass (3.03 B in layers, 0.40 B head); a 32-row pass is 219 GFLOP (6.86 per row) and 6.86 GB of bf16 weights. Per generated token (32-token blocks, bf16 weights):

| Sampler | Passes per block | GFLOP per generated token | Weight GB per generated token | Notes |
| --- | --- | --- | --- | --- |
| AR decode (reference point) | 32 one-row passes per 32 tokens | 6.9 | 6.86 | |
| DDIM-32, CFG 3 | 66 | 453 | 14.1 | 66x the compute of AR, 2.1x the bytes |
| DDIM-16, CFG 3 | 34 | 233 | 7.3 | |
| DDIM-8, CFG 3 | 18 | 123 | 3.9 | |
| DDIM-4, CFG 2 | 10 | 69 | 2.1 | quality is poor without distillation |
| Distilled, NFE 2, no CFG | 3 | 21 | 0.64 | plus one encoder-only commit pass (194 GFLOP per block, about 6 per token) |
| Self-speculative round | 2 32-row passes plus one 1-row pass | about 440 per round, committing AL + 1 tokens | `3 * 6.86` per round | worthwhile only when GEMM throughput is high |

Attention adds `4 * rows * (ctx + 32) * 4096` FLOP per layer per pass (26 layers), about 14 GFLOP at ctx 1000, so 6% on top. The unconditional pass has no prefix and is cheaper. Per-pass extras: logits `[32, 131072]` f32 is 16 MB; softmax over 4.2 M values;
`softmax @ E` is 134 MFLOP.

KV: `26 * 2 * 8 * 128 * 2 B = 104 KiB` per committed token in f16 (416 MiB at 4096 context, 832 MiB at the instruct model's 8192); the noisy block's 32 rows are written past the committed length and overwritten by the commit pass, so peak is `+3.3 MiB`.

Measured anchors on this machine (i5-12500H, 12 threads, torch 2.15 CPU): f32 DDIM-32 CFG 3, 64 tokens (132 NFE passes): 113.5 s, which is 0.86 s per 32-row pass, about 255 GFLOP/s; bf16 (README path): 320.8 s, 2.8x slower than f32 because this CPU lacks native bf16 matrix units. Mantle's batched bf16 and quantised
GEMMs have to do much better than 255 GFLOP/s for the diffusion sampler to be usable on CPU; at 255 GFLOP/s DDIM-32 CFG 3 is 1.8 s per token, and the self-speculative round (about 0.44 TFLOP) only beats AR when it commits roughly 11 tokens per round (AR is bandwidth bound at about 0.15 s per token at 50 GB/s), which is above the acceptance the paper implies for the 3B. At 1 to 2 TFLOP/s the break-even falls to about 3 to 4 tokens per round.
Treat the CPU as a correctness target and CUDA as the speed target for this model.

CUDA: all passes are GEMM-shaped (32 or 64 rows), which suits the existing `cublasGemmEx` prefill path (`CUDA-PLAN.md`, milestone 4). The 4 GB RTX 3050 cannot hold 7.67 GB of bf16; q4 weights (about 2.2 GB) plus KV fit at 4096 context. New kernels: input projection and time embedding (tiny), prior term,
fused softmax times E, and the diffusion sampler updates (host side in f64 is fine; 512 elements).

### 5.11 Risks

- YaRN factor (5.4) and the gamma-bound ambiguity (5.7) can each silently change quality with no error.
- f64 sampler arithmetic and f32 head and prior terms are part of the numeric contract (paper App. C). Do not downgrade `z`, `E`, `alpha/sigma^2` or the prior term to bf16.
- Torch RNG streams cannot be reproduced; parity must be through injected noise.
- The reference's separate unconditional forward is the semantic definition; the packed variant is an optimisation with its own parity test.
- Context is only 4096 (8192 for instruct) and `llama_4_scaling_beta` is identity only below 16384: refuse longer contexts.
- Base and instruct have no AR head, so S0 and S3 apply only to distill-spec.
- Diffusion decoding on CPU is expensive (5.10).

## 6. Cross-model cost summary

Per decoded token, bf16 weights, versus the non-looped (same stored weights run once) equivalent:

| Model | Config | Weight bytes per token | Ratio to unlooped | Notes |
| --- | --- | --- | --- | --- |
| LFM3-1.7B-Looped | 28 layers | 3.94 GB | 1.14 vs LFM3-1.7B (3.46 GB) | 2 extra KV layers |
| Dory | L=1, 2, 4 | 7.28, 10.95, 18.29 GB | 1.0, 1.5, 2.5 | `last_loop` keeps KV at the L=1 size |
| SenseNova-Loop | N=1, 2, 4 | 15.9, 26.3, 47.0 GB | 1.0, 1.65, 2.96 | KV and DeltaNet state per visit |
| Inkling-2-Mini | passes 1, 2, 3 (fp4 experts, bf16 rest, distinct experts per pass) | 3.2, 4.4, 5.5 GB | 1.0, 1.4, 1.7 | KV and conv state per pass; 4 of 24 layers have a growing cache |
| Sigma | AR via `ar_head` | 6.86 GB | 1.0 | |
| Sigma | DDIM-32, CFG 3 | 14.1 GB (453 GFLOP) | 2.1 bytes, 66x FLOPs | compute bound |

Looped models trade bandwidth for quality: decode time scales with executed-layer bytes on CPU. The recurrent weights of Dory (3.67 GB per loop in bf16), SenseNova (5.19 B parameters per loop) and Inkling (about 1.1 B active parameters, 1.1 GB, per extra pass) exceed any cache. Only Dory `last_loop` avoids growing the KV; every other looped case grows it by the
fraction of looped attention layers.

## 7. MCF proposals

Conclusion: none is required for Dory, LFM3-Looped, SenseNova or Sigma, and one dtype addition is needed for a faithful Inkling-2-Mini (7.1). The existing facilities suffice for the first four:

| Need | Existing mechanism |
| --- | --- |
| Duplicate layers (LFM3-Looped) | tensor index aliasing from `Dedup` (`pkg/mcf/pack.go:44-48`) |
| Loop topology and defaults (Dory, SenseNova) | HF config section 0x0100 keys, gated on named keys (`model-container-file.md:12-14`) |
| Diffusion settings (Sigma) | HF config 0x0100 keys, `native_family`, `native_nfe` |
| F32 control tensors (routers, E table, bounds, attention-residual queries) | tensor dtype `f32`, excluded from `QuantInfo` (matrix-only) |
| Runtime loop of an unmodified base file (LFM3) | none; flags only (3.10) |
| Inkling loop topology | HF config `text_config.loop_config` (`core_start`, `core_end`, `num_passes`, `gate_rank`, `is_varloop`) |

If the user later wants an architecture-neutral execution description (for example so a runtime does not need arch-specific key parsing, or for hand-built schedules over aliased tensors), the compliant shape is an optional section, not a change to existing ones:

```
0x0108 ExecSchedule, version 1, optional. Readers MUST tolerate absence, MUST reject unknown payload versions (rule copied from 0x0107).
  u32 Magic = "XSC1", u32 Version = 1, u32 StepCount, u32 CacheSlotCount, then StepCount records of
  { u32 BlockIndex, u32 CacheSlot, u32 Phase, u32 Flags }   little-endian, 8-byte aligned, absolute offsets only
Runtime flags (loop count, KV mode, steps, sampler) remain outside the container. The schedule is a default, never behaviour inferred from contents; a flag overrides it and the resolved plan is printed.
```

### 7.1 Expert dtypes for Inkling-2-Mini (needs explicit approval)

The only tensors in this document that existing dtypes cannot hold faithfully are Inkling's routed experts (4A.5, 4A.7). The proposal is the same shape as `gq*` (v1.2): new dtype ids in the free range after `0x76`, readers that do not know them reject only the tensors they must
materialise, `FlagTensorDataAligned64` set. NVFP4 uses an E4M3 scale per 16 values, which `gq*` (smallest group 32, bf16 scale, uniform integer codes) and `q4` (block 32) cannot express without error; MXFP8 uses E8M0 per 32 and E4M3 values, also absent. Proposed ids and layouts are in 4A.7.
Runtime still decides how to execute them (a kernel, or a dequantising matvec on a CPU without fp4 support); nothing is inferred from the container beyond the dtype itself. The decode is exact in f32 (E2M1 and E4M3 and power-of-two scales), so a test can assert bit-equality against the reference dequantisation.
If the proposal is declined, the fallback is a lossy pack-time requantisation to existing dtypes, which must be reported as such.

### 7.2 Deferral of the schedule section

This is deferred on purpose. It adds a spec surface and a parser (bounds, overflow, determinism rules) for no model in this document, and AGENTS.md says not to invent sections without need. Any change to MCF structure also requires updating `model-container-file.md` in the same change.

## 8. Recommended order, shared work and test bar

Order and reasons:

1. LFM3-1.7B-Looped. No code. It proves dedup in practice and gives a first looped data point (+14% bytes, measured by the author at -11% decode). Run it through the existing LFM3 parity harness and record the quant-cache duplication fix as optional. The native runtime loop over the base file (3.10) is a cheap consumer of the plan once Dory lands, not a reason to build it.
2. Sigma as AR via `ar_head` (distill-spec). Small: arch names, the YaRN override and an allow-list entry. It validates the backbone and tokenizer of the largest unknown, and finds RoPE bugs before diffusion code exists. It can run in parallel with step 3 because it touches different code.
3. Dory. The cleanest looped model: a closed, public reference (vLLM), a tiny-config test recipe, `L = 1` equals a plain model, and the per-loop and `last_loop` semantics are both pinned by upstream tests. It forces the `ExecPlan` design with the least extra baggage. Land the per-token path, then `last_loop`, then batched `per_loop` prefill, then CUDA.
4. SenseNova-Loop. Reuses `ExecPlan`; adds per-visit recurrent state and mHC. Do the `lm_head.weight` candidate fix and the detection first; it is independent and benefits every untied Qwen3.5 checkpoint. The model is 19 GB to fetch and slow in bf16, so plan quantised runs.
5. Inkling-2-Mini. After the plan and per-visit conv and attention state exist (Dory and SenseNova supply both), and after a decision on the expert dtypes (7.1). Do `--loops 1` first (I1 in 4A.8, about 90 percent of the new code, independent of looping, with a transformers oracle at `loop_num_passes = 1`), then the loop (I2), then native expert kernels and loop-major prefill. It is last among the looped models because it carries ten new mechanisms and a format decision, and its value (a 26 B model that runs in about 20 GB) only appears once the expert path is fast.
6. Sigma diffusion: run the 5.8 experiments E1 to E3 first (cheap, torch only, no Mantle code), then S1 to S3 (self-speculative first because it reuses the speculative framework and gives a deterministic AR-identical output), then S2's DDIM sampler with CFG, then packed CFG and CUDA.

Shared prerequisites, all in files another agent is editing now (`forward/mod.rs`, possibly `prefill.rs`): `ExecPlan`, `Layer.loop_caches` and per-visit state (attention cache, DeltaNet state, convolution state), making `attention`, `delta_net`, `ffn` callable from outside `decoder_layer`, and the embedding-row input mode. Schedule them after that work lands.

Proposed ADR (new, since ADR-003 is defined against the Go oracle which does not exist for these models): "HF or vLLM reference equivalence". Suggested content, for the user to accept or change:

- Oracle: the upstream reference code (vLLM `dory.py`, SenseNova `modeling_sensenova_loop.py`, Inkling transformers `modular_inkling2_loop.py`, Sigma `modeling_nemotron_labs_sigma.py`, LFM3 `modeling_lfm3.py`) run in f32 where memory allows and bf16 otherwise, never invented.
- Bar 1: greedy tokens identical for a fixed prompt set over a stated number of tokens (tiny random models: identical over 64 tokens in f32).
- Bar 2: per-layer or per-NFE hidden states within a tolerance fixed once from the reference's own bf16-versus-f32 gap, measured, not guessed (the Sigma numbers in 5.8 show how large that gap is).
- Exact bit equality is required only against Mantle's own earlier results (plan identity for existing archs must stay bit-identical to the Go fixtures).

Also record: AGENTS.md "Required workflow" applies (gofmt does not apply to Rust code; use `cargo fmt`, `cargo clippy`, the package tests and the portability cross-checks listed there; `GOEXPERIMENT=simd` applies to Go only).

## 9. Not verified and open questions

- Dory `last_loop` numerics versus NVIDIA's internal reference: only the vLLM and llama.cpp lineages were available, and they agree on structure.
- Dory sliding-window boundary and the epsilon form in `justnorm` were taken from vLLM; HF modeling code for Dory was not available locally.
- Whether the Sigma base and instruct published numbers used gamma bounds (-3, 6) or (-5.415, 4.855) (5.7).
- SenseNova behaviour was not run (model not downloaded). Everything in section 4 comes from the reference code, the config and the headers.
- SenseNova mHC parity at N other than 2 is outside the trained contract.
- GPU timings: nothing here was measured on a GPU; the GPU is an RTX 3050 with 4 GB.
- Mantle's own CPU GEMM rate for 32-row bf16 and q8 passes was not measured here; the Sigma break-even in 5.10 depends on it.
- `LFM3-1.7B-Looped.mcf` alias structure was inferred from file size and index entries, not from raw offsets.
- The README's Dory, SenseNova and Inkling benchmark numbers and Sigma's paper results were not reproduced.
- Inkling: nothing was run and the weights were not downloaded. Not verified: the exact order of rows inside the interleaved `w13` (gate on even rows is deduced from `Interleave`), the E2M1 and E4M3 decode against the real data, the unsloth "earlier layout" difference,
  the llama.cpp, vLLM and mlx implementations (not read), and whether the 4A.9 per-token bytes hold when consecutive passes pick overlapping experts (they are an upper bound).
- Sigma: the F32-kept bf16 end-to-end run never completed (5.8), so the cast-hazard explanation is supported by per-NFE measurements and the code, not by a text-quality result. The CPU-versus-GPU question needs a GPU run.
- Line numbers cited into Mantle (`forward/mod.rs`, `loader.rs`, `prefill.rs`, `runtime.rs`) drift while another agent edits them; they were read on 2026-11-29 and 2026-11-30.

## Appendix A. Commands used to gather evidence (all read-only on the repo)

```
# safetensors headers (no weights loaded): parse the 8-byte length then the JSON header
python3 -I /tmp/sthdr.py <file.safetensors>
# PR sources
gh pr diff 60149 --repo vllm-project/vllm            # Dory
gh pr diff 30306 --repo ggml-org/llama.cpp           # Dory
gh pr diff 64832 --repo vllm-project/vllm            # SenseNova Loop
# SenseNova (untrusted data, saved under /tmp/sensenova/)
curl -sL https://huggingface.co/sensenova/SenseNova-Loop-9B/raw/main/{config.json,README.md,modeling_sensenova_loop.py,model.safetensors.index.json}
curl -sL -r 0-7 ...  then -r 8-(7+N) ...             # shard header range reads
# arXiv
curl -s "https://export.arxiv.org/api/query?id_list=2410.01131,2610.02665,2605.23872,2512.24880,2409.19606,2603.15031"
# Inkling-2-Mini (untrusted data, saved under /tmp/inkling/)
curl -sL https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/{config.json,README.md,generation_config.json,hf_quant_config.json}
curl -sL -r 0-7 .../model-00001-of-00001.safetensors   then   -r 8-148415 (header only, 148,408 bytes)
gh api repos/huggingface/transformers/contents/src/transformers/models/{inkling2,inkling2_loop}/*.py -H "Accept: application/vnd.github.raw"
gh api repos/huggingface/transformers/contents/src/transformers/{conversion_mapping,core_model_loading}.py -H "Accept: application/vnd.github.raw"
curl -sL https://thinkingmachines.ai/news/inkling-2-mini/
# Mantle
/work/apps/mantle/bin/mantle inspect -m /work/models/mcf/LFM3-1.7B-Looped.mcf --tensors --tensor-filter layers.12
```

Byte comparison of LFM3-Looped layers 12 to 15 against 8 to 11: SHA-256 of each tensor's data range, 48 of 48 identical. Dory scale statistics: first rows of the embedding, head, q, o, gate, up and down matrices and every scale vector were read directly from the safetensors data ranges.

