# Dory 2.0 (`dory2`) Forward Specification and Tiny Oracle

Authoritative forward specification and float32 CPU reference fixture for
NVIDIA Nemotron Labs Dory 2.0 (`NVIDIA-Nemotron-Labs-Dory2.0-4B`).

Cross-checked against both NVIDIA reference implementations:
- vLLM PR `vllm-project/vllm#69214` (`fladhak/vllm@dory2-rebase-20261103`,
  `vllm/model_executor/models/dory2.py`,
  `vllm/model_executor/layers/mamba/gdn/gated_delta_product.py`,
  `vllm/model_executor/layers/mamba/ops/gated_delta_product.py`)
- llama.cpp PR `ggml-org/llama.cpp#32766`
  (`shan18/llama.cpp@c7a2009584`, `src/models/dory2.cpp`, `conversion/dory2.py`)

Verified against the published 4B BF16 checkpoint
(`/work/models/hf_repos/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`):
- All 774 tensor names and shapes match `model/src/dory2.rs` (`Dory2Inventory`)
  with zero missing, extra, or mismatched tensors.
- Running the same pure-PyTorch reference forward on the real 4B BF16 weights
  for `"The capital of France is"` predicts `" Paris"` as top-1 by ~4.6 logits
  at `k=1` (`per_loop`) and ~3.1 logits at `k=2` (`per_loop` and `last_loop`).

## High-Value Gotchas

Read these first before writing CPU or CUDA kernels:

1. **No RoPE on `full_attention` (NoPE).** `Dory2Attention` uses plain causal
   grouped-query attention with scale `1 / sqrt(head_dim)`, no rotary
   embeddings, no QK-norm, and no projection biases.
2. **GDP `conv1d` channel order is V, K, Q.** The convolution input is
   `concat([v_0..v_{M-1}, k_0..k_{M-1}, q])`, not `[q, k, v]`.
3. **GDP output norm gates BEFORE normalizing (`norm_before_gate = False`).**
   Compute `y = o * silu(z)` first, then group RMSNorm over `H_k` contiguous
   groups of `group_size = (H_v * d_v) / H_k` channels (384 on 4B, 24 on tiny),
   then multiply by `mixer.norm.weight`.
4. **GDP L2 norm uses `eps = 1e-6`, RMSNorm uses `rms_norm_eps` (`1e-5`).**
5. **GDP `beta` is plain `sigmoid(b)`.** There is no factor of 2.
6. **GDP recurrent state is ALWAYS per-loop.** `recurrent_kv_cache_mode =
   "last_loop"` shares only the `full_attention` KV caches in the recurrent
   block. Recurrent `linear_attention` layers always keep one `(conv_state,
   ssm_state)` per loop `0..k-1`.
7. **Output-block layers ARE loop-conditioned.** Every layer `i >=
   n_input_layers` (both recurrent and output stages) carries
   `loop_conditioning.*`. Output layers use `c(progress=1.0, budget)` which
   equals the last loop's `c_{k-1}`.
8. **Loop 0 skips `loop_seam.entry_*` and starts `exit_gate` at `+1.0`.**
   On `t == 0`, `x = loop_input = state + input_h` (no `entry_norm`, no
   `entry_gamma`/`entry_beta`, no `input_mix`), and `exit_gate = 1.0 +
   exit_gate_proj(c_0)`. On `t > 0`, `entry_norm` + FiLM + optional `input_mix`
   run, and `exit_gate = 0.0 + exit_gate_proj(c_t)`.
9. **`state_update.proj` reads `loop_input` (`state + input_h`), not `x`.**

---

## Exact Mathematical Specification

### 1. Layer Partitioning

The `num_hidden_layers` single-sublayer blocks (`layer_types[i]` in
`{"linear_attention", "full_attention", "mlp"}`) split into three contiguous
stages (`n_input_layers + n_recurrent_layers + n_output_layers ==
num_hidden_layers`):

- **Input stage:** `i in 0 .. n_input_layers - 1` (executed once, no
  `loop_conditioning`).
- **Recurrent stage:** `i in n_input_layers .. n_input_layers +
  n_recurrent_layers - 1` (executed `k = num_loops` times, `1 <= k`).
- **Output stage:** `i in n_input_layers + n_recurrent_layers ..
  num_hidden_layers - 1` (executed once, conditioned on `c_out`).

4B config: `14 + 24 + 14 = 52`, `n_recurrent_loops = 4`,
`loop_conditioning_max_loops = 4`.

### 2. Loop Conditioner (`model.loop_conditioner`)

Let `D_c = loop_conditioning_hidden_size` (even; 256 on 4B, 32 on tiny),
`K_max = loop_conditioning_max_loops`, and `k` be the requested loop count
(`k >= 1`).

```text
budget = min(k, K_max) / K_max               (float)
progress(t) = (t + 1) / k                    for loop t in 0 .. k-1
progress_out = 1.0                           for output stage (= progress(k-1))
```

Sinusoidal embedding `emb(v, D_c)` with `half = D_c / 2`:

```text
freqs[j] = exp(-ln(100.0) * j / half)        for j = 0 .. half - 1  (f32)
args[j]  = v * freqs[j] * 100.0
emb(v)   = concat([cos(args), sin(args)])    shape [D_c]   (cos first, then sin)
```

Conditioning vector `c in R^{D_c}`:

```text
u = concat([emb(progress), emb(budget)])     shape [2 * D_c]
c = mlp.2(silu(mlp.0(u)))                    both linear layers have biases
```

Because `progress_out == progress(k-1) == 1.0`, `c_out == c_{k-1}`. All `c_t`
and all derived seam/sublayer vectors depend only on `(weights, k)` and can be
precomputed once per loop count `k`.

### 3. Outer Forward, Loop Seam, and State Update

Given token `tid` at position `pos` (for `rms_norm(v, w, eps) = v *
rsqrt(mean(v^2) + eps) * w`):

```text
h = embed_tokens[tid]
for i in 0 .. n_input_layers - 1:
    h = decoder_layer(i, h, cache_slot=0, cond=None)

input_h = h
state   = h                                  (copy)

for t in 0 .. k - 1:
    c = c_t
    loop_input = state + input_h

    if t == 0:
        x = loop_input
    else:
        entry_scale = 1.0 + loop_seam.entry_gamma(c)   # Linear + bias
        entry_shift =       loop_seam.entry_beta(c)    # Linear + bias
        x = entry_scale * rms_norm(loop_input, loop_seam.entry_norm.weight, eps) + entry_shift
        if loop_input_mixing:
            input_mix = loop_seam.input_mix(c)         # Linear + bias
            x = x + input_mix * input_h

    for i in n_input_layers .. n_input_layers + n_recurrent_layers - 1:
        slot = 0 if (layer_types[i] == "full_attention" and kv_mode == "last_loop") else t
        x = decoder_layer(i, x, cache_slot=slot, cond=sublayer_cond(i, c))

    beta_state = sigmoid(state_update.proj(loop_input)) * softplus(state_update.base_alpha_raw)
    new_state  = state + beta_state * (x - state)

    prior     = 1.0 if t == 0 else 0.0
    exit_gate = prior + loop_seam.exit_gate(c)         # Linear + bias
    state     = state + exit_gate * (new_state - state)

h = state
for i in n_input_layers + n_recurrent_layers .. num_hidden_layers - 1:
    h = decoder_layer(i, h, cache_slot=0, cond=sublayer_cond(i, c_out))

h      = rms_norm(h, model.norm_f.weight, eps)
logits = lm_head(h)                          # or embed_tokens if tie_word_embeddings
```

`softplus(x)` is standard `ln(1 + exp(x))` with linear fallback `x` for
`x > 20.0`. `state_update.proj` has a bias (`model.state_update.proj.bias`).

### 4. Decoder Layer and Per-Layer `loop_conditioning`

For layer `i`, `residual = x`, `y = rms_norm(x, layers.i.norm.weight, eps)`.

When `i >= n_input_layers`, derive conditioning vectors from `c`:

```text
scale        = 1.0 + gamma_head(c)           # [H]   (Linear + bias)
shift        =       beta_head(c)            # [H]   (Linear + bias)
gate         = 1.0 + gate_head(c)            # [H]   (Linear + bias)
adapter_gate =       adapter_gate(c)         # [R]   (Linear + bias, if R = loop_adapter_rank > 0)
```

Pre-mixer modulation:

```text
y = scale * y + shift
if loop_adapter_rank > 0:
    y = y + up_proj(adapter_gate * down_proj(y))   # down_proj, up_proj have NO bias, NO activation
```

Run mixer: `m = mixer(y)`.

Post-mixer gate and residual:

```text
if i >= n_input_layers:
    m = m * gate
out = residual + m
```

### 5. `linear_attention` (Gated DeltaProduct / GDP)

Config parameters:
- Key/query groups `H_k = linear_num_key_heads` (8 on 4B), key head dim
  `d_k = linear_key_head_dim` (64 on 4B), `key_dim = H_k * d_k` (512).
- Value heads `H_v = linear_num_value_heads` (96 on 4B), value head dim
  `d_v = linear_value_head_dim` (32 on 4B), `value_dim = H_v * d_v` (3072).
- Householder steps per token `M = linear_num_householder` (3 on 4B).
- Conv kernel width `W_c = linear_conv_kernel_dim` (4 on 4B).
- `conv_dim = M * value_dim + (M + 1) * key_dim` (11264 on 4B).
- Group ratio `R_g = H_v / H_k` (12 on 4B): value head `h` belongs to key group
  `g = h // R_g`.

All six input projections are bias-free:

```text
z = z_proj(y)          [value_dim]
v = v_proj(y)          [M * value_dim]       step-major: [v_0, ..., v_{M-1}]
k = k_proj(y)          [M * key_dim]         step-major: [k_0, ..., k_{M-1}]
q = q_proj(y)          [key_dim]
b = b_proj(y)          [M * H_v]             step-major: [b_0, ..., b_{M-1}]
a = a_proj(y)          [H_v]
```

**Causal depthwise conv1d + SiLU:**
- Concatenate in **V, K, Q** order: `mixed = concat([v, k, q])` (`[conv_dim]`).
- State `conv_state` has shape `[conv_dim, W_c - 1]`, initialized to zeros.
- Form `buf = [conv_state[:, 0], ..., conv_state[:, W_c - 2], mixed]`
  (`[conv_dim, W_c]`), shift `conv_state = buf[:, 1:]`.
- Weight `conv1d.weight` has shape `[conv_dim, 1, W_c]` (newest token at tap
  `W_c - 1`, no bias).
- `conv_out[c] = silu(sum_{j=0}^{W_c-1} buf[c, j] * conv1d.weight[c, 0, j])`.

**Slice and L2-normalize (`eps_l2 = 1e-6`, hardcoded):**
- `v_s` for `s in 0..M-1`: `conv_out[s * value_dim : (s+1) * value_dim]` -> `[H_v, d_v]`
- `k_s` for `s in 0..M-1`: `conv_out[M * value_dim + s * key_dim : M * value_dim + (s+1) * key_dim]` -> `[H_k, d_k]`
- `q`: `conv_out[M * value_dim + M * key_dim :]` -> `[H_k, d_k]`
- For each group `g in 0..H_k-1` (in f32):
  ```text
  k_hat_s[g] = k_s[g] / sqrt(sum_j k_s[g, j]^2 + 1e-6)
  q_hat[g]   = q[g]   / sqrt(sum_j q[g, j]^2   + 1e-6)
  ```

**Recurrent state update (in f32):**
- State `S` has shape `[H_v, d_v, d_k]`, initialized to zeros.
- For each value head `h in 0..H_v-1` (with key group `g = h // (H_v // H_k)`):
  ```text
  g_h = -exp(A_log[h]) * softplus(a[h] + dt_bias[h])
  S[h] = S[h] * exp(g_h)                     # decay ONCE per token

  for s in 0 .. M - 1:
      beta_{s,h} = sigmoid(b[s * H_v + h])   # plain sigmoid, NO factor of 2
      pred       = S[h] @ k_hat_s[g]         # [d_v]: pred[i] = sum_j S[h, i, j] * k_hat_s[g, j]
      delta      = beta_{s,h} * (v_s[h] - pred)
      S[h]       = S[h] + outer(delta, k_hat_s[g])

  o[h] = S[h] @ (q_hat[g] * (1 / sqrt(d_k))) # query read ONCE after step M-1
  ```

**Gated group RMSNorm (`norm_before_gate = False`) and `out_proj`:**
- Flatten `o` to `[value_dim]`, gate first: `u = o * silu(z)`.
- Partition `u` into `H_k` contiguous groups of `G_sz = value_dim / H_k =
  (H_v / H_k) * d_v` elements.
- For each group `g in 0..H_k-1`, normalize with `eps = config.rms_norm_eps`:
  ```text
  u_norm[g] = u[g] * rsqrt(mean(u[g]^2) + rms_norm_eps)
  ```
- Multiply elementwise by `mixer.norm.weight` (`[value_dim]`):
  `normed = u_norm * mixer.norm.weight`.
- Project: `out = out_proj(normed)` (`[hidden_size]`, bias-free).

**Per-loop state:** each recurrent `linear_attention` layer owns `k`
independent `(conv_state, ssm_state)` pairs, one per loop `t in 0..k-1`,
in both `per_loop` and `last_loop` modes.

### 6. `full_attention` (NoPE GQA + `per_loop` / `last_loop` KV Cache)

- Bias-free projections: `q = q_proj(y)` (`[H_q, d]`), `k = k_proj(y)`
  (`[H_kv, d]`), `v = v_proj(y)` (`[H_kv, d]`), where `d = head_dim`.
- **No RoPE, no QK-norm.**
- Causal GQA (`H_q / H_kv` query heads per KV head), score scale
  `1 / sqrt(head_dim)`, followed by bias-free `o_proj`.
- **KV cache semantics on recurrent `full_attention` layers:**
  - `per_loop`: each loop `t in 0..k-1` has its own KV cache `kv[layer][t]`.
    Loop `t` appends `(k, v)` at `pos` and attends to `0..=pos` of
    `kv[layer][t]`. Token-by-token decode and batched prefill are
    mathematically identical.
  - `last_loop`: all loops `0..k-1` share one KV cache `kv[layer][0]`.
    - **Token-by-token (Mantle `forward_token`):** before token `pos`, slots
      `0..pos-1` hold each prior token's loop `k-1` K/V. During token `pos`,
      each loop `t` writes/overwrites slot `pos` with its own `(k_t, v_t)` and
      attends to `[0..pos-1 (last loop), pos (loop t)]`. After loop `k-1`,
      slot `pos` holds loop `k-1`'s K/V.
    - **Chunked/batched prefill (`[start..end)`):** vLLM and llama.cpp run each
      loop `t` across the whole chunk before moving to loop `t+1`, overwriting
      slots `start..end-1` on every loop. Thus tokens inside a chunk attend to
      `0..start-1` from the last loop and `start..pos` from the current loop `t`.
      Token-by-token execution is the chunk-size-1 special case of this rule.
    - For `k = 1`, `per_loop` and `last_loop` are identical.

### 7. `mlp` (Squared-ReLU Two-Matrix FFN)

Bias-free two-matrix FFN (`hidden_act == "relu2"`):

```text
out = down_proj(relu(up_proj(y))^2)
```

---

## Complete Tensor Inventory

Every tensor in the published 4B BF16 checkpoint (774 tensors) and in
`tiny-model/tiny.mcf` (139 tensors):

| Tensor name | Shape | 4B BF16 shape | Notes |
| --- | --- | --- | --- |
| `model.embed_tokens.weight` | `[V, H]` | `[131072, 3072]` | |
| `lm_head.weight` | `[V, H]` | `[131072, 3072]` | omitted if `tie_word_embeddings` |
| `model.norm_f.weight` | `[H]` | `[3072]` | |
| `model.loop_conditioner.mlp.0.weight` | `[D_c, 2*D_c]` | `[256, 512]` | |
| `model.loop_conditioner.mlp.0.bias` | `[D_c]` | `[256]` | |
| `model.loop_conditioner.mlp.2.weight` | `[D_c, D_c]` | `[256, 256]` | |
| `model.loop_conditioner.mlp.2.bias` | `[D_c]` | `[256]` | |
| `model.loop_seam.entry_norm.weight` | `[H]` | `[3072]` | |
| `model.loop_seam.entry_gamma.{weight,bias}` | `[H, D_c]`, `[H]` | `[3072, 256]`, `[3072]` | `+1.0` added |
| `model.loop_seam.entry_beta.{weight,bias}` | `[H, D_c]`, `[H]` | `[3072, 256]`, `[3072]` | |
| `model.loop_seam.exit_gate.{weight,bias}` | `[H, D_c]`, `[H]` | `[3072, 256]`, `[3072]` | `+1.0` on loop 0 only |
| `model.loop_seam.input_mix.{weight,bias}` | `[H, D_c]`, `[H]` | `[3072, 256]`, `[3072]` | only if `loop_input_mixing` |
| `model.state_update.proj.{weight,bias}` | `[H, H]`, `[H]` | `[3072, 3072]`, `[3072]` | |
| `model.state_update.base_alpha_raw` | `[H]` | `[3072]` | passed through `softplus` |
| `model.layers.{i}.norm.weight` | `[H]` | `[3072]` | all `i` |
| `model.layers.{i}.mixer.q_proj.weight` (GDP) | `[H_k*d_k, H]` | `[512, 3072]` | |
| `model.layers.{i}.mixer.k_proj.weight` (GDP) | `[M*H_k*d_k, H]` | `[1536, 3072]` | |
| `model.layers.{i}.mixer.v_proj.weight` (GDP) | `[M*H_v*d_v, H]` | `[9216, 3072]` | |
| `model.layers.{i}.mixer.z_proj.weight` (GDP) | `[H_v*d_v, H]` | `[3072, 3072]` | |
| `model.layers.{i}.mixer.a_proj.weight` (GDP) | `[H_v, H]` | `[96, 3072]` | |
| `model.layers.{i}.mixer.b_proj.weight` (GDP) | `[M*H_v, H]` | `[288, 3072]` | |
| `model.layers.{i}.mixer.A_log` (GDP) | `[H_v]` | `[96]` | |
| `model.layers.{i}.mixer.dt_bias` (GDP) | `[H_v]` | `[96]` | |
| `model.layers.{i}.mixer.conv1d.weight` (GDP) | `[conv_dim, 1, W_c]` | `[11264, 1, 4]` | channels `[v, k, q]` |
| `model.layers.{i}.mixer.norm.weight` (GDP) | `[H_v*d_v]` | `[3072]` | group RMSNorm (`H_k` groups) |
| `model.layers.{i}.mixer.out_proj.weight` (GDP) | `[H, H_v*d_v]` | `[3072, 3072]` | |
| `model.layers.{i}.mixer.q_proj.weight` (Attn) | `[H_q*d, H]` | `[3072, 3072]` | |
| `model.layers.{i}.mixer.{k,v}_proj.weight` (Attn) | `[H_kv*d, H]` | `[1024, 3072]` | |
| `model.layers.{i}.mixer.o_proj.weight` (Attn) | `[H, H_q*d]` | `[3072, 3072]` | |
| `model.layers.{i}.mixer.up_proj.weight` (MLP) | `[I, H]` | `[12288, 3072]` | |
| `model.layers.{i}.mixer.down_proj.weight` (MLP) | `[H, I]` | `[3072, 12288]` | |
| `model.layers.{i}.loop_conditioning.{gamma,beta,gate}_head.{weight,bias}` | `[H, D_c]`, `[H]` | `[3072, 256]`, `[3072]` | `i >= n_input_layers` |
| `model.layers.{i}.loop_conditioning.adapter_gate.{weight,bias}` | `[R, D_c]`, `[R]` | `[256, 256]`, `[256]` | `i >= n_input_layers`, `R > 0` |
| `model.layers.{i}.loop_conditioning.down_proj.weight` | `[R, H]` | `[256, 3072]` | `i >= n_input_layers`, `R > 0` |
| `model.layers.{i}.loop_conditioning.up_proj.weight` | `[H, R]` | `[3072, 256]` | `i >= n_input_layers`, `R > 0` |

---

## The Tiny Fixture (`tiny.json` and `tiny-model/tiny.mcf`)

`gen_tiny.py` generates a deterministic float32 checkpoint (seed `20261225`):

- `vocab_size = 64`, `hidden_size = 64`, `intermediate_size = 96`,
  `tie_word_embeddings = false`, `rms_norm_eps = 1e-5`
- 9 layers (`3 input + 3 recurrent + 3 output`), each stage containing one
  `linear_attention`, one `full_attention`, and one `mlp`
- `n_recurrent_loops = 3`, `loop_conditioning_max_loops = 4`,
  `loop_conditioning_hidden_size = 32`, `loop_adapter_rank = 16`,
  `loop_input_mixing = true`
- GDP: `H_k = 2`, `d_k = 16`, `H_v = 6` (3:1 GVA grouping), `d_v = 8`
  (`value_dim = 48 != hidden_size`, `group_size = 24`), `M = 3`, `W_c = 4`,
  `conv_dim = 272`
- Full attention: `H_q = 4`, `H_kv = 2`, `head_dim = 16`
- Prompt: `input_ids = [3, 7, 12, 19, 25, 31, 42, 55]` (8 tokens, past
  `W_c = 4` so conv state shifts and multi-token attention are exercised)

`tiny.json` stores five float32 token-by-token runs:
- `(k=1, per_loop)` (9 steps)
- `(k=2, per_loop)` (12 steps)
- `(k=3, per_loop)` (15 steps)
- `(k=2, last_loop)` (12 steps, token-by-token)
- `(k=3, last_loop)` (15 steps, token-by-token)

Each entry in `runs[]` records:
- `loop_conditioner.{loops, output}`: conditioning vectors `c_t` and `c_out`
- `input_h`: `[T, H]` output of the input stage
- `seam[]`: per-loop `entry_scale`, `entry_shift`, `input_mix`, `exit_gate`,
  plus `[T, H]` tensors `loop_entry_out`, `state_after_update`,
  `state_after_exit`
- `steps[]`: every executed layer in order (`stage`, `loop_idx`, `layer_idx`,
  `layer_type`, plus `[T, H]` tensors `input`, `modulated`, `mixer_out`,
  `output`)
- `final_norm`: `[T, H]` output of `model.norm_f`
- `logits`: `[T, V]` final logits

### Measured Verification & Discrimination

All checks run inside `gen_tiny.py` before writing `tiny.json`:

- Reloaded `tiny-model/model.safetensors` reproduces `tiny.json` bit-for-bit.
- Batched full-sequence `per_loop` matches token-by-token `per_loop` to
  `<= 3.6e-7` across `k = 1, 2, 3`.
- `k = 1` `per_loop` vs `last_loop` matches to `0.0`.
- Discrimination deltas (max absolute logit diff across `[8, 64]`):

| Perturbation | Max logit diff |
| --- | --- |
| `k=1` vs `k=2` (`per_loop`) | `0.0676` |
| `k=2` vs `k=3` (`per_loop`) | `0.0547` |
| `k=2` `per_loop` vs `last_loop` | `0.0113` |
| `k=3` `per_loop` vs `last_loop` | `0.0136` |
| Dropping `loop_input_mixing` (`k=2`) | `0.0133` |
| Dropping low-rank `loop_conditioning` adapter (`k=2`) | `0.0169` |
| Using `norm_before_gate = True` (`k=1`) | `0.2560` |
| Using `[q, k, v]` conv1d order instead of `[v, k, q]` (`k=1`) | `0.6983` |
| Flipping `exit_gate` loop-0 prior (`k=2`) | `0.1599` |

### What This Fixture Cannot See

Cover these explicitly with targeted unit tests in `engine/` and `cuda/`:

- `tie_word_embeddings = true` (tiny and 4B are both untied).
- `loop_adapter_rank = 0` and `loop_input_mixing = false` (both are enabled in
  tiny and 4B).
- Budget clamping when `k > loop_conditioning_max_loops` (`tiny` runs
  `k in {1, 2, 3}` with `max_loops = 4`).
- `softplus` threshold branch `x > 20.0` (tiny values stay well below 20).
- Multi-token chunked prefill under `last_loop` (if batched prefill is added
  later, intra-chunk tokens attend to the current loop's KV while prior chunks
  hold the last loop's KV; `tiny.json` captures token-by-token `last_loop`).
- Per-matrix NVFP4 / MXFP8 mixed quantization (tiny is float32).

## Regenerating

```sh
/work/models/ref-venv-qwen35/bin/python oracle/dory2/gen_tiny.py
mantle pack --input oracle/dory2/tiny-model --output oracle/dory2/tiny-model/tiny.mcf --dedup
mantle verify oracle/dory2/tiny-model/tiny.mcf
```
