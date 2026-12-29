# Technical Specification: Sidecar Block Drafters (DFlash 2 and DSpine2)

**Document Status:** Draft
**Version:** 1.0
**Date:** 2026-12-29
**Scope:** Mantle inference engine (`model`, `mcf`, `engine`, `cuda`, `app`), execution substrate only (no training or distillation).

## Executive Summary

Mantle's built-in Qwen4 `nextn_mtp` drafter is slow on VRAM-constrained GPUs for three reasons: it competes with the trunk for VRAM (or falls back to host-routed MoE), it drafts tokens serially with a host sync per step, and `commit_block` restores a checkpoint and re-runs target forward on every partial acceptance.

This specification defines a unified sidecar drafter subsystem supporting two published parallel block-drafting families:

- **DFlash 2** (`incoai/Qwen4-35B-A3B-DFlash2`, `395.16M` params, `753.71 MiB` BF16): causal block-diffusion drafter with its own SWA-2K KV cache, two-tap grouped dynamic convolutions, and a low-rank candidate path selector.
- **DSpine2** (`tencent/Qwen4-35B-A3B-DSpine2-b8`, `561.00M` params, `1,070.09 MiB` BF16): zero-draft-KV drafter reading Qwen4's live QSA caches and DeltaNet states in place, with the same two-tap grouped dynamic convolutions, compact-WY linear continuation, Token Spine embedding bridge, and Fused Readout shortlist rescoring.

Both architectures run on Mantle's portable CUDA formats (`bf16`, `q8`, `nq4-32`, `tc`, `aq4`) across `sm_86`, `sm_90`, and `sm_100`, with no hard dependency on FP8 tensor cores. Phase 0 pairs this with non-destructive target verification rollback for GDN + QSA layers so RTX 3050 (4 GiB) and RTX 3060 (12 GiB) can realize speedup from block verification.

---

## 1. Background and Measured Constraints

### 1.1 Current bottlenecks in Mantle

Code inspection of `main` (`2a75b9d`) shows three bottlenecks when `--mtp` runs on Qwen4:

1. **VRAM contention and host-routed fallback (`cuda/src/device/nextn_mtp.rs:114-182`):** Qwen4's `nextn_mtp` block is a full QSA + 4-stream hyper-connection + MoE layer. `nextn_mtp_plan_moe` pins its experts on device only when `all_trunk_moe_on_device && fits`; otherwise cold experts run on the host CPU behind a pool starting at 16 experts. On RTX 3050 4 GiB (39/40 MoE layers on host) and RTX 3060 12 GiB (20/40 resident), `nextn_mtp` either falls back to host CPU or takes VRAM away from trunk MoE layers.
2. **Serial drafting with per-step host sync (`cuda/src/device/nextn_mtp.rs:749-773`, `932-1021`):** `draft_chain` loops `0..n_draft` sequentially, running `embedding_proj`, `streams` calls to `hidden_proj`, the full QSA + MoE layer, `lm_head`, and `download_i32_prefix` or `download_f32_prefix` per token.
3. **Full target replay on partial accept (`cuda/src/device/prefill.rs:970-1055`, `cuda/src/device/generate.rs:171-202`):** `device_rollback_covers` returns `false` whenever `nextn_mtp`, `mtp`, `delta_net`, `mamba`, `ngram_embed`, or `qsa_indexer` is active. On every partial accept (`keep < len`), `commit_block` restores a full device or host checkpoint and re-runs `forward_token_state_only` (`keep == 1`) or `self.prefill(&block.tokens[..keep])` (`keep > 1`), then `sync_nextn_after_verify` re-runs `nextn.step_from_verify_row` for every accepted draft `0..k`. On host-routed MoE, each verify layer also synchronizes `d2h_event` (`cuda/src/device/host_routed.rs:1552-1660`) and routes distinct experts across all `n + 1` rows.

Inkling's `TapDrafter` (`cuda/src/device/mtp.rs:1200-1602`) already runs its 3 dense layers in parallel inside a cached CUDA graph, leaving only its Markov RNN + target `unembed` loop sequential (with `markov_w1` on host when VRAM is tight).

### 1.2 Speedup budget (Amdahl bound)

From equation (4) of the DSpine2 report (`dspine2.pdf`, Section 5.3 and Appendix A.2):

```text
S_b = (T_AR * MAL_b) / (T_verify + T_draft)
```

- Reference datacenter latency on `Qwen4-35B-A3B` at 32K context, `c = 1`: `T_AR = 8.10 ms`, `T_verify = 9.45 ms` (`T_verify / T_AR = 1.17`), `T_draft = 1.30 ms` (FP8 DSpine2) -> `3.12x` speedup at `MAL = 4.25` (scaling corpus reaches `4.74` MAL on Macro-8, `4.07 / 4.24` Balanced/Weighted on SpecDiag 128K).
- Break-even requires `MAL_b > (T_verify + T_draft) / T_AR`. At `MAL = 4.5` and `T_draft / T_AR = 0.15`, a 1.0x break-even requires `T_verify / T_AR < 4.35`, and a 2.0x speedup requires `T_verify / T_AR < 2.10`.
- On carina (RTX 3060 12 GiB, i7-6700K, 20/40 MoE resident), plain Qwen4 decode already spends 61% of wall time in host-routed MoE (7.0 ms d2h wait + 9.5 ms CPU dispatch per token). Eliminating `commit_block` replay and bounding verify batch cost are prerequisites for sidecar drafters to deliver net speedups on 4 GiB and 12 GiB cards.

---

## 2. Goals and Non-Goals

### Goals

- Support loading, quantizing, validating, and executing both `DFlash2DraftModel` and `Qwen4DSpine2DraftModel` as explicit opt-in sidecar drafters sharing the target's frozen `embeddings` and `lm_head` (`output`).
- Reuse the existing `SpeculativeDraft` trait in `cuda/src/device/generate.rs` and `engine/src/generate.rs` so the sampler, stop sets, and lossless greedy/rejection-sampling verification loop stay unchanged.
- Support standalone sidecar MCF files (`--draft-model <path.mcf>`) and embedded `draft.` prefix tensors inside a target MCF (ADR-013, zero new MCF sections).
- Compile and execute identically across `sm_86`, `sm_90`, and `sm_100` using Mantle's existing `MANTLE_CUDA_ARCH` fatbin and quantized weight formats.
- Replace full target re-prefill in `commit_block` for GDN + QSA targets with bounded-memory replay or state snapshotting.

### Non-Goals

- Training, fine-tuning, or distillation pipelines (outside Mantle's runtime scope per `AGENTS.md`).
- Breaking changes to MCF v1 structure or new MCF section numbers.
- Implicit activation of embedded `draft.` weights without an explicit CLI/API flag.
- Multi-GPU tensor parallelism or PD-disaggregated serving inside this spec.
- Support for the superseded 17 Dec 2026 DSpine2 release (`qsp_num_clusters` / `qsp_cluster_cap`).
- FP8-only kernels that exclude Ampere (`sm_86`).

---

## 3. Inspected Upstream Checkpoint Contracts

Values below were fetched directly from Hugging Face `config.json` and `model.safetensors` headers (byte-range reads, no weight downloads) and cross-checked against `z-lab/dflash/dflash/model.py` and `Tencent/DSpine/dspine_mlx/dspine_mlx/qwen4/drafter.py` (Apache 2.0).

### 3.1 `incoai/Qwen4-35B-A3B-DFlash2`

- **File:** `model.safetensors`, `790,326,328` bytes (`753.71 MiB`), `81` tensors, all `BF16`.
- **Total params:** `395,158,784`.
- **Key `config.json` fields:**
  - `architectures: ["DFlash2DraftModel"]`, `model_type: "qwen3"`
  - `hidden_size: 2048`, `intermediate_size: 6144`, `num_hidden_layers: 5`, `vocab_size: 248320`, `draft_vocab_size: 248320`
  - `num_attention_heads: 16`, `num_key_value_heads: 2`, `head_dim: 128`, `rms_norm_eps: 1e-6`
  - `is_causal: true`, `sliding_window: 2048`, `use_sliding_window: true`, `max_window_layers: 5`, all 5 `layer_types: "sliding_attention"`
  - `rope_theta: 10000000`, `partial_rotary_factor: 1.0`, `rope_is_neox_style: true`
  - `has_embed_tokens: false`, `tie_word_embeddings: false`
  - `dflash_config`: `block_size: 8`, `target_layer_ids: [19, 23, 27, 31, 35]`, `mask_token_id: 248077`, `attention_mode: "gqa"`, `conv_kernel_size: 2`, `conv_group_size: 16`, `selector_rank: 256`, `selector_top_k: 16`, `output_multiplier: 1.0`, `final_logit_softcapping: null`

| Tensor group | Count | Shape(s) | Dtype | Params | BF16 MiB |
| --- | ---: | --- | --- | ---: | ---: |
| `fc.weight` | 1 | `[2048, 10240]` | BF16 | `20,971,520` | `40.00` |
| `hidden_norm.weight`, `norm.weight` | 2 | `[2048]` | BF16 | `4,096` | `0.01` |
| `layers.*.input_layernorm.weight`, `post_attention_layernorm.weight` | 10 | `[2048]` | BF16 | `20,480` | `0.04` |
| `layers.*.attention_conv.base_kernel`, `mlp_conv.base_kernel` | 10 | `[2, 2, 2048]` | BF16 | `81,920` | `0.16` |
| `layers.*.attention_conv.kernel_projection.weight`, `mlp_conv.kernel_projection.weight` | 10 | `[512, 2048]` | BF16 | `10,485,760` | `20.00` |
| `layers.*.self_attn.{q,o}_proj.weight` | 10 | `[2048, 2048]` | BF16 | `41,943,040` | `80.00` |
| `layers.*.self_attn.{k,v}_proj.weight` | 10 | `[256, 2048]` | BF16 | `5,242,880` | `10.00` |
| `layers.*.self_attn.{q,k}_norm.weight` | 10 | `[128]` | BF16 | `1,280` | `0.00` |
| `layers.*.mlp.{gate,up}_proj.weight` | 10 | `[6144, 2048]` | BF16 | `125,829,120` | `240.00` |
| `layers.*.mlp.down_proj.weight` | 5 | `[2048, 6144]` | BF16 | `62,914,560` | `120.00` |
| `candidate_selector.hidden_projection.weight` | 1 | `[256, 2048]` | BF16 | `524,288` | `1.00` |
| `candidate_selector.{predecessor,successor}_codebook` | 2 | `[248320, 256]` | BF16 | `127,139,840` | `242.50` |

**Important upstream detail (`incoai/Qwen4-35B-A3B-DFlash2/README.md`):** SGLang requires BF16 draft KV cache (not FP4) to avoid CUDA graph capture failures. In Mantle, F16 draft SWA-2K KV for `c = 1` is `5 * 2048 * 2 * 2 * 128 * 2 B = 10.0 MiB` (`~5.6 MiB` in Q8).

### 3.2 `tencent/Qwen4-35B-A3B-DSpine2-b8`

- **File:** `model.safetensors`, `1,122,088,024` bytes (`1,070.09 MiB`), `181` tensors (`BF16`, `F32`, and one `I64`).
- **Total params:** `561,003,636`.
- **Key `config.json` fields:**
  - `architectures: ["Qwen4DSpine2DraftModel"]`, `model_type: "qwen3"`, `base_model_name_or_path: "Qwen/Qwen4-35B-A3B-FP8"`
  - `hidden_size: 2048`, `intermediate_size: 6144`, `num_hidden_layers: 5`, `vocab_size: 248320`, `draft_vocab_size: 248320`
  - `num_attention_heads: 16`, `num_key_value_heads: 2`, `head_dim: 256`, `partial_rotary_factor: 0.25`, `rope_theta: 10000000`
  - `block_size: 8`, `num_proposals: 7`, `has_embed_tokens: false`, `tie_word_embeddings: false`
  - `dflash_config`: `target_layer_ids: [19, 23, 27, 31, 35]`, `num_target_layers: 40`, `mask_token_id: 248077`, `conv_kernel_size: 2`, `conv_group_size: 16`, `zero_draft_kv: true`
  - `dspine2_config`:
    - `version: 2`, `qsa_target_layers: [23, 27, 31, 35, 39]`, `qsa_head_dim: 256`, `qsa_rotary_dim: 64`, `qsa_num_heads: 16`, `qsa_num_kv_heads: 2`, `qsa_use_qo_adapter: true`
    - `use_sublayer_conv: true`, `conv_kernel_size: 2`, `conv_group_size: 16`
    - `aux_fusion_rank: 512`, `ctx_slot_rank: 512`, `use_per_layer_ctx_inject: true`
    - `enable_clsm_gdn: true`, `gdn_layer_map: [null, null, 34, 34, 38]`, `gdn_modes: ["none", "none", "readonly", "inblock_wy", "inblock_wy"]`, `gdn_use_conv_silu: true`, `clsm_gate_mode: "static"`, `clsm_gate_base_init: 0.15`
    - `enable_qsp_bridge: true`, `qsp_core_k: 8192`, `qsp_top_m: 16`, `qsp_inject_pos: "pre_mlp"`, `qsp_hop_layers: [3, 4]`, `qsp_translator_rank: 384`, `qsp_spine_dim: 512`, `qsp_num_heads: 8`, `qsp_minimal_spine: true`
    - `tail_mode: "causal_dual"`, `tail_intermediate_size: 4096`, `tail_num_heads: 16`, `tail_use_self_attn: false`, `tail_use_lm_head_emb: false`
    - `k_sel: 2048`, `w_loc: 512`, `pass1_topk_cand: 1024`, `use_fp8_weights: true`

| Tensor group | Tensors | Key shapes & dtypes | Params | MiB |
| --- | ---: | --- | ---: | ---: |
| `aux_fusion.*` | 7 | `norms.0..4` `[2048]`, `down` `[512, 10240]`, `up` `[2048, 512]` (BF16) | `6,301,696` | `12.02` |
| `mtp_slot0.*` | 4 | `enorm`/`hnorm`/`gate` `[2048]`, `eh_proj` `[2048, 4096]` (BF16) | `8,394,752` | `16.01` |
| `slot_init.*` | 5 | `enorm`/`hnorm` `[2048]`, `down` `[3072, 4096]`, `up` `[6, 512, 2048]`, `slot_embed` `[6, 2048]` (BF16) | `18,890,752` | `36.03` |
| `context_proj.weight`, `context_norm.weight`, `layer_fusion_weights` | 3 | `[2048, 12288]` BF16, `[2048]` BF16, `[5, 6]` F32 | `25,167,902` | `48.00` |
| `layers.*.ctx_inject_{proj,gate}` | 10 | `[2048, 2048]`, `[2048]` (BF16) | `20,981,760` | `40.02` |
| `layers.*.{attn_conv,mlp_conv}.*` | 20 | `base_kernel` `[2, 2, 2048]`, `kernel_projection.weight` `[512, 2048]` (BF16) | `10,567,680` | `20.16` |
| `layers.*.qsa_reader.*` | 50 | `q_proj` `[8192, 2048]`, `k/v_proj` `[512, 2048]`, `o_proj` `[2048, 4096]`, `o_adapt_down` `[256, 2048]`, `o_adapt_up` `[2048, 256]`, `q/k_norm` `[256]`, `q_scale` `[16, 256]` (BF16), `sink_logits` `[16]` (F32) | `141,580,880` | `270.04` |
| `layers.{2,3,4}.gdn_reader.*` + `clsm_gate.base_scale` | 30 | L2: `q_proj` `[2048, 2048]`, `conv_q_weight` `[2048, 4]`, `in_proj_z` `[4096, 2048]`, `norm` `[128]`, `out_proj` `[2048, 4096]`, `base_scale` F32 `[2048]`. L3/L4 add `kv_proj` `[6144, 2048]`, `conv_kv_weight` `[6144, 4]`, `in_proj_{a,b}` `[32, 2048]`, `A_log`/`dt_bias` F32 `[32]` | `88,422,912` | `168.66` |
| `layers.*.mlp.*` | 15 | `gate/up` `[6144, 2048]`, `down` `[2048, 6144]` (BF16) | `188,743,680` | `360.00` |
| `layers.*.{input,post_attention}_layernorm.weight`, `norm.weight` | 11 | `[2048]` (BF16) | `22,528` | `0.04` |
| `bridge.*` | 21 | `core_ids` I64 `[8192]`, `pfx_{q,k,v}` `[512, 2048]`, `read_{down,gate}.{0,1}` `[384, 2048]`, `read_up.{0,1}` `[2048, 384]`, `write_projs.{0,1}` `[2048, 512]`, `{emb,read,state}_norms.{0,1}` `[2048]` (BF16), `raw_inv_temp`/`read_res_scales`/`write_scales` F32 `[2]` | `9,981,958` | `19.09` |
| `tail_corrector.*` | 5 | `h_norm`/`embed_norm` `[2048]`, `gate/up` `[4096, 4096]`, `down` `[2048, 4096]` (BF16) | `41,947,136` | `80.01` |

Note that `use_fp8_weights: true` in `dspine2_config` describes the upstream SGLang runtime preference; all safetensors payloads are stored in `BF16`, `F32`, or `I64`.

### 3.3 Quantized VRAM footprints (estimates from exact tensor shapes)

| Artifact | BF16 | `q8` (large 2D) | `nq4-32` (large 2D, controls kept) | Draft KV (`c = 1`) |
| --- | ---: | ---: | ---: | ---: |
| DFlash 2 trunk + `fc` | `510.2 MiB` | `~271 MiB` | `~155 MiB` | `10.0 MiB` F16 (`~5.6 MiB` Q8) |
| DFlash 2 `candidate_selector` codebooks | `242.5 MiB` | `~129 MiB` (or host RAM) | `~69 MiB` (or host RAM) | none |
| DSpine2 full (`561.0M` params) | `1,070.1 MiB` | `~565 MiB` | `~325 MiB` | `0.0 MiB` (reuses target QSA + GDN) |

Keeping DFlash 2's two `121.25 MiB` codebooks in host RAM (mirroring Inkling's `markov_w1` host lookup in `cuda/src/device/mtp.rs`) cuts DFlash 2 VRAM to `~165 MiB` at `nq4-32` with only `1 + 16` row lookups (`~8.5 KiB`) per slot. On DSpine2, caching `emb_core` and `lm_core` (`8,192` rows) on device costs `64 MiB` BF16 or `~18-34 MiB` quantized; alternatively, `emb_core` can gather only the `top-16` selected rows directly from target `embeddings`.

---

## 4. Architecture and Exact Forward Contracts

```mermaid
flowchart LR
    subgraph Target["Target DeviceModel (Qwen4-35B-A3B)"]
        Taps["Taps: layers 19,23,27,31,35 + h_prev"]
        QSA["Live QSA KV cache + selected indices"]
        GDN["Live GDN S_{a-1} (L34, L38) + c_{-3:-1}"]
        Tables["Frozen E & W_lm"]
    end

    subgraph DFlash2["DFlash 2 Sidecar (8 rows, own SWA-2K KV)"]
        DF_In["fc + hidden_norm -> K/V ctx; [anchor, 7x MASK]"]
        DF_Tr["5x (DynamicConv2 -> Causal SWA-2K -> DynamicConv2 -> MLP)"]
        DF_Sel["W_lm top-16 + low-rank path selector"]
        DF_In --> DF_Tr --> DF_Sel
    end

    subgraph DSpine2["DSpine2 Sidecar (7 rows, zero draft KV)"]
        DS_In["aux_fusion + mtp_slot0 + slot_init + ctx_inject"]
        DS_Tr["5x (DynamicConv2 -> QSA reader + [GDN read/WY] -> [Bridge @ L3,L4] -> DynamicConv2 -> MLP)"]
        DS_Tail["Pass-1 W_lm top-1024 -> 7x tail_corrector rescore"]
        DS_In --> DS_Tr --> DS_Tail
    end

    Taps --> DF_In
    Taps --> DS_In
    QSA --> DS_Tr
    GDN --> DS_Tr
    Tables --> DF_Sel
    Tables --> DS_In
    Tables --> DS_Tail
    DF_Sel --> Verify["Target Verify (B=8) + Fast GDN Rollback"]
    DS_Tail --> Verify
```

### 4.1 Shared primitive: Two-tap grouped dynamic causal convolution

Both `incoai/Qwen4-35B-A3B-DFlash2` (`attention_conv`, `mlp_conv`) and `tencent/Qwen4-35B-A3B-DSpine2-b8` (`attn_conv`, `mlp_conv`) use the identical module (`conv_kernel_size = 2`, `conv_group_size = 16`, `groups = H / 16 = 128`, `2 * 2 * 128 = 512`):

- `dynamic = x_norm @ kernel_projection.weight.T` -> shape `[B, 2, 2, groups]` (`[stage in {pre, post}, tap in {0, 1}, group]`).
- For each stage (`base = base_kernel[stage]` of shape `[2, H]`), with `prev` zero-padded at slot `0`:

```text
y[t, g, c] = (base[0, g, c] + dynamic[t, stage, 0, g]) * x[t, g, c]
           + (base[1, g, c] + dynamic[t, stage, 1, g]) * x[t - 1, g, c]
```

- `prepare` runs on `rmsnorm(h)` before attention or MLP; `finish` runs on the attention or MLP output before adding the residual.

### 4.2 DFlash 2 forward contract

1. **Tap projection:** Concatenate the 5 target hidden states (`target_layer_ids = [19, 23, 27, 31, 35]`) along the hidden dim (`[ctx_len, 10240]`), project via `fc.weight` (`[2048, 10240]`), and apply `hidden_norm` (`RMSNorm`).
2. **Draft KV injection:** For each layer, project `target_hidden` through `k_proj`/`v_proj`, apply `k_norm` and NeoX RoPE (full `head_dim = 128`, `theta = 1e7`), and store into the layer's F16 or Q8 SWA-2K ring cache.
3. **Block pass (`B = 8` rows):** `[embed(anchor), embed(mask_token_id) x 7]`. Each of 5 layers runs:
   - `input_layernorm` -> `attention_conv.prepare` -> causal GQA over `[swa_prefix, block_rows]` (note: `is_causal: true` in `config.json`, `sliding_window: 2048`) -> `attention_conv.finish` -> residual add.
   - `post_attention_layernorm` -> `mlp_conv.prepare` -> SwiGLU MLP -> `mlp_conv.finish` -> residual add.
   - Final `norm`. Discard the draft KV writes from the 7 masked rows (`crop` back to `start`).
4. **Candidate path selector (rows `1..7`):**
   - `logits = compute_logits(h[1..8], target.lm_head)` (`[7, V]`).
   - Take `unary, candidates = topk(logits, 16)` per slot (`sorted = false`).
   - `h_sel = h[1..8] @ hidden_projection.weight.T` (`[7, 256]`).
   - Sequential loop `pos = 0..7` starting with `predecessor = anchor`:

```text
score[k] = unary[pos, k]
         + dot(predecessor_codebook[predecessor] * h_sel[pos],
               successor_codebook[candidates[pos, k]])
```

   - Under greedy decoding, pick `argmax(score)`. Under sampling (`T > 0`), sample from `softmax(score / T)` and retain `(candidates[pos], q[pos])` for lossless target rejection sampling.

### 4.3 DSpine2 forward contract (subtle parity details)

All details below match `Tencent/DSpine/dspine_mlx/dspine_mlx/qwen4/drafter.py` (at commit `3408a47`) and the inspected `config.json`.

**Offline weight folds permitted at load/pack time (F32 multiply, stored once):**

- `mtp_eh = mtp_slot0.eh_proj.weight * mtp_slot0.gate[:, None]`
- `w_ctx_inject[l] = layers.{l}.ctx_inject_proj.weight * layers.{l}.ctx_inject_gate[:, None]`
- `gdn_out_proj[l] = layers.{l}.gdn_reader.out_proj.weight * layers.{l}.clsm_gate.base_scale[:, None]`
- `bridge_read_up[h] = bridge.read_up.{h}.weight * bridge.read_res_scales[h]`
- `q_norm_1p = 1.0 + q_norm.weight`, `k_norm_1p = 1.0 + k_norm.weight`, `q_scale_1p = 1.0 + q_scale` (Gemma-style `1 + w` unit-offset scales; do **not** treat these as plain `w`).

**Target inputs at committed position `a` (`valid = a > 0`):**

- `h_prev` (`[H]`): target final hidden state at `a - 1`.
- `aux_prev` (`[5, H]`): target mixer inputs captured at layers `id + 1` = **`[20, 24, 28, 32, 36]`** at position `a - 1` (off-by-one from `target_layer_ids = [19, 23, 27, 31, 35]` because Tencent hooks layer `id + 1`'s input).
- `qsa_kv[l]`: target QSA K/V rows selected for target layers `[23, 27, 31, 35, 39]` (`k_sel = 2048`, `w_loc = 512`).
- `gdn_state[tl]` and `gdn_bnd_x[tl]` for `tl in {34, 38}`: recurrent state `S_{a-1}` (`[32, 128, 128]`) and the last 3 same-document mixer inputs `c_{-3:-1}` (`[3, H]`) with `bnd_valid[0..3]`.

**Stages (`B = 7` rows, predicting `y_1..y_7` directly without an anchor row in the trunk output):**

1. **Entry & slot init:**
   - `raw_e = target.embed[anchor]`, `anc_rms = sqrt(max(mean(raw_e^2), 1e-6))`.
   - `h_fused = h_prev + up(silu(down(concat_i rms(aux_prev[i], aux_fusion.norms[i]))))` (zeroed when `!valid`).
   - Slot 0: `h0 = raw_e + mtp_eh @ concat(rms_e_mtp, rms_h_mtp)` (just `raw_e` when `!valid`).
   - Slots `1..6`: `si_lat = silu(si_down @ concat(rms_e_si, rms_h_si)).reshape(6, 512)`, `hs = anc_rms * (slot_embed + einsum("jr,jrh->jh", si_lat, si_up))`.
   - Per-layer context injection: `taps6 = [aux_prev, h_prev]`, `raw_ctx[l] = context_proj(taps6.flatten()) + (softmax(layer_fusion_weights, -1) @ taps6)[l]`, `ctx_delta[l] = w_ctx_inject[l] @ rms(raw_ctx[l], context_norm)`. Add `ctx_delta[l]` to `h` before `layers.{l}.input_layernorm` when `valid`.
2. **Trunk layer `l in 0..4`:**
   - `attn_conv.prepare(hn)` -> `hn_conv`.
   - **`qsa_reader`:** fused `q_proj` splits `[q (16*256), gate (16*256)]`; `q` and `k_blk` apply `q/k_norm_1p`, partial NeoX RoPE over first `64` dims (`partial_rotary_factor = 0.25`, `theta = 1e7`), and `q_scale_1p` on `q`. Attention is **causal** across the 7 block rows, combines with the selected target prefix KV (`logaddexp(lse_pre, lse_blk)`), adds per-head **`sink_logits`** (`logaddexp(lse_kv, sink)`), multiplies by `sigmoid(gate)`, and projects via `o_proj`.
   - **Q/O adapter:** `ao += o_adapt_up(silu(o_adapt_down(ao)))`.
   - **`gdn_reader` (`l = 2`: `readonly` on target L34; `l = 3, 4`: `inblock_wy` on target L34, L38):**
     - Prepend 3 same-document boundary rows (`bnd_qkv`, masked to zero where `!bnd_valid`) before `Conv4` (static `[C, 4]` F32 weights) + `SiLU` + per-head L2 norm (`rsqrt(sum + 1e-6)`).
     - `l = 2` (`readonly`): `o = (q @ S) * D^-0.5` (`D = 128`).
     - `l = 3, 4` (`inblock_wy`): compute `g = -exp(A_log) * softplus(a + dt_bias)` (clamped at 20), `beta = sigmoid(b)`, `cg = cumsum(g)`, strict lower-triangular `L = (K @ K^T) * beta * exp(cg_i - cg_j)`. Because `L` is `7x7` strictly lower triangular, `L^7 = 0`, so `(I + L)^-1 = (I - L)(I + L^2)(I + L^4)` in 4 small matrix multiplies without mutating target `S`.
     - Gate output by `rms_norm(o, norm_w) * sigmoid(in_proj_z)` and project via folded `gdn_out_proj`.
   - `attn_conv.finish(ao)` + residual.
   - **Token Spine bridge (`l in {3, 4}`, pre-MLP):**
     - Rows `0..5` apply `read_norm` + rank-384 SwiGLU residual -> dot against `lm_core` (`8,192` rows at `core_ids`) -> top-16 -> `softmax(logits * beta)` where `beta = 0.5 + 11.5 * sigmoid(raw_inv_temp[hop])` -> weighted sum of `emb_core[ids]`.
     - Prepend `raw_e` (row 0) -> `e_in` (`[7, H]`).
     - 8-head causal ALiBi cross-attention (`spine_dim = 512`, `hd = 64`, slopes `-0.25 * 2^(i/7)` for `i in 0..7`) with Q from `rms(h, state_norm)` and K/V from `rms(e_in, emb_norm)`.
     - Residual: `h += rms(h) * write_scale[hop] * write_proj(u)` (RMS floor `1e-30`).
   - `post_attention_layernorm` -> `mlp_conv.prepare` -> SwiGLU MLP -> `mlp_conv.finish` -> residual.
   - Final `norm.weight` -> `h_raw` (`[7, H]`).
3. **Fused Readout (`tail_corrector`):**
   - Pass 1: `p1 = target.lm_head(h_raw)` (`[7, V]`) -> retain `cand[0..7, 0..1024]`.
   - Pass 2 (sequential `s = 0..6`, starting with `cur = anchor`):
     - `cat = [rms(h_raw[s], tail_corrector.h_norm), rms(target.embed[cur], tail_corrector.embed_norm)]`
     - `x = h_raw[s] + down(silu(gate(cat)) * up(cat))`
     - `scores = target.lm_head.dot(cand[s], x)` (`1,024` gathered rows only)
     - Greedy: `cur = cand[s, argmax(scores)]`. Stochastic: apply `top_k` / `top_p` / `min_p` over `scores / T` (keeping top-1), sample `cur`, and return `(cand[s], probs[s])` for exact rejection sampling against the target distribution.

---

## 5. Kernel Reuse Matrix and Portability (`sm_86`, `sm_90`, `sm_100`)

All CUDA kernels build through `cuda/build.rs`'s `PORTABLE_CUDA_ARCHES = &[75, 80, 86, 89, 90, 100, 120]` (`MANTLE_CUDA_ARCH`). No kernel in this design requires FP8 tensor cores or `sm_90+`-only instructions; optional `sm_90+` PDL stays behind `cuda/kernels/pdl.h` (`__CUDA_ARCH__ >= 900`).

| Requirement | Existing Mantle asset | Required work |
| --- | --- | --- |
| Non-causal / causal block attention over F16/Q8 prefix KV | `sigma_block_attn_kernel` (`cuda/kernels/sigma.cu:107-220`) | Add `causal_in_block` flag (for DFlash 2 `is_causal: true` and DSpine2 causal 7-row block), `_dev` position pointer variant (mirroring `attention_mtp_block_f16_dev_kernel` in `cuda/kernels/mtp.cu:176-196`), optional per-head `sink_logits` term, and sparse gathered-index prefix reader for DSpine2 QSA. |
| Target QSA sparse index and KV gather | `qsa.cu` / `cuda/src/qsa.rs` (`qsa_score_blocks_u64_dev`, `qsa_select_positions_dev`, `gather_kv_f16`, `gather_kv_q8`) | Direct reuse. Capture the selected block/position indices produced by Qwen4 layers `[23, 27, 31, 35, 39]` during verify/prefill (zero extra scoring). |
| DeltaNet `Conv4 + SiLU` and compact-WY | `deltanet_recurrent.cu:1467-1760` (`deltanet_chunk_prepare_128_kernel`, `deltanet_chunk_scan_128_kernel`) | New standalone non-mutating `7x7` F32 compact-WY kernel `(I - L)(I + L^2)(I + L^4)` + 3-row boundary `Conv4 + SiLU`. Avoids mutating target `S`, avoids padding 7 rows to 16-row FP16 tensor-core pieces, and runs identically on `sm_86`, `sm_90`, and `sm_100`. |
| Two-tap grouped dynamic causal conv | None (`shortconv.cu` is gated `c * conv(b * x)`) | **New shared kernel** (`grouped_dynamic_conv2_f32`): one warp-friendly kernel shared by both DFlash 2 and DSpine2 (`prepare` and `finish` stages, `B <= 16`). |
| Top-K shortlist over `W_lm` / `lm_core` | `lm_head_screen.cu` / `cuda/src/screen.rs` (2-bit DP4A proxy, `SCREEN_MAX_CAND = 128`); `dsa_radix_select_kernel` (`cuda/kernels/mistral5.cu:128-160`) | Adapt 2-bit packing for batched `B=7` `W_lm` screening (top-1024) on `q8`, `k4`, `k6`, `nq4`, `aq4`, and `bf16` without FP8; reuse `dsa_radix_select_kernel`'s standalone deterministic `cub::BlockScan` radix select over `uint64_t` keys for Token Spine top-16 (`8,192` rows) and Fused Readout top-1024 (over `V`). |
| Gathered `K`-row dot product | Existing row-format decoders (`q8_dot.h`, `k4_dot.h`, `k6_dot.h`, `table_dot.h`, `aq4_decode.cu`) | **New thin kernel** (`lm_head_gather_dot`): computes `W_lm[cand[0..K]] . x` for `K = 1024` (DSpine2 Pass-2) and `W_lm` / codebook gather for DFlash 2. |
| Low-rank `o_adapt` & gated GDN output norm | `adapter_up_add_quant_q8_dp4a_kernel` (`cuda/kernels/latent_loop.cu:517-540`); `group_rmsnorm_gated_f32_kernel` (`cuda/kernels/latent_loop.cu:367`) | Direct pattern/kernel reuse: `adapter_up_add_quant_q8_dp4a_kernel` handles rank-256 `q8` DP4A residual adapters (matches DSpine2's `o_adapt_{down,up}`), and `group_rmsnorm_gated_f32_kernel` matches GDN's `rms_norm(o, norm_w) * sigmoid(z)`. |
| DFlash 2 candidate path selector | None | **New tiny kernel** (or warp loop): 7 sequential steps over `top_k = 16`, `rank = 256` with host-RAM or GPU-resident codebooks. |
| DSpine2 Token Spine (QSP bridge) | `sigma_softmax_e_f64_kernel` (`cuda/kernels/sigma.cu:368-410`, pattern only: F64, full-vocab, capped at `SIGMA_MAX_EMBED_DIM = 64`) | **New fused kernel**: top-16 F32/BF16 expectation at `H = 2048` + 8-head `7x7` causal ALiBi cross-attention (`hd = 64`) + RMS-scaled writeback; reuses existing matvec/GEMM and `silu_mul` for `read_gate/down/up` and `write_proj`. |
| DSpine2 entry / slot init & pair norms | `mtp_mix_taps_f32_kernel` (`cuda/kernels/mtp.cu:9-29`); `rms0_concat_pair_f32_kernel` (`cuda/kernels/block_residual.cu:755-785`); `block_residual_multi_f32_kernel` (`cuda/kernels/block_residual.cu:232`) | Add optional per-half weights (`enorm`/`hnorm`) to `rms0_concat_pair_f32_kernel` for `mtp_slot0`, `slot_init`, and `tail_corrector`; mirror `block_residual_multi_f32_kernel` for `layer_fusion_weights @ taps6`. Add small kernel for `aux_fusion` and `slot_init` (`[6, 512, 2048]`). |
| Graph capture & host driver | `GraphCache` (`cuda/src/device/mtp.rs`), `engine/src/dspark.rs` | Reuse `GraphCache` to capture each drafter's full block pass (and DSpine2's 7-step tail walk) in one static CUDA graph keyed by shape. |

**SM-specific notes:**
- `sm_86` (RTX 3050 / 3060): keep static shared memory <= 48 KiB (carveout <= 100 KiB), use DP4A / `m16n8k16` FP16/BF16 MMA and F32 reductions.
- `sm_90` (H100 / H200) and `sm_100` (Blackwell): same numerical kernels run natively via fatbin; optional PDL launch hints go behind `pdl.h`. Validate fatbin build across `MANTLE_CUDA_ARCH=86,90,100+ptx`.

---

## 6. Verification Rollback Redesign (Phase 0 Prerequisite)

On hybrid GDN + QSA targets, eliminating `commit_block`'s target re-prefill comes before drafter speedups:

| Mode | VRAM overhead (Qwen4: 30 GDN, `32` v-heads, `128x128`, `cap = 8`) | `commit_block(keep)` work | Default target |
| --- | ---: | --- | --- |
| **Snapshot mode** (`intermediate_ssm[0..B]`) | `480 MiB` F32 (`240 MiB` BF16) + `~24.9 MiB` conv/tail snapshots | O(1) D2D copy of slot `keep - 1` into live state; zero replay | `>= 12 GiB` free VRAM (`sm_90`, `sm_100`, 3060 when budget allows) |
| **Compact replay mode** (pre-block `S_0` + per-step `(qkv, a, b, ngram, qk)`) | `60 MiB` F32 (`30 MiB` BF16) `S_0` + `~3.1 MiB` conv/tail + `~8.0 MiB` F32 step log | Re-run only `keep <= 7` lightweight GDN/n-gram/QSA updates on GPU; zero attention, zero MoE, zero host CPU dispatch | Tight VRAM (RTX 3050 4 GiB) |

In both modes:
- QSA layers snapshot only `qsa_tail` (`ratio * head_dim` floats per QSA layer) and rewind `pos = start + keep`. KV rows written past `start + keep` are overwritten by the next step.
- Verify also captures the exact `h_prev`, `aux_prev` (`[20, 24, 28, 32, 36]`), `c_{-3:-1}` (`L34`, `L38`), and `qsa_indices` (`[23, 27, 31, 35, 39]`) at every verify row `0..B-1`, so after `commit_block(keep)` the drafter reads slot `keep - 1` directly with zero extra sync or replay.
- `host_routed` optimization note: verify blocks share routed experts across `n + 1` rows; deduplicating expert weight loads per layer across the batch should be benchmarked alongside Phase 0.

---

## 7. MCF Packaging, CLI Contract, and Quantization Policy

### 7.1 Container layout (zero MCF format changes)

Two layouts are supported, using existing MCF v1 sections and ADR-013 rules (`DECISIONS.md:267-312`):

1. **Standalone sidecar MCF (default for swappable drafters):** packed via `mantle pack` from the HF directory (`config.json` in `0x0100`, tensors in `0x0003`/`0x0004`). Selected at runtime via `--draft-model <path.mcf>`. Does not duplicate `embeddings` or `lm_head`.
2. **Embedded prefix (`draft.` inside target MCF):** packed via `--extra-weights draft=model.safetensors`, with `dflash_config` / `dspine2_config` copied into target `0x0100 config.json`. Never enabled automatically; requires an explicit runtime flag.

### 7.2 Loader validation invariants

Reject before allocating device buffers if any check fails:

- Reject superseded DSpine2 checkpoints containing `qsp_num_clusters` or `qsp_cluster_cap`.
- Verify `vocab_size`, `hidden_size`, `draft_vocab_size == vocab_size` (for v1), and `mask_token_id < vocab_size`.
- Verify every index in `target_layer_ids` (and `id + 1` for DSpine2 `aux_prev`), `qsa_target_layers`, and `gdn_layer_map` is in range of the loaded target's layer list and matches the target layer type (QSA layer for `qsa_target_layers`, GDN layer for `gdn_layer_map`).
- Verify QSA `head_dim`, `kv_heads`, `rotary_dim` and GDN `k_heads`, `v_heads`, `head_dim` match the target layers read in place.
- Verify standalone `--draft-model` and `--mtp` / `--lookup` mutual exclusion unless explicitly overridden.

### 7.3 Quantization policy (`model/src/roles.rs`)

Add `DFlash2DraftModel` and `Qwen4DSpine2DraftModel` tensor classification so `mantle quantize` applies `MandatoryKeep` to sensitive control tensors:

- **Always `MandatoryKeep` (F32/BF16):** `*.base_kernel`, `*.norm*`, `*_norm*`, `*.q_scale`, `*.sink_logits`, `*.clsm_gate.base_scale`, `*.ctx_inject_gate`, `mtp_slot0.gate`, `layer_fusion_weights`, `slot_init.slot_embed`, `bridge.core_ids`, `bridge.raw_inv_temp`, `bridge.read_res_scales`, `bridge.write_scales`, `gdn_reader.conv_*_weight`, `gdn_reader.A_log`, `gdn_reader.dt_bias`, `gdn_reader.in_proj_a`, `gdn_reader.in_proj_b`.
- **Quantizable (`q8` / `nq4-32` / `tc`):** `fc.weight`, `context_proj.weight`, `aux_fusion.{down,up}`, `slot_init.{down,up}`, `mtp_slot0.eh_proj`, `layers.*.ctx_inject_proj`, `layers.*.qsa_reader.{q,k,v,o}_proj`, `o_adapt_{down,up}`, `layers.*.gdn_reader.{q,kv,in_proj_z,out}_proj`, `layers.*.mlp.{gate,up,down}_proj`, `attn_conv/mlp_conv.kernel_projection`, `bridge.{pfx_q,pfx_k,pfx_v,read_down,read_gate,read_up,write_projs}`, `tail_corrector.{gate,up,down}_proj`.
- **Codebooks (`DFlash 2`):** `candidate_selector.{predecessor,successor}_codebook` support either GPU-resident (`bf16`/`q8`/`nq4`) or host-RAM residency (`--draft-host-codebooks`, default `auto` when remaining VRAM headroom is tight).

### 7.4 CLI surface

Reuse existing `--draft-model <PATH>` in `app/src/main.rs` and `app/src/turn.rs` (removing the CPU-only restriction for CUDA-supported drafters):

- `--draft-model <PATH>` auto-detects `Qwen3DSparkModel`, `DFlash2DraftModel`, or `Qwen4DSpine2DraftModel` from the sidecar's `0x0100 config.json` (never from filenames or target metadata).
- `--draft-tokens <N>` overrides block proposals (`1..=block_size - 1`).
- `--draft-verify-rollback <auto|snapshot|replay>` controls Phase 0 GDN rollback policy (`auto` picks `snapshot` when VRAM headroom permits, else `replay`).
- `--draft-sidecar` (future) activates embedded `draft.` tensors inside a target MCF when `--draft-model` is absent.

---

## 8. Integration with `SpeculativeDraft` and Verification

Both drafters implement `SpeculativeDraft` in `cuda/src/device/generate.rs` (and CPU fallback in `engine/src/` for tiny oracle parity tests):

- `DeviceModel` gains `sidecar_draft: Option<Box<dyn DeviceSidecarDrafter>>` (mutually exclusive with `mtp` and `nextn_mtp` during a run).
- **Hook 1 (Prefill & verify tap capture):** When a sidecar drafter is active, `prefill_owned_layers_target` and `run_verify_block_inner` record:
  - DFlash 2: intermediate taps at `target_layer_ids` (`[19, 23, 27, 31, 35]`).
  - DSpine2: `h_prev`, `aux_prev` at `target_layer_ids + 1` (`[20, 24, 28, 32, 36]`), `c_{-3:-1}` at GDN layers `(34, 38)`, and target QSA selected index pointers at `[23, 27, 31, 35, 39]`.
  - When no sidecar drafter is loaded, zero capture buffers are allocated and zero hooks run.
- **Hook 2 (Rejection sampling parity):**
  - Greedy (`T == 0`): exact `target_argmax[k] == draft[k]` loop, identical to `speculate_greedy` in `cuda/src/device/generate.rs`.
  - Stochastic (`T > 0`): pass candidate shortlist `(cand_ids, cand_probs)` to `accept_block` (extending `SpeculateOracle` with sparse candidate probabilities so rejection sampling does not materialize `[7, 248320]` dense draft probability arrays).
- **Hook 3 (Reset / truncate / checkpoint):**
  - DFlash 2 rewinds its SWA-2K ring cache on `truncate(pos)`.
  - DSpine2 is stateless across turns beyond its copied `h_prev`, `aux_prev`, and `c_{-3:-1}` ring buffers (zero KV cache to truncate or checkpoint).

---

## 9. Testing, Parity Gates, and Benchmarks

Follow `AGENTS.md` rules (discrimination checks, full-output checks, active branches, no ambient `MANTLE_*` env dependence):

1. **Unit & kernel parity (`cuda/tests/`):**
   - `grouped_dynamic_conv2`: compare against F32 host reference at `B = 1, 7, 8`, including slot-0 zero-padding and non-identity `base_kernel` + `dynamic` scales. Print wrong-stage and wrong-tap discrimination error.
   - `compact_wy_7x7`: compare non-mutating `inblock_wy` + 3-row boundary `Conv4` (testing both all-valid and partially masked `bnd_valid`) against sequential 7-step F32 recurrence. Verify target `S_{a-1}` buffer is bit-identical before and after.
   - `qsp_bridge`: compare top-16 selection, `beta`, causal ALiBi cross-attention, and RMS writeback against reference. Test with `valid = false` and non-uniform `raw_inv_temp`.
   - `tail_corrector` and `candidate_selector`: full-score parity and greedy/stochastic token selection parity over crafted shortlists; test `min_p`/`top_p`/`top_k` keeping top-1.
   - `sigma_block_attn` extensions: test `causal_in_block = true`, `_dev` position pointer, non-zero `sink_logits`, and sparse gathered-index reader against exact F32 attention.
2. **Oracle fixture parity:**
   - Generate tiny synthetic fixtures (seeded weights, BF16 reference from `z-lab/dflash` and `Tencent/DSpine`) in `oracle/dflash2/` and `oracle/dspine2/` so default CPU and CUDA CI verify exact token-for-token draft proposals without needing the 35B checkpoint.
3. **End-to-end lossless parity on `Qwen4-35B-A3B`:**
   - Run `Qwen4-35B-A3B` greedy decode with `--temp 0` plain vs `--draft-model` (DFlash 2 and DSpine2): output tokens must match **byte-for-byte**.
   - Run stochastic sampling (`T = 0.6, p = 0.95, k = 20`) and check distribution consistency / zero panics across partial-accept lengths `0..7`.
4. **Performance gates (before and after, same binary/worktree):**
   - Measure `T_AR`, `T_verify(B=8)`, `T_draft`, `MAL`, and `S_b` (equation 4) on:
     - RTX 3050 4 GiB (helix, `compact replay` rollback, host-routed MoE)
     - RTX 3060 12 GiB (carina, `snapshot` vs `replay` rollback, 20/40 resident)
     - Hopper `sm_90` (RunPod via `mantle-runpod-bench`, `snapshot` rollback, all-GPU MoE)
   - Verify `MANTLE_CUDA_ARCH=86,90,100+ptx` builds cleanly with zero warnings (`just check`, `just check-cuda`, CUDA clippy).

---

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| `T_verify / T_AR` stays > 2.5x on host-routed MoE (RTX 3050 4 GiB) | Even `MAL = 4.5` yields weak or negative speedup | Run Phase 0 rollback + `T_verify(B=8)` benchmark **before** investing in full fused drafter kernels; batch/dedupe expert reads across the `B=8` verify block. |
| Pass-1 `W_lm` matvec (`[7, 248320]`) dominates `T_draft` | Slow drafting on quantized heads or small cards | Reuse 2-bit `lm_head_screen` proxy (extended to `B=7`, top-1024) on `sm_86`/`sm_90`/`sm_100` instead of reading full `W_lm` twice. |
| Subtle BF16 / `1 + w` / tap off-by-one drift lowers MAL silently | Drafter compiles and stays lossless, but acceptance collapses | Gate on `oracle/` fixtures comparing intermediate activations (`h_fused`, `h_raw`, `scores0..6`) against upstream `mlx`/`torch` traces; verify `aux_capture_layers = target_layer_ids + 1`. |
| Stale `17 Dec 2026` DSpine2 checkpoint downloaded | Missing/mismatched tensor keys | Explicit config rejection on `qsp_num_clusters` / `qsp_cluster_cap` with clear upgrade error message. |
| `qsa_reader` uses `fused_q_gate` + `o_adapt` + `sink_logits` + partial RoPE (64/256) | Shape mismatch if forced through plain attention | Dedicated `QsaReader` struct reusing existing `fused_q_gate`, `apply_rope_rows_dev`, and extended `sigma_block_attn`. |
| DFlash 2 `candidate_selector` codebooks add `242.5 MiB` BF16 | Crowds RTX 3050 4 GiB VRAM | Default to host-RAM codebook lookup when VRAM is tight (8.5 KiB per slot). |

---

## 11. Implementation Phases

1. **Phase 0: Verify rollback & measurement baseline.** Implement `snapshot` and `compact replay` GDN rollback + `qsa_tail` save/restore on Qwen4 verify blocks. Benchmark `T_AR` and `T_verify(B=8)` on RTX 3050, RTX 3060, and (optionally) `sm_90`. Confirm `T_verify / T_AR` clears the break-even bound.
2. **Phase 1: Shared primitives & packaging.** Add `DFlash2DraftModel` / `Qwen4DSpine2DraftModel` config parsing, validation, and `TensorRole` protection in `model/`; add `grouped_dynamic_conv2_f32` and extended `sigma_block_attn` (`causal_in_block`, `_dev`, `sink_logits`, sparse index reader); extend `SpeculateOracle` with sparse candidate probabilities.
3. **Phase 2: DFlash 2 sidecar (CUDA + tiny CPU oracle).** Pack `incoai/Qwen4-35B-A3B-DFlash2` (`bf16`, `q8`, `nq4-32`), implement `DeviceDFlash2` with host-or-GPU codebooks, wire `--draft-model`, pass `oracle/dflash2/` and Qwen4 lossless parity + perf benches. (Optionally lift `DSpark` onto the same CUDA path for `MiniCPM5-2B-DSpark.k4m.mcf`.)
4. **Phase 3: DSpine2 sidecar (CUDA + tiny CPU oracle).** Pack `tencent/Qwen4-35B-A3B-DSpine2-b8` (`bf16`, `q8`, `nq4-32`), add `compact_wy_7x7`, `qsp_bridge`, `slot_init`, `lm_head_screen` top-1024 batch extension, and `tail_corrector`, capture full static CUDA graph, pass `oracle/dspine2/` and Qwen4 lossless parity + perf benches across 2K and 32K+ context.
5. **Phase 4: Multi-arch hardening & tuning.** Verify `MANTLE_CUDA_ARCH=86,90,100+ptx` builds, test `sm_90` RunPod benchmark (and `sm_100` if accessible), add optional PDL hints behind `pdl.h`, and compare `q8` vs `nq4-32` MAL drop vs VRAM savings.

---

## 12. Open Questions

1. **DFlash 2 `candidate_selector` on host RAM vs quantized GPU:** measure latency difference of `1 + 16` host lookups per slot vs `69 MiB` `nq4-32` on device on RTX 3050 and 3060.
2. **DSpine2 `lm_core` / `emb_core` caching:** measure whether materializing `8,192` rows in `q8` (`~34 MiB`) beats gathering directly from Qwen4's `embeddings` / `lm_head` on every draft round.
3. **Sparse QSA index reuse when target verify skips scoring (`pos <= budget`):** when `pos` is shorter than the QSA budget, confirm `qsa_reader` reads the dense prefix slice `[0..pos)` cleanly without allocating a fake index buffer.
4. **Quantization sensitivity of `qsa_reader.q_proj` and `tail_corrector`:** measure MAL delta of `q8` vs `nq4-32` on `Qwen4-35B-A3B-DSpine2-b8` against BF16 reference (especially on `<think>` and long-context code suites).
