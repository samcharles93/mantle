# DSpine2 Tiny Oracle Fixture and Verified Math

Synthetic BF16/F32/I64 sidecar fixture for `Qwen4DSpine2DraftModel` (`oracle/dspine2/`), matching `dspine2.pdf` and `Qwen4-35B-A3B-DSpine2-b8`.

## Verified DSpine2 Equations (for Wave 2)

Checked directly against `dspine2.pdf`, `Qwen4-35B-A3B-DSpine2-b8/config.json`, `Qwen4-35B-A3B-DSpine2-b8/README.md`, and tensor weight statistics in `Qwen4-35B-A3B-DSpine2-b8/model.safetensors`:

1. **`q_proj [8192, 2048]` split layout in `qsa_reader`:**
   - **Per-head interleaved `[num_heads, 2 * head_dim]`** (`[16, 512]` in the 35B checkpoint, where each head block holds `[Q (256), gate (256)]`), **NOT** flat `[4096 Q, 4096 gate]`.
   - Verified on `Qwen4-35B-A3B-DSpine2-b8/model.safetensors`: across all 5 layers, even 256-row blocks (`0, 2, ..., 30`) show anisotropic rotary-vs-nonrotary RMS ratios (`1.07x` in L0/L2, `1.055x` in L3, `1.027x` in L4) while odd blocks (`1, 3, ..., 31`) are isotropic (`~1.00x`) with lower gate norms (`0.0357` vs `0.0415` in L3). Matches `split_fused_q_gate` in `engine/src/forward/attention.rs`.

2. **`gdn_reader` gating activation:**
   - **`sigmoid(in_proj_z)`** (NOT `silu(in_proj_z)`).
   - `o_gated = rmsnorm(o_lin, gdn_reader.norm.weight, eps) * sigmoid(in_proj_z)`, matching Qwen4's `output_gate_type = "sigmoid"` and `drafter-sidecar-spec.md`. Note `gdn_reader.norm.weight` uses plain `w` (mean `1.245` in the published checkpoint, not `1 + w`), and `gdn_out_proj` multiplies by `clsm_gate.base_scale` (`F32`).

3. **`bridge` ALiBi 8-head slope formula:**
   - **`slope[i] = -0.25 * 2^(i / 7)` for `i in 0..7`** (`[-0.25, ..., -0.50]`), **NOT** standard Press et al. decreasing slopes `2^(-8/n * (i+1))`.
   - Applied as `score[row, j] = (q @ k^T) / sqrt(hd) + slope[i] * (row - j)` for causal `j <= row` (`row - j >= 0`, `hd = spine_dim / 8`). Standard ALiBi slopes decay down to `-0.0039`, which vanishes over a 7x7 block; `-0.25 * 2^(i/7)` spans `[-0.25, -0.50]` so every head focuses within the 7-slot block.

4. **`layer_fusion_weights`, `tail_corrector` concat order, and `1 + w` unit-offset rule:**
   - **`layer_fusion_weights` (`[num_layers, num_taps]` = `[5, 6]` in 35B, `F32`):** softmax along the last axis `softmax(layer_fusion_weights, dim=-1)`, producing weights per draft layer `l` that sum to `1` across `taps = [aux_prev[0..n_aux], h_prev]`. Verified on the published checkpoint where `softmax(..., dim=-1)` yields a clean diagonal progression from tap 2 in layer 0/1 to tap 5 (`h_prev`) in layer 4.
   - **`tail_corrector` concat order:** **`[rms_h, rms_emb]`** = `[rmsnorm(h_raw[s], h_norm), rmsnorm(embed[cur], embed_norm)]` (Eq. 3 of `dspine2.pdf`), which is the reverse of `mtp_slot0` and `slot_init` (`[rms_e, rms_h]`, Appendix A.1 of `dspine2.pdf`).
   - **`1 + w` unit-offset rule:** `qsa_reader.q_norm.weight`, `qsa_reader.k_norm.weight`, and `qsa_reader.q_scale` (`[num_heads, head_dim]`) all apply **`1.0 + w`**. Verified on the published checkpoint where `q_scale` has `mean = -0.0116, range [-0.125, +0.125]` and `q_norm`/`k_norm` have `mean ~ 0.55, min ~ -0.996`. Execution order in `qsa_reader`: `q_norm_1p -> partial NeoX RoPE -> q_scale_1p` on Q; `k_norm_1p -> partial NeoX RoPE` on K. All other DSpine2 norms (`aux_fusion.norms.*`, `mtp_slot0.{enorm,hnorm}`, `slot_init.{enorm,hnorm}`, `context_norm`, `input_layernorm`, `post_attention_layernorm`, `norm`, `gdn_reader.norm`, `bridge.*_norms`, `tail_corrector.{h,embed}_norm`) use plain `w` (all initialized around `1.0` in the published checkpoint).

## Files

- `generate_fixture.py`: deterministic generator (`python3 generate_fixture.py`)
- `tiny-model/config.json`: tiny `Qwen4DSpine2DraftModel` config
- `tiny-model/model.safetensors`: 124 tensors (`BF16` weights/norms, `F32` control vectors `layer_fusion_weights`, `sink_logits`, `clsm_gate.base_scale`, `A_log`, `dt_bias`, `bridge.raw_inv_temp`, `bridge.read_res_scales`, `bridge.write_scales`, and `I64` `bridge.core_ids`)
- `target_inputs.safetensors`: synthetic `target_embed` (`[256, 128]`, BF16), `target_lm_head` (`[256, 128]`, BF16), `h_prev` (`[128]`, F32), `aux_prev` (`[2, 128]`, F32 for `aux_prev_layers = [1, 2]`), `qsa_k_{1,2}`/`qsa_v_{1,2}` (`[10, 1, 64]`, F32) + `qsa_selected_{1,2}` (`[6]`, I64), `gdn_state_2` (`[2, 128, 128]`, F32), `gdn_bnd_x_2` (`[3, 128]`, F32), and `gdn_bnd_valid_2` (`[3]`, I64 = `[0, 1, 1]`)
- `expected.json`: captures `h_fused`, `slot_init_h`, `ctx_delta`, `layer0`, `layer1`, `layer2`, `gdn_readonly`, `gdn_inblock_wy`, `bridge_out` (`hop0_layer1`, `hop1_layer2`), `h_raw`, `pass1_topk`, `pass2_scores`, and `proposed_tokens`

## Tiny Geometry

- `vocab_size = 256`, `hidden_size = 128`, `intermediate_size = 256`, `num_hidden_layers = 3`
- `block_size = 8`, `num_proposals = 7`, `anchor_token = 73`, `mask_token_id = 255`
- `target_layers = [0, 1]`, `aux_prev_layers = [1, 2]`, `qsa_layers = [1, 2]` (`qsa_target_layers = [1, 2, 2]`), `gdn_layers = [2]` (`gdn_layer_map = [null, 2, 2]`, `gdn_modes = ["none", "readonly", "inblock_wy"]`)
- `qsa_num_heads = 4`, `qsa_num_kv_heads = 1`, `qsa_head_dim = 64`, `qsa_rotary_dim = 16` (`partial_rotary_factor = 0.25`)
- `gdn_key_heads = 1`, `gdn_value_heads = 2`, `gdn_head_dim = 128` (matches `DS_GDN_HEAD_DIM = 128` in `cuda/kernels/dspine_ops.cu`)
- `qsp_hop_layers = [1, 2]`, `qsp_core_k = 64` (non-contiguous `bridge.core_ids`), `qsp_top_m = 16`, `qsp_spine_dim = 128`, `qsp_num_heads = 8`, `qsp_translator_rank = 32`
- `pass1_topk_cand = 32`, `tail_intermediate_size = 256`, `rms_norm_eps = 1e-5`, `rope_theta = 250000.0`
