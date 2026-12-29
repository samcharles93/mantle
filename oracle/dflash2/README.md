# DFlash 2 Tiny Oracle Fixture

Synthetic BF16 sidecar fixture for `DFlash2DraftModel` (`oracle/dflash2/`), matching the forward contract of `incoai/Qwen4-35B-A3B-DFlash2`.

## Files

- `generate_fixture.py`: deterministic generator (uses `numpy` + Python stdlib; run with `python3 generate_fixture.py`)
- `tiny-model/config.json`: tiny `DFlash2DraftModel` config
- `tiny-model/model.safetensors`: 36 BF16 sidecar tensors
- `target_inputs.safetensors`: synthetic `target_embed` (`[256, 128]`, BF16), `target_lm_head` (`[256, 128]`, BF16), and `target_taps` (`[2, 6, 128]`, F32)
- `expected.json` and `golden.json`: identical reference outputs containing config, input checksums, intermediate activation tensors and SHA-256/L2/sum digests, and `proposals` (`anchor` + 7 slots, candidate IDs, unary logits, selector scores, logprobs, and greedy tokens)

## Tiny Geometry and Non-Default Constants

- `vocab_size = 256`, `draft_vocab_size = 256`, `mask_token_id = 255`
- `hidden_size = 128`, `intermediate_size = 256`, `num_hidden_layers = 2`
- `num_attention_heads = 4`, `num_key_value_heads = 1`, `head_dim = 32`
- `block_size = 8` (`[anchor, mask x 7]`, 7 proposed tokens), `ctx_len = 6`, `anchor = 42`
- `target_layer_ids = [1, 3]` (`num_target_layers = 4`, so `fc.weight` is `[128, 256]`)
- `conv_kernel_size = 2`, `conv_group_size = 16` (`groups = 8`, `kernel_projection.weight` is `[32, 128]`)
- `selector_rank = 32`, `selector_top_k = 16`
- `rms_norm_eps = 1e-5` (not `1e-6`), `rope_theta = 250000.0` (not `1e7`), `sliding_window = 64`

All norm weights (`hidden_norm`, `norm`, `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`) are perturbed around `1.0 + 0.15 * N(0, 1)` (`use_gemma_norm = false`, plain `w` scaling). `base_kernel` (`[2, 2, 128]`) has tap 0 perturbed around `1.0` and tap 1 perturbed around `0.0` (`std = 0.20`), and `kernel_projection.weight` (`[32, 128]`) maps `x_norm` to `[2, 2, groups]` (`[stage in {0: pre, 1: post}, tap in {0, 1}, group]`).

## Forward Contract Summary

1. **Tap projection:** concatenate `target_taps` (`[2, 6, 128]`) along hidden -> `[6, 256]`, apply `fc.weight`, then `hidden_norm` -> `projected_target_hidden` (`[6, 128]`).
2. **Block pass:** embed `[anchor, mask_token_id x 7]` with `target_embed` -> `[8, 128]`. Per layer:
   - `xn = rmsnorm(h, input_layernorm)` -> `attn_dyn = xn @ kernel_projection.T` (`[8, 2, 2, 8]`) -> `xn_conv = grouped_dynamic_conv2(xn, base_kernel, attn_dyn, stage=0)`
   - Prefix K/V from `projected_target_hidden` (positions `0..6`, `k_norm` + NeoX RoPE on K); block Q/K/V from `xn_conv` (positions `6..14`, `q_norm`/`k_norm` + NeoX RoPE)
   - Causal GQA over `[prefix_kv, block_kv]` -> `o_proj` -> `grouped_dynamic_conv2(..., stage=1)` -> residual add
   - `mn = rmsnorm(h, post_attention_layernorm)` -> `mlp_dyn` -> `mlp_conv(stage=0)` -> SwiGLU MLP -> `mlp_conv(stage=1)` -> residual add
   - Final `norm` -> `final_norm` (`[8, 128]`)
3. **Candidate path selector (rows `1..7`):**
   - `logits = final_norm[1:8] @ target_lm_head.T` (`[7, 256]`)
   - `cand_ids[pos], unary[pos] = topk(logits[pos], 16)`
   - `h_sel = final_norm[1:8] @ candidate_selector.hidden_projection.weight.T` (`[7, 32]`)
   - Sequential loop `pos = 0..7` starting with `pred = anchor`:
     `score[k] = unary[pos, k] + dot(predecessor_codebook[pred] * h_sel[pos], successor_codebook[cand_ids[pos, k]])`
   - Greedy picks `argmax(score)`; `logprobs` stores `log_softmax(score)`.
