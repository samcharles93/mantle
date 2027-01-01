# Architecture Capability Matrix

> Auto-generated from real engine gates (`engine/tests/arch_matrix.rs`). Do not edit checkboxes by hand; run `MANTLE_UPDATE_ARCH_MATRIX=1 cargo test -p mantle-engine --test arch_matrix` to regenerate.

| Spec | CPU Prefill | CPU CB | CPU Lookup | CUDA Prefill | CUDA CB | CUDA Graphs | MTP | Notes / Blocker |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `llama_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `mistral_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense / sliding-window attention |
| `mistral3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense / sliding-window attention |
| `smol_lm3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `qwen3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only (retiring) |
| `qwen35_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `delta_net` + `fused_q_gate` |
| `qwen35_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `delta_net` + `fused_q_gate` + MoE (CPU & CUDA CB supported) |
| `minicpmo_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `delta_net` + `fused_q_gate` + per-expert MoE under `llm.` (text slice) |
| `qwen4_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [x] | `delta_net` + `qsa_indexer` + `ngram_embed` (CPU & CUDA CB supported) |
| `agnes_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [x] | `qwen4_moe` layout with `agnes_*` layer types (`delta_net` + `qsa_indexer` + `ngram_embed`) |
| `qwen4_mtp_spec` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [x] | Prediction block (not a standalone decoder) |
| `falcon_h1_spec` | [ ] | [ ] | [x] | [x] | [x] | [x] | [ ] | Parallel Mamba-2 + attention (CPU token prefill) |
| `minicpm5_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Attention + routed MoE |
| `lfm2_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `short_conv` (CPU & CUDA CB supported) |
| `lfm2_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `short_conv` + MoE (CPU & CUDA CB supported) |
| `lfm3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `short_conv` + zero-tail RoPE (CPU & CUDA CB supported) |
| `lfm3_vl_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `lfm3` text backbone + vision tower |
| `lfm3_omni_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `lfm3` text backbone + audio/vision |
| `inkling2_spec` | [ ] | [ ] | [ ] | [x] | [x] | [x] | [x] | Looped driver (`inkling2_loop`) + `InklingMtpModel` |
| `granite_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `granite_moe_hybrid_spec` | [ ] | [ ] | [x] | [x] | [x] | [x] | [ ] | Alternating Mamba-2 / attention + shared and routed MoE (CPU token prefill) |
| `gemma_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `gemma3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Sliding-window ring KV + `post_*_norm` |
| `gemma3_conditional_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `gemma3` text backbone + vision |
| `gemma4_spec` | [ ] | [ ] | [ ] | [x] | [x] | [x] | [ ] | `per_layer_input` + `parallel_moe` |
| `gemma3n_spec` | [ ] | [ ] | [ ] | [x] | [x] | [x] | [ ] | `per_layer_input` + `round_activations_bf16` |
| `afmoe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `fused_q_gate` + MoE |
| `nemotron_labs_sigma_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense `encoder.*` backbone + diffusion head (block sampler in `diffusion`) |
| `zaya_spec` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | CCA + EDA top-1 skip MoE + self-speculative diffusion (`zaya_diffusion`, CPU token path) |
| `muse_glimmer_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Sliding + full NoPE + attn gate + `post_norm_eps` + scaleless embed/QK norm + `aq4-256` |
| `mistral5_spec` | [ ] | [ ] | [ ] | [x] | [x] | [x] | [ ] | Wide residual + GDP + DSA sparse MQA + clamped ReLU2 + latent shortcut MoE (CPU + CUDA) |
| `dory2_spec` | [ ] | [ ] | [ ] | [x] | [x] | [x] | [ ] | Latent-looped GDP + NoPE attention + ReLU2 MLP + loop conditioning on shared Model |
