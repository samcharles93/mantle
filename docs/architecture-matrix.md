# Architecture Capability Matrix

> Auto-generated from real engine gates (`engine/tests/arch_matrix.rs`). Do not edit checkboxes by hand; run `MANTLE_UPDATE_ARCH_MATRIX=1 cargo test -p mantle-engine --test arch_matrix` to regenerate.

| Spec | CPU Prefill | CPU CB | CPU Lookup | CUDA Prefill | CUDA CB | CUDA Graphs | MTP | Notes / Blocker |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `llama_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `mistral_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense / sliding-window attention |
| `mistral3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense / sliding-window attention |
| `smol_lm3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `qwen3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only (retiring) |
| `qwen35_spec` | [x] | [x] | [x] | [x] | [ ] | [x] | [ ] | `delta_net` + `fused_q_gate` |
| `qwen4_moe_spec` | [x] | [x] | [x] | [x] | [ ] | [x] | [x] | `delta_net` + `qsa_indexer` + `ngram_embed` |
| `qwen4_mtp_spec` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [x] | Prediction block (not a standalone decoder) |
| `falcon_h1_spec` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | `mamba` + attention |
| `minicpm5_moe_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Attention + routed MoE |
| `lfm2_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `short_conv` (CPU CB supported; CUDA CB pending) |
| `lfm2_moe_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `short_conv` + MoE (CPU CB supported; CUDA CB pending) |
| `lfm3_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `short_conv` + zero-tail RoPE (CPU CB supported; CUDA CB pending) |
| `lfm3_vl_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `lfm3` text backbone + vision tower |
| `lfm3_omni_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `lfm3` text backbone + audio/vision |
| `inkling2_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | Looped driver (`inkling2_loop`) + `InklingMtpModel` |
| `granite_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `granite_moe_hybrid_spec` | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | `mamba` + MoE |
| `gemma_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense attention-only |
| `gemma3_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Sliding-window ring KV + `post_*_norm` |
| `gemma3_conditional_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | `gemma3` text backbone + vision |
| `gemma4_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `per_layer_input` + `parallel_moe` |
| `gemma3n_spec` | [ ] | [ ] | [ ] | [x] | [ ] | [x] | [ ] | `per_layer_input` + `round_activations_bf16` |
| `afmoe_spec` | [x] | [x] | [x] | [x] | [ ] | [x] | [ ] | `fused_q_gate` + MoE |
| `nemotron_labs_sigma_spec` | [x] | [x] | [x] | [x] | [x] | [x] | [ ] | Dense `encoder.*` backbone + diffusion head (block sampler in `diffusion`) |
