# qwen3_5_moe oracle

Tiny float32 reference fixture for Hugging Face `Qwen3_5MoeForConditionalGeneration`
(`transformers 5.27.1`).

- 4 decoder layers: 3 `linear_attention` (GatedDeltaNet) + 1 `full_attention`
  (gated Q output + partial 0.25 RoPE + 1-centered Q/K norm), all with softmax-routed
  stacked-halves MoE experts (`num_experts = 6`, `num_experts_per_tok = 2`,
  `moe_intermediate_size = 16`) and a gated shared expert
  (`shared_expert_intermediate_size = 24`, `shared_expert_gate.weight`).
- Generated with `/work/models/ref-venv-qwen35/bin/python oracle/qwen3_5_moe/gen_tiny.py`.
- Packed into `oracle/qwen3_5_moe/tiny-model/tiny.mcf` with `mantle pack`.
