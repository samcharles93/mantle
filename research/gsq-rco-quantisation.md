# GSQ-RCO reference pipeline

## Scope

These reference details were recorded on 2026-12-02 from IST-DASLab GSQ and RCO
sources and the four released Inkling-2-Mini-GSQ-RCO allocations. They describe
the external reference pipeline, not Mantle defaults or new Mantle measurements.

## Reference pipeline

- **Teacher:** the released NVFP4/MXFP8 checkpoint's own log-probabilities.
- **Per-tensor candidate database:** GPTQ with a Hessian, 512 samples and
  `percdamp` 0.1, followed by Gumbel-Softmax learned grids. Grid training uses
  group size 128, standard deviation 0.01, strength 6, temperature 2 to 0.05,
  scale 100 to 500, Lion, 10 epochs and layer-wise output MSE.
- **Candidate ladders:** dense IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0; gate/up IQ1_S through
  IQ3_S; down Q2_0/IQ4_NL.
- **RCO search:** KL against the top 10 cached teacher log-probabilities, 300
  steps, learning rate 0.1 and tau 1.0 to 0.01. The search combines a
  Riemannian budget manifold (`project_gradient`, `retraction` and
  `vector_transport`), Gumbel-STE and dynamic-programming knapsack, then calls
  `round_with_budget_dp`.
- **Pinned tensors:** 535 of 704 tensors stay at F32/BF16: norms, convolutions,
  biases, `token_embd`, `attn_rel`, `attn_sink_proj` and loop controllers.

## Reference allocation findings

These findings belong to the released allocations. They aren't measurements of
the current Mantle tree.

- Loop layers 6-17 receive 6.42 bits per weight, against 5.42 elsewhere.
- Early expert layers receive the fewest bits, at 1.84 bits per weight.
- The recorded sensitivity rank is `attn_output` > `ffn_down_exps` > `attn_q` >
  `attn_gate` > `attn_v` > `attn_k` >> `ffn_gate_up_exps` >> norms.

## Current Mantle anchors

Current source inspection on 2026-12-30 found these implementation anchors:

- `mcf/src/gptq.rs` implements GPTQ error-feedback encoding against captured
  input statistics.
- `app/src/probe.rs` writes per-tensor candidate cost tables and supports output
  MSE or end-to-end KL scoring.
- `app/src/allocate.rs` solves the budget assignment with dynamic programming
  and provides Stage-2 joint-KL refinement.
- `app/src/compare.rs` computes container bits per weight for comparison output.

These anchors don't establish parity with the reference teacher, learned grids,
search configuration or allocation findings above. The reference parameters must
not be copied into Mantle commands as though they were current defaults.
