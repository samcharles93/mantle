# ZAYA (`Zyphra/ZAYA1.5-8B-Diffusion`) oracle fixture

`gen_tiny.py` builds a small float32 `ZayaForCausalLM` (3 layers: `hybrid`,
`hybrid_sliding`, `hybrid`; hidden 32; 4 query heads / 2 KV heads; `head_dim` 8;
`partial_rotary_factor` 0.5; 4 experts + 1 skip expert; `router_hidden_size` 16;
CCA 2×2) together with synthetic `diffusion_output_layer.weight` and
`diffusion_markov_head.{w1,w2}` draft heads, perturbs all init-constant
parameters (`qk_norm.temp`, norms, residual scales/biases, `router_states_scale`,
`balancing_biases`), and writes `tiny.json` and `tiny-model/`.

## Regenerating

```sh
/work/models/ref-venv-qwen35/bin/python oracle/zaya/gen_tiny.py
cargo run -p mantle-app -- pack --input oracle/zaya/tiny-model --output oracle/zaya/tiny-model/tiny.mcf
```

## What is gated

`engine/tests/zaya_parity.rs` gates:

1. **Autoregressive forward parity** against Hugging Face `ZayaForCausalLM` in
   float32 across all 3 layers (both `hybrid` full attention at `theta=5e6` and
   `hybrid_sliding` sliding-window attention at `theta=1e4`), with per-layer and
   logit max abs error `< 1e-5` and exact greedy continuation.
2. **Discrimination checks** removing `qk_norm.temp`, cross-layer EDA
   `router_states_scale`, `balancing_biases` (skip expert), and residual affine
   scaling, confirming each moves logits by orders of magnitude past the gate.
3. **Checkpoint and rewind** restoring CCA conv history and delayed-V state
   bit-for-bit.
4. **Self-speculative diffusion (`ZayaDiffusion`)**: bidirectional mask-canvas
   hidden-state parity (`< 1e-5` vs PyTorch reference), Markov head draft-logit
   parity and discrimination, non-mutation of committed KV/CCA state by the
   canvas pass, and exact token-for-token greedy equivalence with AR decoding in
   both `SingleForward` and `DoubleForward` modes.

## Remaining for full-checkpoint parity

- Download `Zyphra/ZAYA1.5-8B-Diffusion` (~19 GB BF16, 41 shards +
  `draft-heads.safetensors`), pack to `/work/models/mcf/ZAYA1.5-8B-Diffusion.mcf`,
  and add a `--features full-parity` real-checkpoint greedy gate (`real_greedy.json`).
- Wire CLI mode flags (`--zaya-diffusion single|double`) in `mantle-app` once
  the full checkpoint is verified end-to-end.
- Add CUDA kernels for CCA projection, affine residual scaling, EDA router, and
  joint single-forward canvas attention.
