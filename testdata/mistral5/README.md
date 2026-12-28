# NemoChonk reference scope

`params-nano.json` and `params-flash.json` describe the 95B-A7B and 422B-A24B
previews. These are **configuration fixtures**, not checkpoints. The CPU
component tests use synthetic logical f32 weights, not the published packed
weights. They do not establish end-to-end logits or greedy parity.

The arithmetic reference is Mistral's
[Mistral5-NemoChonk-Preview, revision 16916ca8](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).

| Source | What the CPU tests distinguish |
| --- | --- |
| `wide_residual.py` | Raw stream sum with sigmoid read factors, separately gated writes and bounded discount. |
| `gdp.py` | Three independent Q/K/V filters, head-major K/V/beta, log decay applied once, read after the last update, per-head RMSNorm after SiLU gating. Nano has no decay floor. Flash's −20 is replaced by −0.25 in the numerical test to exercise clipping. |
| `indexer.py`, `sparse_mqa.py` | LayerNorm before index Q and after index K; signed, scaled [rectified head scores](https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py); selection over the causal prefix, then ordinary NoPE attention on gathered K/V. |
| `model.py`, `moe.py`, `mlp.py` | Pre-mixer shortcut versus post-mixer shared input, score-space (Nano) versus logit-space (Flash) selection bias, unbiased sigmoid weights, tanh before ReLU², latent RMSNorm after the routed sum. |

Model admission remains closed. These tests do not cover MXFP4 expert bytes
and UE8M0 companions, Nano's MXFP8 linears, FP8 index/KV rounding, or the
full interleaved decoder and readout. In particular, MXFP4 is **not** the
native NVFP4 expert encoding. The loader's refusal test must keep passing
until checkpoint loading and the shared token loop have an end-to-end oracle.
