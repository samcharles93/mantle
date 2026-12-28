# Mamba-2 hybrid oracle

`falcon_h1.mcf` has two parallel attention + Mamba-2 layers, grouped RMS
normalization before gating, and nonidentity multipliers on both branches,
keys, all five SSM projection segments, and the FFN. `granitemoehybrid.mcf`
alternates Mamba / attention / Mamba, with full-width RMS normalization after
gating, no RoPE, and stacked top-2-of-3 experts plus a fused shared SwiGLU.
Both use biased, three-tap convolutions and two groups of two SSM heads.

The independent Python reference follows Transformers v4.57.3
[Falcon-H1](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/falcon_h1/modeling_falcon_h1.py)
and [GraniteMoeHybrid](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/granitemoehybrid/modeling_granitemoehybrid.py).
It evaluates the full sequence in Python double precision from F32 weights,
not through Transformers or a copy of the token recurrence. For each head,
the causal contribution of input `s` to output `t` is
`x[s] * dt[s] * dot(B[s], C[t]) * exp(-exp(A_log) * sum(dt[s+1:t+1]))`.
The convolution is a direct sum over past projections. The reference JSON
includes every residual and logit, and logits for a gate-only Falcon mixer
or a shared-only Granite FFN. These are synthetic numerical checks, not a
published checkpoint or low-precision weight gate.

Regenerate with Python 3.10+ and a built `mantle` binary:

```text
python oracle/mamba/gen_tiny.py --mantle target/debug/mantle
cargo test -p mantle-engine --test mamba_parity -- --nocapture
cargo test --manifest-path vulkan/Cargo.toml --test mamba -- --nocapture
```

If worktrees share a Cargo target, a shader build from another checkout can
leave `mamba.spv` missing. Use a per-worktree target or add
`--config 'profile.test.build-override.debug=1'` to the Vulkan test command
to force a distinct build-script fingerprint without cleaning shared files.

CPU prefill falls back to token execution. Lookup snapshots both convolution
and SSM state; continuous batching is not admitted.
Biased linear projections and additional mixer MLP channels are unsupported.

Vulkan processes one token at a time, keeps both states on device, and
refuses speculative verification and cursor-only rewinds. The Vulkan tests
cover parallel Falcon and routed Granite with its shared expert.
