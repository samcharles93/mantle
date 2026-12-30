# Parity in practice

Mantle is its own float oracle for recorded self-baselines (ADR-025). New
architectures gate against their upstream HF or reference implementation. The
required floating-point agreement depends on the reference's dtype, and picking
the wrong dtype wastes days.

## The dtype rule

**Generate the reference in float32 for numeric gates.** A bf16 reference is not
a numeric reference. ADR-026 allows a narrow bf16 integration gate only when f32
weights are unavailable, such as MiniCPM5; that exception is scoped below.

Measured on LFM2.5-8B-A1B (bf16 checkpoint, 24 layers, 22 routed blocks), HF
bfloat16 against Mantle f32, same weights, same prompt:

| layer | f32 diff | bf16 diff | hidden scale |
| --- | --- | --- | --- |
| -1 (embedding) | 0 | 0 | 0.13 |
| 0 | 1.3e-7 | 1.3e-3 | 0.30 |
| 6 | 4.5e-7 | 1.7e-2 | 0.43 |
| 13 | 1.7e-6 | 7.2e-2 | 0.94 |
| 18 | 6.1e-6 | 5.0e-1 | 1.99 |
| 22 | 8.1e-6 | 5.2e-1 | 5.19 |

Both implementations are correct. HF rounds the residual stream to bf16 after every
layer (~0.4% relative), the model amplifies a perturbation by roughly 1.2x per layer,
and by layer 18 that noise is half a logit. In f32 the same comparison is 1.1e-5 at
worst and the final logits agree to 5.7e-5.

A bf16 reference cannot support the f32 numeric gates below: it cannot support a
top-k ranking assertion, and its greedy tokens will diverge from a correct f32
engine eventually. Use f32 for the numeric gate. If you measure bf16 separately,
report it as a fact about bf16, or use ADR-026's narrow integration exception
rather than weakening the numeric gate.

## Token IDs are the comparison input

`MCF` and HF tokenizers can produce different token IDs for identical text. For
HF `NLL` and logit gates, score HF on the token IDs Mantle produced. Pass those
IDs literally, including the same `BOS` decision. Never score HF's own
tokenisation of the same text.

`hf_dump_reference.py --ids` sends the supplied IDs directly to the model and
doesn't add `BOS`. Include `BOS` in the list only when the Mantle trace contains
it.

## Tolerances

| reference | layer-wise | logits | tokens |
| --- | --- | --- | --- |
| tiny f32 fixture (hidden 64, 4 layers) | 1e-5, observed 3e-8 | 1e-5, observed 1.5e-7 | exact |
| real checkpoint, HF f32 | 1.1e-5 worst of 24 layers | 1e-3, observed 3.5e-5 | exact for the 16 steps run |

For recorded Mantle self-baselines, follow ADR-025 and the fixture's own hash and
token contract. The Go tree and Go comparisons are gone; don't use them as a gate.

Anything above 1e-5 on a tiny f32 fixture is a bug, not a tolerance. On a real
checkpoint, a per-layer diff that grows smoothly is accumulation; a diff that steps
at one layer is a discrete decision and is where you should look.

## The per-layer diff procedure

This is how you localise a divergence in ten minutes instead of a day.

1. Dump the engine's view for one prompt:

   ```sh
   ./target/release/mantle trace <model>.mcf --no-template --prompt "The capital of France is" \
       --out /work/agent-scratch/<task>/trace.json
   ```

   `--no-template` matters: with the chat template the tokenizer injects token IDs
   you didn't choose, and the HF side has to use the same ones. Check `token_ids`
   in the dump.

2. Set `MANTLE_TOKEN_IDS` to the comma-separated `token_ids` array from step 1,
   then dump the HF reference for those exact IDs:

   ```sh
   /work/models/ref-venv/bin/python .agents/skills/mantle-new-architecture/scripts/hf_dump_reference.py <hf-model-dir> \
       --ids "$MANTLE_TOKEN_IDS" --out /work/agent-scratch/<task>/ref.json
   ```

   Both sides print their token IDs. If they differ, stop. You are comparing
   different inputs.

3. Diff:

   ```sh
   /work/models/ref-venv/bin/python .agents/skills/mantle-new-architecture/scripts/compare_trace.py \
       /work/agent-scratch/<task>/trace.json /work/agent-scratch/<task>/ref.json
   ```

   It prints per-layer max diff, the per-position breakdown and the magnitude of the
   tensor, then the logits and the top-8 on both sides.

Three traps in this comparison:

- **`hidden_states[-1]` is post-norm in most HF models.** The last entry is the state
  after `model.norm`, while a Mantle trace's last entry is the raw residual. Comparing
  them shows a huge diff on an otherwise-perfect model (17.8 against a scale of 5.4 in
  the worked example). `compare_trace.py` excludes the final pair and reports it
  separately.
- **BF16.** See above: cast the reference to f32 at load, not after.
- **Shapes.** A different sequence length or a different vocab (head trimming) makes
  the diff meaningless. Both scripts print what they loaded.

## Reading the diff

- Diff small and flat across layers, growing with the hidden scale: arithmetic order
  and rounding. Expected, and the tolerance covers it.
- Diff grows by a constant factor per layer, ending in the tens of a logit: bf16
  reference, or an accumulating scale error (a missing multiplier, a wrong epsilon).
  Measure the ratio; 1.2x per layer is typical of residual-stream amplification.
- Diff flat for N layers then a step: a discrete decision changed at layer N. On a
  routed model the first suspect is expert selection. Check the router logits at that
  layer and position: if two experts are within noise of each other, the flip is
  arithmetic; if the logits are far apart, the bug is in the router input.
- Diff flat and *large* from layer 0: naming. A transposed weight, a wrong
  `q_layernorm` candidate, an embedding offset. Go straight to the spec.

## Greedy gates

For an f32 numeric reference, `scripts/hf_greedy_fixture.py` writes the fixture
and `assets/real_parity_gate_template.rs` is the test. Assert three things, in
increasing strength:

1. every greedy id matches;
2. the top eight of every step are in the same order (a cheap way to catch a model
   that got the right token for the wrong reason);
3. those logits agree within a tolerance you set from the measurement, not from hope
   (LFM2-MoE: 1e-3 against an observed 3.5e-5).

Before trusting an f32 greedy gate, check the top-1 margin in the fixture. A step
where top-1 and top-2 are 0.01 logits apart is a coin flip between two
implementations, no matter how correct both are. If the margin is thin, change
the prompt.

ADR-026's bf16 integration exception uses different rules. Compare each layer's
last-position residual relative to that layer's own L2 norm against the fixture's
bound. Compare a token only when the measured logit drift is below the reference's
top-1 margin, report every
ungated step, and assert a gated-count floor so the prompt cannot compare nothing.
Don't require top-eight ordering at every step. MiniCPM5 currently gates twelve
of sixteen steps; use the fixture's asserted floor rather than copying that count
to another checkpoint. Routing and scale mechanisms still need the f32 tiny
fixture and `ops` tests, and a future checkpoint with an f32 reference must use
f32.

## Determinism and repeatability

- Set `torch.use_deterministic_algorithms(True)`, `attn_implementation="eager"`, and
  one seed. Without these, the fixture is not reproducible across runs.
- Torch selects kernels by tensor shape, so changing the prompt length changes the
  last bits of the reference (inkling measured 5.3e-8 on step inputs when it went from
  7 to 24 tokens). Re-measure the gate after changing a prompt instead of reusing old
  numbers.
- The first engine run on a 16 GB container is slower than the second while the page
  cache fills. Never quote a first-run tok/s as the model's speed.
