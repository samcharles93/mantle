# Inkling-2-Mini tiny oracle

`tiny.json` is the reference forward for a random tiny `Inkling2LoopTextConfig`
(12 layers, hidden 64, 4 experts, loop layers 3..8, attention-residual block
size 3) on a 24-token prompt, produced by `gen_tiny.py` with transformers main
in float32 on CPU. It is the gate for the Inkling single-pass and loop work in
[INKLING-PLAN.md](../../INKLING-PLAN.md) (A1, A2): `passes = 1` is the plain
12-layer model with no messages, `passes = 2` and `3` add the loop.

The checkpoint's learned constants are perturbed: every RMSNorm weight and L2
clip scale becomes `1 + 0.1 * N(0, 1)` and every block-residual query becomes
`0.1 * N(0, 1)`, from `PERTURB_SEED`. The reference initialiser sets the norm
weights and clip scales to 1 and the queries to 0, which makes those values
invisible to any gate: a dropped weight, dropped scale or swapped query would
pass. Only those parameters differ from the unperturbed checkpoint (26 query
tensors, 30 norm weights, 24 clip scales; every other tensor is bit-identical).

Contents, per pass in `passes[]`:

- `steps[]`: every executed decoder step in order, with the layer class
  (`Sliding`/`Full`, `Loop`/plain), the hidden-state input and output. Inputs
  are what the block-attention-residual reads, so a per-step diff localises a
  wrong mechanism immediately.
- `routers[]`: the top-k router's logits, normalised weights and expert
  indices.
- `gates[]`: message-gate outputs, one per loop layer per gate (q, k, v, mlp);
  empty at one pass by construction.
- `mechanisms[]`: outputs of the block-attention residual, the message
  attention residual (passes 2 and 3 only), the relative-position bias, and the
  static and dynamic short convolutions. Each entry carries the module `name`,
  the `class`, and a `query` index: the block residual returns one tensor per
  query, three of them for a full layer's attention input (q, k, v). The L2
  clip variants (plain, scaled and log-scaled), the log scale and the attention
  sink projection (`class: "sink_proj"`) and the value norm (`class: "v_norm"`,
  the unweighted RMSNorm after the value convolution) are captured too, so every
  attention pre-processing step outside the attention op has its own gate. The
  attention output gate and the score/softmax path sit inside the attention op
  and are covered by the layer diff, not separately hooked. These
  make the forward testable mechanism by mechanism; the fixture is compact
  JSON.
- `logits`: full-sequence logits (vocab 64).

Expected counts: 12 steps at 1 pass, 18 at 2, 24 at 3; 0, 24 and 48 gate calls;
156, 240 and 324 mechanism outputs. These are hook calls, so they do not depend
on the prompt length; only the captured tensors grow.

## Reconstructing the input for a mechanism gate

Each capture is one tensor, so a gate reconstructs its input from the capture
before it. Per layer N:

- attention input, pre-norm: `steps[0].input` for layer 0, otherwise the
  `model.layers.N.attention_input` entry (queries 0, 1, 2 on a full layer).
  `steps[N].input` is the residual *before* the block residual and is the wrong
  tensor for N > 0.
- the weighted norm on top of it: `attn_norm` on sliding layers, one of
  `q_input_norm` / `k_input_norm` / `v_input_norm` on full layers.
- mlp input, pre-norm: `model.layers.N.mlp_input`, normalised with `mlp_norm`.
- final: `model.final_input`, normalised with `norm`.
- convolution outputs are their own entries (`...k_proj.sconv`,
  `...v_proj.sconv`, `post_attention_convolution`, `post_mlp_convolution`).

The relative-distance matrix a bias gate needs is `query position - key
position` over absolute positions. The reference gathers with
`clamp(0, extent - 1)` and then zeroes every distance below 0 or at or above
the extent, where the extent is `sliding_window_size` on sliding layers and
`rel_extent` on full ones (`modeling_inkling2.py:197-228`).

Distance coverage: the 24-token prompt reaches distances up to 23, so both
extents are exercised. Sliding layers (extent 8) mask the negative half and
every distance at or above 8; full layers (extent 16) mask the negative half
and distances 16..23. The sliding window also starts dropping keys at position
8, and the log scale leaves the identity from position 8 (position 7 has
`(7 + 1) / 8 == 1`). The bias captures zero exactly the masked distances and
nothing else, so a bias gate sees the mask and the clamp.

The perturbation removes the learned-parameter blind spots: dropped norm
weights, dropped clip scales and swapped q/k/v queries are now visible, and the
Rust gates assert each. What remains invisible: no captured vector reaches
either clip threshold (q peaks at 1.08 against 22.627, k at 0.41, rel at 0.85
against 8), so the clamp branches are covered only by crafted unit tests; the
dynamic convolution's `static_w` is still all zeros, so its static tap
orientation is unit-test-only; the router's selection bias is all zeros, so its
selection-only role is unit-tested; and the post-attention convolution has no
pre-conv capture. The post-MLP convolution does have one, which is what lets a
gate cover the MoE end to end. The tiny head is 64 rows and untrimmed, so the
published 200,058 head-trim boundary is not exercised here.

## The tiny checkpoint

`tiny-model/` holds the same random weights as a loadable checkpoint
(`config.json`, `generation_config.json`, `model.safetensors`, 1.8 MB), written
by `save_pretrained` in the published checkpoint's tensor naming, so the Rust
loader can be developed against real names (`model.llm.attn_res.…`,
`layers.N.attn.wq_du.weight`, …). `tiny-model/tiny.mcf` (1.7 MiB) is the committed container the engine tests
load; it was built from this directory with `mantle pack --input tiny-model
--output tiny-model/tiny.mcf --dedup` (64-byte tensor alignment), including the
perturbed learned constants. `inspect` reports `inkling2_loop_text`. The single-pass model loads through
the shared loader and runs through `inkling::InklingModel`; `run` drives it
through the shared `Runner`. The loop passes, messages and controller gates are
A2 and not implemented.

## Regenerating

Requires transformers main (the 5.22 release has base Inkling but not
Inkling2):

```sh
python3 -m venv /work/scratch/inkling-venv
/work/scratch/inkling-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
/work/scratch/inkling-venv/bin/pip install "git+https://github.com/huggingface/transformers"
/work/scratch/inkling-venv/bin/python gen_tiny.py
```

The run is deterministic (one seed, float32, eager attention), so the same
script reproduces the file bit for bit, and the checkpoint is independent of
the prompt. Changing `input_ids` does not preserve the old prefix bit for bit:
torch selects and blocks its kernels by tensor shape, so a longer sequence
rounds differently. Extending the prompt from 7 to 24 tokens moved step
inputs and outputs by at most 5.3e-8, router outputs by 4.8e-7, gates by
6.0e-7, logits by 2.1e-7 and mechanism captures by 1.55e-6, with the safetensors
byte-identical. Re-measure every gate after a prompt change instead of reusing
the old numbers.

`gen_tiny.py` writes a 24-token prompt because both relative extents (8 and
16), the log-scale floor (8) and the sliding window only become visible past
position 7.

Size: the captured tensors grow with the prompt. Most entries are
`[1, seq, ...]`, and the bias captures are `[1, heads, seq, seq]`, so the
file is 23 MB at 24 tokens and would pass 70 MB at 64. If a later gate
needs a longer prompt, round the float32 values to nine significant digits
or emit binary before committing it.
