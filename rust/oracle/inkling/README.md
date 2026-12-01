# Inkling-2-Mini tiny oracle

`tiny.json` is the reference forward for a random tiny `Inkling2LoopTextConfig`
(12 layers, hidden 64, 4 experts, loop layers 3..8, attention-residual block
size 3), produced by `gen_tiny.py` with transformers main in float32 on CPU.
It is the gate for the Inkling single-pass and loop work in
[INKLING-PLAN.md](../../INKLING-PLAN.md) (A1, A2): `passes = 1` is the plain
12-layer model with no messages, `passes = 2` and `3` add the loop.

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
156, 240 and 324 mechanism outputs.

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

Coverage limit: this prompt is 7 tokens, so the largest distance is 6, below
both extents (8 on sliding layers, 16 on full). Neither the clamp nor the
extent mask is exercised by any pass in this file. A bias gate written against
it cannot tell a correct mask from a missing one; extend `input_ids` past 16
tokens before relying on that gate. Everything else here is unaffected.

## The tiny checkpoint

`tiny-model/` holds the same random weights as a loadable checkpoint
(`config.json`, `generation_config.json`, `model.safetensors`, 1.8 MB), written
by `save_pretrained` in the published checkpoint's tensor naming, so the Rust
loader can be developed against real names (`model.llm.attn_res.…`,
`layers.N.attn.wq_du.weight`, …). `tiny-model/tiny.mcf` (1.7 MiB) is the committed container the engine tests
load; it was built from this directory with `mantle pack --input tiny-model
--output tiny-model/tiny.mcf` (dedup on, 64-byte tensor alignment). `inspect`
reports `inkling2_loop_text`. `run` still stops at
"moe models are not supported by this runtime" until the loader work (A1).

## Regenerating

Requires transformers main (the 5.22 release has base Inkling but not
Inkling2):

```sh
python3 -m venv /work/scratch/inkling-venv
/work/scratch/inkling-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
/work/scratch/inkling-venv/bin/pip install "git+https://github.com/huggingface/transformers"
/work/scratch/inkling-venv/bin/python gen_tiny.py
```

The run is deterministic (one seed, float32, eager attention), so a
regenerated file differs only if the reference implementation changed.
