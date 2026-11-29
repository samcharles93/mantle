# Engine plan: from crates to a running model

Read `MAP.md`, `DECISIONS.md` and `NOTES.md` first. This file covers the engine
only: the direct per-token runtime, which is what LFM3, Gemma, Qwen3.5, Granite and
Falcon-H1 execute on.

## Object model

Go's `core.Instance` owns `*Mat` weights and a `Layer` struct with `*Mat` fields,
while `graph::instance::Instance` in Rust holds only the graph-relevant metadata.
Rather than duplicate it, the engine keeps:

- `graph::instance::{Config, ModelConfig, Layer}` for the per-layer metadata the
  graph and the runtime both need (`head_kv`, `head_dim`, `attn_window`, rope,
  activations, MoE and DeltaNet flags).
- `engine::model::ModelFile` for the mapped container and its tensor table.
- `engine::runtime::{Instance, Layer, Weight}` for the loaded model: each `Layer`
  pairs its metadata with optional weights, norms and caches.

### Weights

`Mat` must let a kernel read a row without copying or passing the model around.
The plan is for `mcf::File` to expose the mapping as `Arc<Mmap>`, and for every
`Mat` to hold `Arc<Mmap>` plus a byte range:

```rust
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub dtype: DType,
    mapping: Arc<Mmap>,
    range: Range<usize>,
}
impl Mat { pub fn raw(&self) -> &[u8] { &self.mapping[self.range.clone()] } }
```

Cloning a `Mat` clones two pointers; the map is dropped when the last tensor goes.
No self-referential structs and no lifetimes threaded through the forward pass.

Quantized weights additionally carry a built `QuantCache` (from `mantle-gemm`), so
`Weight` becomes:

```rust
pub enum Weight { Dense(Mat), Quant { mat: Mat, cache: QuantCache }, Packed4 { mat: Mat, packed: Packed4x8 } }
```

## Loader slices, in order

`simd/loader.go` is 1854 lines. Port it in this order, each slice verified against a
Go fixture before the next:

1. **Tensor access**: `loadMat`, `loadMatCandidates`, `loadVec`, shape validation,
   f32/bf16/f16 decode. This is mostly on top of `ModelFile`.
2. **Quant caches and repacks**: `BuildQuantCache`, `Packed4x8` construction, using
   `mantle-gemm` so the bytes match Go's.
3. **Dense layer**: norms, `Wq/Wk/Wv/Wo`, optional biases, `FfnUp/FfnGate/FfnDown`,
   the fused Q+gate split (`splitFusedQGate`), and the interleaved head-block loader.
4. **LFM3 hybrid**: shortconv kernels and projections, per-head q/k norms, the
   attention output gate, sliding window, zero-tail RoPE.
5. **MoE and recurrent**: `loadMoELayer`, `loadDeltaNetLayer`, `loadMambaLayer`.
6. **Instance assembly**: embeddings, output norm, lm head, rope tables, scratch,
   effective context.

## Verification

- **Per-layer fixture**: a Go tool dumps, for each model, the resolved tensor name,
  dtype, shape and byte range of every weight the loader attaches, plus an f32 or
  quantized checksum for selected tensors. Rust must resolve the same names in the
  same places. The graph crate already proves arch detection and layer metadata.
- **Forward**: once a model loads, greedy logits for a fixed prompt must match the Go
  binary within the tolerances already documented in STATUS.md, and greedy tokens
  must match exactly (ADR-003). Attention scratch must hold
  `min(n_head / kv_heads, 4) * max_window` scores so grouped GQA engagement is not
  lost; see NOTES.md.
- **KV and loop** are already bit-exact and fixture-driven.

## Status

The dense forward is done: `forward::Model` reproduces Go's hidden states and logits
bit for bit on Qwen3-0.6B and MiniCPM5-2B, and drives the ported generation loop.
Qwen3-0.6B BF16 runs at about 30 tok/s on twelve cores and 16 tok/s pinned to one.
Remaining: the CLI binary, the LFM3 hybrid loader and forward, the packed-4 decode
matvec with a quantized embedding lookup, then MoE and recurrent layers.

## Open decisions

- Whether `graph::instance` types become the canonical metadata or move into a
  `core` crate once the loader exists. Current intent: use them as-is and keep one
  copy.
- Batched prefill comes after the per-token forward; the loop currently prefills one
  token at a time, and the `Model` trait gains a batched method when that lands.
- CUDA is untouched until the CPU path runs a model.
