# Mantle glossary

The Go name, what it means, and the Rust name. Add a line whenever a unit brings a
new term.

| Term | Meaning | Go | Rust |
| --- | --- | --- | --- |
| MCF | Model Container Format: single-file, random-access, absolute offsets, little-endian | `pkg/mcf` | `mcf` crate |
| Section | Versioned, optional region of an MCF file; unknown sections are tolerated | `mcf.Section*` | `Section` |
| Tensor dtype | Element encoding stored in the container: `f32`, `bf16`, `f16`, `q8`, `q4`, `k2..k6`, `gq*`, `uq*` | `mcf.TensorDType` | `DType` |
| Block | 32 consecutive elements sharing one scale in the quantized layouts | implicit `32` | `BLOCK` const |
| Quant cache | Load-time unpack of quantized weights into `int8` blocks plus per-block `f32` scales | `QuantCache` | `QuantCache` |
| Quant vector | Per-call quantization of the activation row | `QuantVec` | `QuantVec` |
| Mat | Row-major matrix, `R x C`, stride in elements, raw bytes for non-f32 dtypes | `core.Mat` | `Mat` |
| Row | One output element of a matvec | - | - |
| bf16 | Upper 16 bits of an IEEE f32; conversion is a bit shift, no rounding | `bf16ToF32` | `bf16_to_f32` |
| Matvec | `dst[i] = dot(row_i, x)` for every row | `MatVec` | `matvec_*` |
| Fused block dot | One pass computing every 32-element block's int32 dot, scales applied afterwards in order | `dotBlocksInt8Int16` | `dot_blocks_i8_i16` |
| Fast exp | Polynomial exponential used in softmax, SiLU and attention | `fastExp` | `fast_exp` |
| Ops | Backend interface: matvec, attention, norms, rope, sampling | `core.Ops` | `Ops` trait |
| Arch | Model architecture decoder (`qwen3`, `llama`, `gemma4`, `mamba`, `deltanet`, and the rest) | `graph/archs` | `arch` module |
| Batched prefill | Prompt processing over a token chunk instead of one token at a time | `PrefillTokens` | `prefill` |
| Quant package | Quantized weight layout with per-block scales (`q8`, `q4`, `k*`) | `QuantLayout` | `QuantLayout` |
| Golden fixture | Inputs and expected output dumped from the Go implementation for parity tests | - | `fixtures/` |
