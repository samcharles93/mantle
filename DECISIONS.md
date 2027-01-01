# Mantle Rust port: decisions

Each ADR is numbered and never renumbered. A changed decision gets a new ADR that
supersedes the old one.

## ADR-001: Pure Rust binary, clean-room workspace, Go kept as oracle

Status: accepted (2026-11-29)

Context: Mantle is a personal experiment with no external consumers. The Go tree is
the only specification of its behaviour and the only implementation of its tests.

Decision: the end state is a pure Rust `mantle` binary. The port lives in `rust/` as
a Cargo workspace beside the Go tree. No cgo bridge, no in-place shadow, no
generated bindings. `/work/apps/mantle-go` is the frozen reference at commit
`599c250`: it is the buildable Go implementation, the spec, and the source of the
golden fixtures. The Go tree in this repo is legacy and is deleted tier by tier as
each tier reaches parity.

Consequences: the port can delete, rename and reshape anything it wants. Nothing needs
to keep working during the port except the Go reference. Unit crates are plain Rust
libraries; `rust/app` will own the final binary. The fixture generator lives in the
reference tree (`tools/mcf-fixtures`) and writes into `rust/fixtures`, so the port
never depends on Go code inside this repo.

## ADR-002: Scope

Status: accepted (2026-11-29)

Context: 32 units, 52.5k non-test Go lines. The user ranked the work.

Decision: in scope, in priority order: (1) CPU engine and kernels, (2) CUDA backend,
(3) MCF format and MCF tooling (pack, quantize, pull, inspect, trace, benchmark,
compare), (4) audio/Omni, (5) CLI. `internal/api` and `mantle serve` are out of
scope: they will be redesigned from scratch later, not ported. Dropped: `internal/webui`,
`cmd/logdiff`, `spike/`, `scratchpad/`, `work/`; `examples/` get rewritten as short
Rust examples rather than ported.

MCF is a design asset, not incidental code: it is the alternative to being restricted
to GGUF or safetensors, and it survives the rewrite unchanged as a format. Design
flaws found during the port may be remediated rather than preserved, provided a
breaking on-disk change is explicit, versioned and documented in the same change.

Consequences: the port does not owe `serve` any compatibility. API work waits until
the engine is complete and is then a fresh design.

## ADR-003: Equivalence bar

Status: superseded by ADR-025 (2026-12-06); accepted (2026-11-29)

Context: STATUS.md and NOTES.md already assert bit-identical outputs for many kernels
and document the finite places where only approximate agreement is expected (BF16
rounding noise producing near-tied logits).

Decision: kernel outputs are bit-identical to the Go implementation on identical
inputs, compared as raw `f32` bits. End-to-end parity is judged by greedy tokens per
model. A float tolerance is used only where STATUS.md or NOTES.md already accepts one,
and the tolerance is copied from there rather than invented.

Consequences: integer kernel changes (VNNI `vpdpwssd`, reordered block dots) are free
because integer addition is exact. Any change to floating-point summation order needs
either an exact-order implementation or an explicit, documented exception.

## ADR-004: Port order

Status: accepted (2026-11-29)

Context: the only claim that can win against llama.cpp on the target machine
(Alder Lake, AVX-VNNI, no AVX-512) is the quantized CPU path that Go's `archsimd`
cannot express.

Decision: kernels first, then format and data code (MCF, tokenizer, model, template),
then the engine and scheduling, then CUDA, then CLI, then audio. Within the kernel
tier: BF16 matvec, quantized cached matvec, batched GEMM, attention, FFN, then the
architecture-specific kernels.

Consequences: the first checkpoint produces a measured per-kernel speed comparison, not
a skeleton. The CLI and MCF tooling reimplement last, when their kernels already exist.

## ADR-005: Toolchain and crate budget

Status: accepted (2026-11-29)

Context: Go's dependency rule does not survive a language change, but the spirit of
it does.

Decision: stable Rust (1.100 on this machine), no nightly. SIMD is written with
explicit `core::arch` intrinsics behind `#[target_feature]`, dispatched by
`is_x86_feature_detected!`; `std::simd` is not used. Allowed crates: `rayon`,
`bytemuck`, `memmap2`, `clap`, `serde`/`serde_json`, `serde_yaml_ng`, `regex`,
`half`, `cudarc` (CUDA host only). Anything else is a design change and needs
justification, as in the Go repo.

Consequences: portable-SIMD ergonomics are given up in exchange for predictable
codegen. Per-ISA kernels may be duplicated, which is what the Go code already does
(the AVX-512 path is a separate function).

## ADR-006: The experimental character stays in the kernels

Status: accepted (2026-11-29)

Context: the user asked whether adopting crates removes Mantle's experimental nature.

Decision: crates replace plumbing that was never the experiment (argument parsing,
JSON, YAML, reading line input, mmap, thread pools). The experiment stays where it
always was: hand-written kernels, the execution model, and the container format.
Kernel code is hand-written intrinsics with no wrapper crates, so the Rust port
experiments with more of the ISA than Go allowed (AVX-VNNI, AVX-512) rather than less.

Consequences: there is no "use a linear-algebra crate" shortcut for a hot kernel. A
crate that would replace kernel work needs an explicit ADR.

## ADR-007: CUDA kernels stay in CUDA C

Status: accepted (2026-11-29)

Context: 20 `.cu` files, 14 cgo binding files, nvcc build via `scripts/build_cuda.sh`.

Decision: the `.cu` kernels and their launch configuration are preserved and compiled
by nvcc into a static library. Rust calls a thin `extern "C"` surface. Whether that
surface is hand-written or `cudarc` is decided when the CUDA tier starts.

Consequences: the CUDA kernel work transfers intact. Only the ~10k lines of Go host
orchestration and bindings are rewritten.

## ADR-008: Optimizations are separate, measured units

Status: accepted (2026-11-29)

Context: a review of the Go kernels identified real improvements (GQA KV reuse,
F16C conversion, VNNI quant GEMM, register tiling, vectorised recurrent layers,
batched attention tiling). Most keep Go's floating-point operation order; a few
change it.

Decision: a unit is ported faithfully first and passes its parity fixtures. An
optimization is then a separate change that keeps those fixtures bit-identical and
carries a before/after benchmark on the same inputs. Anything that changes
summation order, reduction shape or instruction semantics in a way that alters
results (flash attention, tree reductions, `vdpbf16ps`) needs its own ADR naming
the measured benefit and the tolerance it accepts.

Consequences: a port failure stays distinguishable from an optimization. Numerics
changes are visible in this log and can be rejected without blocking the exact work.

## ADR-009: Reference kernel bugs are remediated, not preserved

Status: accepted (2026-11-29)

Context: wrapping the CUDA kernels found two bugs that only appear on shapes the Go
tests never use. `fused_rmsnorm_matvec` folds uninitialised shared memory for a
partial final row block because it returns before the reduction, and `softmax_rows`
faults on column counts that are not a multiple of four because it loads `float4` at
an unaligned row start. The kernels now live in `cuda/kernels` and are ours.

Decision: fix both in the Rust copies. Outputs for shapes Go handles correctly must
stay bit-identical; shapes that were undefined in Go must match a CPU reference
written for the test. Parity fixtures for the valid shapes stay unchanged.

Consequences: ADR-003's "port the bug" rule applies only where the original has
defined behaviour. A bug in undefined territory is a defect to fix, with a fixture
that pins both sides of the boundary.

## ADR-010: A fast int8 decode path may diverge in float order

Status: accepted (2026-11-29), amended the same day

Context: the bit-identical CUDA decode reproduces Go exactly, but on LFM3 q8 it is
about 18% behind llama.cpp (62 vs 75.3 tok/s), and the gap is partly the preserved
int8 decode kernel: one row per warp with a warp reduction, rather than an int8 dot
with a wider block accumulation.

Decision: the fast q8 kernel (`cuda/kernels/quant_decode.cu`) quantizes each activation
to int8 per 32-element block and dots it with `__dp4a`, as llama.cpp's Q8_0 path
does. It is the default (`Int8Decode::Fast`). Its gate is a bounded logit
difference against the exact kernel, not token equality: on LFM3-1.7B q8 the largest
difference before greedy divergence is 0.80 (4.3% of max |logit|), and greedy
output splits from the exact kernel at token 37 on a 0.134 top-2 margin. The test
(`cuda/tests/int8_fast.rs`) fails above 8% of max |logit|. Measured 77.4 tok/s fast
against 59.0 exact and llama.cpp's 75.3.

The original token-equality gate is withdrawn. Bit-exactness against Go is a
porting tool, not a product requirement: once Mantle moves past the reference
there is nothing left to be bit-exact with. Kernels are held to a stated numeric
contract and a measured error bound instead.

Consequences: two numeric contracts exist for q8 CUDA. `Int8Decode::Exact` stays
in the tree, proven bit-identical to Go CUDA by the fixtures, and is what the
parity tests select. k4 is unaffected: fast and exact agree on all 128 tokens.

## ADR-011: HF reference equivalence for architectures the Go tree never ran

Status: accepted (2026-11-30)

Context: ADR-003 gates on bit-identical output against the frozen Go
implementation, which does not exist for the architectures in
`research/looped-and-diffusion.md`. Sigma (continuous diffusion), Dory,
SenseNova-Loop and Inkling-2-Mini have upstream Python references and no Go
counterpart, so there is nothing to be bit-exact with. The reference is also
mixed precision by design: it keeps the diffusion state, schedule and prior term
in f64/f32 while the 26-layer backbone runs in bf16, and its own bf16-versus-f32
gap is large enough to change generated text (`research/looped-and-diffusion.md`
5.8).

Decision: the oracle is the upstream reference code, run in the precision it
documents, never invented. Two bars:

- Greedy tokens identical over a stated prompt set and token count.
- Any numeric tolerance is measured from the reference's own gap between its
  documented precision and a single-precision run of the same graph, then
  written down; never guessed.
- Exact bit equality is required only against Mantle's own earlier results.

Sigma's numeric contract (stricter than the reference, which is acceptable and
measurable): activations f32 everywhere on the diffusion path with no bf16 or f16
activation rounding, the sampling state `z`, the gamma grid, `alpha`, `sigma` and
every sampler update in f64, the three on-disk F32 tensors (`E`,
`gamma_bounds.endpoint_values`, `noise_schedule.increment_values`) kept f32 and
never quantised, the output prior and the `softmax(logits) @ E` reduction in f32
with f64 accumulators, exact `exp` in the attention softmax until `fast_exp` is
measured against the oracle (ADR-006), and deterministic reduction order.

Consequences: no Go-equivalence tests exist for these architectures, and their
fixtures are generated from the reference instead (`oracle/sigma/`). A change that touches the diffusion path is gated on committed-token equality in
f32 mode plus the recorded per-NFE tolerances, not on bit identity.

## ADR-012: NVFP4 (0x80) and MXFP8 (0x81) as MCF dtypes

Status: accepted (2026-12-01), owner-approved. Implementation follows in the
same change as the `model-container-file.md` spec entry, per AGENTS.md.

Context: Inkling-2-Mini publishes its routed experts in NVIDIA NVFP4 (layers
0-19) and MXFP8 (layers 20-23). Neither is a single-element dtype in the
safetensors sense: both are compound block layouts built from U8 and F8_E4M3
tensors plus separate scale, amax and denominator tensors. Dequantising them to
bf16 on import costs 53 GB for 26.39 B parameters, which is not a usable
container, and there is no higher-precision copy of these weights to quantise
from.

Decision: two optional, versioned dtype codes carry the published expert
formats unchanged.

```
0x80 DTypeNVFP4   rank-3 [experts, rows, cols]; cols % 16 == 0
     ExpertFactor  f32 x experts      (amax / outer_scale_denominator, folded at pack time)
     BlockScales   E4M3 x (experts*rows*cols/16)
     Codes         E2M1 pairs, even element in the low nibble, row major
0x81 DTypeMXFP8   rank-3 [experts, rows, cols]; cols % 32 == 0
     BlockScales   E8M0 bytes x (experts*rows*cols/32), value 2^(s - 127)
     Codes         E4M3, row major
```

Each region is 64-byte aligned, little-endian fields, `QuantRecord.BlockSize` 16
or 32 with `SuperSize` 0, and files using either code set
`FlagTensorDataAligned64`, following the gq* precedent (v1.2).

Consequences:

- `mantle pack` stores the checkpoint's experts in these dtypes, so the source
  container is 19.5 GB, the size of the safetensors, rather than 53 GB.
- The runtime dequantises per tensor on demand (exact in f32, then bf16 or
  straight into kernels). The CPU path comes first; CUDA needs native kernels
  before this model fits a 12 GiB card.
- Deployment containers are quantised from these values, once. A GGUF IQ3_S
  file is a speed and quality yardstick, never a source: importing a lossy
  deployment quant and re-quantising it is out of scope.

## ADR-013: Keeping MCF universal

Status: accepted (2026-12-01), owner-directed. The format should need changes
only when a new numeric format makes one unavoidable.

Context: every new model has so far wanted a new home in the container: an
audio tokenizer (section 0x0107), NVFP4/MXFP8 experts (two dtype codes), an MTP
drafter (a second safetensors file), execution plans (loops, per-visit caches).
Treating each as its own section guarantees a steady stream of format changes.
Inkling-2-Mini carries all four at once, which makes the policy worth fixing
now.

Decision, four rules:

1. Auxiliary component weights are ordinary tensors in the tensor index, under
   a reserved name prefix (`mtp.`, `visual.`, `audio.`, `draft.`). The tensor
   index is the universal weight namespace; a component is data, not structure.
   For Inkling the drafter arrives as `mtp.layers.0...`, `mtp.markov_head...`,
   `mtp.fuse_weight`, `mtp.mask_embed`, `mtp.norm.weight` (54 tensors, 317.9 M
   parameters, 0.59 GiB bf16).
2. Component configuration stays in the existing JSON sections. Inkling's
   `mtp_config` is already a key of `config.json` (0x0100: `block_size` 8,
   `markov_rank` 256, `target_layer_ids` [5, 23, 41, 48], which index executed
   steps, not physical layers). No component gets a section for its keys.
3. One reserved generic section, 0x0108 AuxData, is the single place for
   future non-tensor auxiliary blobs (execution plans, schedules, manifests).
   Its payload, specified with its first user, is a deterministic sequence of
   named entries (name, kind json|bytes, length, payload) sorted by name;
   readers ignore unknown entries. No feature gets its own section again. The
   number is reserved here so nobody else claims it.
4. New numeric formats are dtype codes, not sections. 0x0080-0x00BF is the
   numeric-format range; 0x80 NVFP4 and 0x81 MXFP8 take two codes. Each code is
   documented with its rank handling and payload regions when implemented.
   Rank lives in the tensor index's dimension list, so new layouts are defined
   as "leading dims + [rows, cols]", never as special cases for one rank.

Not decided here: whether MTP runs (a runtime flag, never inferred from the
container), and whether the drafter is quantised (it stays bf16 for now; 0.59
GiB against 19.5 GB does not justify touching it).

Consequences: `mantle pack` gains extra weight inputs by prefix
(`--extra-weights mtp=mtp.safetensors`) and copies component config already
inside `config.json`. The Inkling source container is the checkpoint's own
bytes plus the drafter and the resource sections. The spec moved from
`pkg/mcf/model-container-file.md` to the repository root on 2026-12-01.

## ADR-014: Three crates for the closeout, and `pull` shells out to curl

Status: accepted (2026-12-01)

Context: three closeout units need something the allow-list does not have. Vision
needs PNG and JPEG decoding; the Go path uses `image/png` and `image/jpeg` from the
stdlib. `config` needs YAML write that matches `yaml.v3` byte for byte. `pull` needs
HTTPS, which no crate in the workspace provides.

Decision: `png` and `jpeg-decoder` are approved, for image input only, each pinned
and pulled directly (not through `image`). `serde_yaml_ng` is used as ADR-005 already
allows, for the first time. `pull` does not link an HTTP or TLS crate: it invokes
`curl` with the same URLs Go uses, reads the files from a temporary directory, and
feeds them to the existing `pack`. A missing `curl` is a typed error naming it.

Consequences: the binary stays free of a TLS stack and its patch burden, at the cost
of a runtime dependency on `curl` and error text that differs from Go's. `pull`
parity gates on the packed container's hash and on the file list derived from a
recorded API response, not on transport messages. Two small decoders replace a
format framework, so unsupported formats (WebP, GIF, BMP) are a typed error rather
than a new dependency.

## ADR-015: CUDA parity means behaviour parity, not device coverage

Status: accepted (2026-12-01)

Context: Go's CUDA backend is the SIMD forward with a device `core.Ops` swapped in,
so every architecture "runs on CUDA" while each unsupported op silently falls back
to the host (`cuda.go:61,81`; `ops.go:397`). Only the fallback counters show it. Rust
reimplemented the forward per architecture, so it has to earn each one explicitly.

Decision: CUDA parity means the same commands produce the same text on a machine
with a device, not that every architecture executes on the device. Concretely: add
the device q8 KV cache (today `--cache-type q8` is silently f16 on device), add the
Gemma 3/4 device path where the device is actually faster, and make MoE, DeltaNet,
Mamba and vision models refuse the device with a printed reason that names the
missing path, then run on the CPU. No device implementations for MoE, DeltaNet or
Mamba, and no managed-memory or partial-offload residency.

Consequences: a user asking for CUDA on a model whose device path does not exist gets
one line of explanation and a CPU run, which is what Go effectively gives them with
no explanation. The alternative, device paths for arches Go leaves on the host,
buys nothing measurable and costs weeks.

## ADR-016: Inkling loads through the shared model path

Status: accepted (2026-12-01), owner-directed.

Context: the first Inkling implementation put a config parser, a tensor
inventory and f32 weight copies in `engine::inkling`, duplicating `HFConfig`,
`inkling2_spec`, `ModelFile`, `Weight` and the engine matvec. Its forward also
needs per-visit KV caches, four convolution states per layer, a block-state
stack and controller gates, which the current `Layer` cannot express directly.

Decision: Inkling is an architecture on the shared path, never a parallel
stack. Its config fields live in `HFConfig`; its tensor set is an inventory
attached to `inkling2_spec` and validated by `loader.rs`; its weights load as
`Weight` views over the model mapping, with no f32 decode copies; its forward
consumes the shared `Instance`/`Layer`, `AttnCache` and `matvec`. Only the
forward driver differs: the pass schedule, the block-state stack and the
controller gates. `Layer`, `Instance` and `MoELayer` are extended where a
mechanism cannot be expressed, not forked. Per-layer attention geometry is
resolved once in the loader's `build_layer_load_configs`; no architecture
re-derives it.

Consequences: `engine::inkling` does not exist. The next block-attention or
looped architecture extends the same fields and reuses the same inventory and
per-layer geometry hooks. Native expert dtypes stay refused by the loader with
a typed error until the expert-format route is chosen; when it is, they become
`Weight` variants, not a second loader.

## ADR-017: The prefill attention tile is a run of query vectors, not rows

Status: accepted (2026-12-04).

Context: `attention_prefill_f16` staged 32 query vectors per block as the whole
KV group of `32/group` consecutive rows, and refused any layout where `group`
did not divide 32. `granite-4.2-3b` is 40 query heads over 8 KV heads, a group
of 5, so the largest prefill cliff in the corpus (41x against a layout that
tiles) was decided by an arithmetic accident in the gate.

Decision: a block owns a run of 32 consecutive `(row, head-in-group)` pairs,
flattened as `row * group + head_in_group`, and the pair count per block is the
only place `group` appears. A group that does not divide 32 leaves the block's
last row partial and the next block covers the rest of that row; no row is
padded and no output is masked. The gate keeps refusing `group > 32` (a row
wider than a tile, which would split one row's heads over several blocks for no
gain) and any `head_dim` without a kernel.

Consequences: the block count and the per-block key range are derived from the
flat index range rather than from a row count, which is why `keyBegin`/`keyEnd`
are computed from the first and last flat index. Layouts where `group` divides
32 produce the same grid, the same staging and the same bits as before, so this
is not a numerics change for them. `cuda/tests/prefill_tiled_group.rs` holds the
tiled kernel to the store-then-row-batch pair the fallback uses for group 1, 2,
3, 4, 5, 8 and 32 at head_dim 64 and 128, with and without a window, and asserts
the gate still refuses group 33.

## ADR-018: A decode-attention warp serves one head per reduction group

Status: accepted (2026-12-04).

Context: the split decode attention (`1fad8af`) gained 35x at head_dim 128 and
9x at head_dim 64. Both geometries read the same bytes per position, so hd64 was
leaving about 8x on the table, and the cause was the warp shape: a full-warp
reduction amortises five shuffles over four head dims per lane at hd128 and over
two at hd64, so the reduce cost doubles per byte moved.

Decision: one reduction group of `LANES` lanes owns one query head, and a warp
runs `32 / LANES` heads. `decode_lanes` picks 16 lanes at head_dim 64 (two heads
per warp) and 32 elsewhere. At head_dim 64 the lane's window is also a
compile-time shape (`ELEMS = 4`), so `q` and the weighted-V accumulator live in
registers and each array is read with one 8-byte vector load per lane; every
other head layout keeps the runtime strided loops over shared memory. The
register path asks for no shared memory.

Measured on the RTX 3050 Laptop, `attn_contexts`, 8K cache, medians of seven
interleaved rounds: hd64 40/8 f16 per launch 1340.9 us to 388.9 us (3.45x,
43 GB/s of a 192 GB/s peak), hd128 16/8 f16 352.8 us to 342.8 us (unchanged
within noise), hd128 16/8 q8 unchanged. End-to-end granite-4.2-3b.k4, f16 KV,
greedy, `-c 4096`: decode 32.5 to 40.8 tok/s at 1501 prompt tokens and 22.3 to
34.6 at 3501.

Two parts of the shape carry the result, and neither is the reduction:
2 heads in a warp is 1.47x, the vector lanes on top of it 1.21x, and moving the
accumulator out of shared memory 1.14x again. That last one is the reason the
kernel keeps a register path at all: the shared-memory accumulate puts one
position's store and the next position's load of the same element on the
dependency chain. Four heads in a warp (8 lanes, 16-byte windows) measured
slower than two, and so did a four-way position unroll and a branch that skips
the `exp` of an unchanged running max.

Consequences: `decode_chunks` takes `head_dim`, because the head count per block
and the per-chunk position floor both follow the warp shape; a chunk now holds
16 positions at head_dim 64 rather than 32, which keeps the block count at short
contexts where the wider warp would otherwise halve it. The strided path stays
for every head layout without a compile-time window, and it is what a padded KV
stride falls back to. Parity against the CPU reference is unchanged at 8.9e-8.

## ADR-019: Long-context numerics are decided by the CPU path, and wrap is state

Status: accepted (2026-12-27)

Context: three device paths used to agree with the CPU only while the context was
short. RoPE narrowed the angle to `f32` before its range reduction, the Q8 KV store
reduced one absmax over every KV head in a row, and every attention kernel inferred
whether the cache wraps from `cache_len < pos + 1`. The first two are numeric drift;
the third turns a mis-sized cache into a silently self-overwriting ring.

Decision, RoPE: the angle stays `f64` end to end. `inv_freq` is uploaded as `f64`
(a `DType::F64` buffer, so the narrowing is gone rather than moved), the position
times frequency product is `f64`, its range reduction is two-part Cody-Waite
(`fma` on each half of 2*pi), and the F32 `sincosf` only ever sees |r| <= pi, where
it is accurate. Rejected: a host-built `f64` cos/sin table indexed by position, which
costs `max_context * half` bytes per rotary geometry (8 MiB at 16k context and 64
half) and has to be rebuilt whenever the context grows, for no accuracy this path
does not already reach.

Decision, Q8 KV: one absmax per 32-element block, so an outlier cannot flatten
its neighbours. The CPU store and CUDA store both use this scale shape:
`ceil(kv_stride / 32)` f32 scales per position, with each block quantised against
its own absmax. The CUDA read side indexes the strip from the row-wide element
index, `(kv_head*head_dim + d) >> 5`, because the per-head formula it used before
only agrees when the head dimension is a multiple of 32 (per-row scales hid that).
The scale strip changes values, not the on-disk layout.

Decision, ring wrap: `ring` is an explicit argument. The host derives it once at
allocation, from the only fact that decides it: a layer whose cache length is shorter
than the context limit wraps, because the loader shrank it to its sliding window. A
kernel never infers it. Validation replaces the old silence: without `ring` a
position outside `cache_len` is an error, and with `ring` a scan longer than
`cache_len` is an error, because it would read slots it had already overwritten.

Consequences: attention entry points take a `ring` argument, so a caller that knows
its cache is full must say so; `DeviceKv` carries the flag rather than recomputing it
per layer; and the batched prefill launches pass `false` explicitly, because that
path is only chosen when the whole chunk fits without wrapping.

## ADR-020: The numeric edges are defined, not left to NaN

Status: accepted (2026-12-04).

Context: three edge cases had no defined result. An f16 KV store truncated past
the f16 maximum, so an out-of-range activation became an infinity that a softmax
turned into NaN. A softmax whose exponentials summed to zero returned the
unnormalised exponentials, which callers multiplied into values as if they were
probabilities, and an all-`-inf` row (a fully masked window) came back all-NaN.
`trig_reduce` shifted a `mPi4` digit by 64 whenever a digit window was word
aligned: a panic in debug, and a silently wrong sine in release (`sin(2^55)` was
-0.9977 instead of -0.7921).

Decision: the f16 store saturates to `+-65504`. Softmax returns the uniform
distribution `1/n` when a row has no positive mass, and a lane that is NaN,
`+inf`, or masked against a finite maximum contributes zero rather than poisoning
its neighbours. Both `trig_reduce` shifts follow Go's `uint64` rule, where a
count of 64 or more yields zero.

Consequences: rows with probability mass are bit-identical to before, so the
greedy baselines do not move; only inputs that previously produced NaN, an
infinity or a wrong reduction change, and they now produce a defined value. A
fully masked window now attends the window uniformly rather than returning NaN.

## ADR-021: The prefill chunk default and the quantized block cap are measured, not inherited

Status: accepted (2026-12-04).

Context: two values in the batched prefill path were carried over from the Go
tree and each cost throughput. The chunk default was 64 positions, so a prompt
re-streamed every weight four times more often than a wider chunk needed. The
quantized kernels refused any weight row wider than 256 blocks (8192 columns),
which is narrower than the `ffn_down` of every 4B-and-up model, so those
projections fell out of the batched GEMM and ran one matvec per row.

Decision: the chunk default is 256 and the block cap is 1024 blocks (32768
columns). Neither number is a parity figure; the Go tree is superseded and does
not arbitrate either.

The chunk is a throughput and memory trade. A chunk of `n` rows streams each
weight once per chunk, so a longer prompt at 64 rows pays four times the weight
traffic of 256. The `Scratch` it costs is `4 * rows * (3 * ffn + 11 * hidden)`
bytes, about 55 MiB at 256 rows on a 10240-wide FFN, and it is allocated once
per process. `MANTLE_CPU_MAX_BATCH` still overrides, clamped to `[1, 4096]`.

The cap is scratch, not arithmetic: no kernel holds a per-block array, so the
block count only sizes the activation tables a call materialises, at most 80
bytes per (row, block) on the repacked 8-row kernels (`q32` 32, `quad_act` 32,
`quad_meta` 8, `bias` 4, `scales` 4). That is 20 MiB at the default 256-row
chunk and 320 MiB at the 4096-row ceiling, freed when the projection returns.
The same figure lets the loader build the 8-row repack for a wide packed 4-bit
weight, which costs one extra 0.5 bytes per element for the life of the model.

Evidence: the wave-2 prefill investigation measured LFM3-1.7B at a 264-token
prompt, 55.61 to 69.83 BF16 prefill tokens/s and 78.18 to 86.70 Q8 going from
64 rows to 256. Those numbers predate this commit and were not re-measured on
it: the box was under six concurrent compilation lanes when it landed, and the
gate for a throughput number is a quiet machine.

Consequences: a 2-to-16-row first prompt no longer leaves a BF16 model with a
pool the rest of the process is stuck with, because `matmat_bf16` now builds the
pool like its siblings (its own test pins the count against the physical cores
in a fresh process per batch size). Wide `ffn_down` projections run the batched
GEMM, pinned by a test against `gemma-4-E4B-it.k4`'s 10240-column row, which is
the narrowest corpus model to cross the old cap.

## ADR-022: Prefill refuses only what it cannot batch, and the fallback skips the head

Status: accepted (2026-12-04).

Context: the batched prefill gate refused several families outright, so they ran
one token per prompt position, and each of those positions computed and then
threw away a full-vocabulary output head. `gemma-4-E2B-it.k4` (262144 rows over
1536 hidden) and `Qwen3.5-0.8B` (248320 over 1024) both took that path.

Decision: the per-token fallback runs the output head only for the final
position, because the caller keeps only that position's logits. Two gate
refusals go away with it: a layer whose Q/K/V projections carry a bias, and a
layer with no rotation. The batched attention block adds the bias to the
projection before q/k norm and the rotation, which is where the per-token path
adds it, and it already skipped the rotation when `layer.no_rope` is set. Every
other refusal stays: Gemma 4's block, Gated DeltaNet, Mamba, hybrid layer types,
MoE and heterogeneous layer widths all need a batched block that does not exist,
and opening the gate for them would hand a wrong kernel the prompt.

Consequences: `Model::lm_head_runs` counts vocabulary projections so a prompt's
head count is asserted rather than timed; a refused prompt of `n` positions adds
one, and `forward_token` adds one each. `tests` hold the widened batch to the
per-token path bit for bit by patching a loaded instance with a bias and with
alternating `no_rope`, so no checkpoint with either feature is needed to keep
that block honest. A corpus census at this commit shows every remaining refusal
is structural: five gemma-4 containers, three Qwen3.5, Falcon-H1-Tiny and
granite-4.0-350M.

## ADR-023: The native expert decode stays f32, and a window bounds a cached step

Status: accepted (2026-12-04).

Context: the CPU Inkling-2-Mini decode spends most of its token in the native
`NVFP4`/`MXFP8` expert matvec, and `PERFORMANCE-HANDOFF.md` names int8 with
AVX-VNNI as the next lever for it: four MACs per instruction against one f32
FMA, at the cost of quantising each activation per 16-value block. Separately,
the shared cached attention walked `0..=position` for every layer and masked the
surplus with `-inf`, so a `sliding_window = 1024` layer cost the same as a full
one and kept growing.

Decision, routed experts: the decode stays exact f32 against the native weights.
The work in this change is limited to what does not move a single bit: the FP8
decode became a 256-entry table built at compile time (`mcf::E4M3_VALUES`, pinned
entry by entry by `e4m3_table_matches_an_exhaustive_reference`), the `NVFP4`
activation deinterleave moved from once per weight row to once per call, and the
block's activation runs across the pool above 4096 units. int8 activations are
not taken here: they need the quantisation bound ADR-010 asks for, stated per
format and measured against the exact kernel, and that is its own change.

Decision, attention: `AttentionMask::CausalWindow(w)` walks `position - w + 1 ..
= position` and nothing else. A masked key previously arrived at the softmax as
`-inf` and left with weight exactly zero, so the change is bit-identical and the
tiny HF oracle reproduces its recorded deltas: pass-1 logits 1.490e-7, three-pass
logits 1.788e-7, unchanged to the printed digit. The score row a caller must
supply is now the window's length, not `position + 1`.

Also decided: the head loop of a cached step is threaded by the caller through
`cached_attention_heads`, which takes a head range and range-local output rows,
the split `forward::run_attention` already used for the dense decoders (`ops`
keeps no thread pool of its own). The per-head dot uses `ops::dot`, whose AVX2
lane order is what every other attention kernel in the tree reduces with; on the
tiny fixture that moves the three-pass logits from 1.788e-7 to 1.341e-7 against
the HF capture, inside the 1e-5 gate.

Consequences: two numeric contracts stay as they were, and neither is relaxed.
A future int8 expert path is a new ADR with its own bound, and it keeps the f32
path selectable. Inkling's plan scratch holds one score row per head, so the
attention split is available at any context; a buffer sized for one row would
have made the split silently impossible above a short window.

## ADR-024: Container security hardening, `0x0108 AuxData` integrity, and Ed25519 signing

Status: accepted (2026-12-05), owner-approved.

Context: Hosting `.mcf` containers on Hugging Face Hub or external registries
turns every container into untrusted input. A security audit identified an
arbitrary local file read when `resolve_chat_template` applied path lookup to
untrusted container `chat_template` strings, path traversal in sharded
safetensors `weight_map`, unbounded Jinja execution and tokenizer/config
allocations, parser differentials (overlapping/duplicate sections and tensors),
triple-mmap TOCTOU on load, raw terminal escape printing, and the absence of
cryptographic tamper detection or publisher signatures.

Decision:

1. **Tightened structural validation and sandboxing**: reject duplicate or
   overlapping sections, overlapping `TensorIndex` tables, duplicate tensor
   names, spoofed `SORTED_BY_NAME` flags, non-zero reserved bytes, partial
   tensor payload overlaps (while preserving exact `--dedup` sharing), trailing
   bytes in `QuantInfo`/`AudioTokenizer`, and path/symlink escapes in
   `safetensors.rs`/`pack.rs`. Restrict chat-template file resolution strictly
   to CLI overrides, enable `minijinja`'s `fuel` feature with output and
   recursion caps, bound tokenizer vocab/replace expansion and engine config
   counts, switch metadata commands (`ls`, `show`, `inspect`) off `unsafe mmap`
   to positioned `File::open`, sanitize terminal output, and open each model
   once per run.
2. **Hybrid integrity and signing (honouring ADR-013)**: implement reserved
   section `0x0108 AuxData` (v1) carrying deterministic, unsigned
   `integrity.v1` (BLAKE3 header binding, per-section digests, and 16 MiB
   parallel chunked `TensorData` digests) plus optional `provenance.v1`.
   Detached `.mcf.sig.json` Ed25519 bundles sign both the `integrity.v1` root
   digest and the whole-file SHA-256 without mutating the `.mcf` file (keeping
   Hugging Face Git-LFS / Xet OIDs intact). Optional embedded `signature.v1` is
   also supported for offline single-file distribution.
3. **Zero-inference-overhead verification**: verification runs strictly before
   inference, never inside forward/decode/prefill kernels. `mantle run` checks
   `integrity.v1` header/metadata sections in < 2 ms by default (`--verify
   auto`), supports full parallel BLAKE3 weight verification (`--verify full`),
   and requires explicit `--verify-key` for signature enforcement so runtime
   policy is never inferred from container contents.
4. **Approved dependencies (extending ADR-005)**: `blake3` (with `rayon`, SIMD
   parallel hashing at memory/SSD speed), `sha2` (HF LFS/Xet and OCI/OMS
   SHA-256 interoperability), `ed25519-dalek` (native offline signing),
   `getrandom` (OS CSPRNG for `mantle keygen`), and `minijinja/fuel`.

Consequences: `mantle pack` and `mantle quantize` emit `0x0108 AuxData`
`integrity.v1` by default (opt-out via `--no-integrity`); older v1.x readers
ignore the unknown section. Legacy containers without `0x0108` still load under
default policy and report `ABSENT` under `mantle verify`. `mcf/tests/reader.rs`
flips `overlapping_sections_are_accepted` to `overlapping_sections_are_rejected`
(per ADR-009, defects are remediated rather than preserved).

## ADR-025: Mantle is its own float oracle

Status: accepted (2026-12-06)

Context: the Go tree is gone from `main` and superseded (ADR-021). Nothing in
`engine/tests` or `full-parity` compares against Go output any more, yet
`model/src/gomath.rs` kept a 1,051-line port of Go's `math` package (including
runtime-dispatched FMA `exp`) solely to preserve bit-identical `f64`
transcendentals in RoPE tables and two activation helpers.

Decision: Mantle is its own float oracle. Exact bit equality is required only
against Mantle's own earlier results (`testdata/greedy_qwen3-0.6b-k4.json`,
following ADR-011). New architectures still gate against their upstream HF or
reference implementation. Transcendentals in RoPE table construction,
YaRN/Llama3 scaling, `ops::activations::softplus`, and `ops::rope` use `std`
`f64` math (`powf`, `ln`, `sin_cos`, `ln_1p`), narrowed to `f32` per entry.
`ops::special::erf` remains local (fdlibm `s_erf.c`, using `std` `exp`) while
`f64::erf` (`float_erf`, rust#136321) is unstable on `rustc` 1.100.

Consequences: `model/src/gomath.rs` is deleted. Switching from Go's Cephes/amd64
math to `std` (`libm`/LLVM) changes last-bit `f64` values, which can shift
individual `f32` RoPE table entries and moves the `logits_fnv64` hashes in
`testdata/greedy_qwen3-0.6b-k4.json`. Verification (regenerating the
self-baseline, confirming `greedy` tokens are unchanged, and measuring RoPE
table diffs across test profiles) is deferred until active host benchmarks
complete.


## ADR-026: A bfloat16 reference is an integration gate, not a numeric one

Status: accepted (2026-12-06)

Context: MiniCPM5-15B-A2.5B is 15B parameters, so its float32 weights are 60 GB
and the host does not have them. Its `full-parity` fixture therefore has to be
recorded in the checkpoint's own bfloat16, which ADR-025's neighbours in
`.agents/skills/mantle-new-architecture/references/parity-in-practice.md` warn against: bfloat16 output rounding moves
the residual stream ~0.4% per layer, the model amplifies that, and by mid-depth
two correct implementations differ in the tenths of a logit. Gating such a
fixture the way the float32 ones are gated would either fail on a correct
implementation or force tolerances so wide that nothing is tested.

Decision: the `full-parity` tier for this architecture asserts two things and
records everything else. Per layer, the last position's residual relative to that
layer's own L2 norm, against a bound an order of magnitude below what a dropped
mechanism produces (measured 5.5e-3 to 8.1e-2, bound 2e-1). Per greedy step, the
token, but only at steps where the reference's own top-1 margin is wider than the
logit drift the run actually measured, with the count of such steps asserted so a
prompt that compares nothing fails. The fixture records each step's margin for
that decision.

Consequences: twelve of sixteen greedy steps are gated for this checkpoint and all
twelve agree; the four thin ones are printed and skipped. The tier cannot see a
routing decision that changes no ranking, a route scale wrong by a few percent, or
a RoPE error at short positions, and says so in `oracle/minicpm5_moe/README.md`.
Those mechanisms belong to the float32 tiny fixture and the `ops` tests, which is
where the next architecture should put them too. A future checkpoint small enough
for a float32 reference must be gated in float32 regardless of this ADR.

## ADR-027: HTTP serving dependencies in `mantle-app` (`axum`, `tokio`, `futures-core`)

Status: accepted (2026-12-09), owner-approved.

Context: ADR-002 deferred `mantle serve` until the execution engine and CLI were
complete. Serving OpenAI-compatible HTTP and SSE endpoints (`/v1/responses`,
`/v1/chat/completions`, `/v1/decisions`, `/v1/models`, `/healthz`) requires
HTTP/1.1 keep-alive, chunked SSE streaming with immediate peer-disconnect
detection (to flip the lock-free cancellation flag during prefill or decode),
request body size limits, and graceful `SIGINT`/`SIGTERM` shutdown. ADR-006
treats HTTP framing and socket multiplexing as plumbing rather than the
experiment.

Decision: Extending ADR-005, approve three crates in `app/Cargo.toml` only (no
library crate in the workspace or `cuda/` takes an async or HTTP dependency, and
no new workspace crate is added):

- `axum = { version = "0.8", default-features = false, features = ["http1", "json", "tokio"] }`
- `tokio = { version = "1", default-features = false, features = ["rt-multi-thread", "net", "sync", "signal", "time"] }`
- `futures-core = "0.3"` (already transitive through `axum`, used directly for SSE `Stream` without pulling `tokio-stream`)

No TLS stack, `tower-http`, or `uuid` crate is added. Model instances remain
`!Send` and live exclusively on dedicated OS worker threads communicating with
HTTP handlers over bounded channels.

Consequences: `scripts/check_layering.py` stays unchanged, `mcf` / `kernels` /
`ops` / `engine` / `cuda` remain completely free of async runtime dependencies,
and `axum::response::Sse` drops response streams immediately on client
disconnect so cancellation propagates reliably without polling.

## ADR-028: MCF v1.5 2–3 bpw cyclic trellis quantization (`tc2`, `tc3`)

Status: accepted (2026-12-14), owner-approved.

Context: MCF v1.4 jumps directly from 4-bit `nq4` (~4.1–4.5 bpw) to 1.58-bit scalar ternary `tq` (~1.7–1.9 bpw). On outlier-heavy projections and 3×-looped architectures (e.g. Inkling-2-Mini), scalar ternary injects substantial KL divergence while uniform scalar `gq2`/`gq3` leaves significant rate-distortion gain on the table.

Decision: Add a versioned **MCF v1.5** (`min_minor = 5`) trellis family (`0x00B0` `tc2-64`, `0x00B1` `tc2-128`, `0x00B2` `tc3-64`, `0x00B3` `tc3-128`):

1. **Incoherent block-64 FWHT rotation:** Every 64-weight block is transformed by the exact orthogonal self-inverse Fast Walsh-Hadamard Transform (`H_64 = H_2^{\otimes 6} / 8`) at encode time; runtimes apply `H_64` once per matvec/prefill activation vector before int8 activation quantization, suppressing outliers at negligible compute cost and zero extra container bytes.
2. **Self-contained cyclic 10-bit shift-register trellis:** Each 64-weight block is encoded as 32 steps × 2 weights (`16` bytes for `tc2`, `24` bytes for `tc3`) with tail-biting cyclic wraparound modulo 128 or 192 bits. Every 64-weight block decodes in $O(1)$ parallel random access with zero cross-block state dependencies.
3. **Fixed 2 KiB `i8` Gaussian LUT (`TC_LUT_I8`):** A deterministic bijective 10-bit permutation over the 32×32 symmetric normal quantile grid scaled to `[-127, 127]`. Decoding produces signed `i8` weights directly compatible with CPU AVX-VNNI (`vpdpbusd`/`vpdpwssd`) and CUDA `__dp4a` / `TableFormat` kernels.

Consequences: Containers without `tc*` tensors stay byte-identical to v1.4. `model-container-file.md` documents the v1.5 layout in the same change.

## ADR-029: RoPE scaling follows the HF definition or refuses to load

Status: accepted (2026-12-15)

Context: Unsupported scaling was dropped silently. Gemma 3's legacy
`rope_scaling` was applied to its local base too, so a linear factor of 8 also
stretched the 1024-token sliding layers. Unknown `rope_type`s (`dynamic`,
`longrope`, `su`, `ntk`) loaded unscaled, `proportional` ignored `factor`, and
`llama_4_scaling_beta` was parsed and never used. Gemma 3 configs written with
per-type `rope_parameters` and no top-level `rope_theta` also rotated their
global layers at 10000 instead of the declared 1e6.

Decision:

1. A config that declares a RoPE profile for a layer's attention type rotates
   that layer with the profile (`layer_rope_for_config`), as HF does. Gemma 3
   gets those profiles from HF's `Gemma3Config` rule: legacy `rope_scaling`
   merges into `full_attention` only, `rope_theta` and `rope_local_base_freq`
   fill each profile's base. The instance-level local vector is never scaled.
2. A `rope_type` outside `default`, `linear`, `llama3`, `yarn` and
   `proportional` fails the load with an error naming the type. `dynamic`
   rescales from the live sequence length and `longrope` needs per-dimension
   factor lists; the load-time tables express neither.
3. `proportional` divides by `factor`, as HF does.
4. A non-zero `llama_4_scaling_beta` is applied as a per-position query
   scale, `1 + beta * ln(1 + floor(pos / original_max_position_embeddings))`,
   read from the layer's profile or the legacy `rope_scaling` object. The CUDA
   layer upload refuses the scale past `original_max_position_embeddings`
   because the device kernels do not apply it.
5. A `default` (or untyped) profile carrying a `factor` rotates unscaled, as HF
   does: its default RoPE reads no `factor`, so the key only draws a warning.

Consequences: Gemma 3 4B and larger (linear factor 8) now rotate sliding layers
at their own base. Loom-Swift-Mini-3's global layers move from base 10000 to
1e6. Configs with an unimplemented scaling type refuse to load until the
mechanism exists. A `default` profile that carried a `factor` now rotates
unscaled instead of linearly. Gemma 3 270M and every other local model keep
bit-identical frequencies.

## ADR-030: Inkling quantisation keeps the trained precision reference

Status: proposed (2026-12-30)

Context: the Inkling-2-Mini checkpoint publishes F32 control tensors, NVFP4
routed experts in layers 0-19 and MXFP8 routed experts in layers 20-23. A uniform
quantisation method would discard that trained precision map. Current pack keeps
native expert formats by default. The `--dequant-experts` option is debugging-only.
Current role policy in `model/src/roles.rs` marks float-read controls
`MandatoryKeep`, routers and control gates `DefaultKeep`, and routed experts
`Quantizable`.

Decision:

1. Use the trained precision map and exact native decode as the reference. Don't
   pack through `--dequant-experts` or apply one uniform method to every tensor.
2. Keep `MandatoryKeep` control tensors at their trained format. Routers and
   control gates stay at their trained format under default policy. An explicit
   override is a measured candidate, not a new default.
3. Native NVFP4 and MXFP8 experts remain the reference for any reduction.
   Current code permits explicit rank-3 re-quantisation with stacked methods,
   so this decision doesn't prohibit it. A reduction requires measured search
   against the exact native decode, with no default MXFP8 demotion.

Consequences: `mantle probe` and `mantle allocate` are the measurement path for
candidate reductions. Record the input container, binary identity, source
commit, and evaluation conditions with each result. Results without that context
don't justify changing these defaults.

## ADR-031: Native MXFP4 experts (v1.8), Tekken section, and pack-time stacking for Mistral 5

Status: accepted (2026-12-31)

Context: NemoChonk / Mistral 5 (`mistral_large5`, e.g. 95B Nano) publishes 512
unstacked MXFP4 routed experts per MoE layer (`experts.{e}.w{1,2}.weight` with
E8M0 `.weight_scale`), `consolidated.safetensors.index.json`, `tekken.json`
(33.5 MB), and BF16 linear weights with `F32` `.qscale_weight` metadata tensors
already applied to the BF16 weights. Storing 28,672 unstacked rank-2 expert
tensors would bloat `TensorIndex` and exhaust file descriptors during `mantle
probe` calibration, while dequantising MXFP4 to BF16 at pack time would double
container size to ~100+ GiB.

Decision:

1. Introduce MCF v1.8 with `DType::MXFP4 = 0x0082` (rank-3 `[experts, rows, cols]`
   compound payload: `BlockScales` E8M0 per 32 weights at offset 0 followed by
   64-byte-aligned E2M1 packed nibbles, mirroring `MXFP8` with `cols / 2` code
   bytes per row) and `SectionType::TEKKEN_JSON = 0x010A` (128 MiB limit).
   Containers that do not use `DType::MXFP4` stay byte-identical at their
   minimal minor version.
2. Stack unstacked `{prefix}.experts.{e}.w{1,2}.weight` groups into rank-3
   `{prefix}.experts.w{1,2}.weight` tensors directly during `mantle pack` via
   streaming I/O, and provide slice-streaming `encode_*_stacked_from_slices`
   encoders so downstream quantisation (`tc2-64` / `tc3-128`) decodes one
   expert slice at a time in parallel.
3. Skip `.qscale_weight` companions during `mantle pack` when their sibling
   `.weight` is already `BF16`/`F16`/`F32` (only dequantising `e4m3 * qscale`
   if the sibling is `F8_E4M3`).

## ADR-032: Interactive CLI dependencies in `mantle-app` (`ratatui`, `crossterm`)

Status: accepted (2026-12-31), owner-approved.

Context: replacing the numbered plain-text model menu (`Choose [1-N]:`) with
an inline fuzzy-searchable picker and modern terminal primitives without adding
TUI dependencies to any library or device crate.

Decision: extending ADR-005, approve `ratatui` (`0.30`,
`default-features = false`, `features = ["crossterm_0_29", "layout-cache"]`)
and `crossterm` (`0.29`) strictly in `app/Cargo.toml`. Render inline on
`stderr` (never alternate screen, preserving scrollback and keeping `stdout`
pure), respect `NO_COLOR` and `TERM=dumb`, and fall back to the plain numbered
menu whenever stdin/stdout/stderr are not all terminals or the viewport cannot
initialise.

Consequences: `scripts/check_layering.py` is unchanged; `mcf`, `kernels`, `ops`,
`model`, `engine`, `decoding`, `tokenizer`, `audio`, `cuda`, and `vulkan` stay
free of TUI dependencies.

## ADR-033: Self-update dependencies in `mantle-app` (`ureq`, `flate2`, `tar`, `zip`, `sha2`)

Status: accepted (2027-01-01), owner-approved.

Context: `mantle self-update` needs to query GitHub Releases over HTTPS, stream
release archives (up to ~680 MiB for bundled CUDA builds) with live progress,
verify `SHA256SUMS`, and extract `.tar.gz` (Linux) or `.zip` (Windows) archives
without depending on external shell binaries (`curl`, `tar`, PowerShell).

Decision: extending ADR-005 and scoped solely to `app/Cargo.toml`, approve
`ureq` (`3`, `default-features = false`, `features = ["rustls", "gzip"]`),
`flate2` (`1`, already in the lockfile), `tar` (`0.4`, `default-features = false`),
`zip` (`9`, `default-features = false`, `features = ["deflate-flate2"]`), and
`sha2` (`0.10`, already used by `mcf`). All archive extraction enforces
path-traversal checks, checksum verification fails closed, and binary/library
replacement stages beside the installed executable before atomic rename.

Consequences: release binaries are self-contained for self-updates on Linux and
Windows; all library and device crates remain free of HTTP, TLS, and archive
dependencies.

## ADR-034: Remove unused and superseded quantisation formats (`uq*`, `k2`, `k3`, `int4`, `int8`)

Status: accepted (2027-01-01), owner-approved.

Context: Five early MCF quantisation formats carried registry codes and
metadata or codec surface without working end-to-end support:

- `int8` (`0x0010`) and `int4` (`0x0011`) were placeholder activation dtypes
  from the original Go prototype with no encoder, importer, or execution kernel
  (pre-quantised INT4 checkpoints such as Muse Glimmer 1.5 import losslessly as
  `aq4-256`, `aq4m-32`, and `q8`).
- `uq2`..`uq8` (`0x0040`..`0x0046`) had no CUDA or Vulkan kernels, were
  rejected by the CPU quant cache, batched GEMM, and embedding lookup, and had
  already been retired from `mantle quantize`.
- `k2` (`0x0033`) and `k3` (`0x0032`) had no GPU kernels, had already been
  retired from `mantle quantize`, and are superseded by calibrated `tc2-*`,
  `tc3-*`, and `tq-*`.

Keeping these dtypes alive adds validation complexity, dead codecs, and user
confusion without serving any active container.

Decision:

1. Remove `DType::INT8`, `DType::INT4`, `DType::K3`, `DType::K2`,
   `DType::UQ2`..`DType::UQ8`, `mcf/src/uq.rs`, and their encoder, payload, and
   rejection branches across `mcf`, `kernels`, `engine`, and `app`.
2. Permanently reserve dtype codes `0x0010`, `0x0011`, `0x0032`, `0x0033`, and
   `0x0040`..=`0x0046`. They MUST never be reassigned.
3. Return a dedicated `McfError::RemovedDType(DType)` whenever a container
   validation path (`validate_tensor_store`, `validate_split_tensor_store`,
   `validate_quant_index`, `QuantInfo::parse`, `quant_payload_size`, or
   `expected_tensor_size`) encounters one of those reserved codes, rather than
   panicking, misparsing, or silently treating it as an unknown future method.
   `TensorIndex::parse` and `mantle inspect` keep reading header/index metadata
   and label removed dtypes explicitly (`<name> (removed)`).
4. Leave all active formats (`q8`, `q4`, `k6`, `k4`, `gq*`, `nq4-*`, `tq-*`,
   `tc*-*`, `aq4*`, `nvfp4`, `mxfp8`, `mxfp4`, and unquantised dtypes)
   byte-for-byte unchanged.

Consequences: Active containers load identically. Any legacy container carrying
a removed dtype fails fast with an explicit message naming the format and hex
code. `q4` remains readable for now and is evaluated separately.

## ADR-035: Remove `gq*` and transcode `compressed-tensors` into GPU-native `aq4`/`q8`

Status: accepted (2027-01-01), owner-approved.

Context: `gq*` (`0x0050`–`0x0056`, `0x0060`–`0x0066`, `0x0070`–`0x0076`) had no
CUDA or Vulkan kernels and no stacked-MoE support. Because `mantle pack`
auto-transcoded Hugging Face `compressed-tensors` `pack-quantized` checkpoints
into `gq*`, packing a `compressed-tensors` model silently produced a CPU-only
container that triggered massive `Packed4x8` repacking and poor decode speed.

Decision:

1. Remove `mcf/src/gq.rs`, `DType::is_gq`, `Family::G`, and `mantle quantize
   --method gq*`. Move `nq4`'s payload layout struct (`NQPayloadLayout`) into
   `mcf/src/nq.rs`.
2. Permanently reserve all 21 `gq*` dtype codes (`0x0050`..=`0x0056`,
   `0x0060`..=`0x0066`, `0x0070`..=`0x0076`) under `McfError::RemovedDType`.
3. Update `mcf::transcode_compressed_tensors` and `mantle pack` to transcode
   4-bit `compressed-tensors` weights directly into GPU-native `aq4-256` (when
   the source group is a multiple of 256) or `aq4m-32` (when it is a multiple
   of 32), and 8-bit weights into `q8`, with zero re-quantisation. All target
   formats run natively on CPU (without `Packed4x8` repacking), CUDA, and
   Vulkan, and are readable as `mantle quantize` inputs.
4. Add `--dequant-compressed-tensors` to `mantle pack` to unpack any supported
   `compressed-tensors` bit width (2..=8) to `BF16` when a full-precision
   container is wanted. Normal non-`compressed-tensors` `mantle pack` flows
   (BF16/F16/F32, Glimmer, NVFP4, MXFP8, MXFP4) are unchanged.

Consequences: Every quantisation format `mantle pack` and `mantle quantize`
produce runs on GPU as well as CPU.

## ADR-036: Quantisation support tiers and mandatory backend coverage

Status: accepted (2027-01-01), owner-approved.

Context: Removing `uq*`, `k2`, `k3`, `int4`, `int8`, and `gq*` (ADR-034,
ADR-035) eliminates half-wired and CPU-only formats. Without an explicit
support contract, new formats can re-introduce silent CPU-only fallbacks or
uneven backend behaviour.

Decision:

Partition all active quantised dtypes into two tiers:

1. **Tier 1 (Core Mantle-produced):** `q8`, `k6`, `k4`, `nq4-{32,64,128}`,
   `tc3-{64,128}`, `tc2-{64,128}`, `tq-{64,128,256}`.
   - Every Tier 1 format MUST have 100% 2D projection and embedding kernel
     support with parity tests across **CPU, CUDA, and Vulkan**.
   - No new quantisation method may be added to `mantle quantize` without CPU,
     CUDA, and Vulkan kernels and parity tests.
   - Stacked rank-3 MoE support (`mcf::is_stacked_quant_dtype`) is mandatory on
     `q8`, `nq4-*`, `tc*-*`, and `tq-*` across CPU, CUDA, and Vulkan. `k4` and
     `k6` remain dense-only unless explicitly extended to rank-3 stacks.
2. **Tier 2 (Lossless lab-import):** `aq4-256`, `aq4m-32`, `nvfp4`, `mxfp8`,
   `mxfp4`.
   - Produced only by `mantle pack` when importing pre-quantised checkpoints
     without re-quantisation (`aq4*` for Muse Glimmer 1.5 and 4-bit
     `compressed-tensors`; `nvfp4`/`mxfp8`/`mxfp4` for Inkling-2-Mini and
     Mistral 5).
   - `aq4-256` and `aq4m-32` carry full 2D + embedding support across CPU,
     CUDA, and Vulkan.
   - Native FP4/FP8 (`nvfp4`, `mxfp8`, `mxfp4`) carry CPU and CUDA support;
     Vulkan and mobile users re-quantise to a Tier 1 format via
     `mantle quantize`.

Known backend gaps are tracked explicitly in `docs/quantization.md`.

Consequences: Users and agents can rely on every `mantle quantize` output
running natively on CPU, CUDA, and Vulkan without silent fallbacks.

## ADR-037: Remove legacy `q4` (`0x0021`) quantisation format

Status: accepted (2027-01-01), owner-approved.

Context: `q4` (plain block-32 4-bit, 4.50 bpw) had already been retired from
`mantle quantize`, produced worse quality at a higher bitrate than `k4`
(4.31 bpw) and calibrated `nq4-*`, and carried duplicate CPU, CUDA
(`quant_batch_q4.cu`, `softmax.cu`, `RawQ4`), and Vulkan (`q4_matvec*`,
`q4_gemm*`) kernels.

Decision:

1. Remove `DType::Q4`, along with all CPU, CUDA, and Vulkan `q4` kernels and
   shaders.
2. Permanently reserve dtype code `0x0021` under `McfError::RemovedDType`. It
   MUST never be reassigned.
3. Keep shared low-level helpers used by `k4` and `nq4` (`decode_q4_nibble` in
   CUDA and `q4_nq4_gemm_coop.glsl` in Vulkan).

Consequences: Every active quantised dtype in Mantle now belongs strictly to
Tier 1 or Tier 2 under ADR-036. Any legacy `q4` container fails fast with an
explicit removed-dtype error.

## ADR-038: CPU raw q8 uses an 8-lane vectorised float-summation order

Status: accepted (2027-01-02)

Context: ADR-008 requires a summation-order change to carry its own ADR and a
measured benefit. The CPU `q8` matvec now reads the mapped payload through
`matvec_raw_q8`, the CPU counterpart of CUDA's ADR-010 fast `q8` path, instead
of the sequential cached matvec with widened `f16` scales.

Decision: 2D and grouped raw `q8` matvecs accumulate eight 32-element block dots
at a time in AVX2 lanes. The row sum is the 8-lane reduction
`((lane0 + lane4) + (lane1 + lane5)) + ((lane2 + lane6) + (lane3 + lane7))`,
followed by scalar tail blocks in index order. AVX2, AVX-VNNI and AVX-512 use
the same lane order and agree bit for bit; rows remain independent and
deterministic. The kernel test accepts divergence from the sequential path only
within the existing `assert_nq4_within_bound` tolerance.

Consequences: CPU raw `q8` is no longer bit-identical to the sequential cached
matvec, only within the stated tolerance; `mantle compare` against the BF16
Qwen3.5-0.8B reference is unchanged in mean KL (0.06135), top-1 agreement
(92.56%) and model PPL (8.2130). On Qwen3.5-0.8B.q8 (CPU, Alder Lake, five
interleaved pairs), generation rose from 33.7 to 36.5 tok/s median (33.3 to 35.4
tok/s min).

## Notes

- **2026-12-16 — Nested `hidden_activation` is read:** Gemma 3 4B and Gemma 4 declare `gelu_pytorch_tanh` under `text_config`, and `merge_text_config_missing` never copied it, so both ran the SiLU default. Against the HF reference the layer-0 FFN output of Gemma 3 4B was 3.6% off and the residual 25% off by layer 33; the merge now fills an empty top-level value.
- **2026-12-12 — No THP weight repacking:** `perf stat` across dense (2G–15G BF16) and MoE (8.8G–33G) models on Linux 7.3 showed dTLB page walks cost <0.75% of P-core cycles (<0.4% E-core), so eager THP repacking of `mmap`'d weights is skipped.
