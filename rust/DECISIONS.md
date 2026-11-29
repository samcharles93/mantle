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

Status: accepted (2026-11-29)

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
