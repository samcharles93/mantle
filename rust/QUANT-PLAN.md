# Quantisation optimisation requirements

Written 2026-12-01. The storage side already exists: `pkg/mcf/quantization-design.md`
(GSQ/RCO/SLQ outputs) is implemented in both trees, with `gq*`, `uq*`, `--assignments`,
`--codebooks` and `--budget-bytes`. This file is the requirement list for the optimisation
side: what has to exist to produce a container that is small enough and good enough, and what
Mantle has to add to receive and run it.

Target case: Inkling-2-Mini on carina (RTX 3060, 12 GiB). 26.39 B parameters, of which the
routed experts are 14.59 GiB at native NVFP4/MXFP8. llama.cpp's GSQ-RCO IQ3_S sits at
10.6 GiB and runs at about 49 tok/s. Full-VRAM residency needs a container near 11 GiB, so
the experts must land at 2 to 3 bits. The HF checkpoint is local at
`/work/models/hf_repos/Inkling-2-Mini` (19.4 GB).

## 1. The objective

Quality is measured with `mantle compare` (already shipped): KL divergence against a bf16
reference at every position, top-1 agreement, and both perplexities, over plain text. That is
the acceptance metric for every quantisation candidate.

Requirements:

- A stored reference pass. `compare` recomputes the reference log-probabilities on every run;
  for a 26 B model that is minutes per candidate. Cache them to a file keyed by (model hash,
  text hash, max tokens) so a search can evaluate dozens of candidates.
- A batch mode: one command over many candidate containers, emitting one JSON row each
  (mean/median/p99 KL, top-1, both PPL, bytes, bits per weight) so tables are produced
  without manual collation.
- A calibration corpus and an evaluation corpus kept separate. Optimisation may overfit;
  the gate must be on text the search never saw.
- Determinism: two runs over the same candidate produce identical numbers.

## 2. The contract between search and container

The external search produces two files, already consumed today:

- `assignments.json`: `{"default": "<method>", "tensors": {"<glob>": "<method>"}}`,
  exact names beating globs, longest glob winning.
- `codebooks.json`: `{tensors: {"<name>": [[...2^b levels...] per super-block]}}` for `uq*`.

Gaps that block Inkling:

- **Granularity.** MoE experts are one stacked rank-3 tensor (`[128, 2304, 1152]`,
  `[128, 2304, 576]`). Assignment and quantisation are rank-2 only (`uq.rs:55`, `gq.rs:83`;
  `quantize` reads `shape[0]`, `shape[1]`), so there is no way to give different experts
  different widths, which is where most of the 14.59 GiB lives. Requirement: rank-3
  quantisation with per-slice assignment, in the codecs, `quantize`, and the runtime loader
  (per-expert views over one payload, no copies).
- **Provenance.** The container should say how it was produced. `QuantInfo` records carry the
  dtype only. Requirement: method, budget and search version in `ModelInfo` extras
  (key/value map, no format change), for example `mcf.quant.method=rco`, `mcf.quant.budget_bytes=...`.
- **Protected tensors.** The rule is explicit: embeddings and head never below q8/k6
  (heavy-tailed; measured on gemma-3-270m), router gate weights and bias in f32, controller
  weights and norms unquantised. The search must enforce this rather than rely on the caller.
- **Budget.** `--budget-bytes` must count actual payload bytes including codebooks and scales,
  and the search must reserve headroom for the non-expert tensors before allocating the rest.

## 3. Formats that can express a good 3-bit result

| Family | Bits/weight (32-group) | Quality mechanism | CUDA today |
| --- | --- | --- | --- |
| `k3` | 3.31 | super-block min/max, uniform grid | none (only k4 raw is wired) |
| `gq3-32` | 3.31 | bf16 scale per 32, uniform signed grid | expands to int8 cache (8 bits, unusable at this size) |
| `uq3` | 3.125 + codebook | learned 8-level codebook per 256, per-32 f16 scale | device dequant to f16 (doubles bytes, unusable) |
| `uq2` | 2.125 + codebook | learned 4-level codebook | same |

Two requirements follow:

- **Native low-bit kernels are part of the format decision.** A 3-bit container only fits the
  card if the kernels read 3-bit bytes directly. Today CUDA either has no kernel (k3) or
  inflates (gq to int8, uq to f16). Whichever family is chosen needs native CUDA decode
  (and prefill) before any GPU result is real. CPU `uq*` is a scalar LUT; a SIMD path is a
  later optimisation, not a prerequisite.
- **Rank-3 experts must be decodable per slice** so a grouped expert GEMM reads 8 experts at
  3 bits without materialising anything.

## 3a. Constraints from the trained precision map

The checkpoint's per-tensor formats are the starting point for every candidate (the map and
the rules are in [INKLING-PLAN.md](INKLING-PLAN.md), "Trained precision is the reference").
The search treats them as hard constraints, not hints:

- f32 control tensors, the router gate and bias, and the loop controllers are frozen at their
  trained format (54 MiB). They are never in the allocation's choice set.
- Each tensor's trained format is its precision ceiling. No assignment promotes a tensor above
  it, because there is no information to recover: an NVFP4 expert stored as `q8` costs twice
  the bytes for the same weights.
- Each expert tensor's baseline option is its native format at zero added error. Every lower
  option is scored against the exact native decode, so the cost table measures what the
  reduction loses relative to the trained weight, not relative to another quantisation.
- The MXFP8 layers (20-23) and the NVFP4 layers (0-19) are separate groups in the allocation,
  because the trainer already treated them differently.
- The bf16 dense tensors (embeddings, attention) enter the allocation with their own bf16
  ceiling and are reduced only where the measured cost per byte beats an expert reduction.

The arithmetic that forces the search: the text decoder is 17.59 GiB at trained precision and
the experts alone are 14.59 GiB, so an 11 GiB container must take expert bits below trained
precision. Where it does so is exactly what the search decides; a uniform method decides it by
accident.

## 4. The search itself

Per the design note, the search is external tooling. Its requirements, in the order the
results depend on them:

1. **Reader for the published checkpoint.** The experts are NVFP4 (E2M1 codes, E4M3 scale per
   16, per-expert factor) and MXFP8 (E4M3 values, E8M0 scale per 32). The dequantisation is
   exact in f32 and defined in `Inkling2LoopDequantizeExperts`. The search must read these
   directly; dequantising the whole model to bf16 first is 49 GB and does not fit carina's
   RAM alongside a reference pass.
2. **Calibration.** Forward passes over calibration text recording per-linear input
   statistics (mean square per channel, or a Hessian proxy). 26 B at 3 passes: sampling a few
   hundred sequences of 2,048 tokens is the practical budget. Activation statistics are what
   turn a per-tensor metric into a quality metric.
3. **Per-option reconstruction.** For each tensor and each candidate width (2, 3, 4, 6 bits,
   `uq`/`gq`/`k`), a GPTQ-style layer-wise reconstruction with error feedback, scored by
   output error weighted by the calibrated input statistics. This produces the cost table the
   allocation consumes.
4. **Allocation under an exact budget** (RCO's contribution): knapsack over all tensors and
   experts with the byte cost known exactly; non-decomposable loss handled as RCO does
   (Riemannian projection plus greedy/DP). Output is `assignments.json`.
5. **Codebook learning** (GSQ/SLQ's contribution): for `uq*`, per-super-block levels fitted to
   the weights (SLQ's learned asymmetric codebook; GSQ's Gumbel-Softmax grid at fixed bits).
   Output is `codebooks.json`. Its size at 26 B is a real cost: an 8-level f16 codebook per
   256 weights is 16 B per 96 B of 3-bit data, 17 percent overhead, so `uq3` is only worth it
   if the codebook measurably beats `gq3` on `compare`.
6. **Expert-aware allocation.** The router selects 8 of 128 experts per token. Expert usage
   can be measured on the calibration corpus and used to spend bits where tokens actually go.
   Nothing published does this; it is the most obvious lever for MoE at this budget and it is
   cheap to measure.
7. **Determinism and resumability.** The search is hours to days on one box. It must be
   resumable per tensor, deterministic in its RNG, and parallel across tensors.

Options deliberately out of scope unless quality demands them: weight rotation before
quantisation (QuaRot/SpinQuant) changes the runtime graph and needs a matching activation
transform; activation-aware scaling (AWQ) can be folded into adjacent weights at pack time
when the pattern is a linear followed by a norm, but must be verified per architecture.

## 5. Acceptance gates for Inkling on carina

1. Container at most 11 GiB with q4 KV at 96k context (the llama.cpp baseline is 10.6 GiB).
2. `compare` against the exact native decode of the published checkpoint, reference
   cached, on held-out text:
   mean KL and top-1 agreement bounds set by measurement (ADR-010), not guessed, with the
   llama.cpp IQ3_S result recorded as the yardstick.
3. Greedy text on three prompts is coherent and matches one of the published quants in
   character; no NaN or inf in any per-position statistic.
4. CPU decode works (slow is acceptable), CUDA decode runs native low-bit kernels and reaches
   the recorded TPS target on the 3060.
5. Every produced container is reproducible from its assignment, codebook and seed triplet.

## 6. Work units

| Unit | Content | Gate |
| --- | --- | --- |
| Q0 | Reference cache and batch compare | numbers identical to the current per-run path; one JSON row per candidate |
| Q1 | Rank-3 expert quantisation: codecs, `quantize`, loader slicing | an expert-stacked tensor quantises and decodes per slice, byte-exact round trip |
| Q2 | Provenance in `ModelInfo` extras; protected-tensor enforcement | `inspect` shows the method and budget; a low-bit embedding assignment is refused |
| Q3 | Baseline container under the section 3a constraints: control tensors frozen, nothing promoted, expert reductions per layer group, bf16 dense reduced only where measured cheaper | at most 11 GiB; `compare` numbers recorded as the baseline to beat |
| Q4 | Allocation with calibrated reconstruction costs | beats Q3's KL at equal bytes |
| Q5 | Codebook learning for `uq2`/`uq3` | beats Q4 at equal bytes, or is dropped on evidence |
| Q6 | Expert-aware allocation | beats Q5 at equal bytes |
| Q7 | Native CUDA 3-bit decode and grouped expert GEMM | GPU `compare` matches CPU; TPS recorded against 49 |

Q0 to Q3 are prerequisites for everything else and are independent of which search method
wins. Q7 is independent of the search and can proceed in parallel once Q3 fixes the format.
