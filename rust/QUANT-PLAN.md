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

## 3b. How the released GSQ-RCO builds were made

Measured 2026-12-02 from the upstream sources (`IST-DASLab/GSQ`, `IST-DASLab/RCO`, both
shallow-cloned and read at their default branches) and from the four published per-tensor
allocations (`tensor-allocation/Inkling-2-Mini-GSQ-RCO-<ID>.rco-allocation.txt`). This is the
reference pipeline the requirements below are measured against.

### The pipeline, as actually run

1. **Teacher is the released checkpoint.** The reference log-probabilities come from the
   NVFP4/MXFP8 model itself (`RCO/src/metrics.py`, `compute_reference_log_probs`), not from a
   bf16 copy. Our section 3a rule 5 matches this.
2. **Per-tensor candidate database.** Each of 169 tensors is quantised at every candidate
   format by GSQ (`RCO/run_quantize.py` writes `<layer>/<bw>.pth`, so a database is one file
   per tensor per width). GSQ itself is GPTQ then Gumbel: `src/prior/gptq.py` supplies the
   Hessian-initialised codes and scales, then `src/quantization/gumbel_quantizer_2bit.py`
   puts one learnable logit per weight slot over the grid, samples Gumbel noise, anneals
   temperature high to low and logit scale low to high, and trains with Lion on the
   layer-wise MSE between the real and quantised MLP output (`models/base.py:444`
   `calculate_mse` compares `forward_with_quantized` against the fp forward). Config
   defaults: `gsq_bits 2` (also 3, 4, ternary), `groupsize 128`, `std 0.01`, `strength 6`,
   `temperature [2, 0.05]`, `scale [100, 500]`, `num_epochs 10`, GPTQ `nsamples 512`,
   `percdamp 0.1`, `blocksize 128`.
3. **Two separate ladders.** The README states it and the allocations confirm it: dense
   tensors choose among `IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0`, `ffn_gate_up_exps` among
   `IQ1_S ... IQ3_S`, and `ffn_down_exps` between `Q2_0` and `IQ4_NL`. The ladders differ
   because a down projection has 1152 columns and only low-bit types tile that row length.
4. **RCO search.** `RCO/rco_search_quant.py` with `--bitwidths 2..8`, `--target-avg-bits B`,
   `--objective kl`, `--n-steps 300`, `--lr 0.1`, `--tau 1.0 -> 0.01`, `--n-gumbel-samples 1`,
   `--calibration-data fineweb_edu`, `--calibration-samples 256`,
   `--calibration-seq-length 2048`, `--batch-size 4`. Groups are layers (or layer-expert
   pairs for MoE); each group's weight is its parameter count.
   - The model is made differentiable in the bitwidth by `WeightInterpolation`: the weights
     become `W_ref + sum_b p_b * (W_b - W_ref)`, so a forward pass costs `n_bw` weight
     versions in memory and gives `dL/dalpha` through a real forward.
   - Each step samples Gumbel noise, solves an exact knapsack by DP over the budget
     (`budget_constrained_argmax`), takes the straight-through gradient through the softmax,
     projects it onto the budget tangent plane (`manifold.py: project_gradient`), steps Adam,
     then retracts along the cost vector by bisection (`manifold.py: retraction`) so the
     budget holds to `1e-4` bits, and re-projects the moment (`vector_transport`).
   - Objective is KL against the cached teacher log-probs over the top 10 reference tokens
     per position (`metrics.py: compute_kl_loss` with `topk`), not a per-layer proxy. This
     is what makes the assignment non-decomposable, and why the paper needs a manifold
     rather than a greedy knapsack.
   - Final rounding is a second DP over the learned probabilities (`round_with_budget_dp`),
     then assembly.
5. **Fixed tensors are excluded from the search**, not merely given a high bit-width. In the
   released builds 535 of 704 tensors are pinned: every norm, conv, bias, clip and relative
   table at F32, plus `token_embd.weight`, `attn_rel.weight`, `attn_sink_proj.weight` and the
   loop controllers at BF16.

### What the allocations say about Inkling specifically

Bits per weight of the attention tensors at the 3.50 bpw build, mean over `attn_q`, `attn_k`,
`attn_v`, `attn_output`, `attn_gate`:

| Layer group | IQ2_S | Q2_K_XL | IQ3_XXS | IQ3_S |
| --- | --- | --- | --- | --- |
| loop layers 6-17 (run 3x) | 5.13 | 5.50 | 5.73 | 6.42 |
| every other layer | 4.55 | 4.58 | 4.91 | 5.42 |

Routed experts, mean of gate_up and down:

| Layer group | IQ2_S | Q2_K_XL | IQ3_XXS | IQ3_S |
| --- | --- | --- | --- | --- |
| early L0-5 | 1.84 | 1.86 | 1.97 | 2.56 |
| loop L6-17 | 2.93 | 3.22 | 3.53 | 3.68 |
| late L18-23 | 2.32 | 2.83 | 3.42 | 3.60 |

Ranking tensor roles by how much they gain between IQ2_S and IQ3_S
(`attn_output` +1.52, `ffn_down_exps` +1.19, `attn_q` +1.10, `attn_gate` +0.98, `attn_v`
+0.90, `attn_k` +0.89, `ffn_gate_up_exps` +0.57, every norm/conv/controller +0.00) gives the
sensitivity order the search found: the loop-reused layers, then `attn_output`, then the down
projections, then the query projection; the gate/up half of each expert is the cheapest place
to spend, and the norms, convs and controllers are never worth touching.

Two consequences for our pipeline:

- A per-tensor sensitivity table over this model puts bits in the same places by hand, so a
  knapsack over measured reconstruction costs should recover most of what RCO's gradient
  search found, at a fraction of the cost. That is the Q4 unit below, and the allocations
  give it a target to be judged against.
- Because MCF can express per-expert tensors (rank-3 stacked experts) where GGUF cannot, we
  can allocate per expert rather than per layer. RCO had to group the 128 experts of a layer
  together; the released builds therefore cannot show whether that mattered.

### What Mantle is missing, in order of cost

1. **No teacher-scored cost table.** `quantize` picks a method per tensor from flags and
   never measures what the reduction cost. GSQ's own unit of measurement is the layer-wise
   output MSE, which needs one forward per candidate width over cached activations.
2. **No calibrated initialisation and no learned grid.** We have RTN with min/max clipping
   (`quantize.rs: min_max_finite`, `quantize_tensor`) and a k-means codebook for `uq*`. GSQ
   starts from GPTQ (Hessian) and then learns the grid by gradient. Neither exists here.
3. **No end-to-end objective.** `--budget-bytes` is a size assertion, not a search, and there
   is no way to ask for the assignment that minimises KL at that budget.
4. **No reference cache or batch driver.** Already listed in section 1; RCO needs it too, so
   it is shared work, not a detour.
5. **No nominal-to-actual bits table.** RCO's `--bitwidth-map` maps a nominal width to its
   real bpw so the budget is exact. Our `QuantRecord` has block sizes but no bpw accessor,
   which the knapsack needs.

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
| ~~Q4a~~ done 2026-12-02 | `mantle probe`: captures the activation each tensor's matvec consumes (`engine/src/taps.rs`), then scores every candidate method analytically as layer-output MSE plus exact payload bytes. One forward, no gradient search. `mantle allocate` solves the assignment as a multiple-choice knapsack over that table and writes the existing `--assignments` JSON | works: 197/198 tensors on Qwen3-0.6B in one pass. The table discriminates strongly (marginal value of the k4 to k6 upgrade spans 55,000x across tensors) and reproduces the released builds' shape (loop layers and output projections worth bits, gate/up experts not) |
| Q4 | Allocation under a per-role floor, scored by *end-to-end* sensitivity rather than per-tensor reconstruction | beats uniform at equal bytes; see the measured failure of the local-only objective below |
| Q4b | Leave-one-out sensitivity: KL against the source with exactly one tensor quantised, per tensor per method, then a knapsack over those deltas. Unblocked by `keep`; measured cost is about 11 s per tensor per method | ranking check done (see the table above: it differs from the local-MSE ranking). Remaining gate: the resulting container beats uniform at equal bytes |
| Q5 | Codebook learning for `uq2`/`uq3` | beats Q4 at equal bytes, or is dropped on evidence |
| Q6 | Expert-aware allocation | beats Q5 at equal bytes |
| Q7 | Native CUDA 3-bit decode and grouped expert GEMM | GPU `compare` matches CPU; TPS recorded against 49 |

### Measured: a per-tensor local objective does not allocate well

Two experiments on Qwen3-0.6B (source `Qwen3-0.6B.mcf`, 28-token calibration
capture, 139-position held-out text, `mantle compare` as the judge):

| Assignment | Payload | Summed local `abs_mse` | mean KL | top-1 |
| --- | --- | --- | --- | --- |
| uniform k4 | 321.3 MB | 26.86 | 0.265 | 74.1% |
| knapsack over k2/k3/k4/k6/q8 at the k4 budget | 321.1 MB | 1.88 | **1.548** | 40.3% |
| uniform k6 | 470.3 MB | 1.91 | 0.037 | 91.4% |
| knapsack floored at k4, at the k6 budget | 431.6 MB | 0.31 | **0.070** | 84.2% |

The unconstrained knapsack cut summed local error by 93% against uniform k4 and
made end-to-end KL six times worse. Adding a floor at k4 fixed the gross damage
but still lost to uniform k6 at equal bytes while leaving 39 MB unspent.

Root cause, in two parts: the probe scores a tensor on activations from the
*unquantised* prefix, so it never sees the activation shift that earlier
quantisation causes; and a local output error carries no information about
downstream amplification, which is large here (a 2-bit `k_proj` survives
softmax into 28 residual layers with a small local error and a large task
error). The released pipeline behaves as if it knows this: RCO's objective is
end-to-end KL through a real forward of the mixed model across 300 steps, and
its per-tensor database only supplies candidates, never the score.

`keep` (done 2026-12-02) makes the corrected measurement possible: `quantize`
now accepts `keep` per tensor, so a container with exactly one tensor quantised
and everything else byte-identical to the source costs one `quantize` run
(0.7 s on Qwen3-0.6B) plus one `compare` (about 10 s).

Measured leave-one-out at k4 on Qwen3-0.6B against the source:

| Tensor | Leave-one-out KL | top-1 | Local-MSE rank |
| --- | --- | --- | --- |
| `lm_head.weight` | 0.02449 | 88.5% | 35 |
| `layers.27.mlp.down_proj` | 0.01366 | 91.4% | 1 |
| `layers.0.self_attn.v_proj` | 0.00487 | 98.6% | 185 |
| `layers.0.mlp.down_proj` | 0.00116 | 97.1% | 190 |
| `layers.0.self_attn.k_proj` (k2) | 0.04454 | 91.4% | 181 |

The local-MSE ranking is not the sensitivity ranking. `lm_head` is 35th locally
and the most damaging tensor measured; three of the five tensors sit in the
bottom twenty locally while all five are among the top five of the sample. One
`k_proj` at k2 costs 0.044 KL, about a sixth of what quantising every tensor to
k4 costs (0.265), which is precisely the tensor the local knapsack chose to
demote.

So the corrected requirement is an end-to-end signal. In cost order:

1. **Leave-one-out sensitivity** (Q4b): quantise one tensor at a time from full
   precision, measure KL against the source, then knapsack over those deltas.
   No autograd needed, one forward per tensor per method, and it does see
   downstream amplification. Blind to interactions between quantised tensors.
2. **Sequential reconstruction**: score each tensor on activations produced by
   the already-quantised prefix. Fixes the activation shift, still local.
3. **RCO-style search**: a differentiable mixture over candidates with the
   budget manifold and a KL objective. The only option that sees both effects;
   also the most expensive, and the one the reference uses.

Q0 to Q3 are prerequisites for everything else and are independent of which search method
wins. Q4a is the cheapest step in the whole list and needs no new search code: it turns the
existing per-tensor quantiser into a measured cost table, and a knapsack over that table is
Q4. Q7 is independent of the search and can proceed in parallel once Q3 fixes the format.
