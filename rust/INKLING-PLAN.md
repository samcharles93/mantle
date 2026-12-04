# Inkling-2-Mini requirements and plan

Written 2026-12-01. Architecture facts and reference citations live in
[research/looped-and-diffusion.md](research/looped-and-diffusion.md) section 4A;
this file is the work breakdown, the gates, and the one decision the owner has
to make.

## The packed source container

`/work/models/mcf/Inkling-2-Mini.mcf`: 20,187,979,248 bytes (20.19 GB,
18.80 GiB), header v1.3, 8 sections, 1,170 tensors, built 2026-12-01 with
`mantle pack --extra-weights mtp=mtp.safetensors`. Dtype breakdown from
`inspect`: 40 NVFP4 (10.68 GiB, the routed experts of layers 0-19), 8 MXFP8
(3.92 GiB, layers 20-23), 1,048 BF16 (4.18 GiB, backbone, embeddings, vision
tower, MTP), 74 F32 (948 KiB, control tensors). The size matches the source
directory because the experts stay in their published formats. `tokenizer.json`
is embedded; the checkpoint's `tiktoken/tokenizer.model` is not, which is one
thing to check against HF tokenisation once the architecture runs.

The tiny oracle is ready: `rust/oracle/inkling/` holds the reference forward at
1, 2 and 3 passes (`tiny.json`, 350-tensor weights in `tiny-model/`, generator
and README). `mantle pack` builds a 1.7 MiB container from it, so A1 can be
developed and gated against real checkpoint names before the full model.

## The baseline to match or beat

llama.cpp on carina (RTX 3060 12 GiB) runs the ISTA-DASLab GSQ-RCO IQ3_S GGUF:

| | |
| --- | --- |
| File | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB, 3.06 bpw |
| Flags | `-ngl 99 -c 98304 -np 1 -ctk q4_0 -ctv q4_0 -ub 256 -fa on --jinja` |
| Speed | about 49 tok/s fully on the GPU at 96k context |
| Requirement | llama.cpp >= b12611 |

The model is 26.39 B parameters in 24 layers, with layers 6..17 executed three
times (`num_passes` 3). Experts are 14.59 GiB of the 19.5 GB HF checkpoint:
NVFP4 (4.25 bpw) in layers 0..19 and MXFP8 (8.5 bpw) in layers 20..23.

## Why the expert format decides full-residency fit

A 3060 has 12 GiB, so keeping the entire container resident in VRAM needs it
near 11 GiB.

| Format | Bits/weight | 26.39 B in that format | Fits 12 GiB VRAM in full |
| --- | --- | --- | --- |
| BF16 | 16 | about 49 GiB | no |
| Native NVFP4/MXFP8 mix | about 4.4 | about 19.5 GB | no |
| Mantle k4 / gq4-32 | 4.31 / 4.6 | 14.2 / 15.2 GiB | no |
| Mantle gq3-32 | 3.31 | 10.9 GiB | only with embeddings re-quantised and little headroom |
| llama.cpp IQ3_S | 3.06 | 10.6 GiB | yes, with q4_0 KV |

So the route that reproduces Sam's 49 tok/s all-resident run is a 3-bit
container. The faithful NVFP4/MXFP8 container exceeds 12 GiB VRAM on its own,
and pure CPU decode of 5.5 GB of expert bytes per token is roughly 4 to 6 tok/s
(research 4A, section 8). Go's naive PCIe/CPU-layer offload wasn't worth porting,
so the current CUDA path starts as full-VRAM only, not as a permanent ceiling:
hybrid placement (trunk and hot KV in VRAM, cold experts and overflow KV in
host RAM) lets larger models and long contexts run well on smaller GPUs without
forcing everything into VRAM.

## Workstreams

### A. Architecture and runtime (format-independent, about 90 percent of the work)

| Unit | Content | Gate |
| --- | --- | --- |
| A0 | `inkling2_loop` arch spec and detection (done 2026-12-01: recognition, MoE-gate exemption, and every name the current `Layer` shape can express, pinned by `model/tests/inkling.rs`). Remaining: loader/runtime fields for the block-attention queries, controllers, relative bias and sink, L2 clips, k/v convolutions and rank-3 stacked experts; loader allow-list; refuse `is_varloop` | the published config detects as `inkling2_loop`; after the loader work, fixtures load and `inspect` shows every tensor |
| A1 | Config, inventory and loading (done 2026-12-01 on the shared path: `HFConfig` carries the published fields, folds the HF aliases and nested `loop_config`, normalises `hybrid` to `full_attention`, and aliases `sliding_window_size` onto `sliding_window`; `inkling2_spec` carries `InklingInventory` with the exact tensor set and dtype-aware shapes (packed NVFP4, full-width MXFP8, dense tiny); `loader.rs` validates both checkpoints (tiny 350 names, published 694 plus 128 excluded companions) and resolves per-layer geometry once in `build_layer_load_configs`, including the sliding head overrides. The tiny container is committed as `rust/oracle/inkling/tiny-model/tiny.mcf`). Remaining: the single pass (`--loops 1`): block attention residual (block-state list, per-query softmax over rows), no-RoPE attention with L2 clip, log scale on full layers, relative bias gather, sink logit, sigmoid output gate, k/v depthwise convolutions (static and dynamic taps), post-attention and post-MLP convolutions with state, softcapped top-8 MoE with selection bias and `route_scale`, final input attention and logit softcap, head trimmed to 200,058 | HF `Inkling2LoopForCausalLM` with `loop_num_passes = 1` on the tiny config: per-block taps and logits within the ADR-010 bound; greedy tokens equal |
| A2 | Execution plan: layers 6..17 visited three times, per-visit attention cache and conv state, per-pass cache offset, message attention and four controller gates per loop layer per pass | HF oracle at `loop_num_passes` 2 and 3: taps, messages, gates and logits; greedy tokens equal |
| A3 | Batched prefill (loop-major; exact because caches are per pass, no last-loop analogue), routed-expert grouping | prefill logits equal the token-by-token path within the measured bound; prompt TPS recorded |
| A4 | MTP speculative decoding: 3 layers plus a markov head, 54 tensors, 317.9 M parameters (0.59 GiB bf16), `mtp_config` from `config.json` (`block_size` 8, `markov_rank` 256, `target_layer_ids` [5, 23, 41, 48] indexing executed steps). Weights are `mtp.`-prefixed tensors per ADR-013, never a section | 16/16 greedy with the drafter; speed recorded |

Blockers in current code, from research 4A.6: the MoE block requires a shared
expert and `silu` (Inkling has neither), expert weights are per-expert `Weight`s
while the checkpoint is one stacked tensor with interleaved gate and up rows,
`Layer` has one `AttnCache` and no conv-state slot per visit, and there is no
relative bias or sink input in the attention path.

### B. Expert format (one decision)

#### Trained precision is the reference

The published checkpoint mixes four storage precisions on purpose. Each tensor's
trained format records how much precision the model needs there, so the
quantisation path starts from that map, never from a uniform method. Measured
from `Inkling-2-Mini.mcf` (1170 tensors, 18.78 GiB):

| Trained format | Tensors | GiB | What it says |
| --- | --- | --- | --- |
| f32 | block-attention residual queries, cross-pass queries, router bias | 0.001 | selection and control signals; kept at full precision even next to 4-bit experts |
| bf16 | router gate, loop controllers | 0.053 | routing decisions; tiny and sensitive |
| bf16 | attention projections (`wq_du`, `wo_ud`, `gate_attn`, `wk_dv`, `wv_dv`, `wr_du`) | 1.218 | dense path the trainer chose not to quantise |
| bf16 | `embed`, `unembed` (201,024 x 2,304 each) | 1.725 | the only large bf16 tensors |
| NVFP4 (E2M1, E4M3 scale per 16, per-expert factor) | routed experts, layers 0-19 | 10.679 | quantisation-aware 4-bit; this *is* the trained weight |
| MXFP8 (E4M3, E8M0 scale per 32) | routed experts, layers 20-23 | 3.916 | the last four layers were deliberately kept at 8 bits |
| bf16 | vision tower, MTP drafter | 0.593, 0.592 | outside the text decoder |

Rules that follow from the map, binding on every container route:

1. Native storage is exact. NVFP4 and MXFP8 stay in their published layout
   (ADR-012); the runtime decodes them, the container never re-grids them.
2. f32 control tensors, the router gate and bias, and the loop controllers keep
   their trained format in every container. Together they are 54 MiB.
3. A tensor never moves to a different format at equal or lower bits without a
   measured search. NVFP4 to `k4`/`gq4` is a re-grid (block 16 to 32,
   non-uniform E2M1 levels to a uniform grid) at about the same size, so it is
   strictly worse than native and is not a route.
4. The MXFP8 layers are not demoted to 4 bits by default. The trainer spent 8
   bits there; going lower is a search result with a measured cost, never an
   assumption.
5. Reductions are measured with `mantle compare` against the exact native
   decode (`mcf::native_experts::decode_to_bf16`), not against a re-quantised
   copy.

What that means for full-residency GPU runs: the text decoder is 17.59 GiB at
trained precision, of which the experts are 14.59 GiB. Keeping every weight in
VRAM at once requires either ~20 GiB of VRAM or a B4 search that takes experts
below trained precision under rules 2-5. Hybrid execution (dense trunk and hot
KV in VRAM, experts and overflow KV in host RAM) avoids that full-residency
requirement so the faithful container doesn't have to fit VRAM in full to run on
smaller cards.

| Route | What it needs | Fidelity | Full-VRAM fit |
| --- | --- | --- | --- |
| ~~B1 Pack-time requant to k4/gq4~~ | retired 2026-12-02: `pack --dequant-experts` then uniform `quantize --method k4` ignores the trained precision map, re-grids the NVFP4 experts at no size gain and demotes the MXFP8 layers to 4 bits. `--dequant-experts` stays only to produce a bf16 reference for `compare` | | |
| B2 Native NVFP4 and MXFP8 dtypes (0x80, 0x81; research 4A.7 route 2) | Done 2026-12-02 (B2b): zero-copy `NativeExpertMat` over the mapped container and in-place per-block `f32` matvec (`native_expert_matvec` in `engine/src/forward.rs`, row-parallel via `rayon`) for both `NVFP4` and `MXFP8`, eliminating the BF16 decode copy (45.56 GiB: 24 layers at 1.0192 G expert values each, 2 bytes per value, so 37.97 GiB over the 20 NVFP4 layers and 7.59 GiB over the 4 MXFP8 ones) and evaluating native weights without BF16 rounding; later CUDA | exact `f32` evaluation of the native checkpoint | needs hybrid placement under ~20 GiB VRAM (17.59 GiB text decoder) |
| ~~B3 IQ3_S import as a versioned MCF dtype~~ | rejected 2026-12-01: quantising a quantisation is not a path worth having. The GGUF IQ3_S file is a yardstick for speed and quality, never a source. | | |
| B4 Mantle-native GSQ-RCO search (finish the Go start in Rust) | assignment search, codebook search, per-tensor budget; quantize already consumes their JSON. The reference pipeline is documented in [QUANT-PLAN.md](QUANT-PLAN.md) section 3b from the upstream sources and the four released allocations: GPTQ then Gumbel-Softmax per-tensor grids, two candidate ladders (dense vs `gate_up` vs `down`), then a KL search over per-layer bitwidths with an exact budget manifold | depends on the search quality | yes on 12 GiB if under about 3.3 bpw |

B2 is the faithful format and the first end-to-end run: the native container
already exists, so the missing piece is the CPU expert kernel, not a bf16
detour. B4 is the route to full-VRAM residency on a 12 GiB card, because it's
the only one that can lower expert precision deliberately under the rules above
(though it's the largest piece of new research); hybrid GPU+host placement is the
other path when a model or context doesn't fit VRAM.

Recommendation: A0..A2 and the B2 runtime first (CPU, exact, architecture
proven against the HF oracle on the published weights). The GPU container is
then a B4 search over the trained precision map: see
[QUANT-PLAN.md](QUANT-PLAN.md). The source is always the published checkpoint;
`mantle pack` stores its NVFP4 and MXFP8 experts natively by default, and
`--dequant-experts` exists only for a bf16 `compare` reference. The llama.cpp
IQ3_S container is a speed and quality yardstick only.

Where B4 should spend its bits is not a guess: the released RCO allocations put
the loop layers at 6.42 bpw against 5.42 for the rest at the 3.50 bpw build, and
low-bit the early expert layers (1.84 at the 2.75 bpw build) harder than the
loop and late ones. The ranking, per group, is in QUANT-PLAN section 3b.

### C. GPU execution

| Unit | Content | Gate |
| --- | --- | --- |
| C1 | MoE on the device: routed expert GEMMs, top-8 gather, softcapped activations | device logits equal the CPU path within the ADR-010 bound. Done 2026-12-02 for the block itself: `NativeExpertWeights` reads each expert at a byte offset into the mapped payload, and `moe::routed_ffn` runs the router matvec, `moe_router`'s deterministic top-k, both native expert matvecs, the interleaved SwiGLU (silu and softcapped) and `moe_accumulate` on the device. Gated by `routed_ffn_matches_the_cpu_moe_block`: 1.9e-8 for silu and 1.8e-8 for softcapped swiglu against the engine's CPU `moe_block`. Open: the device loader still rejects MoE layers (only the block primitive exists, so nothing reaches it yet), and the top-k indices round-trip to the host once per block |
| C2 | Inkling on the device with full residency | 16/16 greedy against the CPU path; TPS recorded against llama.cpp's 49 |
| C3 | Per-visit KV and conv state on the device, 96k context | memory report matches the research 4A.4 table (32 KiB/token at 3 passes) |

C1 is required for any GPU route. The routed block now runs on the device; what
still blocks a GPU route is the device loader rejecting MoE layers, which cannot
lift until C2's remaining block features (relative bias, attention sink, L2
clips, the depthwise convolutions and the block residual) stop being rejected
too.

## Where the Go GSQ/RCO work stopped

- `pkg/mcf/gguf.go` (544 lines, tested) parses GGUF v3 and transcodes one quant
  type, Q8_0, into the MCF q-family exactly. No other ggml type is in the table,
  IQ3_S is not present, and nothing calls the reader: it is not wired into
  `pack` or any command.
- The GSQ/RCO *consumer* side is complete in Go and ported to Rust:
  `quantize --assignments` (RCO/SLQ per-tensor choice), `--codebooks` (SLQ
  codebooks) and `--budget-bytes` (the RCO budget guarantee).
- The *producer* side, the search that emits those JSON files, is not in the
  tree in either language. The GSQ-RCO project's own tooling produced the files
  and the GGUF being run today.

So B3 means adding the IQ3_S block layout and decode, and B4 means writing the
search.

## Traps for A1 shape validation and the forward

Recorded from the first review pass so the next stage does not relitigate them:

- `w13_weight` is `[experts, 2*moe_inter, hidden]` only in the dense tiny
  checkpoint. The published container stores it packed: `U8 [128, 2304, 1152]`
  and `w2_weight U8 [128, 2304, 576]`, with the last dimension halved by NVFP4
  packing and the middle dimension the row count. Shape validation must be
  dtype-aware, or refuse native expert payloads explicitly for the first pass.
- `rel_logits_proj.proj` is `[d_rel, sliding_window_size]` on sliding layers and
  `[d_rel, rel_extent]` on full ones; the tiny fixture proves both widths.
- `q_l2_clip.scale` is `[heads, head_dim]` and `rel_l2_clip.scale` is
  `[heads, d_rel]` using the layer type's head count; the bias' extent is the
  layer's, not the config's.
- The loop range must start on an attention-residual block boundary because the
  reference drops `num_pre_loop_blocks + 1` block states between passes; the
  `+1` assumes exactly one block state was appended during the first pass.
- The tiny config has `d_rel = 4`, `conv_kernel_size = 4`, `rel_extent = 16`
  and `sliding_window_size = 8`. The 24-token prompt reaches distances up to
  23, so the relative-bias gate now discriminates the two extents (8 and 16).
  Two coincidences remain: `kv_heads * d_rel` and `kv_heads * conv` both give
  8, so a rule that mixes the rel width with the conv width is degenerate;
  and the sliding window's key drop lives inside the attention op, which is
  not captured, so only the layer diff can see it.
- The three L2 clips still never reach their thresholds on the perturbed
  fixture: q peaks at 1.08 against 22.627, k at 0.41, rel at 0.85 against
  8.0. The clamp branch is covered only by crafted unit tests. The scale
  multiply, which the original fixture could not see because every scale was
  one, is now non-unit and asserted: a dropped scale fails the clip gates.
- The log scale is the identity while `(position + 1) <= log_scaling_n_floor`,
  positions 0..7 at the fixture's floor of 8, and strictly positive above it.
  The 24-token prompt spans both regimes: the captured `l2_clip` and
  `log_scale` stages agree exactly through position 7 and differ above (up to
  5.0e-2 on q and 3.8e-2 on the relative states). The full-layer gates assert
  that boundary as well as their own output.
- The tiny checkpoint perturbs the values the reference initialiser fixes:
  every RMSNorm weight and clip scale is `1 + 0.1 * N(0, 1)`, every
  block-residual query is `0.1 * N(0, 1)`, from `PERTURB_SEED`. A diff against
  the unperturbed checkpoint shows exactly 26 query tensors, 30 norm weights
  and 24 clip scales changed, nothing else. This is what makes a dropped norm
  weight, a dropped clip scale and a swapped q/k/v query visible; the gates
  assert dropped-weight errors of 1.7e-2 to 7.1e-2 and swapped-query errors of
  2.8e-2 to 9.7e-2 against a 1e-5 tolerance.
- Remaining blind spots after the perturbation: the clip thresholds are still
  unreached (unit tests only), the dynamic convolution's `static_w` is still
  zero (the crafted `ops::conv` test covers its orientation), the post-attention
  and post-MLP convolutions have no pre-conv capture, and the log scale stays
  at 1 below `log_scaling_n_floor`.
- Changing `input_ids` does not preserve the old prefix bit for bit. Torch
  selects and blocks kernels by tensor shape, so a longer sequence rounds
  differently: extending the prompt from 7 to 24 tokens moved step inputs and
  outputs by at most 5.3e-8, routers by 4.8e-7, gates by 6.0e-7, logits by
  2.1e-7 and mechanism captures by 1.55e-6, while the safetensors and the
  packed container stayed byte-identical. Re-measure every gate after a prompt
  change; the old numbers do not carry over.
- The relative-bias capture zeroes exactly the masked distances and nothing
  else: on sliding layers 1648 of 2304 slots (negative distance and distance
  at or above 8), on full layers 1248 (the same negative-distance half plus
  distance at or above 16). A bias gate must
  compare the whole tensor and, separately, show that a clamp-and-gather
  without the mask moves the output above its tolerance; the mask is doing
  real work on 54 to 72 percent of the tensor.
- The bias gate holds a tighter tolerance (1e-7) than the projection gates
  (1e-5). Its contraction is only `d_rel` terms, so it matches the capture to
  6e-9, but the raw-input signal at the bias output is small: 2.4e-5 on
  layer 0. At 1e-5 the wrong-input check would pass with only 2.4x margin;
  at 1e-7 it keeps about 240x. That bound is tied to reading the captured
  states: it is the first gate whose tolerance will move when the forward
  computes its own input, so re-derive it at the layer diff instead of
  carrying the literal.
- `common::mechanism_values` selects by name, and `mechanism_query` by name
  plus query, then asserts a unique match. That holds in a pass-1 capture; in
  passes 2 and 3 the loop layers execute twice per pass and emit the same
  mechanism name twice. An A2 gate must select by occurrence as well. The
  uniqueness assert makes the ambiguity fail loudly today, so do not relax it
  to `first()`.
- `passes = 1` being the plain model is an assumption, not a verified fact: the
  one-pass fixture runs the loop layer classes with the message path disabled.
  It is still the right first gate, but do not state equality as measured.
- Engine tests load MCF files, so the tiny container must be committed or
  buildable in-test before the forward can be gated; and `tiny.json` has no
  greedy tokens, so "greedy tokens equal" is an A1 deliverable (extend the
  generator), not an available gate.
- The loop gate (passes 2 and 3) is A2. Keep it out of A1's acceptance.
- Six attention consumers read the **normed** attention input, not the residual:
  q, k, v (each through its own norm on full layers), the relative-position
  bias, the sink projection and the output gate. In the reference the layer
  calls `self_attn(hidden_states=input_layernorm(x))` and the module reuses that
  tensor for all of them (`modeling_inkling2.py:640-680`). Feeding any of them
  the raw residual is wrong by about 5e-4 on the sink.
- A mechanism gate for layer N > 0 takes its input from the captured
  `model.layers.N.attention_input` entry, not from `steps[N].input`: the step
  input is the residual before the block residual runs. Layer 0 is the only
  layer whose attention input is the step input, because it has no attention
  query.
- Epsilon values are read from the loaded config (`rms_norm_eps`), never
  hardcoded in a gate. Both current checkpoints are 1e-6, so a literal passes
  today and hides the block-stack/value-norm split.

- The two unweighted norms use different epsilons: the block-attention stack
  constructs its norm with the class default, a literal 1e-6, while the value
  norm passes the config's `rms_norm_eps`. Both checkpoints set 1e-6, so no
  fixture can catch a swap; the call sites must be explicit and are.
- The value norm is `rms0` with the config's `rms_norm_eps`
  (mean square plus eps inside the root), not `l2_norm_in_place` (sum plus a
  fixed 1e-6). The two look interchangeable and are not.
- Generic attention and sequence maths belongs in `mantle-ops`, not in
  `engine::inkling` (root AGENTS.md, architecture and package layout). The
  first pass put `rms0`, the clips, the log scale, the short convolutions, the
  relative bias and the block residual in the Inkling module and duplicated
  `ops::rms_norm`; they now live in `mantle-ops`, and only the config,
  inventory and weight validation stay model-specific.
- The value norm runs before the KV cache store, so the cache holds normalised
  values. Storing the convolution output and normalising on read matches on
  short prompts and drifts once the sliding ring wraps.
- A layer has four convolution states (k, v, post-attention, post-MLP). The
  post blocks normalise `(conv + x) / sqrt(kernel + 1)` and the dynamic k/v
  blocks `(conv + x) / sqrt(2*kernel + 1)`; the two must not share a constant.
- The forward on the published container needs native NVFP4/MXFP8 expert
  decode (the B2 kernel work). A1 gates on the tiny container only; running the
  real weights is a later stage.
- The value-norm gate starts from the captured `v_proj.sconv` output, and the k
  clip gate from the captured `k_proj.sconv` output. The sliding convolution
  gate now projects the normed input itself, so the normed-input rule is closed
  for k and v on sliding layers; the dynamic gate closes it on full layers
  through queries 1 and 2. Do not read a green value-norm gate alone as proof
  that the value path takes the right input.
- The static short convolution stores its depthwise kernel in PyTorch's
  convolution orientation: `weight[c, j]` multiplies the token
  `kernel - 1 - j` steps back, so the stored tap order is reversed against
  backward distance. The dynamic form's `static_w` is `[kernel, channels]` in
  backward-distance order. The sliding k/v gate exercises the static
  orientation (reversing it is 1.1e-2 to 2.0e-2 off); the fixture's dynamic
  `static_w` is all zeros, so only the crafted `ops::conv` unit test covers
  that orientation.
- The post-attention and post-MLP convolutions have no pre-conv capture: their
  inputs are the attention and MoE outputs. The shared static primitive is
  covered by the sliding k/v gates; their wiring is only visible to the layer
  diff. The post-MLP capture does give the MoE an end-to-end gate: run the
  router, experts and post-MLP convolution from the captured `mlp_input` and
  compare against `post_mlp_convolution`. Use the same trick for the attention
  output once the attention op exists.
- `w13_weight` is interleaved: even rows are the gate half, odd rows the up
  half, while the in-memory reference tensor is contiguous halves.
  `w2_weight` equals the reference `down_proj` `[experts, hidden, moe]`; the
  checkpoint was loaded into the reference model to verify both. The MoE gate
  asserts the interleaved reading; the halves misreading is 1.2e-2 to 1.6e-2
  off the post-MLP capture.
- The router selection bias (`mlp.gate.bias`) is all zeros in the tiny
  checkpoint, so the fixture cannot show that the bias selects without
  weighting the expert output. `ops::routing::select_routed_experts` is
  unit-tested with a nonzero bias; the production gate compares the selected
  experts and weights. The reference's `topk(sorted=False)` order is
  unspecified, so the gate sorts both selections by expert.
- The MoE activation is `4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)` with the
  sigmoid on the raw gate, not SiLU. The post-MLP convolution capture pins it
  end to end; `softcapped_swiglu` also has a crafted unit test showing the
  difference from SiLU. The reference accumulates experts per expert across
  tokens; the production block accumulates per token across experts, within
  the same f32 tolerance.
- The router sigmoid is an explicit block field. The fast Go approximation
  moves the fixture's routing weights by 1.2e-6 to 2.9e-6, inside the 1e-5
  gate but above the 4.8e-7 the exact sigmoid reaches, and the exact form is
  not slower (`ops/benches/routing.rs`: 1.77 against 2.45 us/token at 128
  experts and top 8). Inkling declares `ExactSigmoid`; the existing
  architectures keep `FastSigmoid` so their outputs do not change.
- The Inkling MoE activation is the softcapped SwiGLU with caps from
  `mlp_gate_softcap` and `mlp_up_softcap`, carried on the block's
  `MoEActivation`. `hidden_activation` is the dense-FFN field and defaults to
  `silu`; reading it for the experts silently selects the wrong activation.
- A layer's query head count comes from `LayerLoadConfig.head_count`, resolved
  once by the loader. A consumer that re-derives it from the `swa_*` fields is
  a second source that can drift from the forward.
- The shared MoE block carries three facts explicitly: the shared expert is
  optional, expert storage is per-expert weights or one stacked interleaved
  tensor, and the activation is `Silu` or the softcapped SwiGLU with its caps.
  The loader sets all four from the spec and config; the runtime never infers
  them from the container. Selection is `ops::routing::select_routed_experts`
  and the router matvec stays in the engine; `k > 8` still leaves the outputs
  untouched, preserving the reference runtime's behaviour.
- The block states the model appends are the **inputs** of the boundary layers
  (0, 3, 6 and 9 at a block size of 3), not their outputs: the loop appends
  `hidden_states` before reassigning it to the layer's output. The final input
  stack is those four tensors plus the last layer's output. Reconstructing it
  from the boundary outputs moves the final logits by 0.50.
- The block attention residual attends over rows per position. Its shared op
  takes one position's rows, so a sequence call must loop positions; the stack
  rows are full-sequence tensors. The epsilon is the block class's default
  1e-6, not the config's `rms_norm_eps`.
- The parallel-stack fork is the failure mode this work keeps inviting: a
  second config parser, inventory, weight view and matvec beside the shared
  ones. Inkling is an architecture on the shared path (ADR-016); when a
  mechanism cannot be expressed, extend `Layer`, `Instance` or `MoELayer` and
  say what is missing.
- Model-specific code labelled generic: `ops::moe` hard-coded the interleaved
  `w13` layout and the softcapped SwiGLU and took dense f32 slices of every
  expert. It is deleted; the router's pure selection is the generic
  `ops::routing` function and the block maths lives in `MoELayer` and
  `forward::moe_block`. The production gate is
  `forward::tests::moe_block_matches_the_tiny_oracle`, through the shared
  loader and the forward.
- A gate that measures a copy proves the copy. The production path is
  `loader.rs`, `Instance`/`Layer` and the forward; a reference implementation
  lives in `engine/tests/common` only where the production code cannot be
  reached yet, and is replaced when it can.
- There are two softcap variants and they are not interchangeable:
  `ops::softcap` uses std `tanh` for the reference comparisons, and
  `ops::fast_softcap` uses the Go fast tanh for the existing decoders. Both
  call sites (`forward.rs`, `prefill.rs`) use the fast variant; the inline
  copies are gone. A gate that compares to torch must use `softcap`.
- `hybrid` is the checkpoint's spelling for a full-attention layer.
  `load_hf_config_bytes` normalises it to `full_attention` and every other
  entry to `sliding_attention`, and aliases `sliding_window_size` onto
  `sliding_window`. Nothing after config load may test for `hybrid` or carry a
  second sliding-window field.
- `build_layer_load_configs` applies the `swa_num_attention_heads`,
  `swa_num_key_value_heads` and `swa_head_dim` overrides to sliding layers
  only. Both checkpoints set them equal to the base values, so the tiny and
  published fixtures cannot see the override; `sliding_head_overrides_apply_per_layer_type`
  in `loader.rs` covers it with a crafted config.
- The loader refuses a missing or mis-shaped inventory tensor, an expert
  companion, an unlisted `model.llm.*` name, and a native NVFP4/MXFP8 expert
  payload with a typed error. The tiny container is dense f32, so the native
  refusal is not exercised by any committed fixture.
- Gate-side geometry comes from `LayerLoadConfig`, resolved by
  `open_container` or `resolve_layer_configs`, the same values the forward
  builds `Layer` from. A test that re-derives head counts or the sliding
  window from the config is a second source that can drift; the relative-bias
  extent is the one exception until its `Layer` block exists, and a gate reads
  the captured projection's width instead.
- The output norm, `unembed` and the logit softcap are covered end to end by
  the final logits capture. The tiny head is 64 rows and untrimmed, so the
  published 200,058 trim boundary is not exercised. The softcap changes the
  fixture logits by at most 4.8e-5, which is why the logits gate uses a 1e-6
  tolerance rather than 1e-5.
- The oracle captures every attention pre-processing step separately (bias,
  plain/scaled/log-scaled L2 clips, log scale, sink), so a wrong mechanism is
  localised without falling back to the layer diff.
- The oracle also captures the value norm; only the attention output gate and
  the softmax path rely on the layer diff.
- Forward tests live in `engine/tests/` and must use `mantle_testkit` and
  `engine/tests/common` helpers (`read_f32`, `argmax`, `max_abs_diff_checked`,
  `skip!`, `bits32`) rather than local copies, which the testkit refactor
  removed.
- The forward's first green should be a step-by-step diff at the first layer
  that diverges (inputs and outputs per executed step, plus the mechanism
  captures), not an aggregate logit delta.

## How a forward unit is gated and reported

Read this before starting a forward unit in a fresh session.

- Measure the gates in a worktree at the commit being reported, never in the
  shared tree. Two agents commit to this tree and the count moves under you:
  `git worktree add /work/worktrees/<name> <commit>`.
- Run `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D
  warnings` and `cargo fmt --all -- --check` **before** the report, and quote
  the numbers. A clippy claim made before the run has been wrong once.
- The default workspace **does not** run the Go-parity suites: they sit behind
  `#![cfg(feature = "full-parity")]`. Those suites are the only guard over the
  six existing architectures, so any commit that touches shared engine code
  (`loader.rs`, `runtime.rs`, `forward.rs`, `prefill.rs`, the `model` crate, or
  the app) must also run
  `cargo test -p mantle-engine -p mantle-app --features full-parity` and report
  it separately. The model-specific Inkling work is additive in
  `engine/src/inkling.rs`; its generic ops now live in `mantle-ops` and the
  existing ops are unchanged, so those commits are additive too. A change to an
  existing op or engine path is what needs the parity tier.
  That command is about 40 minutes on this laptop, and two suites are almost
  all of it: `gemma_prefill` 19m18s and `inspect_matches_go` 17m50s. The rest
  is roughly three minutes; its heaviest pieces are the engine lib tests
  (74 s), the app core tests (64 s) and pack parity (62 s). Skip the two by
  test name, not suite file:
  `-- --skip gemma3_batched_prefill_tracks_token_by_token --skip
  inspect_matches_go`. `--skip gemma_prefill` matches nothing: the file is
  `gemma_prefill.rs`, but its test name does not contain the suite name. Run
  the full tier once before the wiring commit lands and again afterwards. Both
  slow suites are unoptimised debug builds, so `--release` is worth timing
  before accepting 40 minutes as the cost.
- One commit per mechanism. Each gate ties three sources: weights from
  `tiny.mcf`, input from `tiny.json`, expected output from `tiny.json`.
  Report `max|diff|` and the tolerance per mechanism, and show that the
  tolerance is tighter than the known wrong-input error.
- Guidance that must survive a session goes into this file in the same commit.
  Chat-only review findings are treated as lost.
- No A2 (loop passes, per-visit caches, messages, gates), no prefill batching,
  no MTP, no CUDA work inside A1.

Forward progress as of 2026-12-01, so a fresh session can pick up:

- Generic ops, unit tested, live in `mantle-ops`: `norm::rms0`,
  `clip::{l2_clip_headwise, scaled_l2_clip_headwise}`,
  `position::{log_scale_positions, relative_position_bias}`,
  `conv::{short_conv_static, short_conv_dynamic}` and
  `attention::{block_attention_residual_multi, block_attention_residual}`.
  `engine::inkling` no longer exists: the config is `mantle_model::HFConfig`,
  the inventory is on `inkling2_spec`, and `loader::open_container` validates
  the container and resolves the per-layer geometry. The gates read weights
  through the shared `ModelFile`; `F32Tensor` is gone, and the gate-side
  contraction reference is `common::DenseTensor`.
- Fixture helpers live in `engine/tests/common/mod.rs`: `tiny_reference`,
  `tiny_pass`, `mechanism`/`mechanism_query` lookup, `step_input` and
  `attention_input` (which encodes the layer 0 rule). A gate must use them
  rather than re-deriving the JSON layout.
- The fixture passed one perturbation round (2026-12-01): norm weights, clip
  scales and block-residual queries are no longer the initialiser's constants.
  The gates now assert a dropped norm weight and a swapped q/k/v query, not
  just catch a wrong input.
- Gated against the perturbed 24-token pass-1 captures, all at a 1e-5
  tolerance unless noted:
  - sink, layer 0: 1.0e-7; raw input 3.8e-2, dropped norm weight 4.1e-2.
  - value norm, layers 0, 3, 5, 11: 3.6e-7 to 4.8e-7; the L2 sum form is 1.9
    to 2.3 off and the wrong convolution source 4.0 to 5.3.
  - key clip, layers 0, 3, 5, 11: exact, since no head reaches 22.627; the
    wrong convolution source is 0.25 to 0.42.
  - sliding query clip, layers 0 and 3: 8.9e-8 and 1.2e-7; raw input 5.8e-2
    and 0.155, dropped norm weight 5.2e-2 and 6.4e-2; normalising
    `steps[3].input` instead of the captured `attention_input` is 0.447 off.
  - full-layer query clip and log scale, layers 5 and 11: 1.5e-7 and 1.2e-7,
    with both stages compared separately; raw input 0.30 and 0.35, swapped
    query 9.7e-2 and 7.6e-2, dropped norm weight 6.0e-2 and 6.3e-2. The
    captures show the log scale leaving the identity above position 7.
  - relative-state clip, layers 0 and 3 (sliding): 7.5e-8 and 8.9e-8; layers
    5 and 11 (full, with the log scale): 1.2e-7 and 8.9e-8; raw input 5.2e-2
    to 0.30, dropped norm weight 3.9e-2 to 7.1e-2.
  - relative bias, layers 0 and 3 (sliding, extent 8): 4.7e-9 and 5.6e-9;
    layers 5 and 11 (full, extent 16): 5.6e-9 and 7.5e-9 at a 1e-7 tolerance.
    Dropping the mask is 1.9e-2 to 2.3e-2 off; the raw input is 2.5e-3 to
    1.7e-2 off.
  - static short convolutions, layers 0 and 3 (sliding k and v): 3.0e-8 to
    6.0e-8. The raw attention input is 2.3e-2 to 8.9e-2, the dropped norm
    weight 2.2e-2 to 2.5e-2, and reversing each stored kernel 1.0e-2 to 2.0e-2
    off.
  - dynamic short convolutions, layers 5 and 11 (full k and v): 3.0e-8 to
    6.0e-8. The raw attention input is 9.9e-2 to 1.3e-1, the swapped query
    2.8e-2 to 5.0e-2, and the dropped norm weight 1.7e-2 to 2.2e-2 off.
  - softcapped MoE through the production block and loader
    (`forward::tests::moe_block_matches_the_tiny_oracle`), layers 0, 3, 5 and
    11: router logits 6.0e-8 to 1.2e-7, selection weights 4.8e-7, and the
    post-MLP convolution 3.3e-9 to 4.2e-9. The raw MLP input is 4.2e-3 to
    8.4e-3 off; the contiguous-halves reading of `w13` is 1.2e-2 to 1.5e-2
    off; the fast sigmoid moves the routing weights by 1.2e-6 to 2.9e-6. These
    replace the earlier numbers, which measured a reference copy in `ops::moe`.
  - final input attention, output norm, head and logit softcap: the block
    residual is 2.4e-7 and the logits 1.5e-7 at a 1e-6 tolerance. Using the
    boundary layers' outputs instead of their inputs is 0.50 off, the partial
    state alone is 0.60, a dropped final norm weight 5.7e-2, and a dropped
    softcap 4.8e-5.
- The single-pass driver is gated end to end. The tiny prompt runs through
  `loader::load_model` and `inkling::InklingModel`, and every layer's input and
  output is compared with the oracle: the largest layer deviation is 7.2e-7
  (layer 0 input), the logits 1.5e-7, and the greedy argmax matches. Zeroing
  layer 0's attention norm weight moves the logits by 0.27, well above the
  1e-5 gate. `tiny.json` still has no greedy token sequence, so the equality is
  the last-token argmax, not a generated run.
- The cached attention step is `ops::cached_attention`: one query against a
  key/value cache, a mask mode (causal or causal windowed), an optional
  per-head sink logit and an optional per-distance bias table. The audio and
  vision towers will add their mask modes when they move onto it. A windowed
  mask now walks the window and only the window, so the score row it needs is
  `window` long rather than `position + 1`, and `ops::cached_attention_heads`
  runs one head range so the driver can give each worker its own rows. The dot
  reduces through `ops::dot`, the AVX2 lane order every other attention kernel
  uses; the tiny fixture's three-pass logits moved from 1.788e-7 to 1.341e-7
  against the capture, and the pass-1 figure is unchanged at 1.490e-7.
- The driver's execution plan holds state only. Every per-token buffer (q/k/v
  and their norms, scores, the attention output, the block stack and its
  outputs, the MoE scratch and the quantisation scratch) is sized at
  construction. Tiny token time is 57.7 us/token against 69.7 before the
  plan-owned buffers and the shared op.
- Inkling accepts only an f32 attention cache; `Runner::load` refuses any
  other `--cache-type` with an error naming the architecture and the type.
- The block-state stack is per position: each token's layer inputs build a
  fresh stack, and only the attention caches and the four convolution states
  per (layer, visit) persist. A driver that carries the stack across tokens
  would mix positions.
- Layer 0 has an FFN query but no attention query. `BlockResidualQueries.attn`
  is `Option` for exactly that reason; dropping the whole block residual for
  layer 0 loses `mlp_queries.0` and moves every later layer.
- The attention sink is one extra softmax logit per head with a zero value. It
  must stay in the denominator: dropping the column entirely is not the same
  as giving it no value.
- The sliding key drop is `distance >= window`. The relative bias's zero
  outside the extent is not a key mask: on full layers those keys still
  attend with zero bias.
- The dynamic k/v convolution projects its per-token taps from the normed k/v
  input, not from the attention q input.
- The attention output gate is the exact sigmoid of the gate projection; the
  reference is torch's.
- The driver uses an f32 attention cache. The f16 and q8 cache types are not
  wired for Inkling; `--cache-type` is ignored by the driver for now.
- `trace` remains a dense-decoder feature; `Runner` exposes `dense_mut` and
  the Inkling driver does not implement per-token traces.

- Benchmarks for the shared routed block: `ops/benches/routing.rs` measures
  the router selection at 128 experts and top 8 (1.77 us/token exact, 2.45 us
  fast on this laptop); `forward::tests::bench_moe_block` measures the whole
  block at 32 experts, top 8, hidden 512, width 256 (4.57 ms/token in release,
  dense f32). Run the latter with `cargo test --release -p mantle-engine
  --lib bench_moe_block -- --ignored --nocapture`.
- Next: send the `Layer` and `Instance` field list for review, extend them,
  write the forward driver and run the pass-1 layer diff. The post-attention and post-MLP convolutions share
  the gated static primitive and wait for inputs the layer diff will supply.
- Decided 2026-12-01 (ADR-016): Inkling loads through the shared path, and only
  the forward driver is Inkling-specific. There is no separate model, loader,
  matvec or MoE.

### Accepted Layer/Instance wiring (step 4 review, 2026-12-01)

Single pass only. Loop controllers, cross-pass queries and pass counts are A2 and
get no runtime fields until the code that reads them exists.

- Per layer: `block_residual: Option<BlockResidualQueries { attn: LoadedVec,
  attn_rows: usize, ffn: LoadedVec }>`, `relative_bias`, `attn_sink`,
  `q_l2_clip`, `key_input_norm`, `value_input_norm`, `key_conv`, `value_conv`,
  `post_attn_conv`, `post_ffn_conv` and `head_count`.
- `ffn_up`/`ffn_gate`/`ffn_down` become `Option<Weight>`. The loader rejects a
  layer with neither a dense FFN nor a MoE block, so the forward has no
  "neither" branch. Both are allowed only where a spec declares both.
- `Instance.embedding_norm` and `Instance.attention_residual_output_query`.
- `ModelConfig.block_residual_layers` (the old block size).
- `RelativeBias.extent` is filled from `LayerLoadConfig.rel_bias_extent`; the
  inventory reads the same resolved geometry, so the forward and the shape
  checks cannot disagree.
- Depthwise convolution needs a stateful step form in `ops::conv` for both
  orientations, sharing the causal-window code with the sequence forms.
  `forward::depthwise_conv` stays separate: it is Mamba's bias-and-no-residual
  form, not Inkling's `(conv + x) / scale`.
- Per-visit KV caches, conv state, the block-state stack and per-query scratch
  are owned by the execution plan, keyed by `(layer, visit)` from the start
  (one visit now). The driver implements the `generate.rs` runner trait, so
  reset and prefill go through it and `generate`, the benchmark and the app
  call one `Runner` type. Prefix reuse and truncation arrive with A2. Inkling
  layers build an empty `AttnCache::new(cache_type, 0, 0)`.

### A2 progress (2026-12-01)

- The tiny checkpoint advertises `loop_num_passes = 3`, the published
  architecture's maximum; each oracle pass still builds its own config with
  the pass count it runs. The tensors are unchanged, the container is repacked
  and the pass-1 inventory, weight and layer-diff gates still match.
  `gen_tiny.py` now saves the checkpoint from the maximum-pass config.
- The runtime pass count is explicit: `InklingModel::new(instance, passes)`
  validates `1 <= passes <= config.loop_num_passes` from the loaded config.
- Reference shapes for the loop work: each loop layer has four message gates
  (q, k, v, mlp). A gate runs an unweighted RMS over both inputs with the
  config epsilon, concatenates them, projects to `loop_gate_rank`, then
  `forget = tanh(forget_proj(rank))` and `message_gate = tanh(message_proj
  (rank))`, and returns `(1 - forget) * hidden + message_gate * message`.
  The message residual is four queries per loop layer
  (`middle_cycle_cross_pass_queries`, shape `[loop_layers, 4, hidden]`) over
  the previous pass's block states plus its last hidden, with the same
  unweighted RMS and `1/sqrt(hidden)` scaling.
- With messages, the sliding layer gates the attention input for q, k and v
  separately before `attn_norm`; the full layer gates its three block-residual
  outputs before the q/k/v input norms; the MLP gates its block-residual
  output before `mlp_norm`.
- Checkpoint shapes for the loop work: each loop layer's four controllers
  have `down_weight [rank, 2*hidden]`, `forget_weight [hidden, rank]` and
  `gain_weight [hidden, rank]`. The message queries are two tensors,
  `middle_cycle_cross_pass_queries` and `middle_cycle_cross_pass_kv_queries`,
  each `[2 * loop_layers, hidden]`; the reference holds one
  `[loop_layers, 4, hidden]` parameter, so the loader must assemble the four
  queries from the two tensors and the pass-2 message captures must pin the
  order.
- The loop schedule: pre-loop layers once; the first loop pass with no
  messages; each later pass restarts from the pre-loop hidden and block stack
  and takes messages from the previous pass (`block_states` after
  `num_pre_loop_blocks + 1` plus the previous last hidden); post-loop layers
  once with the last pass's stack; then the final input. Each pass uses its
  own cache and conv state per loop layer.

### A2 gated (2026-12-01)

- The loop driver matches the oracle at 2 and 3 passes: every executed step's
  input and output is within 7.2e-7 (layer 0 input; later steps are 3e-8 to
  6e-8) and the logits within 1.8e-7 at a 1e-5 tolerance, or 1.341e-7 for three
  passes with the vectorised attention dot (ADR-019). Zeroing one message
  gate's forget projection moves the two-pass logits by 2.2e-4, so the gate
  discriminates.
- The checkpoint's two message-query tensors split the reference's four
  queries as (query, mlp) and (key, value); the pass-2 and pass-3 step diffs
  pin that order.
- The block-state stack is per position. A later pass restarts from the
  pre-loop hidden and stack; its messages come from the rows appended after
  the first one (`pre_count + 1`) plus the previous pass's last hidden.
- On a sliding loop layer the three attention inputs are gated separately and
  each is normalised by `attn_norm`; the single-pass shortcut that copies the
  q norm to k and v is wrong once messages are present.
- The attention caches and four convolution states are per (layer, visit); a
  pass never reads another pass's cache.
- `--loops` defaults to the checkpoint's `loop_num_passes` and is validated
  against it before the plan allocates the per-visit state.

### A3 batched prefill (2026-12-01)

- The Inkling prefill runs the prompt in 64-token chunks, layer-major, and is
  bit-identical to the token-by-token path at 1, 2 and 3 passes, including a
  5-token chunk size that exercises the cache across chunk boundaries. The
  token after a prefill also matches. The block stack is per chunk; every
  chunk runs all loop passes before the next, so the previous pass's messages
  are available for its positions. Each pass's cache is per visit, so there is
  no last-loop analogue to special-case.
- Tiny timing, 24-token prompt, release, best of five: 1 pass 54.5 us/token
  against 60.1 token-by-token; 3 passes 172.0 against 178.0. The gain is from
  keeping the plan's buffers and skipping the per-layer re-entry; the
  projections and attention are still per position and are the next
  optimisation.
- The chunk's dense projections are batched with `prefill::project_rows` when
  the work exceeds 2^18 multiply-adds, and the attention uses
  `ops::cached_attention_multi` once per layer; below the threshold one
  matvec per row is faster and keeps the tiny prefill bit-exact. Tiny timing
  after batching: 1 pass 52.1 against 59.6 us/token, 3 passes 166.0 against
  176.1. The tiny fixture takes the matvec branch, so the GEMM branch is only
  exercised at published sizes.
- The batched layer's block residual must slice the stack rows at the
  position (`stack[row][position * hidden..]`); passing whole sequence rows to
  `fill_flat` reads position 0 for every position and moves layer 1 by
  1.7e-1.
- A prefill layer row must set the plan's `input` as well as `x`: the block
  residual reads `input` as its partial state. Setting only `x` leaves the
  previous token's input in place and moves the logits by 0.48.

- The Cargo workspace excludes `cuda` (`exclude = ["cuda"]`), so the workspace
  test, clippy and parity gates never compile the device model. A shared
  `Layer` change can break it invisibly: making the dense FFN weights
  `Option<Weight>` did. The CUDA owner compiles `cuda/` and runs its
  `--features full-parity` device tests; do not assume a green workspace tier
  covers the device path.

## Open decisions

1. Settled 2026-12-02: B2 native for the faithful container, B4 under the
   trained-precision rules for the 3060. B1 is retired and B3 rejected. Open
   within B4: how far below trained precision each expert layer may go, which
   only a measured search can answer.
2. Whether a GGUF-derived dtype belongs in MCF (B3), or MCF stays independent of
   llama.cpp formats and the GPU route is B4 instead.
3. Whether the HF checkpoint (19.5 GB, `thinkingmachines/Inkling-2-Mini`) is
   downloaded for B1/B2, or the GGUF is the only input (B3/B4).
