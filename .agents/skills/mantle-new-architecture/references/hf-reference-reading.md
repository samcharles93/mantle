# Mining the reference

Mantle has to reproduce the checkpoint's arithmetic bit for bit within f32, so the
first job is to extract three things from transformers, in this order, and write
them down before touching Rust.

## 1. The config class: defaults that are code

`transformers/models/<arch>/configuration_<arch>.py`. The class body is the
authority on what a *missing* key means, and checkpoints do omit keys.

For LFM2-MoE:

```python
model_type = "lfm2_moe"
default_theta = 1000000.0
num_dense_layers: int = 2
num_experts_per_tok: int = 4
num_experts: int = 32
use_expert_bias: bool = True
routed_scaling_factor: float = 1.0
norm_topk_prob: bool = True
```

`use_expert_bias` and `norm_topk_prob` default to **true**. A serde `bool` without a
`default = "..."` function defaults to `false`, which silently disables routing
behaviour for any checkpoint that omits the key. Read every `bool` and every
float in the class body and decide the Rust default from it, not from the one
checkpoint in front of you.

Also read `default_theta` and the rope plumbing: when `config.json` has no
`rope_theta`, HF falls back to the class constant, and the value it lands on is not
always `10000`.

## 2. The model file: the arithmetic

`transformers/models/<arch>/modeling_<arch>.py`. When `modular_<arch>.py` exists, it
is the hand-written source and the modeling file is generated from it; when they
disagree, modular wins.

Answer these, in writing, before coding:

| question | where to look | LFM2-MoE answer |
| --- | --- | --- |
| norm kind and epsilon | `<Arch>RMSNorm(...)`, decoder `__init__` | RMSNorm, `config.norm_eps` |
| rope source and partial factor | `RotaryEmbedding`, `apply_rotary_pos_emb` | `rope_parameters.rope_theta`, full rotary |
| attention scale and softcap | `Attention.__init__/forward` | `1/sqrt(head_dim)`, no softcap |
| q/k norm | `<Arch>Attention` | per-head `q_layernorm`/`k_layernorm` |
| router score | `route_tokens_to_experts` | `router_logits.sigmoid()` (exact torch sigmoid) |
| bias role | same | `topk(scores + bias)`, weights gathered from `scores` |
| normalisation | same | `weights / (weights.sum(-1, keepdim=True) + 1e-6)` |
| scale order | same | `* routed_scaling_factor` after normalisation |
| expert layout on disk | module parameters + conversion mapping | one `w1/w3/w2` per expert |
| expert activation | `Experts.forward` | `silu(gate) * up`, then down |
| dense vs routed | `DecoderLayer.__init__` | `layer_idx < num_dense_layers` is dense |
| shared experts | `SparseMoeBlock` | none |
| head | `<Arch>ForCausalLM` | tied embeddings, no multiplier |

Three of those routinely differ from the Go-derived architectures Mantle was built
from, and each is worth its own test:

- **The sigmoid.** `RouterScoreKind::ExactSigmoid` for anything whose reference is
  `torch.sigmoid`. `FastSigmoid` is the Go polynomial with a clamp at `|x| > 10`.
- **The denominator epsilon.** HF divides by `sum + 1e-6`; the Go references divide
  by the sum. `ArchSpec::moe_router_norm_eps` exists for exactly this.
- **The bias.** It changes the ranking and nothing else: the weights come from the
  unbiased scores. A block that adds the bias into the weight is wrong in a way that
  still looks plausible.

## 3. `conversion_mapping.py`: the on-disk names

`transformers/conversion_mapping.py` has a dict keyed by `model_type`. Each entry
maps *checkpoint* names to *in-memory* names. The spec follows the checkpoint,
because that is what `mantle pack` reads.

```python
"lfm2_moe": [
    WeightConverter(
        source_patterns=["feed_forward.experts.*.w1.weight",
                         "feed_forward.experts.*.w3.weight"],
        target_patterns="feed_forward.experts.gate_up_proj",
        operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
    ),
    WeightConverter(source_patterns="feed_forward.experts.*.w2.weight",
                    target_patterns="feed_forward.experts.down_proj",
                    operations=[MergeModulelist(dim=0)]),
],
```

So the model class holds a stacked `gate_up_proj` where the first half is the gate
(`w1`) and the second half is the up projection (`w3`), plus a stacked `down_proj`
(`w2`). The checkpoint holds them per expert. Mantle's spec names the checkpoint
form; `MoEExpertLayout::Separate` describes exactly that.

Read the operations, not just the names: `Concatenate(dim=1)` on the gate/up pair is
the difference between "gate first" and "interleaved gate/up rows per unit". Getting
it backwards is a forward pass that runs and produces garbage.

## The technique that answers both 2 and 3 at once

You do not have to read the model file to find the on-disk naming. Build the
smallest model the installed transformers can construct, save it, and read the
safetensors header:

```python
model = ArchForCausalLM(ArchConfig(vocab_size=64, hidden_size=64, num_hidden_layers=2, ...))
model.save_pretrained("/tmp/probe", safe_serialization=True)
# then read the JSON header out of model.safetensors
```

`save_pretrained` writes the checkpoint naming, so the header is the naming table,
and the model in memory is the arithmetic. `oracle/<arch>/gen_tiny.py` and
`assets/tiny_fixture_template.py` are built on this: the same file gives you the
fixture *and* the naming proof.

## Where the sources are

- `/work/models/ref-venv/bin/python`: transformers 5.22.2, torch 2.15.0+cpu. Runs.
- `/work/cache/sam/uv-home/environments-v2/hf-jobs-sft-09948cf2a5a99902/lib/python3.11/site-packages/transformers`:
  transformers 5.5.0. Its `bin/python` symlinks a different interpreter than its
  site-packages, so `import torch` fails; read the sources, run the code in
  `ref-venv`.
- Other `environments-v2/*` entries are other versions. When a checkpoint says
  `transformers_version: 5.9.0`, the nearest runnable version is fine for the
  arithmetic as long as the differences are checked (grep the two files for the
  function you care about).

## What to do when the reference and the checkpoint disagree

The checkpoint is the ground truth for naming and values; the HF model file is the
ground truth for arithmetic; the HF config class is the ground truth for defaults. If
a value in `config.json` contradicts a default, the config wins. If the tensor names
in the file contradict the conversion mapping, the file wins, and that is a
transformers bug worth noting in the arch's spec comment.
