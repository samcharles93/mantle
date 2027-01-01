# Agnes-MoE (`agnes_moe`) fixtures

Two parity tiers for `Agnes-AI/Agnes-3.1-Flash` (`model_type: "agnes_moe"`):

- `tiny.json` + `tiny-model/tiny.mcf`: a random 4-layer `AgnesMoeConfig` run in
  float32 on a 24-token prompt by `gen_tiny.py`, importing the checkpoint's own
  `configuration_agnes_moe.py` and `modeling_agnes_moe.py` from
  `/work/models/hf_repos/Agnes-3.1-Flash`.
- `Agnes-3.1-Flash.real_greedy.json` (generated outside git in `$MANTLE_MCF_DIR`,
  default `/work/models/mcf`): layer-major float32 reference captures from the
  published 48-layer checkpoint (`real_parity.py`).

## The tiny model

Layers `["agnes_delta_attention", "agnes_delta_attention",
"agnes_delta_attention", "agnes_global_attention"]`, hidden 64, four
hyper-connection streams (rank 16), 2 query and 1 KV head of `head_dim = 32`
with `partial_rotary_factor = 0.25` (`rotary_dim = 8`), QSA indexer with 8
heads of `indexer_head_dim = 16` (`< head_dim`, mirroring Agnes-3.1-Flash's
128 < 256 geometry), budget 8 in blocks of 4, DeltaNet with 2 key and 4 value
heads of 16 and sigmoid output gate, 8 experts top-2 of width 16 plus a
sigmoid-gated shared expert of width 24, PLE on layer index 1 (`ple_layer_ids:
[2]`, 2-gram and 3-gram heads, 4 shards), an `mtp.*` prediction block with
`layer_types: ["agnes_global_attention"]`, and a one-block `agnes_moe_vision`
tower fixing the naming prefix. Vocab 64, EOS 1 at position 9, untied head.

### Perturbation

26 tensors left flat by the reference initialiser — `(1 + w)` RMSNorm weights,
gated DeltaNet norms, `dt_bias`, and PLE `conv1d` — are perturbed from a
dedicated seed (`PERTURB_SEED = 20270102`, `std = 0.1`, `0.3` for `conv1d`) so
a dropped norm offset or missing conv cannot pass silently.

### Reference self-checks

`gen_tiny.py` refuses to write unless all three hold:

- Reloading `tiny-model/` through `AgnesMoeForConditionalGeneration.from_pretrained`
  reproduces the captured logits exactly (`0.0`).
- Cached token-by-token decode matches the full forward (`5.960e-8`).
- Unbounded indexer budget matches identically through `dense_positions` (11)
  and diverges afterwards (`2.571e-2`), with indexer selection margin `7.336e-1`.

## Expected gate numbers

Default tier (`cargo test -p mantle-engine --test agnes_moe_parity -- --nocapture`,
tolerance `1e-5`):

- `embedding_streams`: `9.313e-10`
- worst layer across layers 0..3 (all 24 positions): `1.490e-8`
- QSA sparse indexer selections (positions 11..23): `13/13` exact set match
- final logits (all 24 positions): `5.960e-8`
- discrimination (stripping `+1` from `head_input.norm`): `2.696e-1`

Layer-major driver proof (`real_parity.py --tiny`):

- max layer diff: `9.313e-10`, max logits diff: `7.451e-9` (tol `1e-6`).

## What the fixture cannot see

- Long-context QSA selection at the published budget (2,048 tokens, 512 blocks).
- The published checkpoint's 48-layer weight-shared recurrent block (layers
  16–27 share weights on disk; runtime executes them as 48 standard layers).
- Multimodal vision splicing and M-RoPE spatial sections (text-only positions
  reduce interleaved M-RoPE to plain partial RoPE).
- Prediction-block (`mtp.*`) forward arithmetic (only naming, inventory, shapes,
  and loader path are gated here).
- BF16 weight rounding of the published checkpoint.

## Regenerating

```sh
/work/models/ref-venv-qwen35/bin/python oracle/agnes_moe/gen_tiny.py
cargo run -p mantle-app -- pack --input oracle/agnes_moe/tiny-model --output oracle/agnes_moe/tiny-model/tiny.mcf --dedup
cargo test -p mantle-engine --test agnes_moe_parity -- --nocapture
```
