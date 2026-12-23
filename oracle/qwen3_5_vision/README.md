# Qwen3.5 vision and multimodal fixtures

These fixtures cover Qwen3.5's vision tower, image/video preprocessing, 3D
interleaved MRoPE, and cached multimodal decode in float32 CPU eager mode:

- `tiny.json` + `tiny-model/` + `test_50x34.png`: deterministic tiny model
  (`gen_tiny.py`) for the default test tier.
- `testdata/vision/qwen35_4b_100x70_feats.f32` +
  `testdata/vision/qwen35_4b_reference.json`: real `Qwen3.5-4B` checkpoint
  reference (`gen_real_4b.py`) on the existing synthetic fixture
  `testdata/vision/lfm3vl_test_100x70.png`.

Reference environment: `transformers 5.27.1`, `torch 2.15.0+cu132`,
`numpy 2.5.5` in `/work/models/ref-venv-qwen35`.

## Why pure-stdlib PNG I/O and `F.interpolate`

`/work/models/ref-venv-qwen35` omits Pillow and torchvision, so both scripts
decode/encode 8-bit RGB PNGs directly with `zlib`/`struct` and resize via
`torch.nn.functional.interpolate(..., mode="bicubic", align_corners=False,
antialias=True)` on CPU `uint8` tensors. That path matches
`testdata/vision/lfm3vl_resized_100x70.u8` (produced by torchvision's uint8
resize backend) byte for byte (max diff 0 across all 215,040 bytes). `gen_real_4b.py`
re-asserts that match at runtime.

## Tiny fixture (`oracle/qwen3_5_vision/`)

### Geometry

- Text config (`text_config`): 4 layers (`3x linear_attention + 1x full_attention`),
  `vocab_size=64`, `hidden_size=64`, `intermediate_size=96`,
  `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=32`,
  `linear_num_key_heads=2`, `linear_num_value_heads=4`,
  `linear_key_head_dim=16`, `linear_value_head_dim=16`,
  `linear_conv_kernel_dim=4`, `attn_output_gate=true`, `rms_norm_eps=1e-5`,
  `max_position_embeddings=128`, `tie_word_embeddings=true`,
  `rope_parameters={rope_type: "default", rope_theta: 250000.0,
  partial_rotary_factor: 0.25, mrope_interleaved: true, mrope_section: [2, 1, 1]}`.
- Vision config (`vision_config`): `model_type="qwen3_5"` (matching published
  checkpoints), `depth=2`, `hidden_size=64`, `intermediate_size=128`,
  `num_heads=4` (`head_dim=16`), `hidden_act="gelu_pytorch_tanh"`,
  `in_channels=3`, `patch_size=8`, `spatial_merge_size=2`,
  `temporal_patch_size=2`, `out_hidden_size=64`, `num_position_embeddings=16`
  (`4x4` learned grid). `rope_parameters` is intentionally omitted from
  `tiny-model/config.json` so `transformers` defaults to
  `{rope_theta: 10000.0, rope_type: "axial"}`.
- Special tokens: `vision_start_token_id=58`, `vision_end_token_id=59`,
  `image_token_id=60`, `video_token_id=61`, `eos_token_id=1`.
- Image: `test_50x34.png` (5,032 B; W=50, H=34 matching `lfm3vl_test_100x70.png`'s
  `WxH` filename convention). `smart_resize` maps `(H=34, W=50)` with
  `factor=16, min_pixels=1536, max_pixels=4096` to `(H=32, W=48)`, giving
  `image_grid_thw = [[1, 4, 6]]` (`24` patches -> `2x3 = 6` merged tokens).
  That exercises bicubic resizing, non-square bilinear interpolation from the
  `4x4` `pos_embed` table, and asymmetric 3D MRoPE (`H=2` vs `W=3`).
- Video: 4 distinct synthetic frames in memory, `orig_hw=[34, 18]`,
  `resized_hw=[32, 16]` (`video_preprocessor_config.json`:
  `shortest_edge=1024, longest_edge=4096`), `video_grid_thw = [[2, 4, 2]]`
  (`16` patches -> `4` merged tokens across two `[1, 4, 2]` temporal blocks).
  The prompt separates the two `modality_type == 2` blocks with `[59, 7, 58]`,
  matching `get_rope_index`'s temporal split.

### Perturbation and container files

`tiny-model/model.safetensors` (1,363,832 B) omits tied `lm_head.weight`.
`perturb_learned_constants` breaks every flat initialized tensor using a
separate RNG seed:

- 14 text RMSNorm weights (`+0.1 * N` on zero-centered norms, `*(1 + 0.1 * N)`
  on one-initialized DeltaNet output norms)
- 3 DeltaNet `dt_bias` tensors (`+1.0 * N`)
- 5 vision LayerNorm weights (`*(1 + 0.1 * N)`)
- 16 vision bias tensors (`patch_embed.proj.bias`, block/merger norm, QKV, proj,
  and MLP biases: `+0.1 * N`)
- 1 `visual.pos_embed.weight` (`+0.2 * N` so dropping it shows cleanly)

Reloading `tiny-model/config.json` and `tiny-model/model.safetensors` into a
fresh `Qwen3_5ForConditionalGeneration` reproduced every capture exactly:
`vis=0.000e+00`, `prefill=0.000e+00`, `decode=0.000e+00`.
`tiny.json` (180,157 B) encodes float32 values using Dragon4 shortest f32
round-trip decimals and verifies bit-exact `uint32` round-trip before writing.

### Measured Python discrimination numbers (tiny)

| Check | Max abs diff |
| --- | --- |
| Reload (`config.json` + `model.safetensors`) | `0.000e+00` (vis, prefill, decode) |
| Auto vs explicit `position_ids` (prefill & decode step 0) | `0.000e+00` |
| Video per-block independence (`[[2,4,2]]` vs 2x `[[1,4,2]]`) | `1.341e-07` |
| Video block 0 vs block 1 separation | `1.242e-01` |
| 1D positions instead of 3D MRoPE (prefill / decode) | `2.455e-02` / `2.733e-02` |
| Swapped H and W in 3D MRoPE (prefill) | `3.445e-04` |
| Zeroed `visual.pos_embed.weight` | `9.971e-02` |
| Zeroed `visual.patch_embed.proj.bias` | `4.699e-02` |
| Zeroed `visual.merger.norm.bias` | `1.750e-02` |
| `align_corners=False` instead of `True` in `pos_embed` | `1.060e-02` |
| Zeroed `visual.blocks.0.norm1.bias` | `1.483e-03` |
| `merger` `gelu_pytorch_tanh` instead of exact `gelu` | `2.384e-05` |
| Vision `rope_theta=1e6` instead of default `1e4` | `8.009e-06` |
| `blocks.0` exact `gelu` instead of `gelu_pytorch_tanh` | `5.662e-07` |

Multimodal prompt (`len=13`, `rope_delta=-3`) decodes `greedy_ids = [6, 6, 6, 6]`.
Plain 1D positions do not flip argmax on the tiny random weights, but move the
logits by `2.455e-02` prefill and `2.733e-02` decode.

## Real checkpoint reference (`Qwen3.5-4B`)

Generated from `/work/models/hf_repos/Qwen3.5-4B` in float32 CPU eager mode
(peak RSS `20676.4 MiB`) on `testdata/vision/lfm3vl_test_100x70.png` (W=100,
H=70):

- Resized: `(H=224, W=320)` (`byte-exact` match with `lfm3vl_resized_100x70.u8`)
- `grid_thw`: `[[1, 14, 20]]` (note `[T, H, W]` order: 14 patch rows, 20 patch
  cols -> `7x10 = 70` merged image tokens)
- `testdata/vision/qwen35_4b_100x70_feats.f32`: 716,800 B, little-endian f32
  `[70, 2560]`, all finite (`min=-1.3295`, `max=6.8185`, `mean=0.0033`,
  `std=0.1517`)
- `testdata/vision/qwen35_4b_reference.json`: 10,698 B, `89` prompt tokens,
  `rope_delta=-60`
- Greedy 8 tokens: `[1919, 2099, 4275, 264, 31883, 11, 36004, 46026]`
  (`"This image features a vibrant, diagonal rainbow"`)
- Prefill top-1: token `1919`, logit `20.5972`, top1-top2 margin `2.8953`
- Step margins: `[2.8953, 4.1239, 0.7142, 7.6242, 0.7116, 4.5775, 0.7272, 1.2331]`
- 1D-vs-3D MRoPE control: `mrope_1d_top_diff = 0.4501`,
  `mrope_1d_all_max_diff = 1.4259`, `mrope_swap_hw_max_diff = 0.7588` (both 1D
  and 3D pick top-1 `1919`, while 1D shifts logits by `0.4501` on `top_ids` and
  reorders ranks 6-9)

## What these fixtures cannot see

- Vision `head_dim=72` (e.g. SigLIP/Gemma towers): tiny uses `head_dim=16` and
  Qwen3.5-4B uses `head_dim=64`.
- `blocks.0` exact vs tanh GELU: in tiny, the difference is `5.662e-07`, just
  under a `1e-6` gate. Test exact `gelu_tanh_exact` separately in unit tests.
- Non-default vision `rope_parameters` (`rope_theta != 10000.0` or non-axial).
- bfloat16 and quantized weight paths: both fixtures are float32.
- Multi-image batches or images requiring downscaling from `longest_edge`.
- Real video files decoded from containers (the tiny video case synthesizes
  4 frames directly in memory).
- Tiny random greedy token flips under 1D vs 3D MRoPE (check logits, not just
  token IDs).

## Regenerate

```sh
/work/models/ref-venv-qwen35/bin/python -I oracle/qwen3_5_vision/gen_tiny.py
/work/models/ref-venv-qwen35/bin/python -I oracle/qwen3_5_vision/gen_real_4b.py
```
