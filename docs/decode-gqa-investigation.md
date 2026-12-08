# Decode GQA investigation

On an RTX 3050 Laptop (sm_86), the Granite 4.2 3B f16 KV decode scan issued two sets of global loads for each five-head GQA group. Hardware counters show that, for the measured 16k scan, almost all of the second set hit L1. The baseline already read about one unique KV pass from DRAM. The wider-warp experiment is retained: one warp now takes a whole GQA group of 3 to 8 heads at head dimension 64, 128 or 256. It changes split boundaries and therefore greedy output on some prompts, and is accepted on a measured error bound rather than bit-identity (see [Retained change](#retained-change)). The bit-identical alternatives were slower or no faster.

The measurements used Mantle baseline commit `db1f3f1` and the experimental commits listed below, CUDA 13.2, and llama-bench build 13016 (`fac2b1567`). Mantle used `granite-4.2-3b.nq4-32.mcf`, and llama-bench used `granite-4.2-3b-Q4_K_S.gguf`. These quantisations and prompt contents differ, so llama-bench is a yardstick, not a same-bits comparison. Mantle's synthetic prompt repeats ` hello`; at depth zero it has one token. Each unprofiled sample generated 64 tokens with f16 KV and full GPU offload. Raw measurements and counter output are in `scratchpad/decode-gqa-evidence.json`.

## Where the duplicate loads went

Nsight Compute captured the first matching baseline decode scan at position 16,384, for 8 KV heads of dimension 64. K and V have 16,385 rows each, so a unique f16 KV pass is `16,385 * 8 * 64 * 2 * 2 = 33,556,480` bytes. The counters reported:

- DRAM reads: 33,684,224 bytes, and 33,677,568 on a second run, about 0.4% above that KV-only minimum.
- L1 global-load sectors: 1,056,932 hits and 1,051,356 misses in the first run. This includes other global loads, so the hit ratio isn't an exact count of duplicate KV loads.
- L2 read sectors: 2,396 hits and 1,048,960 misses in the first run.

The baseline assigns the first four query heads and the fifth to separate warps in the same block. Both issue KV loads, but the observed L1 hits are consistent with the second warp recovering those loads from cache. The wide five-head warp read 33,682,560 bytes from DRAM under the same counter capture. This is one kernel, one layer, one GPU and one context, not a guarantee for other shapes or hardware. Nsight Compute replays the kernel to collect metrics, so the counters aren't an end-to-end timing measurement.

## Running Nsight Compute

Unprivileged `ncu` returned `ERR_NVGPUCTRPERM` on this host. The following ran the profiler and the model process as root without changing the driver configuration. Use it only with a trusted binary and model. `sudo -n` fails rather than prompting if privilege isn't already available.

```sh
# BIN must be a trusted CUDA-enabled Mantle binary built at the chosen commit.
BIN=/absolute/path/to/mantle
MODEL=/work/models/mcf/granite-4.2-3b.nq4-32.mcf
prompt=$(python3 -c 'print(" hello" * 16384, end="")')
metrics='dram__bytes_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum'
sudo -n /usr/local/cuda-13.2/bin/ncu \
  --clock-control none \
  --kernel-name 'regex:attention_decode_split_kernel' \
  --launch-count 1 --metrics "$metrics" --csv \
  "$BIN" run -m "$MODEL" \
  --backend cuda --cache-type f16 --no-template --temp 0 \
  -n 1 -c 16512 --stats text -p "$prompt"
```

The prompt file contained `" hello" * 16384`; it was checked to tokenize to 16,384 tokens. `--kernel-name` excludes prefill kernels, and `--launch-count 1` selects the first matching decode launch. Use `--launch-skip` to inspect later matching launches, and check the printed kernel name, grid and block size before interpreting the result. `--clock-control none` leaves GPU clocks unmanaged. Separate unprofiled runs are needed for throughput comparisons. To find metric names supported by the current device, run `sudo -n /usr/local/cuda-13.2/bin/ncu --query-metrics --devices 0`.

For Qwen4, derive the layer's actual KV-head count, head dimension, cache type and effective window from the loaded model. For f16 K and V, the unique KV minimum is `positions * kv_heads * head_dim * 4` bytes per attention layer. For q8 K and V with one f32 scale per 32 elements, include both data and scales: `positions * kv_heads * head_dim * 2.25` bytes, when the row layout is unpadded. Include scale padding where applicable. Compare that minimum with DRAM bytes and L1/L2 sector hits; neither the minimum nor the L1 hit count alone proves which individual accesses hit. A first attention-kernel capture doesn't cover recurrent or other non-attention layers.

## Candidate results

The wider-warp candidate at `8ede799` allowed one warp to handle five heads and increased the split count. The following are unprofiled median tok/s, with three-run ranges in parentheses. Each Mantle sample was followed by a llama-bench sample; the llama figures combine the six adjacent controls.

- Depth 0: baseline 75.31 (74.02-76.13), candidate 75.32 (74.77-76.54), llama 69.24 (66.86-71.54).
- Depth 2,048: baseline 65.64 (64.57-67.21), candidate 67.59 (66.14-68.61), llama 64.45 (60.96-66.62).
- Depth 8,192: baseline 47.83 (47.26-50.59), candidate 53.87 (53.18-56.68), llama 54.37 (53.79-56.43).
- Depth 16,384: baseline 35.27 (35.11-37.73), candidate 43.00 (42.52-45.47), llama 45.78 (45.59-46.84).

GPU temperature and controls drifted during the sweep, so use the ranges rather than a single speedup claim. Separate profiled median attention times, baseline then candidate, were 0.785/1.264 ms at depth 0, 2.556/2.136 ms at 2k, 7.935/5.764 ms at 8k and 15.312/10.206 ms at 16k. Profiling disables graph replay and adds overhead. At 16k, approximately 1.345 GB of unique KV per token divided by these times implies 87.8/131.8 GB/s. This is a roofline calculation, not a measured DRAM rate; the attention row also includes writes and reduction.

On a fixed repeated-token input, the 16k logit maximum absolute difference was 0.03185, or 0.00208 relative to the largest baseline logit; changing the input token produced a 15.91 maximum difference. Greedy text differed at 2k and 16k. Preserving baseline split boundaries made the fixed-token logits bit-identical at 2k and 16k and preserved all 12 generated texts across the four depth sweeps, but the 16k median was 35.33 tok/s versus 35.41 for baseline.

A two-warp position split kept those fixed-token logits bit-identical but measured 34.84, 33.99 and 32.79 tok/s at 16k, against 38.01, 37.69 and 36.01 for its paired baseline. An earlier shared-tile prototype measured 21.30 tok/s median against 37.65 baseline in three paired runs. A larger shared-tile prototype measured 24.91 against 38.26 in one quiet pair; its subsequent pair was interrupted by competing load, so it wasn't a complete sweep.

The already-fitting Qwen3-0.6B GQA control for `8ede799` measured a 16k median of 73.13 tok/s versus 72.85 baseline, and a depth-zero median of 312.33 versus 310.80. These are three samples per side, not a claim about other shapes.

## Retained change

The retained launcher keeps the `8ede799` grouping for groups of 3 to 8 heads at one vector per lane, and drops its shared-tile path for groups above 8, whose prototypes were slower and which no measured model exercises. Larger groups, head dimension 512, other row widths and non-dividing head counts keep the capped grouping. For Granite this is the same warp count and split count as `8ede799`, so the logit bound above (0.03185 maximum absolute difference at 16k, 0.00208 relative) applies to it.

Re-measured on 2026-12-08 against `main` at `116b7a1`, interleaving the two binaries in three rounds with the same command as above. Median tok/s, range in parentheses:

| Starting depth | Baseline | Wide warps | Change |
| ---: | ---: | ---: | ---: |
| 0 | 75.99 (74.14-76.97) | 75.09 (73.55-76.15) | -1.2% |
| 2,048 | 65.90 (63.60-66.60) | 67.60 (65.89-68.55) | +2.6% |
| 8,192 | 48.85 (45.97-49.55) | 56.02 (52.35-56.51) | +14.7% |
| 16,384 | 34.52 (33.73-36.84) | 43.84 (42.42-45.40) | +27.0% |

The depth-zero loss repeated in every pair and matches the longer profiled attention time at depth 0 above; it is accepted for the gain at depth. Generated text matched at depths 0 and 8,192 and diverged at 2,048 and 16,384, where both arms emit repeated formatting and split on a near-tie between `*` and `#`. The GPU warmed from 66 to 86 C during the sweep.

## Correctness coverage

The retained tests cover f16 and q8 split decode for GQA groups 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 33 and 128, non-dividing head counts, dimensions 64 and 128, additional 256 and 512 shapes, windows, ring wrap, softcap and multiple chunks. The split-versus-unsplit comparison covers 324 f16 and 208 q8 cases. The largest f16 residual was `1.79e-7` with a `3.77e-2` wrong-position distance; the largest q8 residual was `1.64e-7` with a `1.88e-2` wrong-position distance.

Compute Sanitizer found 28 invalid global reads in the existing relative-bias path when a warp's last head group was partial. Inactive head slots could read beyond the relative-state allocation. Guarding those slots removed the errors: the scoped memcheck rerun reported zero. This fix doesn't change the decode split or KV layout.
