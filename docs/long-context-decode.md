# Long-context decode on helix

Measured on 2026-12-08 at Mantle commit `991809ae40a0981736a3ce85050632a52df5f38e`, in `/work/worktrees/conversation-perf`. The CPU is an i5-12500H and the GPU is an RTX 3050 Laptop (sm_86, 4 GiB). The Mantle CUDA binary's SHA-256 is `2990d6ae86f70b7cc41da771ec698ef45246fd074df048f7ff4b109e277bc7c3`. The comparison uses `/work/ai/llama.cpp/build/bin/llama-bench`, build 13016, commit `fac2b1567`, SHA-256 `fd77dbae73f75398cb461929f57103f55bc11f2a8b49e71f8e9422978949b647`.

Mantle used `granite-4.2-3b.nq4-32.mcf`; llama-bench used `granite-4.2-3b-Q4_K_S.gguf`. These are different quantisations, so the comparison isn't same-bits. Mantle doesn't run the GGUF directly. Mantle's prompt repeats ` hello` once per input token; llama-bench generates its own depth-filling tokens. Both generated exactly 64 timed tokens at each depth, with f16 KV and full GPU offload. At depth zero, Mantle used a one-token prompt and llama-bench used `-d 0`.

Each row is the median and range of three runs. Mantle and llama-bench alternated in each round. Load was 0.98 at the start and 1.55 at the end; the GPU warmed from 45 to 71 C. Each run includes a separate process and model load, which are outside the reported token rate.

| Starting depth | Mantle, tok/s | llama-bench, tok/s |
| ---: | ---: | ---: |
| 0 | 76.96 (76.91-77.29) | 71.29 (71.13-71.97) |
| 2,048 | 67.27 (67.16-67.61) | 66.81 (66.60-67.20) |
| 8,192 | 51.02 (50.89-51.30) | 56.78 (56.68-56.94) |
| 16,384 | 38.58 (38.47-38.82) | 47.28 (47.19-47.34) |

The profile is a separate set of three interleaved runs. `--profile` records CUDA events and disables graph replay, so the profiled step times shouldn't be substituted for the unprofiled rates above. The attention row includes KV writes. Other step time is decode wall time less that row, including the untimed gap.

| Starting depth | Attention ms/token | Other step ms/token |
| ---: | ---: | ---: |
| 0 | 0.731 (0.730-0.748) | 13.529 (13.474-13.554) |
| 2,048 | 2.381 (2.322-2.401) | 13.370 (13.236-13.378) |
| 8,192 | 7.044 (6.936-7.068) | 13.351 (13.333-13.366) |
| 16,384 | 13.266 (13.131-13.314) | 13.362 (13.350-13.405) |

Attention accounts for the depth-dependent slowdown. It adds 12.54 ms/token between the first and last rows, while the remainder stays near 13.4 ms/token. At 16k, the median profile attributes 49.7% of decode wall time to attention and reports 101.4 GB/s using the profiler's minimum byte count. That figure isn't a hardware-counter measurement and doesn't count rereads. For this Granite config, 40 layers, 8 KV heads, head dimension 64 and f16 K/V imply about 1.34 GB of unique KV data per 16k decode token.

The existing split decode kernel groups up to four query heads per warp. Granite has five query heads per KV head, so the fifth head uses a second warp for the same KV head (`cuda/src/attn.rs`, `cuda/kernels/softmax.cu`). This creates an opportunity for duplicate KV loads, but the actual DRAM traffic and its contribution to the slowdown haven't been measured.

## Next experiments

1. **Profile the f16 decode kernel at 16k.** Use `nsys` to separate the scan, reduction and KV-store launches, then use hardware counters if permitted to check rereads, occupancy and bandwidth. This is a small investigation with no numerical risk. The target is the measured 13.27 ms/token attention phase, not a predicted speedup.
2. **Test sharing KV reads across all five Granite query heads.** This is a candidate, not a demonstrated improvement. It could reduce repeated loads, but extra registers or lower occupancy could erase the gain. Compare at all four depths, including short-context regressions, and retain only a repeatable end-to-end gain. A zero-cost attention phase would be a theoretical ceiling of about 75 profiled tok/s at 16k, not an achievable forecast.
3. **Compare q8 and f16 KV at depth.** Measure both end-to-end and per phase, including the additional dequantisation work. Quantisation may reduce traffic but changes numerical results; no speed or quality gain is established here.

For any speed change, compare logits and generated tokens with the f16 baseline across depths and relevant GQA shapes, set and measure an error bound, and print a wrong-input residual beside the real residual to prove the check discriminates. Run `just check`, `just check-cuda`, and both CUDA clippy commands specified in `AGENTS.md` on the changed tree.

## Reproduce

The combined raw logs, exact sweep script, build log, environment readings and binary hashes are in `scratchpad/decode-depth-evidence.json`. The sweep generated its Mantle prompts as `" hello" * N`, with `N` equal to the depth except at zero, where `N = 1`. The core commands were:

```sh
target/release/mantle run -m /work/models/mcf/granite-4.2-3b.nq4-32.mcf \
  --backend cuda --cache-type f16 --no-template --temp 0 -n 64 -c 16512 \
  --stats json -p "$PROMPT"
# Repeat the Mantle command with --profile for the phase table.
/work/ai/llama.cpp/build/bin/llama-bench \
  -m /work/models/gguf/ibm-granite/granite-4.2-3b-GGUF/granite-4.2-3b-Q4_K_S.gguf \
  -ngl 99 -fa on -ctk f16 -ctv f16 -p 0 -n 64 -d "$DEPTH" -r 1 -o json
```
