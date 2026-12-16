# Long-context decode on RTX 3050 Laptop

Measured on 2026-12-08 at Mantle commit `991809ae40a0981736a3ce85050632a52df5f38e`. The CPU is an i5-12500H and the GPU is an RTX 3050 Laptop (sm_86, 4 GiB). The Mantle CUDA binary's SHA-256 is `2990d6ae86f70b7cc41da771ec698ef45246fd074df048f7ff4b109e277bc7c3`. The comparison uses `llama-bench`, build 13016, commit `fac2b1567`, SHA-256 `fd77dbae73f75398cb461929f57103f55bc11f2a8b49e71f8e9422978949b647`.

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

At this commit the split decode kernel grouped up to four query heads per warp. Granite has five query heads per KV head, so the fifth head used a second warp for the same KV head. [Decode GQA investigation](decode-gqa-investigation.md) measured the DRAM traffic and retains a launcher that gives a whole five-head group one warp; it lifts the 16k rate from 34.52 to 43.84 tok/s on the same host.

## Follow-up

Experiments 1 and 2 of the original list (profiling the 16k scan, and sharing KV reads across a five-head group) are recorded in [Decode GQA investigation](decode-gqa-investigation.md). As of `v1.3.0`, the cooperative pipelined GQA decode kernel in that document reaches 172.19 GB/s (89.85% of DRAM peak) and beats `llama-bench` at all four depths (`80.70 / 72.06 / 58.67 / 44.29 tok/s` vs `69.77 / 65.37 / 53.88 / 42.86`), with `q8` KV measured at `44.95 tok/s` at 16k. Any further speed change should keep the same gate: logits against the f16 baseline across depths and GQA shapes, a measured error bound, and a wrong-input residual beside it.

## Reproduce

The combined raw logs, exact sweep script, build log, environment readings and binary hashes are in `scratchpad/decode-depth-evidence.json`. The sweep generated its Mantle prompts as `" hello" * N`, with `N` equal to the depth except at zero, where `N = 1`. The core commands were:

```sh
target/release/mantle run -m /work/models/mcf/granite-4.2-3b.nq4-32.mcf \
  --backend cuda --cache-type f16 --no-template --temp 0 -n 64 -c 16512 \
  --stats json -p "$PROMPT"
# Repeat the Mantle command with --profile for the phase table.
llama-bench \
  -m /work/models/gguf/ibm-granite/granite-4.2-3b-GGUF/granite-4.2-3b-Q4_K_S.gguf \
  -ngl 99 -fa on -ctk f16 -ctv f16 -p 0 -n 64 -d "$DEPTH" -r 1 -o json
```
