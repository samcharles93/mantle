# Carina benchmark evidence

These are historical, condition-labelled records from 2026-12-11. They aren't
current `main` results.

## Qwen4-35B-A3B with host-routed MoE

- Source commit: `3836759`. Binary path and SHA-256 were not recorded.
- Hardware: RTX 3060 12 GB, i7-6700K 4 cores/8 threads with AVX2.
- Residency: 20 of 40 MoE layers on the device.
- Benchmark context: `--preset chat-2k --warmup 2 --runs 5`.

| Measurement | Result |
| --- | --- |
| Decode | 36.7 generated tok/s |
| Total | 23.1 tok/s |
| Seed prefill | 133.2 tok/s |

A separate host-path profile used `MANTLE_HOST_MOE_PROFILE=1`. Its recorded
conditions were host-routed MoE on the same hardware and source commit.

| Profile measurement | Result |
| --- | --- |
| Host-routed MoE share of decode wall | 61% |
| D2H wait | 7.0 ms/token |
| CPU dispatch | 9.5 ms/token |
| Fused dispatch | 630 us/call over 4 worker threads |

## MiniCPM5-15B-A2.5B as the GPU-resident control

- Model file: `MiniCPM5-15B-A2.5B.nq4-32-q8.mcf`, 8.77 GiB under `/mnt/ai_models`.
- Hardware: Carina RTX 3060 12 GB.
- Source commit and binary identity: not recorded.
- Residency: 27 of 27 MoE layers on the device, no host experts.
- VRAM: 9.02 of 11.65 GiB.
- Benchmark context: chat-2k, `--warmup 2 --runs 5`.

| Measurement | Result |
| --- | --- |
| Prompt | 555.9 tok/s |
| Generation | 104.1 tok/s |
| Total | 83.0 tok/s |
| Seed prefill | 743 tok/s |
| Run-to-run spread | 0.15% |

The same record measured an 88.4 s cold load and a 2.13 s warm load from
`/mnt/ai_models`, with approximately 102 MB/s cold read bandwidth. The commit,
binary and cache-history context needed to compare those load times with another
run were not recorded.
