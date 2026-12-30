# Qwen4 benchmark evidence

This file retains the reproduced correction recorded on 2026-12-11. It is a
historical result, not a measurement of current `main`.

## Fresh-binary correction at `3836759`

Conditions recorded for the correction and its related offload campaign:

- Model: Qwen4-35B-A3B, with 39 of 40 MoE layers on the host.
- Hardware: RTX 3050 4 GB.
- Source commit: `3836759`.
- Binary: a fresh build from that commit. Its path and SHA-256 were not recorded.
- Warmup: `--warmup 1`. This was insufficient for the short case.
- Run count: not recorded.

| Case | Re-measured result |
| --- | --- |
| `chat2k` | 15.45 tok/s |
| `short_c512_n16` | 14.0 tok/s average; 14.95 tok/s reported warm |
| Combined geomean | 14.71 average; 15.20 reported warm |
| `chat2k` generation | 22.5 tok/s |

The short case produced 12.1, 14.8 and 15.1 tok/s in successive runs. That spread
is the reason the recorded `--warmup 1` setting is retained as context rather
than treated as adequate warmup.
