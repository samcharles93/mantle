# Quantisation and Calibration

Mantle supports uniform quantisation, single-command `--budget` mixed-precision quantisation, and an explicit `probe` -> `allocate` -> `quantize` pipeline.

## Workflow selection

| Workflow | Command | When to use |
| :--- | :--- | :--- |
| Uniform | `mantle quantize <SRC> <DST> --method <METHOD>` | Uniform quantisation without activation statistics |
| Single-command budget | `mantle quantize <SRC> <DST> --budget <SIZE> --methods ... --calibrate` | Dense or small/medium models where one run can probe, allocate, and quantise |
| Direct calibrated | `mantle quantize <SRC> <DST> --method tc2-64\|tc3-128 --calibration <CAL> --importance <IMP> --pin ... --keep ...` | Large MoE models when you already know the target stack format and want to skip `probe` and `allocate` |
| Explicit 3-step pipeline | `mantle probe` -> `mantle allocate` -> `mantle quantize --assignments` | Budget-optimised mixed precision, reusable captures, `--score kl`, or Stage-2 refinement |

`nq4-*`, `tq-*`, and `tc*-*` consume `--calibration` and `--importance`. Other methods (`q8`, `k4`, `k6`, `gqN-G`) ignore them.

## Standalone calibration capture (`probe --capture-only`)

Use `--capture-only` to capture activation statistics once without scoring candidate methods:

```sh
mantle probe /path/to/Model.mcf \
    --capture-only \
    --corpus mixed --tokens 512 --chunk 128 \
    --expert-calibration auto \
    --calibration-out ./cal/cal.safetensors \
    --importance-out ./cal/imp.safetensors
```

- `--capture-only` accepts `--calibration-out`, `--importance-out`, and/or `--capture-out`. You do not need to pass `--capture-out` unless you want to save sampled activation rows for later `--capture-in` replay.
- If a capture exceeds the dense Hessian RAM cap, `probe --calibration-out` streams dense Hessians to temporary spool files next to the output path and writes `cal.safetensors` from disk after the pass finishes.
- `--expert-calibration` controls stacked rank-3 MoE statistics (`auto` by default, `per-expert`, or `none`). When per-expert Hessians exceed `--expert-hessian-max-bytes`, `per-expert` returns an error rather than falling back, whereas `auto` uses pooled Hessians where column widths fit and per-expert column importance otherwise.
- Containers with native stacked experts (`MXFP4`, `NVFP4`, `MXFP8`) decode one expert slice at a time during probing and quantisation without materialising full `f32` stacks in host RAM.

## Bounded MoE probing (`--probe-experts`)

When scoring rank-3 stacked MoE tensors (`[experts, rows, cols]`), `--probe-experts <N>` (default `16`) decodes and scores at most the top `N` active experts ordered by token routing call counts (`0` scores all active experts). Candidate sizes still report the exact full-stack MCF payload byte count, keeping probe output comparable with `allocate`.

## CUDA `tc2` / `tc3` encoding (`--backend`)

When built with `--features cuda` (`mantle-cuda`), `quantize` and `probe` accelerate `tc2-*` and `tc3-*` trellis encoding on CUDA under `--backend auto` (default) or `--backend cuda` (`--backend cpu` forces the CPU encoder):

- Device scratch buffers tile matrices in bounded VRAM (~64 MiB working tile cap), allowing large models to quantise on 4 GiB GPUs.
- If `--act-order` is enabled or a calibrated tensor width is not a multiple of `64`, `TcCudaState` leaves that tensor on CPU without disabling CUDA for subsequent tensors.
- Under `--capture-in` replay on a CUDA build, stacked `tc2`/`tc3` candidates still use the CUDA encoder when `--backend auto` or `cuda` is selected; all other scoring runs on CPU.

## Large MoE examples (RTX 3050 + native MXFP4)

### 1. Capture calibration and importance once

```sh
mantle-cuda probe /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    --capture-only --backend cpu \
    --corpus mixed --tokens 512 --chunk 128 \
    --expert-calibration auto \
    --calibration-out /work/models/quant/nemochonk-nano/cal.safetensors \
    --importance-out /work/models/quant/nemochonk-nano/imp.safetensors
```

### 2a. Direct calibrated quantisation (skipping `probe` and `allocate`)

Use `tc2-64` (or `tc3-128`) for routed expert stacks while pinning embeddings, router gates, attention projections, shared experts, and keeping vision towers unchanged:

```sh
mantle-cuda quantize \
    /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf \
    --method tc2-64 --backend cuda \
    --calibration /work/models/quant/nemochonk-nano/cal.safetensors \
    --importance /work/models/quant/nemochonk-nano/imp.safetensors \
    --pin 'tok_embeddings.weight=q8' \
    --pin 'output.weight=q8' \
    --pin '*.gate.weight=q8' \
    --pin '*.routed_expert_*=q8' \
    --pin '*.attention.*=k6' \
    --pin '*.shared_experts.*=k6' \
    --pin 'mtp_linear.weight=q8' \
    --keep 'vision_encoder.*' \
    --keep 'vision_language_adapter.*' \
    --keep 'patch_merger.*'
```

### 2b. Budget-allocated quantisation (with sampled MoE probing)

```sh
mantle-cuda probe \
    /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    /work/models/quant/nemochonk-nano/probe.json \
    --backend auto --probe-experts 16 \
    --corpus mixed --tokens 512 --chunk 128 \
    --methods tc2-64,tc3-128,nq4-32,k6,q8 \
    --calibration /work/models/quant/nemochonk-nano/cal.safetensors \
    --importance /work/models/quant/nemochonk-nano/imp.safetensors

mantle-cuda allocate \
    /work/models/quant/nemochonk-nano/probe.json \
    /work/models/quant/nemochonk-nano/assign.json \
    --budget 32GiB --default tc2-64

mantle-cuda quantize \
    /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    /work/models/NemoChonk-Nano-95B-A7B-Preview-allocated.mcf \
    --assignments /work/models/quant/nemochonk-nano/assign.json \
    --calibration /work/models/quant/nemochonk-nano/cal.safetensors \
    --importance /work/models/quant/nemochonk-nano/imp.safetensors \
    --backend cuda
```

## Verification after quantisation

`mantle quantize` verifies the written container integrity before exiting unless `--no-verify` is passed. You can re-check structure, compare output distributions, or inspect the CUDA memory plan afterwards:

```sh
mantle verify /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf
mantle compare --ref /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    -m /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf --tokens 256
mantle-cuda run /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf --show-plan -n 1 "Hello"
```
