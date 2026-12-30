# Quantisation and calibration

Mantle supports uniform quantisation, single-command `--budget` mixed-precision quantisation, and an explicit `probe` -> `allocate` -> `quantize` pipeline.

## Workflow selection

| Workflow | Command | When to use |
| :--- | :--- | :--- |
| Uniform | `mantle quantize <SRC> <DST> --method <METHOD>` | Uniform quantisation without activation statistics |
| Single-command budget | `mantle quantize <SRC> <DST> --budget <SIZE> --methods ... --calibrate` | Dense, small, or medium models where one run can probe, allocate, and quantise |
| Direct calibrated | `mantle quantize <SRC> <DST> --method tc2-64\|tc3-128 --calibration <CAL> --importance <IMP> --pin ... --keep ...` | Large MoE models when you already know the target stack format and want to skip `probe` and `allocate` |
| Explicit 3-step pipeline | `mantle probe` -> `mantle allocate` -> `mantle quantize --assignments` | Budget-optimised mixed precision, reusable captures, `--score kl`, or Stage-2 refinement |

The encoders for `nq4-*`, `tq-*`, and `tc*-*` consume `--calibration` and `--importance`. Other methods, including `q8`, `k4`, `k6`, and `gqN-G`, ignore them.

## Standalone calibration capture

Use `--capture-only` to capture activation statistics once without scoring candidate methods:

```sh
mantle probe /path/to/Model.mcf \
    --capture-only \
    --corpus mixed --tokens 512 --chunk 128 \
    --expert-calibration auto \
    --calibration-out ./cal/cal.safetensors \
    --importance-out ./cal/imp.safetensors
```

- `--capture-only` accepts any combination of `--calibration-out`, `--importance-out`, and `--capture-out`. You don't need `--capture-out` unless you want to save sampled activation rows for later `--capture-in` replay.
- If a capture exceeds the dense Hessian RAM cap, `probe --calibration-out` streams dense Hessians to temporary spool files next to the output path and writes `cal.safetensors` from disk after the pass finishes.
- `--expert-calibration` controls how rank-3 MoE stacks collect statistics, accepting `auto`, `per-expert`, or `none`, with `auto` as the default. When per-expert Hessians exceed `--expert-hessian-max-bytes`, `per-expert` returns an error rather than falling back, whereas `auto` uses pooled Hessians where column widths fit and per-expert column importance otherwise.
- Containers holding native stacked experts such as `MXFP4`, `NVFP4`, and `MXFP8` decode one expert slice at a time during probing and quantisation without materialising full `f32` stacks in host RAM.

## Bounded expert probing

When scoring rank-3 stacked MoE tensors, `--probe-experts <N>` defaults to `16` and decodes at most the top `N` active experts ordered by token routing call counts, while `0` scores all active experts. Candidate sizes still report the exact byte count of the full-stack payload via `mcf`, keeping probe output comparable with `allocate`.

## CUDA `tc2` and `tc3` encoding

When you run a binary built with `--features cuda` such as `mantle-cuda`, `quantize` and `probe` run `tc2-*` and `tc3-*` trellis encoding on CUDA under `--backend auto` or `--backend cuda`, whereas `--backend cpu` forces the CPU encoder:

- Device scratch buffers tile matrices in bounded GPU memory with a 64 MiB working tile cap, letting large models quantise on a 4 GiB GPU.
- When you pass `--act-order` or a calibrated width isn't a multiple of `64`, `TcCudaState` leaves that tensor on the CPU without disabling CUDA for subsequent tensors.
- Under `--capture-in` replay on a CUDA build, `tc2` and `tc3` stacked candidates still run on CUDA when you use `--backend auto` or `cuda`. All other scoring runs on the CPU.

## Large mixture-of-experts examples on 4 GiB hardware

### 1. Capture calibration and importance once

```sh
mantle-cuda probe /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    --capture-only --backend cpu \
    --corpus mixed --tokens 512 --chunk 128 \
    --expert-calibration auto \
    --calibration-out /work/models/quant/nemochonk-nano/cal.safetensors \
    --importance-out /work/models/quant/nemochonk-nano/imp.safetensors
```

### Direct calibrated quantisation

Encode routed expert stacks with `tc2-64` or `tc3-128` while pinning embeddings, router gates, attention projections, and shared experts, and keeping vision towers unchanged:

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

### Budget-allocated quantisation with sampled expert probing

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

Unless you pass `--no-verify`, `mantle quantize` verifies container integrity on disk before exiting. Afterwards, you can re-check structure, compare output distributions, or inspect the CUDA memory plan:

```sh
mantle verify /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf
mantle compare --ref /work/models/NemoChonk-Nano-95B-A7B-Preview-mxfp4.mcf \
    -m /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf --tokens 256
mantle-cuda run /work/models/NemoChonk-Nano-95B-A7B-Preview-tc2-64.mcf --show-plan -n 1 "Hello"
```
