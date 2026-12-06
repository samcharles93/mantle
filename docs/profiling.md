# Profiling the CUDA path

## Build

```sh
export PATH=/usr/local/cuda-13.2/bin:$PATH LIBRARY_PATH=/usr/local/cuda-13.2/lib64
cargo build --release --features cuda -p mantle-app
```

`cuda/build.rs` already compiles the kernels with `-lineinfo`, so `ncu` can map
SASS back to source lines. Nothing else is needed: the NVTX ranges are always
compiled in and only do work when `nsys` or `ncu` is attached.

`nsys` and `ncu` ship with the CUDA toolkit (`/usr/local/cuda-13.2/bin`).

## Reading the range names

Every range is `L<layer> <operation> [<shape>]`, for example
`L17 mlp.up_proj [1730x2560->8192]` (tokens x input width to output width) or
`L17 attn tiled [1730x40h d64]`. Prefill adds `prefill chunk`, `embed`,
`output_norm` and `lm_head`; decode adds `decode token`. Each layer has
an outer `L<n> layer` range. Kernels replayed from a CUDA graph may not be
attributed to the host range that launched them.

## nsys

Prefill, one long prompt and one generated token:

```sh
nsys profile --trace=cuda,nvtx -o prefill -f true \
  target/release/mantle run -m model.mcf --backend cuda --no-template \
  --temp 0 --steps 1 -c 4096 -p "$(cat prompt.txt)"
```

Decode, a short prompt and 128 tokens:

```sh
nsys profile --trace=cuda,nvtx -o decode -f true \
  target/release/mantle run -m model.mcf --backend cuda --no-template \
  --temp 0 --steps 128 -c 4096 -p "Hello"
```

Then read the reports. Add `--force-export=true` the first time you re-read a
report from a newer `.nsys-rep`.

```sh
nsys stats -r cuda_gpu_kern_sum prefill.nsys-rep      # GPU time per kernel
nsys stats -r nvtx_kern_sum prefill.nsys-rep          # GPU time per kernel inside each range
nsys stats -r nvtx_sum prefill.nsys-rep               # host time per range
nsys stats -r nvtx_kern_sum -f csv prefill.nsys-rep | grep "L17 "   # one layer
```

`nvtx_kern_sum` is the per-operation breakdown: every kernel launched inside a
range is charged to it. `nvtx_sum` is host enqueue time and says little about
GPU cost. Ranges nest, so a kernel appears under both its operation and the
enclosing `layer` or `prefill chunk` range.

## ncu

Profile one named range for roofline and occupancy:

```sh
ncu --nvtx --nvtx-include "regex:L17 mlp.up_proj.*/" --launch-count 1 \
  --set roofline -f -o up \
  target/release/mantle run -m model.mcf --backend cuda --no-template \
  --temp 0 --steps 1 -c 4096 -p "$(cat prompt.txt)"
```

Or one kernel by name: `--kernel-name regex:quant_matmul_mma --launch-skip 40
--launch-count 1`. A push/pop range pattern ends in `/`.

Hardware counters need permission. Without it `ncu` stops with
`ERR_NVGPUCTRPERM`; run it as root or set
`options nvidia NVreg_RestrictProfilingToAdminUsers=0` and reload the driver.
On the development laptop this is not set, so the NVTX filter above was checked
only as far as selecting the kernel.

## Comparing with llama.cpp

Match the prompt lengths and use the same GPU. Flash attention on, all layers
offloaded:

```sh
/work/ai/llama.cpp/build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 \
  -p 173,1730 -n 128 -r 3
nsys profile -o llama -f true --stats=false \
  /work/ai/llama.cpp/build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 \
  -p 1730 -n 0 -r 1
nsys stats -r cuda_gpu_kern_sum llama.nsys-rep
```

The llama.cpp checkout is `/work/ai/llama.cpp` on helix and
`/mnt/ai_models/llama.cpp` on carina. `llama-bench` runs one warm-up pass, so its
kernel counts are those of two prefills. Divide by two before comparing.

For a CPU baseline from a CUDA build, `-ngl 0` is not enough: prefill is still
offloaded to the GPU. Add `-nopo 1` (`--no-op-offload 1`) or use a CPU-only
build.

## Phase timers

`MANTLE_PROFILE=1` prints a per-phase table after a `mantle run`:

```sh
MANTLE_PROFILE=1 target/release/mantle run -m model.mcf --backend cuda \
  --no-template --temp 0 --steps 128 -c 4096 -p "Hello"
```

These timers synchronise the stream at both ends of each phase, which removes
the overlap the GPU would otherwise get. Use them for a coarse decode split
only, and use the NVTX ranges for anything that needs real kernel timing.
