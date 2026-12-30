# Profiling the CUDA path

## Per-operation table (`--profile`)

`--profile` prints where the GPU time went, one row per kind of operation,
split into prefill and decode. It needs no profiler and no counter permission,
so it works where `ncu` does not. It is on `mantle run` (one prompt, one model)
and `mantle bench`; the table needs the CUDA backend.

```sh
target/release/mantle run -m granite-4.2-3b.k4.mcf --backend cuda \
  --no-template --temp 0 --steps 128 -c 4096 --profile -p "$(cat prompt.txt)"
```

`run` writes the table to stderr after the answer. `bench` prints it after the
results, over the measured runs only; the warm-up is dropped.

Granite 4.2 3B k4 on the RTX 3050 Laptop (4 GB), a 1,737 token prompt and 128
generated tokens:

```text
Device peaks from attributes: 192.0 GB/s memory, 16 SMs at 1500 MHz, compute capability 8.6
  fp32 6.1 T, dp4a 12.3 T, f16 tensor 12.3 T, int8 tensor 49.2 T

Prefill: 1 pass, 1737 prompt tokens, 1834.4 prompt tokens/s
operation                calls   total ms % phase    mean us     GB/s  TFLOP/s   bound  % roof
gate/up proj                80     349.65   36.9%     4370.6     16.8    16.67 compute    33.9
down proj                   40     179.37   18.9%     4484.2     10.1    16.25 compute    33.1
attention                   40     102.34   10.8%     2558.5     15.3     6.04 compute    49.2
q/k/v proj                 120      78.62    8.3%      655.2     22.8    16.22 compute    33.0
o proj                      40      54.99    5.8%     1374.7     19.1    16.56 compute    33.7
quantise activations       281      47.88    5.1%      170.4    175.1        -  memory    91.2
activation                  40      38.40    4.1%      960.0    177.9        -  memory    92.6
bias, qk norm, rope         80      27.47    2.9%      343.4    124.3        -  memory    64.7
residual add                80      23.27    2.5%      290.9    183.4        -  memory    95.5
rmsnorm                     81      20.91    2.2%      258.2    136.1        -  memory    70.9
embed                        1       8.36    0.9%     8364.4        -        -       -       -
lm_head                      1       1.17    0.1%     1174.1    118.3     0.44  memory    61.6
timed total                        932.44   98.5%
untimed gap                         14.48    1.5%
wall clock                         946.92  100.0%

Decode: 128 passes, 128 tokens, 58.3 tokens/s
operation                calls   total ms % phase    mean us     GB/s  TFLOP/s   bound  % roof
gate/up proj              5120     656.85   29.9%      128.3    176.8     0.65  memory    92.1
attention                 5120     481.39   21.9%       94.0     39.4     0.20  memory    20.5
down proj                 5120     390.50   17.8%       76.3    148.5     0.55  memory    77.3
q/k/v proj                5120     164.90    7.5%       32.2    154.3     0.57  memory    80.3
o proj                    5120     149.97    6.8%       29.3    121.1     0.45  memory    63.0
residual add + rmsnorm   10240     111.24    5.1%       10.9      6.9        -  memory     3.6
lm_head                    128      96.46    4.4%      753.6    184.3     0.68  memory    96.0
bias, qk norm, rope       5120      22.76    1.0%        4.4     11.1        -  memory     5.8
activation + quantise     5120      21.38    1.0%        4.2     33.6        -  memory    17.5
quantise activations      5120      18.56    0.8%        3.6      3.6        -  memory     1.9
embed                      128       2.68    0.1%       20.9      0.6        -  memory     0.3
rmsnorm                    128       1.37    0.1%       10.7      4.1        -  memory     2.1
timed total                       2118.07   96.5%
untimed gap                         77.51    3.5%
wall clock                        2195.58  100.0%
```

The small elementwise steps of a decode layer are fused, so a token launches
about half the kernels it did:

- `residual add + rmsnorm` is the residual add and the RMSNorm that follows it
  in one launch (the attention residual into the FFN norm, the FFN residual into
  the next layer's attention norm or the output norm). When the next matvec
  reads quantised activations the same launch writes the int8 blocks, so those
  layers show no `quantise activations` row for it.
- `activation + quantise` is the gated activation and the quantise ahead of the
  down projection.
- `bias, qk norm, rope` is one launch over the Q and K heads.
- `quantise activations` is what is left: the attention output ahead of the
  output projection.
- `rmsnorm` is the norm of the first layer and the output norm of a tapped
  run, which have no residual to fuse with.

### Reading the columns

- **calls**: how many times the operation ran in the phase. Decode counts every
  token, so 128 tokens through 40 layers is 5,120 calls per per-layer row.
- **total ms**: device time between the CUDA events around the operation. An
  operation nested inside another is not counted in the outer one, so the rows
  add up without double counting.
- **% phase**: the row's total against the phase's wall clock.
- **mean us**: total divided by calls.
- **GB/s**: the bytes the operation has to move divided by its time. The bytes
  come from the shapes of the call and the size of the weight buffers on the
  device, scales included, and count each weight and activation once.
  Re-reads, such as a weight tile fetched twice, are not counted, so the
  figure is a lower bound on the traffic and the true rate is at least this.
- **TFLOP/s**: `2 * rows * cols * tokens` for a projection, and the dot and
  accumulate over the attended positions for attention, divided by the time.
  Integer kernels are counted the same way, so it reads as tera-operations.
- **bound**: whether the roofline says the operation should be limited by
  memory or by arithmetic at its size.
- **% roof**: the roofline time divided by the measured time. 100 means the
  operation runs as fast as the device could ever do it, 25 means it could be
  four times faster. This is the column to sort by once you know the biggest
  rows.
- A `-` means the quantity is not derivable. Prefill `embed` is host work (the
  rows are dequantised on the CPU and copied over PCIe), so it has no device
  roof. Decode `embed` is a device gather when the table is resident, and host
  work like prefill when it is not. Its mean is the idle stream before the
  first launch of the token, not the gather.

The footer reconciles the table with the clock. `timed total` is the sum of the
rows. `untimed gap` is the wall clock minus that: host work between operations,
kernel launch overhead that leaves the stream idle, scratch allocation and the
final copy back. A large gap means the GPU is waiting on the host, which no
kernel change will fix.

The quantise-activations row is the kernel that turns an f32 activation into
int8 blocks ahead of a quantised matmul. Prefill projections of 16 or more rows
record it between the quantise kernel and the GEMM, so it is split out of the
projection row. A projection under 16 rows, or a dense weight, has no such
step.

### What the roofline assumes

The peaks are derived from device attributes the CUDA runtime reports, not from
a table of cards:

- Memory bandwidth is `2 * memory clock * bus width / 8`. The memory moves two
  words per clock. On the 3050 Laptop that is 6001 MHz on 128 bits, 192 GB/s.
- Compute is `SM count * SM clock * operations per SM per clock`. CUDA does not
  report the last factor, so it comes from the published per-SM rates for the
  compute capability (fp32, `dp4a`, half-precision tensor cores with f32
  accumulate, int8 tensor cores). A compute capability the code does not list
  has no compute roof and the row is judged on memory alone.
- Each operation is held to the unit its kernel runs on: int8 tensor cores for
  a quantised prefill projection of 16 or more rows, `dp4a` for a quantised
  decode matvec, f16 tensor cores for a dense bf16 projection and for tiled
  prefill attention, fp32 otherwise.
- The roof of a call is the larger of its traffic at peak bandwidth and its
  arithmetic at the peak of its unit. A row's roof is the sum over its calls.

These are ceilings. The clocks are the peak ones the driver reports, a laptop
GPU under its power limit runs below them, and no kernel reaches the full memory
figure, so a well tuned memory-bound kernel lands near 90 percent, not 100.
Prefill with two activation terms (`MANTLE_CUDA_MMA_TERMS=2`) does twice the
integer work the arithmetic count shows, so its compute rows read low.

### Cost of measuring

The events are recorded on the stream and read after the phase has drained, so
nothing synchronises per operation. With `--profile` off the instrumentation is
a single test per operation and the speed is unchanged. With it on, prefill is
about 1 percent slower and decode about 9 percent slower on Granite 3B, from
the event records on a stream that launches thousands of small kernels. The
table is a profile of the run it measured, so the decode rows are a little
longer than an unprofiled run would show.

`--profile` turns off CUDA graph replay because a replayed `FFN` is one launch
and its operations would not show. The loader in `cuda/src/device/load.rs` also
disables graph replay when engine phase profiling is active. Every per-operation
share and `untimed gap` percentage measured with profiling comes from graph-off
mode. Graph-off mode can inflate launch overheads relative to normal decode, so
don't compare profile tok/s with benchmark throughput.

`MANTLE_PROFILE=1` is a different, older tool: it synchronises at both ends of
each decode phase and prints a coarser table. Use `--profile` instead.

### When to use nsys instead

Use the table to find which operation is slow and how far it is from the
device's limits. Use `nsys` and `ncu` when you need to know why:

- which kernel inside an operation takes the time, and how many launches it is
  (`nvtx_kern_sum`);
- the gaps between kernels and their cause, on a timeline;
- occupancy, stall reasons, cache hit rates and achieved bandwidth per kernel
  (`ncu`, which needs counter permission).

The table and the NVTX ranges are opened at the same call sites, so every row
maps to ranges in an `nsys` report: `L17 mlp.up_proj [...]` and the like.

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
`output_norm` and `lm_head`; decode adds `decode token` and
`quantise_x [<cols>]` for each activation quantise. Each layer has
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
llama-bench -m model.gguf -ngl 99 -fa 1 \
  -p 173,1730 -n 128 -r 3
nsys profile -o llama -f true --stats=false \
  llama-bench -m model.gguf -ngl 99 -fa 1 \
  -p 1730 -n 0 -r 1
nsys stats -r cuda_gpu_kern_sum llama.nsys-rep
```

`llama-bench` runs one warm-up pass, so its kernel counts are those of two
prefills. Divide by two before comparing.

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
