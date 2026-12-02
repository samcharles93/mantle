# Go parity fixtures

The generators here run against the frozen Go implementation at
`599c2501255eb476c2214134d5e321e286f9af34`. They aren't linked into either Mantle
binary. Keep the oracle in the sibling `mantle-go` checkout, or set
`MANTLE_GO_REF` to that checkout's path. The runner stages a temporary source
file there so Go permits imports of `internal` packages, then removes it.

From the repository root, regenerate the synthetic fixtures:

```sh
for name in mcf ops attn gemm kv generate reasoning sampler; do
    rust/oracle/run.sh "$name" || exit
done
```

With the model corpus available at `/work/models/mcf`, also run:

```sh
for name in tokenizer tpl graph model loader forward lfm; do
    rust/oracle/run.sh "$name" || exit
done
cd rust
cargo test --locked --release --workspace
```

Set `MANTLE_MCF_DIR` for a different corpus path. For `tokenizer`, pass
`-models` with a comma-separated list of MCF paths to override the built-in
model list. To regenerate the checked-in miniature MCF, run `rust/oracle/run.sh
mcf-golden`.

For a pinned GEMM comparison on the i5-12500H, regenerate the Go timings and run
the Rust benchmark on the same CPU sets:

```sh
taskset -c 4 rust/oracle/run.sh gemm -spawn-multi=false
taskset -c 0,2,4,6,8-15 rust/oracle/run.sh gemm -spawn-multi=false \
    -procs 12 -dump=false -timings go_timings_multi.json
cd rust
taskset -c 4 cargo bench --locked -p mantle-kernels --bench gemm
taskset -c 0,2,4,6,8-15 cargo bench --locked -p mantle-kernels --bench gemm
```

Compare the serial column in the one-core run and the parallel column in the
12-core run. [`../gemm/benchmarks.csv`](../gemm/benchmarks.csv) records the pinned
handoff comparison, in ns/op.
