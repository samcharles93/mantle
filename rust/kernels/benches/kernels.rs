//! Kernel benchmark against the Go reference on identical fixtures.
//!
//! ```sh
//! cargo bench --bench kernels
//! ```
//!
//! The Go numbers come from `fixtures/go_timings.json`, produced by the same
//! fixture generator, single-threaded (`GOMAXPROCS=1`). Rust is timed the same
//! way: one call at a time, best of N.

use mantle_kernels::{bf16, parallel, quant};
use serde::Deserialize;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
struct Meta {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    kind: String,
    rows: usize,
    cols: usize,
    #[serde(default)]
    stride: usize,
    #[serde(default)]
    blocks_per_row: usize,
    #[serde(default)]
    weights: String,
    #[serde(default)]
    x: String,
    #[serde(default)]
    q: String,
    #[serde(default)]
    w_scales: String,
    #[serde(default)]
    x_q16: String,
    #[serde(default)]
    x_scales: String,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures")
}

fn read_u16(path: &Path) -> Vec<u16> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (chunks, _) = bytes.as_chunks::<2>();
    chunks.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

fn read_i8(path: &Path) -> Vec<i8> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .into_iter()
        .map(|b| b as i8)
        .collect()
}

fn read_i16(path: &Path) -> Vec<i16> {
    read_u16(path).into_iter().map(|v| v as i16).collect()
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect()
}

fn iters(rows: usize, cols: usize) -> usize {
    match rows * cols {
        w if w >= 1 << 20 => 60,
        w if w >= 1 << 14 => 400,
        _ => 4000,
    }
}

fn time_best(n: usize, mut f: impl FnMut()) -> u64 {
    for _ in 0..3 {
        f();
    }
    let mut best = u64::MAX;
    for _ in 0..n {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_nanos() as u64);
    }
    best
}

fn load_timings(dir: &Path, name: &str) -> std::collections::HashMap<String, i64> {
    match std::fs::read(dir.join(name)) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => std::collections::HashMap::new(),
    }
}

fn main() {
    let dir = fixture_dir();
    parallel::init();
    eprintln!(
        "rayon threads: {}, available parallelism: {}",
        rayon::current_num_threads(),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    );
    let meta: Meta =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).expect("read meta.json"))
            .expect("parse meta.json");
    let go1 = load_timings(&dir, "go_timings.json");
    let gon = load_timings(&dir, "go_timings_multi.json");

    println!(
        "{:<20} {:>10} {:>10} {:>6} {:>10} {:>10} {:>6}",
        "case", "go 1c", "rust 1c", "x", "go all", "rust all", "x"
    );
    println!("{}", "-".repeat(80));

    for c in &meta.cases {
        let n = iters(c.rows, c.cols);
        let npar = n.max(40);
        let mut dst = vec![0.0f32; c.rows];

        let (ns1, nsp) = match c.kind.as_str() {
            "bf16" => {
                let raw = read_u16(&dir.join(&c.weights));
                let x = read_f32(&dir.join(&c.x));
                let stride = if c.stride == 0 { c.cols } else { c.stride };
                let one = time_best(n, || {
                    black_box(&mut dst);
                    black_box(&raw);
                    black_box(&x);
                    bf16::matvec(&mut dst, &raw, stride, c.cols, &x)
                });
                let par = time_best(npar, || {
                    black_box(&mut dst);
                    black_box(&raw);
                    black_box(&x);
                    parallel::bf16_matvec(&mut dst, &raw, stride, c.cols, &x)
                });
                (one, par)
            }
            "quant_cached" => {
                let q = read_i8(&dir.join(&c.q));
                let ws = read_f32(&dir.join(&c.w_scales));
                let x16 = read_i16(&dir.join(&c.x_q16));
                let xs = read_f32(&dir.join(&c.x_scales));
                let qx = quant::QuantVec {
                    q16: &x16,
                    scales: &xs,
                };
                let one = time_best(n, || {
                    black_box(&mut dst);
                    black_box(&q);
                    quant::matvec_cached(
                        &mut dst,
                        &q,
                        quant::WScales::F32(&ws),
                        c.blocks_per_row,
                        &qx,
                        c.cols,
                    )
                });
                let par = time_best(npar, || {
                    black_box(&mut dst);
                    black_box(&q);
                    parallel::quant_matvec(
                        &mut dst,
                        &q,
                        quant::WScales::F32(&ws),
                        c.blocks_per_row,
                        &qx,
                        c.cols,
                    )
                });
                (one, par)
            }
            other => panic!("unknown case kind {other}"),
        };
        black_box(&dst);

        let g1 = go1.get(&c.name).copied().unwrap_or(0) as f64;
        let gn = gon.get(&c.name).copied().unwrap_or(0) as f64;
        println!(
            "{:<20} {:>10} {:>10} {:>5.2}x {:>10} {:>10} {:>5.2}x",
            c.name,
            g1,
            ns1,
            g1 / ns1 as f64,
            gn,
            nsp,
            gn / nsp as f64
        );
    }
    println!("\nx > 1 means Rust faster; 1c = single core, all = every core.");
    println!(
        "Go all-core numbers need: go run ./tools/mcf-fixtures -procs <cores> -timings go_timings_multi.json"
    );
}
