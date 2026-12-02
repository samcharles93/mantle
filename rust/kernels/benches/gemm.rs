//! Batched GEMM benchmark against the Go reference on identical fixtures.
//!
//! ```sh
//! cargo bench --bench gemm
//! ```
//!
//! The Go numbers come from `fixtures/go_timings.json` (GOMAXPROCS=1) and
//! `fixtures/go_timings_multi.json` (physical cores), both produced by
//! `tools/gemm-fixtures` in the frozen Go tree. Rust is timed the same way:
//! one call at a time, best of N. The serial column calls the `*_serial`
//! entries (or `GemmPar` with `workers = 1`); the all-core column uses the
//! parallel entry.

use mantle_kernels::gemm::bf16::{self, Bf16Mat};
use mantle_kernels::gemm::gemm::{GemmConfig, MatMut, MatRef, WeightRef, gemm_par, gemm_par_wt};
use mantle_kernels::gemm::quant::{
    self, BuiltPacked4x8, Packed4x8Ref, QuantCacheRef, QuantMat, build_packed4x8, build_quant_cache,
};
use mcf::DType;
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
    #[serde(default)]
    rows: usize,
    #[serde(default)]
    cols: usize,
    #[serde(default)]
    stride: usize,
    #[serde(default)]
    n: usize,
    #[serde(default)]
    dtype: u16,
    #[serde(default)]
    variant: String,
    #[serde(default)]
    raw: String,
    #[serde(default)]
    weights: String,
    #[serde(default)]
    x: String,
    #[serde(default)]
    m: usize,
    #[serde(default)]
    k: usize,
    #[serde(default)]
    ncols: usize,
    #[serde(default)]
    alpha: f32,
    #[serde(default)]
    beta: f32,
    #[serde(default)]
    tile_m: usize,
    #[serde(default)]
    tile_n: usize,
    #[serde(default)]
    tile_k: usize,
    #[serde(default)]
    weight_kind: String,
    #[serde(default)]
    a: String,
    #[serde(default)]
    w: String,
    #[serde(default)]
    c_in: String,
    #[serde(default)]
    b: String,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn read_bytes(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    let bytes = read_bytes(dir, name);
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect()
}

fn work_of(c: &Case) -> usize {
    match c.kind.as_str() {
        "matmat_bf16" | "matmat_quant" | "matvec_packed4" => c.n * c.rows * c.cols,
        "gemm" | "gemm_wt" => c.m * c.k * c.ncols,
        _ => 0,
    }
}

fn iters(work: usize) -> usize {
    match work {
        w if w >= 1 << 26 => 4,
        w if w >= 1 << 22 => 15,
        w if w >= 1 << 18 => 80,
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

fn cfg_of(c: &Case) -> GemmConfig {
    GemmConfig {
        tile_m: c.tile_m,
        tile_n: c.tile_n,
        tile_k: c.tile_k,
        use_simd: true,
        use_packed_b: true,
        b_transposed: false,
    }
}

fn main() {
    let dir = fixture_dir();
    mantle_kernels::parallel::init();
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
        "{:<42} {:>10} {:>10} {:>6} {:>10} {:>10} {:>6}",
        "case", "go 1c", "rust 1c", "x", "go all", "rust all", "x"
    );
    println!("{}", "-".repeat(102));

    for c in &meta.cases {
        let n = iters(work_of(c));
        let (ns1, nsp) = match c.kind.as_str() {
            "matmat_bf16" => {
                let raw = read_bytes(&dir, &c.weights);
                let x = read_f32(&dir, &c.x);
                let xr = &x[..c.n * c.cols];
                let w = Bf16Mat {
                    rows: c.rows,
                    cols: c.cols,
                    stride: c.stride,
                    raw: &raw,
                };
                let mut dst = vec![0.0f32; c.n * c.rows];
                let one = time_best(n, || {
                    black_box(&mut dst);
                    bf16::matmat_bf16_serial(&mut dst, &w, xr, c.n);
                });
                let par = time_best(n.max(20), || {
                    black_box(&mut dst);
                    bf16::matmat_bf16(&mut dst, &w, xr, c.n);
                });
                (one, par)
            }
            "matmat_quant" => {
                let raw = read_bytes(&dir, &c.raw);
                let x = read_f32(&dir, &c.x);
                let xr = &x[..c.n * c.cols];
                let mut w = QuantMat {
                    rows: c.rows,
                    cols: c.cols,
                    dtype: DType(c.dtype),
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                let cache = if c.variant == "cached" {
                    Some(build_quant_cache(&w).expect("build cache"))
                } else {
                    None
                };
                if let Some(cache) = &cache {
                    w.cache = Some(QuantCacheRef {
                        q: &cache.q,
                        scales: &cache.scales,
                        blocks_per_row: cache.blocks_per_row,
                    });
                }
                // The repacked variant runs Go's 8-row interleaved layout; build
                // it once, before the timed region, exactly as Go's fixture
                // builder does.
                let packed: Option<BuiltPacked4x8> = if c.variant == "repacked" {
                    Some(build_packed4x8(&w).expect("build repack"))
                } else {
                    None
                };
                if let Some(packed) = &packed {
                    w.packed4x8 = Some(Packed4x8Ref {
                        data: &packed.data,
                        groups: packed.groups,
                        blocks_per_row: packed.blocks_per_row,
                    });
                }
                let mut dst = vec![0.0f32; c.n * c.rows];
                let one = time_best(n, || {
                    black_box(&mut dst);
                    quant::matmat_quant_serial(&mut dst, &w, xr, c.n);
                });
                let par = time_best(n.max(20), || {
                    black_box(&mut dst);
                    quant::matmat_quant(&mut dst, &w, xr, c.n);
                });
                (one, par)
            }
            "matvec_packed4" => {
                let raw = read_bytes(&dir, &c.raw);
                let x = read_f32(&dir, &c.x);
                let w = QuantMat {
                    rows: c.rows,
                    cols: c.cols,
                    dtype: DType(c.dtype),
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                let mut dst = vec![0.0; c.rows];
                let one = time_best(n, || {
                    quant::matvec_packed4_serial(black_box(&mut dst), &w, &x).unwrap();
                });
                let par = time_best(n.max(20), || {
                    quant::matvec_packed4(black_box(&mut dst), &w, &x).unwrap();
                });
                (one, par)
            }
            "gemm" => {
                let a = read_f32(&dir, &c.a);
                let b = read_f32(&dir, &c.b);
                let c_in = read_f32(&dir, &c.c_in);
                let cfg = cfg_of(c);
                let av = MatRef {
                    rows: c.m,
                    cols: c.k,
                    stride: c.k,
                    data: &a,
                };
                let bv = MatRef {
                    rows: c.k,
                    cols: c.ncols,
                    stride: c.ncols,
                    data: &b,
                };
                let mut buf = c_in.clone();
                let one = time_best(n, || {
                    let mut cm = MatMut {
                        rows: c.m,
                        cols: c.ncols,
                        stride: c.ncols,
                        data: &mut buf,
                    };
                    black_box(&mut cm);
                    gemm_par(cfg, &mut cm, &av, &bv, c.alpha, c.beta, 1);
                });
                let par = time_best(n.max(20), || {
                    let mut cm = MatMut {
                        rows: c.m,
                        cols: c.ncols,
                        stride: c.ncols,
                        data: &mut buf,
                    };
                    black_box(&mut cm);
                    gemm_par(cfg, &mut cm, &av, &bv, c.alpha, c.beta, 0);
                });
                (one, par)
            }
            "gemm_wt" => {
                let a = read_f32(&dir, &c.a);
                let c_in = read_f32(&dir, &c.c_in);
                let cfg = cfg_of(c);
                let av = MatRef {
                    rows: c.m,
                    cols: c.k,
                    stride: c.k,
                    data: &a,
                };
                let wraw;
                let wvec;
                let wref = match c.weight_kind.as_str() {
                    "f32" => {
                        wvec = read_f32(&dir, &c.w);
                        WeightRef::F32(MatRef {
                            rows: c.ncols,
                            cols: c.k,
                            stride: c.k,
                            data: &wvec,
                        })
                    }
                    "bf16" => {
                        wraw = read_bytes(&dir, &c.w);
                        WeightRef::Raw {
                            rows: c.ncols,
                            cols: c.k,
                            stride: c.k,
                            dtype: DType::BF16,
                            raw: &wraw,
                        }
                    }
                    "f16" => {
                        wraw = read_bytes(&dir, &c.w);
                        WeightRef::Raw {
                            rows: c.ncols,
                            cols: c.k,
                            stride: c.k,
                            dtype: DType::F16,
                            raw: &wraw,
                        }
                    }
                    other => panic!("unknown weight kind {other}"),
                };
                let mut buf = c_in.clone();
                let one = time_best(n, || {
                    let mut cm = MatMut {
                        rows: c.m,
                        cols: c.ncols,
                        stride: c.ncols,
                        data: &mut buf,
                    };
                    black_box(&mut cm);
                    gemm_par_wt(cfg, &mut cm, &av, &wref, c.alpha, c.beta, 1);
                });
                let par = time_best(n.max(20), || {
                    let mut cm = MatMut {
                        rows: c.m,
                        cols: c.ncols,
                        stride: c.ncols,
                        data: &mut buf,
                    };
                    black_box(&mut cm);
                    gemm_par_wt(cfg, &mut cm, &av, &wref, c.alpha, c.beta, 0);
                });
                (one, par)
            }
            other => panic!("unknown case kind {other}"),
        };

        let g1 = go1.get(&c.name).copied().unwrap_or(0) as f64;
        let gn = gon.get(&c.name).copied().unwrap_or(0) as f64;
        println!(
            "{:<42} {:>10} {:>10} {:>5.2}x {:>10} {:>10} {:>5.2}x",
            c.name,
            g1,
            ns1,
            if ns1 == 0 { 0.0 } else { g1 / ns1 as f64 },
            gn,
            nsp,
            if nsp == 0 { 0.0 } else { gn / nsp as f64 }
        );
    }
    println!("\nx > 1 means Rust faster; 1c = single core, all = every core.");
    println!("Go numbers: go run ./tools/gemm-fixtures -out ... (spawns its own all-core run)");
}
