//! Ops benchmark against the Go reference on identical fixtures.
//!
//! ```sh
//! cargo bench --bench ops
//! ```
//!
//! The Go numbers come from `fixtures/go_timings.json`, produced by the same
//! fixture generator, single-threaded (`GOMAXPROCS=1`). Rust is timed the same
//! way: one call at a time, best of N, with any input reset done outside the
//! timed region. Cases the Go tool could not time in isolation (the vector
//! activations, which need the FFN driver) have no Go number and are skipped.

use mantle_ops as ops;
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
    len: usize,
    #[serde(default)]
    n_head: usize,
    #[serde(default)]
    head_dim: usize,
    #[serde(default)]
    pos: usize,
    #[serde(default)]
    eps_bits: u32,
    #[serde(default)]
    attn_scale_bits: u32,
    #[serde(default)]
    scale_bits: u32,
    #[serde(default)]
    norm_before_gate: bool,
    #[serde(default)]
    has_bias: bool,
    #[serde(default)]
    dst: String,
    #[serde(default)]
    src: String,
    #[serde(default)]
    weight: String,
    #[serde(default)]
    bias: String,
    #[serde(default)]
    gate: String,
    #[serde(default)]
    x: String,
    #[serde(default)]
    b: String,
    #[serde(default)]
    inv_freq: String,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect()
}

fn read_f64(path: &Path) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks
        .iter()
        .map(|c| f64::from_bits(u64::from_le_bytes(*c)))
        .collect()
}

fn f32_of(bits: u32) -> f32 {
    f32::from_bits(bits)
}

fn iters(n: usize) -> usize {
    match n {
        n if n >= 1 << 20 => 60,
        n if n >= 1 << 14 => 400,
        _ => 4000,
    }
}

fn time_best(n: usize, mut restore: impl FnMut(), mut f: impl FnMut()) -> u64 {
    for _ in 0..3 {
        restore();
        f();
    }
    let mut best = u64::MAX;
    for _ in 0..n {
        restore();
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_nanos() as u64);
    }
    best
}

/// Same as `time_best`, but the state is passed in so the reset and the op can
/// both borrow it through the same closure parameter instead of capturing it.
fn time_best_mut<T>(
    n: usize,
    state: &mut T,
    mut reset: impl FnMut(&mut T),
    mut f: impl FnMut(&mut T),
) -> u64 {
    for _ in 0..3 {
        reset(state);
        f(state);
    }
    let mut best = u64::MAX;
    for _ in 0..n {
        reset(state);
        let start = Instant::now();
        f(state);
        best = best.min(start.elapsed().as_nanos() as u64);
    }
    best
}

fn time_case(dir: &Path, c: &Case) -> u64 {
    let n = iters(c.len);
    macro_rules! time_unary {
        ($f:path) => {{
            let x = read_f32(&dir.join(&c.x));
            time_best(
                n,
                || {},
                || {
                    let mut s = 0.0f32;
                    for &v in &x {
                        s += $f(v);
                    }
                    black_box(s);
                },
            )
        }};
    }
    match c.kind.as_str() {
        "fast_exp" => time_unary!(ops::fast_exp),
        "sigmoid" => time_unary!(ops::sigmoid),
        "silu" => time_unary!(ops::silu),
        "gelu" => time_unary!(ops::gelu),
        "softplus" => time_unary!(ops::softplus),
        "softmax" => {
            let x = read_f32(&dir.join(&c.x));
            let mut work = x.clone();
            time_best_mut(
                n,
                &mut work,
                |w| w.copy_from_slice(&x),
                |w| {
                    ops::softmax(w);
                    black_box(&*w);
                },
            )
        }
        "add" => {
            let dst0 = read_f32(&dir.join(&c.dst));
            let src = read_f32(&dir.join(&c.src));
            let mut work = dst0.clone();
            time_best_mut(
                n,
                &mut work,
                |w| w.copy_from_slice(&dst0),
                |w| {
                    ops::add(w, &src);
                    black_box(&*w);
                },
            )
        }
        "add_scaled" => {
            let dst0 = read_f32(&dir.join(&c.dst));
            let src = read_f32(&dir.join(&c.src));
            let scale = f32_of(c.scale_bits);
            let mut work = dst0.clone();
            time_best_mut(
                n,
                &mut work,
                |w| w.copy_from_slice(&dst0),
                |w| {
                    ops::add_scaled(w, &src, scale);
                    black_box(&*w);
                },
            )
        }
        "dot" => {
            let a = read_f32(&dir.join(&c.x));
            let b = read_f32(&dir.join(&c.b));
            time_best(
                n,
                || {},
                || {
                    black_box(ops::dot(&a, &b));
                },
            )
        }
        "rms_norm" => {
            let src = read_f32(&dir.join(&c.src));
            let weight = read_f32(&dir.join(&c.weight));
            let eps = f32_of(c.eps_bits);
            let mut dst = vec![0.0f32; src.len()];
            time_best(
                n,
                || {},
                || {
                    ops::rms_norm(&mut dst, &src, &weight, eps);
                    black_box(&dst);
                },
            )
        }
        "rms_norm_gated" => {
            let src = read_f32(&dir.join(&c.src));
            let gate = read_f32(&dir.join(&c.gate));
            let weight = read_f32(&dir.join(&c.weight));
            let eps = f32_of(c.eps_bits);
            let before = c.norm_before_gate;
            let mut dst = vec![0.0f32; src.len()];
            time_best(
                n,
                || {},
                || {
                    ops::rms_norm_gated(&mut dst, &src, &gate, &weight, eps, before);
                    black_box(&dst);
                },
            )
        }
        "layer_norm" => {
            let src = read_f32(&dir.join(&c.src));
            let weight = read_f32(&dir.join(&c.weight));
            let bias = if c.has_bias {
                read_f32(&dir.join(&c.bias))
            } else {
                Vec::new()
            };
            let eps = f32_of(c.eps_bits);
            let mut dst = vec![0.0f32; src.len()];
            time_best(
                n,
                || {},
                || {
                    ops::layer_norm(&src, &mut dst, &weight, &bias, eps);
                    let mut s = 0.0f32;
                    for &v in &dst {
                        s += v;
                    }
                    black_box(s);
                },
            )
        }
        "rope" => {
            let x0 = read_f32(&dir.join(&c.x));
            let inv_freq = read_f64(&dir.join(&c.inv_freq));
            let scale = f32_of(c.attn_scale_bits);
            let mut work = x0.clone();
            time_best_mut(
                n,
                &mut work,
                |w| w.copy_from_slice(&x0),
                |w| {
                    ops::apply_rope(w, c.n_head, c.head_dim, c.pos, &inv_freq, scale);
                    black_box(&*w);
                },
            )
        }
        other => panic!("untimed kind {other}"),
    }
}

fn main() {
    let dir = fixture_dir();
    let meta: Meta =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).expect("read meta.json"))
            .expect("parse meta.json");
    let go: std::collections::HashMap<String, i64> = serde_json::from_slice(
        &std::fs::read(dir.join("go_timings.json")).expect("read go_timings.json"),
    )
    .expect("parse go_timings.json");

    println!(
        "{:<28} {:>6} {:>12} {:>12} {:>8}",
        "case", "len", "go ns", "rust ns", "ratio"
    );
    println!("{}", "-".repeat(74));

    for c in &meta.cases {
        let go_ns = go.get(&c.name).copied().unwrap_or(0);
        if go_ns <= 0 {
            continue;
        }
        let rust_ns = time_case(&dir, c);
        println!(
            "{:<28} {:>6} {:>12} {:>12} {:>7.2}x",
            c.name,
            c.len,
            go_ns,
            rust_ns,
            go_ns as f64 / rust_ns as f64
        );
    }
    println!("\nratio > 1.00 means Rust is faster (single core, best of 60 to 4000).");
}
