//! Attention benchmark against the Go reference on identical fixtures.
//!
//! ```sh
//! cargo bench --bench attn
//! ```
//!
//! Go numbers come from `fixtures/meta.json`, recorded by
//! `tools/attn-fixtures` with `GOMAXPROCS=1` (a single goroutine), pinned with
//! `taskset -c 4`, best of three runs. Rust is timed the same way: one call at a
//! time, best of N, with the context built once outside the loop. Pin it to
//! the same core for comparisons.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantle_attn::{AttnContext, run_attn_heads};
use serde::Deserialize;

#[derive(Deserialize)]
struct Meta {
    benches: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    pos: usize,
    start: usize,
    cache_len: usize,
    kv_stride: usize,
    scale: f32,
    softcap: f32,
    dtype: String,
    rs: usize,
    re: usize,
    scores_len: usize,
    q: String,
    #[serde(default)]
    cache_k: Option<String>,
    #[serde(default)]
    cache_v: Option<String>,
    #[serde(default)]
    cache_k16: Option<String>,
    #[serde(default)]
    cache_v16: Option<String>,
    #[serde(default)]
    cache_kq8: Option<String>,
    #[serde(default)]
    cache_vq8: Option<String>,
    #[serde(default)]
    cache_kq8s: Option<String>,
    #[serde(default)]
    cache_vq8s: Option<String>,
    #[serde(default)]
    go_ns: i64,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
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

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect()
}

fn time_best(n: usize, mut f: impl FnMut()) -> u64 {
    for _ in 0..20 {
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

fn main() {
    let dir = fixture_dir();
    let meta: Meta =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).expect("read meta.json"))
            .expect("parse meta.json");

    println!(
        "{:<28} {:>10} {:>10} {:>6}",
        "case", "go 1c", "rust 1c", "x"
    );
    println!("{}", "-".repeat(58));

    for c in &meta.benches {
        let q = read_f32(&dir.join(&c.q));
        let mut out = vec![0.0f32; c.n_head * c.head_dim];
        // Room for every query head that shares a KV head, so the kernel can
        // run a whole GQA group per pass. Go's kernel only touches the first
        // `pos - start + 1` entries whatever the capacity.
        let group = (c.n_head / c.kv_heads.max(1)).max(1);
        let mut scores = vec![0.0f32; c.scores_len * group];
        let n = 300usize;

        let ns = match c.dtype.as_str() {
            "f32" => {
                let k = read_f32(&dir.join(c.cache_k.as_deref().unwrap_or("")));
                let v = read_f32(&dir.join(c.cache_v.as_deref().unwrap_or("")));
                let mut ctx = AttnContext {
                    q: &q,
                    cache_k: Some(&k),
                    cache_v: Some(&v),
                    cache_k16: None,
                    cache_v16: None,
                    cache_kq8: None,
                    cache_vq8: None,
                    cache_kq8s: None,
                    cache_vq8s: None,
                    attn_out: &mut out,
                    ops: None,
                    pos: c.pos,
                    start: c.start,
                    kv_stride: c.kv_stride,
                    head_dim: c.head_dim,
                    n_head: c.n_head,
                    kv_heads: c.kv_heads,
                    scale: c.scale,
                    softcap: c.softcap,
                    cache_len: c.cache_len,
                };
                time_best(n, || {
                    black_box(&mut scores);
                    run_attn_heads(&mut ctx, &mut scores, c.rs, c.re);
                })
            }
            "f16" => {
                let k = read_u16(&dir.join(c.cache_k16.as_deref().unwrap_or("")));
                let v = read_u16(&dir.join(c.cache_v16.as_deref().unwrap_or("")));
                let mut ctx = AttnContext {
                    q: &q,
                    cache_k: None,
                    cache_v: None,
                    cache_k16: Some(&k),
                    cache_v16: Some(&v),
                    cache_kq8: None,
                    cache_vq8: None,
                    cache_kq8s: None,
                    cache_vq8s: None,
                    attn_out: &mut out,
                    ops: None,
                    pos: c.pos,
                    start: c.start,
                    kv_stride: c.kv_stride,
                    head_dim: c.head_dim,
                    n_head: c.n_head,
                    kv_heads: c.kv_heads,
                    scale: c.scale,
                    softcap: c.softcap,
                    cache_len: c.cache_len,
                };
                time_best(n, || {
                    black_box(&mut scores);
                    run_attn_heads(&mut ctx, &mut scores, c.rs, c.re);
                })
            }
            "q8" => {
                let k = read_i8(&dir.join(c.cache_kq8.as_deref().unwrap_or("")));
                let v = read_i8(&dir.join(c.cache_vq8.as_deref().unwrap_or("")));
                let ks = read_f32(&dir.join(c.cache_kq8s.as_deref().unwrap_or("")));
                let vs = read_f32(&dir.join(c.cache_vq8s.as_deref().unwrap_or("")));
                let mut ctx = AttnContext {
                    q: &q,
                    cache_k: None,
                    cache_v: None,
                    cache_k16: None,
                    cache_v16: None,
                    cache_kq8: Some(&k),
                    cache_vq8: Some(&v),
                    cache_kq8s: Some(&ks),
                    cache_vq8s: Some(&vs),
                    attn_out: &mut out,
                    ops: None,
                    pos: c.pos,
                    start: c.start,
                    kv_stride: c.kv_stride,
                    head_dim: c.head_dim,
                    n_head: c.n_head,
                    kv_heads: c.kv_heads,
                    scale: c.scale,
                    softcap: c.softcap,
                    cache_len: c.cache_len,
                };
                time_best(n, || {
                    black_box(&mut scores);
                    run_attn_heads(&mut ctx, &mut scores, c.rs, c.re);
                })
            }
            other => panic!("unknown dtype {other}"),
        };
        black_box(&out);

        let go = c.go_ns as f64;
        println!(
            "{:<28} {:>10} {:>10} {:>5.2}x",
            c.name,
            c.go_ns,
            ns,
            go / ns as f64
        );
    }
    println!("\nx > 1 means Rust faster; single core both sides.");
}
