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

use mantle_attn::prefill::{MAX_TILE_ROWS, run_attn_prefill, tile_out_len, tile_scores_len};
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
    prefill_tiling();
}

/// Prefill attention: one tile of consecutive rows against the per-row loop the
/// port used before the tile existed.
///
/// Shapes come from the model corpus: 16 query heads over 4 KV heads (GQA 4:1),
/// head_dim 128, a 512-position window ending at position 512, so the tile's
/// rows are 512.. and every row reads a nearly identical cache range. Both
/// sides compute the same rows; only the number of K/V row conversions differs.
fn prefill_tiling() {
    const N_HEAD: usize = 16;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const KV_STRIDE: usize = KV_HEADS * HEAD_DIM;
    const WINDOW: usize = 512;
    const POS: usize = 512;
    const CACHE_LEN: usize = 1024;

    let q_dim = N_HEAD * HEAD_DIM;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    };

    let rows_max = MAX_TILE_ROWS;
    let q: Vec<f32> = (0..rows_max * q_dim).map(|_| next()).collect();
    let kf: Vec<f32> = (0..CACHE_LEN * KV_STRIDE).map(|_| next()).collect();
    let vf: Vec<f32> = (0..CACHE_LEN * KV_STRIDE).map(|_| next()).collect();
    let k16: Vec<u16> = kf.iter().map(|&x| f16_bits(x)).collect();
    let v16: Vec<u16> = vf.iter().map(|&x| f16_bits(x)).collect();
    let k8: Vec<i8> = kf.iter().map(|&x| (x * 100.0) as i8).collect();
    let v8: Vec<i8> = vf.iter().map(|&x| (x * 100.0) as i8).collect();
    let q8s: Vec<f32> = (0..CACHE_LEN)
        .map(|i| 0.01 + 0.0001 * (i % 13) as f32)
        .collect();

    println!();
    println!(
        "{:<24} {:>10} {:>10} {:>7} {:>12}",
        "prefill attention", "per-row", "tiled", "x", "rows/s tiled"
    );
    println!("{}", "-".repeat(68));

    for dtype in ["f16", "q8"] {
        for rows in [1usize, 2, 4] {
            let win = WINDOW.min(POS + rows - 1);
            let group = (N_HEAD / KV_HEADS).min(mantle_attn::simd::MAX_GROUP);
            let mut scores = vec![0.0f32; tile_scores_len(rows, group, win)];
            let mut tile_out = vec![0.0f32; tile_out_len(HEAD_DIM)];
            let mut out = vec![0.0f32; rows * q_dim];
            let mut row_scores = vec![0.0f32; N_HEAD * win];

            let per_row = time_best(200, || {
                let mut ctxs =
                    build_ctxs(dtype, &q, &kf, &vf, &k16, &v16, &k8, &v8, &q8s, &mut out);
                for ctx in &mut ctxs {
                    run_attn_heads(ctx, &mut row_scores, 0, N_HEAD);
                }
                black_box(&out);
            });
            let tiled = time_best(200, || {
                let mut ctxs =
                    build_ctxs(dtype, &q, &kf, &vf, &k16, &v16, &k8, &v8, &q8s, &mut out);
                run_attn_prefill(&mut ctxs, &mut scores, &mut tile_out);
                black_box(&out);
            });
            println!(
                "{:<24} {:>10} {:>10} {:>6.2}x {:>12.0}",
                format!("{dtype} rows={rows}"),
                per_row,
                tiled,
                per_row as f64 / tiled as f64,
                rows as f64 * 1e9 / tiled as f64
            );
        }
    }
    println!("ns per call; both sides compute the same rows.");
}

/// One prompt tile's attention contexts over the bench buffers.
#[allow(clippy::too_many_arguments)]
fn build_ctxs<'a>(
    dtype: &str,
    q: &'a [f32],
    kf: &'a [f32],
    vf: &'a [f32],
    k16: &'a [u16],
    v16: &'a [u16],
    k8: &'a [i8],
    v8: &'a [i8],
    q8s: &'a [f32],
    out: &'a mut [f32],
) -> Vec<AttnContext<'a, 'static>> {
    const N_HEAD: usize = 16;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const KV_STRIDE: usize = KV_HEADS * HEAD_DIM;
    const WINDOW: usize = 512;
    const POS: usize = 512;
    const CACHE_LEN: usize = 1024;
    let q_dim = N_HEAD * HEAD_DIM;
    out.chunks_mut(q_dim)
        .enumerate()
        .map(|(r, out_row)| {
            let pos = POS + r;
            AttnContext {
                q: &q[r * q_dim..(r + 1) * q_dim],
                cache_k: (dtype == "f32").then_some(kf),
                cache_v: (dtype == "f32").then_some(vf),
                cache_k16: (dtype == "f16").then_some(k16),
                cache_v16: (dtype == "f16").then_some(v16),
                cache_kq8: (dtype == "q8").then_some(k8),
                cache_vq8: (dtype == "q8").then_some(v8),
                cache_kq8s: (dtype == "q8").then_some(q8s),
                cache_vq8s: (dtype == "q8").then_some(q8s),
                attn_out: out_row,
                ops: None,
                pos,
                start: pos.saturating_sub(WINDOW - 1),
                kv_stride: KV_STRIDE,
                head_dim: HEAD_DIM,
                n_head: N_HEAD,
                kv_heads: KV_HEADS,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
                softcap: 0.0,
                cache_len: CACHE_LEN,
            }
        })
        .collect()
}

/// f16 bit pattern of an f32, truncating the mantissa the way the KV caches do.
fn f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    let e = exp - 127 + 15;
    if e <= 0 {
        return sign;
    }
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | (mant >> 13) as u16
}
