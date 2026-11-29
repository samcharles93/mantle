//! Bit-exact parity against the Go fixture dump.
//!
//! The fixtures are written by `tools/attn-fixtures` in the frozen Go tree.
//! Every input and the resulting `AttnOut` is stored, so each case recomputes
//! the kernel here and compares raw `f32` bits.

use std::path::{Path, PathBuf};

use mantle_attn::{AttnContext, DefaultSoftmaxOp, SoftmaxOp, run_attn_heads};
use mantle_ops::softmax::softmax;
use serde::Deserialize;

#[derive(Deserialize)]
struct Meta {
    cases: Vec<Case>,
    /// Benchmark shapes (head_dim 64 and 128, 16 query heads over 4 KV heads,
    /// 128- and 257-position windows). Go records their outputs too, so they
    /// double as parity cases at realistic sizes.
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
    ops: String,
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
    out: String,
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

/// Custom softmax: the default result scaled by half. Mirrors the Go
/// `scaleSoftmaxOps` fixture op, so a case only matches if the kernel really
/// delegated to this trait object.
struct ScaleSoftmax {
    factor: f32,
    calls: usize,
}

impl SoftmaxOp for ScaleSoftmax {
    fn softmax(&mut self, x: &mut [f32]) {
        self.calls += 1;
        softmax(x);
        for v in x {
            *v *= self.factor;
        }
    }
}

enum Caches<'a> {
    F32(&'a [f32], &'a [f32]),
    F16(&'a [u16], &'a [u16]),
    Q8(&'a [i8], &'a [i8], &'a [f32], &'a [f32]),
}

#[allow(clippy::too_many_arguments)]
fn execute<'a>(
    c: &Case,
    q: &'a [f32],
    caches: Caches<'a>,
    attn_out: &'a mut [f32],
    scores: &mut [f32],
    ops: Option<&mut dyn SoftmaxOp>,
) {
    let (cache_k, cache_v, cache_k16, cache_v16, cache_kq8, cache_vq8, cache_kq8s, cache_vq8s) =
        match caches {
            Caches::F32(k, v) => (Some(k), Some(v), None, None, None, None, None, None),
            Caches::F16(k, v) => (None, None, Some(k), Some(v), None, None, None, None),
            Caches::Q8(k, v, ks, vs) => {
                (None, None, None, None, Some(k), Some(v), Some(ks), Some(vs))
            }
        };
    let mut ctx = AttnContext {
        q,
        cache_k,
        cache_v,
        cache_k16,
        cache_v16,
        cache_kq8,
        cache_vq8,
        cache_kq8s,
        cache_vq8s,
        attn_out,
        ops,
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
    run_attn_heads(&mut ctx, scores, c.rs, c.re);
}

/// Run one case with a scores buffer of `scores_len` values and compare every
/// output bit with Go's.
fn run_case(c: &Case, dir: &Path, scores_len: usize) {
    let q = read_f32(&dir.join(&c.q));
    let mut attn_out = vec![-7.0f32; c.n_head * c.head_dim];
    let mut scores = vec![0.0f32; scores_len];

    match c.dtype.as_str() {
        "f32" => {
            let k = read_f32(&dir.join(c.cache_k.as_deref().unwrap_or("")));
            let v = read_f32(&dir.join(c.cache_v.as_deref().unwrap_or("")));
            run_ops(c, &q, Caches::F32(&k, &v), &mut attn_out, &mut scores);
        }
        "f16" => {
            let k = read_u16(&dir.join(c.cache_k16.as_deref().unwrap_or("")));
            let v = read_u16(&dir.join(c.cache_v16.as_deref().unwrap_or("")));
            run_ops(c, &q, Caches::F16(&k, &v), &mut attn_out, &mut scores);
        }
        "q8" => {
            let k = read_i8(&dir.join(c.cache_kq8.as_deref().unwrap_or("")));
            let v = read_i8(&dir.join(c.cache_vq8.as_deref().unwrap_or("")));
            let ks = read_f32(&dir.join(c.cache_kq8s.as_deref().unwrap_or("")));
            let vs = read_f32(&dir.join(c.cache_vq8s.as_deref().unwrap_or("")));
            run_ops(
                c,
                &q,
                Caches::Q8(&k, &v, &ks, &vs),
                &mut attn_out,
                &mut scores,
            );
        }
        other => panic!("{}: unknown dtype {other}", c.name),
    }

    let want = read_f32(&dir.join(&c.out));
    assert_eq!(attn_out.len(), want.len(), "{}", c.name);
    for (i, (got, expected)) in attn_out.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "{} (scores {scores_len}): mismatch at {i}: got {got} ({:#010x}), want {expected} ({:#010x})",
            c.name,
            got.to_bits(),
            expected.to_bits()
        );
    }
}

fn run_ops(c: &Case, q: &[f32], caches: Caches<'_>, attn_out: &mut [f32], scores: &mut [f32]) {
    match c.ops.as_str() {
        "none" => execute(c, q, caches, attn_out, scores, None),
        "default" => {
            let mut op = DefaultSoftmaxOp;
            execute(c, q, caches, attn_out, scores, Some(&mut op));
        }
        "scale" => {
            let mut op = ScaleSoftmax {
                factor: 0.5,
                calls: 0,
            };
            execute(c, q, caches, attn_out, scores, Some(&mut op));
            assert_eq!(
                op.calls,
                c.re - c.rs,
                "{}: custom softmax must be called once per head",
                c.name
            );
        }
        other => panic!("{}: unknown ops mode {other}", c.name),
    }
}

fn load_meta() -> Option<(Meta, PathBuf)> {
    let dir = fixture_dir();
    let path = dir.join("meta.json");
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; generate with tools/attn-fixtures in the Go reference",
            path.display()
        );
        return None;
    };
    Some((
        serde_json::from_slice(&bytes).expect("parse meta.json"),
        dir,
    ))
}

/// Buffer sizes to run every case at: Go's own, then room for two, three and
/// all heads, so passes of every group size (and groups cut short by the
/// buffer or by `rs..re`) are checked against the same Go output.
fn scores_lens(c: &Case) -> Vec<usize> {
    let win = c.pos - c.start + 1;
    let mut lens = vec![c.scores_len];
    for heads in [2, 3, c.n_head] {
        let len = c.scores_len.max(win * heads);
        if !lens.contains(&len) {
            lens.push(len);
        }
    }
    lens
}

#[test]
fn parity_with_go_fixtures() {
    let Some((meta, dir)) = load_meta() else {
        return;
    };
    assert!(!meta.cases.is_empty());
    for c in &meta.cases {
        for len in scores_lens(c) {
            run_case(c, &dir, len);
        }
    }
}

#[test]
fn parity_with_go_bench_fixtures() {
    let Some((meta, dir)) = load_meta() else {
        return;
    };
    assert!(!meta.benches.is_empty());
    for c in &meta.benches {
        for len in scores_lens(c) {
            run_case(c, &dir, len);
        }
    }
}
