//! Bit-for-bit parity against the Go elementwise and reduction ops.
//!
//! Fixtures are produced by `tools/ops-fixtures` in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/ops-fixtures \
//!     -out /work/apps/mantle/rust/ops/fixtures
//! ```

use mantle_ops as ops;
use serde::Deserialize;
use std::path::{Path, PathBuf};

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
    out: String,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn load_meta(dir: &Path) -> Option<Meta> {
    let path = dir.join("meta.json");
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; generate fixtures with:\n  cd /work/apps/mantle-go && \
             GOEXPERIMENT=simd go run ./tools/ops-fixtures -out {}",
            path.display(),
            dir.display()
        );
        return None;
    };
    Some(serde_json::from_slice(&data).expect("parse meta.json"))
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

fn assert_bit_equal(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut bad = 0usize;
    let mut first = None;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.to_bits() != w.to_bits() {
            if first.is_none() {
                first = Some((i, *g, *w));
            }
            bad += 1;
        }
    }
    if let Some((i, g, w)) = first {
        panic!(
            "{name}: {bad}/{} values differ; first at {i}: \
             rust {g:e} ({:08x}) vs go {w:e} ({:08x})",
            got.len(),
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn run_case(dir: &Path, c: &Case) -> Vec<f32> {
    let read = |name: &str| read_f32(&dir.join(name));
    match c.kind.as_str() {
        "fast_exp" => read(&c.x).into_iter().map(ops::fast_exp).collect(),
        "sigmoid" => read(&c.x).into_iter().map(ops::sigmoid).collect(),
        "silu" => read(&c.x).into_iter().map(ops::silu).collect(),
        "gelu" => read(&c.x).into_iter().map(ops::gelu).collect(),
        "softplus" => read(&c.x).into_iter().map(ops::softplus).collect(),
        "softmax" => {
            let mut x = read(&c.x);
            ops::softmax(&mut x);
            x
        }
        "add" => {
            let mut dst = read(&c.dst);
            let src = read(&c.src);
            ops::add(&mut dst, &src);
            dst
        }
        "add_scaled" => {
            let mut dst = read(&c.dst);
            let src = read(&c.src);
            ops::add_scaled(&mut dst, &src, f32_of(c.scale_bits));
            dst
        }
        "dot" => {
            let a = read(&c.x);
            let b = read(&c.b);
            vec![ops::dot(&a, &b)]
        }
        "rms_norm" => {
            let src = read(&c.src);
            let weight = read(&c.weight);
            let mut dst = vec![0.0f32; src.len()];
            ops::rms_norm(&mut dst, &src, &weight, f32_of(c.eps_bits));
            dst
        }
        "rms_norm_gated" => {
            let src = read(&c.src);
            let gate = read(&c.gate);
            let weight = read(&c.weight);
            let mut dst = vec![0.0f32; src.len()];
            ops::rms_norm_gated(
                &mut dst,
                &src,
                &gate,
                &weight,
                f32_of(c.eps_bits),
                c.norm_before_gate,
            );
            dst
        }
        "layer_norm" => {
            let src = read(&c.src);
            let weight = read(&c.weight);
            let bias = if c.has_bias {
                read(&c.bias)
            } else {
                Vec::new()
            };
            let mut dst = vec![0.0f32; src.len()];
            ops::layer_norm(&src, &mut dst, &weight, &bias, f32_of(c.eps_bits));
            dst
        }
        "rope" => {
            let mut x = read(&c.x);
            let inv_freq = read_f64(&dir.join(&c.inv_freq));
            ops::apply_rope(
                &mut x,
                c.n_head,
                c.head_dim,
                c.pos,
                &inv_freq,
                f32_of(c.attn_scale_bits),
            );
            x
        }
        "silu_vec" => {
            let gate = read(&c.x);
            let mut out = vec![0.0f32; gate.len()];
            ops::silu_vec(&mut out, &gate);
            out
        }
        "gelu_vec" => {
            let gate = read(&c.x);
            let mut out = vec![0.0f32; gate.len()];
            ops::gelu_vec(&mut out, &gate);
            out
        }
        other => panic!("unknown case kind {other}"),
    }
}

#[test]
fn ops_match_go_bit_for_bit() {
    let dir = fixture_dir();
    let Some(meta) = load_meta(&dir) else {
        return;
    };
    assert!(!meta.cases.is_empty(), "no cases in meta.json");
    for c in &meta.cases {
        let got = run_case(&dir, c);
        if c.kind != "dot" {
            assert_eq!(got.len(), c.len, "{}: length", c.name);
        }
        let want = read_f32(&dir.join(&c.out));
        assert_bit_equal(&c.name, &got, &want);
    }
}

#[test]
fn every_kind_is_covered() {
    let dir = fixture_dir();
    let Some(meta) = load_meta(&dir) else {
        return;
    };
    let mut kinds: Vec<&str> = meta.cases.iter().map(|c| c.kind.as_str()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    for kind in [
        "fast_exp",
        "sigmoid",
        "silu",
        "gelu",
        "softplus",
        "softmax",
        "add",
        "add_scaled",
        "dot",
        "rms_norm",
        "rms_norm_gated",
        "layer_norm",
        "rope",
        "silu_vec",
        "gelu_vec",
    ] {
        assert!(kinds.contains(&kind), "missing fixture kind {kind}");
    }
}
