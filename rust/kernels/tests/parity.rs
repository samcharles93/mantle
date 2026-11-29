//! Bit-for-bit parity against the Go reference kernels.
//!
//! Fixtures are produced by `tools/mcf-fixtures` in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/mcf-fixtures \
//!     -out /work/apps/mantle/rust/fixtures
//! ```

use mantle_kernels::{bf16, quant};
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
    out: String,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures")
}

fn load_meta(dir: &Path) -> Option<Meta> {
    let path = dir.join("meta.json");
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; generate fixtures with:\n  cd /work/apps/mantle-go && \
             GOEXPERIMENT=simd go run ./tools/mcf-fixtures -out {}",
            path.display(),
            dir.display()
        );
        return None;
    };
    Some(serde_json::from_slice(&data).expect("parse meta.json"))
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
            "{name}: {bad}/{} rows differ; first at row {i}: rust {g:e} ({:08x}) vs go {w:e} ({:08x})",
            got.len(),
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn run(dir: &Path, kind: &str, f: impl Fn(&Case) -> Vec<f32>) {
    let Some(meta) = load_meta(dir) else {
        return;
    };
    let cases: Vec<&Case> = meta.cases.iter().filter(|c| c.kind == kind).collect();
    assert!(!cases.is_empty(), "no {kind} cases in meta.json");
    for case in cases {
        let got = f(case);
        let want = read_f32(&dir.join(&case.out));
        assert_bit_equal(&case.name, &got, &want);
    }
}

#[test]
fn bf16_matches_go_bit_for_bit() {
    let dir = fixture_dir();
    run(&dir, "bf16", |c| {
        let raw = read_u16(&dir.join(&c.weights));
        let x = read_f32(&dir.join(&c.x));
        let stride = if c.stride == 0 { c.cols } else { c.stride };
        let mut dst = vec![0.0f32; c.rows];
        bf16::matvec(&mut dst, &raw, stride, c.cols, &x);
        dst
    });
}

#[test]
fn quant_matches_go_bit_for_bit() {
    let dir = fixture_dir();
    run(&dir, "quant_cached", |c| {
        let q = read_i8(&dir.join(&c.q));
        let w_scales = read_f32(&dir.join(&c.w_scales));
        let x_q16 = read_i16(&dir.join(&c.x_q16));
        let x_scales = read_f32(&dir.join(&c.x_scales));
        let qx = quant::QuantVec {
            q16: &x_q16,
            scales: &x_scales,
        };
        let mut dst = vec![0.0f32; c.rows];
        quant::matvec_cached(
            &mut dst,
            &q,
            quant::WScales::F32(&w_scales),
            c.blocks_per_row,
            &qx,
            c.cols,
        );
        dst
    });
}
