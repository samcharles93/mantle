//! S1 gate: one denoiser evaluation against the HF reference.
//!
//! `oracle/sigma/denoise.py` dumps, from `_denoise_block`: the projected input
//! rows `h`, the encoder output, the conditional logits checksums, `x_cond` and
//! `x_guided`, for a fixed noise state `z`, a fixed gamma and a causally
//! encoded prompt prefix. It runs twice: with the checkpoint's bf16 weights and
//! with every weight widened to f32.
//!
//! The f32 dump is the gate, because that is the numeric contract Mantle
//! implements (`research/looped-and-diffusion.md` 5.8, ADR-011): bf16 weights
//! widened to f32, f32 activations and accumulation, f64 sampler state. Mantle
//! matches it to 2.6e-5 on `x_cond` and agrees on all 32 argmaxes, while the
//! reference's own bf16 run sits 3.1e-2 away from it and already flips one
//! argmax. The bf16 numbers are printed as information: they are the
//! checkpoint's dtype noise, which is what the model card's "degrades on CPU"
//! warning is about.
//!
//! Gated behind `full-parity`: it loads an 8.5 GB container.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::diffusion::Sigma;
use serde::Deserialize;

const MODEL: &str = "Nemotron-Labs-Sigma-distill-spec-3B";

/// Largest `x_cond` difference against the f32 reference. Measured at 2.6e-5
/// absolute (4e-5 relative); the bound leaves room for reduction-order changes
/// without letting a real defect through, which moves it by orders of
/// magnitude.
const X_COND_TOLERANCE: f64 = 1e-4;
/// Same for `x_guided`, which guidance scales by the CFG weight.
const X_GUIDED_TOLERANCE: f64 = 5e-4;
/// Encoder output, relative to the largest |value|. Measured at 4e-6.
const HIDDEN_RELATIVE_TOLERANCE: f64 = 1e-4;
/// Projected input rows are f32 arithmetic on both sides: measured 1.6e-7.
const H_RELATIVE_TOLERANCE: f64 = 1e-6;

#[derive(Deserialize)]
struct RowStats {
    argmax: usize,
    top5: Vec<usize>,
    sum: f64,
    max: f32,
}

#[derive(Deserialize)]
struct Fixture {
    prompt_ids: Vec<i32>,
    rows: usize,
    gamma: f64,
    guidance: f64,
    embed_dim: usize,
    z: Vec<Vec<f64>>,
    h: Vec<Vec<f32>>,
    hidden: Vec<Vec<f32>>,
    logits: Vec<RowStats>,
    x_cond: Vec<Vec<f64>>,
    x_guided: Vec<Vec<f64>>,
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma")
}

fn model_path() -> PathBuf {
    let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string());
    PathBuf::from(dir).join(format!("{MODEL}.mcf"))
}

fn read_fixture(name: &str) -> Option<Fixture> {
    let path = fixture_root().join(name);
    let raw = std::fs::read(&path).ok()?;
    Some(serde_json::from_slice(&raw).expect("fixture json"))
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

fn flatten64(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

/// Largest absolute difference and that difference relative to the largest
/// reference magnitude.
fn worst_delta32(got: &[f32], want: &[f32]) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        worst = worst.max((f64::from(*g) - f64::from(*w)).abs());
        scale = scale.max(f64::from(*w).abs());
    }
    (worst, worst / scale.max(f64::MIN_POSITIVE))
}

fn worst_delta64(got: &[f64], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .fold(0.0f64, |worst, (g, w)| worst.max((g - w).abs()))
}

#[test]
fn one_denoise_step_matches_the_reference() {
    let model = model_path();
    let reference = read_fixture("denoise_fixture_f32.json");
    let Some(reference) = reference else {
        eprintln!(
            "skip: {} absent; see oracle/sigma/denoise.py",
            fixture_root().display()
        );
        return;
    };
    if !model.exists() {
        eprintln!(
            "skip: {} absent; pack it from the checkpoint or see oracle/sigma/README.md",
            model.display()
        );
        return;
    }

    let mut sigma = Sigma::load(&model, 0).expect("load sigma");
    sigma.capture = true;
    assert_eq!(sigma.embed_dim(), reference.embed_dim);
    let rows = reference.rows;
    let vocab = sigma.vocab();

    // Prompt prefix, causally, exactly as the reference's `_encode_clean`.
    sigma
        .model
        .prefill(&reference.prompt_ids)
        .expect("prompt prefill");
    assert_eq!(sigma.model.position(), reference.prompt_ids.len());

    let z: Vec<f64> = reference.z.iter().flatten().copied().collect();
    // Warm the scratch and the weight pages, then time one guided step: this is
    // the unit of cost the sampler pays per NFE.
    sigma.model.reset();
    sigma
        .model
        .prefill(&reference.prompt_ids)
        .expect("prompt prefill");
    sigma
        .denoise(&z, rows, reference.gamma, None, reference.guidance)
        .expect("warmup denoise");
    let started = std::time::Instant::now();
    let out = sigma
        .denoise(&z, rows, reference.gamma, None, reference.guidance)
        .expect("denoise");
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "timing: {:.1} ms per denoiser step at CFG {:.0} ({} NFE), {:.2} ms per NFE, \
         {:.2} ms per row",
        elapsed * 1e3,
        reference.guidance,
        out.nfe,
        elapsed * 1e3 / f64::from(out.nfe),
        elapsed * 1e3 / rows as f64
    );
    assert_eq!(out.nfe, 2, "guidance costs a second pass");

    // Projection plumbing.
    let (worst_h, rel_h) = worst_delta32(&out.h, &flatten(&reference.h));
    // Encoder output, which is the final norm applied to the residual stream.
    let (worst_hidden, rel_hidden) = worst_delta32(&out.hidden, &flatten(&reference.hidden));
    // Embedding-space estimates.
    let worst_cond = worst_delta64(&out.x_cond, &flatten64(&reference.x_cond));
    let worst_guided = worst_delta64(&out.x_guided, &flatten64(&reference.x_guided));

    // Discrete readout: argmax per row, plus its top five.
    let mut argmax_agree = 0usize;
    let mut top5_agree = 0usize;
    let mut worst_max = 0.0f32;
    for (r, stats) in reference.logits.iter().enumerate() {
        let row = &out.logits[r * vocab..(r + 1) * vocab];
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).expect("logit"));
        if order[0] == stats.argmax {
            argmax_agree += 1;
        }
        if order[..5] == stats.top5[..] {
            top5_agree += 1;
        }
        worst_max = worst_max.max((row[stats.argmax] - stats.max).abs());
        let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
        assert!(
            (sum - stats.sum).abs() <= 1e-3 * stats.sum.abs().max(1.0),
            "row {r}: logit sum {sum} against reference {}",
            stats.sum
        );
    }

    let bf16 = read_fixture("denoise_fixture.json");
    let bf16_gap = bf16
        .as_ref()
        .map(|fixture| worst_delta64(&flatten64(&fixture.x_cond), &flatten64(&reference.x_cond)));
    println!(
        "against the f32 reference: h {worst_h:.3e} ({rel_h:.3e}), \
         hidden {worst_hidden:.3e} ({rel_hidden:.3e}), \
         x_cond {worst_cond:.3e}, x_guided {worst_guided:.3e}, \
         argmax {argmax_agree}/{rows}, top5 {top5_agree}/{rows}, \
         max logit {worst_max:.3e}"
    );
    match bf16_gap {
        Some(gap) => println!(
            "reference bf16 weights versus its own f32 run: x_cond {gap:.3e} \
             (Mantle is {:.1}x closer to f32 than that)",
            gap / worst_cond.max(f64::MIN_POSITIVE)
        ),
        None => println!("bf16 reference dump absent; skipping the dtype-noise comparison"),
    }

    assert!(rel_h < H_RELATIVE_TOLERANCE, "h relative {rel_h:.3e}");
    assert!(
        rel_hidden < HIDDEN_RELATIVE_TOLERANCE,
        "hidden relative {rel_hidden:.3e}"
    );
    assert!(
        worst_cond < X_COND_TOLERANCE,
        "x_cond max |delta| {worst_cond:.3e}"
    );
    assert!(
        worst_guided < X_GUIDED_TOLERANCE,
        "x_guided max |delta| {worst_guided:.3e}"
    );
    assert_eq!(argmax_agree, rows, "argmax agreement on the readout");
    assert_eq!(top5_agree, rows, "top five agreement on the readout");
    assert!(worst_max < 1e-2, "max logit delta {worst_max:.3e}");
}

/// The unconditional branch is a block with no prefix, so with no prefix at all
/// the two paths must agree exactly.
#[test]
fn isolated_block_equals_a_prefix_free_block() {
    let model = model_path();
    if !model.exists() {
        eprintln!("skip: {} absent", model.display());
        return;
    }
    let mut sigma = Sigma::load(&model, 0).expect("load sigma");
    let hidden = sigma.model.instance().config.embedding_length;
    let rows: Vec<f32> = (0..32 * hidden)
        .map(|i| ((i as f32) * 0.017).sin() * 0.5)
        .collect();

    // Prefix-free reference: the conditional path with an empty cache.
    let cond = sigma.block_cond(&rows).expect("block cond at position 0");
    let isolated = sigma.block_isolated(&rows).expect("isolated block");
    assert_eq!(cond.len(), isolated.len());
    for (index, (a, b)) in cond.iter().zip(&isolated).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "row value {index}: {a} vs {b}; the isolated branch is not the same op"
        );
    }
    assert_eq!(sigma.model.position(), 0, "a block never commits positions");

    // With a prefix present the isolated branch must ignore it and reproduce
    // the prefix-free result, while the conditional path must change.
    let prompt = [1i32, 1784, 8961, 1307, 5498, 1395];
    sigma.model.prefill(&prompt).expect("prompt");
    assert_eq!(sigma.model.position(), prompt.len());
    let with_prefix = sigma.block_cond(&rows).expect("block cond with prefix");
    let isolated_with_prefix = sigma.block_isolated(&rows).expect("isolated with prefix");
    for (index, (a, b)) in isolated.iter().zip(&isolated_with_prefix).enumerate() {
        let delta = (a - b).abs() / a.abs().max(1.0);
        assert!(
            delta < 1e-4,
            "isolated block under a prefix differs at {index}: {a} vs {b}"
        );
    }
    assert_eq!(
        sigma.model.position(),
        prompt.len(),
        "the isolated branch must restore the caches and leave Pos alone"
    );
    let changed = with_prefix
        .iter()
        .zip(&cond)
        .filter(|(a, b)| (*a - *b).abs() > 1e-3)
        .count();
    assert!(
        changed > with_prefix.len() / 2,
        "the prefix changed only {changed} of {} rows; the block is not reading the cache",
        with_prefix.len()
    );
}
