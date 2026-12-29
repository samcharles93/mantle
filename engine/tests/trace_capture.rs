//! Gate for the per-token trace sink: `Model::forward_token_with_trace` and
//! [`TraceSink`].

#![cfg(feature = "full-parity")]
//!
//! One recorded forward of `Qwen3-0.6B.k4.mcf` has to satisfy the residual
//! identity the forward pass itself performs, once per layer:
//!
//! ```text
//! (residual_before + attention_output) + ffn_output == post_ffn_hidden
//! ```
//!
//! That composes the two per-branch residual identities — `attention_output +
//! residual_before == residual_after_attention` and `ffn_output +
//! residual_after_attention == residual_after_ffn` — because the middle
//! residual is not a vector the trace emits and the test does not add one. Both
//! wrong-capture variants below show that the composed check still constrains
//! each capture site separately.
//!
//! The check is **exact-bit**, not a tolerance: the test repeats the same two
//! `f32` adds in the forward's operand order and rounding, on a model whose
//! `residual_scale` is 1 (so a branch is added unscaled, not multiplied first)
//! and which does not round activations to BF16. What that leaves unseen:
//! Qwen3 has no post-attention norm and no post-FFN norm, so this gate cannot
//! tell which side of those norms a capture sits on, and it has no MoE, short
//! conv or DeltaNet layer to speak for those branches.

use std::path::Path;

use mantle_engine::forward::Model;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runtime::TraceSink;
use mantle_testkit::model_dir;

const MODEL: &str = "Qwen3-0.6B.k4.mcf";

/// Literal ids, so no tokenizer is involved.
const PROMPT: [i32; 4] = [1000, 2000, 3000, 4000];

/// Per-token trace capture, for one token.
#[derive(Clone, Default)]
struct Recorder {
    /// Index `layer + 1`: `0` is the embedding output.
    hidden: Vec<Vec<f32>>,
    attn: Vec<Vec<f32>>,
    ffn: Vec<Vec<f32>>,
    post_ffn: Vec<Vec<f32>>,
}

impl Recorder {
    fn new(layers: usize) -> Self {
        Self {
            hidden: vec![Vec::new(); layers + 1],
            attn: vec![Vec::new(); layers],
            ffn: vec![Vec::new(); layers],
            post_ffn: vec![Vec::new(); layers],
        }
    }
}

impl TraceSink for Recorder {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        self.hidden[(layer + 1) as usize] = values.to_vec();
    }

    fn attention_output(&mut self, layer: usize, values: &[f32]) {
        self.attn[layer] = values.to_vec();
    }

    fn ffn_output(&mut self, layer: usize, values: &[f32]) {
        self.ffn[layer] = values.to_vec();
    }

    fn post_ffn_hidden(&mut self, layer: usize, values: &[f32]) {
        self.post_ffn[layer] = values.to_vec();
    }
}

fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |acc, v| acc.max(v.abs()))
}

/// One layer's identity: lanes whose bits differ, and the largest absolute
/// difference, for `(before + attn) + ffn` against the post-FFN residual.
fn residual_gap(before: &[f32], attn: &[f32], ffn: &[f32], post_ffn: &[f32]) -> (usize, f32) {
    let mut differing = 0;
    let mut max = 0.0f32;
    for (((b, a), f), p) in before.iter().zip(attn).zip(ffn).zip(post_ffn) {
        let sum = (b + a) + f;
        if sum.to_bits() != p.to_bits() {
            differing += 1;
        }
        max = max.max((sum - p).abs());
    }
    (differing, max)
}

/// The identity for every layer, as report rows. `Err` carries the first
/// violation with the separation measured beside the zero bound.
fn check(rec: &Recorder) -> Result<Vec<String>, String> {
    let mut rows = Vec::with_capacity(rec.attn.len());
    let mut failure = None;
    for layer in 0..rec.attn.len() {
        let (differing, gap) = residual_gap(
            &rec.hidden[layer],
            &rec.attn[layer],
            &rec.ffn[layer],
            &rec.post_ffn[layer],
        );
        rows.push(format!(
            "{layer:>5}  {differing:>4}/{}  {gap:e}  {:.3e}  {:.3e}",
            rec.attn[layer].len(),
            max_abs(&rec.attn[layer]),
            max_abs(&rec.ffn[layer]),
        ));
        if differing != 0 && failure.is_none() {
            failure = Some(format!(
                "layer {layer}: (residual_before + attention_output) + ffn_output != \
                 post_ffn_hidden in {differing}/{} lanes, max|diff| {gap:e} (bound 0), \
                 |attention_output| {:.3e}, |ffn_output| {:.3e}",
                rec.attn[layer].len(),
                max_abs(&rec.attn[layer]),
                max_abs(&rec.ffn[layer]),
            ));
        }
        if rec.post_ffn[layer] != rec.hidden[layer + 1] && failure.is_none() {
            let gap = max_abs(
                &rec.post_ffn[layer]
                    .iter()
                    .zip(&rec.hidden[layer + 1])
                    .map(|(a, b)| a - b)
                    .collect::<Vec<f32>>(),
            );
            failure = Some(format!(
                "layer {layer}: post_ffn_hidden is not the layer output (max|diff| {gap:e})"
            ));
        }
    }
    failure.map_or(Ok(rows), Err)
}

fn record(path: &Path) -> Recorder {
    let instance = load_model(
        path,
        0,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F32,
            ..LoadOptions::default()
        },
    )
    .expect("load model");
    let layers = instance.layers.len();
    let mut model = Model::new(instance).expect("build forward model");
    let mut rec = Recorder::new(layers);
    for &token in &PROMPT {
        model
            .forward_token_with_trace(token, &mut rec)
            .expect("traced forward token");
    }
    rec
}

#[test]
fn trace_captures_satisfy_the_forward_residual_identity() {
    let path = model_dir().join(MODEL);
    if !path.exists() {
        eprintln!(
            "skip: {} not present; set MANTLE_MCF_DIR to the model corpus",
            path.display()
        );
        return;
    }
    let recorder = record(&path);
    let rows = check(&recorder)
        .unwrap_or_else(|err| panic!("correct capture failed its own identity: {err}"));
    println!(
        "{} layers, {} tokens; (residual_before + attention_output) + ffn_output \
         against post_ffn_hidden, exact bits:",
        rows.len(),
        PROMPT.len()
    );
    println!(" layer  differing  max|diff|   |attn_out|  |ffn_out|");
    for row in &rows {
        println!("{row}");
    }

    // Wrong capture 1: the attention branch read after the residual add instead
    // of before it, which is the mistake the capture site can actually make.
    let mut after_add = recorder.clone();
    after_add.attn[0] = after_add.post_ffn[0].clone();
    let err = check(&after_add).expect_err("attention_output taken after the add must fail");
    println!("wrong capture, attention_output = post_ffn_hidden: {err}");

    // Wrong capture 2: the same mistake on the FFN branch.
    let mut after_ffn_add = recorder.clone();
    after_ffn_add.ffn[0] = after_ffn_add.post_ffn[0].clone();
    let err = check(&after_ffn_add).expect_err("ffn_output taken after the add must fail");
    println!("wrong capture, ffn_output = post_ffn_hidden: {err}");

    // Wrong capture 3: every lane of the branch one bit off, which a tolerance
    // a few ULPs wide would absorb and a bit-exact check cannot. One lane alone
    // is not enough: the residual add rounds a single 1-ULP change in a small
    // branch away, so the composed identity cannot see it.
    let mut one_bit = recorder.clone();
    for value in &mut one_bit.attn[0] {
        *value = f32::from_bits(value.to_bits().wrapping_add(1));
    }
    let err = check(&one_bit)
        .expect_err("a one-bit change in every attention_output lane must fail the identity");
    println!("wrong capture, every attention_output[0] lane +1 ULP: {err}");
}
