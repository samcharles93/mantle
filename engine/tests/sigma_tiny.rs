//! Tiny Nemotron-Labs-Sigma gate: the default tier's oracle fixture.
//!
//! `oracle/sigma/tiny.json` and `oracle/sigma/tiny-model/tiny.mcf` come from
//! `gen_tiny.py` (the checkpoint's own modeling code, float32 CPU). The model is
//! a 4-layer random tiny checkpoint, and the fixture pins, through the
//! production loader and production forwards:
//!
//! 1. the spec, the config keys the diffusion side reads, the YaRN factor
//!    override (`max_position_embeddings / original_max`, 8 here against a
//!    nominal 4) and the llama 4 query scale reaching every layer;
//! 2. the causal path: every decoder layer's residual stream, the final normed
//!    hidden state, and the `ar_head` logits and greedy ids;
//! 3. one guided, self-conditioned denoiser call: `h`, the encoder output, the
//!    conditional logits, `cond_mean` and `x_guided`;
//! 4. a two-block DDIM run replayed from its recorded initial noise: gammas,
//!    per-step logits, `x_cond`, `x_guided` and the committed tokens;
//! 5. self-speculative decoding with one and with two denoiser calls per round
//!    produces the model's greedy AR tokens.
//!
//! The discrimination checks at the bottom remove a mechanism and require the
//! fixture to notice: the output prior off, self-conditioning dropped and
//! guidance off each move what the fixture gates by orders of magnitude more
//! than the tolerance.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use mantle_engine::diffusion::{
    DenoiseNeed, DenoiseProgress, GammaBounds, GenerateHooks, InjectedNoise, LastStep, NoiseSource,
    SampleConfig, Sampler, Sigma, SigmaBackend, SpecConfig, SplitMix64Noise, StepObserver,
    TimeSchedule,
};
use mantle_engine::loader::open_container;
use mantle_ops::norm::rms_norm;
use serde::Deserialize;

const TINY: &str = "../oracle/sigma/tiny-model/tiny.mcf";
const FIXTURE: &str = "../oracle/sigma/tiny.json";

/// One tiny f32 forward at 64 wide. Measured on this fixture: per-layer
/// residual 9.5e-7, final hidden 0, `h` 1.4e-6, encoder output 2.1e-6, logits
/// 1.3e-6, `x_cond` 7.8e-8, `x_guided` 1.9e-7. The bounds keep 5x to 10x
/// headroom over the f32 reduction-order noise; the discrimination test below
/// removes a mechanism and moves the same numbers by 1e-2 to 5, four to five
/// orders of magnitude above these bounds.
const RESIDUAL_TOL: f32 = 1e-5;
const HIDDEN_TOL: f32 = 1e-5;
const LOGIT_TOL: f32 = 1e-5;
const X_COND_TOL: f64 = 1e-4;
const X_GUIDED_TOL: f64 = 1e-4;
const H_TOL: f32 = 1e-5;

type Tensor3 = Vec<Vec<Vec<f32>>>;

fn flatten3(rows: &Tensor3) -> Vec<f32> {
    rows.iter()
        .flat_map(|batch| batch.iter())
        .flat_map(|row| row.iter().copied())
        .collect()
}

fn flatten2(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

/// The `count` largest entries of a logit row, in order.
fn top_ids(row: &[f32], count: usize) -> Vec<i32> {
    let mut order: Vec<i32> = (0..row.len() as i32).collect();
    order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
    order.truncate(count);
    order
}

fn max_abs_f64(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max)
}

fn tiny_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(TINY)
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

#[derive(Deserialize)]
struct Config {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    embed_dim: usize,
    block_size: usize,
    gamma_bounds: [f64; 2],
    schedule_parameterization: String,
    include_ar_head: bool,
    rope_factor_nominal: f64,
    original_max_position_embeddings: i64,
    max_position_embeddings: i64,
    llama_4_scaling_beta: f64,
}

#[derive(Deserialize)]
struct LayerCapture {
    input: Tensor3,
    output: Tensor3,
}

#[derive(Deserialize)]
struct ArCase {
    ids: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct ArShort {
    prompt_ids: Vec<i32>,
    ids: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct RowStats {
    argmax: i32,
    top5: Vec<i32>,
    sum: f64,
    max: f32,
}

#[derive(Deserialize)]
struct Estimate {
    sum: f64,
    absmax: f64,
}

#[derive(Deserialize)]
struct DenoiseCase {
    prefix_ids: Vec<i32>,
    rows: usize,
    gamma: f64,
    guidance: f64,
    embed_dim: usize,
    z: Vec<Vec<f64>>,
    x_selfcond: Vec<Vec<f32>>,
    h: Tensor3,
    hidden: Tensor3,
    h_uncond: Tensor3,
    hidden_uncond: Tensor3,
    logits: Vec<RowStats>,
    logits_rows: Vec<Vec<f32>>,
    x_cond: Vec<Vec<f32>>,
    x_guided: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct DdimStep {
    i: usize,
    gamma: f64,
    x_cond: Estimate,
    x_guided: Estimate,
    #[serde(default)]
    logits: Option<Vec<RowStats>>,
    #[serde(default)]
    x_cond_rows: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    x_guided_rows: Option<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
struct DdimBlock {
    index: usize,
    z0: Vec<Vec<f64>>,
    steps: Vec<DdimStep>,
    tokens: Vec<i32>,
}

#[derive(Deserialize)]
struct DdimRun {
    prompt_ids: Vec<i32>,
    steps: usize,
    block_length: usize,
    cfg: f64,
    score_temp: f64,
    embed_dim: usize,
    gamma_bounds: [f64; 2],
    grid: Vec<f64>,
    blocks: Vec<DdimBlock>,
    committed: Vec<i32>,
}

#[derive(Deserialize)]
struct SpecCase {
    diffusion_calls: usize,
    draft_width: usize,
    ids: Vec<i32>,
}

#[derive(Deserialize)]
struct SpecRun {
    cases: Vec<SpecCase>,
}

#[derive(Deserialize)]
struct Fixture {
    config: Config,
    prompt_ids: Vec<i32>,
    layers: Vec<LayerCapture>,
    prompt_hidden: Vec<Vec<f32>>,
    ar: ArCase,
    ar_short: ArShort,
    denoise: DenoiseCase,
    ddim: DdimRun,
    spec: SpecRun,
}

fn fixture() -> Fixture {
    let raw = std::fs::read(fixture_path()).expect("tiny fixture");
    serde_json::from_slice(&raw).expect("tiny fixture json")
}

fn flatten_f64(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

#[test]
fn the_container_carries_the_config_and_the_rope_overrides() {
    let fixture = fixture();
    let path = tiny_path();
    let opened = open_container(&path).expect("open container");
    assert_eq!(opened.spec.name, "nemotron_labs_sigma");
    assert_eq!(opened.config.vocab_size as usize, fixture.config.vocab_size);
    assert_eq!(
        opened.config.num_hidden_layers as usize,
        fixture.config.num_hidden_layers
    );
    assert_eq!(opened.config.head_dim, 16);
    // The YaRN factor is the context ratio (64/8 = 8), never the nominal 4.
    let scaling = mantle_model::rope_scaling_for_config(&opened.config)
        .expect("supported type")
        .expect("yarn scaling");
    let ratio = fixture.config.max_position_embeddings as f64
        / fixture.config.original_max_position_embeddings as f64;
    assert!(
        (scaling.factor - ratio).abs() < 1e-12,
        "factor {} is not the ratio {ratio}",
        scaling.factor
    );
    assert!(
        (scaling.factor - fixture.config.rope_factor_nominal).abs() > 1.0,
        "the fixture cannot tell the ratio from the nominal factor"
    );

    let sigma = Sigma::load(&path, 0).expect("load sigma");
    assert_eq!(sigma.vocab(), fixture.config.vocab_size);
    assert_eq!(sigma.embed_dim(), fixture.config.embed_dim);
    assert_eq!(sigma.config.block_size, fixture.config.block_size);
    assert_eq!(
        sigma.config.schedule_parameterization,
        fixture.config.schedule_parameterization
    );
    assert_eq!(sigma.config.include_ar_head, fixture.config.include_ar_head);
    for (index, expected) in fixture.config.gamma_bounds.iter().enumerate() {
        assert!(
            (sigma.gamma_bounds[index] - expected).abs() < 1e-6,
            "gamma bound {index}: {} vs {expected}",
            sigma.gamma_bounds[index]
        );
    }
    assert_eq!(sigma.model.instance().output.name(), "ar_head.weight");
    for layer in &sigma.model.instance().layers {
        let scale = layer.llama4_query_scale.expect("beta reaches every layer");
        assert!((scale.beta - fixture.config.llama_4_scaling_beta).abs() < 1e-12);
        assert_eq!(
            scale.original_max,
            fixture.config.original_max_position_embeddings
        );
    }
}

#[test]
fn the_causal_path_matches_the_reference_layer_by_layer() {
    let fixture = fixture();
    let sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    let hidden = fixture.config.hidden_size;
    let mut model = sigma.model;
    let layers: Vec<i32> = (0..fixture.config.num_hidden_layers as i32).collect();
    let mut tap_layers = vec![-1i32];
    tap_layers.extend_from_slice(&layers);
    model
        .set_hidden_tap_layers(&tap_layers, fixture.prompt_ids.len())
        .expect("tap layers");
    let _ = model.prefill(&fixture.prompt_ids).expect("prefill prompt");
    let taps = model.hidden_taps();
    assert_eq!(taps.rows(), fixture.prompt_ids.len());
    let mut embedding = Vec::new();
    for row in 0..fixture.prompt_ids.len() {
        embedding.extend_from_slice(taps.row(0, row).expect("embedding tap"));
    }
    let input_delta = max_abs(&embedding, &flatten3(&fixture.layers[0].input));
    assert!(
        input_delta < RESIDUAL_TOL,
        "layer 0 input (the embedding rows) moved by {input_delta:e}"
    );
    let mut worst = 0.0f32;
    for (layer, expected) in fixture.layers.iter().enumerate() {
        let want = flatten3(&expected.output);
        let mut got = Vec::with_capacity(fixture.prompt_ids.len() * hidden);
        let slot = tap_layers
            .iter()
            .position(|&l| l == layer as i32)
            .expect("slot");
        for row in 0..fixture.prompt_ids.len() {
            got.extend_from_slice(taps.row(slot, row).expect("tap row"));
        }
        let delta = max_abs(&got, &want);
        worst = worst.max(delta);
        assert!(
            delta < RESIDUAL_TOL,
            "layer {layer} residual moved by {delta:e} (bound {RESIDUAL_TOL:e})"
        );
    }
    // The final normed hidden state gates the output norm weights.
    let last = fixture.layers.last().expect("a layer");
    let residual = flatten3(&last.output);
    let norm = model
        .instance()
        .head_input
        .norm()
        .expect("the head reads a normed stream");
    let mut normed = vec![0.0f32; residual.len()];
    for row in 0..fixture.prompt_ids.len() {
        let range = row * hidden..(row + 1) * hidden;
        rms_norm(
            &mut normed[range.clone()],
            &residual[range],
            &norm.values,
            model.instance().rms_epsilon,
        );
    }
    let hidden_delta = max_abs(&normed, &flatten2(&fixture.prompt_hidden));
    assert!(
        hidden_delta < HIDDEN_TOL,
        "final hidden moved by {hidden_delta:e}"
    );
    println!(
        "tiny causal: embedding {input_delta:e}, worst residual {worst:e}, \
         final hidden {hidden_delta:e}"
    );
}

#[test]
fn the_ar_head_matches_the_reference_greedy_run() {
    let fixture = fixture();
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    sigma.model.reset();
    let mut logits = Vec::new();
    for &tok in &fixture.prompt_ids {
        logits = sigma.model.forward_token(tok).expect("prompt token");
    }
    let mut ids = Vec::new();
    let mut step_logits = Vec::new();
    for step in 0..fixture.ar.ids.len() {
        let want = &fixture.ar.logits[step];
        let delta = max_abs(&logits, want);
        assert!(
            delta < LOGIT_TOL,
            "AR logits at step {step} moved by {delta:e} (bound {LOGIT_TOL:e})"
        );
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index as i32)
            .expect("vocab");
        ids.push(best);
        step_logits.push(logits.clone());
        if step + 1 < fixture.ar.ids.len() {
            logits = sigma.model.forward_token(best).expect("greedy step");
        }
    }
    assert_eq!(ids, fixture.ar.ids, "greedy AR ids diverged");
    // The short prompt is the speculative decoder's input.
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    sigma.model.reset();
    let mut logits = Vec::new();
    for &tok in &fixture.ar_short.prompt_ids {
        logits = sigma.model.forward_token(tok).expect("short prompt token");
    }
    for (step, want) in fixture.ar_short.logits.iter().enumerate() {
        let delta = max_abs(&logits, want);
        assert!(
            delta < LOGIT_TOL,
            "short AR logits at {step} moved by {delta:e}"
        );
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index as i32)
            .expect("vocab");
        assert_eq!(best, fixture.ar_short.ids[step]);
        if step + 1 < fixture.ar_short.ids.len() {
            logits = sigma.model.forward_token(best).expect("short greedy step");
        }
    }
}

#[test]
fn one_guided_denoise_step_matches_the_reference() {
    let fixture = fixture();
    let case = &fixture.denoise;
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    assert_eq!(sigma.embed_dim(), case.embed_dim);
    sigma.model.reset();
    let _ = sigma.model.prefill(&case.prefix_ids).expect("prefix");
    sigma.capture = true;
    let z = flatten_f64(&case.z);
    let x_sc: Vec<f64> = flatten2(&case.x_selfcond)
        .into_iter()
        .map(f64::from)
        .collect();
    let out = sigma
        .denoise(&z, case.rows, case.gamma, Some(&x_sc), case.guidance)
        .expect("denoise");
    assert_eq!(out.nfe, 2);

    let h_delta = max_abs(&out.h, &flatten3(&case.h));
    let hidden_delta = max_abs(&out.hidden, &flatten3(&case.hidden));
    let want_logits = flatten2(&case.logits_rows);
    let logit_delta = max_abs(&out.logits, &want_logits);
    // The unconditional branch is a prefix-free block over `h_uncond`; its
    // encoder output gates that op on its own, not only through x_guided.
    let h_uncond = flatten3(&case.h_uncond);
    let residual_u = sigma.block_isolated(&h_uncond).expect("isolated block");
    let norm = sigma
        .model
        .instance()
        .head_input
        .norm()
        .expect("normed stream")
        .values
        .clone();
    let width = fixture.config.hidden_size;
    let mut normed_u = vec![0.0f32; residual_u.len()];
    for row in 0..case.rows {
        let range = row * width..(row + 1) * width;
        rms_norm(
            &mut normed_u[range.clone()],
            &residual_u[range],
            &norm,
            sigma.model.instance().rms_epsilon,
        );
    }
    let hidden_uncond_delta = max_abs(&normed_u, &flatten3(&case.hidden_uncond));

    let x_cond_delta = max_abs_f64(&out.x_cond, &flatten_f64_from_f32(&case.x_cond));
    let x_guided_delta = max_abs_f64(&out.x_guided, &flatten_f64_from_f32(&case.x_guided));
    println!(
        "tiny denoise: h {h_delta:e}, hidden {hidden_delta:e}, logits {logit_delta:e}, \
         x_cond {x_cond_delta:e}, x_guided {x_guided_delta:e}, \
         uncond hidden {hidden_uncond_delta:e}"
    );
    assert!(h_delta < H_TOL, "h moved by {h_delta:e}");
    assert!(
        hidden_delta < HIDDEN_TOL,
        "encoder output moved by {hidden_delta:e}"
    );
    assert!(logit_delta < LOGIT_TOL, "logits moved by {logit_delta:e}");
    for (row, (want, stats)) in case.logits_rows.iter().zip(&case.logits).enumerate() {
        let got =
            &out.logits[row * fixture.config.vocab_size..(row + 1) * fixture.config.vocab_size];
        let want_best = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index as i32)
            .expect("vocab");
        assert_eq!(
            want_best, stats.argmax,
            "fixture row {row} disagrees with itself"
        );
        let got_top = top_ids(got, stats.top5.len());
        assert_eq!(got_top[0], stats.argmax, "row {row} readout argmax moved");
        assert_eq!(
            got_top, stats.top5,
            "row {row} top five moved: logits differ by {logit_delta:e} at most"
        );
    }

    assert!(
        x_cond_delta < X_COND_TOL,
        "x_cond moved by {x_cond_delta:e}"
    );
    assert!(
        x_guided_delta < X_GUIDED_TOL,
        "x_guided moved by {x_guided_delta:e}"
    );
}

fn flatten_f64_from_f32(rows: &[Vec<f32>]) -> Vec<f64> {
    rows.iter()
        .flat_map(|row| row.iter().map(|&v| f64::from(v)))
        .collect()
}

struct Recorder {
    seen: Vec<Seen>,
    vocab: usize,
}

struct Seen {
    block: usize,
    step: usize,
    gamma: f64,
    x_cond: Vec<f64>,
    x_guided: Vec<f64>,
    logits: Vec<f32>,
    sums: Vec<f64>,
}

impl StepObserver for Recorder {
    fn on_step(
        &mut self,
        block: usize,
        step: usize,
        gamma: f64,
        out: &mantle_engine::diffusion::Denoise,
        _z: &[f64],
    ) {
        let sums = out
            .logits
            .chunks(self.vocab)
            .map(|row| row.iter().map(|&v| f64::from(v)).sum())
            .collect();
        self.seen.push(Seen {
            block,
            step,
            gamma,
            x_cond: out.x_cond.clone(),
            x_guided: out.x_guided.clone(),
            logits: out.logits.clone(),
            sums,
        });
    }
}

#[test]
fn one_guided_pass_equals_the_two_branch_passes() {
    // The batched pass shares projections between the branches, but each row's
    // arithmetic is its own: the conditional half must match a prefix block and
    // the unconditional half a prefix-free block, bit for bit, or the halves
    // are leaking into each other or sitting at the wrong positions.
    let fixture = fixture();
    let case = &fixture.denoise;
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    sigma.model.reset();
    let _ = sigma.model.prefill(&case.prefix_ids).expect("prefix");
    let h = flatten3(&case.h);
    let h_uncond = flatten3(&case.h_uncond);
    let cond = sigma.block_cond(&h).expect("prefix block");
    let uncond = sigma.block_isolated(&h_uncond).expect("prefix-free block");

    let mut both = h.clone();
    both.extend_from_slice(&h_uncond);
    let guided =
        mantle_engine::prefill::block_guided(&mut sigma.model, &both).expect("guided block");
    assert_eq!(guided.len(), cond.len() + uncond.len());
    let (got_cond, got_uncond) = guided.split_at(cond.len());
    assert_eq!(
        max_abs(got_cond, &cond),
        0.0,
        "conditional half differs from the prefix block"
    );
    assert_eq!(
        max_abs(got_uncond, &uncond),
        0.0,
        "unconditional half differs from the prefix-free block"
    );
    // The two branches really differ here, so equality above is not two
    // copies of one answer.
    assert!(
        max_abs(&cond, &uncond) > 1e-3,
        "the branches did not differ"
    );
    // The unconditional half must not write into the layer caches: a prefix
    // block run after the guided pass still sees the committed prefix.
    let again = sigma.block_cond(&h).expect("prefix block after");
    assert_eq!(
        max_abs(&again, &cond),
        0.0,
        "the guided pass overwrote the committed prefix"
    );
}

#[test]
fn fused_commit_and_denoise_matches_separate_passes_bit_for_bit() {
    use mantle_engine::diffusion::{DenoiseNeed, SigmaBackend};

    let fixture = fixture();
    let case = &fixture.denoise;
    let commit_tokens = &case.prefix_ids[case.prefix_ids.len() / 2..];
    let prefix = &case.prefix_ids[..case.prefix_ids.len() / 2];
    let z = flatten_f64(&case.z);
    let rows = case.z.len();

    for &guidance in &[1.0f64, 3.0] {
        let mut separate = Sigma::load(tiny_path(), 0).expect("load separate");
        separate.model.reset();
        let _ = separate.model.prefill(prefix).expect("prefix");
        separate.encode_clean(commit_tokens).expect("commit");
        let want = separate
            .denoise_step(&z, rows, case.gamma, None, guidance, DenoiseNeed::Logits)
            .expect("separate denoise");
        let after_want = separate
            .denoise_step(&z, rows, case.gamma, None, guidance, DenoiseNeed::Logits)
            .expect("separate follow-up");

        let mut fused = Sigma::load(tiny_path(), 0).expect("load fused");
        fused.model.reset();
        let _ = fused.model.prefill(prefix).expect("prefix");
        let got = fused
            .denoise_step_with_commit(
                commit_tokens,
                &z,
                rows,
                case.gamma,
                None,
                guidance,
                DenoiseNeed::Logits,
            )
            .expect("fused commit+denoise");
        let after_got = fused
            .denoise_step(&z, rows, case.gamma, None, guidance, DenoiseNeed::Logits)
            .expect("fused follow-up");

        // Control without committing `commit_tokens` must diverge.
        let mut control = Sigma::load(tiny_path(), 0).expect("load control");
        control.model.reset();
        let _ = control.model.prefill(prefix).expect("prefix");
        let wrong = control
            .denoise_step(&z, rows, case.gamma, None, guidance, DenoiseNeed::Logits)
            .expect("control denoise");

        assert_eq!(fused.model.position(), separate.model.position());
        assert_eq!(
            max_abs(&got.logits, &want.logits),
            0.0,
            "guidance={guidance}: fused logits differ from separate commit + denoise"
        );
        assert_eq!(
            max_abs(&after_got.logits, &after_want.logits),
            0.0,
            "guidance={guidance}: follow-up denoise differs (commit KV mismatch)"
        );
        assert!(
            max_abs(&wrong.logits, &want.logits) > 1e-2,
            "guidance={guidance}: control without commit must diverge"
        );
    }
}

#[test]
fn sigma_cpu_f16_and_q8_kv_caches_match_f32_committed_tokens() {
    use mantle_engine::kv::KvDtype;

    let fixture = fixture();
    let run = &fixture.ddim;
    let config = SampleConfig {
        steps: run.steps,
        block_length: run.block_length,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: run.cfg,
        score_temp: run.score_temp,
        gamma_bounds: GammaBounds::Checkpoint,
        last_step: LastStep::Argmax,
        self_conditioning: None,
        ..SampleConfig::default()
    };
    let make_noise = || {
        let mut stream = Vec::new();
        for block in &run.blocks {
            stream.extend(flatten_f64(&block.z0));
        }
        InjectedNoise::new(stream)
    };
    let max_new = run.blocks.len() * run.block_length;

    let mut f32_sigma = Sigma::load_with_kv(tiny_path(), 0, KvDtype::F32).expect("load f32");
    let (want_tokens, _) = f32_sigma
        .generate(
            &run.prompt_ids,
            max_new,
            &config,
            &mut make_noise(),
            &mut |_| true,
        )
        .expect("f32 generate");

    for kv in [KvDtype::F16, KvDtype::Q8] {
        let mut sigma = Sigma::load_with_kv(tiny_path(), 0, kv).expect("load kv");
        let (got_tokens, _) = sigma
            .generate(
                &run.prompt_ids,
                max_new,
                &config,
                &mut make_noise(),
                &mut |_| true,
            )
            .expect("kv generate");
        assert_eq!(
            got_tokens, want_tokens,
            "Sigma {kv:?} KV committed tokens diverged from f32"
        );
    }
}

#[test]
fn the_ddim_run_replays_the_reference_from_its_noise() {
    let fixture = fixture();
    let run = &fixture.ddim;
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    assert_eq!(sigma.embed_dim(), run.embed_dim);
    let mut stream = Vec::new();
    for block in &run.blocks {
        stream.extend(flatten_f64(&block.z0));
    }
    let mut noise = InjectedNoise::new(stream);
    let mut recorder = Recorder {
        seen: Vec::new(),
        vocab: fixture.config.vocab_size,
    };
    let config = SampleConfig {
        steps: run.steps,
        block_length: run.block_length,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: run.cfg,
        score_temp: run.score_temp,
        last_step: LastStep::Argmax,
        gamma_bounds: GammaBounds::Checkpoint,
        time_rho: 7.0,
        self_conditioning: None,
    };
    let mut blocks: Vec<Vec<i32>> = Vec::new();
    let (tokens, stats) = sigma
        .generate_with_observer(
            &run.prompt_ids,
            run.committed.len(),
            &config,
            &mut noise,
            &mut |block| {
                blocks.push(block.to_vec());
                true
            },
            &mut recorder,
        )
        .expect("generate");
    assert_eq!(noise.remaining(), 0, "recorded noise not fully consumed");
    assert_eq!(tokens, run.committed, "committed tokens diverged");
    assert_eq!(blocks.len(), run.blocks.len());
    for (index, expected) in run.blocks.iter().enumerate() {
        assert_eq!(
            blocks[index], expected.tokens,
            "block {} tokens",
            expected.index
        );
    }
    assert_eq!(stats.blocks, run.blocks.len());
    assert_eq!(stats.nfe, run.blocks.len() * (run.steps + 1) * 2);

    let (gamma_0, gamma_1) = sigma.gamma_endpoints(GammaBounds::Checkpoint);
    assert!((gamma_0 - run.gamma_bounds[0]).abs() < 1e-12);
    assert!((gamma_1 - run.gamma_bounds[1]).abs() < 1e-12);
    let grid = TimeSchedule::LogSnr.grid(run.steps, gamma_0, gamma_1, 7.0);
    assert_eq!(grid.len(), run.grid.len());
    for (got, want) in grid.iter().zip(&run.grid) {
        assert!((got - want).abs() < 1e-12, "grid {got} vs {want}");
    }

    let mut worst_cond = 0.0f64;
    let mut worst_guided = 0.0f64;
    let mut worst_logits = 0.0f32;
    for block in &run.blocks {
        for step in &block.steps {
            let seen = recorder
                .seen
                .iter()
                .find(|seen| seen.block == block.index && seen.step == step.i)
                .unwrap_or_else(|| panic!("block {} step {} not evaluated", block.index, step.i));
            assert!((seen.gamma - step.gamma).abs() < 1e-12);
            let cond_rel =
                (seen.x_cond.iter().sum::<f64>() - step.x_cond.sum).abs() / step.x_cond.absmax;
            let guided_rel = (seen.x_guided.iter().sum::<f64>() - step.x_guided.sum).abs()
                / step.x_guided.absmax;
            if block.index == 0 {
                let want_cond = step.x_cond_rows.as_ref().expect("block 0 rows");
                let want_guided = step.x_guided_rows.as_ref().expect("block 0 rows");
                worst_cond =
                    worst_cond.max(max_abs_f64(&seen.x_cond, &flatten_f64_from_f32(want_cond)));
                worst_guided = worst_guided.max(max_abs_f64(
                    &seen.x_guided,
                    &flatten_f64_from_f32(want_guided),
                ));
                let want_logits = step.logits.as_ref().expect("block 0 logits");
                for (row, want) in want_logits.iter().enumerate() {
                    let base = row * fixture.config.vocab_size;
                    let got = &seen.logits[base..base + fixture.config.vocab_size];
                    let best = got
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(index, _)| index as i32)
                        .expect("vocab");
                    assert_eq!(
                        best, want.argmax,
                        "block 0 step {} row {row} argmax",
                        step.i
                    );
                    worst_logits = worst_logits.max(
                        (seen.sums[row] as f32 - want.sum as f32).abs()
                            / (want.sum.abs().max(1.0) as f32),
                    );
                    assert!(
                        (got[want.argmax as usize] - want.max).abs()
                            <= 1e-2 * want.max.abs().max(1.0),
                        "block 0 step {} row {row} max {} vs {}",
                        step.i,
                        got[want.argmax as usize],
                        want.max
                    );
                }
            } else {
                assert!(
                    cond_rel < 1e3 && guided_rel < 1e3,
                    "block {} step {} estimates diverged",
                    block.index,
                    step.i
                );
            }
        }
    }
    assert!(
        worst_cond < X_COND_TOL,
        "block 0 x_cond moved by {worst_cond:e}"
    );
    assert!(
        worst_guided < X_GUIDED_TOL,
        "block 0 x_guided moved by {worst_guided:e}"
    );
    assert!(
        worst_logits < 1e-2,
        "block 0 logit sums moved by {worst_logits:e}"
    );
    println!(
        "tiny ddim: x_cond {worst_cond:e}, x_guided {worst_guided:e}, logit sums {worst_logits:e}"
    );
}

#[test]
fn speculative_decoding_produces_the_greedy_ar_tokens() {
    let fixture = fixture();
    for case in &fixture.spec.cases {
        let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
        let config = SpecConfig {
            draft_width: case.draft_width,
            diffusion_calls: case.diffusion_calls,
            gamma_bounds: GammaBounds::Checkpoint,
        };
        let mut noise = SplitMix64Noise::new(20261217 + case.diffusion_calls as u64);
        let (tokens, stats) = sigma
            .generate_speculative(
                &fixture.ar_short.prompt_ids,
                case.ids.len(),
                &config,
                &mut noise,
                &mut |_| true,
            )
            .expect("speculative");
        assert_eq!(
            tokens, fixture.ar_short.ids,
            "speculative output with {} denoiser call(s) is not the greedy AR output",
            case.diffusion_calls
        );
        assert_eq!(tokens, case.ids, "reference speculative output differed");
        assert_eq!(stats.committed, tokens.len());
        assert!(stats.rounds >= 1);
    }
}

#[test]
fn the_sampler_contract_refuses_untrained_grids() {
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    // The tiny checkpoint is not distilled, so `fresh_x0` is refused and any
    // positive step count runs.
    let base = SampleConfig {
        steps: 4,
        block_length: 8,
        ..SampleConfig::default()
    };
    assert!(sigma.resolve_config(&base).is_ok());
    let fresh = SampleConfig {
        sampler: Sampler::FreshX0,
        ..base.clone()
    };
    assert!(
        sigma.resolve_config(&fresh).is_err(),
        "fresh_x0 is native only"
    );
    let zero = SampleConfig {
        steps: 0,
        ..base.clone()
    };
    assert!(sigma.resolve_config(&zero).is_err(), "zero steps");
    let wide = SampleConfig {
        block_length: 4096,
        ..base.clone()
    };
    assert!(sigma.resolve_config(&wide).is_err(), "block past max_batch");

    // A Phased DMD checkpoint accepts exactly its own `native_nfe`, the
    // reference's default and only allowed value.
    sigma.config.native_family = "phased_dmd".to_string();
    sigma.config.native_nfe = 2;
    let native = SampleConfig {
        steps: 2,
        sampler: Sampler::FreshX0,
        ..base.clone()
    };
    assert!(
        sigma.resolve_config(&native).is_ok(),
        "the native step count is accepted"
    );
    for wrong in [1usize, 3] {
        let config = SampleConfig {
            steps: wrong,
            ..native.clone()
        };
        let err = sigma
            .resolve_config(&config)
            .expect_err("an untrained phase endpoint is refused")
            .to_string();
        assert!(
            err.contains("steps=2"),
            "the error names the contract: {err}"
        );
    }
}

#[test]
fn the_fixture_notices_a_removed_mechanism() {
    let fixture = fixture();
    let case = &fixture.denoise;
    let z = flatten_f64(&case.z);
    let x_sc: Vec<f64> = flatten2(&case.x_selfcond)
        .into_iter()
        .map(f64::from)
        .collect();
    let want_logits = flatten2(&case.logits_rows);
    let run = |setup: &dyn Fn(&mut Sigma), x: Option<&[f64]>, guidance: f64| {
        let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
        sigma.model.reset();
        let _ = sigma.model.prefill(&case.prefix_ids).expect("prefix");
        setup(&mut sigma);
        sigma
            .denoise(&z, case.rows, case.gamma, x, guidance)
            .expect("denoise")
    };

    // Output prior off: the logits lose the (alpha / sigma^2) z @ E^T term.
    let no_prior = run(
        &|sigma| sigma.config.replaid_disable_output_prior = true,
        Some(&x_sc),
        case.guidance,
    );
    let prior_shift = max_abs(&no_prior.logits, &want_logits);
    assert!(
        prior_shift > 100.0 * LOGIT_TOL,
        "the fixture cannot gate the output prior: {prior_shift:e}"
    );

    // Self-conditioning dropped: the conditional branch loses the h_sc term.
    let no_selfcond = run(&|_| {}, None, case.guidance);
    let selfcond_shift = max_abs_f64(
        &no_selfcond
            .logits
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
        &want_logits
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
    );
    assert!(
        selfcond_shift > 100.0 * f64::from(LOGIT_TOL),
        "the fixture cannot gate self-conditioning: {selfcond_shift:e}"
    );

    // Guidance off: x_cond stays, x_guided loses the (w-1)(x_cond - x_uncond)
    // extrapolation, so the guided estimate moves by far more than tolerance.
    let unguided = run(&|_| {}, Some(&x_sc), 1.0);
    let want_cond = flatten_f64_from_f32(&case.x_cond);
    let want_guided = flatten_f64_from_f32(&case.x_guided);
    let cond_unchanged = max_abs_f64(&unguided.x_cond, &want_cond);
    let guided_shift = max_abs_f64(&unguided.x_guided, &want_guided);
    assert!(
        cond_unchanged < X_COND_TOL,
        "guidance must not touch the conditional mean: {cond_unchanged:e}"
    );
    assert!(
        guided_shift > 100.0 * X_GUIDED_TOL,
        "the fixture cannot gate guidance: {guided_shift:e}"
    );
    println!(
        "discrimination: prior {prior_shift:e} logits, self-conditioning {selfcond_shift:e} \
         logits, guidance {guided_shift:e} on x_guided against bounds {LOGIT_TOL:e} and \
         {X_GUIDED_TOL:e}"
    );
}

#[test]
fn per_nfe_cancellation_and_progress_work_in_diffusion() {
    let fixture = fixture();
    let prompt = &fixture.ddim.prompt_ids;
    let config = SampleConfig {
        steps: 3,
        block_length: 4,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: 1.0,
        score_temp: 1.0,
        last_step: LastStep::Argmax,
        gamma_bounds: GammaBounds::Checkpoint,
        time_rho: 7.0,
        self_conditioning: None,
    };

    // Uncancelled baseline: 2 blocks * (3 + 1) = 8 progress steps.
    let mut baseline = Sigma::load(tiny_path(), 0).expect("load sigma");
    let mut seen: Vec<DenoiseProgress> = Vec::new();
    let mut noise = SplitMix64Noise::new(42);
    let mut on_progress = |p: DenoiseProgress| seen.push(p);
    let mut hooks = GenerateHooks {
        cancel: None,
        on_progress: Some(&mut on_progress),
    };
    let (full_tokens, full_stats) = baseline
        .generate_with_hooks(prompt, 8, &config, &mut noise, &mut |_| true, &mut hooks)
        .expect("baseline generate");
    assert_eq!(full_tokens.len(), 8);
    assert_eq!(full_stats.blocks, 2);
    assert!(!full_stats.cancelled);
    assert!(
        full_stats.prompt_duration > Duration::ZERO,
        "fresh prompt encode should record positive prompt_duration"
    );
    assert_eq!(
        seen.len(),
        8,
        "expected 2 blocks * 4 steps = 8 progress calls"
    );
    for (idx, p) in seen.iter().enumerate() {
        assert_eq!(p.block_index, idx / 4);
        assert_eq!(p.step, idx % 4);
        assert_eq!(p.total_steps, 4);
        assert_eq!(p.mode, "diffusion");
    }

    // Cancel mid-way through block 1 (step 2 of 4): block 0 tokens must be
    // returned intact, block 1 aborted before readout, and KV cache consistent.
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    let cancel = AtomicBool::new(false);
    let mut progress_count = 0usize;
    let mut on_progress = |p: DenoiseProgress| {
        progress_count += 1;
        if p.block_index == 1 && p.step == 2 {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let mut hooks = GenerateHooks {
        cancel: Some(&cancel),
        on_progress: Some(&mut on_progress),
    };
    let mut noise = SplitMix64Noise::new(42);
    let (partial_tokens, partial_stats) = sigma
        .generate_with_hooks(prompt, 8, &config, &mut noise, &mut |_| true, &mut hooks)
        .expect("cancelled generate");
    assert!(partial_stats.cancelled);
    assert_eq!(partial_stats.blocks, 1);
    assert_eq!(partial_tokens, full_tokens[..4]);
    assert_eq!(
        progress_count, 7,
        "4 steps in block 0 + steps 0,1,2 in block 1"
    );
    assert_eq!(
        partial_stats.nfe, 6,
        "4 NFE in block 0 + 2 NFE in block 1 before step 2 was aborted"
    );
    assert_eq!(sigma.cached_tokens().len(), sigma.model.position());

    // Pre-cancelled flag aborts immediately with zero NFEs and zero tokens.
    let pre_cancel = AtomicBool::new(true);
    let mut hooks = GenerateHooks {
        cancel: Some(&pre_cancel),
        on_progress: None,
    };
    let mut noise = SplitMix64Noise::new(42);
    let (empty, empty_stats) = sigma
        .generate_with_hooks(prompt, 8, &config, &mut noise, &mut |_| true, &mut hooks)
        .expect("pre-cancelled generate");
    assert!(empty.is_empty());
    assert!(empty_stats.cancelled);
    assert_eq!(empty_stats.nfe, 0);
}

#[test]
fn per_nfe_cancellation_and_progress_work_in_speculative() {
    let fixture = fixture();
    let prompt = &fixture.ar_short.prompt_ids;
    let config = SpecConfig {
        draft_width: 4,
        diffusion_calls: 2,
        gamma_bounds: GammaBounds::Checkpoint,
    };

    let mut baseline = Sigma::load(tiny_path(), 0).expect("load sigma");
    let mut events: Vec<DenoiseProgress> = Vec::new();
    let mut on_progress = |p: DenoiseProgress| events.push(p);
    let mut hooks = GenerateHooks {
        cancel: None,
        on_progress: Some(&mut on_progress),
    };
    let mut noise = SplitMix64Noise::new(99);
    let (full_tokens, full_stats) = baseline
        .generate_speculative_with_hooks(prompt, 6, &config, &mut noise, &mut |_| true, &mut hooks)
        .expect("baseline spec");
    assert_eq!(full_tokens, fixture.ar_short.ids[..6]);
    assert!(!full_stats.cancelled);
    assert!(full_stats.prompt_duration > Duration::ZERO);
    // Each round emits `diffusion_calls` spec_draft steps followed by 1 spec_verify step.
    assert_eq!(events.len(), full_stats.rounds * 3);
    for r in 0..full_stats.rounds {
        assert_eq!(
            events[r * 3],
            DenoiseProgress {
                block_index: r,
                step: 0,
                total_steps: 2,
                mode: "spec_draft",
            }
        );
        assert_eq!(
            events[r * 3 + 1],
            DenoiseProgress {
                block_index: r,
                step: 1,
                total_steps: 2,
                mode: "spec_draft",
            }
        );
        assert_eq!(
            events[r * 3 + 2],
            DenoiseProgress {
                block_index: r,
                step: 0,
                total_steps: 1,
                mode: "spec_verify",
            }
        );
    }

    // Cancel during draft step 1 of round 1 (after round 0 committed).
    assert!(
        full_stats.rounds >= 2,
        "need at least 2 rounds to cancel mid-round 1"
    );
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    let cancel = AtomicBool::new(false);
    let mut on_progress = |p: DenoiseProgress| {
        if p.block_index == 1 && p.mode == "spec_draft" && p.step == 1 {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let mut hooks = GenerateHooks {
        cancel: Some(&cancel),
        on_progress: Some(&mut on_progress),
    };
    let mut noise = SplitMix64Noise::new(99);
    let (partial_tokens, partial_stats) = sigma
        .generate_speculative_with_hooks(prompt, 6, &config, &mut noise, &mut |_| true, &mut hooks)
        .expect("cancelled spec");
    assert!(partial_stats.cancelled);
    assert_eq!(partial_stats.rounds, 1);
    assert!(!partial_tokens.is_empty());
    assert!(partial_tokens.len() < full_tokens.len());
    assert_eq!(partial_tokens, full_tokens[..partial_tokens.len()]);
    assert_eq!(sigma.cached_tokens().len(), sigma.model.position());
}

#[test]
fn multi_turn_prefix_kv_reuse_matches_fresh_reset_in_diffusion_and_spec() {
    let fixture = fixture();
    let prompt1 = &fixture.ddim.prompt_ids;
    let config = SampleConfig {
        steps: 3,
        block_length: 4,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: 2.0,
        score_temp: 1.0,
        last_step: LastStep::Argmax,
        gamma_bounds: GammaBounds::Checkpoint,
        time_rho: 7.0,
        self_conditioning: None,
    };

    // --- Diffusion multi-turn reuse ---
    let mut reused = Sigma::load(tiny_path(), 0).expect("load sigma");
    let mut noise1 = SplitMix64Noise::new(101);
    // Generate 2 blocks so block 0 is committed into KV cache.
    let (turn1_tokens, stats1) = reused
        .generate(prompt1, 8, &config, &mut noise1, &mut |_| true)
        .expect("turn 1");
    assert_eq!(turn1_tokens.len(), 8);
    assert!(stats1.prompt_duration > Duration::ZERO);
    // prompt1 + block 0 (4 tokens) are committed; block 1 broke before commit.
    assert_eq!(reused.cached_tokens().len(), prompt1.len() + 4);
    assert_eq!(reused.model.position(), prompt1.len() + 4);

    // Turn 2 extends prompt1 + turn1_tokens + 2 new user tokens.
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&turn1_tokens);
    prompt2.extend_from_slice(&[3, 7]);
    let mut noise2_reused = SplitMix64Noise::new(202);
    let (turn2_reused, stats2_reused) = reused
        .generate(&prompt2, 8, &config, &mut noise2_reused, &mut |_| true)
        .expect("turn 2 reused");
    assert!(stats2_reused.prompt_duration > Duration::ZERO);

    // Fresh reset baseline on prompt2 with identical noise must be bit-identical.
    let mut fresh = Sigma::load(tiny_path(), 0).expect("load sigma");
    fresh.reset();
    assert!(fresh.cached_tokens().is_empty());
    assert_eq!(fresh.model.position(), 0);
    let mut noise2_fresh = SplitMix64Noise::new(202);
    let (turn2_fresh, _) = fresh
        .generate(&prompt2, 8, &config, &mut noise2_fresh, &mut |_| true)
        .expect("turn 2 fresh");
    assert_eq!(
        turn2_reused, turn2_fresh,
        "prefix KV reuse diverged from fresh reset on turn 2"
    );

    // Re-running an exact prefix already in KV cache encodes zero delta tokens.
    let cached_prefix: Vec<i32> = reused.cached_tokens().to_vec();
    let mut noise_exact_a = SplitMix64Noise::new(303);
    let (exact_reused, exact_stats) = reused
        .generate(&cached_prefix, 4, &config, &mut noise_exact_a, &mut |_| {
            true
        })
        .expect("exact prefix reuse");
    assert_eq!(
        exact_stats.prompt_duration,
        Duration::ZERO,
        "zero delta tokens should take zero prompt_duration"
    );
    fresh.reset();
    let mut noise_exact_b = SplitMix64Noise::new(303);
    let (exact_fresh, _) = fresh
        .generate(&cached_prefix, 4, &config, &mut noise_exact_b, &mut |_| {
            true
        })
        .expect("exact prefix fresh");
    assert_eq!(exact_reused, exact_fresh);

    // Diverging prompt sharing only the first 2 tokens rewinds cleanly.
    let mut prompt3 = prompt1[..2].to_vec();
    prompt3.extend_from_slice(&[5, 9, 11]);
    let mut noise3_a = SplitMix64Noise::new(404);
    let (div_reused, _) = reused
        .generate(&prompt3, 4, &config, &mut noise3_a, &mut |_| true)
        .expect("diverging prefix reuse");
    fresh.reset();
    let mut noise3_b = SplitMix64Noise::new(404);
    let (div_fresh, _) = fresh
        .generate(&prompt3, 4, &config, &mut noise3_b, &mut |_| true)
        .expect("diverging prefix fresh");
    assert_eq!(div_reused, div_fresh);

    // External `model.reset()` tampering must be detected cleanly without corruption.
    reused.model.reset();
    let mut noise4_a = SplitMix64Noise::new(505);
    let (after_tamper, _) = reused
        .generate(&prompt3, 4, &config, &mut noise4_a, &mut |_| true)
        .expect("after external reset");
    fresh.reset();
    let mut noise4_b = SplitMix64Noise::new(505);
    let (after_fresh, _) = fresh
        .generate(&prompt3, 4, &config, &mut noise4_b, &mut |_| true)
        .expect("after fresh reset");
    assert_eq!(after_tamper, after_fresh);

    // --- Self-speculative multi-turn reuse + boxed SigmaSession parity ---
    let spec_cfg = SpecConfig {
        draft_width: 4,
        diffusion_calls: 1,
        gamma_bounds: GammaBounds::Checkpoint,
    };
    let mut session = Sigma::from_backend(Box::new(Sigma::load(tiny_path(), 0).expect("load")));
    let sp1 = &fixture.ar_short.prompt_ids;
    let mut sn1 = SplitMix64Noise::new(606);
    let (s_turn1, _) = session
        .generate_speculative(sp1, 4, &spec_cfg, &mut sn1, &mut |_| true)
        .expect("spec turn 1");
    assert_eq!(s_turn1, fixture.ar_short.ids[..4]);

    let mut sp2 = sp1.clone();
    sp2.extend_from_slice(&s_turn1);
    sp2.extend_from_slice(&[2, 6]);
    let mut sn2_a = SplitMix64Noise::new(707);
    let (s_turn2_reused, _) = session
        .generate_speculative(&sp2, 6, &spec_cfg, &mut sn2_a, &mut |_| true)
        .expect("spec turn 2 reused");

    let mut fresh_spec = Sigma::load(tiny_path(), 0).expect("load");
    let mut sn2_b = SplitMix64Noise::new(707);
    let (s_turn2_fresh, _) = fresh_spec
        .generate_speculative(&sp2, 6, &spec_cfg, &mut sn2_b, &mut |_| true)
        .expect("spec turn 2 fresh");
    assert_eq!(
        s_turn2_reused, s_turn2_fresh,
        "speculative prefix KV reuse diverged from fresh reset"
    );

    // Exact same prompt on a second speculative turn rewinds 1 token for next_ar.
    let mut sn3_a = SplitMix64Noise::new(808);
    let (s_same_reused, _) = session
        .generate_speculative(&sp2, 4, &spec_cfg, &mut sn3_a, &mut |_| true)
        .expect("spec same prompt reused");
    assert_eq!(s_same_reused, s_turn2_fresh[..4]);

    session.reset();
    assert!(session.cached_tokens().is_empty());
}

#[test]
fn self_conditioning_override_disables_self_conditioning() {
    let fixture = fixture();
    let prompt = &fixture.ddim.prompt_ids;
    let vocab = fixture.config.vocab_size;

    let base_cfg = SampleConfig {
        steps: 3,
        block_length: 4,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: 1.0,
        score_temp: 1.0,
        last_step: LastStep::Argmax,
        gamma_bounds: GammaBounds::Checkpoint,
        time_rho: 7.0,
        self_conditioning: None,
    };
    let sc_off_cfg = SampleConfig {
        self_conditioning: Some(false),
        ..base_cfg.clone()
    };

    // Run 1: default (checkpoint has replaid_selfcond = true).
    let mut sigma_on = Sigma::load(tiny_path(), 0).expect("load sigma");
    assert!(sigma_on.config.replaid_selfcond);
    let mut rec_on = Recorder {
        seen: Vec::new(),
        vocab,
    };
    let mut n1 = SplitMix64Noise::new(1337);
    let (_tok_on, _) = sigma_on
        .generate_with_observer(prompt, 4, &base_cfg, &mut n1, &mut |_| true, &mut rec_on)
        .expect("sc on");

    // Run 2: SampleConfig::self_conditioning = Some(false) on the same checkpoint.
    let mut sigma_off = Sigma::load(tiny_path(), 0).expect("load sigma");
    let mut rec_off = Recorder {
        seen: Vec::new(),
        vocab,
    };
    let mut n2 = SplitMix64Noise::new(1337);
    let (tok_off, _) = sigma_off
        .generate_with_observer(prompt, 4, &sc_off_cfg, &mut n2, &mut |_| true, &mut rec_off)
        .expect("sc off");

    // Run 3: explicitly mutating checkpoint config `replaid_selfcond = false`.
    let mut sigma_cfg_off = Sigma::load(tiny_path(), 0).expect("load sigma");
    sigma_cfg_off.config.replaid_selfcond = false;
    let mut rec_cfg_off = Recorder {
        seen: Vec::new(),
        vocab,
    };
    let mut n3 = SplitMix64Noise::new(1337);
    let (tok_cfg_off, _) = sigma_cfg_off
        .generate_with_observer(
            prompt,
            4,
            &base_cfg,
            &mut n3,
            &mut |_| true,
            &mut rec_cfg_off,
        )
        .expect("cfg sc off");

    // Step 0 has no prior self-conditioning estimate in either run, so logits match.
    assert_eq!(
        max_abs(&rec_on.seen[0].logits, &rec_off.seen[0].logits),
        0.0
    );

    // Step 1+ must diverge significantly when self-conditioning is turned off.
    let step1_shift = max_abs(&rec_on.seen[1].logits, &rec_off.seen[1].logits);
    assert!(
        step1_shift > 1e-2,
        "self_conditioning: Some(false) had no effect on step 1 logits ({step1_shift:e})"
    );

    // `self_conditioning: Some(false)` must match `config.replaid_selfcond = false` bit-for-bit.
    assert_eq!(tok_off, tok_cfg_off);
    for (a, b) in rec_off.seen.iter().zip(&rec_cfg_off.seen) {
        assert_eq!(max_abs(&a.logits, &b.logits), 0.0);
    }
}

#[test]
fn final_step_readout_skips_softmax_e_and_guidance_with_identical_tokens() {
    let fixture = fixture();
    let prompt = &fixture.ddim.prompt_ids;
    let vocab = fixture.config.vocab_size;

    // Direct `DenoiseNeed::ReadoutLogits` check: conditional branch only
    // (`nfe == 1`), no `x_cond`/`x_guided`, and conditional logits bit-identical
    // to `DenoiseNeed::Logits` even when CFG is active.
    let case = &fixture.denoise;
    let z = flatten_f64(&case.z);
    let x_sc: Vec<f64> = flatten2(&case.x_selfcond)
        .into_iter()
        .map(f64::from)
        .collect();
    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    let _ = sigma.model.prefill(&case.prefix_ids).expect("prefix");
    let full = sigma
        .denoise_step(
            &z,
            case.rows,
            case.gamma,
            Some(&x_sc),
            case.guidance,
            DenoiseNeed::Logits,
        )
        .expect("full denoise");
    let readout_only = sigma
        .denoise_step(
            &z,
            case.rows,
            case.gamma,
            Some(&x_sc),
            case.guidance,
            DenoiseNeed::ReadoutLogits,
        )
        .expect("readout-only denoise");
    assert_eq!(full.nfe, 2);
    assert_eq!(readout_only.nfe, 1);
    assert!(readout_only.x_cond.is_empty());
    assert!(readout_only.x_guided.is_empty());
    assert!(readout_only.argmax.is_empty());
    assert_eq!(
        max_abs(&full.logits, &readout_only.logits),
        0.0,
        "ReadoutLogits conditional logits differed from full Logits"
    );

    // End-to-end `LastStep::Softmax` and `LastStep::Argmax` with CFG > 1:
    // without an observer the final step skips CFG and `softmax_e` (saving 1
    // NFE per block) while committing the exact same tokens.
    for last_step in [LastStep::Argmax, LastStep::Softmax] {
        let cfg = SampleConfig {
            steps: 3,
            block_length: 4,
            sampler: Sampler::Ddim,
            time_schedule: TimeSchedule::LogSnr,
            cfg: 2.5,
            score_temp: 1.0,
            last_step,
            gamma_bounds: GammaBounds::Checkpoint,
            time_rho: 7.0,
            self_conditioning: None,
        };
        let mut s_fast = Sigma::load(tiny_path(), 0).expect("load");
        let mut n_fast = SplitMix64Noise::new(4242);
        let (tok_fast, stats_fast) = s_fast
            .generate(prompt, 8, &cfg, &mut n_fast, &mut |_| true)
            .expect("fast generate");

        let mut s_obs = Sigma::load(tiny_path(), 0).expect("load");
        let mut n_obs = SplitMix64Noise::new(4242);
        let mut rec = Recorder {
            seen: Vec::new(),
            vocab,
        };
        let (tok_obs, stats_obs) = s_obs
            .generate_with_observer(prompt, 8, &cfg, &mut n_obs, &mut |_| true, &mut rec)
            .expect("observed generate");

        assert_eq!(
            tok_fast, tok_obs,
            "{last_step:?} readout tokens diverged when skipping final softmax_e"
        );
        // 2 blocks * (3 guided steps * 2 NFE + 1 unguided readout step * 1 NFE) = 14
        // vs 2 blocks * 4 steps * 2 NFE = 16 with observer.
        assert_eq!(stats_fast.nfe, 14, "{last_step:?} should save 1 NFE/block");
        assert_eq!(stats_obs.nfe, 16);
    }
}

#[test]
fn reused_scratch_and_side_caches_do_not_leak_across_steps_or_shapes() {
    let fixture = fixture();
    let case = &fixture.denoise;
    let ed = fixture.config.embed_dim;
    let hidden = fixture.config.hidden_size;

    let mut reused = Sigma::load(tiny_path(), 0).expect("load sigma");
    let _ = reused.model.prefill(&case.prefix_ids).expect("prefix");

    // Exercise varying row counts (4 -> 2 -> 6 -> 4) across Mean, Logits,
    // ReadoutLogits, Argmax, and both guided and isolated blocks so any stale
    // tail in `SigmaScratch` or `Model::isolated_caches` would show up.
    let mut rng = SplitMix64Noise::new(9001);
    for &(rows, gamma, guidance, need) in &[
        (4usize, 2.0, 2.0, DenoiseNeed::Mean),
        (2, -1.5, 2.5, DenoiseNeed::Logits),
        (6, 0.5, 1.0, DenoiseNeed::ReadoutLogits),
        (3, -3.0, 2.0, DenoiseNeed::Argmax),
        (4, -0.8, 3.0, DenoiseNeed::Logits),
    ] {
        let mut z = vec![0.0f64; rows * ed];
        rng.fill_normal(&mut z);
        let got = reused
            .denoise_step(&z, rows, gamma, None, guidance, need)
            .expect("reused denoise");

        let mut fresh = Sigma::load(tiny_path(), 0).expect("load fresh");
        let _ = fresh.model.prefill(&case.prefix_ids).expect("fresh prefix");
        let want = fresh
            .denoise_step(&z, rows, gamma, None, guidance, need)
            .expect("fresh denoise");

        assert_eq!(got.nfe, want.nfe);
        assert_eq!(got.argmax, want.argmax);
        assert_eq!(got.logits.len(), want.logits.len());
        assert_eq!(got.x_cond.len(), want.x_cond.len());
        assert_eq!(got.x_guided.len(), want.x_guided.len());
        if !got.logits.is_empty() {
            assert_eq!(max_abs(&got.logits, &want.logits), 0.0);
        }
        if !got.x_cond.is_empty() {
            assert_eq!(max_abs_f64(&got.x_cond, &want.x_cond), 0.0);
            assert_eq!(max_abs_f64(&got.x_guided, &want.x_guided), 0.0);
        }

        // Also check `block_without_prefix` directly across changing widths.
        let h_rows: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let iso_reused = reused.block_isolated(&h_rows).expect("reused isolated");
        let iso_fresh = fresh.block_isolated(&h_rows).expect("fresh isolated");
        assert_eq!(
            max_abs(&iso_reused, &iso_fresh),
            0.0,
            "isolated side cache leaked stale state at rows={rows}"
        );
    }
}

#[test]
fn broadcast_time_embedding_matches_identical_rows() {
    // With identical noise rows `z` and no self-conditioning, every row of the
    // projected input `h` must be bit-identical (confirming the single-row
    // gamma projection broadcasts cleanly across the whole block).
    let fixture = fixture();
    let case = &fixture.denoise;
    let ed = fixture.config.embed_dim;
    let hidden = fixture.config.hidden_size;
    let rows = 5usize;
    let row_z = &case.z[0];
    let z: Vec<f64> = (0..rows).flat_map(|_| row_z.iter().copied()).collect();
    assert_eq!(z.len(), rows * ed);

    let mut sigma = Sigma::load(tiny_path(), 0).expect("load sigma");
    let _ = sigma.model.prefill(&case.prefix_ids).expect("prefix");
    sigma.capture = true;
    let out = sigma
        .denoise(&z, rows, case.gamma, None, 1.0)
        .expect("denoise");
    let first = &out.h[..hidden];
    for r in 1..rows {
        let got = &out.h[r * hidden..(r + 1) * hidden];
        assert!(
            first
                .iter()
                .zip(got)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "broadcast time embedding differed on row {r}"
        );
    }
}
