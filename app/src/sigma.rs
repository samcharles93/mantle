//! Block-diffusion and self-speculative turns for `nemotron_labs_sigma`.
//!
//! The checkpoint's own sampler replaces the token loop, so it is a [`Turns`]
//! implementation rather than a backend session: `mantle run` reaches it
//! through the same path as every other model, including chat and the stats
//! line. Autoregressive mode on a checkpoint that ships `ar_head.weight` stays
//! on the ordinary dense path.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mantle_decoding::gen_config::parse_hf_generation_defaults;
use mantle_decoding::sampler::Sampler;
use mantle_engine::diffusion::{
    GammaBounds, LastStep, SampleConfig, Sampler as DiffSampler, Sigma, SpecConfig,
    SplitMix64Noise, TimeSchedule,
};
use mantle_engine::generate::Stats;
use mantle_engine::multimodal::MediaInput;
use mantle_engine::session::TurnResult;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use mcf::SectionType;

use crate::paths;
use crate::style;
use crate::turn::{Loaded, Ran, Turns, cap_steps, stop_tokens};
use crate::{RunArgs, verify};

/// Which decoder a `nemotron_labs_sigma` checkpoint runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecoderMode {
    /// The dense causal path through `ar_head.weight`.
    Ar,
    /// The block sampler (DDIM, DDPM or the native `fresh_x0`).
    Diffusion,
    /// Self-speculative: the diffusion head drafts, the AR head verifies.
    Spec,
}

/// The diffusion flags of `mantle run`, kept together so the loader takes one
/// value rather than nine.
#[derive(Clone, Debug, Default)]
pub(crate) struct Request {
    pub mode: String,
    pub denoise_steps: Option<usize>,
    pub block_length: Option<usize>,
    pub sampler: Option<String>,
    pub time_schedule: Option<String>,
    pub cfg: Option<f64>,
    pub score_temp: Option<f64>,
    pub last_step: Option<String>,
    pub gamma_bounds: Option<String>,
    pub stop_strings: Vec<String>,
}

impl Request {
    pub(crate) fn from_args(cli: &RunArgs) -> Result<Self, Box<dyn std::error::Error>> {
        let request = Self {
            mode: cli.mode.clone(),
            denoise_steps: cli.denoise_steps,
            block_length: cli.block_length,
            sampler: cli.sampler.clone(),
            time_schedule: cli.time_schedule.clone(),
            cfg: cli.cfg,
            score_temp: cli.score_temp,
            last_step: cli.last_step.clone(),
            gamma_bounds: cli.gamma_bounds.clone(),
            stop_strings: cli.stop_string.clone(),
        };
        request.validate()?;
        Ok(request)
    }

    /// Rejects a value the sampler does not know before a model is loaded.
    fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mode = self.mode.trim().to_ascii_lowercase();
        if !matches!(mode.as_str(), "auto" | "ar" | "diffusion" | "spec") {
            return Err(paths::Usage(format!(
                "--mode must be auto, ar, diffusion or spec, not {}",
                self.mode
            ))
            .into());
        }
        if let Some(sampler) = &self.sampler
            && DiffSampler::parse(sampler).is_none()
        {
            return Err(paths::Usage(format!(
                "--sampler must be ddpm, ddim or fresh_x0, not {sampler}"
            ))
            .into());
        }
        if let Some(schedule) = &self.time_schedule
            && TimeSchedule::parse(schedule).is_none()
        {
            return Err(paths::Usage(format!(
                "--time-schedule must be log_snr or edm_sigma, not {schedule}"
            ))
            .into());
        }
        if let Some(last) = &self.last_step
            && LastStep::parse(last).is_none()
        {
            return Err(
                paths::Usage(format!("--last-step must be argmax or softmax, not {last}")).into(),
            );
        }
        if let Some(bounds) = &self.gamma_bounds
            && GammaBounds::parse(bounds).is_none()
        {
            return Err(paths::Usage(format!(
                "--gamma-bounds must be checkpoint or legacy, not {bounds}"
            ))
            .into());
        }
        Ok(())
    }

    /// Whether any flag that only a diffusion decoder reads was given.
    fn has_sampler_flags(&self) -> bool {
        self.denoise_steps.is_some()
            || self.block_length.is_some()
            || self.sampler.is_some()
            || self.time_schedule.is_some()
            || self.cfg.is_some()
            || self.score_temp.is_some()
            || self.last_step.is_some()
            || self.gamma_bounds.is_some()
            || !self.stop_strings.is_empty()
    }
}

/// Refuses a backend or KV type the diffusion sampler cannot run with. It runs
/// on CPU with an f32 KV cache only, so `auto` resolves to CPU and anything
/// else, including `cuda` from `MANTLE_BACKEND` or the config file, is an error.
fn check_device(backend: &str, cache_type: &str) -> Result<(), paths::Usage> {
    if !matches!(backend, "auto" | "cpu") {
        return Err(paths::Usage(format!(
            "the diffusion sampler runs on CPU only, not {backend}; \
             use --backend cpu or --backend auto"
        )));
    }
    if cache_type != "f32" {
        return Err(paths::Usage(format!(
            "the diffusion sampler keeps an f32 KV cache, not {cache_type}; \
             drop --cache-type or set it to f32"
        )));
    }
    Ok(())
}

/// Loads a `nemotron_labs_sigma` checkpoint for `mantle run`.
///
/// Returns `None` when the ordinary loader should handle the model: any other
/// architecture, or a Sigma checkpoint run in autoregressive mode (which is the
/// shared dense path plus `ar_head.weight`). Refuses `--mode diffusion` and
/// `--mode spec` on anything else, diffusion flags on an autoregressive run,
/// and a backend or KV type the diffusion sampler cannot honour, because
/// silently ignoring any of them would be a wrong answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_load(
    path: &Path,
    request: &Request,
    backend: &str,
    cache_type: &str,
    max_context: Option<usize>,
    policy: verify::VerifyPolicy,
    verify_key: Option<&str>,
    tokenizer_paths: &TokenizerPaths,
    seed: i64,
) -> Result<Option<Loaded>, Box<dyn std::error::Error>> {
    let container = mcf::File::map(path)?;
    verify::verify_for_run(&container, path, policy, verify_key)?;
    let hf_cfg = container
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
        .unwrap_or_default();
    let arch = mantle_engine::loader::open_container(path)?.spec.name;
    if arch != "nemotron_labs_sigma" {
        let mode = request.mode.trim().to_ascii_lowercase();
        if matches!(mode.as_str(), "diffusion" | "spec") {
            return Err(paths::Usage(format!(
                "--mode {mode} needs a nemotron_labs_sigma checkpoint; {} is {arch}",
                path.display()
            ))
            .into());
        }
        if request.has_sampler_flags() {
            return Err(paths::Usage(
                "the diffusion flags (--denoise-steps, --block-length, --sampler, \
                 --time-schedule, --cfg, --score-temp, --last-step, --gamma-bounds, \
                 --stop-string) need a diffusion checkpoint"
                    .to_string(),
            )
            .into());
        }
        return Ok(None);
    }
    let mode = match request.mode.trim().to_ascii_lowercase().as_str() {
        "auto" => DecoderMode::Diffusion,
        "ar" => DecoderMode::Ar,
        "diffusion" => DecoderMode::Diffusion,
        "spec" => DecoderMode::Spec,
        other => {
            return Err(paths::Usage(format!(
                "--mode must be auto, ar, diffusion or spec, not {other}"
            ))
            .into());
        }
    };
    if mode == DecoderMode::Ar {
        let include_ar = serde_json::from_slice::<serde_json::Value>(&hf_cfg)
            .ok()
            .and_then(|json| json.get("include_ar_head").and_then(|v| v.as_bool()))
            .unwrap_or(false);
        if !include_ar {
            return Err(paths::Usage(format!(
                "{} ships diffusion weights only (no ar_head.weight); \
                 run --mode diffusion or --mode spec",
                path.display()
            ))
            .into());
        }
        if request.has_sampler_flags() {
            return Err(paths::Usage(
                "--mode ar ignores the diffusion flags; drop them or use --mode diffusion"
                    .to_string(),
            )
            .into());
        }
        return Ok(None);
    }
    check_device(backend, cache_type)?;

    let (tok_json, tok_cfg) = load_tokenizer_bytes(&container, tokenizer_paths)?;
    let tokenizer = Arc::new(Tokenizer::from_slices(&tok_json, &tok_cfg)?);
    let gen_bytes = container
        .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)?
        .unwrap_or_default();
    let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
    let stops = stop_tokens(&tokenizer, &gen_defaults);

    let sigma = Sigma::load(path, max_context.unwrap_or(0))?;
    let native = sigma.config.native_family == "phased_dmd";
    // The reference defaults a Phased DMD checkpoint's steps to `native_nfe`.
    let steps = request.denoise_steps.unwrap_or(if native {
        sigma.config.native_nfe.max(1)
    } else {
        32
    });
    let block_length = request.block_length.unwrap_or(if native {
        sigma.config.block_size.max(2)
    } else {
        64
    });
    let sampler = match request.sampler.as_deref() {
        Some(text) => DiffSampler::parse(text).expect("validated"),
        None if native => DiffSampler::FreshX0,
        None => DiffSampler::Ddpm,
    };
    let time_schedule = match request.time_schedule.as_deref() {
        Some(text) => TimeSchedule::parse(text).expect("validated"),
        None if native => TimeSchedule::LogSnr,
        None => TimeSchedule::EdmSigma,
    };
    let last_step = match request.last_step.as_deref() {
        Some(text) => LastStep::parse(text).expect("validated"),
        None => LastStep::Argmax,
    };
    let gamma_bounds = match request.gamma_bounds.as_deref() {
        Some(text) => GammaBounds::parse(text).expect("validated"),
        None => GammaBounds::Checkpoint,
    };
    let sample = SampleConfig {
        steps,
        block_length,
        sampler,
        time_schedule,
        cfg: request.cfg.unwrap_or(1.0),
        score_temp: request.score_temp.unwrap_or(1.0),
        last_step,
        gamma_bounds,
        time_rho: 7.0,
    };
    let spec = SpecConfig {
        draft_width: request.block_length.unwrap_or(32),
        diffusion_calls: request.denoise_steps.unwrap_or(1),
        gamma_bounds,
    };
    let context_limit = sigma.model.max_context();
    let driver = SigmaDriver {
        sigma,
        tokenizer: Arc::clone(&tokenizer),
        mode,
        sample,
        spec,
        stop_tokens: stops.clone(),
        stop_strings: request.stop_strings.clone(),
        seed: seed as u64,
        turns: 0,
        context_limit,
        announced: false,
    };
    Ok(Some(Loaded {
        turns: Box::new(driver),
        profile: None,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch: "nemotron_labs_sigma".to_string(),
        path: path.to_path_buf(),
        name: crate::catalog::model_name(path),
        backend: "cpu",
        stop_tokens: stops,
        d1: None,
    }))
}

/// Tokens per `--steps` when it is left at its `-1` default: the reference has
/// no EOS stopping, so an unlimited run would walk the whole context one block
/// at a time.
const DEFAULT_DIFFUSION_TOKENS: usize = 128;

struct SigmaDriver {
    sigma: Sigma,
    tokenizer: Arc<Tokenizer>,
    mode: DecoderMode,
    sample: SampleConfig,
    spec: SpecConfig,
    stop_tokens: Vec<i32>,
    stop_strings: Vec<String>,
    seed: u64,
    turns: u64,
    context_limit: usize,
    announced: bool,
}

/// Buffers raw token bytes until they form valid UTF-8, so a multi-byte
/// character split across tokens is emitted whole.
#[derive(Default)]
struct Utf8Buffer {
    pending: Vec<u8>,
}

impl Utf8Buffer {
    fn push(&mut self, tokenizer: &Tokenizer, id: i32) -> String {
        if let Ok(bytes) = tokenizer.decode_bytes(&[id as u32]) {
            self.pending.extend_from_slice(&bytes);
        }
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let owned = text.to_string();
                self.pending.clear();
                owned
            }
            Err(err) => {
                let valid = err.valid_up_to();
                let owned = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                owned
            }
        }
    }
}

impl Turns for SigmaDriver {
    fn turn(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String> {
        if !media.is_empty() {
            return Err("a diffusion checkpoint cannot take images, video or audio".to_string());
        }
        let prompt_ids: Vec<i32> = self
            .tokenizer
            .encode(prompt)
            .map_err(|err| err.to_string())?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let prompt_len = prompt_ids.len();
        let room = self.context_limit.saturating_sub(prompt_len);
        let requested = if steps < 0 {
            DEFAULT_DIFFUSION_TOKENS.min(room.max(1)) as i64
        } else {
            steps
        };
        let (max_new, capped) = cap_steps(requested, prompt_len, self.context_limit)?;
        let max_new = max_new.max(0) as usize;
        if !self.announced {
            self.announced = true;
            let (gamma_0, gamma_1) = self.sigma.gamma_endpoints(self.sample.gamma_bounds);
            match self.mode {
                DecoderMode::Diffusion => style::notice(&format!(
                    "diffusion: {} steps, block {}, sampler {}, schedule {}, cfg {}, \
                     score temperature {}, gamma bounds {:?} ({gamma_0:.4}, {gamma_1:.4})",
                    self.sample.steps,
                    self.sample.block_length,
                    self.sample.sampler.name(),
                    self.sample.time_schedule.name(),
                    self.sample.cfg,
                    self.sample.score_temp,
                    self.sample.gamma_bounds,
                )),
                DecoderMode::Spec => style::notice(&format!(
                    "self-speculative: draft width {}, {} denoiser call(s) per round, \
                     gamma bounds {:?} ({gamma_0:.4}, {gamma_1:.4})",
                    self.spec.draft_width, self.spec.diffusion_calls, self.spec.gamma_bounds,
                )),
                DecoderMode::Ar => {}
            }
        }
        let started = Instant::now();
        let mut noise = SplitMix64Noise::new(self.seed.wrapping_add(self.turns));
        self.turns += 1;
        let mut generated: Vec<i32> = Vec::with_capacity(max_new);
        let mut text = String::new();
        let mut utf8 = Utf8Buffer::default();
        let mut stopped = false;
        let stop_tokens = self.stop_tokens.clone();
        let stop_strings = self.stop_strings.clone();
        let tokenizer = Arc::clone(&self.tokenizer);
        let mut push = move |block: &[i32],
                             generated: &mut Vec<i32>,
                             text: &mut String,
                             utf8: &mut Utf8Buffer|
              -> bool {
            for &token in block {
                if stop_tokens.contains(&token) {
                    stopped = true;
                    break;
                }
                generated.push(token);
                let piece = utf8.push(&tokenizer, token);
                if !piece.is_empty() {
                    text.push_str(&piece);
                    stream(&piece);
                }
            }
            if !stopped && stop_strings.iter().any(|s| text.contains(s)) {
                stopped = true;
            }
            !stopped && generated.len() < max_new && !cancel.load(Ordering::Relaxed)
        };
        if max_new > 0 {
            match self.mode {
                DecoderMode::Diffusion => {
                    let mut on_block =
                        |block: &[i32]| push(block, &mut generated, &mut text, &mut utf8);
                    let sample = self.sample.clone();
                    let (_, stats) = self
                        .sigma
                        .generate(&prompt_ids, max_new, &sample, &mut noise, &mut on_block)
                        .map_err(|err| err.to_string())?;
                    let elapsed = started.elapsed();
                    let generation = stats.denoise + stats.commit;
                    return Ok(self.ran(
                        prompt_ids,
                        generated,
                        text,
                        steps,
                        capped,
                        Stats {
                            prompt_tokens: prompt_len,
                            tokens_generated: 0,
                            prompt_duration: elapsed.saturating_sub(generation),
                            generation_duration: generation,
                            cancelled: cancel.load(Ordering::Relaxed),
                            spec_rounds: 0,
                            spec_drafted: 0,
                            spec_accepted: 0,
                        },
                    ));
                }
                DecoderMode::Spec => {
                    let mut on_block =
                        |block: &[i32]| push(block, &mut generated, &mut text, &mut utf8);
                    let spec = self.spec.clone();
                    let (_, stats) = self
                        .sigma
                        .generate_speculative(
                            &prompt_ids,
                            max_new,
                            &spec,
                            &mut noise,
                            &mut on_block,
                        )
                        .map_err(|err| err.to_string())?;
                    let elapsed = started.elapsed();
                    let generation = stats.draft + stats.verify;
                    return Ok(self.ran(
                        prompt_ids,
                        generated,
                        text,
                        steps,
                        capped,
                        Stats {
                            prompt_tokens: prompt_len,
                            tokens_generated: 0,
                            prompt_duration: elapsed.saturating_sub(generation),
                            generation_duration: generation,
                            cancelled: cancel.load(Ordering::Relaxed),
                            spec_rounds: stats.rounds,
                            spec_drafted: stats.rounds * spec.draft_width,
                            spec_accepted: stats.accepted,
                        },
                    ));
                }
                DecoderMode::Ar => unreachable!("ar mode loads through the dense loader"),
            }
        }
        Ok(self.ran(prompt_ids, generated, text, steps, capped, Stats::default()))
    }

    fn set_sampler(&mut self, _sampler: Sampler) {
        // The diffusion sampler's own settings come from the flags; token
        // sampling does not apply.
    }

    fn prefill_logits(&mut self, _tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        Err("a diffusion session has no token-logit prefill".to_string())
    }

    fn reset(&mut self) {
        self.sigma.model.reset();
    }

    fn context_limit(&self) -> usize {
        self.context_limit
    }

    fn prefill_fallback(&self) -> Option<String> {
        None
    }
}

impl SigmaDriver {
    #[allow(clippy::too_many_arguments)]
    fn ran(
        &self,
        prompt_ids: Vec<i32>,
        generated: Vec<i32>,
        generated_text: String,
        steps: i64,
        capped: bool,
        mut stats: Stats,
    ) -> Ran {
        let prompt_len = prompt_ids.len();
        stats.tokens_generated = generated.len();
        let mut tokens = prompt_ids;
        tokens.extend_from_slice(&generated);
        Ran {
            result: TurnResult {
                tokens,
                generated_text,
                stats,
            },
            prompt_len,
            steps,
            capped,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/tiny-model/tiny.mcf")
    }

    fn load(mode: &str, backend: &str, cache_type: &str) -> Result<bool, String> {
        let request = Request {
            mode: mode.to_string(),
            ..Request::default()
        };
        try_load(
            &tiny(),
            &request,
            backend,
            cache_type,
            None,
            verify::VerifyPolicy::default(),
            None,
            &TokenizerPaths::default(),
            0,
        )
        .map(|loaded| loaded.is_some())
        .map_err(|err| err.to_string())
    }

    #[test]
    fn diffusion_refuses_a_backend_or_kv_type_it_cannot_honour() {
        for mode in ["auto", "diffusion", "spec"] {
            let err = load(mode, "cuda", "f32").expect_err("cuda must be refused");
            assert!(err.contains("CPU only, not cuda"), "{mode}: {err}");
            for kv in ["f16", "q8"] {
                let err = load(mode, "auto", kv).expect_err("non-f32 KV must be refused");
                assert!(
                    err.contains(&format!("f32 KV cache, not {kv}")),
                    "{mode}: {err}"
                );
            }
        }
    }

    #[test]
    fn diffusion_accepts_cpu_and_auto_with_f32_kv() {
        for backend in ["auto", "cpu"] {
            assert_eq!(check_device(backend, "f32").map_err(|e| e.0), Ok(()));
        }
    }

    #[test]
    fn ar_mode_leaves_backend_and_kv_to_the_dense_loader() {
        // The dense path reads both flags itself, so `--mode ar` must not refuse them.
        assert_eq!(load("ar", "cuda", "q8"), Ok(false));
    }
}
