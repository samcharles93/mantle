//! Block-diffusion and self-speculative turns for `nemotron_labs_sigma`.
//!
//! The checkpoint's own sampler replaces the token loop, so it is a [`Turns`]
//! implementation rather than a backend session: `mantle run` and `mantle serve`
//! reach it through the same path as every other model, including chat and the
//! stats line. Autoregressive mode on a checkpoint that ships `ar_head.weight`
//! stays on the ordinary dense path.

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use mantle_app::stops::stop_tokens_for_resolved;
use mantle_decoding::gen_config::{GenDefaults, parse_hf_generation_defaults};
use mantle_decoding::sampler::Sampler;
use mantle_engine::diffusion::{
    DenoiseProgress, GammaBounds, GenerateHooks, LastStep, SampleConfig, Sampler as DiffSampler,
    Sigma, SigmaConfig, SigmaSession, SpecConfig, SplitMix64Noise, TimeSchedule,
};
use mantle_engine::generate::Stats;
use mantle_engine::multimodal::MediaInput;
use mantle_engine::session::TurnResult;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_source};
use mcf::SectionType;

use crate::paths;
use crate::style::{self, StopMatcher};
use crate::turn::{Loaded, ProfileReport, Ran, Turns, cap_steps};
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

/// Sigma-specific keys read from `generation_config.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Deserialize)]
pub(crate) struct SigmaGenConfig {
    #[serde(default)]
    pub decoding: Option<String>,
    #[serde(default)]
    pub draft_width: Option<usize>,
    #[serde(default)]
    pub diffusion_calls_per_round: Option<usize>,
    #[serde(default)]
    pub self_conditioning: Option<serde_json::Value>,
}

impl SigmaGenConfig {
    pub(crate) fn parse(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            return Self::default();
        }
        serde_json::from_slice(bytes).unwrap_or_default()
    }

    pub(crate) fn self_conditioning_flag(&self) -> Option<bool> {
        match self.self_conditioning.as_ref()? {
            serde_json::Value::Bool(flag) => Some(*flag),
            serde_json::Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
                "off" | "false" | "no" | "0" => Some(false),
                "on" | "true" | "yes" | "1" => Some(true),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Shared diffusion CLI flags flattened into subcommands that load Sigma
/// checkpoints (`serve`, `benchmark`).
#[derive(Clone, clap::Args, Debug)]
pub(crate) struct SigmaArgs {
    /// Decoder mode: `auto`, `ar`, `diffusion` or `spec`
    #[arg(long = "mode", default_value = "auto", value_name = "MODE")]
    pub mode: String,

    /// Sampler (denoising) steps per diffusion block; NFE per block is steps +
    /// 1, doubled with CFG. In `spec` mode this is the denoiser calls per round
    #[arg(long = "denoise-steps", visible_aliases = ["sampler-steps"], value_name = "N")]
    pub denoise_steps: Option<usize>,

    /// Tokens decoded per block; in `spec` mode the draft width
    #[arg(long = "block-length", value_name = "N")]
    pub block_length: Option<usize>,

    /// Diffusion transition: `ddpm`, `ddim` or `fresh_x0`
    #[arg(long = "sampler", value_name = "SAMPLER")]
    pub sampler: Option<String>,

    /// Gamma grid: `log_snr` or `edm_sigma`
    #[arg(long = "time-schedule", value_name = "GRID")]
    pub time_schedule: Option<String>,

    /// Classifier-free guidance weight; 1 disables the second pass
    #[arg(long = "cfg", value_name = "W")]
    pub cfg: Option<f64>,

    /// Score temperature: divides epsilon; 1 is off
    #[arg(long = "score-temp", value_name = "T")]
    pub score_temp: Option<f64>,

    /// Final readout of a diffusion block: `argmax` or `softmax`
    #[arg(long = "last-step", value_name = "READOUT")]
    pub last_step: Option<String>,

    /// Gamma endpoints: `checkpoint` (the stored values) or `legacy` (-3, 6)
    #[arg(long = "gamma-bounds", value_name = "BOUNDS")]
    pub gamma_bounds: Option<String>,
}

/// The diffusion flags of `mantle run`, kept together so the loader takes one
/// value rather than ten.
#[derive(Clone, Debug)]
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
    pub show_progress: bool,
    pub profile: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            mode: "auto".to_string(),
            denoise_steps: None,
            block_length: None,
            sampler: None,
            time_schedule: None,
            cfg: None,
            score_temp: None,
            last_step: None,
            gamma_bounds: None,
            stop_strings: Vec::new(),
            show_progress: true,
            profile: false,
        }
    }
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
            show_progress: true,
            profile: false,
        };
        request.validate()?;
        Ok(request)
    }

    pub(crate) fn from_sigma_args(
        args: &SigmaArgs,
        show_progress: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let request = Self {
            mode: args.mode.clone(),
            denoise_steps: args.denoise_steps,
            block_length: args.block_length,
            sampler: args.sampler.clone(),
            time_schedule: args.time_schedule.clone(),
            cfg: args.cfg,
            score_temp: args.score_temp,
            last_step: args.last_step.clone(),
            gamma_bounds: args.gamma_bounds.clone(),
            stop_strings: Vec::new(),
            show_progress,
            profile: false,
        };
        request.validate()?;
        Ok(request)
    }

    /// Rejects a value the sampler does not know before a model is loaded.
    pub(crate) fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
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

/// Resolves `--mode` against the checkpoint's config and `generation_config.json`.
pub(crate) fn resolve_mode(
    requested: &str,
    cfg: &SigmaConfig,
    gen_cfg: &SigmaGenConfig,
) -> Result<DecoderMode, paths::Usage> {
    match requested.trim().to_ascii_lowercase().as_str() {
        "auto" => {
            let prefers_spec = cfg.include_ar_head
                && (gen_cfg.decoding.as_deref() == Some("self_speculative")
                    || cfg.native_family == "phased_dmd");
            Ok(if prefers_spec {
                DecoderMode::Spec
            } else {
                DecoderMode::Diffusion
            })
        }
        "ar" => Ok(DecoderMode::Ar),
        "diffusion" => Ok(DecoderMode::Diffusion),
        "spec" => Ok(DecoderMode::Spec),
        other => Err(paths::Usage(format!(
            "--mode must be auto, ar, diffusion or spec, not {other}"
        ))),
    }
}

/// Default classifier-free guidance weight for non-Phased-DMD checkpoints.
fn default_cfg(steps: usize) -> f64 {
    if steps >= 8 { 3.0 } else { 2.0 }
}

/// Step-adaptive score temperature for non-Phased-DMD checkpoints.
fn default_score_temp(steps: usize) -> f64 {
    if steps >= 24 {
        0.3
    } else if steps >= 12 {
        0.4
    } else if steps >= 6 {
        0.6
    } else {
        0.8
    }
}

/// Resolves diffusion and self-speculative configs from CLI flags, checkpoint
/// `config.json`, and `generation_config.json`.
/// Default CPU self-speculative draft width. On CPU, verify cost scales with
/// rows while accepted length stays near 2-3 tokens per round; width 8 runs
/// ~3x faster than 32 on Sigma-distill-spec-3B. Explicit `--block-length`
/// always overrides this cap, and CUDA keeps the checkpoint width.
const CPU_SPEC_DRAFT_WIDTH: usize = 8;

fn backend_spec_draft_width(request: &Request, base_width: usize, is_cpu: bool) -> usize {
    if is_cpu && request.block_length.is_none() {
        base_width.min(CPU_SPEC_DRAFT_WIDTH)
    } else {
        base_width
    }
}

pub(crate) fn resolve_configs(
    request: &Request,
    cfg: &SigmaConfig,
    gen_cfg: &SigmaGenConfig,
) -> (SampleConfig, SpecConfig) {
    let native = cfg.native_family == "phased_dmd";
    // The reference defaults a Phased DMD checkpoint's steps to `native_nfe`.
    let steps = request
        .denoise_steps
        .unwrap_or(if native { cfg.native_nfe.max(1) } else { 32 });
    let block_length = request.block_length.unwrap_or(cfg.block_size.max(2));
    let sampler = match request.sampler.as_deref() {
        Some(text) => DiffSampler::parse(text).expect("validated"),
        None if native => DiffSampler::FreshX0,
        None => DiffSampler::Ddim,
    };
    let time_schedule = match request.time_schedule.as_deref() {
        Some(text) => TimeSchedule::parse(text).expect("validated"),
        None => TimeSchedule::LogSnr,
    };
    let last_step = match request.last_step.as_deref() {
        Some(text) => LastStep::parse(text).expect("validated"),
        None => LastStep::Argmax,
    };
    let gamma_bounds = match request.gamma_bounds.as_deref() {
        Some(text) => GammaBounds::parse(text).expect("validated"),
        None => GammaBounds::Checkpoint,
    };
    let cfg_weight = request
        .cfg
        .unwrap_or(if native { 1.0 } else { default_cfg(steps) });
    let score_temp = request.score_temp.unwrap_or(if native {
        1.0
    } else {
        default_score_temp(steps)
    });
    let self_conditioning = gen_cfg
        .self_conditioning_flag()
        .or_else(|| native.then_some(false));
    let sample = SampleConfig {
        steps,
        block_length,
        sampler,
        time_schedule,
        cfg: cfg_weight,
        score_temp,
        last_step,
        gamma_bounds,
        time_rho: 7.0,
        self_conditioning,
    };
    let spec = SpecConfig {
        draft_width: request
            .block_length
            .or(gen_cfg.draft_width)
            .unwrap_or(cfg.block_size.max(2)),
        diffusion_calls: request
            .denoise_steps
            .or(gen_cfg.diffusion_calls_per_round)
            .unwrap_or(1),
        gamma_bounds,
    };
    (sample, spec)
}

/// Concrete backend loaded for a Sigma checkpoint, shared by `run`, `serve` and
/// `benchmark`.
pub(crate) enum LoadedSigmaBackend {
    Cpu(Box<Sigma>),
    #[cfg(feature = "cuda")]
    Cuda(Box<mantle_cuda::DeviceSigma>),
}

impl LoadedSigmaBackend {
    pub(crate) fn backend_name(&self) -> &'static str {
        match self {
            Self::Cpu(_) => "cpu",
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => "cuda",
        }
    }

    pub(crate) fn into_session(self) -> SigmaSession {
        match self {
            Self::Cpu(sigma) => sigma.into_boxed_session(),
            #[cfg(feature = "cuda")]
            Self::Cuda(dev) => dev.into_session(),
        }
    }
}

/// Everything a caller (CLI turn driver or benchmark) needs after loading a
/// Sigma checkpoint.
pub(crate) struct PreparedSigma {
    pub backend: LoadedSigmaBackend,
    pub kv_label: &'static str,
    pub profile: Option<ProfileReport>,
    pub tokenizer: Arc<Tokenizer>,
    pub gen_defaults: GenDefaults,
    pub tok_cfg: Vec<u8>,
    pub hf_cfg: Vec<u8>,
    pub stop_tokens: Vec<i32>,
    pub mode: DecoderMode,
    pub sample: SampleConfig,
    pub spec: SpecConfig,
}

#[cfg(feature = "cuda")]
fn load_cuda_sigma(
    path: &Path,
    request: &Request,
    cache_type: &str,
    max_context: Option<usize>,
    no_swa: bool,
) -> Result<mantle_cuda::DeviceSigma, mantle_cuda::DeviceError> {
    use mantle_cuda::{Cuda, DeviceError, DeviceOptions, DeviceSigma, MmaTerms};
    let cuda = Cuda::new().map_err(DeviceError::Cuda)?;
    let options = DeviceOptions {
        max_context: match max_context {
            None | Some(0) => usize::MAX,
            Some(context) => context,
        },
        kv_type: crate::device_kv_type(crate::kv_dtype(cache_type), cache_type == "fp4"),
        disable_swa: no_swa,
        fit_context: max_context
            .is_none()
            .then_some(crate::fit::MIN_FITTED_CONTEXT),
        mma_terms: MmaTerms::from_env_value(std::env::var("MANTLE_CUDA_MMA_TERMS").ok().as_deref()),
        profile: request.profile,
        ..DeviceOptions::default()
    };
    DeviceSigma::load(cuda, path, &options)
}

fn validate_device_request(backend: &str, cache_type: &str) -> Result<String, paths::Usage> {
    let backend_norm = backend.trim().to_ascii_lowercase();
    if !matches!(backend_norm.as_str(), "auto" | "cpu" | "cuda") {
        return Err(paths::Usage(format!(
            "--backend must be auto, cpu or cuda, not {backend}"
        )));
    }
    if backend_norm == "cpu" && !matches!(cache_type, "f32" | "f16" | "q8") {
        return Err(paths::Usage(format!(
            "CPU diffusion supports f32, f16 or q8 KV cache, not {cache_type}; \
             set --cache-type to f32/f16/q8 or use --backend cuda"
        )));
    }
    Ok(backend_norm)
}

/// CPU KV cache dtype for the diffusion path. `q8` is the default, matching
/// the `--cache-type` CLI default and `crate::kv_dtype`: empty and unknown
/// spellings fall back to it, and only explicit `f32`/`f16` override it.
fn parse_cpu_sigma_kv(cache_type: &str) -> (mantle_engine::kv::KvDtype, &'static str) {
    match cache_type.trim().to_ascii_lowercase().as_str() {
        "f32" => (mantle_engine::kv::KvDtype::F32, "f32"),
        "f16" => (mantle_engine::kv::KvDtype::F16, "f16"),
        _ => (mantle_engine::kv::KvDtype::Q8, "q8"),
    }
}

#[cfg(any(feature = "cuda", test))]
fn auto_cpu_fallback_notice(cache_type: &str, err_text: &str) -> String {
    let (_, kv_label) = parse_cpu_sigma_kv(cache_type);
    if kv_label != "q8" {
        format!("backend auto: using CPU with {kv_label} KV ({err_text})")
    } else {
        format!("backend auto: using CPU ({err_text})")
    }
}

#[allow(clippy::too_many_arguments)]
fn load_backend(
    path: &Path,
    request: &Request,
    backend: &str,
    cache_type: &str,
    max_context: Option<usize>,
    no_swa: bool,
    show_plan: bool,
) -> Result<(LoadedSigmaBackend, &'static str, Option<ProfileReport>), Box<dyn std::error::Error>> {
    let backend_norm = validate_device_request(backend, cache_type)?;
    if backend_norm == "cpu" {
        let (kv_dtype, kv_label) = parse_cpu_sigma_kv(cache_type);
        let sigma = Sigma::load_with_kv(path, max_context.unwrap_or(0), kv_dtype)?;
        return Ok((LoadedSigmaBackend::Cpu(Box::new(sigma)), kv_label, None));
    }

    #[cfg(feature = "cuda")]
    {
        use mantle_cuda::{DeviceError, DeviceKvType};
        match load_cuda_sigma(path, request, cache_type, max_context, no_swa) {
            Ok(dev) => {
                let report = dev.residency();
                if let Some(requested) = report.requested_context {
                    style::notice(&crate::fit::lowered_notice(report.context, requested));
                }
                if let Some(notice) = crate::fit::clamped_notice(max_context, report.context) {
                    style::notice(&notice);
                }
                if show_plan {
                    style::notice(&crate::fit::cuda_plan(report, None));
                }
                let kv_label = match dev.kv_type() {
                    DeviceKvType::Q8 => "q8",
                    DeviceKvType::F16 => "f16",
                    DeviceKvType::Fp4 => "fp4",
                };
                let profile_report = dev
                    .model()
                    .profile_handle()
                    .map(|handle| Box::new(move || handle.report()) as ProfileReport);
                return Ok((
                    LoadedSigmaBackend::Cuda(Box::new(dev)),
                    kv_label,
                    profile_report,
                ));
            }
            Err(DeviceError::Load(err)) => return Err(Box::new(err)),
            Err(err) if backend_norm == "cuda" => {
                if matches!(err, DeviceError::InsufficientVram { .. }) {
                    return Err(format!(
                        "{err}; quantize to k4/nq4 with `mantle quantize` to fit in VRAM, \
                         or use --backend cpu"
                    )
                    .into());
                }
                return Err(Box::new(err));
            }
            Err(err) => {
                let notice = match err {
                    DeviceError::InsufficientVram { .. } => format!(
                        "backend auto: using CPU ({err}); quantize to k4/nq4 with \
                         `mantle quantize` to fit in VRAM"
                    ),
                    other => auto_cpu_fallback_notice(cache_type, &other.to_string()),
                };
                style::notice(&notice);
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (request, no_swa, show_plan);
        if backend_norm == "cuda" {
            return Err("this binary was built without CUDA (cargo build --features cuda)".into());
        }
        style::notice("backend auto: this build has no CUDA (just build-cuda); running on the CPU");
    }

    let (kv_dtype, kv_label) = parse_cpu_sigma_kv(cache_type);
    let sigma = Sigma::load_with_kv(path, max_context.unwrap_or(0), kv_dtype)?;
    Ok((LoadedSigmaBackend::Cpu(Box::new(sigma)), kv_label, None))
}

/// Loads a `nemotron_labs_sigma` checkpoint when requested in diffusion or
/// self-speculative mode, returning `Ok(None)` when the dense AR loader should
/// handle it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_prepared(
    path: &Path,
    request: &Request,
    backend: &str,
    cache_type: &str,
    max_context: Option<usize>,
    no_swa: bool,
    profile: bool,
    show_plan: bool,
    policy: verify::VerifyPolicy,
    verify_key: Option<&str>,
    tokenizer_paths: &TokenizerPaths,
    chat_template: Option<&str>,
) -> Result<Option<PreparedSigma>, Box<dyn std::error::Error>> {
    let container = mcf::ContainerSet::map(path)?;
    verify::verify_for_run(&container, path, policy, verify_key)?;
    let hf_cfg = container
        .primary()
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

    let sigma_cfg = SigmaConfig::from_json(&hf_cfg)?;
    let gen_bytes = container
        .primary()
        .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)?
        .unwrap_or_default();
    let sigma_gen = SigmaGenConfig::parse(&gen_bytes);
    let mode = resolve_mode(&request.mode, &sigma_cfg, &sigma_gen)?;
    if mode == DecoderMode::Ar {
        if !sigma_cfg.include_ar_head {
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
    validate_device_request(backend, cache_type)?;

    let source = load_tokenizer_source(container.primary(), tokenizer_paths)?;
    let tok_cfg = source.tokenizer_config().to_vec();
    let tokenizer = Arc::new(Tokenizer::from_source(&source)?);
    let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
    let stop_tokens = stop_tokens_for_resolved(
        &tokenizer,
        &gen_defaults,
        &tok_cfg,
        &hf_cfg,
        &arch,
        chat_template,
    );

    let effective_request = if profile && !request.profile {
        Request {
            profile: true,
            ..request.clone()
        }
    } else {
        request.clone()
    };
    let (loaded_backend, kv_label, profile_report) = load_backend(
        path,
        &effective_request,
        backend,
        cache_type,
        max_context,
        no_swa,
        show_plan,
    )?;
    let (sample, mut spec) = resolve_configs(request, &sigma_cfg, &sigma_gen);
    spec.draft_width = backend_spec_draft_width(
        request,
        spec.draft_width,
        matches!(loaded_backend, LoadedSigmaBackend::Cpu(_)),
    );

    Ok(Some(PreparedSigma {
        backend: loaded_backend,
        kv_label,
        profile: profile_report,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        stop_tokens,
        mode,
        sample,
        spec,
    }))
}

/// Loads a `nemotron_labs_sigma` checkpoint for `mantle run` / `mantle serve`.
///
/// Returns `None` when the ordinary loader should handle the model: any other
/// architecture, or a Sigma checkpoint run in autoregressive mode (which is the
/// shared dense path plus `ar_head.weight`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_load(
    path: &Path,
    request: &Request,
    backend: &str,
    cache_type: &str,
    max_context: Option<usize>,
    no_swa: bool,
    profile: bool,
    show_plan: bool,
    policy: verify::VerifyPolicy,
    verify_key: Option<&str>,
    tokenizer_paths: &TokenizerPaths,
    chat_template: Option<&str>,
    seed: i64,
) -> Result<Option<Loaded>, Box<dyn std::error::Error>> {
    let Some(prepared) = load_prepared(
        path,
        request,
        backend,
        cache_type,
        max_context,
        no_swa,
        profile,
        show_plan,
        policy,
        verify_key,
        tokenizer_paths,
        chat_template,
    )?
    else {
        return Ok(None);
    };
    let backend_name = prepared.backend.backend_name();
    let session = prepared.backend.into_session();
    let context_limit = session.max_seq_len();
    let driver = SigmaDriver {
        session,
        tokenizer: Arc::clone(&prepared.tokenizer),
        mode: prepared.mode,
        sample: prepared.sample,
        spec: prepared.spec,
        stop_tokens: prepared.stop_tokens.clone(),
        stop_strings: request.stop_strings.clone(),
        seed: seed as u64,
        turns: 0,
        context_limit,
        backend: backend_name,
        kv_label: prepared.kv_label,
        show_progress: request.show_progress,
        announced: false,
    };
    Ok(Some(Loaded {
        turns: Box::new(driver),
        profile: prepared.profile,
        tokenizer: prepared.tokenizer,
        gen_defaults: prepared.gen_defaults,
        tok_cfg: prepared.tok_cfg,
        hf_cfg: prepared.hf_cfg,
        arch: "nemotron_labs_sigma".to_string(),
        path: path.to_path_buf(),
        name: crate::catalog::model_name(path),
        backend: backend_name,
        stop_tokens: prepared.stop_tokens,
        draft_model: None,
        specache: None,
        residency: None,
        d1: None,
    }))
}

/// Minimum interval between TTY progress redraws so fast CUDA steps stay quiet.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(50);

struct SigmaDriver {
    session: SigmaSession,
    tokenizer: Arc<Tokenizer>,
    mode: DecoderMode,
    sample: SampleConfig,
    spec: SpecConfig,
    stop_tokens: Vec<i32>,
    stop_strings: Vec<String>,
    seed: u64,
    turns: u64,
    context_limit: usize,
    backend: &'static str,
    kv_label: &'static str,
    show_progress: bool,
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

/// RAII guard that erases any active TTY progress line on drop (including early
/// error returns).
struct ProgressClearGuard<'a>(&'a Cell<bool>);

impl Drop for ProgressClearGuard<'_> {
    fn drop(&mut self) {
        if self.0.replace(false) {
            style::clear_progress_line();
        }
    }
}

/// Formats one live denoising/speculative progress line for stderr.
fn format_progress(progress: DenoiseProgress, elapsed: Duration) -> String {
    let time = crate::human::duration(elapsed.as_secs_f64());
    match progress.mode {
        "diffusion" => format!(
            "denoising block {} · step {}/{} · {time}",
            progress.block_index + 1,
            progress.step + 1,
            progress.total_steps,
        ),
        "spec_draft" => format!(
            "drafting round {} · step {}/{} · {time}",
            progress.block_index + 1,
            progress.step + 1,
            progress.total_steps,
        ),
        "spec_verify" => format!("verifying round {} · {time}", progress.block_index + 1),
        other => format!(
            "{other} block {} · step {}/{} · {time}",
            progress.block_index + 1,
            progress.step + 1,
            progress.total_steps,
        ),
    }
}

/// Decodes committed blocks, enforces stop tokens and stop strings with a
/// rolling holdback buffer so matched stop suffixes are never emitted, and
/// clears any live TTY progress line before streaming output.
struct BlockEmitter<'a> {
    stop_tokens: &'a [i32],
    matcher: StopMatcher,
    utf8: Utf8Buffer,
    generated: Vec<i32>,
    text: String,
    stopped: bool,
    max_new: usize,
}

impl<'a> BlockEmitter<'a> {
    fn new(stop_tokens: &'a [i32], stop_strings: &[String], max_new: usize) -> Self {
        Self {
            stop_tokens,
            matcher: StopMatcher::new(stop_strings),
            utf8: Utf8Buffer::default(),
            generated: Vec::with_capacity(max_new),
            text: String::new(),
            stopped: false,
            max_new,
        }
    }

    fn emit_chunk(
        &mut self,
        chunk: &str,
        progress_shown: &Cell<bool>,
        stream: &mut dyn FnMut(&str),
    ) {
        if chunk.is_empty() {
            return;
        }
        if progress_shown.replace(false) {
            style::clear_progress_line();
        }
        self.text.push_str(chunk);
        stream(chunk);
    }

    fn push_block(
        &mut self,
        block: &[i32],
        decode: &mut dyn FnMut(&mut Utf8Buffer, i32) -> String,
        progress_shown: &Cell<bool>,
        cancel: &AtomicBool,
        stream: &mut dyn FnMut(&str),
    ) -> bool {
        for &token in block {
            if self.stop_tokens.contains(&token) {
                let tail = self.matcher.flush();
                self.emit_chunk(&tail, progress_shown, stream);
                self.stopped = true;
                break;
            }
            let piece = decode(&mut self.utf8, token);
            if !piece.is_empty() {
                let (ready, matched) = self.matcher.push(&piece);
                let ready_owned = ready.into_owned();
                self.emit_chunk(&ready_owned, progress_shown, stream);
                if matched {
                    self.stopped = true;
                    break;
                }
            }
            self.generated.push(token);
            if self.generated.len() >= self.max_new {
                break;
            }
        }
        !self.stopped && self.generated.len() < self.max_new && !cancel.load(Ordering::Relaxed)
    }

    fn finish(&mut self, progress_shown: &Cell<bool>, stream: &mut dyn FnMut(&str)) {
        if !self.stopped {
            let tail = self.matcher.flush();
            self.emit_chunk(&tail, progress_shown, stream);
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
        self.turn_with_input(prompt, media, steps, cancel, &mut |_| {}, stream)
    }

    fn turn_with_input(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        input: &mut dyn FnMut(&[i32]),
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String> {
        if !media.is_empty() {
            return Err("a diffusion checkpoint cannot take images, video or audio".to_string());
        }
        let prompt_ids = self.encode_prompt(prompt)?;
        input(&prompt_ids);
        let prompt_len = prompt_ids.len();
        let (max_new, capped) = cap_steps(steps, prompt_len, self.context_limit)?;
        let max_new = max_new.max(0) as usize;
        if !self.announced {
            self.announced = true;
            let (gamma_0, gamma_1) = self.session.gamma_endpoints(self.sample.gamma_bounds);
            match self.mode {
                DecoderMode::Diffusion => style::notice(&format!(
                    "diffusion ({}, kv {}): {} steps, block {}, sampler {}, schedule {}, cfg {}, \
                     score temperature {}, gamma bounds {:?} ({gamma_0:.4}, {gamma_1:.4})",
                    self.backend,
                    self.kv_label,
                    self.sample.steps,
                    self.sample.block_length,
                    self.sample.sampler.name(),
                    self.sample.time_schedule.name(),
                    self.sample.cfg,
                    self.sample.score_temp,
                    self.sample.gamma_bounds,
                )),
                DecoderMode::Spec => style::notice(&format!(
                    "self-speculative ({}, kv {}): draft width {}, {} denoiser call(s) per round, \
                     gamma bounds {:?} ({gamma_0:.4}, {gamma_1:.4})",
                    self.backend,
                    self.kv_label,
                    self.spec.draft_width,
                    self.spec.diffusion_calls,
                    self.spec.gamma_bounds,
                )),
                DecoderMode::Ar => {}
            }
        }
        let started = Instant::now();
        let mut noise = SplitMix64Noise::new(self.seed.wrapping_add(self.turns));
        self.turns += 1;

        let cached = self.session.cached_tokens();
        let lcp = cached
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let prompt_tokens_encoded = match self.mode {
            DecoderMode::Diffusion => prompt_len.saturating_sub(lcp),
            DecoderMode::Spec => {
                let keep = lcp.min(prompt_len.saturating_sub(1));
                prompt_len.saturating_sub(keep)
            }
            DecoderMode::Ar => unreachable!("ar mode loads through the dense loader"),
        };

        let progress_shown = Cell::new(false);
        let _clear_guard = ProgressClearGuard(&progress_shown);
        let show_progress = self.show_progress;
        let mut last_draw: Option<Instant> = None;
        let mut on_progress = |progress: DenoiseProgress| {
            if !show_progress {
                return;
            }
            let due = progress.step == 0
                || progress.step + 1 == progress.total_steps
                || last_draw.is_none_or(|t| t.elapsed() >= PROGRESS_INTERVAL);
            if due {
                style::progress_line(&format_progress(progress, started.elapsed()));
                progress_shown.set(true);
                last_draw = Some(Instant::now());
            }
        };

        let stop_tokens = self.stop_tokens.clone();
        let tokenizer = Arc::clone(&self.tokenizer);
        let mut emitter = BlockEmitter::new(&stop_tokens, &self.stop_strings, max_new);
        if max_new > 0 {
            let mut hooks = GenerateHooks {
                cancel: Some(cancel),
                on_progress: Some(&mut on_progress),
            };
            match self.mode {
                DecoderMode::Diffusion => {
                    let mut on_block = |block: &[i32]| {
                        let mut decode = |buf: &mut Utf8Buffer, id: i32| buf.push(&tokenizer, id);
                        emitter.push_block(block, &mut decode, &progress_shown, cancel, stream)
                    };
                    let sample = self.sample.clone();
                    let (_, stats) = self
                        .session
                        .generate_with_hooks(
                            &prompt_ids,
                            max_new,
                            &sample,
                            &mut noise,
                            &mut on_block,
                            &mut hooks,
                        )
                        .map_err(|err| err.to_string())?;
                    emitter.finish(&progress_shown, stream);
                    if progress_shown.replace(false) {
                        style::clear_progress_line();
                    }
                    let generation = stats.denoise + stats.commit;
                    return Ok(self.ran(
                        prompt_ids,
                        emitter.generated,
                        emitter.text,
                        steps,
                        capped,
                        Stats {
                            prompt_tokens: prompt_tokens_encoded,
                            tokens_generated: 0,
                            prompt_duration: stats.prompt_duration,
                            generation_duration: generation,
                            cancelled: stats.cancelled || cancel.load(Ordering::Relaxed),
                            spec_rounds: 0,
                            spec_drafted: 0,
                            spec_accepted: 0,
                        },
                    ));
                }
                DecoderMode::Spec => {
                    let mut on_block = |block: &[i32]| {
                        let mut decode = |buf: &mut Utf8Buffer, id: i32| buf.push(&tokenizer, id);
                        emitter.push_block(block, &mut decode, &progress_shown, cancel, stream)
                    };
                    let spec = self.spec.clone();
                    let (_, stats) = self
                        .session
                        .generate_speculative_with_hooks(
                            &prompt_ids,
                            max_new,
                            &spec,
                            &mut noise,
                            &mut on_block,
                            &mut hooks,
                        )
                        .map_err(|err| err.to_string())?;
                    emitter.finish(&progress_shown, stream);
                    if progress_shown.replace(false) {
                        style::clear_progress_line();
                    }
                    let generation = stats.draft + stats.verify;
                    return Ok(self.ran(
                        prompt_ids,
                        emitter.generated,
                        emitter.text,
                        steps,
                        capped,
                        Stats {
                            prompt_tokens: prompt_tokens_encoded,
                            tokens_generated: 0,
                            prompt_duration: stats.prompt_duration,
                            generation_duration: generation,
                            cancelled: stats.cancelled || cancel.load(Ordering::Relaxed),
                            spec_rounds: stats.rounds,
                            spec_drafted: if stats.drafted > 0 {
                                stats.drafted
                            } else {
                                stats.rounds * spec.draft_width
                            },
                            spec_accepted: stats.accepted,
                        },
                    ));
                }
                DecoderMode::Ar => unreachable!("ar mode loads through the dense loader"),
            }
        }
        Ok(self.ran(
            prompt_ids,
            emitter.generated,
            emitter.text,
            steps,
            capped,
            Stats::default(),
        ))
    }

    fn set_sampler(&mut self, _sampler: Sampler) {
        // The diffusion sampler's own settings come from the flags; token
        // sampling does not apply.
    }

    fn prefill_logits(&mut self, _tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        Err("a diffusion session has no token-logit prefill".to_string())
    }

    fn reset(&mut self) {
        self.session.reset();
    }

    fn context_limit(&self) -> usize {
        self.context_limit
    }

    fn context_tokens(&self) -> &[i32] {
        self.session.cached_tokens()
    }

    fn encode_prompt(&self, prompt: &str) -> Result<Vec<i32>, String> {
        self.tokenizer
            .encode(prompt)
            .map(|ids| ids.into_iter().map(|id| id as i32).collect())
            .map_err(|err| err.to_string())
    }

    fn prefill_fallback(&self) -> Option<String> {
        None
    }

    fn batches_reasoning_output(&self) -> bool {
        true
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

    fn load(mode: &str, backend: &str, cache_type: &str) -> Result<Option<Loaded>, String> {
        let request = Request {
            mode: mode.to_string(),
            show_progress: false,
            ..Request::default()
        };
        try_load(
            &tiny(),
            &request,
            backend,
            cache_type,
            None,
            false,
            false,
            false,
            verify::VerifyPolicy::default(),
            None,
            &TokenizerPaths::default(),
            None,
            0,
        )
        .map_err(|err| err.to_string())
    }

    #[test]
    fn cpu_backend_accepts_f32_f16_q8_kv_and_refuses_fp4() {
        for mode in ["auto", "diffusion", "spec"] {
            let err = load(mode, "cpu", "fp4")
                .err()
                .expect("cpu diffusion must refuse fp4 KV");
            assert!(
                err.contains("f32, f16 or q8 KV cache, not fp4"),
                "{mode}/fp4: {err}"
            );
        }
        for kv in ["f32", "f16", "q8"] {
            assert_eq!(
                validate_device_request("cpu", kv).map_err(|e| e.0),
                Ok("cpu".to_string())
            );
        }
        assert_eq!(
            validate_device_request("auto", "q8").map_err(|e| e.0),
            Ok("auto".to_string())
        );
        assert_eq!(
            validate_device_request("cuda", "f16").map_err(|e| e.0),
            Ok("cuda".to_string())
        );
    }

    #[test]
    fn ar_mode_leaves_backend_and_kv_to_the_dense_loader() {
        // The dense path reads both flags itself, so `--mode ar` must not refuse them.
        assert!(load("ar", "cuda", "q8").expect("ar mode").is_none());
    }

    #[test]
    fn instruct_defaults_follow_recommended_ddim_log_snr_cfg_and_score_temp() {
        let cfg = SigmaConfig {
            block_size: 32,
            include_ar_head: false,
            native_family: String::new(),
            replaid_selfcond: true,
            ..SigmaConfig::default()
        };
        let gen_cfg = SigmaGenConfig::default();
        assert_eq!(
            resolve_mode("auto", &cfg, &gen_cfg).unwrap(),
            DecoderMode::Diffusion
        );

        let (sample32, _) = resolve_configs(&Request::default(), &cfg, &gen_cfg);
        assert_eq!(sample32.steps, 32);
        assert_eq!(sample32.block_length, 32);
        assert_eq!(sample32.sampler, DiffSampler::Ddim);
        assert_eq!(sample32.time_schedule, TimeSchedule::LogSnr);
        assert_eq!(sample32.cfg, 3.0);
        assert_eq!(sample32.score_temp, 0.3);
        assert_eq!(sample32.self_conditioning, None);

        // Step-adaptive CFG and score_temp across step counts.
        let req16 = Request {
            denoise_steps: Some(16),
            ..Request::default()
        };
        let (s16, _) = resolve_configs(&req16, &cfg, &gen_cfg);
        assert_eq!((s16.cfg, s16.score_temp), (3.0, 0.4));

        let req8 = Request {
            denoise_steps: Some(8),
            ..Request::default()
        };
        let (s8, _) = resolve_configs(&req8, &cfg, &gen_cfg);
        assert_eq!((s8.cfg, s8.score_temp), (3.0, 0.6));

        let req4 = Request {
            denoise_steps: Some(4),
            ..Request::default()
        };
        let (s4, _) = resolve_configs(&req4, &cfg, &gen_cfg);
        assert_eq!((s4.cfg, s4.score_temp), (2.0, 0.8));

        // Explicit CLI overrides always win.
        let custom = Request {
            denoise_steps: Some(16),
            block_length: Some(64),
            sampler: Some("ddpm".to_string()),
            time_schedule: Some("edm_sigma".to_string()),
            cfg: Some(1.5),
            score_temp: Some(0.9),
            ..Request::default()
        };
        let (sc, _) = resolve_configs(&custom, &cfg, &gen_cfg);
        assert_eq!(sc.steps, 16);
        assert_eq!(sc.block_length, 64);
        assert_eq!(sc.sampler, DiffSampler::Ddpm);
        assert_eq!(sc.time_schedule, TimeSchedule::EdmSigma);
        assert_eq!(sc.cfg, 1.5);
        assert_eq!(sc.score_temp, 0.9);
    }

    #[test]
    fn distill_spec_generation_config_selects_spec_and_disables_self_conditioning() {
        let raw = br#"{
            "decoding": "self_speculative",
            "draft_width": 32,
            "diffusion_calls_per_round": 1,
            "self_conditioning": "off"
        }"#;
        let gen_cfg = SigmaGenConfig::parse(raw);
        assert_eq!(gen_cfg.decoding.as_deref(), Some("self_speculative"));
        assert_eq!(gen_cfg.draft_width, Some(32));
        assert_eq!(gen_cfg.diffusion_calls_per_round, Some(1));
        assert_eq!(gen_cfg.self_conditioning_flag(), Some(false));

        let cfg = SigmaConfig {
            block_size: 32,
            include_ar_head: true,
            native_family: "phased_dmd".to_string(),
            native_nfe: 2,
            replaid_selfcond: true,
            ..SigmaConfig::default()
        };
        assert_eq!(
            resolve_mode("auto", &cfg, &gen_cfg).unwrap(),
            DecoderMode::Spec
        );
        let (sample, spec) = resolve_configs(&Request::default(), &cfg, &gen_cfg);
        assert_eq!(sample.steps, 2);
        assert_eq!(sample.block_length, 32);
        assert_eq!(sample.sampler, DiffSampler::FreshX0);
        assert_eq!(sample.time_schedule, TimeSchedule::LogSnr);
        assert_eq!(sample.cfg, 1.0);
        assert_eq!(sample.score_temp, 1.0);
        assert_eq!(sample.self_conditioning, Some(false));
        assert_eq!(spec.draft_width, 32);
        assert_eq!(spec.diffusion_calls, 1);

        // CPU spec mode narrows the default draft width to 8 unless the caller
        // passes `--block-length`; CUDA keeps the checkpoint width.
        assert_eq!(
            backend_spec_draft_width(&Request::default(), spec.draft_width, true),
            CPU_SPEC_DRAFT_WIDTH
        );
        assert_eq!(
            backend_spec_draft_width(&Request::default(), spec.draft_width, false),
            32
        );
        let explicit = Request {
            block_length: Some(16),
            ..Request::default()
        };
        assert_eq!(backend_spec_draft_width(&explicit, 16, true), 16);

        // Boolean self_conditioning and empty/malformed payloads parse cleanly.
        assert_eq!(
            SigmaGenConfig::parse(br#"{"self_conditioning": false}"#).self_conditioning_flag(),
            Some(false)
        );
        assert_eq!(
            SigmaGenConfig::parse(b"not json"),
            SigmaGenConfig::default()
        );
    }

    #[test]
    fn stop_strings_are_trimmed_before_emission_and_eos_flushes_partial_prefix() {
        let vocab = ["Hel", "lo ", "EN", "D!", "after"];
        let stops = vec!["END".to_string()];
        let cancel = AtomicBool::new(false);
        let shown = Cell::new(false);

        let mut emitter = BlockEmitter::new(&[99], &stops, 16);
        let mut emitted = String::new();
        let cont = emitter.push_block(
            &[0, 1, 2, 3, 4],
            &mut |_, id| vocab[id as usize].to_string(),
            &shown,
            &cancel,
            &mut |chunk| emitted.push_str(chunk),
        );
        emitter.finish(&shown, &mut |chunk| emitted.push_str(chunk));
        assert!(!cont, "must stop on matched stop string");
        assert_eq!(emitted, "Hello ");
        assert_eq!(emitter.text, "Hello ");
        assert!(
            !emitted.contains("END") && !emitted.contains("after"),
            "stop string and trailing block tokens must never be emitted: {emitted:?}"
        );

        // Partial stop prefix before EOS is flushed cleanly.
        let mut emitter2 = BlockEmitter::new(&[99], &stops, 16);
        let mut emitted2 = String::new();
        let cont2 = emitter2.push_block(
            &[0, 1, 2, 99, 4],
            &mut |_, id| vocab[id as usize].to_string(),
            &shown,
            &cancel,
            &mut |chunk| emitted2.push_str(chunk),
        );
        emitter2.finish(&shown, &mut |chunk| emitted2.push_str(chunk));
        assert!(!cont2, "must stop on EOS token");
        assert_eq!(emitted2, "Hello EN");
        assert_eq!(emitter2.text, "Hello EN");
    }

    #[test]
    fn turn_with_input_invokes_input_callback_before_generation() {
        let sigma = Sigma::load(tiny(), 64).expect("load tiny sigma");
        let vocab_entries: Vec<String> = (0..sigma.vocab())
            .map(|i| {
                let ch = char::from(b'a' + (i as u8 % 26));
                let tok = if i < 26 {
                    ch.to_string()
                } else {
                    format!("{ch}{ch}")
                };
                format!("\"{tok}\":{i}")
            })
            .collect();
        let tok_json = format!(
            "{{\"version\":\"1.0\",\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
            vocab_entries.join(",")
        );
        let tokenizer =
            Arc::new(Tokenizer::from_slices(tok_json.as_bytes(), b"{}").expect("tiny tokenizer"));
        let session = sigma.into_boxed_session();
        let context_limit = session.max_seq_len();
        let mut driver = SigmaDriver {
            session,
            tokenizer,
            mode: DecoderMode::Diffusion,
            sample: SampleConfig {
                steps: 2,
                block_length: 2,
                sampler: DiffSampler::Ddim,
                time_schedule: TimeSchedule::LogSnr,
                cfg: 1.0,
                score_temp: 1.0,
                last_step: LastStep::Argmax,
                gamma_bounds: GammaBounds::Checkpoint,
                time_rho: 7.0,
                self_conditioning: None,
            },
            spec: SpecConfig::default(),
            stop_tokens: Vec::new(),
            stop_strings: Vec::new(),
            seed: 1,
            turns: 0,
            context_limit,
            backend: "cpu",
            kv_label: "f32",
            show_progress: false,
            announced: true,
        };
        let cancel = AtomicBool::new(false);
        let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let ran = driver
            .turn_with_input(
                "bc",
                &MediaInput::default(),
                2,
                &cancel,
                &mut |ids| {
                    assert_eq!(ids, &[1, 2]);
                    events.borrow_mut().push("input");
                },
                &mut |chunk| {
                    if !chunk.is_empty() {
                        events.borrow_mut().push("stream");
                    }
                },
            )
            .expect("turn");
        assert_eq!(events.borrow().first().copied(), Some("input"));
        assert_eq!(ran.prompt_len, 2);
        assert_eq!(ran.result.stats.tokens_generated, 2);
        assert_eq!(driver.context_tokens(), &[1, 2]);
    }

    #[test]
    fn cpu_sigma_kv_parse_defaults_to_q8() {
        use mantle_engine::kv::KvDtype;
        assert_eq!(parse_cpu_sigma_kv("f32"), (KvDtype::F32, "f32"));
        assert_eq!(parse_cpu_sigma_kv("f16"), (KvDtype::F16, "f16"));
        assert_eq!(parse_cpu_sigma_kv("q8"), (KvDtype::Q8, "q8"));
        // Empty, unknown and differently-cased spellings fall back to q8.
        assert_eq!(parse_cpu_sigma_kv(""), (KvDtype::Q8, "q8"));
        assert_eq!(parse_cpu_sigma_kv("fp4"), (KvDtype::Q8, "q8"));
        assert_eq!(parse_cpu_sigma_kv(" Q8 "), (KvDtype::Q8, "q8"));
    }

    #[test]
    fn auto_cpu_fallback_notice_reports_actual_kv_dtype() {
        // q8 is the default, so it and anything parsing to it stay silent.
        assert_eq!(
            auto_cpu_fallback_notice("q8", "no driver"),
            "backend auto: using CPU (no driver)"
        );
        assert_eq!(
            auto_cpu_fallback_notice("", "no driver"),
            "backend auto: using CPU (no driver)"
        );
        // Explicit non-default dtypes are called out.
        assert_eq!(
            auto_cpu_fallback_notice("f32", "no driver"),
            "backend auto: using CPU with f32 KV (no driver)"
        );
        assert_eq!(
            auto_cpu_fallback_notice("f16", "no driver"),
            "backend auto: using CPU with f16 KV (no driver)"
        );
        // fp4 has no CPU path; the fallback lands on the q8 default.
        assert_eq!(
            auto_cpu_fallback_notice("fp4", "no driver"),
            "backend auto: using CPU (no driver)"
        );
    }
}
