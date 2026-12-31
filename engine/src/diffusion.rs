//! Continuous diffusion decoding for `nemotron_labs_sigma`.
//!
//! The denoiser is the dense backbone applied to a block of continuous rows,
//! plus a diffusion head and a noise-dependent prior term in the clean-embedding
//! space. This module owns the numeric contract from
//! `research/looped-and-diffusion.md` 5.8:
//!
//! - activations stay f32 (`Input::Rows` through the batched chunk path, bf16
//!   weights widened to f32 with f32 accumulation, no activation rounding);
//! - the sampling state `z`, the gamma grid and every sampler update are f64;
//! - `E`, `gamma_bounds.endpoint_values` and `noise_schedule.increment_values`
//!   are read as the f32 files they are and never quantised;
//! - the output prior and the `softmax(logits) @ E` reduction run in f32 with
//!   f64 accumulators, using exact `exp`.
//!
//! The reference implementation is `modeling_nemotron_labs_sigma.py`
//! (`_denoise_block` for one NFE, `generate` for the sampler). Parity is against
//! that code, not against Go: see ADR-011.

use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::forward::{ForwardError, Model as ForwardModel, Scratch};
use crate::loader::{LoadError, LoadOptions, load_mat, load_model_with_config};
use crate::model::ModelFile;
use crate::prefill::{
    block_bidirectional, block_bidirectional_into, block_commit_and_bidirectional_into,
    block_commit_and_guided_into, block_guided_into, block_without_prefix, project_rows,
};
use crate::runtime::Weight;
use mantle_model::load_hf_config_bytes;
use mcf::SectionType;
use serde::Deserialize;

/// `_gamma_embed` width: 32 sines and 32 cosines.
pub const GAMMA_EMBED: usize = 64;

/// The diffusion keys a `nemotron_labs_sigma` config carries in section 0x0100.
/// Missing keys take the reference's defaults, and an explicit `null` is
/// treated as missing as the HF config class writes it for unset values.
#[derive(Clone, Debug, Deserialize)]
pub struct SigmaConfig {
    #[serde(default = "default_embed_dim", deserialize_with = "null_or")]
    pub embed_dim: usize,
    #[serde(default = "default_block_size", deserialize_with = "null_or")]
    pub block_size: usize,
    #[serde(default = "yes", deserialize_with = "null_or")]
    pub replaid_selfcond: bool,
    #[serde(default = "yes", deserialize_with = "null_or")]
    pub replaid_clean_ar_embedding: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub replaid_disable_output_prior: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub replaid_disable_time_conditioning: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub include_ar_head: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub native_family: String,
    #[serde(default, deserialize_with = "null_or")]
    pub native_nfe: usize,
    #[serde(default = "legacy", deserialize_with = "null_or")]
    pub schedule_parameterization: String,
    #[serde(default, deserialize_with = "null_or")]
    pub schedule_degree: usize,
}

fn null_or<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn default_embed_dim() -> usize {
    16
}

fn default_block_size() -> usize {
    32
}

fn yes() -> bool {
    true
}

fn legacy() -> String {
    "legacy".to_string()
}

impl Default for SigmaConfig {
    fn default() -> Self {
        Self {
            embed_dim: default_embed_dim(),
            block_size: default_block_size(),
            replaid_selfcond: true,
            replaid_clean_ar_embedding: true,
            replaid_disable_output_prior: false,
            replaid_disable_time_conditioning: false,
            include_ar_head: false,
            native_family: String::new(),
            native_nfe: 0,
            schedule_parameterization: legacy(),
            schedule_degree: 0,
        }
    }
}

impl SigmaConfig {
    /// Parse the diffusion keys out of the raw HF config section. Unknown keys
    /// are ignored, as `serde_json` does for the dense config too.
    pub fn from_json(raw: &[u8]) -> Result<Self, LoadError> {
        load_hf_config_bytes(raw)?;
        let mut cfg: Self = serde_json::from_slice(raw)
            .map_err(|err| LoadError::Unsupported(format!("nemotron_labs_sigma config: {err}")))?;
        if cfg.embed_dim == 0 {
            cfg.embed_dim = default_embed_dim();
        }
        if cfg.block_size == 0 {
            cfg.block_size = default_block_size();
        }
        if cfg.schedule_parameterization.is_empty() {
            cfg.schedule_parameterization = legacy();
        }
        Ok(cfg)
    }
}

/// What the caller needs back from one denoiser evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseNeed {
    /// Intermediate denoising step: populate `x_cond` and `x_guided` only.
    /// Backends may leave `logits` and `argmax` empty to avoid large transfers.
    Mean,
    /// Discrete greedy readout step: conditional branch only (`nfe = 1`),
    /// populate `argmax` (`[rows]`). Guidance never affects discrete readout.
    Argmax,
    /// Discrete stochastic readout step (`LastStep::Softmax`, no observer):
    /// conditional branch only (`nfe = 1`), populate `logits` (`[rows, vocab]`)
    /// and skip `softmax_e`. Guidance never affects discrete readout.
    ReadoutLogits,
    /// Full output: populate `logits`, `x_cond`, and `x_guided` (and `h` /
    /// `hidden` when capture is enabled).
    Logits,
}

/// One denoiser evaluation, in the order the reference computes it.
#[derive(Clone, Debug, Default)]
pub struct Denoise {
    /// Conditional logits, `[rows, vocab]` f32. Populated when
    /// [`DenoiseNeed::Logits`] is requested; empty on mean-only or argmax-only
    /// steps. The discrete readout uses these: guidance never touches them.
    pub logits: Vec<f32>,
    /// Greedy argmax token id per row, `[rows]`. Populated when
    /// [`DenoiseNeed::Argmax`] is requested.
    pub argmax: Vec<i32>,
    /// `softmax(conditional logits) @ E`, `[rows, embed_dim]` f64.
    pub x_cond: Vec<f64>,
    /// The guided estimate, `x_cond` when the guidance scale is 1.
    pub x_guided: Vec<f64>,
    /// Denoiser calls this evaluation cost: 1, or 2 with guidance.
    pub nfe: u32,
    /// The projected input rows of the conditional branch, `[rows, hidden]`,
    /// filled only when [`Sigma::capture`] is on.
    pub h: Vec<f32>,
    /// The conditional encoder output before the head, `[rows, hidden]`, filled
    /// only when [`Sigma::capture`] is on.
    pub hidden: Vec<f32>,
}

/// Execution backend for [`SigmaSession`] and [`Sigma`].
///
/// Abstracts the forward pass, diffusion head, prior/readout reduction, AR head
/// verification, and KV cache management so CPU [`Sigma`] and CUDA
/// `DeviceSigma` share one diffusion and self-speculative loop.
pub trait SigmaBackend {
    /// Model diffusion configuration parsed from the container's HF config.
    fn config(&self) -> &SigmaConfig;

    /// Checkpoint `(gamma_0, gamma_1)` endpoints (clean, noisy).
    fn gamma_bounds(&self) -> [f64; 2];

    /// Vocabulary size (output head rows).
    fn vocab(&self) -> usize;

    /// Maximum block/batch width supported in a single forward call.
    fn max_batch(&self) -> usize;

    /// Maximum total context length supported by the KV cache.
    fn max_seq_len(&self) -> usize;

    /// Whether the backend loaded `ar_head.weight` for self-speculative verify.
    fn has_ar_head(&self) -> bool;

    /// Whether the backend loaded `replaid_selfcond_linear.weight`.
    fn has_selfcond(&self) -> bool;

    /// Current committed KV cache length (number of clean tokens).
    fn pos(&self) -> usize;

    /// Clear the KV cache and reset position to 0.
    fn reset(&mut self);

    /// Truncate the KV cache logically to `pos` committed tokens (`pos <= self.pos()`).
    fn rewind_to(&mut self, pos: usize) -> Result<(), ForwardError>;

    /// Encode `tokens` causally into the KV cache, advancing `pos` by `tokens.len()`.
    fn encode_clean(&mut self, tokens: &[i32]) -> Result<(), ForwardError>;

    /// Encode `tokens` causally into the KV cache and project through `ar_head.weight`
    /// to greedy argmax token ids.
    ///
    /// When `last_only` is `true`, returns a 1-element `Vec` for the final token;
    /// when `false`, returns `tokens.len()` predictions (one per input row).
    fn encode_clean_ar(
        &mut self,
        tokens: &[i32],
        last_only: bool,
    ) -> Result<Vec<i32>, ForwardError>;

    /// Run one denoiser evaluation for `rows` continuous noise rows `z`
    /// (`[rows, embed_dim]` in f64) at negative log-SNR `gamma`, optional
    /// self-conditioning mean `x_sc`, and CFG scale `guidance`.
    ///
    /// Does not advance `pos()` or modify the committed KV prefix.
    fn denoise_step(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError>;

    /// Commit `commit_tokens` causally and run one denoiser step over the
    /// following `rows` noisy positions. Backends that support mixed
    /// causal+bidirectional passes fuse both into a single forward pass;
    /// others fall back to separate `encode_clean` + `denoise_step`.
    #[allow(clippy::too_many_arguments)]
    fn denoise_step_with_commit(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        if !commit_tokens.is_empty() {
            self.encode_clean(commit_tokens)?;
        }
        self.denoise_step(z, rows, gamma, x_sc, guidance, need)
    }

    /// Commit `commit_tokens` causally, return the AR-head greedy argmax
    /// prediction for the final commit token, and run one denoiser step over
    /// the following `rows` noisy positions in a single pass when supported.
    #[allow(clippy::too_many_arguments)]
    fn denoise_step_with_commit_ar(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<(i32, Denoise), ForwardError> {
        let next_ar = self.encode_clean_ar(commit_tokens, true)?[0];
        let denoise = self.denoise_step(z, rows, gamma, x_sc, guidance, need)?;
        Ok((next_ar, denoise))
    }
}

impl<T: SigmaBackend + ?Sized> SigmaBackend for Box<T> {
    fn config(&self) -> &SigmaConfig {
        (**self).config()
    }

    fn gamma_bounds(&self) -> [f64; 2] {
        (**self).gamma_bounds()
    }

    fn vocab(&self) -> usize {
        (**self).vocab()
    }

    fn max_batch(&self) -> usize {
        (**self).max_batch()
    }

    fn max_seq_len(&self) -> usize {
        (**self).max_seq_len()
    }

    fn has_ar_head(&self) -> bool {
        (**self).has_ar_head()
    }

    fn has_selfcond(&self) -> bool {
        (**self).has_selfcond()
    }

    fn pos(&self) -> usize {
        (**self).pos()
    }

    fn reset(&mut self) {
        (**self).reset();
    }

    fn rewind_to(&mut self, pos: usize) -> Result<(), ForwardError> {
        (**self).rewind_to(pos)
    }

    fn encode_clean(&mut self, tokens: &[i32]) -> Result<(), ForwardError> {
        (**self).encode_clean(tokens)
    }

    fn encode_clean_ar(
        &mut self,
        tokens: &[i32],
        last_only: bool,
    ) -> Result<Vec<i32>, ForwardError> {
        (**self).encode_clean_ar(tokens, last_only)
    }

    fn denoise_step(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        (**self).denoise_step(z, rows, gamma, x_sc, guidance, need)
    }

    fn denoise_step_with_commit(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        (**self).denoise_step_with_commit(commit_tokens, z, rows, gamma, x_sc, guidance, need)
    }

    fn denoise_step_with_commit_ar(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<(i32, Denoise), ForwardError> {
        (**self).denoise_step_with_commit_ar(commit_tokens, z, rows, gamma, x_sc, guidance, need)
    }
}

/// Reusable per-step host buffers for [`Sigma`] denoising and AR readout.
#[derive(Default)]
struct SigmaScratch {
    x_in: Vec<f32>,
    scaled_sc: Vec<f32>,
    add_sc: Vec<f32>,
    time_proj: Vec<f32>,
    h: Vec<f32>,
    h_uncond: Vec<f32>,
    both: Vec<f32>,
    hidden_rows: Vec<f32>,
    normed: Vec<f32>,
    logits: Vec<f32>,
}

/// A loaded Sigma model: the dense backbone plus the diffusion tensors.
pub struct Sigma {
    pub model: ForwardModel,
    pub config: SigmaConfig,
    /// `diffusion_head.weight`, `[vocab, hidden]`.
    head: Weight,
    /// `replaid_input_linear.weight`, `[hidden, embed_dim]`.
    input_linear: Weight,
    /// `replaid_selfcond_linear.weight`, `[hidden, embed_dim]`.
    selfcond_linear: Option<Weight>,
    /// `replaid_gamma_linear.weight`, `[hidden, 64]`.
    gamma_linear: Weight,
    /// The clean-embedding table, `[vocab, embed_dim]` row-major, rows
    /// re-normalised as `m / (|m| + 1e-8)`.
    e: Vec<f32>,
    /// `gamma_0`, `gamma_1` from the checkpoint (clean, noisy).
    pub gamma_bounds: [f64; 2],
    vocab: usize,
    hidden: usize,
    /// Keep the projected input rows and the encoder output on every call, for
    /// the reference-comparison test. Off in sampling.
    pub capture: bool,
    /// Clean token sequence currently committed in `self.model`'s KV cache.
    cached_tokens: Vec<i32>,
    /// Reusable per-step buffers so intermediate denoising avoids per-pass
    /// heap allocations.
    scratch: SigmaScratch,
}

/// Pack persistent `f32` GEMM panels for BF16 weights when the host has enough
/// available memory to hold twice the container size plus 2 GiB of headroom.
fn sigma_should_pack_bf16(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        let need = meta
            .len()
            .saturating_mul(2)
            .saturating_add(2 * 1024 * 1024 * 1024);
        let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
            return false;
        };
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
            {
                return kb.saturating_mul(1024) >= need;
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

impl Sigma {
    /// Load a `nemotron_labs_sigma` container with an `f32` KV cache.
    pub fn load(path: impl AsRef<Path>, max_context: usize) -> Result<Self, LoadError> {
        Self::load_with_kv(path, max_context, crate::kv::KvDtype::F32)
    }

    /// Load a `nemotron_labs_sigma` container with an explicit KV cache dtype
    /// (`f32`, `f16`, or `q8`).
    pub fn load_with_kv(
        path: impl AsRef<Path>,
        max_context: usize,
        cache_type: crate::kv::KvDtype,
    ) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let model = ModelFile::map(path)?;
        let container = mcf::File::map(path)?;
        let section = container
            .section(SectionType::HF_CONFIG_JSON)
            .ok_or_else(|| LoadError::Unsupported(format!("{}: no HF config", path.display())))?;
        let config_json = container.section_data(section)?;
        let config = SigmaConfig::from_json(config_json)?;
        let mut instance = load_model_with_config(
            &model,
            config_json,
            max_context,
            &LoadOptions {
                build_quant_cache: true,
                cache_q8: false,
                cache_type,
                disable_swa: false,
                load_mtp: false,
            },
        )?;
        if instance.config.arch != "nemotron_labs_sigma" {
            return Err(LoadError::Unsupported(format!(
                "{} is {}, not nemotron_labs_sigma",
                path.display(),
                instance.config.arch
            )));
        }
        let hidden = instance.config.embedding_length;
        let vocab = instance.config.vocab_size;
        let embed_dim = config.embed_dim;

        let opts = LoadOptions::default();
        let mut head = load_mat(&model, "diffusion_head.weight", false, &opts)?;
        if head.rows() != vocab || head.cols() != hidden {
            return Err(LoadError::Shape {
                name: "diffusion_head.weight".to_string(),
                message: format!(
                    "[{},{}] is not [{vocab},{hidden}]",
                    head.rows(),
                    head.cols()
                ),
            });
        }
        if sigma_should_pack_bf16(path) {
            for layer in &mut instance.layers {
                layer.pack_bf16_panels();
            }
            head.pack_bf16_in_place();
        }
        let input_linear = load_mat(&model, "replaid_input_linear.weight", false, &opts)?;
        let gamma_linear = load_mat(&model, "replaid_gamma_linear.weight", false, &opts)?;
        if input_linear.rows() != hidden || input_linear.cols() != embed_dim {
            return Err(LoadError::Shape {
                name: "replaid_input_linear.weight".to_string(),
                message: format!(
                    "[{},{}] is not [{hidden},{embed_dim}]",
                    input_linear.rows(),
                    input_linear.cols()
                ),
            });
        }
        if gamma_linear.rows() != hidden || gamma_linear.cols() != GAMMA_EMBED {
            return Err(LoadError::Shape {
                name: "replaid_gamma_linear.weight".to_string(),
                message: format!(
                    "[{},{}] is not [{hidden},{GAMMA_EMBED}]",
                    gamma_linear.rows(),
                    gamma_linear.cols()
                ),
            });
        }
        let selfcond_linear = if config.replaid_selfcond {
            let weight = load_mat(&model, "replaid_selfcond_linear.weight", false, &opts)?;
            if weight.rows() != hidden || weight.cols() != embed_dim {
                return Err(LoadError::Shape {
                    name: "replaid_selfcond_linear.weight".to_string(),
                    message: format!(
                        "[{},{}] is not [{hidden},{embed_dim}]",
                        weight.rows(),
                        weight.cols()
                    ),
                });
            }
            Some(weight)
        } else {
            None
        };

        let e = normalise_embedding_table(
            &model.read_f32("replaid_embedding_matrix.matrix")?,
            vocab,
            embed_dim,
        )?;
        let bounds = model.read_f32("gamma_bounds.endpoint_values")?;
        if bounds.len() != 2 {
            return Err(LoadError::Shape {
                name: "gamma_bounds.endpoint_values".to_string(),
                message: format!("{} values, expected 2", bounds.len()),
            });
        }
        let gamma_bounds = [f64::from(bounds[0]), f64::from(bounds[1])];

        let model =
            ForwardModel::new(instance).map_err(|err| LoadError::Unsupported(err.to_string()))?;
        Ok(Self {
            model,
            config,
            head,
            input_linear,
            selfcond_linear,
            gamma_linear,
            e,
            gamma_bounds,
            vocab,
            hidden,
            capture: false,
            cached_tokens: Vec::new(),
            scratch: SigmaScratch::default(),
        })
    }

    /// Wrap any [`SigmaBackend`] (for example CUDA `DeviceSigma`) in a
    /// [`SigmaSession`] sharing the full diffusion and self-speculative driver.
    pub fn from_backend(backend: Box<dyn SigmaBackend>) -> SigmaSession<Box<dyn SigmaBackend>> {
        SigmaSession::new(backend)
    }

    /// Move this CPU [`Sigma`] into a typed [`SigmaSession`].
    pub fn into_session(self) -> SigmaSession<Self> {
        let cached_tokens = self.cached_tokens.clone();
        SigmaSession {
            backend: self,
            cached_tokens,
        }
    }

    /// Move this CPU [`Sigma`] into a boxed [`SigmaSession`].
    pub fn into_boxed_session(self) -> SigmaSession<Box<dyn SigmaBackend>> {
        let cached_tokens = self.cached_tokens.clone();
        SigmaSession {
            backend: Box::new(self),
            cached_tokens,
        }
    }

    /// Clear both the KV cache and the tracked cached prefix tokens.
    pub fn reset(&mut self) {
        self.model.reset();
        self.cached_tokens.clear();
    }

    /// Token sequence currently committed in the KV cache.
    pub fn cached_tokens(&self) -> &[i32] {
        &self.cached_tokens
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn embed_dim(&self) -> usize {
        self.config.embed_dim
    }

    /// The clean-embedding table, `[vocab, embed_dim]`.
    pub fn embedding_table(&self) -> &[f32] {
        &self.e
    }

    /// Bidirectional block of continuous rows over the committed prefix.
    pub fn block_cond(&mut self, rows: &[f32]) -> Result<Vec<f32>, ForwardError> {
        block_bidirectional(&mut self.model, rows)
    }

    /// The same block with no prefix at all: the unconditional CFG branch.
    pub fn block_isolated(&mut self, rows: &[f32]) -> Result<Vec<f32>, ForwardError> {
        block_without_prefix(&mut self.model, rows)
    }

    /// One denoiser evaluation of a block, the reference's `_denoise_block`.
    ///
    /// `z` is the noise state `[rows, embed_dim]` in f64, `gamma` the negative
    /// log-SNR at this step, `x_sc` the previous conditional mean for
    /// self-conditioning, and `guidance` the CFG scale (1 means one pass).
    pub fn denoise(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
    ) -> Result<Denoise, ForwardError> {
        self.denoise_with_need(z, rows, gamma, x_sc, guidance, DenoiseNeed::Logits)
    }

    fn denoise_with_need(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        self.denoise_with_commit_and_need(&[], z, rows, gamma, x_sc, guidance, need)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_with_commit_and_need(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        let ed = self.config.embed_dim;
        let hidden = self.hidden;
        if rows == 0 || z.len() != rows * ed {
            return Err(shape_error(format!(
                "noise state of {} values is not {rows} rows of {ed}",
                z.len()
            )));
        }
        if let Some(x_sc) = x_sc
            && x_sc.len() != rows * ed
        {
            return Err(shape_error(format!(
                "self-conditioning of {} values is not {rows} rows of {ed}",
                x_sc.len()
            )));
        }

        // VP identities, all in f64.
        let (_alpha_sq, sigma_sq, alpha, z_var) = vp_params(gamma, ed);

        // x_in = z / sqrt(z_var), in f32 from here on.
        let x_len = rows * ed;
        let h_len = rows * hidden;
        self.scratch.x_in.resize(x_len, 0.0);
        let inv = 1.0 / z_var.sqrt();
        for (dst, &src) in self.scratch.x_in[..x_len].iter_mut().zip(z) {
            *dst = (src * inv) as f32;
        }

        let readout_only =
            matches!(need, DenoiseNeed::Argmax | DenoiseNeed::ReadoutLogits) && !self.capture;
        let use_guidance = guidance != 1.0 && !readout_only;

        self.scratch.h.resize(h_len, 0.0);
        project(
            &mut self.model.scratch,
            &mut self.scratch.h[..h_len],
            &self.input_linear,
            &self.scratch.x_in[..x_len],
            rows,
        )?;
        if use_guidance {
            self.scratch.h_uncond.clear();
            self.scratch
                .h_uncond
                .extend_from_slice(&self.scratch.h[..h_len]);
        }
        if let Some(x_sc) = x_sc
            && let Some(weight) = &self.selfcond_linear
        {
            // The reference scales the estimate by sqrt(embed_dim) before the
            // projection, in f32.
            let scale = (ed as f64).sqrt();
            self.scratch.scaled_sc.resize(x_len, 0.0);
            for (dst, &src) in self.scratch.scaled_sc[..x_len].iter_mut().zip(x_sc) {
                *dst = (src * scale) as f32;
            }
            self.scratch.add_sc.resize(h_len, 0.0);
            project(
                &mut self.model.scratch,
                &mut self.scratch.add_sc[..h_len],
                weight,
                &self.scratch.scaled_sc[..x_len],
                rows,
            )?;
            for (value, extra) in self.scratch.h[..h_len]
                .iter_mut()
                .zip(&self.scratch.add_sc[..h_len])
            {
                *value += *extra;
            }
        }
        if !self.config.replaid_disable_time_conditioning {
            // Every row shares the same `gamma`, so project one row and
            // broadcast-add across the block.
            let embed = gamma_embed(gamma);
            self.scratch.time_proj.resize(hidden, 0.0);
            project(
                &mut self.model.scratch,
                &mut self.scratch.time_proj[..hidden],
                &self.gamma_linear,
                &embed,
                1,
            )?;
            let time_row = &self.scratch.time_proj[..hidden];
            for dst_row in self.scratch.h[..h_len].chunks_exact_mut(hidden) {
                for (value, &extra) in dst_row.iter_mut().zip(time_row) {
                    *value += extra;
                }
            }
            if use_guidance {
                for dst_row in self.scratch.h_uncond[..h_len].chunks_exact_mut(hidden) {
                    for (value, &extra) in dst_row.iter_mut().zip(time_row) {
                        *value += extra;
                    }
                }
            }
        }

        let mut out = Denoise::default();
        if self.capture {
            out.h = self.scratch.h[..h_len].to_vec();
        }
        let vocab = self.vocab;
        if readout_only {
            if commit_tokens.is_empty() {
                block_bidirectional_into(
                    &mut self.model,
                    &self.scratch.h[..h_len],
                    &mut self.scratch.hidden_rows,
                )?;
            } else {
                block_commit_and_bidirectional_into(
                    &mut self.model,
                    commit_tokens,
                    &self.scratch.h[..h_len],
                    &mut self.scratch.hidden_rows,
                )?;
            }
            self.head_logits_into(rows)?;
            let logits = &mut self.scratch.logits[..rows * vocab];
            if !self.config.replaid_disable_output_prior {
                add_prior(logits, z, rows, vocab, ed, alpha / sigma_sq, &self.e);
            }
            if need == DenoiseNeed::Argmax {
                out.argmax = (0..rows)
                    .map(|r| argmax(&logits[r * vocab..(r + 1) * vocab]))
                    .collect();
            } else {
                out.logits = logits.to_vec();
            }
            out.nfe = 1;
            return Ok(out);
        }
        let keep_logits = need == DenoiseNeed::Logits || self.capture;
        if !use_guidance {
            if commit_tokens.is_empty() {
                block_bidirectional_into(
                    &mut self.model,
                    &self.scratch.h[..h_len],
                    &mut self.scratch.hidden_rows,
                )?;
            } else {
                block_commit_and_bidirectional_into(
                    &mut self.model,
                    commit_tokens,
                    &self.scratch.h[..h_len],
                    &mut self.scratch.hidden_rows,
                )?;
            }
            self.head_logits_into(rows)?;
            // The encoder's output is the final norm applied to the residual
            // stream; the head reads that, not the raw rows.
            if self.capture {
                out.hidden = self.scratch.normed[..h_len].to_vec();
            }
            let logits = &mut self.scratch.logits[..rows * vocab];
            if !self.config.replaid_disable_output_prior {
                add_prior(logits, z, rows, vocab, ed, alpha / sigma_sq, &self.e);
            }
            let x_cond = softmax_e(logits, &self.e, rows, vocab, ed);
            out.x_guided = x_cond.clone();
            out.x_cond = x_cond;
            if keep_logits {
                out.logits = logits.to_vec();
            }
            out.nfe = 1;
            return Ok(out);
        }

        // Both branches in one pass: the conditional block over the prefix and
        // the unconditional one with none, at the same positions, so every
        // weight is read once per step instead of twice.
        self.scratch.both.clear();
        self.scratch
            .both
            .extend_from_slice(&self.scratch.h[..h_len]);
        self.scratch
            .both
            .extend_from_slice(&self.scratch.h_uncond[..h_len]);
        if commit_tokens.is_empty() {
            block_guided_into(
                &mut self.model,
                &self.scratch.both,
                &mut self.scratch.hidden_rows,
            )?;
        } else {
            block_commit_and_guided_into(
                &mut self.model,
                commit_tokens,
                &self.scratch.both,
                &mut self.scratch.hidden_rows,
            )?;
        }
        self.head_logits_into(2 * rows)?;
        let split = rows * vocab;
        let (logits_c, logits_u) = self.scratch.logits[..2 * split].split_at_mut(split);
        if !self.config.replaid_disable_output_prior {
            add_prior(logits_u, z, rows, vocab, ed, alpha / sigma_sq, &self.e);
            add_prior(logits_c, z, rows, vocab, ed, alpha / sigma_sq, &self.e);
        }
        let x_uncond = softmax_e(logits_u, &self.e, rows, vocab, ed);
        let x_cond = softmax_e(logits_c, &self.e, rows, vocab, ed);
        if self.capture {
            out.hidden = self.scratch.normed[..h_len].to_vec();
        }
        out.nfe = 2;
        out.x_guided = x_uncond
            .iter()
            .zip(&x_cond)
            .map(|(u, c)| u + guidance * (c - u))
            .collect();
        out.x_cond = x_cond;
        if keep_logits {
            out.logits = logits_c.to_vec();
        }
        Ok(out)
    }

    /// The final norm and the head over `rows` encoder rows held in
    /// `self.scratch.hidden_rows`, writing into `self.scratch.normed` and
    /// `self.scratch.logits` without per-call heap allocations.
    fn head_logits_into(&mut self, rows: usize) -> Result<(), ForwardError> {
        let width = self.hidden;
        let vocab = self.vocab;
        let hidden_rows = &self.scratch.hidden_rows;
        if hidden_rows.len() != rows * width {
            return Err(shape_error(format!(
                "block of {} values is not {rows} rows of {width}",
                hidden_rows.len()
            )));
        }
        let ForwardModel {
            instance, scratch, ..
        } = &mut self.model;
        let norm = instance
            .head_input
            .norm()
            .ok_or_else(|| unsupported("a stream head has no output norm"))?;
        let eps = instance.rms_epsilon;
        self.scratch.normed.resize(rows * width, 0.0);
        for r in 0..rows {
            let row = r * width;
            mantle_ops::norm::rms_norm(
                &mut self.scratch.normed[row..row + width],
                &hidden_rows[row..row + width],
                &norm.values,
                eps,
            );
        }
        // The head is a plain [vocab, hidden] projection of the normed rows.
        self.scratch.logits.resize(rows * vocab, 0.0);
        project(
            scratch,
            &mut self.scratch.logits[..rows * vocab],
            &self.head,
            &self.scratch.normed[..rows * width],
            rows,
        )
    }
}

/// `dst[rows, w.rows] = src[rows, w.cols] @ w^T` through the shared dispatcher,
/// reusing the forward model's activation-quantisation scratch.
fn project(
    scratch: &mut Scratch,
    dst: &mut [f32],
    weight: &Weight,
    src: &[f32],
    rows: usize,
) -> Result<(), ForwardError> {
    project_rows(
        dst,
        weight,
        src,
        rows,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )
}

fn shape_error(message: String) -> ForwardError {
    ForwardError::Shape {
        tensor: "nemotron_labs_sigma".to_string(),
        message,
    }
}

/// `x / (1 + exp(-x))`'s denominator, in f64: `sigmoid(x)`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Variance-preserving schedule identities at negative log-SNR `gamma`, in f64:
/// `(alpha_sq, sigma_sq, alpha, z_var)`.
pub fn vp_params(gamma: f64, embed_dim: usize) -> (f64, f64, f64, f64) {
    let alpha_sq = sigmoid(-gamma);
    let sigma_sq = sigmoid(gamma);
    let alpha = alpha_sq.sqrt();
    let z_var = alpha_sq / embed_dim as f64 + sigma_sq;
    (alpha_sq, sigma_sq, alpha, z_var)
}

/// `_gamma_embed`: 32 sines then 32 cosines of `exp(linspace(-5, 5, 32)) * gamma`.
pub fn gamma_embed(gamma: f64) -> [f32; GAMMA_EMBED] {
    let half = GAMMA_EMBED / 2;
    let mut out = [0.0f32; GAMMA_EMBED];
    for (i, value) in out.iter_mut().enumerate().take(half) {
        let t = -5.0 + 10.0 * (i as f64) / ((half - 1) as f64);
        let freq = t.exp();
        *value = (freq * gamma).sin() as f32;
    }
    for (i, value) in out.iter_mut().enumerate().skip(half) {
        let t = -5.0 + 10.0 * ((i - half) as f64) / ((half - 1) as f64);
        let freq = t.exp();
        *value = (freq * gamma).cos() as f32;
    }
    out
}

/// Rows of `E` re-normalised to the unit sphere as `m / (|m| + 1e-8)`.
pub fn normalise_embedding_table(
    raw: &[f32],
    vocab: usize,
    embed_dim: usize,
) -> Result<Vec<f32>, LoadError> {
    if raw.len() != vocab * embed_dim {
        return Err(LoadError::Shape {
            name: "replaid_embedding_matrix.matrix".to_string(),
            message: format!("{} values, expected {}", raw.len(), vocab * embed_dim),
        });
    }
    let mut out = raw.to_vec();
    for row in out.chunks_mut(embed_dim) {
        let mut sum = 0.0f64;
        for &value in row.iter() {
            sum += f64::from(value) * f64::from(value);
        }
        let norm = sum.sqrt() as f32;
        let scale = 1.0 / (norm + 1e-8);
        for value in row.iter_mut() {
            *value *= scale;
        }
    }
    Ok(out)
}

/// Logit delta below which `exp(d) as f32` rounds to exact `0.0f32`
/// (`ln(2^-150) ≈ -103.972`). Skipping entries at or below this threshold
/// avoids both `exp` and the 16-wide embedding load while keeping finite-table
/// outputs bit-identical.
const SOFTMAX_F32_UNDERFLOW: f64 = -104.0;

/// Add the output prior `(alpha / sigma^2) * z @ E^T` to `[rows, vocab]` logits.
///
/// The coefficient reaches 225 at the clean end of the schedule, so this term
/// is f32 logits plus an f64-dot-product nudge, never a lower-precision
/// epilogue on the head.
pub fn add_prior(
    logits: &mut [f32],
    z: &[f64],
    rows: usize,
    vocab: usize,
    embed_dim: usize,
    coef: f64,
    e: &[f32],
) {
    debug_assert_eq!(logits.len(), rows * vocab);
    debug_assert_eq!(z.len(), rows * embed_dim);
    debug_assert_eq!(e.len(), vocab * embed_dim);
    if rows == 0 || vocab == 0 {
        return;
    }
    // Every logit is its own dot product, so any split gives the same bits;
    // fixed chunks of the flat `[rows, vocab]` array keep the threads even
    // whatever the row count, while inner spans walk contiguous vocab runs so
    // the hot loop has no per-element division or modulo.
    logits
        .par_chunks_mut(PRIOR_CHUNK)
        .enumerate()
        .for_each(|(chunk, values)| {
            let mut idx = chunk * PRIOR_CHUNK;
            let mut rem = values;
            while !rem.is_empty() {
                let r = idx / vocab;
                let v = idx % vocab;
                let take = rem.len().min(vocab - v);
                let (seg, rest) = rem.split_at_mut(take);
                add_prior_span(
                    seg,
                    &z[r * embed_dim..(r + 1) * embed_dim],
                    &e[v * embed_dim..(v + take) * embed_dim],
                    embed_dim,
                    coef,
                );
                idx += take;
                rem = rest;
            }
        });
}

fn add_prior_span(dst: &mut [f32], zr: &[f64], e_span: &[f32], embed_dim: usize, coef: f64) {
    if embed_dim == 16 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is verified by runtime detection above, and
            // `add_prior_span_16_avx2` asserts all slice lengths before pointer
            // arithmetic.
            unsafe {
                add_prior_span_16_avx2(dst, zr, e_span, coef);
            }
            return;
        }
        add_prior_span_16_scalar(dst, zr, e_span, coef);
        return;
    }
    for (value, er) in dst.iter_mut().zip(e_span.chunks_exact(embed_dim)) {
        let mut prior = 0.0f64;
        for i in 0..embed_dim {
            prior += zr[i] * f64::from(er[i]);
        }
        *value += (coef * prior) as f32;
    }
}

fn add_prior_span_16_scalar(dst: &mut [f32], zr: &[f64], e_span: &[f32], coef: f64) {
    let zr: [f64; 16] = zr.try_into().expect("zr width 16");
    let (e_chunks, _) = e_span.as_chunks::<16>();
    for (value, er) in dst.iter_mut().zip(e_chunks) {
        let mut prior = 0.0f64;
        for i in 0..16 {
            prior += zr[i] * f64::from(er[i]);
        }
        *value += (coef * prior) as f32;
    }
}

/// Vectorised `add_prior` over 4 consecutive vocab entries at a time for
/// `embed_dim == 16`. Each lane accumulates `i = 0..16` with `mul` then `add`
/// (no FMA), so every output logit is bit-identical to `add_prior_span_16_scalar`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_prior_span_16_avx2(dst: &mut [f32], zr: &[f64], e_span: &[f32], coef: f64) {
    use std::arch::x86_64::*;

    assert_eq!(zr.len(), 16);
    assert_eq!(e_span.len(), dst.len() * 16);

    let vcoef = _mm256_set1_pd(coef);
    let n4 = dst.len() & !3;
    let dst_ptr = dst.as_mut_ptr();
    let e_ptr = e_span.as_ptr();

    let mut v = 0usize;
    while v < n4 {
        let mut acc = _mm256_setzero_pd();
        let ep = unsafe { e_ptr.add(v * 16) };
        for g in 0..4 {
            let col = g * 4;
            let (r0, r1, r2, r3) = unsafe {
                (
                    _mm_loadu_ps(ep.add(col)),
                    _mm_loadu_ps(ep.add(16 + col)),
                    _mm_loadu_ps(ep.add(32 + col)),
                    _mm_loadu_ps(ep.add(48 + col)),
                )
            };
            // Transpose 4x4 f32 block so each column register holds 4 vocab
            // entries for one `embed_dim` coordinate.
            let t0 = _mm_unpacklo_ps(r0, r1);
            let t1 = _mm_unpackhi_ps(r0, r1);
            let t2 = _mm_unpacklo_ps(r2, r3);
            let t3 = _mm_unpackhi_ps(r2, r3);
            let cols = [
                _mm_movelh_ps(t0, t2),
                _mm_movehl_ps(t2, t0),
                _mm_movelh_ps(t1, t3),
                _mm_movehl_ps(t3, t1),
            ];
            for (k, c) in cols.into_iter().enumerate() {
                let zv = _mm256_set1_pd(zr[col + k]);
                let ev = _mm256_cvtps_pd(c);
                acc = _mm256_add_pd(acc, _mm256_mul_pd(zv, ev));
            }
        }
        let delta = _mm256_cvtpd_ps(_mm256_mul_pd(vcoef, acc));
        unsafe {
            let cur = _mm_loadu_ps(dst_ptr.add(v));
            _mm_storeu_ps(dst_ptr.add(v), _mm_add_ps(cur, delta));
        }
        v += 4;
    }
    if n4 < dst.len() {
        add_prior_span_16_scalar(&mut dst[n4..], zr, &e_span[n4 * 16..], coef);
    }
}

/// Logits per `add_prior` task: large enough that scheduling is noise next to
/// 4096 sixteen-wide f64 dot products, small enough to spread one block over
/// every thread.
const PRIOR_CHUNK: usize = 4096;

/// `softmax(logits) @ E` for every row, the reference's `F.softmax(logits) @ E`.
///
/// Max-subtracted softmax with exact `exp`, weights accumulated in f64, and the
/// 16 outputs summed in f64 over all `vocab` rows. `logits` is `[rows, vocab]`,
/// `e` is `[vocab, embed_dim]`.
pub fn softmax_e(
    logits: &[f32],
    e: &[f32],
    rows: usize,
    vocab: usize,
    embed_dim: usize,
) -> Vec<f64> {
    debug_assert_eq!(logits.len(), rows * vocab);
    debug_assert_eq!(e.len(), vocab * embed_dim);
    let mut out = vec![0.0f64; rows * embed_dim];
    // Rows run in parallel; each row's reduction stays on one thread in vocab
    // order, so the sums, and the bits, do not depend on the thread count.
    out.par_chunks_mut(embed_dim)
        .zip(logits.par_chunks(vocab))
        .for_each(|(dst, row)| softmax_e_row(row, e, embed_dim, dst));
    out
}

/// `softmax(row) @ E` for one row of logits into `dst`, f64 accumulators in
/// vocab order.
fn softmax_e_row(row: &[f32], e: &[f32], embed_dim: usize, dst: &mut [f64]) {
    if embed_dim == 16 {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is verified by runtime detection above, and
            // `softmax_e_row_16_avx2` asserts all slice lengths before pointer
            // arithmetic.
            unsafe {
                softmax_e_row_16_avx2(row, e, dst);
            }
            return;
        }
        softmax_e_row_16_scalar(row, e, dst);
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &value in row {
        if value > max {
            max = value;
        }
    }
    let max64 = f64::from(max);
    let mut sum = 0.0f64;
    let mut acc = vec![0.0f64; embed_dim];
    for (v, &logit) in row.iter().enumerate() {
        let d = f64::from(logit) - max64;
        if d <= SOFTMAX_F32_UNDERFLOW {
            continue;
        }
        let w = f64::from(d.exp() as f32);
        sum += w;
        let row_e = &e[v * embed_dim..(v + 1) * embed_dim];
        for i in 0..embed_dim {
            acc[i] += w * f64::from(row_e[i]);
        }
    }
    for i in 0..embed_dim {
        dst[i] = acc[i] / sum;
    }
}

fn softmax_e_row_16_scalar(row: &[f32], e: &[f32], dst: &mut [f64]) {
    let mut max = f32::NEG_INFINITY;
    for &value in row {
        if value > max {
            max = value;
        }
    }
    let max64 = f64::from(max);
    let mut sum = 0.0f64;
    // The shipped table width: two eight-lane accumulators, so the sum order
    // is fixed and does not depend on the table layout.
    let mut acc0 = [0.0f64; 8];
    let mut acc1 = [0.0f64; 8];
    for (v, &logit) in row.iter().enumerate() {
        let d = f64::from(logit) - max64;
        if d <= SOFTMAX_F32_UNDERFLOW {
            continue;
        }
        let w = f64::from(d.exp() as f32);
        sum += w;
        let row_e = &e[v * 16..(v + 1) * 16];
        for i in 0..8 {
            acc0[i] += w * f64::from(row_e[i]);
            acc1[i] += w * f64::from(row_e[i + 8]);
        }
    }
    for i in 0..8 {
        dst[i] = acc0[i] / sum;
        dst[i + 8] = acc1[i] / sum;
    }
}

/// Vectorised `softmax(row) @ E` for `embed_dim == 16`. Each of the 16 output
/// lanes accumulates in vocab order with `mul` then `add` (no FMA), so every
/// output is bit-identical to `softmax_e_row_16_scalar`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn softmax_e_row_16_avx2(row: &[f32], e: &[f32], dst: &mut [f64]) {
    use std::arch::x86_64::*;

    assert_eq!(e.len(), row.len() * 16);
    assert_eq!(dst.len(), 16);

    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let n8 = row.len() & !7;
    let row_ptr = row.as_ptr();
    let mut idx = 0usize;
    while idx < n8 {
        let v = unsafe { _mm256_loadu_ps(row_ptr.add(idx)) };
        // `_mm256_max_ps(v, vmax)` returns the second operand (`vmax`) when
        // `v` is NaN, matching `if value > max { max = value }`.
        vmax = _mm256_max_ps(v, vmax);
        idx += 8;
    }
    let mut lanes = [0.0f32; 8];
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), vmax);
    }
    let mut max = f32::NEG_INFINITY;
    for value in lanes {
        if value > max {
            max = value;
        }
    }
    for &value in &row[n8..] {
        if value > max {
            max = value;
        }
    }

    let max64 = f64::from(max);
    let mut sum = 0.0f64;
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    let e_ptr = e.as_ptr();

    for (v, &logit) in row.iter().enumerate() {
        let d = f64::from(logit) - max64;
        if d <= SOFTMAX_F32_UNDERFLOW {
            continue;
        }
        let w = f64::from(d.exp() as f32);
        sum += w;
        let vw = _mm256_set1_pd(w);
        let ep = unsafe { e_ptr.add(v * 16) };
        unsafe {
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(ep))));
            a1 = _mm256_add_pd(
                a1,
                _mm256_mul_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(ep.add(4)))),
            );
            a2 = _mm256_add_pd(
                a2,
                _mm256_mul_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(ep.add(8)))),
            );
            a3 = _mm256_add_pd(
                a3,
                _mm256_mul_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(ep.add(12)))),
            );
        }
    }

    let vsum = _mm256_set1_pd(sum);
    let dst_ptr = dst.as_mut_ptr();
    unsafe {
        _mm256_storeu_pd(dst_ptr, _mm256_div_pd(a0, vsum));
        _mm256_storeu_pd(dst_ptr.add(4), _mm256_div_pd(a1, vsum));
        _mm256_storeu_pd(dst_ptr.add(8), _mm256_div_pd(a2, vsum));
        _mm256_storeu_pd(dst_ptr.add(12), _mm256_div_pd(a3, vsum));
    }
}

// ---------------------------------------------------------------------------
// Schedules, samplers and the noise stream
// ---------------------------------------------------------------------------

/// The gamma grid: how the negative log-SNR walks from noisy to clean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeSchedule {
    /// Linear in gamma from `gamma_1` (noisy) to `gamma_0` (clean).
    LogSnr,
    /// Karras rho-warped grid over `sigma = exp(gamma / 2)`.
    EdmSigma,
}

impl TimeSchedule {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "log_snr" | "logsnr" => Some(Self::LogSnr),
            "edm_sigma" | "edm" => Some(Self::EdmSigma),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::LogSnr => "log_snr",
            Self::EdmSigma => "edm_sigma",
        }
    }

    /// `steps + 1` gammas, noisy first, built in f64 like the reference: the
    /// endpoints drift if the grid is built in f32.
    pub fn grid(self, steps: usize, gamma_0: f64, gamma_1: f64, rho: f64) -> Vec<f64> {
        let steps = steps.max(1);
        match self {
            Self::LogSnr => (0..=steps)
                .map(|i| gamma_1 + (gamma_0 - gamma_1) * (i as f64) / (steps as f64))
                .collect(),
            Self::EdmSigma => {
                let rho = if rho > 0.0 { rho } else { 7.0 };
                let sigma_max = (gamma_1 / 2.0).exp();
                let sigma_min = (gamma_0 / 2.0).exp();
                let inv = 1.0 / rho;
                let last = steps as f64;
                (0..=steps)
                    .map(|i| {
                        let sigma = (sigma_max.powf(inv)
                            + (i as f64) / last * (sigma_min.powf(inv) - sigma_max.powf(inv)))
                        .powf(rho);
                        2.0 * sigma.max(1e-30).ln()
                    })
                    .collect()
            }
        }
    }
}

/// The transition applied between two grid points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    /// Ancestral: re-noise with `c` of the next level's variance.
    Ddpm,
    /// Deterministic: step straight to `alpha_s x_hat + sigma_s eps`.
    Ddim,
    /// The Phased DMD native transition: re-noise the clean estimate with fresh
    /// Gaussian noise at the next level.
    FreshX0,
}

impl Sampler {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "ddpm" => Some(Self::Ddpm),
            "ddim" => Some(Self::Ddim),
            "fresh_x0" | "freshx0" => Some(Self::FreshX0),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ddpm => "ddpm",
            Self::Ddim => "ddim",
            Self::FreshX0 => "fresh_x0",
        }
    }
}

/// The final readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastStep {
    Argmax,
    Softmax,
}

impl LastStep {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "argmax" => Some(Self::Argmax),
            "softmax" => Some(Self::Softmax),
            _ => None,
        }
    }
}

/// Which gamma endpoints to use.
///
/// The shipped base and instruct configs omit `schedule_parameterization`, so
/// the reference builds `legacy` bounds (-3, 6) and loads the checkpoint's own
/// `gamma_bounds.endpoint_values` as an unexpected key. The checkpoint values
/// are the ones the weights were trained with, so they are the default;
/// `Legacy` exists to reproduce the alternative, and the run prints which one
/// it used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GammaBounds {
    Checkpoint,
    Legacy,
}

impl GammaBounds {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "checkpoint" | "ckpt" => Some(Self::Checkpoint),
            "legacy" => Some(Self::Legacy),
            _ => None,
        }
    }
}

/// A standard normal stream.
///
/// Torch's generator cannot be reproduced outside torch, so a run that must
/// match a recorded one takes its noise from [`InjectedNoise`].
pub trait NoiseSource {
    /// Fill `out` with N(0, 1) samples.
    fn fill_normal(&mut self, out: &mut [f64]);
    /// One U(0, 1) sample, for the softmax readout.
    fn uniform(&mut self) -> f64;
}

/// SplitMix64 seeded per stream, Box-Muller for the normals, with the second
/// value of each pair kept for the next draw.
pub struct SplitMix64Noise {
    state: u64,
    spare: Option<f64>,
}

impl SplitMix64Noise {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x1234_5678_9ABC_DEF0),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on (0, 1); the offset keeps `ln` away from zero.
    fn unit_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    fn pair(&mut self) -> (f64, f64) {
        let u1 = self.unit_open();
        let u2 = self.unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

impl NoiseSource for SplitMix64Noise {
    fn fill_normal(&mut self, out: &mut [f64]) {
        let mut index = 0;
        if let (Some(spare), Some(slot)) = (self.spare.take(), out.first_mut()) {
            *slot = spare;
            index = 1;
        }
        while index + 1 < out.len() {
            let (a, b) = self.pair();
            out[index] = a;
            out[index + 1] = b;
            index += 2;
        }
        if index < out.len() {
            let (a, b) = self.pair();
            out[index] = a;
            self.spare = Some(b);
        }
    }

    fn uniform(&mut self) -> f64 {
        self.unit_open()
    }
}

/// Replays a recorded stream and refuses to run past its end: a fixture run must
/// not quietly invent the noise it was supposed to be compared on.
pub struct InjectedNoise {
    stream: Vec<f64>,
    at: usize,
}

impl InjectedNoise {
    pub fn new(stream: Vec<f64>) -> Self {
        Self { stream, at: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.stream.len().saturating_sub(self.at)
    }
}

impl NoiseSource for InjectedNoise {
    fn fill_normal(&mut self, out: &mut [f64]) {
        assert!(
            self.at + out.len() <= self.stream.len(),
            "injected noise exhausted: wanted {} more values, {} left",
            out.len(),
            self.remaining()
        );
        out.copy_from_slice(&self.stream[self.at..self.at + out.len()]);
        self.at += out.len();
    }

    /// Maps a recorded normal draw through the normal CDF, so one stream serves
    /// both draws. Only the softmax readout uses it.
    fn uniform(&mut self) -> f64 {
        let mut one = [0.0f64];
        self.fill_normal(&mut one);
        let u = 0.5 * (1.0 + erf(one[0] / std::f64::consts::SQRT_2));
        u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    }
}

/// Abramowitz and Stegun 7.1.26: absolute error below 1.5e-7, far inside what a
/// replay of a recorded draw needs.
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592;
    sign * (1.0 - poly * t * (-x * x).exp())
}

/// Everything the block driver needs that is not a weight.
#[derive(Clone, Debug)]
pub struct SampleConfig {
    /// Denoising steps per block. NFE per block is `steps + 1`, doubled with
    /// guidance on intermediate steps (and on readout when an observer or
    /// softmax readout is active).
    pub steps: usize,
    /// Tokens decoded per block.
    pub block_length: usize,
    pub sampler: Sampler,
    pub time_schedule: TimeSchedule,
    /// Classifier-free guidance weight, in clean-embedding space.
    pub cfg: f64,
    /// Score temperature: divides `epsilon`. 1.0 is off.
    pub score_temp: f64,
    pub last_step: LastStep,
    pub gamma_bounds: GammaBounds,
    /// Karras rho for the `edm_sigma` grid.
    pub time_rho: f64,
    /// Override checkpoint `replaid_selfcond`: `None` follows the checkpoint
    /// config, `Some(false)` turns self-conditioning off (needed for
    /// checkpoints whose `config.json` sets `replaid_selfcond: true` while
    /// `generation_config.json` specifies `self_conditioning: "off"`), and
    /// `Some(true)` requires self-conditioning to be enabled.
    pub self_conditioning: Option<bool>,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            steps: 32,
            block_length: 32,
            sampler: Sampler::Ddpm,
            time_schedule: TimeSchedule::EdmSigma,
            cfg: 1.0,
            score_temp: 1.0,
            last_step: LastStep::Argmax,
            gamma_bounds: GammaBounds::Checkpoint,
            time_rho: 7.0,
            self_conditioning: None,
        }
    }
}

/// Per-NFE / per-round progress snapshot delivered via [`GenerateHooks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenoiseProgress {
    /// Zero-based block index (diffusion) or round index (self-speculative).
    pub block_index: usize,
    /// Zero-based step within the block or round (`0..total_steps`).
    pub step: usize,
    /// Total steps in this block (`steps + 1`) or round (`diffusion_calls` for
    /// draft, `1` for verify).
    pub total_steps: usize,
    /// Phase label: `"diffusion"`, `"spec_draft"`, or `"spec_verify"`.
    pub mode: &'static str,
}

/// Optional per-NFE cancellation flag and progress callback for generation.
#[derive(Default)]
pub struct GenerateHooks<'a> {
    pub cancel: Option<&'a AtomicBool>,
    pub on_progress: Option<&'a mut dyn FnMut(DenoiseProgress)>,
}

impl<'a> GenerateHooks<'a> {
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    fn report(&mut self, progress: DenoiseProgress) {
        if let Some(cb) = self.on_progress.as_deref_mut() {
            cb(progress);
        }
    }
}

/// What a sampling run cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct SampleStats {
    /// Denoiser calls, summed over blocks.
    pub nfe: usize,
    pub blocks: usize,
    /// Prompt prefill time, timed directly around the delta `encode_clean` pass.
    pub prompt_duration: Duration,
    /// Denoising time, excluding the prompt prefill and the commit passes.
    pub denoise: Duration,
    /// Commit-pass time.
    pub commit: Duration,
    /// True when generation stopped early because `cancel` was set.
    pub cancelled: bool,
}

/// Watches every denoiser call. The fixture comparison needs the per-NFE
/// state, which the driver itself has no reason to keep.
pub trait StepObserver {
    fn on_step(&mut self, block: usize, step: usize, gamma: f64, out: &Denoise, z: &[f64]);

    /// Whether the observer inspects `out.logits` or `out.x_guided` on every
    /// step. Defaults to `true`; [`NoObserver`] overrides to `false` so
    /// backends can skip host logit transfers on intermediate steps.
    fn needs_logits(&self) -> bool {
        true
    }
}

/// The observer a plain run uses.
pub struct NoObserver;

impl StepObserver for NoObserver {
    fn on_step(&mut self, _block: usize, _step: usize, _gamma: f64, _out: &Denoise, _z: &[f64]) {}

    fn needs_logits(&self) -> bool {
        false
    }
}

/// The speculative decoder's fixed contract, from `generation_config.json`.
#[derive(Clone, Debug)]
pub struct SpecConfig {
    /// Rows the diffusion head drafts per round.
    pub draft_width: usize,
    /// Denoiser calls per round; the native release uses 1.
    pub diffusion_calls: usize,
    pub gamma_bounds: GammaBounds,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            draft_width: 32,
            diffusion_calls: 1,
            gamma_bounds: GammaBounds::Checkpoint,
        }
    }
}

/// What the speculative decoder did.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    pub rounds: usize,
    /// Drafted tokens accepted, excluding bonus tokens.
    pub accepted: usize,
    /// Draft tokens drawn from the denoiser, which varies when the draft width adapts.
    pub drafted: usize,
    pub committed: usize,
    /// The paper's AL: accepted draft tokens per round.
    pub mean_accepted_length: f64,
    pub nfe: usize,
    /// Prompt prefill time, timed directly around the delta `encode_clean_ar` pass.
    pub prompt_duration: Duration,
    pub draft: Duration,
    pub verify: Duration,
    /// True when generation stopped early because `cancel` was set.
    pub cancelled: bool,
}

/// One grid transition.
///
/// `z` is updated in place from the guided estimate at `gamma_t` to the state at
/// `gamma_s`. Guidance and score temperature have already been applied to
/// `x_guided`; the score temperature rescales `epsilon` here because it changes
/// the transition, not the estimate the readout sees.
pub fn transition(
    sampler: Sampler,
    z: &mut [f64],
    x_guided: &[f64],
    gamma_t: f64,
    gamma_s: f64,
    score_temp: f64,
    noise: &mut dyn NoiseSource,
) {
    debug_assert_eq!(z.len(), x_guided.len());
    let alpha_sq_t = sigmoid(-gamma_t);
    let sigma_t = sigmoid(gamma_t).sqrt();
    let alpha_t = alpha_sq_t.sqrt();
    let alpha_sq_s = sigmoid(-gamma_s);
    let alpha_s = alpha_sq_s.sqrt();
    let sigma_s = sigmoid(gamma_s).sqrt();

    let mut x64 = vec![0.0f64; z.len()];
    let mut eps = vec![0.0f64; z.len()];
    for index in 0..z.len() {
        let x = x_guided[index];
        x64[index] = x;
        eps[index] = (z[index] - alpha_t * x) / sigma_t.max(1e-8);
    }
    if score_temp != 1.0 {
        for index in 0..z.len() {
            eps[index] /= score_temp;
            x64[index] = (z[index] - sigma_t * eps[index]) / alpha_t.max(1e-8);
        }
    }
    match sampler {
        Sampler::Ddim => {
            for index in 0..z.len() {
                z[index] = alpha_s * x64[index] + sigma_s * eps[index];
            }
        }
        Sampler::FreshX0 => {
            let mut fresh = vec![0.0f64; z.len()];
            noise.fill_normal(&mut fresh);
            for index in 0..z.len() {
                z[index] = alpha_s * x64[index] + sigma_s * fresh[index];
            }
        }
        Sampler::Ddpm => {
            // c = -expm1(gamma_s - gamma_t) = 1 - exp(gamma_s - gamma_t), in (0, 1)
            // because gamma decreases along the grid.
            let c = 1.0 - (gamma_s - gamma_t).exp();
            let retain = (1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt();
            let noise_scale = (c * (1.0 - alpha_sq_s)).max(0.0).sqrt();
            let mut fresh = vec![0.0f64; z.len()];
            noise.fill_normal(&mut fresh);
            for index in 0..z.len() {
                z[index] =
                    retain * z[index] + c * alpha_s * x64[index] + noise_scale * fresh[index];
            }
        }
    }
}

/// The longest agreeing draft prefix and the AR head's own token at the
/// mismatch: `draft[j]` is accepted while it equals the AR prediction for
/// position `j`, which is `next_ar` for `j == 0` and `ar_pred[j - 1]` after it.
pub fn acceptance(draft: &[i32], next_ar: i32, ar_pred: &[i32]) -> (usize, i32) {
    debug_assert!(ar_pred.len() >= draft.len());
    let mut k = 0usize;
    while k < draft.len() {
        let expected = if k == 0 { next_ar } else { ar_pred[k - 1] };
        if draft[k] != expected {
            break;
        }
        k += 1;
    }
    let bonus = if k == 0 { next_ar } else { ar_pred[k - 1] };
    (k, bonus)
}

fn argmax(row: &[f32]) -> i32 {
    let mut best = 0usize;
    for (i, &value) in row.iter().enumerate() {
        if value > row[best] {
            best = i;
        }
    }
    best as i32
}

/// The final readout: greedy, or one multinomial draw per row.
fn readout(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    last_step: LastStep,
    noise: &mut dyn NoiseSource,
) -> Vec<i32> {
    match last_step {
        LastStep::Argmax => (0..rows)
            .map(|r| argmax(&logits[r * vocab..(r + 1) * vocab]))
            .collect(),
        LastStep::Softmax => (0..rows)
            .map(|r| sample_row(&logits[r * vocab..(r + 1) * vocab], noise.uniform()))
            .collect(),
    }
}

/// One multinomial draw from a row of logits, max-subtracted and accumulated in
/// f64 so a long tail cannot lose the head of the distribution.
fn sample_row(row: &[f32], unit: f64) -> i32 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = row
        .iter()
        .map(|&value| (f64::from(value) - f64::from(max)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let target = unit * total;
    let mut running = 0.0f64;
    for (index, weight) in weights.iter().enumerate() {
        running += weight;
        if running >= target {
            return index as i32;
        }
    }
    (row.len() - 1) as i32
}

fn unsupported(message: &str) -> ForwardError {
    ForwardError::Unsupported {
        tensor: "nemotron_labs_sigma".to_string(),
        message: message.to_string(),
    }
}

fn gamma_endpoints_for(checkpoint_bounds: [f64; 2], bounds: GammaBounds) -> (f64, f64) {
    match bounds {
        GammaBounds::Checkpoint => (checkpoint_bounds[0], checkpoint_bounds[1]),
        GammaBounds::Legacy => (-3.0, 6.0),
    }
}

fn resolve_backend_config<B: SigmaBackend + ?Sized>(
    backend: &B,
    config: &SampleConfig,
) -> Result<SampleConfig, ForwardError> {
    let resolved = config.clone();
    let cfg = backend.config();
    let native = cfg.native_family == "phased_dmd";
    if native {
        // The reference defaults `steps` to `native_nfe` and refuses any
        // other value; `steps + 1` denoiser calls then run per block.
        let nfe = cfg.native_nfe;
        if nfe > 0 && resolved.steps != nfe {
            return Err(unsupported(&format!(
                "this Phased DMD checkpoint is trained for exactly steps={nfe}; \
                 steps={} would evaluate an untrained phase endpoint",
                resolved.steps
            )));
        }
    } else if resolved.sampler == Sampler::FreshX0 {
        return Err(unsupported(
            "fresh_x0 is the native sampler of Phased DMD checkpoints only",
        ));
    }
    if resolved.steps == 0 {
        return Err(unsupported("steps must be at least 1"));
    }
    if resolved.block_length < 2 || resolved.block_length > backend.max_batch() {
        return Err(unsupported(&format!(
            "block length {} is outside [2,{}]",
            resolved.block_length,
            backend.max_batch()
        )));
    }
    if resolved.self_conditioning == Some(true) && !backend.has_selfcond() {
        return Err(unsupported(
            "self-conditioning requested, but this checkpoint has no replaid_selfcond_linear.weight",
        ));
    }
    Ok(resolved)
}

/// Align `backend`'s KV cache with the longest common prefix of `cached_tokens`
/// and `prompt` (capped at `keep_at_most`), rewinding or resetting as needed.
/// Returns the retained prefix length `lcp`.
fn sync_prefix<B: SigmaBackend + ?Sized>(
    backend: &mut B,
    cached_tokens: &mut Vec<i32>,
    prompt: &[i32],
    keep_at_most: usize,
) -> Result<usize, ForwardError> {
    if backend.pos() != cached_tokens.len() {
        // An external caller mutated the backend KV cache directly (for example
        // `sigma.model.reset()` or `prefill`); discard our token record so we
        // never reuse stale positions.
        backend.reset();
        cached_tokens.clear();
    }
    let lcp = cached_tokens
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(keep_at_most);
    if lcp < cached_tokens.len() {
        if lcp == 0 {
            backend.reset();
            cached_tokens.clear();
        } else {
            backend.rewind_to(lcp)?;
            cached_tokens.truncate(lcp);
        }
    }
    Ok(lcp)
}

#[allow(clippy::too_many_arguments)]
fn run_generate<B: SigmaBackend + ?Sized>(
    backend: &mut B,
    cached_tokens: &mut Vec<i32>,
    prompt: &[i32],
    max_new: usize,
    config: &SampleConfig,
    noise: &mut dyn NoiseSource,
    on_block: &mut dyn FnMut(&[i32]) -> bool,
    hooks: &mut GenerateHooks<'_>,
    observer: &mut dyn StepObserver,
) -> Result<(Vec<i32>, SampleStats), ForwardError> {
    let config = resolve_backend_config(backend, config)?;
    let block = config.block_length;
    if max_new == 0 || prompt.is_empty() {
        return Ok((Vec::new(), SampleStats::default()));
    }
    let mut stats = SampleStats::default();
    if hooks.is_cancelled() {
        stats.cancelled = true;
        return Ok((Vec::new(), stats));
    }

    let (gamma_0, gamma_1) = gamma_endpoints_for(backend.gamma_bounds(), config.gamma_bounds);
    let grid = config
        .time_schedule
        .grid(config.steps, gamma_0, gamma_1, config.time_rho);
    let ed = backend.config().embed_dim;
    let vocab = backend.vocab();
    let use_selfcond = match config.self_conditioning {
        Some(flag) => flag && backend.has_selfcond(),
        None => backend.config().replaid_selfcond && backend.has_selfcond(),
    };

    // Reuse any matching KV prefix and encode only the delta prompt suffix.
    let lcp = sync_prefix(backend, cached_tokens, prompt, prompt.len())?;
    let delta = &prompt[lcp..];
    if !delta.is_empty() {
        let started = Instant::now();
        if let Err(err) = backend.encode_clean(delta) {
            cached_tokens.clear();
            return Err(err);
        }
        stats.prompt_duration = started.elapsed();
        cached_tokens.extend_from_slice(delta);
    }

    let mut committed: Vec<i32> = Vec::with_capacity(max_new);
    let mut pending_commit: Vec<i32> = Vec::new();
    let mut z = vec![0.0f64; block * ed];
    let total_steps = grid.len();
    while committed.len() < max_new {
        if hooks.is_cancelled() {
            stats.cancelled = true;
            break;
        }
        let block_index = stats.blocks;
        noise.fill_normal(&mut z);
        // Self-conditioning is within a block: the reference clears it at
        // the top of every block, so one block's final conditional mean
        // never seeds the next.
        let mut x_sc: Option<Vec<f64>> = None;
        let mut tokens = Vec::new();
        let mut cancelled = false;
        for (i, &gamma) in grid.iter().enumerate() {
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            hooks.report(DenoiseProgress {
                block_index,
                step: i,
                total_steps,
                mode: "diffusion",
            });
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            let is_last = i + 1 == total_steps;
            let need = if observer.needs_logits() {
                DenoiseNeed::Logits
            } else if is_last {
                match config.last_step {
                    LastStep::Argmax => DenoiseNeed::Argmax,
                    LastStep::Softmax => DenoiseNeed::ReadoutLogits,
                }
            } else {
                DenoiseNeed::Mean
            };
            let started = Instant::now();
            let out = if i == 0 && !pending_commit.is_empty() {
                match backend.denoise_step_with_commit(
                    &pending_commit,
                    &z,
                    block,
                    gamma,
                    x_sc.as_deref(),
                    config.cfg,
                    need,
                ) {
                    Ok(out) => {
                        cached_tokens.extend_from_slice(&pending_commit);
                        pending_commit.clear();
                        out
                    }
                    Err(err) => {
                        cached_tokens.clear();
                        return Err(err);
                    }
                }
            } else {
                backend.denoise_step(&z, block, gamma, x_sc.as_deref(), config.cfg, need)?
            };
            stats.denoise += started.elapsed();
            stats.nfe += out.nfe as usize;
            observer.on_step(block_index, i, gamma, &out, &z);
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            if is_last {
                tokens = if need == DenoiseNeed::Argmax {
                    out.argmax
                } else {
                    readout(&out.logits, block, vocab, config.last_step, noise)
                };
                break;
            }
            // Guidance and score temperature are extrapolations and are
            // never fed back; the self-conditioning signal is the raw
            // conditional mean, rounded to f32 as the reference does.
            if use_selfcond {
                x_sc = Some(out.x_cond.iter().map(|v| f64::from(*v as f32)).collect());
            }
            transition(
                config.sampler,
                &mut z,
                &out.x_guided,
                gamma,
                grid[i + 1],
                config.score_temp,
                noise,
            );
        }
        if cancelled {
            stats.cancelled = true;
            break;
        }
        let take = (max_new - committed.len()).min(tokens.len());
        let block_tokens: Vec<i32> = tokens[..take].to_vec();
        committed.extend_from_slice(&block_tokens);
        stats.blocks += 1;
        if !on_block(&block_tokens) || committed.len() >= max_new {
            if hooks.is_cancelled() {
                stats.cancelled = true;
            }
            break;
        }
        if hooks.is_cancelled() {
            stats.cancelled = true;
            break;
        }
        // Defer committing this block until step 0 of the next block so the
        // causal commit and first denoiser pass share every weight read.
        pending_commit = block_tokens;
    }
    Ok((committed, stats))
}

/// Snap the adaptive draft width across `{8, 16, 32}`, capped to `max_block`.
///
/// Widths below 16 stay fixed so fixed small-width configs behave identically.
fn next_adaptive_draft_width(
    cur: usize,
    max_block: usize,
    ema_accepted: f64,
    last_k: usize,
) -> usize {
    if max_block < 16 {
        return max_block;
    }
    if cur <= 8 {
        if max_block >= 16 && (ema_accepted >= 5.5 || last_k >= 7) {
            16.min(max_block)
        } else {
            8
        }
    } else if cur <= 16 {
        if max_block >= 32 && (ema_accepted >= 11.5 || last_k >= 14) {
            32.min(max_block)
        } else if ema_accepted < 4.5 && last_k < 5 {
            8
        } else {
            16.min(max_block)
        }
    } else if ema_accepted < 8.5 && last_k < 10 {
        16.min(max_block)
    } else {
        32.min(max_block)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generate_speculative<B: SigmaBackend + ?Sized>(
    backend: &mut B,
    cached_tokens: &mut Vec<i32>,
    prompt: &[i32],
    max_new: usize,
    config: &SpecConfig,
    noise: &mut dyn NoiseSource,
    on_block: &mut dyn FnMut(&[i32]) -> bool,
    hooks: &mut GenerateHooks<'_>,
) -> Result<(Vec<i32>, SpecStats), ForwardError> {
    if !backend.config().include_ar_head {
        return Err(unsupported(
            "self-speculative decoding needs the AR head; this checkpoint ships \
             diffusion weights only, so use the block sampler",
        ));
    }
    if !backend.has_ar_head() {
        return Err(unsupported(
            "self-speculative decoding needs `ar_head.weight` as the output projection",
        ));
    }
    let max_block = config.draft_width;
    if max_block < 2 || max_block > backend.max_batch() {
        return Err(unsupported(&format!(
            "draft width {max_block} is outside [2,{}]",
            backend.max_batch()
        )));
    }
    if config.diffusion_calls == 0 {
        return Err(unsupported("diffusion_calls must be at least 1"));
    }
    if max_new == 0 || prompt.is_empty() {
        return Ok((Vec::new(), SpecStats::default()));
    }
    let mut stats = SpecStats::default();
    if hooks.is_cancelled() {
        stats.cancelled = true;
        return Ok((Vec::new(), stats));
    }

    let ed = backend.config().embed_dim;
    let (gamma_0, gamma_1) = gamma_endpoints_for(backend.gamma_bounds(), config.gamma_bounds);
    let grid = TimeSchedule::LogSnr.grid(config.diffusion_calls, gamma_0, gamma_1, 7.0);

    // Keep at most `prompt.len() - 1` cached tokens so the final prompt token
    // always runs through `encode_clean_ar` to produce `next_ar`.
    let keep = sync_prefix(backend, cached_tokens, prompt, prompt.len() - 1)?;
    let delta = &prompt[keep..];
    let started = Instant::now();
    let next_ar_vec = match backend.encode_clean_ar(delta, true) {
        Ok(ids) => ids,
        Err(err) => {
            cached_tokens.clear();
            return Err(err);
        }
    };
    stats.prompt_duration = started.elapsed();
    cached_tokens.extend_from_slice(delta);
    let mut next_ar = next_ar_vec[0];

    let mut committed: Vec<i32> = Vec::with_capacity(max_new);
    let mut z = vec![0.0f64; max_block * ed];
    let mut cur_block = if max_block >= 16 { 8 } else { max_block };
    let mut ema_accepted = 3.5_f64;
    let mut pending_bonus: Option<i32> = None;
    while committed.len() < max_new {
        if hooks.is_cancelled() {
            stats.cancelled = true;
            break;
        }
        let round_index = stats.rounds;

        // 1. Draft a whole block from pure noise. Drafts never use
        //    self-conditioning or guidance.
        let started = Instant::now();
        stats.drafted += cur_block;
        let z_round = &mut z[..cur_block * ed];
        noise.fill_normal(z_round);
        let mut draft = Vec::new();
        let mut cancelled = false;
        for i in 0..config.diffusion_calls {
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            hooks.report(DenoiseProgress {
                block_index: round_index,
                step: i,
                total_steps: config.diffusion_calls,
                mode: "spec_draft",
            });
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            let is_last = i + 1 == config.diffusion_calls;
            let need = if is_last {
                DenoiseNeed::Argmax
            } else {
                DenoiseNeed::Mean
            };
            let out = if i == 0 && pending_bonus.is_some() {
                let bonus = pending_bonus.take().expect("checked Some");
                match backend.denoise_step_with_commit_ar(
                    &[bonus],
                    z_round,
                    cur_block,
                    grid[i],
                    None,
                    1.0,
                    need,
                ) {
                    Ok((ar_id, out)) => {
                        next_ar = ar_id;
                        cached_tokens.push(bonus);
                        out
                    }
                    Err(err) => {
                        cached_tokens.clear();
                        return Err(err);
                    }
                }
            } else {
                backend.denoise_step(z_round, cur_block, grid[i], None, 1.0, need)?
            };
            stats.nfe += out.nfe as usize;
            if hooks.is_cancelled() {
                cancelled = true;
                break;
            }
            if is_last {
                draft = out.argmax;
                break;
            }
            transition(
                Sampler::FreshX0,
                z_round,
                &out.x_guided,
                grid[i],
                grid[i + 1],
                1.0,
                noise,
            );
        }
        stats.draft += started.elapsed();
        if cancelled {
            stats.cancelled = true;
            break;
        }

        // 2. Verify: one causal pass over the draft, writing its K/V.
        //    `base` is read here so it includes a bonus committed by the
        //    fused draft step above.
        let base = backend.pos();
        hooks.report(DenoiseProgress {
            block_index: round_index,
            step: 0,
            total_steps: 1,
            mode: "spec_verify",
        });
        if hooks.is_cancelled() {
            stats.cancelled = true;
            break;
        }
        let started = Instant::now();
        let ar_pred = match backend.encode_clean_ar(&draft, false) {
            Ok(ids) => ids,
            Err(err) => {
                cached_tokens.clear();
                return Err(err);
            }
        };
        stats.verify += started.elapsed();

        // 3. Longest agreeing prefix, then the AR head's own token.
        let (k, bonus) = acceptance(&draft, next_ar, &ar_pred);
        let take = (max_new - committed.len()).min(k + 1);
        let mut new_ids: Vec<i32> = draft[..k].to_vec();
        new_ids.push(bonus);
        new_ids.truncate(take);
        committed.extend_from_slice(&new_ids);
        let accepted_kv = k.min(take);
        stats.accepted += accepted_kv;
        stats.rounds += 1;
        ema_accepted = if stats.rounds == 1 {
            k as f64
        } else {
            0.7 * ema_accepted + 0.3 * k as f64
        };
        cur_block = next_adaptive_draft_width(cur_block, max_block, ema_accepted, k);

        // 4. Always drop unaccepted draft KV rows before breaking or continuing
        //    so subsequent turns never see speculative tail entries.
        backend.rewind_to(base + accepted_kv)?;
        cached_tokens.extend_from_slice(&draft[..accepted_kv]);

        if !on_block(&new_ids) || committed.len() >= max_new {
            if hooks.is_cancelled() {
                stats.cancelled = true;
            }
            break;
        }
        if hooks.is_cancelled() {
            stats.cancelled = true;
            break;
        }

        // Give the bonus token its own keys (which differ from the draft's at
        // that position) so the next draft attends to it. The commit is
        // deferred to step 0 of the next block so it shares the first
        // denoiser pass.
        if take == k + 1 {
            pending_bonus = Some(bonus);
        } else if k > 0 {
            next_ar = ar_pred[take - 1];
        }
    }
    stats.committed = committed.len();
    stats.mean_accepted_length = if stats.rounds == 0 {
        0.0
    } else {
        stats.accepted as f64 / stats.rounds as f64
    };
    Ok((committed, stats))
}

impl SigmaBackend for Sigma {
    fn config(&self) -> &SigmaConfig {
        &self.config
    }

    fn gamma_bounds(&self) -> [f64; 2] {
        self.gamma_bounds
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn max_batch(&self) -> usize {
        self.model.max_batch()
    }

    fn max_seq_len(&self) -> usize {
        self.model.max_context()
    }

    fn has_ar_head(&self) -> bool {
        self.config.include_ar_head && self.model.instance.output.name() == "ar_head.weight"
    }

    fn has_selfcond(&self) -> bool {
        self.selfcond_linear.is_some()
    }

    fn pos(&self) -> usize {
        self.model.position()
    }

    fn reset(&mut self) {
        self.model.reset();
        self.cached_tokens.clear();
    }

    fn rewind_to(&mut self, pos: usize) -> Result<(), ForwardError> {
        if pos > self.model.position() {
            return Err(shape_error(format!(
                "cannot rewind KV to {pos} past current position {}",
                self.model.position()
            )));
        }
        self.model.set_position(pos);
        Ok(())
    }

    fn encode_clean(&mut self, tokens: &[i32]) -> Result<(), ForwardError> {
        crate::prefill::encode_clean(&mut self.model, tokens)?;
        Ok(())
    }

    fn encode_clean_ar(
        &mut self,
        tokens: &[i32],
        last_only: bool,
    ) -> Result<Vec<i32>, ForwardError> {
        let hidden = crate::prefill::encode_clean(&mut self.model, tokens)?;
        if last_only {
            let width = self.hidden;
            let start = (tokens.len() - 1) * width;
            self.ar_argmax(&hidden[start..start + width], 1)
        } else {
            self.ar_argmax(&hidden, tokens.len())
        }
    }

    fn denoise_step(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        self.denoise_with_need(z, rows, gamma, x_sc, guidance, need)
    }

    fn denoise_step_with_commit(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DenoiseNeed,
    ) -> Result<Denoise, ForwardError> {
        let readout_only =
            matches!(need, DenoiseNeed::Argmax | DenoiseNeed::ReadoutLogits) && !self.capture;
        let pass_rows = if guidance != 1.0 && !readout_only {
            2 * rows
        } else {
            rows
        };
        if !commit_tokens.is_empty() && commit_tokens.len() + pass_rows <= self.model.max_batch() {
            self.denoise_with_commit_and_need(commit_tokens, z, rows, gamma, x_sc, guidance, need)
        } else {
            if !commit_tokens.is_empty() {
                self.encode_clean(commit_tokens)?;
            }
            self.denoise_with_need(z, rows, gamma, x_sc, guidance, need)
        }
    }
}

impl Sigma {
    /// The gamma endpoints this run uses, printed by the caller so the choice is
    /// never implicit.
    pub fn gamma_endpoints(&self, bounds: GammaBounds) -> (f64, f64) {
        gamma_endpoints_for(self.gamma_bounds, bounds)
    }

    /// Resolve a sampling config against the checkpoint's own contract.
    ///
    /// A `phased_dmd` checkpoint is trained for exactly `native_nfe` denoiser
    /// calls, so any other step count evaluates an untrained phase endpoint. The
    /// reference refuses it, keyed on the explicit `native_family` and
    /// `native_nfe` keys; so does this.
    pub fn resolve_config(&self, config: &SampleConfig) -> Result<SampleConfig, ForwardError> {
        resolve_backend_config(self, config)
    }

    /// The block sampler, the reference's `generate`.
    ///
    /// `on_block` receives each committed block in order; returning `false`
    /// stops sampling. Stop strings and token budgets live in the caller, so the
    /// engine never needs a tokenizer.
    pub fn generate(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        self.generate_with_hooks_and_observer(
            prompt,
            max_new,
            config,
            noise,
            on_block,
            &mut hooks,
            &mut NoObserver,
        )
    }

    /// [`Sigma::generate`] with per-NFE cancellation and progress hooks.
    pub fn generate_with_hooks(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        self.generate_with_hooks_and_observer(
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
            &mut NoObserver,
        )
    }

    /// [`Sigma::generate`] with a per-NFE observer attached, for the reference
    /// comparison.
    pub fn generate_with_observer(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        observer: &mut dyn StepObserver,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        self.generate_with_hooks_and_observer(
            prompt, max_new, config, noise, on_block, &mut hooks, observer,
        )
    }

    /// [`Sigma::generate`] with both hooks and a per-NFE observer attached.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_hooks_and_observer(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
        observer: &mut dyn StepObserver,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        let mut cached = std::mem::take(&mut self.cached_tokens);
        let result = run_generate(
            self,
            &mut cached,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
            observer,
        );
        self.cached_tokens = cached;
        result
    }

    /// Self-speculative decoding, the reference's `generate_speculative`.
    ///
    /// The diffusion head drafts a block from pure noise, the AR head scores it
    /// in one causal pass, the longest agreeing prefix is kept and the AR head's
    /// own token is appended at the mismatch. Acceptance changes how many tokens
    /// a round commits, never which ones, so the output is the model's greedy AR
    /// output.
    pub fn generate_speculative(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SpecConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SpecStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        self.generate_speculative_with_hooks(prompt, max_new, config, noise, on_block, &mut hooks)
    }

    /// [`Sigma::generate_speculative`] with per-NFE cancellation and progress hooks.
    pub fn generate_speculative_with_hooks(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SpecConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
    ) -> Result<(Vec<i32>, SpecStats), ForwardError> {
        let mut cached = std::mem::take(&mut self.cached_tokens);
        let result = run_generate_speculative(
            self,
            &mut cached,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
        );
        self.cached_tokens = cached;
        result
    }

    /// Greedy tokens of already-encoded rows through the output projection: the
    /// AR head on a checkpoint that ships one.
    fn ar_argmax(&mut self, hidden_rows: &[f32], rows: usize) -> Result<Vec<i32>, ForwardError> {
        let width = self.hidden;
        let vocab = self.vocab;
        let ForwardModel {
            instance, scratch, ..
        } = &mut self.model;
        let norm = instance
            .head_input
            .norm()
            .ok_or_else(|| unsupported("a stream head has no output norm"))?;
        let eps = instance.rms_epsilon;
        self.scratch.normed.resize(rows * width, 0.0);
        for r in 0..rows {
            let row = r * width;
            mantle_ops::norm::rms_norm(
                &mut self.scratch.normed[row..row + width],
                &hidden_rows[row..row + width],
                &norm.values,
                eps,
            );
        }
        self.scratch.logits.resize(rows * vocab, 0.0);
        project_rows(
            &mut self.scratch.logits[..rows * vocab],
            &instance.output,
            &self.scratch.normed[..rows * width],
            rows,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        Ok((0..rows)
            .map(|r| argmax(&self.scratch.logits[r * vocab..(r + 1) * vocab]))
            .collect())
    }
}

/// Backend-agnostic Sigma session owning prefix KV tracking across turns.
///
/// Works over CPU [`Sigma`], CUDA `DeviceSigma`, or a boxed `dyn SigmaBackend`
/// using the exact same diffusion and self-speculative loops.
pub struct SigmaSession<B: SigmaBackend = Box<dyn SigmaBackend>> {
    backend: B,
    cached_tokens: Vec<i32>,
}

impl SigmaSession<Box<dyn SigmaBackend>> {
    /// Box any concrete [`SigmaBackend`] into a type-erased session.
    pub fn boxed<T: SigmaBackend + 'static>(backend: T) -> Self {
        Self::new(Box::new(backend))
    }
}

impl<B: SigmaBackend> SigmaSession<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            cached_tokens: Vec::new(),
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn config(&self) -> &SigmaConfig {
        self.backend.config()
    }

    pub fn vocab(&self) -> usize {
        self.backend.vocab()
    }

    pub fn embed_dim(&self) -> usize {
        self.backend.config().embed_dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.backend.max_seq_len()
    }

    pub fn gamma_bounds(&self) -> [f64; 2] {
        self.backend.gamma_bounds()
    }

    pub fn gamma_endpoints(&self, bounds: GammaBounds) -> (f64, f64) {
        gamma_endpoints_for(self.backend.gamma_bounds(), bounds)
    }

    pub fn resolve_config(&self, config: &SampleConfig) -> Result<SampleConfig, ForwardError> {
        resolve_backend_config(&self.backend, config)
    }

    pub fn cached_tokens(&self) -> &[i32] {
        &self.cached_tokens
    }

    pub fn reset(&mut self) {
        self.backend.reset();
        self.cached_tokens.clear();
    }

    pub fn generate(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        run_generate(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            &mut hooks,
            &mut NoObserver,
        )
    }

    pub fn generate_with_hooks(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        run_generate(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
            &mut NoObserver,
        )
    }

    pub fn generate_with_observer(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        observer: &mut dyn StepObserver,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        run_generate(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            &mut hooks,
            observer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_hooks_and_observer(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SampleConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
        observer: &mut dyn StepObserver,
    ) -> Result<(Vec<i32>, SampleStats), ForwardError> {
        run_generate(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
            observer,
        )
    }

    pub fn generate_speculative(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SpecConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SpecStats), ForwardError> {
        let mut hooks = GenerateHooks::default();
        run_generate_speculative(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            &mut hooks,
        )
    }

    pub fn generate_speculative_with_hooks(
        &mut self,
        prompt: &[i32],
        max_new: usize,
        config: &SpecConfig,
        noise: &mut dyn NoiseSource,
        on_block: &mut dyn FnMut(&[i32]) -> bool,
        hooks: &mut GenerateHooks<'_>,
    ) -> Result<(Vec<i32>, SpecStats), ForwardError> {
        run_generate_speculative(
            &mut self.backend,
            &mut self.cached_tokens,
            prompt,
            max_new,
            config,
            noise,
            on_block,
            hooks,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive f64 reference: max-subtracted softmax in f64, then `sum p_v E[v]`.
    fn reference_softmax_e(
        logits: &[f32],
        e: &[f32],
        rows: usize,
        vocab: usize,
        embed_dim: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * embed_dim];
        for r in 0..rows {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f64> = row
                .iter()
                .map(|&x| (f64::from(x) - f64::from(max)).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            for (v, &w) in weights.iter().enumerate() {
                for i in 0..embed_dim {
                    out[r * embed_dim + i] += w * f64::from(e[v * embed_dim + i]);
                }
            }
            for i in 0..embed_dim {
                out[r * embed_dim + i] /= sum;
            }
        }
        out
    }

    #[test]
    fn softmax_e_matches_the_f64_reference() {
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / 2147483648.0) - 0.5
        };
        for (vocab, embed_dim, rows) in [(7usize, 16usize, 2usize), (33, 4, 3), (16, 16, 5)] {
            let logits: Vec<f32> = (0..rows * vocab).map(|_| next() * 20.0).collect();
            let e: Vec<f32> = (0..vocab * embed_dim).map(|_| next()).collect();
            let got = softmax_e(&logits, &e, rows, vocab, embed_dim);
            let want = reference_softmax_e(&logits, &e, rows, vocab, embed_dim);
            for (index, (g, w)) in got.iter().zip(&want).enumerate() {
                // The weights are f32 by contract (the reference's softmax
                // output precision) and only the accumulation is f64, so the
                // gap to an all-f64 reference is f32 rounding on the weights.
                assert!(
                    (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                    "vocab {vocab} embed {embed_dim} index {index}: {g} vs {w}"
                );
            }
            // Each output row is a convex combination of table rows, so its
            // magnitude is bounded by the largest row entry.
            let bound = e.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64 + 1e-9;
            for value in &got {
                assert!(value.abs() <= bound, "convex combination left the hull");
            }
        }
    }

    #[test]
    fn softmax_e_is_invariant_to_a_logit_offset() {
        // A shifted logit row cannot change the mixture: the softmax removes it.
        let vocab = 11;
        let embed_dim = 16;
        let rows = 1;
        let e: Vec<f32> = (0..vocab * embed_dim).map(|i| (i as f32).sin()).collect();
        let logits: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.37).collect();
        let shifted: Vec<f32> = logits.iter().map(|x| x + 10.0).collect();
        let a = softmax_e(&logits, &e, rows, vocab, embed_dim);
        let b = softmax_e(&shifted, &e, rows, vocab, embed_dim);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "{x} vs {y}");
        }
    }

    #[test]
    fn prior_term_matches_a_hand_calculation() {
        // Two rows, three vocab entries, embed_dim 2: the prior is
        // coef * (z . E[v]) added to each logit.
        let vocab = 3;
        let embed_dim = 2;
        let rows = 2;
        let e = vec![1.0f32, 0.0, 0.0, 1.0, 0.5, 0.5];
        let z = vec![2.0f64, -1.0, -3.0, 4.0];
        let coef = 225.0;
        let mut logits = vec![0.0f32; rows * vocab];
        add_prior(&mut logits, &z, rows, vocab, embed_dim, coef, &e);
        let expected: [f64; 6] = [
            225.0 * 2.0,
            -225.0,
            225.0 * (0.5 * (2.0 - 1.0)),
            225.0 * -3.0,
            225.0 * 4.0,
            225.0 * (0.5 * (-3.0 + 4.0)),
        ];
        for (index, (&got, want)) in logits.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(got) - want).abs() <= 1e-3 * want.abs(),
                "index {index}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn gamma_embed_matches_the_reference_formula() {
        // Freqs are exp(linspace(-5, 5, 32)); 32 sines then 32 cosines. The
        // expected values are the reference `_gamma_embed` at gamma = 1.
        // Torch computes these in fp32, so agreement is at f32 trig accuracy,
        // not exact.
        let embed = gamma_embed(1.0);
        let pairs = [
            (0usize, 0.006_737_896_f32),
            (1, 0.009_302_858),
            (2, 0.012_844_157),
            (31, -0.687_693_66),
            (32, 0.999_977_3),
            (63, -0.726_000_96),
        ];
        for (index, want) in pairs {
            let got = embed[index];
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "index {index}: {got} vs {want}"
            );
        }
        // The second half is the cosine of the same angles.
        for i in 0..32 {
            let s = embed[i];
            let c = embed[i + 32];
            assert!(
                (s * s + c * c - 1.0).abs() < 1e-5,
                "row {i} is not on the circle"
            );
        }
    }

    #[test]
    fn log_snr_grid_is_linear_in_gamma() {
        let (gamma_0, gamma_1) = (-5.415_039_062_5, 4.854_888_183_593_75);
        let grid = TimeSchedule::LogSnr.grid(32, gamma_0, gamma_1, 7.0);
        assert_eq!(grid.len(), 33);
        assert!((grid[0] - gamma_1).abs() < 1e-12);
        assert!((grid[32] - gamma_0).abs() < 1e-12);
        let step = grid[1] - grid[0];
        for pair in grid.windows(2) {
            assert!((pair[1] - pair[0] - step).abs() < 1e-12);
        }
        // Noisy first, clean last: gamma decreases along the grid.
        assert!(step < 0.0);
    }

    #[test]
    fn edm_sigma_grid_is_the_karras_warp() {
        let (gamma_0, gamma_1) = (-5.415_039_062_5, 4.854_888_183_593_75);
        let grid = TimeSchedule::EdmSigma.grid(8, gamma_0, gamma_1, 7.0);
        assert_eq!(grid.len(), 9);
        assert!((grid[0] - gamma_1).abs() < 1e-9, "{}", grid[0]);
        assert!((grid[8] - gamma_0).abs() < 1e-9, "{}", grid[8]);
        for pair in grid.windows(2) {
            assert!(pair[1] < pair[0], "grid must be monotone: {pair:?}");
        }
        // The middle point is the rho-warp of sigma, not a linear gamma step.
        let rho = 7.0f64;
        let sigma_max = (gamma_1 / 2.0).exp();
        let sigma_min = (gamma_0 / 2.0).exp();
        let mid = (sigma_max.powf(1.0 / rho)
            + 0.5 * (sigma_min.powf(1.0 / rho) - sigma_max.powf(1.0 / rho)))
        .powf(rho);
        assert!((grid[4] - 2.0 * mid.ln()).abs() < 1e-9, "{}", grid[4]);
    }

    /// Independent hand calculation of the DDIM definition.
    #[test]
    fn ddim_step_matches_a_hand_calculation() {
        let (gamma_t, gamma_s) = (-2.0f64, -4.0f64);
        let z = [0.3f64, -1.2];
        let x = [0.9f64, 0.1];
        let alpha_t = sigmoid(-gamma_t).sqrt();
        let sigma_t = sigmoid(gamma_t).sqrt();
        let alpha_s = sigmoid(-gamma_s).sqrt();
        let sigma_s = sigmoid(gamma_s).sqrt();
        let expect: Vec<f64> = (0..2)
            .map(|i| {
                let eps = (z[i] - alpha_t * x[i]) / sigma_t;
                alpha_s * x[i] + sigma_s * eps
            })
            .collect();
        let mut noise = InjectedNoise::new(Vec::new());
        let mut got = z.to_vec();
        transition(
            Sampler::Ddim,
            &mut got,
            &x,
            gamma_t,
            gamma_s,
            1.0,
            &mut noise,
        );
        for (a, b) in got.iter().zip(&expect) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        // DDIM draws no noise.
        assert_eq!(noise.remaining(), 0);
    }

    /// A DDIM step between two identical gammas reconstructs its own state:
    /// `alpha x_hat + sigma eps` with `eps = (z - alpha x_hat)/sigma` is `z`.
    #[test]
    fn ddim_step_across_one_point_is_the_identity() {
        let gamma = -1.5f64;
        let z = [0.4f64, -0.7, 2.0];
        let x = [0.2f64, 0.5, -0.1];
        let mut got = z;
        let mut noise = InjectedNoise::new(Vec::new());
        transition(Sampler::Ddim, &mut got, &x, gamma, gamma, 1.0, &mut noise);
        for (a, b) in got.iter().zip(&z) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// DDPM against the ancestral update written out by hand, with the noise
    /// injected so the comparison is exact.
    #[test]
    fn ddpm_step_matches_a_hand_calculation() {
        let (gamma_t, gamma_s) = (-1.0f64, -3.0f64);
        let z = [0.6f64, -0.2];
        let x = [-0.4f64, 0.8];
        let draw = [0.25f64, -1.5];
        let alpha_sq_t = sigmoid(-gamma_t);
        let sigma_t = sigmoid(gamma_t).sqrt();
        let alpha_t = alpha_sq_t.sqrt();
        let alpha_sq_s = sigmoid(-gamma_s);
        let alpha_s = alpha_sq_s.sqrt();
        // c = -expm1(gamma_s - gamma_t) = 1 - exp(gamma_s - gamma_t)
        let c = -(gamma_s - gamma_t).exp_m1();
        let expect: Vec<f64> = (0..2)
            .map(|i| {
                let eps = (z[i] - alpha_t * x[i]) / sigma_t;
                let x64 = x[i];
                (1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z[i]
                    + c * alpha_s * x64
                    + (c * (1.0 - alpha_sq_s)).max(0.0).sqrt() * draw[i]
                    + 0.0 * eps
            })
            .collect();
        let mut noise = InjectedNoise::new(draw.to_vec());
        let mut got = z.to_vec();
        transition(
            Sampler::Ddpm,
            &mut got,
            &x,
            gamma_t,
            gamma_s,
            1.0,
            &mut noise,
        );
        for (a, b) in got.iter().zip(&expect) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        assert_eq!(noise.remaining(), 0);
    }

    #[test]
    fn ddpm_at_one_point_adds_nothing() {
        let gamma = -2.5f64;
        let z = [0.3f64, 1.1];
        let x = [0.7f64, -0.2];
        let mut got = z;
        let mut noise = InjectedNoise::new(vec![9.0, 9.0]);
        transition(Sampler::Ddpm, &mut got, &x, gamma, gamma, 1.0, &mut noise);
        // c = 0, so the noise term vanishes and the state is untouched.
        for (a, b) in got.iter().zip(&z) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    #[test]
    fn score_temperature_rescales_epsilon() {
        let (gamma_t, gamma_s) = (-2.0f64, -4.0f64);
        let z = [0.5f64];
        let x = [0.8f64];
        let alpha_t = sigmoid(-gamma_t).sqrt();
        let sigma_t = sigmoid(gamma_t).sqrt();
        let alpha_s = sigmoid(-gamma_s).sqrt();
        let sigma_s = sigmoid(gamma_s).sqrt();
        let temp = 0.3f64;
        let eps = (z[0] - alpha_t * x[0]) / sigma_t / temp;
        let x64 = (z[0] - sigma_t * eps) / alpha_t;
        let expect = alpha_s * x64 + sigma_s * eps;
        let mut noise = InjectedNoise::new(Vec::new());
        let mut got = z;
        transition(
            Sampler::Ddim,
            &mut got,
            &x,
            gamma_t,
            gamma_s,
            temp,
            &mut noise,
        );
        assert!((got[0] - expect).abs() < 1e-12, "{} vs {expect}", got[0]);
    }

    #[test]
    fn fresh_x0_renoises_the_clean_estimate() {
        let (gamma_s, draw) = (-4.0f64, 0.75f64);
        let x = [0.2f64];
        let alpha_s = sigmoid(-gamma_s).sqrt();
        let sigma_s = sigmoid(gamma_s).sqrt();
        // gamma_t is only used for epsilon, which fresh_x0 ignores.
        let mut noise = InjectedNoise::new(vec![draw]);
        let mut got = [5.0f64];
        transition(
            Sampler::FreshX0,
            &mut got,
            &x,
            -1.0,
            gamma_s,
            1.0,
            &mut noise,
        );
        let expect = alpha_s * x[0] + sigma_s * draw;
        assert!((got[0] - expect).abs() < 1e-12, "{} vs {expect}", got[0]);
    }

    #[test]
    fn acceptance_takes_the_longest_agreeing_prefix() {
        // next_ar predicts draft[0]; ar_pred[j] predicts draft[j + 1].
        let draft = [10, 11, 12, 13];
        // All four agree.
        assert_eq!(acceptance(&draft, 10, &[11, 12, 13, 99]), (4, 99));
        // First mismatch at index 1: draft[0] accepted, ar_pred[0] is the bonus.
        assert_eq!(acceptance(&draft, 10, &[77, 12, 13, 14]), (1, 77));
        // Immediate mismatch: nothing accepted, next_ar is the bonus.
        assert_eq!(acceptance(&draft, 55, &[10, 11, 12, 13]), (0, 55));
        // A later mismatch keeps only the leading run, not a longer agreeing
        // tail: draft[2] == ar_pred[1] but draft[1] != ar_pred[0].
        assert_eq!(acceptance(&draft, 10, &[99, 12, 13, 14]), (1, 99));
    }

    #[test]
    fn prior_and_mean_are_exact_on_any_thread_count() {
        // ADR-011 wants a deterministic reduction order: the same inputs must
        // give the same bits on one thread or many. The vocab is not a multiple
        // of the prior's chunk, so chunks straddle rows; both table widths are
        // covered, the shipped 16 and the generic path.
        for embed_dim in [16usize, 5] {
            let (rows, vocab) = (3usize, 2 * PRIOR_CHUNK + 777);
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            let logits: Vec<f32> = (0..rows * vocab).map(|_| (next() * 8.0) as f32).collect();
            let z: Vec<f64> = (0..rows * embed_dim).map(|_| next()).collect();
            let e: Vec<f32> = (0..vocab * embed_dim).map(|_| next() as f32).collect();
            let run = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool")
                    .install(|| {
                        let mut l = logits.clone();
                        add_prior(&mut l, &z, rows, vocab, embed_dim, 37.5, &e);
                        let x = softmax_e(&l, &e, rows, vocab, embed_dim);
                        (l, x)
                    })
            };
            let (one_l, one_x) = run(1);
            let (many_l, many_x) = run(5);
            assert!(
                one_l
                    .iter()
                    .zip(&many_l)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "add_prior differs between 1 and 5 threads at width {embed_dim}"
            );
            assert!(
                one_x
                    .iter()
                    .zip(&many_x)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "softmax_e differs between 1 and 5 threads at width {embed_dim}"
            );
            // Each logit gets its own row's z against its own token's table row,
            // including where a chunk straddles two rows (the tiny fixture's
            // vocab fits in one chunk and never reaches that case).
            for r in 0..rows {
                for v in 0..vocab {
                    let mut prior = 0.0f64;
                    for i in 0..embed_dim {
                        prior += z[r * embed_dim + i] * f64::from(e[v * embed_dim + i]);
                    }
                    let want = logits[r * vocab + v] + (37.5 * prior) as f32;
                    assert_eq!(
                        one_l[r * vocab + v].to_bits(),
                        want.to_bits(),
                        "prior at row {r}, token {v}, width {embed_dim}"
                    );
                }
            }
        }
    }

    #[test]
    fn embedding_table_rows_are_renormalised() {
        let raw = vec![3.0f32, 4.0, 0.0, 0.0, 0.0, 2.0];
        let table = normalise_embedding_table(&raw, 2, 3).expect("table");
        // 3,4,0 has norm 5; 0,0,2 has norm 2.
        assert!((table[0] - 0.6).abs() < 1e-6);
        assert!((table[1] - 0.8).abs() < 1e-6);
        assert!((table[5] - 1.0).abs() < 1e-6);
        // A zero row stays at zero rather than dividing by 1e-8.
        let zeros = normalise_embedding_table(&[0.0f32, 0.0], 1, 2).expect("zeros");
        assert!(zeros.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn vectorised_prior_and_softmax_e_match_scalar_bit_for_bit() {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        // Non-multiples of 4 and 8 exercise both SIMD bodies and scalar tails,
        // and extreme negative logits exercise the f32-underflow skip path.
        for vocab in [1usize, 3, 7, 19, 1027] {
            let mut logits: Vec<f32> = (0..vocab)
                .map(|i| {
                    if i % 5 == 0 {
                        -250.0 + (next() * 10.0) as f32
                    } else {
                        (next() * 20.0) as f32
                    }
                })
                .collect();
            logits[vocab / 2] = 12.5;
            let z: Vec<f64> = (0..16).map(|_| next() * 2.0).collect();
            let e: Vec<f32> = (0..vocab * 16).map(|_| next() as f32).collect();

            let mut got_l = logits.clone();
            add_prior(&mut got_l, &z, 1, vocab, 16, 112.5, &e);
            let mut want_l = logits.clone();
            add_prior_span_16_scalar(&mut want_l, &z, &e, 112.5);
            for (v, (g, w)) in got_l.iter().zip(&want_l).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "add_prior mismatch at vocab {vocab} index {v}: {g} vs {w}"
                );
            }

            let got_x = softmax_e(&got_l, &e, 1, vocab, 16);
            let mut want_x = vec![0.0f64; 16];
            softmax_e_row_16_scalar(&got_l, &e, &mut want_x);
            for (i, (g, w)) in got_x.iter().zip(&want_x).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "softmax_e mismatch at vocab {vocab} dim {i}: {g} vs {w}"
                );
            }
            // Also verify underflow skip matches a no-skip scalar reference bit-for-bit.
            let max64 = f64::from(got_l.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let mut sum = 0.0f64;
            let mut acc = [0.0f64; 16];
            for (v, &logit) in got_l.iter().enumerate() {
                let w = f64::from((f64::from(logit) - max64).exp() as f32);
                sum += w;
                for i in 0..16 {
                    acc[i] += w * f64::from(e[v * 16 + i]);
                }
            }
            for i in 0..16 {
                let ref_val = acc[i] / sum;
                assert_eq!(
                    got_x[i].to_bits(),
                    ref_val.to_bits(),
                    "underflow skip shifted bits at vocab {vocab} dim {i}: {} vs {ref_val}",
                    got_x[i]
                );
            }
        }
    }

    #[test]
    #[ignore = "empirical microbenchmark on Sigma [32|64, 131072] dimensions"]
    fn bench_prior_and_softmax_e_sigma_dims() {
        let vocab = 131_072usize;
        let embed_dim = 16usize;
        let iters = 10usize;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let e: Vec<f32> = (0..vocab * embed_dim).map(|_| next() as f32).collect();

        for rows in [32usize, 64] {
            let z: Vec<f64> = (0..rows * embed_dim).map(|_| next()).collect();
            let base_logits: Vec<f32> = (0..rows * vocab).map(|_| (next() * 20.0) as f32).collect();

            // 1. Old-style parallel scalar add_prior (with per-logit div/mod)
            let mut l_old = base_logits.clone();
            let t0 = Instant::now();
            for _ in 0..iters {
                l_old.copy_from_slice(&base_logits);
                l_old
                    .par_chunks_mut(PRIOR_CHUNK)
                    .enumerate()
                    .for_each(|(chunk, values)| {
                        let first = chunk * PRIOR_CHUNK;
                        for (offset, value) in values.iter_mut().enumerate() {
                            let (r, v) = ((first + offset) / vocab, (first + offset) % vocab);
                            let zr = &z[r * embed_dim..(r + 1) * embed_dim];
                            let er = &e[v * embed_dim..(v + 1) * embed_dim];
                            let mut prior = 0.0f64;
                            for i in 0..embed_dim {
                                prior += zr[i] * f64::from(er[i]);
                            }
                            *value += (37.5 * prior) as f32;
                        }
                    });
            }
            let old_prior_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 2. New parallel AVX2 add_prior
            let mut l_new = base_logits.clone();
            let t1 = Instant::now();
            for _ in 0..iters {
                l_new.copy_from_slice(&base_logits);
                add_prior(&mut l_new, &z, rows, vocab, embed_dim, 37.5, &e);
            }
            let new_prior_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            assert!(
                l_old
                    .iter()
                    .zip(&l_new)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "add_prior bench outputs differed"
            );

            // 3. Old-style parallel scalar softmax_e (no underflow skip, scalar accum)
            let mut x_old = vec![0.0f64; rows * embed_dim];
            let t2 = Instant::now();
            for _ in 0..iters {
                x_old
                    .par_chunks_mut(embed_dim)
                    .zip(l_new.par_chunks(vocab))
                    .for_each(|(dst, row)| {
                        let mut max = f32::NEG_INFINITY;
                        for &value in row {
                            if value > max {
                                max = value;
                            }
                        }
                        let mut sum = 0.0f64;
                        let mut acc0 = [0.0f64; 8];
                        let mut acc1 = [0.0f64; 8];
                        for (v, &logit) in row.iter().enumerate() {
                            let w = f64::from((f64::from(logit) - f64::from(max)).exp() as f32);
                            sum += w;
                            let row_e = &e[v * 16..(v + 1) * 16];
                            for i in 0..8 {
                                acc0[i] += w * f64::from(row_e[i]);
                                acc1[i] += w * f64::from(row_e[i + 8]);
                            }
                        }
                        for i in 0..8 {
                            dst[i] = acc0[i] / sum;
                            dst[i + 8] = acc1[i] / sum;
                        }
                    });
            }
            let old_sm_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 4. New parallel AVX2 softmax_e
            let mut x_new = Vec::new();
            let t3 = Instant::now();
            for _ in 0..iters {
                x_new = softmax_e(&l_new, &e, rows, vocab, embed_dim);
            }
            let new_sm_ms = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            assert!(
                x_old
                    .iter()
                    .zip(&x_new)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "softmax_e bench outputs differed"
            );

            // 5. Logits alloc+zero cost avoided per step (`vec![0.0f32; rows * vocab]`)
            let t4 = Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..iters {
                let buf = vec![0.0f32; rows * vocab];
                sink += buf[0];
                std::hint::black_box(&buf);
            }
            let alloc_ms = t4.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            std::hint::black_box(sink);

            println!(
                "[{rows}, {vocab}] add_prior: {old_prior_ms:.2} ms -> {new_prior_ms:.2} ms ({:.2}x) | \
                 softmax_e: {old_sm_ms:.2} ms -> {new_sm_ms:.2} ms ({:.2}x) | \
                 logits alloc: {alloc_ms:.2} ms",
                old_prior_ms / new_prior_ms,
                old_sm_ms / new_sm_ms,
            );
        }
    }
}
