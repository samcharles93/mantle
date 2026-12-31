//! CUDA device backend for `nemotron_labs_sigma` continuous diffusion and
//! self-speculative decoding.
//!
//! Reuses [`DeviceModel`] for all transformer layers, KV caches (F16 and Q8),
//! quantized and BF16/F32 weight projections, YaRN f64 RoPE, and Llama 4 query
//! scaling. Adds device-resident diffusion conditioning weights, normalised
//! clean embeddings `E`, bidirectional block forward (conditional, isolated,
//! and packed CFG guided), F64-dot output prior, and fused `softmax(logits) @ E`
//! readout so intermediate denoising steps transfer only `[rows, embed_dim]`
//! `f64` values across PCIe instead of `[rows, vocab]` logits.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mantle_engine::diffusion::{
    Denoise, DenoiseNeed, GAMMA_EMBED, SigmaBackend, SigmaConfig, SigmaSession, gamma_embed,
    normalise_embedding_table, vp_params,
};
use mantle_engine::forward::ForwardError;
use mantle_engine::loader::{LoadError, LoadOptions, weight_from_mat};
use mantle_engine::model::{Mat, ModelFile};
use mantle_engine::runtime::Weight;
use mcf::SectionType;

use super::cost;
use super::looped::copy_d2d;
use super::prefill::{Batch, Gemm};
use super::{
    DeviceError, DeviceFfn, DeviceHeadInput, DeviceKvStorage, DeviceKvType, DeviceModel,
    DeviceOptions, ResidencyReport, Resident, ResidentLayout, WeightCache, branch_scale,
    matvec_selected_ready, shape, unsupported, upload_step_meta, upload_weight,
};
use crate::profile::{Cost, Op, Stage, StageGuard, span};
use crate::{
    Cuda, CudaError, DeviceBuffer, add_bias_rows, add_vectors_n, argmax_into_n, argmax_rows_into,
    ffi, logit_softcap, rmsnorm, rmsnorm_rows, scale_f32_in_place, scale_f32_in_place_n,
    sigma_add_prior, sigma_softmax_e,
};

/// Maximum prompt rows encoded per chunk during [`DeviceSigma::encode_clean`]
/// and [`DeviceSigma::encode_clean_ar`] to bound transient batch scratch VRAM.
const ENCODE_CHUNK_MAX: usize = 256;

/// Largest denoising block width accepted by [`DeviceSigma`].
const SIGMA_MAX_BATCH: usize = 256;

/// What a [`DeviceSigma::denoise_step`] caller needs back on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceDenoiseNeed {
    /// Intermediate step: populate `x_cond` and `x_guided` only (`logits` and
    /// `argmax` stay empty, avoiding a `[rows, vocab]` PCIe download).
    Mean,
    /// Greedy readout: conditional branch only (`nfe = 1`), populate `argmax`
    /// (`[rows]`) on the device and download only `rows` token IDs.
    Argmax,
    /// Full output: populate conditional `logits` (`[rows, vocab]`), `x_cond`,
    /// and `x_guided`.
    Logits,
}

/// Output of one [`DeviceSigma::denoise_step`] evaluation.
#[derive(Clone, Debug, Default)]
pub struct DeviceDenoise {
    /// Conditional logits, `[rows, vocab]` f32 (populated for [`DeviceDenoiseNeed::Logits`]).
    pub logits: Vec<f32>,
    /// Greedy argmax token IDs, `[rows]` (populated for [`DeviceDenoiseNeed::Argmax`]).
    pub argmax: Vec<i32>,
    /// `softmax(conditional logits) @ E`, `[rows, embed_dim]` f64.
    pub x_cond: Vec<f64>,
    /// Guided estimate (`x_cond` when `guidance == 1.0`).
    pub x_guided: Vec<f64>,
    /// Denoiser calls charged: 1, or 2 with CFG guidance.
    pub nfe: u32,
    /// Projected conditional input rows `[rows, hidden]`, filled only when
    /// [`DeviceSigma::capture`] is true.
    pub h: Vec<f32>,
    /// Post-output-norm conditional encoder rows `[rows, hidden]`, filled only
    /// when [`DeviceSigma::capture`] is true.
    pub hidden: Vec<f32>,
}

/// Reusable per-step device buffers for Sigma conditioning and head readout.
struct SigmaScratch {
    /// Capacity of `x_in`, `x_sc`, `z_dev` in rows (per branch).
    z_cap: usize,
    /// Capacity of `logits`, `x_out`, `argmax` in total rows (`2 * rows` for guided).
    head_cap: usize,
    x_in: DeviceBuffer,
    x_sc: DeviceBuffer,
    gamma_emb: DeviceBuffer,
    gamma_proj: DeviceBuffer,
    z_dev: DeviceBuffer,
    logits: DeviceBuffer,
    x_out: DeviceBuffer,
    argmax: DeviceBuffer,
}

impl SigmaScratch {
    fn new(
        cuda: &Cuda,
        z_cap: usize,
        head_cap: usize,
        hidden: usize,
        embed_dim: usize,
        vocab_stride: usize,
    ) -> Result<Self, DeviceError> {
        Ok(Self {
            z_cap,
            head_cap,
            x_in: cuda.alloc_f32(z_cap * embed_dim)?,
            x_sc: cuda.alloc_f32(z_cap * embed_dim)?,
            gamma_emb: cuda.alloc_f32(GAMMA_EMBED)?,
            gamma_proj: cuda.alloc_f32(hidden)?,
            z_dev: cuda.alloc_f64(z_cap * embed_dim)?,
            logits: cuda.alloc_f32(head_cap * vocab_stride)?,
            x_out: cuda.alloc_f64(head_cap * embed_dim)?,
            argmax: cuda.alloc_i32(head_cap)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct SigmaDenoiseGraphKey {
    rows: usize,
    run_guided: bool,
    has_selfcond: bool,
    need_argmax: bool,
    batch_x: usize,
    ss_x_in: usize,
}

struct SigmaGraphExec {
    handle: ffi::CudaGraphExec,
}

impl SigmaGraphExec {
    fn launch(&self, cuda: &Cuda) -> Result<(), CudaError> {
        cuda.launch_graph(self.handle)
    }
}

impl Drop for SigmaGraphExec {
    fn drop(&mut self) {
        if let Err(error) = Cuda::destroy_graph_exec(self.handle) {
            eprintln!("{error}");
        }
    }
}

fn capture_sigma_graph(
    model: &mut DeviceModel,
    launch: &mut impl FnMut(&mut DeviceModel) -> Result<(), DeviceError>,
) -> Result<SigmaGraphExec, DeviceError> {
    model.cuda.begin_graph_capture()?;
    let launch_result = launch(model);
    let graph_result = model.cuda.end_graph_capture();
    let graph = match (launch_result, graph_result) {
        (Ok(()), Ok(g)) => g,
        (Err(e), Ok(g)) => {
            let _ = Cuda::destroy_graph(g);
            return Err(e);
        }
        (Ok(()), Err(e)) => return Err(e.into()),
        (Err(e), Err(_)) => return Err(e),
    };
    let exec = match Cuda::instantiate_graph(graph) {
        Ok(exec) => exec,
        Err(e) => {
            let _ = Cuda::destroy_graph(graph);
            return Err(e.into());
        }
    };
    let _ = Cuda::destroy_graph(graph);
    Ok(SigmaGraphExec { handle: exec })
}

/// Device-resident `nemotron_labs_sigma` model wrapping [`DeviceModel`].
pub struct DeviceSigma {
    /// Extra Sigma buffers drop before `model` (which owns `Cuda`).
    diffusion_head: Resident,
    input_linear: Resident,
    selfcond_linear: Option<Resident>,
    gamma_linear: Resident,
    /// Normalised clean-embedding table `[vocab, embed_dim]` F32 on device.
    e: DeviceBuffer,
    /// Reusable transformer batch scratch (lazily grown).
    batch: Option<(usize, Batch)>,
    /// Reusable Sigma conditioning + readout scratch (lazily grown).
    sigma_scratch: Option<SigmaScratch>,
    /// Keys that have completed one direct warmup run (initialising lazy
    /// `cudaFuncSetAttribute` / cuBLAS state) and are ready for graph capture.
    denoise_warmed: HashSet<SigmaDenoiseGraphKey>,
    /// Cached CUDA graphs for [`Self::denoise_step`]; must drop before `model`.
    denoise_graphs: HashMap<SigmaDenoiseGraphKey, SigmaGraphExec>,
    model: DeviceModel,
    config: SigmaConfig,
    gamma_bounds: [f64; 2],
    vocab: usize,
    hidden: usize,
    embed_dim: usize,
    /// When true, [`Self::denoise_step`] downloads `h` and `hidden` for parity
    /// inspection. Off during normal sampling.
    pub capture: bool,
}

fn device_to_forward_error(err: DeviceError) -> ForwardError {
    match err {
        DeviceError::ContextExceeded { pos, max } => ForwardError::ContextExceeded { pos, max },
        DeviceError::TokenOutOfRange { token, vocab } => ForwardError::TokenOutOfRange {
            token: token as i32,
            vocab,
        },
        DeviceError::Shape { tensor, message } => ForwardError::Shape { tensor, message },
        DeviceError::Unsupported(message) => ForwardError::Unsupported {
            tensor: "nemotron_labs_sigma".to_string(),
            message,
        },
        other => ForwardError::Unsupported {
            tensor: "nemotron_labs_sigma".to_string(),
            message: other.to_string(),
        },
    }
}

fn validate_mat_shape(
    name: &str,
    rows: usize,
    cols: usize,
    want_rows: usize,
    want_cols: usize,
) -> Result<(), DeviceError> {
    if rows != want_rows || cols != want_cols {
        return Err(shape(
            name,
            format!("[{rows},{cols}] is not [{want_rows},{want_cols}]"),
        ));
    }
    Ok(())
}

fn resident_bytes(r: &Resident) -> usize {
    r.buffers.primary.byte_len()
        + r.buffers.scales.as_ref().map_or(0, |b| b.byte_len())
        + r.buffers.sub_scales.as_ref().map_or(0, |b| b.byte_len())
}

fn load_sigma_weight(
    model_file: &ModelFile,
    name: &str,
    opts: &LoadOptions,
) -> Result<Weight, DeviceError> {
    let mat = Mat::from_model_raw(model_file, name).map_err(LoadError::from)?;
    Ok(weight_from_mat(name, mat, false, opts)?)
}

fn tokens_to_u32(op: &str, tokens: &[i32]) -> Result<Vec<u32>, DeviceError> {
    let mut out = Vec::with_capacity(tokens.len());
    for &id in tokens {
        let id = u32::try_from(id)
            .map_err(|_| shape(op, format!("negative token id {id} is out of range")))?;
        out.push(id);
    }
    Ok(out)
}

fn map_denoise_need(need: DenoiseNeed) -> DeviceDenoiseNeed {
    match need {
        DenoiseNeed::Mean => DeviceDenoiseNeed::Mean,
        DenoiseNeed::Argmax => DeviceDenoiseNeed::Argmax,
        DenoiseNeed::ReadoutLogits | DenoiseNeed::Logits => DeviceDenoiseNeed::Logits,
    }
}

fn to_engine_denoise(out: DeviceDenoise) -> Denoise {
    Denoise {
        logits: out.logits,
        argmax: out.argmax,
        x_cond: out.x_cond,
        x_guided: out.x_guided,
        nfe: out.nfe,
        h: out.h,
        hidden: out.hidden,
    }
}

fn validate_denoise_shapes(
    op: &str,
    z: &[f64],
    rows: usize,
    ed: usize,
    x_sc: Option<&[f64]>,
) -> Result<(), DeviceError> {
    if rows == 0 || z.len() != rows * ed {
        return Err(shape(
            op,
            format!(
                "noise state of {} values is not {rows} rows of {ed}",
                z.len()
            ),
        ));
    }
    if let Some(sc) = x_sc
        && sc.len() != rows * ed
    {
        return Err(shape(
            op,
            format!(
                "self-conditioning of {} values is not {rows} rows of {ed}",
                sc.len()
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn upload_denoise_inputs(
    cuda: &Cuda,
    ss: &mut SigmaScratch,
    z: &[f64],
    ed: usize,
    gamma: f64,
    x_sc: Option<&[f64]>,
    has_selfcond_weight: bool,
    disable_time: bool,
    disable_prior: bool,
    prescale_prior: bool,
) -> Result<f64, DeviceError> {
    let (_alpha_sq, sigma_sq, alpha, z_var) = vp_params(gamma, ed);
    let inv = 1.0 / z_var.sqrt();
    let x_in_host: Vec<f32> = z.iter().map(|&v| (v * inv) as f32).collect();
    ss.x_in.upload_f32_at(cuda, 0, &x_in_host)?;
    if !disable_time {
        let embed = gamma_embed(gamma);
        ss.gamma_emb.upload_f32_at(cuda, 0, &embed)?;
    }
    if let Some(x_sc) = x_sc
        && has_selfcond_weight
    {
        let scale = (ed as f64).sqrt();
        let scaled: Vec<f32> = x_sc.iter().map(|&v| (v * scale) as f32).collect();
        ss.x_sc.upload_f32_at(cuda, 0, &scaled)?;
    }
    let prior_coef = alpha / sigma_sq;
    if !disable_prior {
        if prescale_prior {
            let z_scaled: Vec<f64> = z.iter().map(|&v| v * prior_coef).collect();
            ss.z_dev.upload_f64_prefix_async(cuda, &z_scaled)?;
        } else {
            ss.z_dev.upload_f64_prefix_async(cuda, z)?;
        }
    }
    Ok(prior_coef)
}

#[allow(clippy::too_many_arguments)]
fn stage_sigma_conditioning(
    model: &DeviceModel,
    batch: &mut Batch,
    ss: &mut SigmaScratch,
    denoise_x: &mut DeviceBuffer,
    input_linear: &Resident,
    gamma_linear: &Resident,
    selfcond_linear: Option<&Resident>,
    rows: usize,
    total_rows: usize,
    hidden: usize,
    run_guided: bool,
    disable_time: bool,
    has_selfcond: bool,
    capture_flag: bool,
    out: &mut DeviceDenoise,
) -> Result<(), DeviceError> {
    let cuda = &model.cuda;
    let gemm = Gemm::new(cuda, &model.blas, model.mma_terms);
    gemm.project(
        Op::Embed,
        &mut batch.gemm,
        input_linear,
        &ss.x_in,
        denoise_x,
        rows,
    )?;
    if run_guided {
        copy_d2d(cuda, denoise_x, rows * hidden, denoise_x, 0, rows * hidden)?;
    }
    if !disable_time {
        gemm.project(
            Op::Embed,
            &mut batch.gemm,
            gamma_linear,
            &ss.gamma_emb,
            &mut ss.gamma_proj,
            1,
        )?;
        add_bias_rows(cuda, denoise_x, &ss.gamma_proj, total_rows, hidden)?;
    }
    if has_selfcond && let Some(sc_weight) = selfcond_linear {
        gemm.project(
            Op::Embed,
            &mut batch.gemm,
            sc_weight,
            &ss.x_sc,
            &mut batch.proj,
            rows,
        )?;
        // Self-conditioning applies to the conditional branch only.
        add_vectors_n(cuda, denoise_x, &batch.proj, rows * hidden)?;
    }
    if capture_flag {
        out.h = vec![0.0f32; rows * hidden];
        denoise_x.download_f32_prefix(cuda, &mut out.h)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_denoise_readout(
    model: &DeviceModel,
    batch: &mut Batch,
    ss: &mut SigmaScratch,
    denoise_x: &DeviceBuffer,
    diffusion_head: &Resident,
    e: &DeviceBuffer,
    rows: usize,
    total_rows: usize,
    hidden: usize,
    vocab: usize,
    vocab_stride: usize,
    ed: usize,
    run_guided: bool,
    disable_prior: bool,
    need_argmax: bool,
    coef: f64,
    capture_flag: bool,
    out: &mut DeviceDenoise,
) -> Result<(), DeviceError> {
    let cuda = &model.cuda;
    let eps = model.rms_epsilon;
    let DeviceHeadInput::Norm(output_norm) = &model.head_input else {
        return Err(unsupported("expected single-stream output_norm"));
    };
    {
        let _norm = span!(
            cuda,
            Op::RmsNorm,
            cost::rmsnorm(total_rows, hidden),
            "sigma output_norm [{total_rows}x{hidden}]"
        );
        rmsnorm_rows(
            cuda,
            &mut batch.normed,
            denoise_x,
            output_norm,
            eps,
            hidden,
            total_rows,
        )?;
    }
    if capture_flag {
        out.hidden = vec![0.0f32; rows * hidden];
        batch.normed.download_f32_prefix(cuda, &mut out.hidden)?;
    }
    let gemm = Gemm::new(cuda, &model.blas, model.mma_terms);
    gemm.project(
        Op::LmHead,
        &mut batch.gemm,
        diffusion_head,
        &batch.normed,
        &mut ss.logits,
        total_rows,
    )?;

    if !disable_prior {
        let _prior = span!(
            cuda,
            Op::Residual,
            Cost::traffic(2 * total_rows * vocab_stride * 4 + rows * ed * 8),
            "sigma output prior [{rows}x{vocab}]"
        );
        sigma_add_prior(
            cuda,
            &mut ss.logits,
            &ss.z_dev,
            e,
            rows,
            run_guided,
            vocab,
            vocab_stride,
            ed,
            coef,
        )?;
    }

    if need_argmax {
        let _argmax = span!(
            cuda,
            Op::LmHead,
            Cost::traffic(rows * vocab_stride * 4 + rows * 4),
            "sigma argmax [{rows}x{vocab}]"
        );
        argmax_rows_into(cuda, &ss.logits, rows, vocab, vocab_stride, &mut ss.argmax)?;
    } else {
        let _readout = span!(
            cuda,
            Op::LmHead,
            Cost::traffic(
                total_rows * vocab_stride * 4 + total_rows * ed * 8 + vocab_stride * ed * 8,
            ),
            "sigma softmax_e [{total_rows}x{vocab}]"
        );
        sigma_softmax_e(
            cuda,
            &ss.logits,
            e,
            &mut ss.x_out,
            total_rows,
            vocab,
            vocab_stride,
            ed,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_denoise_output(
    cuda: &Cuda,
    ss: &SigmaScratch,
    rows: usize,
    total_rows: usize,
    ed: usize,
    vocab: usize,
    vocab_stride: usize,
    guidance: f64,
    run_guided: bool,
    need: DeviceDenoiseNeed,
    out: &mut DeviceDenoise,
) -> Result<(), DeviceError> {
    match need {
        DeviceDenoiseNeed::Argmax => {
            out.argmax = vec![0i32; rows];
            ss.argmax.download_i32_prefix(cuda, &mut out.argmax)?;
            out.nfe = 1;
        }
        DeviceDenoiseNeed::Mean | DeviceDenoiseNeed::Logits => {
            let mut x_all = vec![0.0f64; total_rows * ed];
            ss.x_out.download_f64_prefix(cuda, &mut x_all)?;
            if run_guided {
                let split = rows * ed;
                let (x_cond, x_uncond) = x_all.split_at(split);
                out.x_guided = x_uncond
                    .iter()
                    .zip(x_cond)
                    .map(|(u, c)| u + guidance * (c - u))
                    .collect();
                out.x_cond = x_cond.to_vec();
                out.nfe = 2;
            } else {
                out.x_guided = x_all.clone();
                out.x_cond = x_all;
                out.nfe = 1;
            }
            if need == DeviceDenoiseNeed::Logits {
                if vocab_stride == vocab {
                    out.logits = vec![0.0f32; rows * vocab];
                    ss.logits.download_f32_prefix(cuda, &mut out.logits)?;
                } else {
                    let mut padded = vec![0.0f32; rows * vocab_stride];
                    ss.logits.download_f32_prefix(cuda, &mut padded)?;
                    out.logits = Vec::with_capacity(rows * vocab);
                    for r in 0..rows {
                        out.logits
                            .extend_from_slice(&padded[r * vocab_stride..r * vocab_stride + vocab]);
                    }
                }
            }
        }
    }
    Ok(())
}

impl DeviceSigma {
    /// Load a `nemotron_labs_sigma` MCF container onto `cuda`.
    ///
    /// Reuses `DeviceModel::load_from_file` for the dense transformer backbone,
    /// KV cache sizing (`fit_context`, F16/Q8), and quantized/BF16/F32 weight
    /// upload. When `diffusion_head.weight` is already the model's `output`
    /// tensor (instruct checkpoints), it is shared on device with zero extra
    /// VRAM; when `ar_head.weight` is `output` (`distill-spec` checkpoints),
    /// `diffusion_head.weight` is uploaded first so `DeviceModel` sizes the KV
    /// cache against the real remaining free VRAM.
    pub fn load(
        cuda: Cuda,
        path: impl AsRef<Path>,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        let path = path.as_ref();
        let file = mcf::File::map(path).map_err(LoadError::from)?;
        let section = file.section(SectionType::HF_CONFIG_JSON).ok_or_else(|| {
            DeviceError::Load(LoadError::Unsupported(format!(
                "{}: no HF config",
                path.display()
            )))
        })?;
        let config_json = file.section_data(section).map_err(LoadError::from)?;
        let config = SigmaConfig::from_json(config_json)?;
        let model_file = ModelFile::map(path).map_err(LoadError::from)?;

        let mat_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: match options.kv_type {
                DeviceKvType::F16 => mantle_engine::kv::KvDtype::F16,
                DeviceKvType::Q8 | DeviceKvType::Fp4 => mantle_engine::kv::KvDtype::Q8,
            },
            disable_swa: options.disable_swa,
            load_mtp: false,
        };
        let input_w = load_sigma_weight(&model_file, "replaid_input_linear.weight", &mat_opts)?;
        let gamma_w = load_sigma_weight(&model_file, "replaid_gamma_linear.weight", &mat_opts)?;
        let selfcond_w = if config.replaid_selfcond {
            Some(load_sigma_weight(
                &model_file,
                "replaid_selfcond_linear.weight",
                &mat_opts,
            )?)
        } else {
            None
        };
        let diff_head_w = if config.include_ar_head {
            Some(load_sigma_weight(
                &model_file,
                "diffusion_head.weight",
                &mat_opts,
            )?)
        } else {
            None
        };

        let hidden = input_w.rows();
        let embed_dim = config.embed_dim;
        validate_mat_shape(
            "replaid_input_linear.weight",
            input_w.rows(),
            input_w.cols(),
            hidden,
            embed_dim,
        )?;
        validate_mat_shape(
            "replaid_gamma_linear.weight",
            gamma_w.rows(),
            gamma_w.cols(),
            hidden,
            GAMMA_EMBED,
        )?;
        if let Some(sc) = &selfcond_w {
            validate_mat_shape(
                "replaid_selfcond_linear.weight",
                sc.rows(),
                sc.cols(),
                hidden,
                embed_dim,
            )?;
        }

        let raw_e = model_file
            .read_f32("replaid_embedding_matrix.matrix")
            .map_err(LoadError::from)?;
        if embed_dim == 0 || !raw_e.len().is_multiple_of(embed_dim) {
            return Err(shape(
                "replaid_embedding_matrix.matrix",
                format!(
                    "length {} is not divisible by embed_dim {embed_dim}",
                    raw_e.len()
                ),
            ));
        }
        let vocab = raw_e.len() / embed_dim;
        let norm_e = normalise_embedding_table(&raw_e, vocab, embed_dim)?;

        let bounds = model_file
            .read_f32("gamma_bounds.endpoint_values")
            .map_err(LoadError::from)?;
        if bounds.len() != 2 {
            return Err(shape(
                "gamma_bounds.endpoint_values",
                format!("{} values, expected 2", bounds.len()),
            ));
        }
        let gamma_bounds = [f64::from(bounds[0]), f64::from(bounds[1])];

        // Upload Sigma-specific tensors before `DeviceModel::load_from_file` so
        // `DeviceModel`'s free-VRAM measurement and `fit_context` automatically
        // account for them (including a separate `diffusion_head.weight` on
        // `distill-spec` checkpoints).
        let mut cache: WeightCache = HashMap::new();
        let input_linear = upload_weight(&cuda, &input_w, &mut cache)?;
        let gamma_linear = upload_weight(&cuda, &gamma_w, &mut cache)?;
        let selfcond_linear = selfcond_w
            .as_ref()
            .map(|w| upload_weight(&cuda, w, &mut cache))
            .transpose()?;
        let separate_diff_head = diff_head_w
            .as_ref()
            .map(|w| upload_weight(&cuda, w, &mut cache))
            .transpose()?;
        let e = cuda.alloc_from(&norm_e)?;

        let extra_bytes = resident_bytes(&input_linear)
            + resident_bytes(&gamma_linear)
            + selfcond_linear.as_ref().map_or(0, resident_bytes)
            + separate_diff_head.as_ref().map_or(0, resident_bytes)
            + e.byte_len();
        let mut model_opts = *options;
        if let Some(budget) = model_opts.vram_budget {
            model_opts.vram_budget = Some(budget.saturating_sub(extra_bytes));
        }
        let label = path.display().to_string();
        let model = DeviceModel::load_from_file(cuda, &file, &label, &model_opts)?;

        if model.arch != "nemotron_labs_sigma" {
            return Err(unsupported(format!(
                "{} is {}, not nemotron_labs_sigma",
                path.display(),
                model.arch
            )));
        }
        if model.dims.hidden != hidden {
            return Err(shape(
                "replaid_input_linear.weight",
                format!(
                    "hidden {hidden} does not match backbone {}",
                    model.dims.hidden
                ),
            ));
        }
        if model.output_vocab_len() != vocab {
            return Err(shape(
                "replaid_embedding_matrix.matrix",
                format!(
                    "vocab {vocab} does not match backbone {}",
                    model.output_vocab_len()
                ),
            ));
        }
        if model.looped.is_some()
            || model.owned_layer_end() != model.layers.len()
            || !matches!(model.head_input, DeviceHeadInput::Norm(_))
            || model
                .layers
                .iter()
                .any(|l| l.short_conv.is_some() || l.delta_net.is_some() || l.attention.is_none())
        {
            return Err(unsupported(
                "CUDA Sigma requires a single-stream non-looped dense attention backbone",
            ));
        }

        let diffusion_head = match separate_diff_head {
            Some(head) => head,
            None => {
                if model.output.name == "diffusion_head.weight" {
                    model.output.clone()
                } else {
                    let head_w =
                        load_sigma_weight(&model_file, "diffusion_head.weight", &mat_opts)?;
                    let mut head_cache: WeightCache = HashMap::new();
                    upload_weight(&model.cuda, &head_w, &mut head_cache)?
                }
            }
        };
        if diffusion_head.rows < vocab || diffusion_head.cols != hidden {
            return Err(shape(
                "diffusion_head.weight",
                format!(
                    "[{},{}] is incompatible with [{vocab},{hidden}]",
                    diffusion_head.rows, diffusion_head.cols
                ),
            ));
        }

        let mut sigma = Self {
            diffusion_head,
            input_linear,
            selfcond_linear,
            gamma_linear,
            e,
            batch: None,
            sigma_scratch: None,
            denoise_warmed: HashSet::new(),
            denoise_graphs: HashMap::new(),
            model,
            config,
            gamma_bounds,
            vocab,
            hidden,
            embed_dim,
            capture: false,
        };
        // Pre-warm cuBLAS kernels for dense Sigma conditioning projections so
        // step 0 of decoding does not pay cold JIT-init latency.
        if matches!(
            sigma.input_linear.layout,
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
        ) || matches!(
            sigma.gamma_linear.layout,
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
        ) {
            let warmup_rows = 32.min(sigma.max_batch()).max(1);
            let (cap, mut batch) = sigma.take_batch(warmup_rows)?;
            let mut ss = sigma.take_sigma_scratch(warmup_rows, warmup_rows)?;
            let warm_res = (|| -> Result<(), DeviceError> {
                let cuda = &sigma.model.cuda;
                let gemm = Gemm::new(cuda, &sigma.model.blas, sigma.model.mma_terms);
                if matches!(
                    sigma.input_linear.layout,
                    ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
                ) {
                    gemm.project(
                        Op::Embed,
                        &mut batch.gemm,
                        &sigma.input_linear,
                        &ss.x_in,
                        &mut batch.x,
                        warmup_rows,
                    )?;
                }
                if matches!(
                    sigma.gamma_linear.layout,
                    ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
                ) {
                    gemm.project(
                        Op::Embed,
                        &mut batch.gemm,
                        &sigma.gamma_linear,
                        &ss.gamma_emb,
                        &mut ss.gamma_proj,
                        1,
                    )?;
                }
                cuda.synchronize()?;
                Ok(())
            })();
            sigma.put_batch(cap, batch);
            sigma.sigma_scratch = Some(ss);
            warm_res?;
        }
        Ok(sigma)
    }

    pub fn config(&self) -> &SigmaConfig {
        &self.config
    }

    pub fn gamma_bounds(&self) -> [f64; 2] {
        self.gamma_bounds
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    pub fn max_batch(&self) -> usize {
        self.model.max_context().min(SIGMA_MAX_BATCH)
    }

    pub fn max_seq_len(&self) -> usize {
        self.model.max_context()
    }

    pub fn has_ar_head(&self) -> bool {
        self.config.include_ar_head && self.model.output.name == "ar_head.weight"
    }

    pub fn has_selfcond(&self) -> bool {
        self.selfcond_linear.is_some()
    }

    pub fn pos(&self) -> usize {
        self.model.position()
    }

    pub fn kv_type(&self) -> DeviceKvType {
        self.model.kv_type()
    }

    pub fn residency(&self) -> &ResidencyReport {
        self.model.residency()
    }

    /// A handle to the per-operation table, when the model was loaded with
    /// [`DeviceOptions::profile`].
    pub fn profile_handle(&self) -> Option<crate::ProfileHandle> {
        self.model.profile_handle()
    }

    /// Drops recorded profile samples, so a warm-up or earlier chat turn does
    /// not count.
    pub fn reset_profile(&self) {
        if let Some(handle) = self.model.profile_handle() {
            handle.reset();
        }
    }

    pub fn model(&self) -> &DeviceModel {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut DeviceModel {
        &mut self.model
    }

    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.model.reset()
    }

    pub fn rewind_to(&mut self, pos: usize) -> Result<(), DeviceError> {
        match self.model.rewind_to(pos) {
            Some(reached) if reached == pos => Ok(()),
            Some(reached) => Err(unsupported(format!(
                "device rewind stopped at {reached}, wanted {pos}"
            ))),
            None => Err(shape(
                "rewind_to",
                format!("cannot rewind from {} to {pos}", self.model.position()),
            )),
        }
    }

    fn put_batch(&mut self, cap: usize, batch: Batch) {
        self.batch = Some((cap, batch));
    }

    fn take_batch(&mut self, need_rows: usize) -> Result<(usize, Batch), DeviceError> {
        if let Some((cap, batch)) = self.batch.take() {
            if cap >= need_rows {
                return Ok((cap, batch));
            }
            drop(batch);
        }
        let cap = need_rows.next_power_of_two().max(4);
        let batch = Batch::new(&self.model.cuda, &self.model, cap, false)?;
        Ok((cap, batch))
    }

    fn take_sigma_scratch(
        &mut self,
        need_z_rows: usize,
        need_head_rows: usize,
    ) -> Result<SigmaScratch, DeviceError> {
        if let Some(s) = self.sigma_scratch.take() {
            if s.z_cap >= need_z_rows && s.head_cap >= need_head_rows {
                return Ok(s);
            }
            drop(s);
        }
        let z_cap = need_z_rows.max(1);
        let head_cap = need_head_rows.max(1);
        let vocab_stride = self.diffusion_head.rows.max(self.model.output.rows);
        SigmaScratch::new(
            &self.model.cuda,
            z_cap,
            head_cap,
            self.hidden,
            self.embed_dim,
            vocab_stride,
        )
    }

    /// Causal encode of clean tokens, advancing `pos()` and writing KV caches
    /// without invoking an output head.
    pub fn encode_clean(&mut self, tokens: &[i32]) -> Result<(), DeviceError> {
        if tokens.is_empty() {
            return Err(shape("encode_clean", "no tokens to encode"));
        }
        let ids = tokens_to_u32("encode_clean", tokens)?;
        let n = ids.len();
        if self.model.pos + n > self.model.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.model.pos + n - 1,
                max: self.model.dims.max_context,
            });
        }
        let _stage = StageGuard::new(&self.model.cuda, Stage::Prefill, n);
        let chunk_max = n.min(ENCODE_CHUNK_MAX);
        let (cap, mut batch) = self.take_batch(chunk_max)?;
        let res = (|| {
            for chunk in ids.chunks(cap) {
                self.model.encode_clean_chunk(chunk, &mut batch)?;
            }
            // Wait for the causal prefill / block-commit pass to complete so
            // callers timing `encode_clean` measure actual GPU execution rather
            // than asynchronous kernel queuing.
            self.model.cuda.synchronize()?;
            Ok(())
        })();
        self.put_batch(cap, batch);
        res
    }

    /// Causal encode plus `ar_head` greedy argmax: returns 1 token ID when
    /// `last_only` is true, or `tokens.len()` token IDs otherwise.
    pub fn encode_clean_ar(
        &mut self,
        tokens: &[i32],
        last_only: bool,
    ) -> Result<Vec<i32>, DeviceError> {
        if !self.has_ar_head() {
            return Err(unsupported(
                "encode_clean_ar requires a checkpoint with `ar_head.weight` as the output head",
            ));
        }
        if tokens.is_empty() {
            return Err(shape("encode_clean_ar", "no tokens to encode"));
        }
        let ids = tokens_to_u32("encode_clean_ar", tokens)?;
        let n = ids.len();
        if self.model.pos + n > self.model.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.model.pos + n - 1,
                max: self.model.dims.max_context,
            });
        }
        let _stage = StageGuard::new(&self.model.cuda, Stage::Prefill, n);
        if n == 1 {
            let next = self.model.forward_token_argmax(ids[0])?;
            return Ok(vec![next as i32]);
        }

        let chunk_max = n.min(ENCODE_CHUNK_MAX);
        let (cap, mut batch) = self.take_batch(chunk_max)?;
        let mut scratch = if last_only {
            None
        } else {
            Some(self.take_sigma_scratch(1, chunk_max)?)
        };
        let res = (|| -> Result<Vec<i32>, DeviceError> {
            let chunk_count = n.div_ceil(cap);
            let mut out_ids = Vec::with_capacity(if last_only { 1 } else { n });
            for (ci, chunk) in ids.chunks(cap).enumerate() {
                self.model.encode_clean_chunk(chunk, &mut batch)?;
                let is_last = ci + 1 == chunk_count;
                if last_only {
                    if is_last {
                        let id = self.ar_argmax_last_row(&batch, chunk.len())?;
                        out_ids.push(id);
                    }
                } else {
                    let ss = scratch.as_mut().expect("allocated for all-row argmax");
                    let chunk_ids = self.ar_argmax_all_rows(&mut batch, ss, chunk.len())?;
                    out_ids.extend_from_slice(&chunk_ids);
                }
            }
            Ok(out_ids)
        })();
        self.put_batch(cap, batch);
        if let Some(ss) = scratch {
            self.sigma_scratch = Some(ss);
        }
        res
    }

    fn ar_argmax_last_row(&mut self, batch: &Batch, chunk_len: usize) -> Result<i32, DeviceError> {
        let hidden = self.hidden;
        let eps = self.model.rms_epsilon;
        let keep_vocab = self.vocab;
        let DeviceModel {
            blas,
            cuda,
            scratch,
            output,
            head_input,
            lm_head_multiplier,
            final_logit_softcap,
            int8_decode,
            ..
        } = &mut self.model;
        let DeviceHeadInput::Norm(output_norm) = head_input else {
            return Err(unsupported("expected single-stream output_norm"));
        };
        let last_row = batch.x.view((chunk_len - 1) * hidden, hidden)?;
        rmsnorm(cuda, &mut scratch.norm, &last_row, output_norm, eps)?;
        matvec_selected_ready(
            cuda,
            blas,
            *int8_decode,
            output,
            &mut scratch.logits,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            None,
        )?;
        let scale = branch_scale(*lm_head_multiplier);
        if scale != 1.0 {
            scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
        }
        if *final_logit_softcap > 0.0 {
            logit_softcap(cuda, &mut scratch.logits, *final_logit_softcap)?;
        }
        argmax_into_n(cuda, &scratch.logits, keep_vocab, &mut scratch.argmax_idx)?;
        let mut idx = [0i32; 1];
        scratch.argmax_idx.download_i32_prefix(cuda, &mut idx)?;
        Ok(idx[0])
    }

    fn ar_argmax_all_rows(
        &mut self,
        batch: &mut Batch,
        ss: &mut SigmaScratch,
        rows: usize,
    ) -> Result<Vec<i32>, DeviceError> {
        let hidden = self.hidden;
        let eps = self.model.rms_epsilon;
        let keep_vocab = self.vocab;
        let vocab_stride = self.model.output.rows;
        let DeviceModel {
            blas,
            cuda,
            output,
            head_input,
            lm_head_multiplier,
            final_logit_softcap,
            mma_terms,
            ..
        } = &self.model;
        let DeviceHeadInput::Norm(output_norm) = head_input else {
            return Err(unsupported("expected single-stream output_norm"));
        };
        rmsnorm_rows(
            cuda,
            &mut batch.normed,
            &batch.x,
            output_norm,
            eps,
            hidden,
            rows,
        )?;
        let gemm = Gemm::new(cuda, blas, *mma_terms);
        gemm.project(
            Op::LmHead,
            &mut batch.gemm,
            output,
            &batch.normed,
            &mut ss.logits,
            rows,
        )?;
        let total = rows * vocab_stride;
        let scale = branch_scale(*lm_head_multiplier);
        if scale != 1.0 {
            scale_f32_in_place_n(cuda, &mut ss.logits, scale, total)?;
        }
        if *final_logit_softcap > 0.0 {
            logit_softcap(cuda, &mut ss.logits, *final_logit_softcap)?;
        }
        argmax_rows_into(
            cuda,
            &ss.logits,
            rows,
            keep_vocab,
            vocab_stride,
            &mut ss.argmax,
        )?;
        let mut ids = vec![0i32; rows];
        ss.argmax.download_i32_prefix(cuda, &mut ids)?;
        Ok(ids)
    }

    /// Bidirectional block forward over host-supplied continuous rows `[n, hidden]`
    /// attending to the committed prefix plus the block itself. Leaves `pos()`
    /// and the KV cache untouched and returns the pre-output-norm residual stream.
    pub fn block_cond(&mut self, rows: &[f32]) -> Result<Vec<f32>, DeviceError> {
        self.run_host_block(rows, true, false)
    }

    /// Bidirectional block forward over host-supplied continuous rows `[n, hidden]`
    /// with no prefix (unconditional CFG branch), keeping absolute positions
    /// `pos..pos+n` for RoPE and Llama 4 query scaling.
    pub fn block_isolated(&mut self, rows: &[f32]) -> Result<Vec<f32>, DeviceError> {
        self.run_host_block(rows, false, false)
    }

    /// Packed CFG bidirectional block forward over `[2 * B, hidden]`: first `B`
    /// rows attend to `prefix + first B`, second `B` rows attend only to
    /// `second B`, sharing all weight projections in one pass.
    pub fn block_guided(&mut self, rows: &[f32]) -> Result<Vec<f32>, DeviceError> {
        self.run_host_block(rows, true, true)
    }

    fn run_host_block(
        &mut self,
        rows: &[f32],
        with_prefix: bool,
        guided: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let hidden = self.hidden;
        if hidden == 0 || !rows.len().is_multiple_of(hidden) {
            return Err(shape(
                "sigma_block",
                format!("{} values are not whole rows of {hidden}", rows.len()),
            ));
        }
        let total = rows.len() / hidden;
        if total == 0 || (guided && !total.is_multiple_of(2)) {
            return Err(shape(
                "sigma_block",
                format!("invalid row count {total} (guided={guided})"),
            ));
        }
        let block_len = if guided { total / 2 } else { total };
        let pos = self.model.pos;
        if with_prefix && pos + block_len > self.model.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: pos + block_len - 1,
                max: self.model.dims.max_context,
            });
        }
        let prefix_len = if with_prefix { pos } else { 0 };
        let _stage = StageGuard::new(&self.model.cuda, Stage::Decode, total);
        let (cap, mut batch) = self.take_batch(total)?;
        let res = (|| -> Result<Vec<f32>, DeviceError> {
            batch.x.upload_f32_at(&self.model.cuda, 0, rows)?;
            self.model
                .run_staged_bidirectional_block(&mut batch, prefix_len, pos, block_len, guided)?;
            let mut out = vec![0.0f32; total * hidden];
            batch.x.download_f32_prefix(&self.model.cuda, &mut out)?;
            Ok(out)
        })();
        self.put_batch(cap, batch);
        res
    }

    /// One denoiser evaluation of a continuous block without advancing `pos()`.
    ///
    /// Matches CPU `Sigma::denoise` / `SigmaBackend::denoise_step`:
    /// - `DeviceDenoiseNeed::Mean`: returns `x_cond` and `x_guided` (`[rows, embed_dim]` f64)
    ///   computed entirely on device (no `[rows, vocab]` PCIe transfer).
    /// - `DeviceDenoiseNeed::Argmax`: runs conditional branch only (`nfe = 1`) and
    ///   returns greedy `argmax` (`[rows]`).
    /// - `DeviceDenoiseNeed::Logits`: returns conditional `logits` (`[rows, vocab]`),
    ///   `x_cond`, and `x_guided`.
    pub fn denoise_step(
        &mut self,
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DeviceDenoiseNeed,
    ) -> Result<DeviceDenoise, DeviceError> {
        let ed = self.embed_dim;
        let hidden = self.hidden;
        let vocab = self.vocab;
        validate_denoise_shapes("denoise_step", z, rows, ed, x_sc)?;
        let pos = self.model.pos;
        if pos + rows > self.model.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: pos + rows - 1,
                max: self.model.dims.max_context,
            });
        }
        let _stage = StageGuard::new(&self.model.cuda, Stage::Decode, rows);

        // Greedy readout never uses the unconditional CFG branch.
        let run_guided = guidance != 1.0 && need != DeviceDenoiseNeed::Argmax;
        let total_rows = if run_guided { rows * 2 } else { rows };

        let (cap, mut batch) = self.take_batch(total_rows)?;
        let mut ss = self.take_sigma_scratch(rows, total_rows)?;
        let res = (|| -> Result<DeviceDenoise, DeviceError> {
            let mut out = DeviceDenoise::default();
            let has_selfcond = x_sc.is_some() && self.selfcond_linear.is_some();
            let need_argmax = need == DeviceDenoiseNeed::Argmax;
            let all_layers_graphable = self
                .model
                .layers
                .iter()
                .all(|l| matches!(l.ffn, DeviceFfn::Dense(_)));
            let kv_ok = self.model.kv.iter().flatten().all(|k| {
                matches!(
                    k.storage,
                    DeviceKvStorage::F16 { .. } | DeviceKvStorage::Q8 { .. }
                )
            });
            // Sigma denoise steps run 32/64 rows per pass and are compute-bound
            // once MMA block attention is active; direct launches avoid graph
            // instantiation and dev-pos overhead (~30% faster on 256-tok
            // diffusion), so keep Sigma graph replay opt-in.
            let sigma_graphs_opt_in =
                std::env::var("MANTLE_CUDA_SIGMA_GRAPHS")
                    .ok()
                    .is_some_and(|v| {
                        let v = v.trim();
                        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
                    });
            let graph_eligible = self.model.graphs.enabled
                && sigma_graphs_opt_in
                && !self.capture
                && self.model.cuda.profile_handle().is_none()
                && all_layers_graphable
                && kv_ok;

            let prior_coef = upload_denoise_inputs(
                &self.model.cuda,
                &mut ss,
                z,
                ed,
                gamma,
                x_sc,
                self.selfcond_linear.is_some(),
                self.config.replaid_disable_time_conditioning,
                self.config.replaid_disable_output_prior,
                graph_eligible,
            )?;
            if graph_eligible {
                let pos_u32 = u32::try_from(pos)
                    .map_err(|_| shape("step_meta", format!("pos {pos} exceeds u32")))?;
                upload_step_meta(&self.model.cuda, &self.model.step_meta, pos_u32, pos, pos)?;
            }

            let input_linear = &self.input_linear;
            let gamma_linear = &self.gamma_linear;
            let selfcond_linear = self.selfcond_linear.as_ref();
            let diffusion_head = &self.diffusion_head;
            let e = &self.e;
            let disable_time = self.config.replaid_disable_time_conditioning;
            let disable_prior = self.config.replaid_disable_output_prior;
            let vocab_stride = diffusion_head.rows;
            let capture_flag = self.capture;

            let run_gpu_body = |model: &mut DeviceModel,
                                batch: &mut Batch,
                                ss: &mut SigmaScratch,
                                use_dev_pos: bool,
                                coef: f64,
                                out: &mut DeviceDenoise|
             -> Result<(), DeviceError> {
                batch.gemm.reuse = Default::default();
                let mut denoise_x = batch.x.view(0, total_rows * hidden)?;
                stage_sigma_conditioning(
                    model,
                    batch,
                    ss,
                    &mut denoise_x,
                    input_linear,
                    gamma_linear,
                    selfcond_linear,
                    rows,
                    total_rows,
                    hidden,
                    run_guided,
                    disable_time,
                    has_selfcond,
                    capture_flag,
                    out,
                )?;

                if use_dev_pos {
                    model.run_staged_bidirectional_block_dev_pos(batch, true, rows, run_guided)?;
                } else {
                    model.run_staged_bidirectional_block(batch, pos, pos, rows, run_guided)?;
                }

                let denoise_x = batch.x.view(0, total_rows * hidden)?;
                finish_denoise_readout(
                    model,
                    batch,
                    ss,
                    &denoise_x,
                    diffusion_head,
                    e,
                    rows,
                    total_rows,
                    hidden,
                    vocab,
                    vocab_stride,
                    ed,
                    run_guided,
                    disable_prior,
                    need_argmax,
                    coef,
                    capture_flag,
                    out,
                )
            };

            if graph_eligible {
                let key = SigmaDenoiseGraphKey {
                    rows,
                    run_guided,
                    has_selfcond,
                    need_argmax,
                    batch_x: batch.x.address(),
                    ss_x_in: ss.x_in.address(),
                };
                if let Some(exec) = self.denoise_graphs.get(&key) {
                    exec.launch(&self.model.cuda)?;
                } else if self.denoise_warmed.contains(&key) {
                    let exec = capture_sigma_graph(&mut self.model, &mut |model| {
                        run_gpu_body(model, &mut batch, &mut ss, true, 1.0, &mut out)
                    })?;
                    exec.launch(&self.model.cuda)?;
                    self.denoise_graphs.insert(key, exec);
                } else {
                    run_gpu_body(&mut self.model, &mut batch, &mut ss, true, 1.0, &mut out)?;
                    self.denoise_warmed.insert(key);
                }
            } else {
                run_gpu_body(
                    &mut self.model,
                    &mut batch,
                    &mut ss,
                    false,
                    prior_coef,
                    &mut out,
                )?;
            }

            download_denoise_output(
                &self.model.cuda,
                &ss,
                rows,
                total_rows,
                ed,
                vocab,
                vocab_stride,
                guidance,
                run_guided,
                need,
                &mut out,
            )?;
            Ok(out)
        })();
        self.put_batch(cap, batch);
        self.sigma_scratch = Some(ss);
        res
    }

    /// Fused causal commit of `commit_tokens` followed by a bidirectional
    /// denoising step in a single layer sweep over the model weights.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_with_commit(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DeviceDenoiseNeed,
    ) -> Result<DeviceDenoise, DeviceError> {
        let (_ar, out) = self.denoise_step_with_commit_inner(
            commit_tokens,
            z,
            rows,
            gamma,
            x_sc,
            guidance,
            need,
            false,
        )?;
        Ok(out)
    }

    /// Fused causal commit of `commit_tokens` (returning the `ar_head` greedy
    /// argmax after the last committed token) followed by a bidirectional
    /// denoising step in a single layer sweep over the model weights.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_with_commit_ar(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DeviceDenoiseNeed,
    ) -> Result<(i32, DeviceDenoise), DeviceError> {
        let (ar, out) = self.denoise_step_with_commit_inner(
            commit_tokens,
            z,
            rows,
            gamma,
            x_sc,
            guidance,
            need,
            true,
        )?;
        Ok((ar.expect("want_ar returns Some(ar_id)"), out))
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_step_with_commit_inner(
        &mut self,
        commit_tokens: &[i32],
        z: &[f64],
        rows: usize,
        gamma: f64,
        x_sc: Option<&[f64]>,
        guidance: f64,
        need: DeviceDenoiseNeed,
        want_ar: bool,
    ) -> Result<(Option<i32>, DeviceDenoise), DeviceError> {
        let run_guided = guidance != 1.0 && need != DeviceDenoiseNeed::Argmax;
        let total_rows = if run_guided { rows * 2 } else { rows };
        let commit_len = commit_tokens.len();

        if commit_tokens.is_empty() || commit_len + total_rows > self.max_batch() || self.capture {
            let ar = if want_ar {
                if commit_tokens.is_empty() {
                    return Err(shape("denoise_step_with_commit_ar", "no commit tokens"));
                }
                let ids = self.encode_clean_ar(commit_tokens, true)?;
                Some(ids[0])
            } else {
                if !commit_tokens.is_empty() {
                    self.encode_clean(commit_tokens)?;
                }
                None
            };
            let out = self.denoise_step(z, rows, gamma, x_sc, guidance, need)?;
            return Ok((ar, out));
        }

        if want_ar && !self.has_ar_head() {
            return Err(unsupported(
                "denoise_step_with_commit_ar requires a checkpoint with `ar_head.weight` as the output head",
            ));
        }
        let ids = tokens_to_u32("denoise_step_with_commit", commit_tokens)?;
        let ed = self.embed_dim;
        let hidden = self.hidden;
        let vocab = self.vocab;
        validate_denoise_shapes("denoise_step_with_commit", z, rows, ed, x_sc)?;
        let pos = self.model.pos;
        if pos + commit_len + rows > self.model.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: pos + commit_len + rows - 1,
                max: self.model.dims.max_context,
            });
        }
        let _stage = StageGuard::new(&self.model.cuda, Stage::Decode, commit_len + rows);

        let (cap, mut batch) = self.take_batch(commit_len + total_rows)?;
        let mut ss = self.take_sigma_scratch(rows, total_rows)?;
        let res = (|| -> Result<(Option<i32>, DeviceDenoise), DeviceError> {
            let mut out = DeviceDenoise::default();
            let has_selfcond = x_sc.is_some() && self.selfcond_linear.is_some();
            let need_argmax = need == DeviceDenoiseNeed::Argmax;
            let disable_time = self.config.replaid_disable_time_conditioning;
            let disable_prior = self.config.replaid_disable_output_prior;
            let vocab_stride = self.diffusion_head.rows;

            self.model
                .upload_token_embeddings_prefix(&ids, &mut batch)?;
            let prior_coef = upload_denoise_inputs(
                &self.model.cuda,
                &mut ss,
                z,
                ed,
                gamma,
                x_sc,
                self.selfcond_linear.is_some(),
                disable_time,
                disable_prior,
                false,
            )?;

            batch.gemm.reuse = Default::default();
            let mut denoise_x = batch.x.view(commit_len * hidden, total_rows * hidden)?;
            stage_sigma_conditioning(
                &self.model,
                &mut batch,
                &mut ss,
                &mut denoise_x,
                &self.input_linear,
                &self.gamma_linear,
                self.selfcond_linear.as_ref(),
                rows,
                total_rows,
                hidden,
                run_guided,
                disable_time,
                has_selfcond,
                false,
                &mut out,
            )?;

            self.model.run_staged_commit_and_bidirectional_block(
                &mut batch, commit_len, pos, rows, run_guided,
            )?;

            let ar_id = if want_ar {
                Some(self.ar_argmax_last_row(&batch, commit_len)?)
            } else {
                None
            };

            let denoise_x = batch.x.view(commit_len * hidden, total_rows * hidden)?;
            finish_denoise_readout(
                &self.model,
                &mut batch,
                &mut ss,
                &denoise_x,
                &self.diffusion_head,
                &self.e,
                rows,
                total_rows,
                hidden,
                vocab,
                vocab_stride,
                ed,
                run_guided,
                disable_prior,
                need_argmax,
                prior_coef,
                false,
                &mut out,
            )?;

            download_denoise_output(
                &self.model.cuda,
                &ss,
                rows,
                total_rows,
                ed,
                vocab,
                vocab_stride,
                guidance,
                run_guided,
                need,
                &mut out,
            )?;
            Ok((ar_id, out))
        })();
        self.put_batch(cap, batch);
        self.sigma_scratch = Some(ss);
        res
    }

    /// Wrap this device backend in a type-erased [`SigmaSession`].
    pub fn into_session(self) -> SigmaSession {
        SigmaSession::boxed(self)
    }
}

impl SigmaBackend for DeviceSigma {
    fn config(&self) -> &SigmaConfig {
        DeviceSigma::config(self)
    }

    fn gamma_bounds(&self) -> [f64; 2] {
        DeviceSigma::gamma_bounds(self)
    }

    fn vocab(&self) -> usize {
        DeviceSigma::vocab(self)
    }

    fn max_batch(&self) -> usize {
        DeviceSigma::max_batch(self)
    }

    fn max_seq_len(&self) -> usize {
        DeviceSigma::max_seq_len(self)
    }

    fn has_ar_head(&self) -> bool {
        DeviceSigma::has_ar_head(self)
    }

    fn has_selfcond(&self) -> bool {
        DeviceSigma::has_selfcond(self)
    }

    fn pos(&self) -> usize {
        DeviceSigma::pos(self)
    }

    fn reset(&mut self) {
        let _ = DeviceSigma::reset(self);
    }

    fn rewind_to(&mut self, pos: usize) -> Result<(), ForwardError> {
        DeviceSigma::rewind_to(self, pos).map_err(device_to_forward_error)
    }

    fn encode_clean(&mut self, tokens: &[i32]) -> Result<(), ForwardError> {
        DeviceSigma::encode_clean(self, tokens).map_err(device_to_forward_error)
    }

    fn encode_clean_ar(
        &mut self,
        tokens: &[i32],
        last_only: bool,
    ) -> Result<Vec<i32>, ForwardError> {
        DeviceSigma::encode_clean_ar(self, tokens, last_only).map_err(device_to_forward_error)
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
        let out =
            DeviceSigma::denoise_step(self, z, rows, gamma, x_sc, guidance, map_denoise_need(need))
                .map_err(device_to_forward_error)?;
        Ok(to_engine_denoise(out))
    }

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
        let out = DeviceSigma::denoise_step_with_commit(
            self,
            commit_tokens,
            z,
            rows,
            gamma,
            x_sc,
            guidance,
            map_denoise_need(need),
        )
        .map_err(device_to_forward_error)?;
        Ok(to_engine_denoise(out))
    }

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
        let (ar, out) = DeviceSigma::denoise_step_with_commit_ar(
            self,
            commit_tokens,
            z,
            rows,
            gamma,
            x_sc,
            guidance,
            map_denoise_need(need),
        )
        .map_err(device_to_forward_error)?;
        Ok((ar, to_engine_denoise(out)))
    }
}
