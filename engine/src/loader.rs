//! Model loader: dense llama/qwen plus the LFM2/LFM3 hybrid text path.
//!
//! Every weight is an [`engine::model::Mat`](crate::model::Mat) view over the
//! mapped container; quantized weights additionally carry the int8 cache or
//! 8-row 4-bit repack built by `mantle_kernels::gemm`.
//!
//! LFM2/LFM3 layers are recurrent (`conv` layer type, short-conv block) or
//! attention (`full_attention` / `sliding_attention`, with per-head q/k norms,
//! an output gate and zero-tail partial RoPE). Mamba-2 can replace attention
//! or run alongside it. Architectures outside the implemented slice are rejected with
//! [`LoadError::Unsupported`] rather than guessed at.
//!
//! Gemma 3n support is limited to dense text with per-layer inputs. AltUp,
//! LAuReL, activation sparsity and a separate PLE vocabulary are not supported.
//!
//! A multimodal checkpoint carries its towers beside the decoder: the audio
//! tower is built here when the config declares `audio_encoder_config`. A tower
//! a build cannot construct is recorded on the instance rather than failing the
//! load, so the decoder still runs and only a request for that media fails, with
//! the model and the tower named.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use mantle_kernels::cpu;
use mantle_kernels::gemm::layout::is_packed4_dtype;
use mantle_kernels::gemm::quant::{QuantMat, build_packed4x8, build_quant_cache};
use mantle_model::{
    ArchNames, ArchSpec, BlockSource, HFConfig, LayerGeometry, Mistral5Names, MoEActivationKind,
    MoEExpertLayout, RouterScoreKind, TensorWidth, ZayaNames, detect_arch, is_expert_companion,
    layer_rope_for_config, layer_zero_tail_rope_for_config, load_hf_config_bytes,
    rope_scaling_for_config, rotary_dim_for_config, round_float32_to_bf16,
};
use mcf::is_stacked_quant_dtype;
use mcf::{DType, SectionType};

use crate::audio;
use crate::kv::{AttnCache, KvDtype};
use crate::model::{Mat, ModelError, ModelFile, NativeExpertMat, QuantCacheKey, element_size};
use crate::runtime::{
    AffineScaleBias, CcaLayer, ConvKernel, DsaIndexer, DsaIndexerMode, EdaRouter, GdpLayer,
    HeadInput, Instance, LatentLoopConfig, LatentLoopWeights, LatentMoeExperts,
    LatentShortcutMoeExpert, LatentShortcutMoeLayer, LatentShortcutSharedExpert, Layer, LinearBias,
    LoadedVec, LoopConditionerWeights, LoopConditioning, LoopKvMode, LoopSeamWeights,
    LoopStateUpdateWeights, MambaLayer, Mistral5Config, Mistral5Ffn, Mistral5Globals,
    Mistral5Layer, MoEActivation, MoEExpert, MoEExperts, MoEShared, ModelConfig, MtpConfig,
    NextnMtpWeights, NgramEmbedding, PerLayerInputLayer, PerLayerInputs, QsaIndexer, Residual,
    ResidualScaling, ShortConvLayer, StackedExperts, StackedLatentExperts, StackedMat, StackedRows,
    StreamMixer, TapDrafterLayerWeights, TapDrafterMarkovWeights, TapDrafterWeights, Tower, Weight,
    WideResidualConn, ZayaMoeLayer,
};
use crate::vision;

mod split_gdp;

/// Errors from loading a dense model.
///
/// A missing tensor is always reported with its name; nothing is silently
/// replaced with a zero buffer.
#[derive(Debug)]
pub enum LoadError {
    Model(ModelError),
    Config(mantle_model::ModelError),
    Mcf(mcf::McfError),
    Io(std::io::Error),
    /// A required tensor does not exist in the container.
    MissingTensor {
        name: String,
    },
    /// None of a candidate list exists.
    MissingCandidates {
        what: String,
        candidates: Vec<String>,
    },
    Shape {
        name: String,
        message: String,
    },
    Quant {
        name: String,
        message: String,
    },
    /// The architecture or layer kind is outside this unit.
    Unsupported(String),
    /// A dtype this build cannot decode.
    UnsupportedDtype {
        name: String,
        dtype: DType,
    },
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(err) => write!(f, "{err}"),
            Self::Config(err) => write!(f, "{err}"),
            Self::Mcf(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "{err}"),
            Self::MissingTensor { name } => write!(f, "missing tensor {name}"),
            Self::MissingCandidates { what, candidates } => {
                write!(f, "missing {what} (tried {})", format_names(candidates))
            }
            Self::Shape { name, message } => write!(f, "{name}: {message}"),
            Self::Quant { name, message } => write!(f, "{name}: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported: {message}"),
            Self::UnsupportedDtype { name, dtype } => {
                write!(f, "{name}: dtype {dtype} is not supported by this build")
            }
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ModelError> for LoadError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<mantle_model::ModelError> for LoadError {
    fn from(err: mantle_model::ModelError) -> Self {
        Self::Config(err)
    }
}

impl From<mcf::McfError> for LoadError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

impl From<std::io::Error> for LoadError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn format_names(names: &[String]) -> String {
    let mut out = String::from("[");
    for (index, name) in names.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(name);
    }
    out.push(']');
    out
}

/// Load-time options for the dense slice.
///
/// `build_quant_cache` gates both the int8 cache and the packed-4 repack.
/// [`AttnCache`] uses one dtype for both K and V; mixed cache types are outside
/// this unit.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub build_quant_cache: bool,
    /// Keep an int8 `q8` copy in heap.
    ///
    /// Off (the default) means the decode matvec and the batched prefill GEMM
    /// both read the on-disk block layout in place: the same int8 blocks, the
    /// same block scales widened by an exact f16 to f32 conversion, folded in
    /// the same order, so results are bit-identical and the model costs its
    /// file size instead of twice that. `kernels::quant`'s
    /// `ondisk_f16_scales_match_the_f32_cache` and `gemm::quant`'s
    /// `raw_q8_matches_cached_q8` pin the two scale paths. Prefill speed is the
    /// same either way (LFM3-1.7B.q8, 256 tokens: 108.5 raw, 107.6 cached tok/s).
    ///
    /// On is for callers whose kernels index a resident int8 cache: the CUDA
    /// backend uploads it to the device.
    pub cache_q8: bool,
    pub cache_type: KvDtype,
    /// Disable sliding-window attention clamping across all layers, allocating
    /// full-context KV caches while preserving each layer's weight geometry.
    pub disable_swa: bool,
    /// Explicitly load integrated MTP drafter weights when requested by the
    /// caller (`--mtp` / `MANTLE_MTP`). Off by default; never inferred from the
    /// container.
    pub load_mtp: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F32,
            disable_swa: false,
            load_mtp: false,
        }
    }
}

/// Sanity caps for untrusted `HFConfig` structural counts so a hostile JSON
/// cannot trigger multi-gigabyte allocations before tensor lookup.
const MAX_CONFIG_LAYERS: usize = 4_096;
const MAX_CONFIG_HEADS: usize = 4_096;
const MAX_CONFIG_HEAD_DIM: usize = 4_096;
const MAX_CONFIG_VOCAB: usize = 4_000_000;

/// Open an MCF container and load its dense decoder.
///
/// `max_context == 0`, or a value above the container's
/// `max_position_embeddings`, selects the model maximum.
pub fn load_model(
    path: impl AsRef<Path>,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let opened = open_container(path)?;
    load_opened_model(
        &opened.model,
        opened.config,
        opened.spec,
        None,
        max_context,
        opts,
    )
}

/// Load a model from an already-mapped [`mcf::File`] without reopening the
/// path on disk.
pub fn load_model_from_file(
    file: &mcf::File,
    label: &str,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let opened = open_mapped_container(file, label)?;
    load_opened_model(
        &opened.model,
        opened.config,
        opened.spec,
        None,
        max_context,
        opts,
    )
}

/// Load a model from an already-mapped single-file or split [`mcf::ContainerSet`].
pub fn load_model_from_set(
    set: &mcf::ContainerSet,
    label: &str,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let opened = open_container_set(set, label)?;
    load_opened_model(
        &opened.model,
        opened.config,
        opened.spec,
        None,
        max_context,
        opts,
    )
}

/// Load from an already mapped [`ModelFile`] and the HF config bytes.
///
/// The caller supplies the config section separately, which lets a caller
/// parse or override it first.
pub fn load_model_with_config(
    model: &ModelFile,
    config_json: &[u8],
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let mut cfg = load_hf_config_bytes(config_json)?;
    let spec = detect_arch(&mut cfg)?;
    ensure_supported_arch(&spec, &cfg)?;
    validate_spec_inventory(model, &cfg, &spec)?;
    load_opened_model(model, cfg, spec, None, max_context, opts)
}

/// A mapped container with its parsed config and detected architecture.
///
/// [`load_model`] starts here: map, parse, detect, resolve the per-layer
/// geometry and validate the inventory the spec declares.
pub struct OpenedContainer {
    pub model: ModelFile,
    pub config: HFConfig,
    pub spec: ArchSpec,
    /// The per-layer attention geometry. Resolved for a spec that declares an
    /// inventory; empty otherwise, because other architectures may need model
    /// inspection to infer their head dimension.
    pub layer_configs: Vec<LayerLoadConfig>,
}

/// Map a container (single-file or split set), parse its config, detect the
/// architecture, resolve the per-layer geometry and validate the tensor inventory.
pub fn open_container(path: impl AsRef<Path>) -> Result<OpenedContainer, LoadError> {
    let path = path.as_ref();
    let set = mcf::ContainerSet::map(path)?;
    open_container_set(&set, &path.display().to_string())
}

/// Build an [`OpenedContainer`] from an already-mapped [`mcf::ContainerSet`].
pub fn open_container_set(
    set: &mcf::ContainerSet,
    label: &str,
) -> Result<OpenedContainer, LoadError> {
    let model = ModelFile::from_container_set(set)?;
    finish_open_container(set.primary(), model, label)
}

/// Build an [`OpenedContainer`] from an already-mapped [`mcf::File`].
pub fn open_mapped_container(
    container: &mcf::File,
    label: &str,
) -> Result<OpenedContainer, LoadError> {
    let model = ModelFile::from_mcf(container)?;
    finish_open_container(container, model, label)
}

fn finish_open_container(
    primary: &mcf::File,
    model: ModelFile,
    label: &str,
) -> Result<OpenedContainer, LoadError> {
    let section = primary
        .section(SectionType::HF_CONFIG_JSON)
        .ok_or_else(|| LoadError::Unsupported(format!("{label}: missing HF config section")))?;
    let max_cfg = mcf::section_size_limit(SectionType::HF_CONFIG_JSON).unwrap_or(16 << 20);
    let config_json = primary.section_data_bounded(section, max_cfg)?;
    let mut cfg = load_hf_config_bytes(config_json)?;
    let spec = detect_arch(&mut cfg)?;
    ensure_supported_arch(&spec, &cfg)?;
    validate_spec_inventory(&model, &cfg, &spec)?;
    let layer_configs = if spec.inventory.is_some() {
        resolve_layer_configs(&cfg, &spec)?
    } else {
        Vec::new()
    };
    Ok(OpenedContainer {
        model,
        config: cfg,
        spec,
        layer_configs,
    })
}

fn load_opened_model(
    model: &ModelFile,
    cfg: HFConfig,
    spec: ArchSpec,
    shared: Option<SharedTensors>,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    ensure_supported_arch(&spec, &cfg)?;
    let declared_vision = cfg.vision_config.is_some();
    // Both towers read their preprocessing out of the packed processor config,
    // so it is parsed once here.
    let processor =
        if declared_vision || cfg.audio_encoder_config.is_some() || cfg.audio_config.is_some() {
            model
                .section_bytes(SectionType::PROCESSOR_CONFIG_JSON)
                .map(mantle_model::load_processor_config_bytes)
                .transpose()?
                .flatten()
        } else {
            None
        };
    let audio_config = audio::audio_config_from_hf_config(&cfg, processor.as_ref())?;
    let vision_config = vision::vision_config_from_hf_config(&cfg, processor.as_ref())?;
    let mut instance = load_model_with_spec(model, cfg, &spec, shared, max_context, opts)?;
    if let Some(audio_config) = audio_config {
        instance.audio = Some(audio::load_audio_tower(model, &audio_config, opts)?);
        instance.declared_towers.push(Tower::Audio);
    }
    if let Some(vision_config) = vision_config {
        instance.vision = Some(vision::load_vision_tower(model, &vision_config, opts)?);
    }
    if declared_vision {
        instance.declared_towers.push(Tower::Vision);
    }
    Ok(instance)
}

/// Validate a container against the inventory its architecture spec declares.
///
/// Apart from the Gemma 3n exclusion checks, a spec without an inventory is
/// skipped. A missing name, a wrong shape, an expert companion, a native
/// expert payload, or an unlisted tensor in the architecture's own namespace
/// is an error naming the tensor.
fn validate_spec_inventory(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
) -> Result<(), LoadError> {
    if spec.name == "gemma3n_text" {
        // An omitted config field must not turn a checkpoint carrying the
        // extra residual branches into an apparently dense PLE model.
        let names = &spec.names;
        let unsupported = [
            &names.altup_projection,
            &names.altup_unembed_projection,
            &names.altup_correct_output_scale,
            &names.altup_correction_coefs,
            &names.altup_prediction_coefs,
            &names.altup_modality_router,
            &names.altup_router_norm,
            &names.laurel_left,
            &names.laurel_right,
            &names.laurel_post_norm,
        ];
        for layer in 0..block_count_for_config(cfg, spec)? {
            for template in unsupported.into_iter().flatten() {
                let name = template(layer as i64);
                if model.tensor(&name).is_some() {
                    return Err(LoadError::Unsupported(format!(
                        "gemma3n_text: unsupported residual tensor {name}"
                    )));
                }
            }
        }
    }
    let Some(inventory) = &spec.inventory else {
        return Ok(());
    };
    for entry in model.tensors() {
        if is_expert_companion(&entry.name) {
            return Err(LoadError::Unsupported(format!(
                "container carries the expert companion {}; a native expert payload \
                 already folds it",
                entry.name
            )));
        }
    }
    inventory
        .validate_config(cfg)
        .map_err(|message| LoadError::Shape {
            name: "config".to_string(),
            message,
        })?;
    let geometry: Vec<LayerGeometry> = resolve_layer_configs(cfg, spec)?
        .iter()
        .map(LayerLoadConfig::geometry)
        .collect();
    let expected: BTreeSet<String> = inventory
        .container_tensor_names(cfg, &|name| model.tensor(name).is_some())
        .into_iter()
        .collect();
    for name in &expected {
        let entry = model
            .tensor(name)
            .ok_or_else(|| LoadError::MissingTensor { name: name.clone() })?;
        let want = inventory
            .expected_shape(cfg, &geometry, name, TensorWidth::Logical)
            .map_err(|message| LoadError::Shape {
                name: name.clone(),
                message,
            })?;
        let got: Vec<u64> = entry.shape.iter().map(|&dim| dim as u64).collect();
        if got != want {
            return Err(LoadError::Shape {
                name: name.clone(),
                message: format!("has shape {got:?}, expected {want:?}"),
            });
        }
        if inventory.is_expert_tensor(cfg, name) {
            match entry.dtype {
                // Native NVFP4, MXFP8, and MXFP4 experts stay zero-copy; see `load_stacked_mat`.
                DType::F32
                | DType::F16
                | DType::BF16
                | DType::NVFP4
                | DType::MXFP8
                | DType::MXFP4 => {}
                // nq4, tq, tc*, and q8 stacks are decoded per expert in the matvec.
                dtype if is_stacked_quant_dtype(dtype) => {}
                other => {
                    return Err(LoadError::Unsupported(format!(
                        "{name}: expert dtype {other} is not decoded by this loader"
                    )));
                }
            }
        }
    }
    for entry in model.tensors() {
        if !expected.contains(&entry.name) && inventory.refuses_unlisted(cfg, &entry.name) {
            return Err(LoadError::Unsupported(format!(
                "{}: tensor is not in the {} inventory",
                entry.name, spec.name
            )));
        }
    }
    Ok(())
}

/// Tensor-sharing inputs for a DSpark draft: the draft container carries
/// neither an embedding nor an LM head, so both come from the paired target.
pub(crate) struct SharedTensors {
    pub embeddings: Weight,
    pub output: Weight,
}

/// The architecture naming of a Qwen3 DSpark draft (`model.DSparkDraftSpec`):
/// standard Qwen3 decoder layers with the `model.` prefix stripped, no
/// embedding, no LM-head candidates, and `norm.weight` as the output norm.
pub(crate) fn dspark_draft_spec() -> ArchSpec {
    fn name(template: &'static str) -> Option<mantle_model::NameFn> {
        Some(Arc::new(move |layer: i64| {
            template.replace("%d", &layer.to_string())
        }))
    }
    fn names(first: &'static str, second: &'static str) -> Option<mantle_model::NameListFn> {
        Some(Arc::new(move |layer: i64| {
            let layer = layer.to_string();
            vec![first.replace("%d", &layer), second.replace("%d", &layer)]
        }))
    }
    ArchSpec {
        name: "qwen3_dspark".to_string(),
        has_qk_norm: true,
        names: ArchNames {
            embedding: String::new(),
            output_norm: "norm.weight".to_string(),
            output_candidates: None,
            attn_norm: name("layers.%d.input_layernorm.weight"),
            ffn_norm: name("layers.%d.post_attention_layernorm.weight"),
            q_norm_candidates: names(
                "layers.%d.self_attn.q_norm.weight",
                "layers.%d.self_attn.q_layernorm.weight",
            ),
            k_norm_candidates: names(
                "layers.%d.self_attn.k_norm.weight",
                "layers.%d.self_attn.k_layernorm.weight",
            ),
            wq: name("layers.%d.self_attn.q_proj.weight"),
            wk: name("layers.%d.self_attn.k_proj.weight"),
            wv: name("layers.%d.self_attn.v_proj.weight"),
            wo: name("layers.%d.self_attn.o_proj.weight"),
            wq_bias: name("layers.%d.self_attn.q_proj.bias"),
            wk_bias: name("layers.%d.self_attn.k_proj.bias"),
            wv_bias: name("layers.%d.self_attn.v_proj.bias"),
            ffn_up: name("layers.%d.mlp.up_proj.weight"),
            ffn_gate: name("layers.%d.mlp.gate_proj.weight"),
            ffn_down: name("layers.%d.mlp.down_proj.weight"),
            ..ArchNames::default()
        },
        ..ArchSpec::default()
    }
}

/// Load a draft decoder with an explicit architecture spec and optional shared
/// embeddings/output, skipping architecture detection. The DSpark draft config
/// declares `Qwen3DSparkModel`, which `detect_arch` does not map.
fn load_model_with_spec(
    model: &ModelFile,
    mut cfg: HFConfig,
    spec: &ArchSpec,
    shared: Option<SharedTensors>,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let names = &spec.names;

    validate_layer_types(&cfg, spec)?;

    let block_count = block_count_for_config(&cfg, spec)?;
    if cfg.max_position_embeddings <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "max_position_embeddings must be set".to_string(),
        });
    }
    let max_position = cfg.max_position_embeddings as usize;
    let max_context = if max_context == 0 || max_context > max_position {
        max_position
    } else {
        max_context
    };

    // Infer missing head dimensions when configs omit them.
    let mut head_count = cfg.num_attention_heads;
    if head_count <= 0 {
        let mut head_dim_hint = cfg.head_dim;
        if head_dim_hint <= 0
            && let Some(candidates) = &names.q_norm_candidates
        {
            for name in candidates(0) {
                if let Some(entry) = model.tensor(&name)
                    && entry.shape.len() == 1
                    && entry.shape.first().is_some_and(|&dim| dim > 0)
                {
                    head_dim_hint = entry.shape[0] as i64;
                    break;
                }
            }
        }
        if head_dim_hint > 0
            && let Some(wq) = &names.wq
            && let Some(entry) = model.tensor(&wq(0))
            && entry.shape.len() == 2
            && entry.shape[0] as i64 % head_dim_hint == 0
        {
            head_count = entry.shape[0] as i64 / head_dim_hint;
            if cfg.head_dim == 0 {
                cfg.head_dim = head_dim_hint;
            }
            if cfg.num_key_value_heads == 0
                && let Some(wk) = &names.wk
                && let Some(kentry) = model.tensor(&wk(0))
                && kentry.shape.len() == 2
                && kentry.shape[0] as i64 % head_dim_hint == 0
            {
                cfg.num_key_value_heads = kentry.shape[0] as i64 / head_dim_hint;
            }
        }
        if head_count <= 0 {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message: "num_attention_heads must be set".to_string(),
            });
        }
        cfg.num_attention_heads = head_count;
    }
    if cfg.hidden_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "hidden_size must be set".to_string(),
        });
    }
    if cfg.vocab_size <= 0
        && let Some(entry) = model.tensor(&names.embedding)
        && entry.shape.first().is_some_and(|&dim| dim > 0)
    {
        cfg.vocab_size = entry.shape[0] as i64;
    }
    if cfg.vocab_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "vocab_size must be set".to_string(),
        });
    }
    let mut head_dim = cfg.head_dim;
    if head_dim <= 0 {
        if cfg.hidden_size % head_count != 0 {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message:
                    "hidden_size must be divisible by num_attention_heads when head_dim is unset"
                        .to_string(),
            });
        }
        head_dim = cfg.hidden_size / head_count;
    }
    if head_dim <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("invalid head_dim {head_dim}"),
        });
    }
    let head_count = to_usize(head_count, "num_attention_heads")?;
    let head_dim = to_usize(head_dim, "head_dim")?;
    let hidden_size = to_usize(cfg.hidden_size, "hidden_size")?;
    let vocab_size = to_usize(cfg.vocab_size, "vocab_size")?;
    let max_position = to_usize(cfg.max_position_embeddings, "max_position_embeddings")?;
    if head_count > MAX_CONFIG_HEADS {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("num_attention_heads {head_count} exceeds limit {MAX_CONFIG_HEADS}"),
        });
    }
    if head_dim > MAX_CONFIG_HEAD_DIM {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("head_dim {head_dim} exceeds limit {MAX_CONFIG_HEAD_DIM}"),
        });
    }
    if vocab_size > MAX_CONFIG_VOCAB {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("vocab_size {vocab_size} exceeds limit {MAX_CONFIG_VOCAB}"),
        });
    }

    if opts.load_mtp
        && !(spec.prediction.is_some() && (cfg.mtp.is_some() || cfg.num_mtp_layers > 0))
        && cfg.mtp_config.is_none()
    {
        return Err(LoadError::Unsupported(
            "this model has no MTP head".to_string(),
        ));
    }

    let (mut layer_cfgs, layer_types) =
        build_layer_load_configs(&cfg, spec, block_count, head_dim)?;
    if opts.disable_swa {
        for lc in &mut layer_cfgs {
            lc.attn_window = 0;
        }
    }
    let mut head_count_kv = Vec::with_capacity(block_count);
    let mut max_head_dim = head_dim;
    let mut max_head_kv = 0usize;
    let mut max_kv_stride = 0usize;
    let mut max_rotary_dim = 0usize;
    for lc in &layer_cfgs {
        head_count_kv.push(lc.head_kv);
        max_head_dim = max_head_dim.max(lc.head_dim);
        max_head_kv = max_head_kv.max(lc.head_kv);
        let kv_stride = lc
            .head_kv
            .checked_mul(lc.head_dim)
            .ok_or_else(|| LoadError::Shape {
                name: "config".to_string(),
                message: "layer kv_stride overflow".to_string(),
            })?;
        max_kv_stride = max_kv_stride.max(kv_stride);
        max_rotary_dim = max_rotary_dim.max(lc.rope_inv_freq.as_ref().map_or(0, |v| v.len() * 2));
    }

    let mut ffn_length = cfg.intermediate_size.value();
    for &n in &cfg.feed_forward_length {
        ffn_length = ffn_length.max(n);
    }
    if ffn_length <= 0 {
        ffn_length = infer_ffn_length(model, names, 0);
    }
    if cfg.moe_intermediate_size > 0 {
        let shared_intermediate = shared_expert_width(&cfg)?;
        ffn_length = ffn_length
            .max(shared_intermediate)
            .max(cfg.moe_intermediate_size);
    }
    if ffn_length <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "intermediate_size missing and could not infer ffn length".to_string(),
        });
    }
    let ffn_length = to_usize(ffn_length, "ffn_length")?;

    let rms_epsilon = if cfg.rms_norm_eps != 0.0 {
        cfg.rms_norm_eps
    } else if cfg.layer_norm_eps != 0.0 {
        cfg.layer_norm_eps
    } else {
        cfg.norm_eps
    };
    if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("invalid norm epsilon {rms_epsilon} in config"),
        });
    }

    let mut rope_freq_base = cfg.rope_theta;
    if rope_freq_base == 0.0
        && let Some(params) = &cfg.rope_parameters
        && params.rope_theta > 0.0
    {
        rope_freq_base = params.rope_theta;
    }
    let by_type_theta = |layer_type: &str| {
        cfg.rope_parameters_by_type
            .as_ref()
            .and_then(|by_type| by_type.get(layer_type))
            .map_or(0.0, |params| params.rope_theta)
    };
    if rope_freq_base == 0.0 {
        rope_freq_base = by_type_theta("full_attention");
    }
    if rope_freq_base <= 0.0 {
        rope_freq_base = 10_000.0;
    }
    let mut rope_freq_base_local = cfg.rope_local_base_freq;
    if rope_freq_base_local == 0.0 {
        rope_freq_base_local = by_type_theta("sliding_attention");
    }
    if rope_freq_base_local <= 0.0 {
        rope_freq_base_local = rope_freq_base;
    }
    let rope_scaling = rope_scaling_for_config(&cfg)?;
    let rotary_dim = to_usize(
        (max_rotary_dim as i64).max(rotary_dim_for_config(&cfg)),
        "rotary_dim",
    )?;
    let num_dense_layers = cfg.num_dense_layers.clamp(0, block_count as i64) as usize;

    let latent_loop_cfg = if names.latent_loop.is_some() {
        Some(parse_latent_loop_config(&cfg)?)
    } else {
        None
    };
    let mistral5_cfg = if names.mistral5.is_some() {
        Some(parse_mistral5_config(&cfg)?)
    } else {
        None
    };
    let (loop_layer_start, loop_layer_end, loop_passes_max) = match &latent_loop_cfg {
        Some(lp) => (
            lp.n_input_layers,
            lp.n_input_layers + lp.n_recurrent_layers,
            lp.max_loops,
        ),
        None => (
            to_usize(cfg.loop_layer_index_start.max(0), "loop_layer_index_start")?,
            to_usize(cfg.loop_layer_index_end.max(0), "loop_layer_index_end")?,
            to_usize(cfg.loop_num_passes.max(0), "loop_num_passes")?,
        ),
    };

    let mut config = ModelConfig {
        arch: spec.name.clone(),
        block_count,
        embedding_length: hidden_size,
        ffn_length,
        head_count,
        head_dim: max_head_dim,
        rotary_dim,
        head_count_kv,
        rms_epsilon,
        post_norm_eps: cfg.post_norm_eps,
        rope_freq_base,
        rope_freq_base_local,
        rope_scaling,
        context_length: max_position,
        vocab_size,
        sliding_window: if opts.disable_swa {
            0
        } else {
            to_usize(cfg.sliding_window.max(0), "sliding_window")?
        },
        block_residual_layers: to_usize(
            cfg.n_layers_per_attn_res_block.max(0),
            "n_layers_per_attn_res_block",
        )?,
        loop_layer_start,
        loop_layer_end,
        loop_passes_max,
        qk_l2_clip_threshold: cfg.qk_l2_clip_threshold as f32,
        rel_l2_clip_threshold: cfg.rel_l2_clip_threshold as f32,
        log_scaling_alpha: cfg.log_scaling_alpha as f32,
        log_scaling_n_floor: to_usize(cfg.log_scaling_n_floor.max(0), "log_scaling_n_floor")?,
        d_rel: to_usize(cfg.d_rel.max(0), "d_rel")?,
        unpadded_vocab_size: to_usize(cfg.unpadded_vocab_size.max(0), "unpadded_vocab_size")?,
        layer_types: layer_types.clone(),
        attention_bias: cfg.attention_bias,
        hidden_act: cfg.hidden_activation.clone(),
        cache_type: opts.cache_type,
        embedding_multiplier: cfg.embedding_multiplier as f32,
        lm_head_multiplier: lm_head_multiplier(&cfg) as f32,
        final_logit_softcap: cfg.final_logit_softcapping as f32,
        attn_logit_softcap: cfg.attn_logit_softcapping as f32,
        residual_scale: if cfg.residual_multiplier != 0.0 {
            cfg.residual_multiplier as f32
        } else {
            1.0
        },
        attention_in_multiplier: cfg.attention_in_multiplier as f32,
        attention_out_multiplier: cfg.attention_out_multiplier as f32,
        ssm_in_multiplier: cfg.ssm_in_multiplier as f32,
        ssm_out_multiplier: cfg.ssm_out_multiplier as f32,
        mamba_rms_norm: cfg.mamba_rms_norm,
        mamba_norm_before_gate: cfg.mamba_norm_before_gate,
        time_step_min: cfg.time_step_min,
        time_step_max: cfg.time_step_max,
        time_step_floor: cfg.time_step_floor,
        mamba_inner: 0,
        mamba_head_count: 0,
        mamba_head_dim: 0,
        mamba_d_state: 0,
        mamba_groups: 0,
        mamba_conv_channels: 0,
        mamba_conv_kernel: 0,
        mtp_config: cfg.mtp_config.clone(),
        single_forward: cfg.single_forward.clone(),
        latent_loop: latent_loop_cfg.clone(),
        mistral5: mistral5_cfg.clone(),
    };

    if spec.name == "zaya" && cfg.lm_head_bias {
        return Err(LoadError::Unsupported(
            "zaya lm_head_bias is not implemented".to_string(),
        ));
    }

    let head_input = match &names.streams {
        Some(streams) => HeadInput::Streams(Box::new(load_stream_mixer(
            model,
            &cfg,
            &streams.head,
            0,
            opts,
        )?)),
        None => HeadInput::Norm(load_vec(model, &names.output_norm)?),
    };
    let embedding_norm = if !names.embedding_norm.is_empty() {
        Some(load_vec(model, &names.embedding_norm)?)
    } else if spec.scaleless_embed_norm {
        Some(LoadedVec {
            name: "embed_norm (scaleless)".to_string(),
            dtype: DType::F32,
            values: vec![1.0; hidden_size],
        })
    } else {
        None
    };
    let input_affine = match &names.zaya {
        Some(zaya)
            if !zaya.input_hidden_states_scale.is_empty()
                && !zaya.input_hidden_states_bias.is_empty() =>
        {
            let scale = load_vec(model, &zaya.input_hidden_states_scale)?;
            let bias = load_vec(model, &zaya.input_hidden_states_bias)?;
            expect_len(&scale, hidden_size, &scale.name)?;
            expect_len(&bias, hidden_size, &bias.name)?;
            Some(AffineScaleBias { scale, bias })
        }
        _ => None,
    };
    let inkling_names = names.inkling.as_ref();
    let attention_residual_output_query =
        match inkling_names.filter(|n| !n.attention_residual_output.is_empty()) {
            None => None,
            Some(ink) => Some(load_vec(model, &ink.attention_residual_output)?),
        };
    let message_queries = match inkling_names.filter(|n| !n.middle_cycle_queries.is_empty()) {
        None => None,
        Some(ink) => {
            let loop_layers = cfg.loop_layers();
            let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
            let queries = model.read_f32(&ink.middle_cycle_queries)?;
            let kv = model.read_f32(&ink.middle_cycle_kv_queries)?;
            if queries.len() != 2 * loop_layers * hidden || kv.len() != 2 * loop_layers * hidden {
                return Err(LoadError::Shape {
                    name: ink.middle_cycle_queries.clone(),
                    message: format!(
                        "message query tensors are {} and {} values, expected {} each",
                        2 * loop_layers * hidden,
                        2 * loop_layers * hidden,
                        queries.len()
                    ),
                });
            }
            let mut values = vec![0.0f32; loop_layers * 4 * hidden];
            for layer in 0..loop_layers {
                let q = &queries[layer * 2 * hidden..(layer * 2 + 1) * hidden];
                let m = &queries[(layer * 2 + 1) * hidden..(layer * 2 + 2) * hidden];
                let k = &kv[layer * 2 * hidden..(layer * 2 + 1) * hidden];
                let v = &kv[(layer * 2 + 1) * hidden..(layer * 2 + 2) * hidden];
                let dst = &mut values[layer * 4 * hidden..(layer + 1) * 4 * hidden];
                // Reference order: query, key, value, mlp. The two checkpoint
                // tensors split them as (query, mlp) and (key, value); the pass-2
                // message captures pin the order.
                dst[..hidden].copy_from_slice(q);
                dst[hidden..2 * hidden].copy_from_slice(k);
                dst[2 * hidden..3 * hidden].copy_from_slice(v);
                dst[3 * hidden..4 * hidden].copy_from_slice(m);
            }
            Some(crate::runtime::MessageQueries {
                values,
                rows: loop_layers,
            })
        }
    };
    let (embeddings, output) =
        match shared {
            Some(shared) => (shared.embeddings, shared.output),
            None => {
                let embeddings = load_mat(model, &names.embedding, false, opts)?;
                let output_candidates = match &names.output_candidates {
                    Some(candidates) => candidates(),
                    None => vec![names.embedding.clone()],
                };
                let output = load_mat_candidates(model, &output_candidates, false, opts)?
                    .ok_or_else(|| LoadError::MissingCandidates {
                        what: "output projection".to_string(),
                        candidates: output_candidates.clone(),
                    })?;
                check_untied_output(
                    cfg.tie_word_embeddings,
                    embeddings.name(),
                    output.name(),
                    &output_candidates,
                )?;
                (embeddings, output)
            }
        };

    let mut layers = Vec::with_capacity(block_count);
    for (index, lc) in layer_cfgs.iter().enumerate() {
        let mut layer = load_layer(
            model,
            &cfg,
            spec,
            index,
            lc,
            max_context,
            num_dense_layers,
            opts,
        )?;
        if let Some(names) = &spec.names.ngram_embed
            && let Some(ple) = mantle_model::qwen4::ple_index(&cfg, index)
        {
            layer.ngram_embed = Some(Box::new(load_ngram_embedding(
                model, &cfg, names, index, ple, opts,
            )?));
        }
        if let Some(names) = &spec.names.qsa_indexer
            && !layer.is_recurrent
        {
            layer.qsa_indexer = Some(Box::new(load_qsa_indexer(model, &cfg, names, index, opts)?));
        }
        layers.push(layer);
    }

    // Record the Mamba geometry on the model config from the first layer and
    // reject any later layer that disagrees.
    let mamba = mamba_geometry(&layers)?;
    config.mamba_inner = mamba.inner;
    config.mamba_head_count = mamba.head_count;
    config.mamba_head_dim = mamba.head_dim;
    config.mamba_d_state = mamba.d_state;
    config.mamba_groups = mamba.groups;
    config.mamba_conv_channels = mamba.conv_channels;
    config.mamba_conv_kernel = mamba.conv_kernel;

    let mu_p_scale = if cfg.mup_enabled && hidden_size > 0 {
        (hidden_size as f64).sqrt() as f32
    } else {
        1.0
    };
    let per_layer_inputs = load_per_layer_inputs(model, &cfg, spec, block_count, opts)?;
    let (rope_inv_freq, rope_attn_scale, rope_inv_freq_local, rope_attn_scale_local) =
        instance_rope(&config);
    let mrope = resolve_mrope(&cfg, &rope_inv_freq, &layers)?;

    let (nextn_mtp, tap_drafter) = if opts.load_mtp {
        if spec.prediction.is_some() && (cfg.mtp.is_some() || cfg.num_mtp_layers > 0) {
            (
                Some(Box::new(load_nextn_mtp_weights(model, &cfg, spec, opts)?)),
                None,
            )
        } else if cfg.mtp_config.is_some() {
            (
                None,
                Some(Box::new(load_tap_drafter_weights(model, &cfg, opts)?)),
            )
        } else {
            return Err(LoadError::Unsupported(
                "this model has no MTP head".to_string(),
            ));
        }
    } else {
        (None, None)
    };

    let latent_loop = match (&names.latent_loop, &latent_loop_cfg) {
        (Some(lp_names), Some(lp_cfg)) => Some(Box::new(load_latent_loop_weights(
            model,
            lp_names,
            lp_cfg,
            hidden_size,
            opts,
        )?)),
        _ => None,
    };
    let mistral5 = match (&names.mistral5, &mistral5_cfg) {
        (Some(m5_names), Some(m5_cfg)) => {
            let readout = load_vec(model, &m5_names.wide_residual_readout)?;
            expect_len(
                &readout,
                m5_cfg.num_residual_streams,
                &m5_names.wide_residual_readout,
            )?;
            Some(Box::new(Mistral5Globals {
                wide_residual_readout: readout,
            }))
        }
        _ => None,
    };

    let mut instance = Instance {
        config,
        embeddings,
        head_input,
        output,
        layers,
        max_context,
        embedding_norm,
        input_affine,
        attention_residual_output_query,
        message_queries,
        rms_epsilon: rms_epsilon as f32,
        head_dim: max_head_dim,
        head_count,
        max_head_kv,
        max_q_dim: head_count * max_head_dim,
        max_kv_stride,
        rope_inv_freq,
        rope_attn_scale,
        rope_inv_freq_local,
        rope_attn_scale_local,
        mu_p_scale,
        rope_local_only: spec.rope_local_only,
        mrope,
        per_layer_inputs,
        audio: None,
        vision: None,
        declared_towers: Vec::new(),
        tap_drafter,
        nextn_mtp,
        latent_loop,
        mistral5,
    };
    adjust_gemma_norms(&mut instance, &cfg);
    Ok(instance)
}

/// Load the decoder half of a DSpark draft, sharing the paired target's
/// embedding and LM head.
pub(crate) fn load_dspark_draft_instance(
    model: &ModelFile,
    config_json: &[u8],
    target: &Instance,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Instance, LoadError> {
    let cfg = load_hf_config_bytes(config_json)?;
    let spec = dspark_draft_spec();
    let shared = SharedTensors {
        embeddings: target.embeddings.clone(),
        output: target.output.clone(),
    };
    load_model_with_spec(model, cfg, &spec, Some(shared), max_context, opts)
}

/// Loads and validates the next-token prediction block from `model`.
///
/// Called only when the caller explicitly opts in via [`LoadOptions::load_mtp`].
/// The block's tensors live under the container's `mtp.` prefix and share the
/// target's token tables, so no embedding or output projection is read here.
pub fn load_nextn_mtp_weights(
    model: &ModelFile,
    cfg: &HFConfig,
    decoder: &ArchSpec,
    opts: &LoadOptions,
) -> Result<NextnMtpWeights, LoadError> {
    let spec = decoder
        .prediction
        .map(|prediction| prediction())
        .ok_or_else(|| {
            LoadError::Unsupported(format!(
                "{} declares no prediction block to load",
                decoder.name
            ))
        })?;
    let spec = &spec;
    validate_spec_inventory(model, cfg, spec)?;
    let names = &spec.names;
    let input = names
        .mtp_input
        .as_ref()
        .ok_or_else(|| LoadError::Unsupported("qwen4_mtp spec has no input names".to_string()))?;
    let streams = names
        .streams
        .as_ref()
        .ok_or_else(|| LoadError::Unsupported("qwen4_mtp spec has no stream names".to_string()))?;

    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let mut embedding_norm = load_vec(model, &input.embedding_norm)?;
    expect_len(&embedding_norm, hidden, &embedding_norm.name)?;
    let mut hidden_norm = load_vec(model, &input.hidden_norm)?;
    let embedding_proj = load_mat(model, &input.embedding_proj, true, opts)?;
    expect_shaped(&embedding_proj, hidden, hidden, embedding_proj.name())?;
    let hidden_proj = load_mat(model, &input.hidden_proj, true, opts)?;
    expect_shaped(&hidden_proj, hidden, hidden, hidden_proj.name())?;

    let layer_cfgs = resolve_layer_configs(cfg, spec)?;
    let lc = layer_cfgs.first().ok_or_else(|| {
        LoadError::Unsupported("the config declares no prediction block".to_string())
    })?;
    let max_context = to_usize(cfg.max_position_embeddings, "max_position_embeddings")?;
    let mut layer = load_layer(model, cfg, spec, 0, lc, max_context, 0, opts)?;
    // Names come from `mtp.layers.0.*`; the runtime address is one past the
    // decoder so its KV cache and taps cannot alias a decoder layer's.
    layer.index = to_usize(cfg.num_hidden_layers, "num_hidden_layers")?;
    let indexer = names
        .qsa_indexer
        .as_ref()
        .ok_or_else(|| LoadError::Unsupported("qwen4_mtp spec has no indexer names".to_string()))?;
    layer.qsa_indexer = Some(Box::new(load_qsa_indexer(model, cfg, indexer, 0, opts)?));

    let mut head_mixer = load_stream_mixer(model, cfg, &streams.head, 0, opts)?;
    if head_mixer.inject.is_some() {
        return Err(LoadError::Unsupported(
            "the prediction head mixer writes back to the streams; the head reads one reduced \
             state"
                .to_string(),
        ));
    }
    // The block's norms are stored one-centred exactly as the decoder's are, so
    // they take the same adjustment the decoder pass applies.
    if needs_one_centered_rms_norm(cfg) {
        one_center(&mut embedding_norm);
        one_center(&mut hidden_norm);
        one_center_layer(&mut layer);
        one_center(&mut head_mixer.norm);
    }
    Ok(NextnMtpWeights {
        embedding_norm,
        hidden_norm,
        embedding_proj,
        hidden_proj,
        layer,
        head_mixer,
    })
}

/// Loads and validates the tap-drafter weights from `model`.
///
/// Called only when the caller explicitly opts in via [`LoadOptions::load_mtp`].
pub fn load_tap_drafter_weights(
    model: &ModelFile,
    cfg: &HFConfig,
    opts: &LoadOptions,
) -> Result<TapDrafterWeights, LoadError> {
    let mtp_hf = cfg
        .mtp_config
        .as_ref()
        .ok_or_else(|| LoadError::Unsupported("this model has no MTP head".to_string()))?;
    if !mantle_model::is_inkling2_loop_config(cfg) {
        return Err(LoadError::Unsupported(
            "this MTP head requires a looped decoder".to_string(),
        ));
    }
    let passes = usize::try_from(cfg.loop_num_passes.max(1)).unwrap_or(1);
    mantle_model::inkling::validate_mtp_config(cfg, mtp_hf, passes)
        .map_err(LoadError::Unsupported)?;

    let hidden = to_usize(mtp_hf.hidden_size, "mtp.hidden_size")?;
    let num_layers = to_usize(mtp_hf.num_hidden_layers, "mtp.num_hidden_layers")?;
    let heads = to_usize(mtp_hf.num_attention_heads, "mtp.num_attention_heads")?;
    let kv_heads = to_usize(mtp_hf.num_key_value_heads, "mtp.num_key_value_heads")?;
    let head_dim = to_usize(mtp_hf.head_dim, "mtp.head_dim")?;
    let intermediate = to_usize(mtp_hf.intermediate_size, "mtp.intermediate_size")?;
    let block_size = to_usize(mtp_hf.block_size, "mtp.block_size")?;
    let markov_rank = to_usize(mtp_hf.markov_rank, "mtp.markov_rank")?;
    let vocab = to_usize(cfg.vocab_size, "vocab_size")?;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let sliding_window = if opts.disable_swa {
        0
    } else {
        to_usize(mtp_hf.sliding_window_size.max(0), "mtp.sliding_window_size")?
    };
    let local_layer_ids: Vec<usize> = mtp_hf.local_layer_ids.iter().map(|&v| v as usize).collect();
    let target_layer_ids: Vec<usize> = mtp_hf
        .target_layer_ids
        .iter()
        .map(|&v| v as usize)
        .collect();
    let num_taps = target_layer_ids.len();

    // Validate presence and exact tensor shapes for every expected MTP tensor.
    for name in mantle_model::inkling::mtp_tensor_names(mtp_hf) {
        let entry = model
            .tensor(&name)
            .ok_or_else(|| LoadError::MissingTensor { name: name.clone() })?;
        let expected =
            mantle_model::inkling::mtp_expected_shape(mtp_hf, vocab, &name).map_err(|message| {
                LoadError::Shape {
                    name: name.clone(),
                    message,
                }
            })?;
        let actual: Vec<u64> = entry.shape.iter().map(|&d| d as u64).collect();
        if actual != expected {
            return Err(LoadError::Shape {
                name,
                message: format!("shape {:?}, want {expected:?}", entry.shape),
            });
        }
    }

    // Fuse weights: [num_layers + 1, num_taps], row-wise softmax in f32.
    let fuse_raw = model.read_f32("mtp.fuse_weight")?;
    let fuse_rows = num_layers + 1;
    if fuse_raw.len() != fuse_rows * num_taps {
        return Err(LoadError::Shape {
            name: "mtp.fuse_weight".to_string(),
            message: format!("{} values, want {}", fuse_raw.len(), fuse_rows * num_taps),
        });
    }
    let mut fuse_alpha = Vec::with_capacity(fuse_rows);
    for r in 0..fuse_rows {
        let row = &fuse_raw[r * num_taps..(r + 1) * num_taps];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for v in &mut exps {
            *v /= sum;
        }
        fuse_alpha.push(exps);
    }

    let mask_embed = load_vec(model, "mtp.mask_embed")?;
    expect_len(&mask_embed, hidden, "mtp.mask_embed")?;
    let norm = load_vec(model, "mtp.norm.weight")?;
    expect_len(&norm, hidden, "mtp.norm.weight")?;

    let mut layers = Vec::with_capacity(num_layers);
    for index in 0..num_layers {
        let base = format!("mtp.layers.{index}");
        let dflare_norm = load_vec(model, &format!("{base}.dflare_norm.weight"))?;
        expect_len(&dflare_norm, hidden, &dflare_norm.name)?;
        let input_layernorm = load_vec(model, &format!("{base}.input_layernorm.weight"))?;
        expect_len(&input_layernorm, hidden, &input_layernorm.name)?;
        let post_attention_layernorm =
            load_vec(model, &format!("{base}.post_attention_layernorm.weight"))?;
        expect_len(
            &post_attention_layernorm,
            hidden,
            &post_attention_layernorm.name,
        )?;

        let q_proj = load_mat(
            model,
            &format!("{base}.self_attn.q_proj.weight"),
            true,
            opts,
        )?;
        expect_shaped(&q_proj, q_dim, hidden, q_proj.name())?;
        let q_norm = load_vec(model, &format!("{base}.self_attn.q_norm.weight"))?;
        expect_len(&q_norm, head_dim, &q_norm.name)?;
        let k_proj = load_mat(
            model,
            &format!("{base}.self_attn.k_proj.weight"),
            true,
            opts,
        )?;
        expect_shaped(&k_proj, kv_dim, hidden, k_proj.name())?;
        let k_norm = load_vec(model, &format!("{base}.self_attn.k_norm.weight"))?;
        expect_len(&k_norm, head_dim, &k_norm.name)?;
        let v_proj = load_mat(
            model,
            &format!("{base}.self_attn.v_proj.weight"),
            true,
            opts,
        )?;
        expect_shaped(&v_proj, kv_dim, hidden, v_proj.name())?;

        let k_proj_ctx = load_mat(
            model,
            &format!("{base}.self_attn.k_proj_ctx.weight"),
            true,
            opts,
        )?;
        expect_shaped(&k_proj_ctx, kv_dim, hidden, k_proj_ctx.name())?;
        let k_norm_ctx = load_vec(model, &format!("{base}.self_attn.k_norm_ctx.weight"))?;
        expect_len(&k_norm_ctx, head_dim, &k_norm_ctx.name)?;
        let v_proj_ctx = load_mat(
            model,
            &format!("{base}.self_attn.v_proj_ctx.weight"),
            true,
            opts,
        )?;
        expect_shaped(&v_proj_ctx, kv_dim, hidden, v_proj_ctx.name())?;
        let o_proj = load_mat(
            model,
            &format!("{base}.self_attn.o_proj.weight"),
            true,
            opts,
        )?;
        expect_shaped(&o_proj, hidden, q_dim, o_proj.name())?;

        let gate_proj = load_mat(model, &format!("{base}.mlp.gate_proj.weight"), true, opts)?;
        expect_shaped(&gate_proj, intermediate, hidden, gate_proj.name())?;
        let up_proj = load_mat(model, &format!("{base}.mlp.up_proj.weight"), true, opts)?;
        expect_shaped(&up_proj, intermediate, hidden, up_proj.name())?;
        let down_proj = load_mat(model, &format!("{base}.mlp.down_proj.weight"), true, opts)?;
        expect_shaped(&down_proj, hidden, intermediate, down_proj.name())?;

        let is_local = !opts.disable_swa && local_layer_ids.contains(&index);
        layers.push(TapDrafterLayerWeights {
            index,
            is_local,
            sliding_window: if is_local { sliding_window } else { 0 },
            dflare_norm,
            input_layernorm,
            post_attention_layernorm,
            q_proj,
            q_norm,
            k_proj,
            k_norm,
            v_proj,
            k_proj_ctx,
            k_norm_ctx,
            v_proj_ctx,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    let markov_dflare_norm = load_vec(model, "mtp.markov_head.dflare_norm.weight")?;
    expect_len(&markov_dflare_norm, hidden, &markov_dflare_norm.name)?;
    let markov_w1 = load_mat(model, "mtp.markov_head.markov_w1.weight", false, opts)?;
    expect_shaped(&markov_w1, vocab, markov_rank, markov_w1.name())?;
    let rnn_proj_weight = load_mat(model, "mtp.markov_head.rnn_proj.weight", true, opts)?;
    expect_shaped(
        &rnn_proj_weight,
        3 * markov_rank,
        2 * markov_rank + 2 * hidden,
        rnn_proj_weight.name(),
    )?;
    let rnn_proj_bias = load_vec(model, "mtp.markov_head.rnn_proj.bias")?;
    expect_len(&rnn_proj_bias, 3 * markov_rank, &rnn_proj_bias.name)?;
    let hidden_out_weight = load_mat(model, "mtp.markov_head.hidden_out.weight", true, opts)?;
    expect_shaped(
        &hidden_out_weight,
        hidden,
        markov_rank,
        hidden_out_weight.name(),
    )?;
    let hidden_out_bias = load_vec(model, "mtp.markov_head.hidden_out.bias")?;
    expect_len(&hidden_out_bias, hidden, &hidden_out_bias.name)?;

    let config = MtpConfig {
        hidden_size: hidden,
        num_hidden_layers: num_layers,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim,
        intermediate_size: intermediate,
        max_position_embeddings: to_usize(
            mtp_hf.max_position_embeddings.max(0),
            "mtp.max_position_embeddings",
        )?,
        rms_norm_eps: mtp_hf.rms_norm_eps as f32,
        rope_theta: mtp_hf.rope_theta,
        local_layer_ids,
        sliding_window_size: sliding_window,
        block_size,
        markov_rank,
        target_layer_ids,
    };

    Ok(TapDrafterWeights {
        config,
        fuse_alpha,
        mask_embed,
        norm,
        layers,
        markov: TapDrafterMarkovWeights {
            dflare_norm: markov_dflare_norm,
            markov_w1,
            rnn_proj_weight,
            rnn_proj_bias,
            hidden_out_weight,
            hidden_out_bias,
        },
    })
}

/// Load the per-layer input projection and norm tensors.
fn load_per_layer_inputs(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    block_count: usize,
    opts: &LoadOptions,
) -> Result<Option<PerLayerInputs>, LoadError> {
    if cfg.hidden_size_per_layer_input <= 0 {
        return Ok(None);
    }
    let names = &spec.names;
    let embedding_name = &names.per_layer_embedding;
    let projection_name = &names.per_layer_model_projection;
    let norm_name = &names.per_layer_projection_norm;
    if embedding_name.is_empty() || projection_name.is_empty() || norm_name.is_empty() {
        return Err(LoadError::Unsupported(
            "per-layer input tensor names are not defined".to_string(),
        ));
    }
    let hidden_per_layer = to_usize(
        cfg.hidden_size_per_layer_input,
        "hidden_size_per_layer_input",
    )?;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let total = hidden_per_layer
        .checked_mul(block_count)
        .ok_or_else(|| LoadError::Shape {
            name: embedding_name.clone(),
            message: "per-layer width overflow".to_string(),
        })?;

    let embeddings = load_mat(model, embedding_name, false, opts)?;
    if spec.name == "gemma3n_text" {
        if cfg.vocab_size_per_layer_input != 0 && cfg.vocab_size_per_layer_input != cfg.vocab_size {
            return Err(LoadError::Unsupported(
                "gemma3n_text: separate per-layer input vocabulary".into(),
            ));
        }
        expect_shaped(
            &embeddings,
            to_usize(cfg.vocab_size, "vocab_size")?,
            total,
            embedding_name,
        )?;
    } else if embeddings.cols() != total {
        return Err(LoadError::Shape {
            name: embeddings.name().to_string(),
            message: format!(
                "per-layer embeddings width {} incompatible with layers={block_count} hidden={hidden_per_layer}",
                embeddings.cols()
            ),
        });
    }
    let projection = load_mat(model, projection_name, false, opts)?;
    let projection_norm = load_vec(model, norm_name)?;
    expect_shaped(&projection, total, hidden, projection.name())?;
    expect_len(&projection_norm, hidden_per_layer, &projection_norm.name)?;

    Ok(Some(PerLayerInputs {
        embeddings,
        projection,
        projection_norm,
        hidden_size: hidden_per_layer,
        layer_count: block_count,
        embedding_scale: round_float32_to_bf16((hidden_per_layer as f32).sqrt()),
        projection_scale: round_float32_to_bf16(1.0 / (hidden as f32).sqrt()),
        input_scale: round_float32_to_bf16(std::f32::consts::FRAC_1_SQRT_2),
    }))
}

/// Adds `1.0` to one norm weight. Gemma 2, Gemma 3, Qwen3.5 and Qwen4 RMSNorm
/// weights are stored one-centred. The gated DeltaNet norm is plain and is not
/// touched.
pub(crate) fn one_center(norm: &mut LoadedVec) {
    for value in &mut norm.values {
        *value += 1.0;
    }
}

/// One-centres every norm a block carries: its residual mixers, its indexer,
/// its n-gram block and its post-sublayer norms.
pub(crate) fn one_center_layer(layer: &mut Layer) {
    match &mut layer.residual {
        Residual::Single {
            attn_norm,
            ffn_norm,
        } => {
            one_center(attn_norm);
            one_center(ffn_norm);
        }
        Residual::Streams { attn, ffn } => {
            one_center(&mut attn.norm);
            one_center(&mut ffn.norm);
        }
    }
    if let Some(ngram) = &mut layer.ngram_embed {
        one_center(&mut ngram.norm_key);
        one_center(&mut ngram.norm_query);
        one_center(&mut ngram.norm_conv);
    }
    if let Some(indexer) = &mut layer.qsa_indexer {
        one_center(&mut indexer.q_norm);
        one_center(&mut indexer.k_norm);
    }
    for norm in [
        &mut layer.post_attn_norm,
        &mut layer.post_ffn_norm,
        &mut layer.attn_q_norm,
        &mut layer.attn_k_norm,
    ]
    .into_iter()
    .flatten()
    {
        one_center(norm);
    }
}

/// Gemma 2, Gemma 3, Qwen3.5, Qwen4, and Muse Glimmer RMSNorm weights are
/// stored one-centred, so `1.0` is added after load. `gemma4` and `gemma3n`
/// opt out; `muse_glimmer` one-centers only per-layer sandwich norms (not the
/// final output norm or synthesized scaleless norms).
fn adjust_gemma_norms(instance: &mut Instance, cfg: &HFConfig) {
    if needs_layer_only_one_centered_rms_norm(cfg) {
        for layer in &mut instance.layers {
            match &mut layer.residual {
                Residual::Single {
                    attn_norm,
                    ffn_norm,
                } => {
                    one_center(attn_norm);
                    one_center(ffn_norm);
                }
                Residual::Streams { attn, ffn } => {
                    one_center(&mut attn.norm);
                    one_center(&mut ffn.norm);
                }
            }
            for norm in [&mut layer.post_attn_norm, &mut layer.post_ffn_norm]
                .into_iter()
                .flatten()
            {
                one_center(norm);
            }
        }
        return;
    }
    if !needs_one_centered_rms_norm(cfg) {
        return;
    }
    match &mut instance.head_input {
        HeadInput::Norm(norm) => one_center(norm),
        HeadInput::Streams(mixer) => one_center(&mut mixer.norm),
    }
    for layer in &mut instance.layers {
        one_center_layer(layer);
    }
}

fn needs_layer_only_one_centered_rms_norm(cfg: &HFConfig) -> bool {
    let model_type = cfg.model_type.trim().to_ascii_lowercase();
    if model_type == "muse_glimmer" || model_type == "muse_glimmer_text" {
        return true;
    }
    cfg.architectures.iter().any(|raw| {
        let tag = raw.trim().to_ascii_lowercase();
        tag.contains("muse_glimmer") || tag.contains("museglimmer")
    })
}

/// Whether the checkpoint stores one-centred RMSNorm weights.
fn needs_one_centered_rms_norm(cfg: &HFConfig) -> bool {
    let mut tags = Vec::with_capacity(1 + cfg.architectures.len());
    tags.push(cfg.model_type.clone());
    tags.extend(cfg.architectures.iter().cloned());
    let mut one_centered = false;
    for raw in tags {
        let tag = raw.trim().to_ascii_lowercase();
        if tag.contains("gemma4") || tag.contains("gemma3n") {
            return false;
        }
        if tag == "gemma"
            || tag.contains("gemma2")
            || tag.contains("gemma3")
            || tag.contains("qwen3_5")
            || tag.contains("minicpmo")
            || tag.contains("qwen4_moe")
            || tag.contains("qwen4_exp")
            || tag.contains("agnes_moe")
            || tag.contains("agnesmoe")
        {
            one_centered = true;
        }
    }
    one_centered
}

/// `logits_scaling` is a divisor, so the runtime multiplier is its reciprocal.
/// Refuses an output projection that fell back to the embedding matrix when
/// the config says the two are separate. That happens when a checkpoint
/// stores its head under a name the spec does not list, and the model then
/// decodes with the wrong matrix and prints noise instead of failing.
fn check_untied_output(
    tie_word_embeddings: Option<bool>,
    embedding: &str,
    output: &str,
    candidates: &[String],
) -> Result<(), LoadError> {
    if tie_word_embeddings == Some(false) && output == embedding {
        return Err(LoadError::MissingCandidates {
            what: "output projection (tie_word_embeddings is false, so the embedding matrix is not it)"
                .to_string(),
            candidates: candidates.iter().filter(|c| *c != embedding).cloned().collect(),
        });
    }
    Ok(())
}

fn lm_head_multiplier(cfg: &HFConfig) -> f64 {
    if cfg.lm_head_multiplier != 0.0 {
        return cfg.lm_head_multiplier;
    }
    if cfg.output_multiplier > 0.0 {
        return cfg.output_multiplier;
    }
    if cfg.logits_scaling > 0.0 {
        return 1.0 / cfg.logits_scaling;
    }
    0.0
}

/// Architectures whose tensor naming this unit implements. A model of any
/// other family is rejected rather than loaded with guessed names.
fn ensure_supported_arch(spec: &ArchSpec, cfg: &HFConfig) -> Result<(), LoadError> {
    match spec.name.as_str() {
        "afmoe" => {
            if cfg.num_experts <= 0
                || cfg.num_shared_experts <= 0
                || cfg.num_dense_layers < 0
                || cfg.num_dense_layers >= cfg.num_hidden_layers
                || !matches!(cfg.hidden_activation.as_str(), "silu" | "swish")
            {
                return Err(LoadError::Unsupported(
                    "AFMoE requires routed SiLU layers with a shared expert".into(),
                ));
            }
            Ok(())
        }
        // Only the dense text slice shares Gemma 4's gated PLE residual.
        "gemma3n_text" => {
            if cfg.hidden_size_per_layer_input <= 0 {
                return Err(LoadError::Unsupported(
                    "gemma3n_text requires per-layer inputs".into(),
                ));
            }
            if cfg.altup_num_inputs != 0
                || cfg.altup_active_idx != 0
                || cfg.altup_correct_scale
                || cfg.altup_coef_clip != 0.0
                || cfg.laurel_rank != 0
                || cfg.activation_sparsity_pattern.iter().any(|&s| s != 0.0)
            {
                return Err(LoadError::Unsupported(
                    "gemma3n_text: AltUp, LAuReL and activation sparsity are unsupported".into(),
                ));
            }
            if cfg.attention_bias
                || !matches!(
                    cfg.hidden_activation.as_str(),
                    "gelu_pytorch_tanh" | "gelu" | "silu"
                )
                || cfg
                    .layer_types
                    .iter()
                    .any(|ty| !matches!(ty.as_str(), "full_attention" | "sliding_attention"))
            {
                return Err(LoadError::Unsupported(
                    "gemma3n_text requires dense, bias-free attention and GELU or SiLU".into(),
                ));
            }
            Ok(())
        }
        "llama"
        | "qwen3"
        | "mistral"
        | "smollm3"
        | "lfm2"
        | "lfm2_moe"
        | "lfm3"
        | "lfm3_vl"
        | "lfm3_omni"
        | "gemma3_text"
        | "gemma4"
        | "qwen3_5"
        | "qwen3_5_moe"
        | "minicpmo"
        | "granite"
        | "granitemoehybrid"
        | "falcon_h1"
        | "inkling2_loop"
        | "minicpm5_moe"
        | "muse_glimmer"
        | "qwen4_moe"
        | "agnes_moe"
        | "nemotron_labs_sigma"
        | "zaya"
        | "dory2"
        | "mistral_large5" => Ok(()),
        other => Err(LoadError::Unsupported(format!(
            "architecture {other} is outside the implemented text slice"
        ))),
    }
}

fn validate_layer_types(cfg: &HFConfig, spec: &ArchSpec) -> Result<(), LoadError> {
    if spec.use_layer_types || cfg.layer_types.is_empty() {
        return Ok(());
    }
    let allow_sliding = cfg.sliding_window > 0;
    for (index, layer_type) in cfg.layer_types.iter().enumerate() {
        let lowered = layer_type.trim().to_ascii_lowercase();
        if lowered.is_empty()
            || lowered == "full_attention"
            || lowered == "attention"
            || (allow_sliding && lowered == "sliding_attention")
        {
            continue;
        }
        return Err(LoadError::Unsupported(format!(
            "layer_types[{index}]={layer_type:?} for arch {}",
            spec.name
        )));
    }
    Ok(())
}

fn block_count_for_config(cfg: &HFConfig, spec: &ArchSpec) -> Result<usize, LoadError> {
    let count = match spec.blocks {
        BlockSource::Prediction if cfg.num_mtp_layers > 0 => {
            to_usize(cfg.num_mtp_layers, "num_mtp_layers")?
        }
        BlockSource::Prediction => {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message: "num_mtp_layers is unset: the container declares no prediction block"
                    .to_string(),
            });
        }
        BlockSource::Decoder if spec.use_layer_types && !cfg.layer_types.is_empty() => {
            cfg.layer_types.len()
        }
        BlockSource::Decoder if cfg.num_hidden_layers > 0 => {
            to_usize(cfg.num_hidden_layers, "num_hidden_layers")?
        }
        BlockSource::Decoder if !cfg.feed_forward_length.is_empty() => {
            cfg.feed_forward_length.len()
        }
        BlockSource::Decoder if !cfg.layer_types.is_empty() => cfg.layer_types.len(),
        BlockSource::Decoder => {
            return Err(LoadError::Shape {
                name: "config".to_string(),
                message: "could not determine layer count from config".to_string(),
            });
        }
    };
    if count > MAX_CONFIG_LAYERS {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer count {count} exceeds limit {MAX_CONFIG_LAYERS}"),
        });
    }
    Ok(count)
}

fn infer_ffn_length(model: &ModelFile, names: &ArchNames, layer: i64) -> i64 {
    let Some(name_fn) = &names.ffn_gate else {
        return 0;
    };
    model
        .tensor(&name_fn(layer))
        .and_then(|entry| entry.shape.first().copied())
        .map(|dim| dim as i64)
        .unwrap_or(0)
}

/// Whether a layer carries a dense FFN. Only asked of a routed layer, where the
/// reference replaces the FFN and the checkpoint therefore omits it.
fn has_dense_ffn(model: &ModelFile, names: &ArchNames, layer: i64) -> bool {
    let name = names
        .ffn_gate_up
        .as_ref()
        .or(names.ffn_gate.as_ref())
        .map(|name_fn| name_fn(layer));
    name.is_some_and(|name| model.tensor(&name).is_some())
}

pub(crate) fn to_usize(value: i64, what: &str) -> Result<usize, LoadError> {
    if value < 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("{what} is negative: {value}"),
        });
    }
    usize::try_from(value).map_err(|_| LoadError::Shape {
        name: "config".to_string(),
        message: format!("{what} is too large: {value}"),
    })
}

/// One layer's resolved attention configuration.
///
/// The loader derives every field once from the config; the forward builds
/// its `Layer` from this and a gate reads the same values.
#[derive(Clone, Debug)]
pub struct LayerLoadConfig {
    pub attn_type: String,
    pub attn_window: usize,
    pub head_count: usize,
    pub head_kv: usize,
    pub head_dim: usize,
    /// The relative-bias projection width: the sliding window on sliding
    /// layers, `rel_extent` on full ones.
    pub rel_bias_extent: usize,
    attn_scale: f32,
    value_from_key: bool,
    apply_v_norm: bool,
    shared_kv_source: Option<usize>,
    store_full_kv: bool,
    rope_inv_freq: Option<Vec<f64>>,
    rope_attn_scale: f32,
    llama4_query_scale: Option<mantle_model::Llama4QueryScale>,
}

impl LayerLoadConfig {
    /// The widths an inventory checks tensor shapes against.
    pub fn geometry(&self) -> LayerGeometry {
        LayerGeometry {
            full_attention: self.attn_type == "full_attention",
            heads: self.head_count,
            kv_heads: self.head_kv,
            head_dim: self.head_dim,
            rel_bias_extent: self.rel_bias_extent,
        }
    }
}

fn build_layer_load_configs(
    cfg: &HFConfig,
    spec: &ArchSpec,
    block_count: usize,
    default_head_dim: usize,
) -> Result<(Vec<LayerLoadConfig>, Vec<String>), LoadError> {
    let layer_types = match spec.blocks {
        BlockSource::Prediction => cfg.mtp.as_ref().map(|m| m.layer_types.clone()),
        BlockSource::Decoder => None,
    }
    .unwrap_or_else(|| derive_layer_types(cfg, block_count));
    let head_count = cfg.num_attention_heads;
    if head_count <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "num_attention_heads must be set".to_string(),
        });
    }
    let default_head_count = to_usize(head_count, "num_attention_heads")?;
    let default_kv_heads = if cfg.num_key_value_heads <= 0 {
        default_head_count
    } else {
        to_usize(cfg.num_key_value_heads, "num_key_value_heads")?
    };

    let mut out = Vec::with_capacity(block_count);
    for index in 0..block_count {
        let mut lc = LayerLoadConfig {
            attn_type: "full_attention".to_string(),
            attn_window: 0,
            head_count: default_head_count,
            head_kv: default_kv_heads,
            head_dim: default_head_dim,
            rel_bias_extent: 0,
            attn_scale: (1.0 / (default_head_dim as f64).sqrt()) as f32,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source: None,
            store_full_kv: false,
            rope_inv_freq: None,
            rope_attn_scale: 0.0,
            llama4_query_scale: None,
        };
        if layer_types.len() == block_count
            && let Some(layer_type) = layer_types.get(index)
            && !layer_type.is_empty()
        {
            lc.attn_type = layer_type.clone();
        }
        if lc.attn_type == "sliding_attention" && cfg.sliding_window > 0 {
            lc.attn_window = to_usize(cfg.sliding_window, "sliding_window")?;
        }
        lc.rel_bias_extent = if lc.attn_type == "full_attention" {
            to_usize(cfg.rel_extent.max(0), "rel_extent")?
        } else {
            lc.attn_window
        };
        apply_attention_type_geometry(&mut lc, cfg)?;
        if cfg.attention_multiplier != 0.0 {
            lc.attn_scale = cfg.attention_multiplier as f32;
        }
        if spec.use_layer_types && is_non_attention_layer_type(&lc.attn_type) {
            lc.head_kv = 0;
            lc.attn_scale = 0.0;
            out.push(lc);
            continue;
        }
        // Gemma attention features (per-layer rope, v-norms, shared KV) apply
        // to gemma4 and gemma3n_text only; gemma3_text keeps its
        // 1/sqrt(head_dim) score scale and takes its rope from the per-type
        // profiles below.
        apply_gemma_attention_config(&mut lc, cfg, &spec.name, index)?;
        lc.llama4_query_scale = mantle_model::llama4_query_scale_for_config(cfg, &lc.attn_type);
        if spec.zero_tail_partial_rope {
            let (inv_freq, attn_scale) =
                layer_zero_tail_rope_for_config(cfg, &lc.attn_type, lc.head_dim as i64).map_err(
                    |err| LoadError::Shape {
                        name: format!("layer {index} rope"),
                        message: err.to_string(),
                    },
                )?;
            lc.rope_inv_freq = Some(inv_freq);
            lc.rope_attn_scale = attn_scale;
        }
        // A config that declares a rope profile for this attention type
        // rotates the layer with that profile, as HF does, rather than with
        // the instance vectors: Gemma 3 scales its global layers only.
        if lc.rope_inv_freq.is_none()
            && cfg
                .rope_parameters_by_type
                .as_ref()
                .is_some_and(|by_type| by_type.contains_key(&lc.attn_type))
        {
            let (inv_freq, attn_scale) =
                layer_rope_for_config(cfg, &lc.attn_type, lc.head_dim as i64).map_err(|err| {
                    LoadError::Shape {
                        name: format!("layer {index} rope"),
                        message: err.to_string(),
                    }
                })?;
            lc.rope_inv_freq = Some(inv_freq);
            lc.rope_attn_scale = attn_scale;
        }
        out.push(lc);
    }
    apply_gemma_shared_kv_config(&mut out, &layer_types, cfg, &spec.name)?;
    Ok((out, layer_types))
}

/// Applies the config's per-attention-type head overrides.
///
/// Only sliding layers have a per-type override today; a zero field keeps the
/// base value. The score scale follows the resolved head dimension unless
/// `attention_multiplier` overrides it later.
fn apply_attention_type_geometry(
    lc: &mut LayerLoadConfig,
    cfg: &HFConfig,
) -> Result<(), LoadError> {
    if lc.attn_type != "sliding_attention" {
        return Ok(());
    }
    if cfg.swa_num_attention_heads > 0 {
        lc.head_count = to_usize(cfg.swa_num_attention_heads, "swa_num_attention_heads")?;
    }
    if cfg.swa_num_key_value_heads > 0 {
        lc.head_kv = to_usize(cfg.swa_num_key_value_heads, "swa_num_key_value_heads")?;
    }
    if cfg.swa_head_dim > 0 {
        lc.head_dim = to_usize(cfg.swa_head_dim, "swa_head_dim")?;
    }
    if lc.head_count == 0 || lc.head_dim == 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer type {} has zero heads or head_dim", lc.attn_type),
        });
    }
    lc.attn_scale = (1.0 / (lc.head_dim as f64).sqrt()) as f32;
    Ok(())
}

/// Resolve the per-layer attention geometry from a config, without a model.
///
/// This runs the same [`build_layer_load_configs`] a load runs, so a gate
/// reads the values the forward uses rather than re-deriving them. A spec
/// with an inventory requires an explicit or hidden-size-derived head
/// dimension; model-based inference is not available here.
pub fn resolve_layer_configs(
    cfg: &HFConfig,
    spec: &ArchSpec,
) -> Result<Vec<LayerLoadConfig>, LoadError> {
    let block_count = block_count_for_config(cfg, spec)?;
    if cfg.num_attention_heads <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "num_attention_heads must be set".to_string(),
        });
    }
    let head_dim = if cfg.head_dim > 0 {
        cfg.head_dim
    } else if cfg.hidden_size % cfg.num_attention_heads == 0 {
        cfg.hidden_size / cfg.num_attention_heads
    } else {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "head_dim is unset and hidden_size is not divisible by the head count"
                .to_string(),
        });
    };
    let head_dim = to_usize(head_dim, "head_dim")?;
    let (configs, _) = build_layer_load_configs(cfg, spec, block_count, head_dim)?;
    Ok(configs)
}

fn is_gemma3n_or_gemma4(arch: &str) -> bool {
    matches!(arch, "gemma4" | "gemma3n_text")
}

/// Apply Gemma attention overrides (V-norm, unit attn scale, global head dim,
/// K=V sharing, per-layer RoPE).
fn apply_gemma_attention_config(
    lc: &mut LayerLoadConfig,
    cfg: &HFConfig,
    arch: &str,
    layer: usize,
) -> Result<(), LoadError> {
    if !is_gemma3n_or_gemma4(arch) {
        return Ok(());
    }
    lc.apply_v_norm = true;
    lc.attn_scale = 1.0;
    if arch == "gemma4" && lc.attn_type == "full_attention" && cfg.global_head_dim > 0 {
        lc.head_dim = to_usize(cfg.global_head_dim, "global_head_dim")?;
    }
    if arch == "gemma4" && lc.attn_type == "full_attention" && cfg.attention_k_eq_v {
        lc.value_from_key = true;
        if cfg.num_global_key_value_heads > 0 {
            lc.head_kv = to_usize(cfg.num_global_key_value_heads, "num_global_key_value_heads")?;
        }
    }
    let (inv_freq, attn_scale) = layer_rope_for_config(cfg, &lc.attn_type, lc.head_dim as i64)
        .map_err(|err| LoadError::Shape {
            name: format!("layer {layer} rope"),
            message: err.to_string(),
        })?;
    lc.rope_inv_freq = Some(inv_freq);
    lc.rope_attn_scale = attn_scale;
    Ok(())
}

/// Configure Gemma shared KV layers. The last layer of each attention type in
/// the prefix becomes a full-KV source; every trailing layer reads the most
/// recent source of its own type.
fn apply_gemma_shared_kv_config(
    out: &mut [LayerLoadConfig],
    layer_types: &[String],
    cfg: &HFConfig,
    arch: &str,
) -> Result<(), LoadError> {
    if !is_gemma3n_or_gemma4(arch)
        || cfg.num_kv_shared_layers <= 0
        || layer_types.len() != out.len()
    {
        return Ok(());
    }
    let shared_layers = cfg.num_kv_shared_layers as usize;
    let Some(first_shared) = out.len().checked_sub(shared_layers) else {
        return Ok(());
    };
    if first_shared == 0 {
        return Ok(());
    }
    let prev = &layer_types[..first_shared];
    for index in 0..prev.len() {
        let last = prev
            .iter()
            .rposition(|layer_type| layer_type == &prev[index])
            .unwrap_or(index);
        if index == last {
            out[index].store_full_kv = true;
        }
    }
    for index in first_shared..out.len() {
        let layer_type = &layer_types[index];
        let mut source = None;
        for j in (0..first_shared).rev() {
            if &prev[j] == layer_type {
                source = Some(j);
                break;
            }
        }
        match source {
            Some(source) => out[index].shared_kv_source = Some(source),
            None => {
                return Err(LoadError::Shape {
                    name: format!("layer {index}"),
                    message: format!("no shared kv source for type {layer_type:?}"),
                });
            }
        }
    }
    Ok(())
}

fn derive_layer_types(cfg: &HFConfig, block_count: usize) -> Vec<String> {
    if cfg.layer_types.len() == block_count {
        return cfg.layer_types.clone();
    }
    if cfg.sliding_window_pattern.pattern.len() == block_count && cfg.sliding_window > 0 {
        return cfg
            .sliding_window_pattern
            .pattern
            .iter()
            .map(|&sliding| {
                if sliding {
                    "sliding_attention".to_string()
                } else {
                    "full_attention".to_string()
                }
            })
            .collect();
    }
    if cfg.global_attn_every_n_layers > 0 && cfg.sliding_window > 0 {
        let every = cfg.global_attn_every_n_layers;
        return (0..block_count)
            .map(|index| {
                if ((index as i64) + 1) % every == 0 {
                    "full_attention".to_string()
                } else {
                    "sliding_attention".to_string()
                }
            })
            .collect();
    }
    Vec::new()
}

fn is_non_attention_layer_type(layer_type: &str) -> bool {
    let normalized = layer_type.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" | "attention" | "full_attention" | "sliding_attention" => false,
        "linear_attention" | "mamba" | "conv" | "mlp" => true,
        other => other.contains("linear") || other.contains("conv"),
    }
}

/// The mechanism-specific blocks a block-attention layer adds to `Layer`.
#[derive(Default)]
struct BlockAttentionFields {
    block_residual: Option<crate::runtime::BlockResidualQueries>,
    relative_bias: Option<crate::runtime::RelativeBias>,
    attn_sink: Option<Weight>,
    q_l2_clip: Option<LoadedVec>,
    key_input_norm: Option<LoadedVec>,
    value_input_norm: Option<LoadedVec>,
    key_conv: Option<crate::runtime::DepthwiseConv>,
    value_conv: Option<crate::runtime::DepthwiseConv>,
    post_attn_conv: Option<crate::runtime::DepthwiseConv>,
    post_ffn_conv: Option<crate::runtime::DepthwiseConv>,
    controllers: Option<crate::runtime::LayerControllers>,
}

/// A 1-D or row-major query tensor decoded like a norm, with its row count
/// checked against the layer geometry.
fn load_query_rows(
    model: &ModelFile,
    name: &str,
    width: usize,
    rows: usize,
) -> Result<LoadedVec, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let dtype = entry.dtype;
    let values = model.read_f32(name)?;
    if width == 0 || values.len() != rows * width {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("{} values, expected {rows} rows of {width}", values.len()),
        });
    }
    Ok(LoadedVec {
        name: name.to_string(),
        dtype,
        values,
    })
}

/// A depthwise convolution: the sliding form stores one `[channels, 1,
/// kernel]` tensor, the full form a `[kernel, channels]` static table plus a
/// per-token projection.
struct DepthwiseConvNames<'a> {
    static_weight: Option<&'a mantle_model::NameFn>,
    dynamic_static: Option<&'a mantle_model::NameFn>,
    dynamic_proj: Option<&'a mantle_model::NameFn>,
}

struct DepthwiseConvGeometry {
    index: usize,
    full: bool,
    channels: usize,
    heads: usize,
    head_dim: usize,
    hidden: usize,
    kernel: usize,
}

fn load_depthwise_conv(
    model: &ModelFile,
    names: DepthwiseConvNames<'_>,
    geometry: DepthwiseConvGeometry,
    opts: &LoadOptions,
) -> Result<crate::runtime::DepthwiseConv, LoadError> {
    let DepthwiseConvGeometry {
        index,
        full,
        channels,
        heads,
        head_dim,
        hidden,
        kernel,
    } = geometry;
    if !full {
        let name = names.static_weight.ok_or_else(|| {
            LoadError::Unsupported(format!(
                "layer {index}: sliding depthwise convolution name is not defined"
            ))
        })?(index as i64);
        let conv = load_conv_kernel(model, &name)?;
        if conv.rows != channels || conv.cols != kernel {
            return Err(LoadError::Shape {
                name,
                message: format!(
                    "depthwise convolution is [{} channels, {} taps], expected [{channels}, {kernel}]",
                    conv.rows, conv.cols
                ),
            });
        }
        return Ok(crate::runtime::DepthwiseConv::Static(conv));
    }
    let static_name = names.dynamic_static.ok_or_else(|| {
        LoadError::Unsupported(format!(
            "layer {index}: dynamic depthwise static table name is not defined"
        ))
    })?(index as i64);
    let proj_name = names.dynamic_proj.ok_or_else(|| {
        LoadError::Unsupported(format!(
            "layer {index}: dynamic depthwise projection name is not defined"
        ))
    })?(index as i64);
    let static_w = model.read_f32(&static_name)?;
    if static_w.len() != kernel * channels {
        return Err(LoadError::Shape {
            name: static_name,
            message: format!(
                "{} values, expected {kernel} taps over {channels} channels",
                static_w.len()
            ),
        });
    }
    let weight_proj = load_mat(model, &proj_name, true, opts)?;
    if weight_proj.rows() != heads * kernel || weight_proj.cols() != hidden {
        return Err(LoadError::Shape {
            name: proj_name,
            message: format!(
                "projection is [{},{}], expected [{} , {hidden}]",
                weight_proj.rows(),
                weight_proj.cols(),
                heads * kernel
            ),
        });
    }
    Ok(crate::runtime::DepthwiseConv::Dynamic(
        crate::runtime::DynamicConv {
            static_w,
            weight_proj,
            heads,
            head_dim,
            kernel,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_block_attention_fields(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &ArchNames,
    index: usize,
    lc: &LayerLoadConfig,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<BlockAttentionFields, LoadError> {
    let Some(ink) = &names.inkling else {
        return Ok(BlockAttentionFields::default());
    };
    let Some(attn_query) = &ink.block_residual_attn else {
        return Ok(BlockAttentionFields::default());
    };
    let i = index as i64;
    let full = lc.attn_type == "full_attention";
    let kernel = to_usize(cfg.conv_kernel_size, "conv_kernel_size")?;
    let kv_dim = lc
        .head_kv
        .checked_mul(lc.head_dim)
        .ok_or_else(|| LoadError::Shape {
            name: format!("layer {index}"),
            message: "kv width overflows".to_string(),
        })?;

    // Layer 0 has no attention query: its attention input is the step input.
    let (attn, attn_rows) = if index == 0 {
        (None, 0)
    } else {
        let attn_name = attn_query(i - 1);
        let rows = if full { 3 } else { 1 };
        (
            Some(load_query_rows(model, &attn_name, hidden, rows)?),
            rows,
        )
    };
    let ffn_name = require_name(&ink.block_residual_ffn, i, "block residual ffn query")?;
    let ffn = load_query_rows(model, &ffn_name, hidden, 1)?;
    let block_residual = Some(crate::runtime::BlockResidualQueries {
        attn,
        attn_rows,
        ffn,
    });

    let rel_w_name = require_name(&ink.rel_bias_w, i, "relative bias w")?;
    let rel_clip_name = require_name(&ink.rel_bias_clip, i, "relative bias clip")?;
    let rel_proj_name = require_name(&ink.rel_bias_proj, i, "relative bias projection")?;
    let d_rel = to_usize(cfg.d_rel, "d_rel")?;
    if lc.rel_bias_extent == 0 {
        return Err(LoadError::Shape {
            name: rel_proj_name,
            message: "relative-bias extent is zero".to_string(),
        });
    }
    let relative_bias = crate::runtime::RelativeBias {
        w: load_mat(model, &rel_w_name, true, opts)?,
        clip_scale: load_query_rows(model, &rel_clip_name, d_rel, lc.head_count)?,
        proj: load_query_rows(model, &rel_proj_name, lc.rel_bias_extent, d_rel)?,
        extent: lc.rel_bias_extent,
    };

    let sink_name = require_name(&ink.attn_sink, i, "attention sink")?;
    let attn_sink = load_mat(model, &sink_name, true, opts)?;
    let q_clip_name = require_name(&ink.q_l2_clip, i, "query clip scale")?;
    let q_l2_clip = load_query_rows(model, &q_clip_name, lc.head_dim, lc.head_count)?;

    let (key_input_norm, value_input_norm) = if full {
        let key_name = require_name(&ink.key_input_norm, i, "key input norm")?;
        let value_name = require_name(&ink.value_input_norm, i, "value input norm")?;
        (
            Some(load_vec(model, &key_name)?),
            Some(load_vec(model, &value_name)?),
        )
    } else {
        (None, None)
    };

    let key_conv = load_depthwise_conv(
        model,
        DepthwiseConvNames {
            static_weight: ink.key_conv.as_ref(),
            dynamic_static: ink.key_conv_static.as_ref(),
            dynamic_proj: ink.key_conv_proj.as_ref(),
        },
        DepthwiseConvGeometry {
            index,
            full,
            channels: kv_dim,
            heads: lc.head_kv,
            head_dim: lc.head_dim,
            hidden,
            kernel,
        },
        opts,
    )?;
    let value_conv = load_depthwise_conv(
        model,
        DepthwiseConvNames {
            static_weight: ink.value_conv.as_ref(),
            dynamic_static: ink.value_conv_static.as_ref(),
            dynamic_proj: ink.value_conv_proj.as_ref(),
        },
        DepthwiseConvGeometry {
            index,
            full,
            channels: kv_dim,
            heads: lc.head_kv,
            head_dim: lc.head_dim,
            hidden,
            kernel,
        },
        opts,
    )?;
    let post_attn_name = require_name(&ink.post_attn_conv, i, "post-attention convolution")?;
    let post_attn = load_conv_kernel(model, &post_attn_name)?;
    if post_attn.rows != hidden || post_attn.cols != kernel {
        return Err(LoadError::Shape {
            name: post_attn_name,
            message: format!(
                "post-attention convolution is [{} channels, {} taps], expected [{hidden}, {kernel}]",
                post_attn.rows, post_attn.cols
            ),
        });
    }
    let post_ffn_name = require_name(&ink.post_ffn_conv, i, "post-FFN convolution")?;
    let post_ffn = load_conv_kernel(model, &post_ffn_name)?;
    if post_ffn.rows != hidden || post_ffn.cols != kernel {
        return Err(LoadError::Shape {
            name: post_ffn_name,
            message: format!(
                "post-FFN convolution is [{} channels, {} taps], expected [{hidden}, {kernel}]",
                post_ffn.rows, post_ffn.cols
            ),
        });
    }

    let controllers = if cfg.is_loop_layer(index) {
        let (Some(down_fn), Some(forget_fn), Some(gain_fn)) = (
            &ink.controller_down,
            &ink.controller_forget,
            &ink.controller_gain,
        ) else {
            return Err(LoadError::Unsupported(format!(
                "layer {index}: controller tensor names are not defined"
            )));
        };
        let rank = to_usize(cfg.loop_gate_rank, "loop_gate_rank")?;
        let load_gate = |gate: &str| -> Result<crate::runtime::MessageGate, LoadError> {
            let down_name = down_fn(i, gate);
            let forget_name = forget_fn(i, gate);
            let gain_name = gain_fn(i, gate);
            let down = load_mat(model, &down_name, true, opts)?;
            if down.rows() != rank || down.cols() != 2 * hidden {
                return Err(LoadError::Shape {
                    name: down_name,
                    message: format!(
                        "[{},{}] incompatible with [{rank},{}]",
                        down.rows(),
                        down.cols(),
                        2 * hidden
                    ),
                });
            }
            let forget = load_mat(model, &forget_name, true, opts)?;
            let gain = load_mat(model, &gain_name, true, opts)?;
            for (name, weight) in [(&forget_name, &forget), (&gain_name, &gain)] {
                if weight.rows() != hidden || weight.cols() != rank {
                    return Err(LoadError::Shape {
                        name: name.clone(),
                        message: format!(
                            "[{},{}] incompatible with [{hidden},{rank}]",
                            weight.rows(),
                            weight.cols()
                        ),
                    });
                }
            }
            Ok(crate::runtime::MessageGate { down, forget, gain })
        };
        Some(crate::runtime::LayerControllers {
            attn: load_gate("attn")?,
            key: load_gate("k")?,
            value: load_gate("v")?,
            mlp: load_gate("mlp")?,
        })
    } else {
        None
    };

    Ok(BlockAttentionFields {
        block_residual,
        controllers,
        relative_bias: Some(relative_bias),
        attn_sink: Some(attn_sink),
        q_l2_clip: Some(q_l2_clip),
        key_input_norm,
        value_input_norm,
        key_conv: Some(key_conv),
        value_conv: Some(value_conv),
        post_attn_conv: Some(crate::runtime::DepthwiseConv::Static(post_attn)),
        post_ffn_conv: Some(crate::runtime::DepthwiseConv::Static(post_ffn)),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    index: usize,
    lc: &LayerLoadConfig,
    max_context: usize,
    num_dense_layers: usize,
    opts: &LoadOptions,
) -> Result<Layer, LoadError> {
    let names = &spec.names;
    if spec.single_sublayer {
        return load_single_sublayer(model, cfg, spec, index, lc, max_context, opts);
    }
    if let Some(m5_names) = &names.mistral5 {
        return load_mistral5_layer(model, cfg, spec, m5_names, index, lc, max_context, opts);
    }
    let i = index as i64;
    let is_moe_layer =
        names.moe_router.is_some() && cfg.num_experts > 0 && index >= num_dense_layers;
    let residual = match &names.streams {
        Some(streams) => Residual::Streams {
            attn: Box::new(load_stream_mixer(model, cfg, &streams.attn, i, opts)?),
            ffn: Box::new(load_stream_mixer(model, cfg, &streams.ffn, i, opts)?),
        },
        None => {
            // A full layer's pre-attention input norm is the query input norm; it
            // plays the same role as the single sliding-layer `attn_norm`.
            let attn_candidates = if lc.attn_type == "full_attention"
                && let Some(q_input_norm) = names
                    .inkling
                    .as_ref()
                    .and_then(|ink| ink.q_input_norm.as_ref())
            {
                vec![q_input_norm(i)]
            } else {
                norm_candidates(
                    names.attn_norm.as_ref(),
                    names.attn_norm_candidates.as_ref(),
                    i,
                )
            };
            let attn_norm = require_vec_candidates(
                model,
                &attn_candidates,
                &format!("layer {index} attention norm"),
            )?;
            let ffn_candidates = norm_candidates(
                names.ffn_norm.as_ref(),
                names.ffn_norm_candidates.as_ref(),
                i,
            );
            let ffn_norm =
                require_vec_candidates(model, &ffn_candidates, &format!("layer {index} ffn norm"))?;
            Residual::Single {
                attn_norm,
                ffn_norm,
            }
        }
    };
    let post_attn_norm = match &names.post_attn_norm_candidates {
        Some(candidates) => Some(require_vec_candidates(
            model,
            &candidates(i),
            &format!("layer {index} post-attention norm"),
        )?),
        None => None,
    };
    let post_ffn_norm = match &names.post_ffn_norm_candidates {
        Some(candidates) => Some(require_vec_candidates(
            model,
            &candidates(i),
            &format!("layer {index} post-ffn norm"),
        )?),
        None => None,
    };

    let head_dim = lc.head_dim;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let mut moe = if is_moe_layer {
        Some(load_moe_layer(model, cfg, spec, index, opts)?)
    } else {
        None
    };
    let shared_fused = names.ffn_gate_up.is_some() && names.moe_router.is_some();
    let replaces_ffn = is_moe_layer && !shared_fused;
    let dense_ffn = if replaces_ffn && !has_dense_ffn(model, names, i) {
        // A routed layer replaces the dense FFN, so the checkpoint omits it.
        (None, None, None)
    } else if names.ffn_gate_up.is_some() || names.ffn_gate.is_some() {
        let (gate, up, down) = if let Some(name_fn) = &names.ffn_gate_up {
            let fused = load_mat(model, &name_fn(i), true, opts)?;
            let (rows, cols) = fused.mat().rows_cols();
            if !rows.is_multiple_of(2) || cols == 0 {
                return Err(LoadError::Shape {
                    name: name_fn(i),
                    message: format!("fused gate+up is [{rows},{cols}], want even rows"),
                });
            }
            let (gate, up) = split_fused_gate_up(fused)?;
            let down = load_mat(
                model,
                &require_name(&names.ffn_down, i, "ffn_down")?,
                true,
                opts,
            )?;
            (gate, up, down)
        } else {
            let gate = load_mat(
                model,
                &require_name(&names.ffn_gate, i, "ffn_gate")?,
                true,
                opts,
            )?;
            let down = load_mat(
                model,
                &require_name(&names.ffn_down, i, "ffn_down")?,
                true,
                opts,
            )?;
            let up = load_mat(
                model,
                &require_name(&names.ffn_up, i, "ffn_up")?,
                true,
                opts,
            )?;
            (gate, up, down)
        };
        if shared_fused {
            let width = to_usize(shared_expert_width(cfg)?, "shared expert width")?;
            expect_shaped(&gate, width, hidden, gate.name())?;
            expect_shaped(&up, width, hidden, up.name())?;
            expect_shaped(&down, hidden, width, down.name())?;
        }
        // The fused shared MLP runs even when the layer has routed experts.
        if shared_fused && let Some(block) = &mut moe {
            block.shared = Some(MoEShared {
                intermediate: gate.rows(),
                gate,
                up,
                down,
                output_gate: None,
            });
            (None, None, None)
        } else {
            (Some(gate), Some(up), Some(down))
        }
    } else {
        (None, None, None)
    };
    let (ffn_gate, ffn_up, ffn_down) = dense_ffn;

    if lc.head_kv == 0 {
        if names.delta_qkv_proj.is_some() || lc.attn_type == "mamba" {
            let mut layer = blank_layer(
                index,
                cfg,
                lc,
                head_dim,
                residual,
                post_attn_norm,
                post_ffn_norm,
                AttnCache::new(opts.cache_type, 0, 0),
            );
            layer.is_recurrent = true;
            layer.head_kv = 0;
            layer.no_rope =
                cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0;
            if lc.attn_type == "mamba" {
                layer.mamba = load_mamba_layer(model, cfg, names, index, opts)?;
                if layer.mamba.is_none() {
                    return Err(invalid("mamba", "missing mixer tensor names"));
                }
            } else {
                let mut delta = load_delta_net_layer(model, cfg, names, index, opts)?;
                delta.output_gate = delta_output_gate(cfg)?;
                layer.delta_net = Some(delta);
            }
            layer.moe = moe;
            layer.ffn_up = ffn_up;
            layer.ffn_gate = ffn_gate;
            layer.ffn_down = ffn_down;
            return Ok(layer);
        }
        // Recurrent short-conv layer (LFM2/LFM3 `conv` layer type).
        let (kernel_name, in_name, out_name) = match (
            &names.short_conv_kernel,
            &names.short_conv_in_proj,
            &names.short_conv_out_proj,
        ) {
            (Some(kernel), Some(in_proj), Some(out_proj)) => (kernel(i), in_proj(i), out_proj(i)),
            _ => {
                return Err(LoadError::Unsupported(format!(
                    "layer {index}: recurrent layer is not supported for arch {}",
                    spec.name
                )));
            }
        };
        let kernel = load_conv_kernel(model, &kernel_name)?;
        if kernel.rows != hidden {
            return Err(LoadError::Shape {
                name: kernel_name.clone(),
                message: format!(
                    "shortconv kernel has {} channels, hidden is {hidden}",
                    kernel.rows
                ),
            });
        }
        if kernel.cols == 0 {
            return Err(LoadError::Shape {
                name: kernel_name.clone(),
                message: "shortconv kernel length is zero".to_string(),
            });
        }
        let in_proj = load_mat(model, &in_name, true, opts)?;
        let out_proj = load_mat(model, &out_name, true, opts)?;
        let want_in = hidden.checked_mul(3).ok_or_else(|| LoadError::Shape {
            name: in_name.clone(),
            message: "3 * hidden overflow".to_string(),
        })?;
        if in_proj.rows() != want_in || in_proj.cols() != hidden {
            return Err(LoadError::Shape {
                name: in_proj.name().to_string(),
                message: format!(
                    "shortconv in_proj shape [{} {}] incompatible with on-disk [{} {}]",
                    in_proj.rows(),
                    in_proj.cols(),
                    want_in,
                    hidden
                ),
            });
        }
        if out_proj.rows() != hidden || out_proj.cols() != hidden {
            return Err(LoadError::Shape {
                name: out_proj.name().to_string(),
                message: format!(
                    "shortconv out_proj shape [{} {}] incompatible with [{hidden} {hidden}]",
                    out_proj.rows(),
                    out_proj.cols()
                ),
            });
        }
        let state_len = (kernel.cols - 1)
            .checked_mul(hidden)
            .ok_or_else(|| LoadError::Shape {
                name: kernel_name,
                message: "shortconv state size overflow".to_string(),
            })?;
        let mut layer = blank_layer(
            index,
            cfg,
            lc,
            head_dim,
            residual,
            post_attn_norm,
            post_ffn_norm,
            AttnCache::new(opts.cache_type, 0, 0),
        );
        layer.is_recurrent = true;
        layer.head_kv = 0;
        layer.no_rope = cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0;
        layer.short_conv = Some(ShortConvLayer {
            kernel,
            in_proj,
            out_proj,
            state: vec![0.0; state_len],
        });
        layer.moe = moe;
        layer.ffn_up = ffn_up;
        layer.ffn_gate = ffn_gate;
        layer.ffn_down = ffn_down;
        return Ok(layer);
    }

    let q_dim = to_usize(cfg.num_attention_heads, "num_attention_heads")? * head_dim;
    let head_count = to_usize(cfg.num_attention_heads, "num_attention_heads")?;

    let (attn_q_norm, attn_k_norm) = if spec.scaleless_qk_norm {
        let qk_scale = if cfg.qk_scale_factor > 0.0 {
            cfg.qk_scale_factor as f32
        } else {
            1.0
        };
        (
            Some(LoadedVec {
                name: format!("layer {index} q_norm (scaleless)"),
                dtype: DType::F32,
                values: vec![qk_scale; head_dim],
            }),
            Some(LoadedVec {
                name: format!("layer {index} k_norm (scaleless)"),
                dtype: DType::F32,
                values: vec![1.0; head_dim],
            }),
        )
    } else if spec.has_qk_norm {
        let q_candidates = names
            .q_norm_candidates
            .as_ref()
            .map(|candidates| candidates(i))
            .unwrap_or_default();
        let q_norm =
            require_vec_candidates(model, &q_candidates, &format!("layer {index} q norm"))?;
        let k_candidates = names
            .k_norm_candidates
            .as_ref()
            .map(|candidates| candidates(i))
            .unwrap_or_default();
        let k_norm =
            require_vec_candidates(model, &k_candidates, &format!("layer {index} k norm"))?;
        if q_norm.len() != head_dim {
            return Err(LoadError::Shape {
                name: q_norm.name.clone(),
                message: format!(
                    "q norm len {} incompatible with head_dim={head_dim}",
                    q_norm.len()
                ),
            });
        }
        if k_norm.len() != head_dim {
            return Err(LoadError::Shape {
                name: k_norm.name.clone(),
                message: format!(
                    "k norm len {} incompatible with head_dim={head_dim}",
                    k_norm.len()
                ),
            });
        }
        (Some(q_norm), Some(k_norm))
    } else {
        (None, None)
    };

    let q_name = require_name(&names.wq, i, "q_proj")?;
    let (wq, mut attn_gate) =
        load_attention_q_and_gate(model, cfg, &q_name, q_dim, hidden, head_dim, opts)?;
    let wk = load_mat(model, &require_name(&names.wk, i, "k_proj")?, true, opts)?;
    let is_zaya = names.zaya.is_some();
    let wv = if is_zaya {
        None
    } else {
        load_v_projection(model, lc.value_from_key, names, i, opts)?
    };
    let wo = load_mat(model, &require_name(&names.wo, i, "o_proj")?, true, opts)?;

    let wq_bias = load_optional_vec(model, names.wq_bias.as_ref(), i);
    let wk_bias = load_optional_vec(model, names.wk_bias.as_ref(), i);
    let wv_bias = load_optional_vec(model, names.wv_bias.as_ref(), i);

    if wq.cols() != hidden {
        return Err(LoadError::Shape {
            name: wq.name().to_string(),
            message: format!(
                "q_proj col dim {} incompatible with hidden={hidden}",
                wq.cols()
            ),
        });
    }
    let mut fused_q_gate = false;
    if wq.rows() == 2 * q_dim && attn_gate.is_none() {
        // Fused Q/gate tensor that could not be split at load time, for example
        // a quantized payload. The runtime projects through all rows.
        fused_q_gate = true;
    } else if wq.rows() != q_dim {
        return Err(LoadError::Shape {
            name: wq.name().to_string(),
            message: format!(
                "q_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} heads={head_count}",
                wq.rows(),
                wq.cols()
            ),
        });
    }
    let want_kv = lc.head_kv * head_dim;
    if wk.cols() != hidden || wk.rows() != want_kv {
        return Err(LoadError::Shape {
            name: wk.name().to_string(),
            message: format!(
                "k_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                wk.rows(),
                wk.cols(),
                lc.head_kv
            ),
        });
    }
    if is_zaya {
        // ZAYA replaces v_proj with CCA's v_proj_current and v_proj_delayed.
    } else if lc.value_from_key {
        if let Some(wv) = &wv
            && (wv.cols() != hidden || wv.rows() != want_kv)
        {
            return Err(LoadError::Shape {
                name: wv.name().to_string(),
                message: format!(
                    "v_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                    wv.rows(),
                    wv.cols(),
                    lc.head_kv
                ),
            });
        }
    } else if wv
        .as_ref()
        .is_none_or(|wv| wv.cols() != hidden || wv.rows() != want_kv)
    {
        return Err(LoadError::Shape {
            name: "v_proj".to_string(),
            message: format!(
                "shape incompatible with hidden={hidden} head_dim={head_dim} kv_heads={}",
                lc.head_kv
            ),
        });
    }
    if wo.rows() != hidden || wo.cols() != q_dim {
        return Err(LoadError::Shape {
            name: wo.name().to_string(),
            message: format!(
                "o_proj shape [{} {}] incompatible with hidden={hidden} head_dim={head_dim} heads={head_count}",
                wo.rows(),
                wo.cols()
            ),
        });
    }
    if attn_gate.is_none()
        && let Some(name_fn) = &names.attn_gate
    {
        attn_gate = Some(load_mat(model, &name_fn(i), true, opts)?);
    }
    if let Some(gate) = &attn_gate
        && ((gate.rows() != q_dim && gate.rows() != head_count) || gate.cols() != hidden)
    {
        return Err(LoadError::Shape {
            name: gate.name().to_string(),
            message: format!(
                "attn gate shape [{} {}] incompatible with hidden={hidden} qdim={q_dim} heads={head_count}",
                gate.rows(),
                gate.cols()
            ),
        });
    }
    let mamba = if spec.use_layer_types {
        None
    } else {
        load_mamba_layer(model, cfg, names, index, opts)?
    };

    let mut round_activations_bf16 = false;
    let mut layer_scale = 1.0f32;
    let mut layer_scalar = None;
    let mut per_layer_input = None;
    let parallel_moe = None;
    if is_gemma3n_or_gemma4(&spec.name) {
        round_activations_bf16 = true;
        if let Some(name_fn) = &names.layer_scalar {
            let scalar = load_vec(model, &name_fn(i))?;
            expect_len(&scalar, 1, &scalar.name)?;
            layer_scale = scalar.values[0];
            layer_scalar = Some(scalar);
        }
        if cfg.hidden_size_per_layer_input > 0 {
            let input_gate_name =
                require_name(&names.per_layer_input_gate, i, "per_layer_input_gate")?;
            let projection_name =
                require_name(&names.per_layer_input_proj, i, "per_layer_input_projection")?;
            let norm_name = require_name(
                &names.post_per_layer_input_norm,
                i,
                "post_per_layer_input_norm",
            )?;
            let input_gate = load_mat(model, &input_gate_name, false, opts)?;
            let projection = load_mat(model, &projection_name, false, opts)?;
            let post_norm = load_vec(model, &norm_name)?;
            let hidden_per_layer = to_usize(
                cfg.hidden_size_per_layer_input,
                "hidden_size_per_layer_input",
            )?;
            expect_shaped(&input_gate, hidden_per_layer, hidden, input_gate.name())?;
            expect_shaped(&projection, hidden, hidden_per_layer, projection.name())?;
            expect_len(&post_norm, hidden, &post_norm.name)?;
            per_layer_input = Some(PerLayerInputLayer {
                input_gate,
                projection,
                post_norm,
            });
        }
        if cfg.enable_moe_block {
            return Err(LoadError::Unsupported(format!(
                "layer {index}: gemma4 MoE block is not used by the text models in this unit"
            )));
        }
    }

    let block_attention = names
        .inkling
        .as_ref()
        .is_some_and(|ink| ink.block_residual_attn.is_some());
    let block_fields = load_block_attention_fields(model, cfg, names, index, lc, hidden, opts)?;
    let (cca, post_attn_residual_scale, post_mlp_residual_scale, zaya_moe) =
        if let Some(zaya) = &names.zaya {
            let cca = load_zaya_cca_layer(model, cfg, zaya, index, lc, hidden, opts)?;
            let post_attn_res = load_zaya_residual_scaling(
                model,
                &require_name(&zaya.post_attn_hidden_scale, i, "post_attn_hidden_scale")?,
                &require_name(&zaya.post_attn_hidden_bias, i, "post_attn_hidden_bias")?,
                &require_name(
                    &zaya.post_attn_residual_scale,
                    i,
                    "post_attn_residual_scale",
                )?,
                &require_name(&zaya.post_attn_residual_bias, i, "post_attn_residual_bias")?,
                hidden,
            )?;
            let post_mlp_res = load_zaya_residual_scaling(
                model,
                &require_name(&zaya.post_mlp_hidden_scale, i, "post_mlp_hidden_scale")?,
                &require_name(&zaya.post_mlp_hidden_bias, i, "post_mlp_hidden_bias")?,
                &require_name(&zaya.post_mlp_residual_scale, i, "post_mlp_residual_scale")?,
                &require_name(&zaya.post_mlp_residual_bias, i, "post_mlp_residual_bias")?,
                hidden,
            )?;
            let zmoe = load_zaya_moe_layer(model, cfg, names, zaya, index, hidden, opts)?;
            (
                Some(Box::new(cca)),
                Some(post_attn_res),
                Some(post_mlp_res),
                Some(Box::new(zmoe)),
            )
        } else {
            (None, None, None, None)
        };
    if ffn_up.is_none() && moe.is_none() && zaya_moe.is_none() {
        return Err(LoadError::Shape {
            name: format!("layer {index}"),
            message: "has neither a dense FFN nor a routed block".to_string(),
        });
    }
    let kv_stride = lc.head_kv * head_dim;
    let mut cache_len = max_context;
    if lc.attn_type == "sliding_attention" && lc.attn_window > 0 && !lc.store_full_kv {
        cache_len = cache_len.min(lc.attn_window);
    }
    // A block-attention architecture's per-visit caches belong to its
    // execution plan, so the layer's own cache stays empty.
    let attn_cache = if block_attention {
        AttnCache::new(opts.cache_type, 0, 0)
    } else {
        AttnCache::new(opts.cache_type, kv_stride, cache_len)
    };

    let mut layer = blank_layer(
        index,
        cfg,
        lc,
        head_dim,
        residual,
        post_attn_norm,
        post_ffn_norm,
        attn_cache,
    );
    layer.head_kv = lc.head_kv;
    layer.attn_scale = lc.attn_scale;
    layer.no_rope = spec.no_rope
        || (cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0)
        || cfg.layer_rope_theta.get(index).is_some_and(|&t| t == 0.0);
    layer.fused_q_gate = fused_q_gate;
    layer.value_from_key = lc.value_from_key;
    layer.apply_v_norm = lc.apply_v_norm;
    layer.shared_kv_source = lc.shared_kv_source;
    layer.store_full_kv = lc.store_full_kv;
    layer.rope_inv_freq = lc.rope_inv_freq.clone();
    layer.rope_attn_scale = lc.rope_attn_scale;
    layer.llama4_query_scale = lc.llama4_query_scale;
    layer.layer_scale = layer_scale;
    layer.layer_scalar = layer_scalar;
    layer.round_activations_bf16 = round_activations_bf16;
    layer.per_layer_input = per_layer_input;
    layer.parallel_moe = parallel_moe;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.wq = Some(wq);
    layer.wk = Some(wk);
    layer.wv = wv;
    layer.wo = Some(wo);
    layer.wq_bias = wq_bias;
    layer.wk_bias = wk_bias;
    layer.wv_bias = wv_bias;
    layer.attn_gate = attn_gate;
    layer.block_residual = block_fields.block_residual;
    layer.relative_bias = block_fields.relative_bias;
    layer.attn_sink = block_fields.attn_sink;
    layer.q_l2_clip = block_fields.q_l2_clip;
    layer.key_input_norm = block_fields.key_input_norm;
    layer.value_input_norm = block_fields.value_input_norm;
    layer.key_conv = block_fields.key_conv;
    layer.value_conv = block_fields.value_conv;
    layer.post_attn_conv = block_fields.post_attn_conv;
    layer.post_ffn_conv = block_fields.post_ffn_conv;
    layer.controllers = block_fields.controllers;
    layer.mamba = mamba;
    layer.cca = cca;
    layer.post_attn_residual_scale = post_attn_residual_scale;
    layer.post_mlp_residual_scale = post_mlp_residual_scale;
    layer.moe = moe;
    layer.zaya_moe = zaya_moe;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;
    Ok(layer)
}

#[allow(clippy::too_many_arguments)]
fn blank_layer(
    index: usize,
    cfg: &HFConfig,
    lc: &LayerLoadConfig,
    head_dim: usize,
    residual: Residual,
    post_attn_norm: Option<LoadedVec>,
    post_ffn_norm: Option<LoadedVec>,
    attn_cache: AttnCache,
) -> Layer {
    Layer {
        index,
        is_recurrent: false,
        single_sublayer: false,
        head_count: lc.head_count,
        head_kv: 0,
        head_dim,
        kv_head_dim: head_dim,
        attn_type: lc.attn_type.clone(),
        attn_window: lc.attn_window,
        attn_scale: 0.0,
        no_rope: false,
        fused_q_gate: false,
        value_from_key: false,
        apply_v_norm: false,
        shared_kv_source: None,
        store_full_kv: false,
        rope_inv_freq: None,
        rope_attn_scale: 0.0,
        llama4_query_scale: None,
        layer_scale: 1.0,
        layer_scalar: None,
        ffn_activation: cfg.hidden_activation.clone(),
        round_activations_bf16: false,
        per_layer_input: None,
        parallel_moe: None,
        residual,
        post_attn_norm,
        post_ffn_norm,
        attn_q_norm: None,
        attn_k_norm: None,
        wq: None,
        wk: None,
        wv: None,
        wo: None,
        wq_bias: None,
        wk_bias: None,
        wv_bias: None,
        attn_gate: None,
        block_residual: None,
        relative_bias: None,
        attn_sink: None,
        q_l2_clip: None,
        key_input_norm: None,
        value_input_norm: None,
        key_conv: None,
        value_conv: None,
        post_attn_conv: None,
        post_ffn_conv: None,
        controllers: None,
        short_conv: None,
        delta_net: None,
        gdp: None,
        loop_conditioning: None,
        ngram_embed: None,
        qsa_indexer: None,
        mamba: None,
        cca: None,
        post_attn_residual_scale: None,
        post_mlp_residual_scale: None,
        moe: None,
        zaya_moe: None,
        mistral5: None,
        ffn_up: None,
        ffn_gate: None,
        ffn_down: None,
        attn_cache,
    }
}

/// Read a rank-3 `[channels, 1, kernel_len]` tensor and decode it to f32,
/// whatever the on-disk dtype. The in-channel dimension must be 1 (a depthwise
/// convolution).
pub(crate) fn load_conv_kernel(model: &ModelFile, name: &str) -> Result<ConvKernel, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    if entry.shape.len() != 3 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("expected a 3D tensor, got shape {:?}", entry.shape),
        });
    }
    let (channels, in_channels, kernel_len) = (entry.shape[0], entry.shape[1], entry.shape[2]);
    if in_channels != 1 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("expected in=1, got {in_channels}"),
        });
    }
    if channels == 0 || kernel_len == 0 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("invalid shape {:?}", entry.shape),
        });
    }
    let count = channels
        .checked_mul(kernel_len)
        .ok_or_else(|| LoadError::Shape {
            name: name.to_string(),
            message: "kernel size overflow".to_string(),
        })?;
    let data = model.read_f32(name).map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    if data.len() != count {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("{} values, expected {count}", data.len()),
        });
    }
    Ok(ConvKernel {
        name: name.to_string(),
        dtype: entry.dtype,
        rows: channels,
        cols: kernel_len,
        data,
    })
}

fn load_zaya_residual_scaling(
    model: &ModelFile,
    hidden_scale_name: &str,
    hidden_bias_name: &str,
    residual_scale_name: &str,
    residual_bias_name: &str,
    hidden: usize,
) -> Result<ResidualScaling, LoadError> {
    let h_scale = load_vec(model, hidden_scale_name)?;
    let h_bias = load_vec(model, hidden_bias_name)?;
    let r_scale = load_vec(model, residual_scale_name)?;
    let r_bias = load_vec(model, residual_bias_name)?;
    expect_len(&h_scale, hidden, &h_scale.name)?;
    expect_len(&h_bias, hidden, &h_bias.name)?;
    expect_len(&r_scale, hidden, &r_scale.name)?;
    expect_len(&r_bias, hidden, &r_bias.name)?;
    Ok(ResidualScaling {
        hidden: AffineScaleBias {
            scale: h_scale,
            bias: h_bias,
        },
        residual: AffineScaleBias {
            scale: r_scale,
            bias: r_bias,
        },
    })
}

fn load_zaya_cca_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    zaya: &ZayaNames,
    layer: usize,
    lc: &LayerLoadConfig,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<CcaLayer, LoadError> {
    if cfg.attention_bias {
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: zaya attention_bias=true is not implemented"
        )));
    }
    let i = layer as i64;
    let cca_time0 = to_usize(cfg.cca_time0, "cca_time0")?;
    let cca_time1 = to_usize(cfg.cca_time1, "cca_time1")?;
    if cca_time0 == 0 || cca_time1 == 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!(
                "layer {layer}: cca_time0 ({cca_time0}) and cca_time1 ({cca_time1}) must be positive"
            ),
        });
    }
    let head_dim = lc.head_dim;
    let num_heads = lc.head_count + lc.head_kv;
    let qk_dim = num_heads * head_dim;
    let kv_dim = lc.head_kv * head_dim;
    if !kv_dim.is_multiple_of(2) || kv_dim == 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: kv_dim {kv_dim} must be positive and even for CCA"),
        });
    }
    let delayed_v_dim = kv_dim / 2;

    let v_cur_name = require_name(&zaya.v_proj_current, i, "v_proj_current")?;
    let v_del_name = require_name(&zaya.v_proj_delayed, i, "v_proj_delayed")?;
    let v_proj_current = load_mat(model, &v_cur_name, true, opts)?;
    let v_proj_delayed = load_mat(model, &v_del_name, true, opts)?;
    expect_shaped(&v_proj_current, delayed_v_dim, hidden, &v_cur_name)?;
    expect_shaped(&v_proj_delayed, delayed_v_dim, hidden, &v_del_name)?;

    let dw_w_name = require_name(
        &zaya.conv_qk_depthwise_weight,
        i,
        "conv_qk_depthwise.weight",
    )?;
    let dw_b_name = require_name(&zaya.conv_qk_depthwise_bias, i, "conv_qk_depthwise.bias")?;
    let dw_kernel = load_conv_kernel(model, &dw_w_name)?;
    if dw_kernel.rows != qk_dim || dw_kernel.cols != cca_time0 {
        return Err(LoadError::Shape {
            name: dw_w_name,
            message: format!(
                "depthwise conv shape [{}, 1, {}] incompatible with [{qk_dim}, 1, {cca_time0}]",
                dw_kernel.rows, dw_kernel.cols
            ),
        });
    }
    let conv_qk_depthwise_bias = load_vec(model, &dw_b_name)?;
    expect_len(&conv_qk_depthwise_bias, qk_dim, &dw_b_name)?;

    let grp_w_name = require_name(&zaya.conv_qk_grouped_weight, i, "conv_qk_grouped.weight")?;
    let grp_b_name = require_name(&zaya.conv_qk_grouped_bias, i, "conv_qk_grouped.bias")?;
    let grp_entry = model
        .tensor(&grp_w_name)
        .ok_or_else(|| LoadError::MissingTensor {
            name: grp_w_name.clone(),
        })?;
    if grp_entry.shape != [qk_dim, head_dim, cca_time1] {
        return Err(LoadError::Shape {
            name: grp_w_name,
            message: format!(
                "grouped conv shape {:?} incompatible with [{qk_dim}, {head_dim}, {cca_time1}]",
                grp_entry.shape
            ),
        });
    }
    let grp_raw = model.read_f32(&grp_w_name)?;
    let conv_qk_grouped_weight =
        mantle_ops::pack_cca_grouped_weight(&grp_raw, num_heads, head_dim, cca_time1);
    let conv_qk_grouped_bias = load_vec(model, &grp_b_name)?;
    expect_len(&conv_qk_grouped_bias, qk_dim, &grp_b_name)?;

    let temp_name = require_name(&zaya.qk_norm_temp, i, "qk_norm.temp")?;
    let qk_norm_temp = load_vec(model, &temp_name)?;
    expect_len(&qk_norm_temp, lc.head_kv, &temp_name)?;

    let conv_len = (cca_time0 - 1) + (cca_time1 - 1);
    Ok(CcaLayer {
        v_proj_current,
        v_proj_delayed,
        conv_qk_depthwise_weight: dw_kernel.data,
        conv_qk_depthwise_bias,
        conv_qk_grouped_weight,
        conv_qk_grouped_bias,
        qk_norm_temp,
        cca_time0,
        cca_time1,
        qk_dim,
        delayed_v_dim,
        qk_history: vec![0.0; conv_len * qk_dim],
        delayed_v_state: vec![0.0; delayed_v_dim],
    })
}

fn load_zaya_moe_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &ArchNames,
    zaya: &ZayaNames,
    layer: usize,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<ZayaMoeLayer, LoadError> {
    let i = layer as i64;
    if cfg.num_experts <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: num_experts must be positive for ZAYA MoE"),
        });
    }
    if cfg.num_experts_per_tok != 1 {
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: zaya requires num_experts_per_tok=1, got {}",
            cfg.num_experts_per_tok
        )));
    }
    if cfg.moe_intermediate_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: moe_intermediate_size must be positive"),
        });
    }
    let num_experts = to_usize(cfg.num_experts, "num_experts")?;
    let moe_intermediate = to_usize(cfg.moe_intermediate_size, "moe_intermediate_size")?;
    let router_hidden = to_usize(cfg.router_hidden_size, "router_hidden_size")?;
    if router_hidden == 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: router_hidden_size must be positive"),
        });
    }
    let num_classes = num_experts + 1;

    let down_w_name = require_name(&zaya.router_down_weight, i, "router.down_proj.weight")?;
    let down_b_name = require_name(&zaya.router_down_bias, i, "router.down_proj.bias")?;
    let down_proj = load_mat(model, &down_w_name, true, opts)?;
    let down_bias = load_vec(model, &down_b_name)?;
    expect_shaped(&down_proj, router_hidden, hidden, &down_w_name)?;
    expect_len(&down_bias, router_hidden, &down_b_name)?;

    let states_scale = if layer > 0 {
        let scale_name = require_name(&zaya.router_states_scale, i, "router_states_scale")?;
        let scale = load_vec(model, &scale_name)?;
        expect_len(&scale, router_hidden, &scale_name)?;
        Some(scale)
    } else {
        None
    };

    let mlp_norm_name = require_name(&zaya.router_mlp_norm, i, "router_mlp.norm.weight")?;
    let mlp_norm = load_vec(model, &mlp_norm_name)?;
    expect_len(&mlp_norm, router_hidden, &mlp_norm_name)?;

    let fc1_w_name = require_name(&zaya.router_mlp_fc1_weight, i, "router_mlp.fc1.weight")?;
    let fc1_b_name = require_name(&zaya.router_mlp_fc1_bias, i, "router_mlp.fc1.bias")?;
    let fc1 = load_mat(model, &fc1_w_name, true, opts)?;
    let fc1_bias = load_vec(model, &fc1_b_name)?;
    expect_shaped(&fc1, router_hidden, router_hidden, &fc1_w_name)?;
    expect_len(&fc1_bias, router_hidden, &fc1_b_name)?;

    let fc2_w_name = require_name(&zaya.router_mlp_fc2_weight, i, "router_mlp.fc2.weight")?;
    let fc2_b_name = require_name(&zaya.router_mlp_fc2_bias, i, "router_mlp.fc2.bias")?;
    let fc2 = load_mat(model, &fc2_w_name, true, opts)?;
    let fc2_bias = load_vec(model, &fc2_b_name)?;
    expect_shaped(&fc2, router_hidden, router_hidden, &fc2_w_name)?;
    expect_len(&fc2_bias, router_hidden, &fc2_b_name)?;

    let out_w_name = require_name(&zaya.router_mlp_out_proj, i, "router_mlp.out_proj.weight")?;
    let out_proj = load_mat(model, &out_w_name, true, opts)?;
    expect_shaped(&out_proj, num_classes, router_hidden, &out_w_name)?;

    let bias_name = require_name(&zaya.router_balancing_biases, i, "router.balancing_biases")?;
    let balancing_biases = load_vec(model, &bias_name)?;
    expect_len(&balancing_biases, num_classes, &bias_name)?;

    let gate_up_name = require_name(&names.moe_experts_gate_up, i, "moe_experts_gate_up")?;
    let down_name = require_name(&names.moe_experts_down, i, "moe_experts_down")?;
    let gate_up_rows = moe_intermediate
        .checked_mul(2)
        .ok_or_else(|| LoadError::Shape {
            name: gate_up_name.clone(),
            message: "gate/up row count overflow".to_string(),
        })?;
    let gate_up = load_stacked_mat(model, &gate_up_name, [num_experts, gate_up_rows, hidden])?;
    let down = load_stacked_mat(model, &down_name, [num_experts, hidden, moe_intermediate])?;

    Ok(ZayaMoeLayer {
        router: EdaRouter {
            down_proj,
            down_bias,
            states_scale,
            mlp_norm,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            out_proj,
            balancing_biases,
            router_hidden,
        },
        experts: StackedExperts {
            gate_up_name,
            down_name,
            gate_up,
            down,
            experts: num_experts,
            intermediate: moe_intermediate,
            rows: StackedRows::Halves,
        },
    })
}

fn norm_candidates(
    single: Option<&mantle_model::NameFn>,
    list: Option<&mantle_model::NameListFn>,
    layer: i64,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(name_fn) = single {
        out.push(name_fn(layer));
    }
    if let Some(candidates) = list {
        out.extend(candidates(layer));
    }
    out
}

fn require_name(
    name_fn: &Option<mantle_model::NameFn>,
    layer: i64,
    field: &str,
) -> Result<String, LoadError> {
    name_fn
        .as_ref()
        .map(|f| f(layer))
        .ok_or_else(|| LoadError::Unsupported(format!("{field} has no name for this architecture")))
}

fn require_vec_candidates(
    model: &ModelFile,
    candidates: &[String],
    what: &str,
) -> Result<LoadedVec, LoadError> {
    load_vec_candidates(model, candidates)?.ok_or_else(|| LoadError::MissingCandidates {
        what: what.to_string(),
        candidates: candidates.to_vec(),
    })
}

fn load_optional_vec(
    model: &ModelFile,
    name_fn: Option<&mantle_model::NameFn>,
    layer: i64,
) -> Option<LoadedVec> {
    let name = name_fn.map(|f| f(layer))?;
    // Discard errors here: a bias tensor that does not exist, or does not
    // decode, simply leaves the bias empty.
    load_vec(model, &name).ok()
}

fn load_v_projection(
    model: &ModelFile,
    value_from_key: bool,
    names: &ArchNames,
    layer: i64,
    opts: &LoadOptions,
) -> Result<Option<Weight>, LoadError> {
    if !value_from_key || names.wv.is_none() {
        let name = require_name(&names.wv, layer, "v_proj")?;
        return load_mat(model, &name, true, opts).map(Some);
    }
    let name = require_name(&names.wv, layer, "v_proj")?;
    if model.tensor(&name).is_none() {
        return Ok(None);
    }
    match load_mat(model, &name, true, opts) {
        Ok(weight) => Ok(Some(weight)),
        Err(LoadError::MissingTensor { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

fn load_attention_q_and_gate(
    model: &ModelFile,
    cfg: &HFConfig,
    q_name: &str,
    q_dim: usize,
    hidden: usize,
    head_dim: usize,
    opts: &LoadOptions,
) -> Result<(Weight, Option<Weight>), LoadError> {
    // Only dense payloads can be row-split here; quantized payloads cannot be
    // row-split, so they fall through to the full fused matrix, which the
    // runtime splits after projection.
    if cfg.attn_output_gate
        && let Some(entry) = model.tensor(q_name)
        && entry.shape.len() == 2
        && entry.shape[0] == 2 * q_dim
        && entry.shape[1] == hidden
        && !entry.dtype.requires_aligned64()
    {
        // The fused tensor interleaves rows per head as
        // [q_0 | gate_0 | q_1 | gate_1 ...]; split it into two contiguous
        // [qDim, hidden] matrices. The reorder cannot be a view, so each half
        // owns a reordered copy.
        if head_dim == 0 || !q_dim.is_multiple_of(head_dim) {
            return Err(LoadError::Shape {
                name: q_name.to_string(),
                message: format!("q dim {q_dim} is not a whole number of {head_dim}-row heads"),
            });
        }
        let head_count = q_dim / head_dim;
        let elem = element_size(entry.dtype).ok_or_else(|| LoadError::Shape {
            name: q_name.to_string(),
            message: format!("dtype {} has no element size", entry.dtype),
        })?;
        let block = head_dim
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(|| LoadError::Shape {
                name: q_name.to_string(),
                message: "fused q+gate block size overflow".to_string(),
            })?;
        let raw = model.bytes(q_name)?;
        let want = block
            .checked_mul(head_count)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| LoadError::Shape {
                name: q_name.to_string(),
                message: "fused q+gate size overflow".to_string(),
            })?;
        if raw.len() < want {
            return Err(LoadError::Shape {
                name: q_name.to_string(),
                message: format!(
                    "fused q+gate payload {} bytes, split needs {want}",
                    raw.len()
                ),
            });
        }
        let mut q_data = vec![0u8; head_count * block];
        let mut gate_data = vec![0u8; head_count * block];
        for head in 0..head_count {
            let base = 2 * head * block;
            q_data[head * block..(head + 1) * block].copy_from_slice(&raw[base..base + block]);
            gate_data[head * block..(head + 1) * block]
                .copy_from_slice(&raw[base + block..base + 2 * block]);
        }
        let map_owned = |err: ModelError| LoadError::Shape {
            name: q_name.to_string(),
            message: err.to_string(),
        };
        let q_mat = Mat::from_owned(q_dim, hidden, entry.dtype, q_data).map_err(map_owned)?;
        let gate_mat = Mat::from_owned(q_dim, hidden, entry.dtype, gate_data).map_err(map_owned)?;
        return Ok((
            Weight::Dense {
                name: q_name.to_string(),
                mat: q_mat,
            },
            Some(Weight::Dense {
                name: q_name.to_string(),
                mat: gate_mat,
            }),
        ));
    }
    let wq = load_mat(model, q_name, true, opts)?;
    Ok((wq, None))
}

fn split_fused_gate_up(fused: Weight) -> Result<(Weight, Weight), LoadError> {
    match fused {
        Weight::Dense { name, mat } | Weight::DensePacked { name, mat, .. } => {
            let half = mat.rows / 2;
            let gate = mat.slice_rows(0, half)?;
            let up = mat.slice_rows(half, mat.rows)?;
            Ok((
                Weight::Dense {
                    name: name.clone(),
                    mat: gate,
                },
                Weight::Dense { name, mat: up },
            ))
        }
        other => Err(LoadError::Unsupported(format!(
            "{}: fused gate+up split needs a dense payload",
            other.name()
        ))),
    }
}

/// Load the Qwen3.5 gated linear-attention (DeltaNet) block.
fn load_delta_net_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &ArchNames,
    layer: usize,
    opts: &LoadOptions,
) -> Result<crate::runtime::DeltaNetLayer, LoadError> {
    let i = layer as i64;
    let require = |field: &str, name: &Option<mantle_model::NameFn>| -> Result<String, LoadError> {
        name.as_ref()
            .map(|f| f(i))
            .ok_or_else(|| LoadError::Unsupported(format!("layer {layer}: {field} has no name")))
    };
    let qkv_name = require("delta qkv_proj", &names.delta_qkv_proj)?;
    let a_name = require("delta a_proj", &names.delta_a_proj)?;
    let b_name = require("delta b_proj", &names.delta_b_proj)?;
    let z_name = require("delta z_proj", &names.delta_z_proj)?;
    let out_name = require("delta out_proj", &names.delta_out_proj)?;
    let conv_name = require("delta conv", &names.delta_conv)?;
    let norm_name = require("delta norm", &names.delta_norm)?;
    let a_log_name = require("delta a_log", &names.delta_a_log)?;
    let dt_bias_name = require("delta dt_bias", &names.delta_dt_bias)?;

    let qkv_proj = load_mat(model, &qkv_name, true, opts)?;
    let a_proj = load_mat(model, &a_name, true, opts)?;
    let b_proj = load_mat(model, &b_name, true, opts)?;
    let z_proj = load_mat(model, &z_name, true, opts)?;
    let out_proj = load_mat(model, &out_name, true, opts)?;
    let conv = load_conv_kernel(model, &conv_name)?;
    let norm = load_vec(model, &norm_name)?;
    let a_log = load_vec(model, &a_log_name)?;
    let dt_bias = load_vec(model, &dt_bias_name)?;

    let key_heads = cfg.linear_num_key_heads;
    let value_heads = cfg.linear_num_value_heads;
    let head_key_dim = cfg.linear_key_head_dim;
    let head_value_dim = cfg.linear_value_head_dim;
    let hidden = cfg.hidden_size;
    if key_heads <= 0 || value_heads <= 0 || head_key_dim <= 0 || head_value_dim <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: linear attention config is incomplete"),
        });
    }
    if value_heads % key_heads != 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!(
                "layer {layer}: linear attention value_heads={value_heads} not divisible by key_heads={key_heads}"
            ),
        });
    }
    let key_heads = to_usize(key_heads, "linear_num_key_heads")?;
    let value_heads = to_usize(value_heads, "linear_num_value_heads")?;
    let head_key_dim = to_usize(head_key_dim, "linear_key_head_dim")?;
    let head_value_dim = to_usize(head_value_dim, "linear_value_head_dim")?;
    let hidden = to_usize(hidden, "hidden_size")?;
    let key_dim = key_heads * head_key_dim;
    let value_dim = value_heads * head_value_dim;
    let conv_dim = 2 * key_dim + value_dim;

    let shape = |name: &str, weight: &Weight, want_rows: usize, want_cols: usize| {
        if weight.rows() != want_rows || weight.cols() != want_cols {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!(
                    "layer {layer}: shape [{},{}] incompatible with [{want_rows},{want_cols}]",
                    weight.rows(),
                    weight.cols()
                ),
            });
        }
        Ok(())
    };
    shape(&qkv_name, &qkv_proj, conv_dim, hidden)?;
    shape(&z_name, &z_proj, value_dim, hidden)?;
    shape(&a_name, &a_proj, value_heads, hidden)?;
    shape(&b_name, &b_proj, value_heads, hidden)?;
    shape(&out_name, &out_proj, hidden, value_dim)?;
    if conv.rows != conv_dim {
        return Err(LoadError::Shape {
            name: conv_name,
            message: format!(
                "layer {layer}: conv channels {} incompatible with conv_dim={conv_dim}",
                conv.rows
            ),
        });
    }
    if norm.len() != head_value_dim {
        return Err(LoadError::Shape {
            name: norm.name.clone(),
            message: format!(
                "layer {layer}: norm length {} incompatible with head_value_dim={head_value_dim}",
                norm.len()
            ),
        });
    }
    if a_log.len() != value_heads || dt_bias.len() != value_heads {
        return Err(LoadError::Shape {
            name: a_log.name.clone(),
            message: format!(
                "layer {layer}: A_log/dt_bias lengths incompatible with value_heads={value_heads}"
            ),
        });
    }
    let conv_state_len = conv
        .cols
        .saturating_sub(1)
        .checked_mul(conv_dim)
        .ok_or_else(|| LoadError::Shape {
            name: conv_name.clone(),
            message: "delta conv state size overflow".to_string(),
        })?;
    let state_len = value_heads
        .checked_mul(head_key_dim)
        .and_then(|n| n.checked_mul(head_value_dim))
        .ok_or_else(|| LoadError::Shape {
            name: conv_name,
            message: "delta recurrent state size overflow".to_string(),
        })?;

    Ok(crate::runtime::DeltaNetLayer {
        qkv_proj,
        a_proj,
        b_proj,
        z_proj,
        out_proj,
        conv,
        norm,
        a_log,
        dt_bias,
        num_key_heads: key_heads,
        num_value_heads: value_heads,
        head_key_dim,
        head_value_dim,
        key_dim,
        value_dim,
        conv_state: vec![0.0; conv_state_len],
        recurrent_state: vec![0.0; state_len],
        output_gate: mantle_ops::GateActivation::Silu,
    })
}

fn parse_latent_loop_config(cfg: &HFConfig) -> Result<LatentLoopConfig, LoadError> {
    let lp = cfg.latent_loop_params().ok_or_else(|| LoadError::Shape {
        name: "config".to_string(),
        message: "latent_loop: missing latent-loop configuration block".to_string(),
    })?;
    let kv_mode = match lp.kv_cache_mode.trim() {
        "" | "per_loop" => LoopKvMode::PerLoop,
        "last_loop" => LoopKvMode::LastLoop,
        other => {
            return Err(LoadError::Unsupported(format!(
                "latent_loop: unsupported recurrent_kv_cache_mode {other:?}"
            )));
        }
    };
    Ok(LatentLoopConfig {
        n_input_layers: to_usize(lp.n_input_layers, "n_input_layers")?,
        n_recurrent_layers: to_usize(lp.n_recurrent_layers, "n_recurrent_layers")?,
        n_output_layers: to_usize(lp.n_output_layers, "n_output_layers")?,
        default_loops: to_usize(lp.default_loops, "n_recurrent_loops")?,
        max_loops: to_usize(lp.max_loops, "loop_conditioning_max_loops")?,
        cond_hidden_size: to_usize(lp.cond_hidden_size, "loop_conditioning_hidden_size")?,
        adapter_rank: to_usize(lp.adapter_rank, "loop_adapter_rank")?,
        input_mixing: lp.input_mixing,
        kv_mode,
    })
}

fn load_linear_bias(
    model: &ModelFile,
    weight_name: &str,
    bias_name: &str,
    rows: usize,
    cols: usize,
    opts: &LoadOptions,
) -> Result<LinearBias, LoadError> {
    let weight = load_mat(model, weight_name, true, opts)?;
    expect_shaped(&weight, rows, cols, weight_name)?;
    let bias = load_vec(model, bias_name)?;
    expect_len(&bias, rows, bias_name)?;
    Ok(LinearBias { weight, bias })
}

fn load_latent_loop_weights(
    model: &ModelFile,
    names: &mantle_model::LatentLoopNames,
    cfg: &LatentLoopConfig,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<LatentLoopWeights, LoadError> {
    let lc = cfg.cond_hidden_size;
    let cond_in = lc.checked_mul(2).ok_or_else(|| LoadError::Shape {
        name: "config".to_string(),
        message: "latent_loop: loop_conditioning_hidden_size * 2 overflow".to_string(),
    })?;
    let mlp_0 = load_linear_bias(
        model,
        &names.loop_cond_mlp_0_weight,
        &names.loop_cond_mlp_0_bias,
        lc,
        cond_in,
        opts,
    )?;
    let mlp_2 = load_linear_bias(
        model,
        &names.loop_cond_mlp_2_weight,
        &names.loop_cond_mlp_2_bias,
        lc,
        lc,
        opts,
    )?;
    let entry_norm = load_vec(model, &names.loop_seam_entry_norm)?;
    expect_len(&entry_norm, hidden, &names.loop_seam_entry_norm)?;
    let entry_gamma = load_linear_bias(
        model,
        &names.loop_seam_entry_gamma_weight,
        &names.loop_seam_entry_gamma_bias,
        hidden,
        lc,
        opts,
    )?;
    let entry_beta = load_linear_bias(
        model,
        &names.loop_seam_entry_beta_weight,
        &names.loop_seam_entry_beta_bias,
        hidden,
        lc,
        opts,
    )?;
    let exit_gate = load_linear_bias(
        model,
        &names.loop_seam_exit_gate_weight,
        &names.loop_seam_exit_gate_bias,
        hidden,
        lc,
        opts,
    )?;
    let input_mix = if cfg.input_mixing {
        Some(load_linear_bias(
            model,
            &names.loop_seam_input_mix_weight,
            &names.loop_seam_input_mix_bias,
            hidden,
            lc,
            opts,
        )?)
    } else {
        None
    };
    let base_alpha_raw = load_vec(model, &names.state_update_base_alpha_raw)?;
    expect_len(&base_alpha_raw, hidden, &names.state_update_base_alpha_raw)?;
    let proj = load_linear_bias(
        model,
        &names.state_update_proj_weight,
        &names.state_update_proj_bias,
        hidden,
        hidden,
        opts,
    )?;
    Ok(LatentLoopWeights {
        conditioner: LoopConditionerWeights { mlp_0, mlp_2 },
        seam: LoopSeamWeights {
            entry_norm,
            entry_gamma,
            entry_beta,
            exit_gate,
            input_mix,
        },
        state_update: LoopStateUpdateWeights {
            base_alpha_raw,
            proj,
        },
    })
}

fn load_loop_conditioning(
    model: &ModelFile,
    lp_names: &mantle_model::LatentLoopNames,
    lp_cfg: &LatentLoopConfig,
    layer: usize,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<LoopConditioning, LoadError> {
    let i = layer as i64;
    let lc = lp_cfg.cond_hidden_size;
    let rank = lp_cfg.adapter_rank;
    let adapter_gate = load_linear_bias(
        model,
        &require_name(
            &lp_names.layer_loop_adapter_gate_weight,
            i,
            "adapter_gate.weight",
        )?,
        &require_name(
            &lp_names.layer_loop_adapter_gate_bias,
            i,
            "adapter_gate.bias",
        )?,
        rank,
        lc,
        opts,
    )?;
    let down_name = require_name(
        &lp_names.layer_loop_down_proj,
        i,
        "loop_conditioning.down_proj",
    )?;
    let down_proj = load_mat(model, &down_name, true, opts)?;
    expect_shaped(&down_proj, rank, hidden, &down_name)?;
    let up_name = require_name(&lp_names.layer_loop_up_proj, i, "loop_conditioning.up_proj")?;
    let up_proj = load_mat(model, &up_name, true, opts)?;
    expect_shaped(&up_proj, hidden, rank, &up_name)?;
    let gamma_head = load_linear_bias(
        model,
        &require_name(&lp_names.layer_loop_gamma_weight, i, "gamma_head.weight")?,
        &require_name(&lp_names.layer_loop_gamma_bias, i, "gamma_head.bias")?,
        hidden,
        lc,
        opts,
    )?;
    let beta_head = load_linear_bias(
        model,
        &require_name(&lp_names.layer_loop_beta_weight, i, "beta_head.weight")?,
        &require_name(&lp_names.layer_loop_beta_bias, i, "beta_head.bias")?,
        hidden,
        lc,
        opts,
    )?;
    let gate_head = load_linear_bias(
        model,
        &require_name(&lp_names.layer_loop_gate_weight, i, "gate_head.weight")?,
        &require_name(&lp_names.layer_loop_gate_bias, i, "gate_head.bias")?,
        hidden,
        lc,
        opts,
    )?;
    Ok(LoopConditioning {
        adapter_gate,
        down_proj,
        up_proj,
        gamma_head,
        beta_head,
        gate_head,
        rank,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_gdp_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    layer: usize,
    hidden: usize,
    allocate_state: bool,
    opts: &LoadOptions,
) -> Result<GdpLayer, LoadError> {
    let names = &spec.names;
    let gdp_spec = spec.gdp.ok_or_else(|| {
        LoadError::Unsupported(format!(
            "layer {layer}: arch {} declares no GDP specification",
            spec.name
        ))
    })?;
    let i = layer as i64;
    let key_heads = to_usize(cfg.linear_num_key_heads, "linear_num_key_heads")?;
    let value_heads = to_usize(cfg.linear_num_value_heads, "linear_num_value_heads")?;
    let head_key_dim = to_usize(cfg.linear_key_head_dim, "linear_key_head_dim")?;
    let head_value_dim = to_usize(cfg.linear_value_head_dim, "linear_value_head_dim")?;
    let rank = match (&names.mistral5, &cfg.mistral5) {
        (Some(_), Some(m)) => m.linear_num_householder,
        _ => cfg.linear_num_householder,
    };
    let num_householder = to_usize(rank, "linear_num_householder")?;
    let conv_kernel = to_usize(cfg.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
    if key_heads == 0
        || value_heads == 0
        || head_key_dim == 0
        || head_value_dim == 0
        || num_householder == 0
        || conv_kernel == 0
        || !value_heads.is_multiple_of(key_heads)
    {
        return Err(LoadError::Shape {
            name: format!("layer {layer}"),
            message: format!(
                "invalid GDP dimensions (k_heads={key_heads}, v_heads={value_heads}, \
                 k_dim={head_key_dim}, v_dim={head_value_dim}, H={num_householder}, conv={conv_kernel})"
            ),
        });
    }
    let overflow = || invalid("gdp", "projection or state size overflow");
    let q_dim = key_heads.checked_mul(head_key_dim).ok_or_else(overflow)?;
    let k_dim = q_dim.checked_mul(num_householder).ok_or_else(overflow)?;
    let v_dim = value_heads
        .checked_mul(head_value_dim)
        .ok_or_else(overflow)?;
    let v_proj_dim = v_dim.checked_mul(num_householder).ok_or_else(overflow)?;
    let b_dim = value_heads
        .checked_mul(num_householder)
        .ok_or_else(overflow)?;
    let conv_dim = q_dim
        .checked_add(k_dim)
        .and_then(|qk| qk.checked_add(v_proj_dim))
        .ok_or_else(overflow)?;

    let q_name = require_name(&names.wq, i, "gdp q_proj")?;
    let k_name = require_name(&names.wk, i, "gdp k_proj")?;
    let v_name = require_name(&names.wv, i, "gdp v_proj")?;
    let a_name = require_name(&names.delta_a_proj, i, "gdp a_proj")?;
    let b_name = require_name(&names.delta_b_proj, i, "gdp b_proj")?;
    let z_name = require_name(&names.delta_z_proj, i, "gdp z_proj")?;
    let out_name = require_name(&names.delta_out_proj, i, "gdp out_proj")?;
    let norm_name = require_name(&names.delta_norm, i, "gdp norm")?;
    let a_log_name = require_name(&names.delta_a_log, i, "gdp A_log")?;
    let dt_bias_name = require_name(&names.delta_dt_bias, i, "gdp dt_bias")?;

    let q_proj = load_mat(model, &q_name, true, opts)?;
    let k_proj = load_mat(model, &k_name, true, opts)?;
    let v_proj = load_mat(model, &v_name, true, opts)?;
    let a_proj = load_mat(model, &a_name, true, opts)?;
    let b_proj = load_mat(model, &b_name, true, opts)?;
    let z_proj = load_mat(model, &z_name, true, opts)?;
    let out_proj = load_mat(model, &out_name, true, opts)?;
    expect_shaped(&q_proj, q_dim, hidden, &q_name)?;
    expect_shaped(&k_proj, k_dim, hidden, &k_name)?;
    expect_shaped(&v_proj, v_proj_dim, hidden, &v_name)?;
    expect_shaped(&a_proj, value_heads, hidden, &a_name)?;
    expect_shaped(&b_proj, b_dim, hidden, &b_name)?;
    expect_shaped(&z_proj, v_dim, hidden, &z_name)?;
    expect_shaped(&out_proj, hidden, v_dim, &out_name)?;

    let conv = if let Some(m) = &names.mistral5 {
        split_gdp::load_qkv_conv(model, m, i, [q_dim, k_dim, v_proj_dim], conv_kernel)?
    } else {
        load_conv_kernel(model, &require_name(&names.delta_conv, i, "gdp conv1d")?)?
    };
    if conv.rows != conv_dim || conv.cols != conv_kernel {
        return Err(LoadError::Shape {
            name: conv.name,
            message: format!(
                "GDP conv1d shape [{}, 1, {}] incompatible with [{conv_dim}, 1, {conv_kernel}]",
                conv.rows, conv.cols
            ),
        });
    }
    let norm = load_vec(model, &norm_name)?;
    expect_len(&norm, v_dim, &norm_name)?;
    let a_log = load_vec(model, &a_log_name)?;
    expect_len(&a_log, value_heads, &a_log_name)?;
    let dt_bias = load_vec(model, &dt_bias_name)?;
    expect_len(&dt_bias, value_heads, &dt_bias_name)?;

    let (conv_state, recurrent_state) = if allocate_state {
        let conv_len = (conv.cols - 1).checked_mul(conv_dim).ok_or_else(overflow)?;
        let ssm_len = v_dim.checked_mul(head_key_dim).ok_or_else(overflow)?;
        (vec![0.0; conv_len], vec![0.0; ssm_len])
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(GdpLayer {
        q_proj,
        k_proj,
        v_proj,
        a_proj,
        b_proj,
        z_proj,
        out_proj,
        conv,
        norm,
        a_log,
        dt_bias,
        num_key_heads: key_heads,
        num_value_heads: value_heads,
        head_key_dim,
        head_value_dim,
        num_householder,
        channel_order: gdp_spec.channel_order,
        head_major: gdp_spec.head_major,
        decay_lower_bound: gdp_spec.decay_lower_bound,
        norm_before_gate: gdp_spec.norm_before_gate,
        l2_eps: gdp_spec.l2_eps,
        conv_state,
        recurrent_state,
    })
}

fn parse_mistral5_config(cfg: &HFConfig) -> Result<Mistral5Config, LoadError> {
    let m5 = cfg.mistral5.as_ref().ok_or_else(|| LoadError::Shape {
        name: "config".to_string(),
        message: "mistral5: missing mistral5 config block".to_string(),
    })?;
    let num_residual_streams = to_usize(m5.num_residual_streams, "num_residual_streams")?;
    if num_residual_streams == 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: "mistral5: num_residual_streams must be positive".to_string(),
        });
    }
    let moe_latent_size = to_usize(m5.moe_latent_size.max(0), "moe_latent_size")?;
    let (dsa_topk, dsa_norm_eps) = match &m5.dsa {
        Some(dsa) => (
            to_usize(dsa.topk, "dsa.topk")?,
            if dsa.norm_eps > 0.0 {
                dsa.norm_eps as f32
            } else {
                1e-6
            },
        ),
        None => (0, 1e-6),
    };
    let router_bias_in_logit_space = match m5.moe_router_bias_space.trim() {
        "" | "score" => false,
        "logit" => true,
        other => {
            return Err(LoadError::Unsupported(format!(
                "mistral5: unsupported moe_router_bias_space {other:?}"
            )));
        }
    };
    Ok(Mistral5Config {
        num_residual_streams,
        wide_residual_max_forget: m5.wide_residual_max_forget as f32,
        activ_tanh_clamp_scale: m5.activ_tanh_clamp_scale as f32,
        moe_latent_size,
        moe_shortcut_pos1: m5.moe_shortcut_pos1,
        moe_expert_latent_rms_norm: m5.moe_expert_latent_rms_norm,
        moe_router_bias_in_logit_space: router_bias_in_logit_space,
        dsa_topk,
        dsa_norm_eps,
    })
}

fn load_mistral5_wide_conn(
    model: &ModelFile,
    read_fn: &Option<mantle_model::NameFn>,
    write_fn: &Option<mantle_model::NameFn>,
    retention_fn: &Option<mantle_model::NameFn>,
    i: i64,
    streams: usize,
    label: &str,
) -> Result<WideResidualConn, LoadError> {
    let read_name = require_name(read_fn, i, &format!("{label} read_logit"))?;
    let write_name = require_name(write_fn, i, &format!("{label} write_logit"))?;
    let ret_name = require_name(retention_fn, i, &format!("{label} retention_logit"))?;
    let read_logit = load_vec(model, &read_name)?;
    let write_logit = load_vec(model, &write_name)?;
    let retention_logit = load_vec(model, &ret_name)?;
    expect_len(&read_logit, streams, &read_name)?;
    expect_len(&write_logit, streams, &write_name)?;
    expect_len(&retention_logit, streams, &ret_name)?;
    Ok(WideResidualConn {
        read_logit,
        write_logit,
        retention_logit,
    })
}

fn load_conv_kernel_2d_or_3d(model: &ModelFile, name: &str) -> Result<ConvKernel, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let (channels, kernel_len) = match entry.shape.as_slice() {
        [c, k] => (*c, *k),
        [c, 1, k] => (*c, *k),
        other => {
            return Err(LoadError::Shape {
                name: name.to_string(),
                message: format!(
                    "expected [channels, kernel] or [channels, 1, kernel], got {other:?}"
                ),
            });
        }
    };
    let data = model.read_f32(name)?;
    Ok(ConvKernel {
        name: name.to_string(),
        dtype: entry.dtype,
        rows: channels,
        cols: kernel_len,
        data,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mistral5_gdp(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    m5_names: &Mistral5Names,
    layer: usize,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<GdpLayer, LoadError> {
    let names = &spec.names;
    let m5 = cfg.mistral5.as_ref().ok_or_else(|| LoadError::Shape {
        name: "config".to_string(),
        message: "mistral5: missing mistral5 config block".to_string(),
    })?;
    let gdp_spec = spec.gdp.ok_or_else(|| {
        LoadError::Unsupported(format!(
            "layer {layer}: mistral5 spec missing GDP specification"
        ))
    })?;
    let i = layer as i64;
    let key_heads = to_usize(cfg.linear_num_key_heads, "linear_num_key_heads")?;
    let value_heads = to_usize(cfg.linear_num_value_heads, "linear_num_value_heads")?;
    let head_key_dim = to_usize(cfg.linear_key_head_dim, "linear_key_head_dim")?;
    let head_value_dim = to_usize(cfg.linear_value_head_dim, "linear_value_head_dim")?;
    let num_householder = to_usize(m5.linear_num_householder, "linear_num_householder")?;
    let conv_kernel = to_usize(cfg.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
    if key_heads == 0
        || value_heads == 0
        || head_key_dim == 0
        || head_value_dim == 0
        || num_householder == 0
        || conv_kernel == 0
        || key_heads != value_heads
    {
        return Err(LoadError::Shape {
            name: format!("layer {layer}"),
            message: "invalid mistral5 GDP dimensions".to_string(),
        });
    }
    let q_dim = key_heads * head_key_dim;
    let k_dim = q_dim * num_householder;
    let v_dim = value_heads * head_value_dim;
    let v_proj_dim = v_dim * num_householder;
    let b_dim = value_heads * num_householder;
    let conv_dim = q_dim + k_dim + v_proj_dim;

    let q_name = require_name(&names.wq, i, "mistral5 gdp wq")?;
    let k_name = require_name(&names.wk, i, "mistral5 gdp wk")?;
    let v_name = require_name(&names.wv, i, "mistral5 gdp wv")?;
    let a_name = require_name(&m5_names.gdp_w_decay, i, "mistral5 gdp w_decay")?;
    let b_name = require_name(&m5_names.gdp_w_beta, i, "mistral5 gdp w_beta")?;
    let z_name = require_name(&names.attn_gate, i, "mistral5 gdp wo_gate")?;
    let out_name = require_name(&names.wo, i, "mistral5 gdp wo")?;
    let q_conv_name = require_name(&m5_names.gdp_q_conv, i, "mistral5 gdp q_conv1d")?;
    let k_conv_name = require_name(&m5_names.gdp_k_conv, i, "mistral5 gdp k_conv1d")?;
    let v_conv_name = require_name(&m5_names.gdp_v_conv, i, "mistral5 gdp v_conv1d")?;
    let norm_name = require_name(&m5_names.gdp_o_norm, i, "mistral5 gdp o_norm")?;
    let a_log_name = require_name(&m5_names.gdp_a_log, i, "mistral5 gdp A_log")?;
    let dt_bias_name = require_name(&m5_names.gdp_dt_bias, i, "mistral5 gdp dt_bias")?;

    let q_proj = load_mat(model, &q_name, true, opts)?;
    let k_proj = load_mat(model, &k_name, true, opts)?;
    let v_proj = load_mat(model, &v_name, true, opts)?;
    let a_proj = load_mat(model, &a_name, true, opts)?;
    let b_proj = load_mat(model, &b_name, true, opts)?;
    let z_proj = load_mat(model, &z_name, true, opts)?;
    let out_proj = load_mat(model, &out_name, true, opts)?;
    expect_shaped(&q_proj, q_dim, hidden, &q_name)?;
    expect_shaped(&k_proj, k_dim, hidden, &k_name)?;
    expect_shaped(&v_proj, v_proj_dim, hidden, &v_name)?;
    expect_shaped(&a_proj, value_heads, hidden, &a_name)?;
    expect_shaped(&b_proj, b_dim, hidden, &b_name)?;
    expect_shaped(&z_proj, v_dim, hidden, &z_name)?;
    expect_shaped(&out_proj, hidden, v_dim, &out_name)?;

    let q_conv = load_conv_kernel_2d_or_3d(model, &q_conv_name)?;
    let k_conv = load_conv_kernel_2d_or_3d(model, &k_conv_name)?;
    let v_conv = load_conv_kernel_2d_or_3d(model, &v_conv_name)?;
    for (c, want_rows, cname) in [
        (&q_conv, q_dim, &q_conv_name),
        (&k_conv, k_dim, &k_conv_name),
        (&v_conv, v_proj_dim, &v_conv_name),
    ] {
        if c.rows != want_rows || c.cols != conv_kernel {
            return Err(LoadError::Shape {
                name: cname.clone(),
                message: format!(
                    "mistral5 GDP conv1d shape [{}, 1, {}] incompatible with [{want_rows}, 1, {conv_kernel}]",
                    c.rows, c.cols
                ),
            });
        }
    }
    let mut conv_data = Vec::with_capacity(conv_dim * conv_kernel);
    conv_data.extend_from_slice(&q_conv.data);
    conv_data.extend_from_slice(&k_conv.data);
    conv_data.extend_from_slice(&v_conv.data);
    let conv = ConvKernel {
        name: q_conv_name,
        dtype: q_conv.dtype,
        rows: conv_dim,
        cols: conv_kernel,
        data: conv_data,
    };

    let norm = load_vec(model, &norm_name)?;
    expect_len(&norm, v_dim, &norm_name)?;
    let a_log = load_vec(model, &a_log_name)?;
    expect_len(&a_log, value_heads, &a_log_name)?;
    let dt_bias = load_vec(model, &dt_bias_name)?;
    expect_len(&dt_bias, value_heads, &dt_bias_name)?;

    let conv_state = vec![0.0; conv_kernel.saturating_sub(1) * conv_dim];
    let recurrent_state = vec![0.0; value_heads * head_key_dim * head_value_dim];
    Ok(GdpLayer {
        q_proj,
        k_proj,
        v_proj,
        a_proj,
        b_proj,
        z_proj,
        out_proj,
        conv,
        norm,
        a_log,
        dt_bias,
        num_key_heads: key_heads,
        num_value_heads: value_heads,
        head_key_dim,
        head_value_dim,
        num_householder,
        channel_order: gdp_spec.channel_order,
        head_major: gdp_spec.head_major,
        norm_before_gate: gdp_spec.norm_before_gate,
        l2_eps: gdp_spec.l2_eps,
        decay_lower_bound: m5.linear_decay_lower_bound.map(|v| v as f32),
        conv_state,
        recurrent_state,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mistral5_dsa_indexer(
    model: &ModelFile,
    cfg: &HFConfig,
    m5_names: &Mistral5Names,
    layer: usize,
    hidden: usize,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<DsaIndexer, LoadError> {
    let dsa = cfg
        .mistral5
        .as_ref()
        .and_then(|m| m.dsa.as_ref())
        .ok_or_else(|| LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: mistral5 DSA indexer enabled without dsa config"),
        })?;
    let heads = to_usize(dsa.n_heads, "dsa.n_heads")?;
    let head_dim = to_usize(dsa.head_dim, "dsa.head_dim")?;
    let topk = to_usize(dsa.topk, "dsa.topk")?;
    let norm_eps = if dsa.norm_eps > 0.0 {
        dsa.norm_eps as f32
    } else {
        1e-6
    };
    if heads == 0 || head_dim == 0 || topk == 0 {
        return Err(LoadError::Shape {
            name: format!("layer {layer} dsa"),
            message: "mistral5 DSA heads, head_dim, and topk must be positive".to_string(),
        });
    }
    let i = layer as i64;
    let wq_b_name = require_name(&m5_names.dsa_indexer_wq_b, i, "dsa wq_b")?;
    let wk_name = require_name(&m5_names.dsa_indexer_wk, i, "dsa wk")?;
    let q_norm_name = require_name(&m5_names.dsa_indexer_q_norm, i, "dsa q_input_norm")?;
    let q_norm_bias_name = require_name(
        &m5_names.dsa_indexer_q_norm_bias,
        i,
        "dsa q_input_norm.bias",
    )?;
    let k_norm_name = require_name(&m5_names.dsa_indexer_k_norm, i, "dsa k_norm")?;
    let k_norm_bias_name = require_name(&m5_names.dsa_indexer_k_norm_bias, i, "dsa k_norm.bias")?;
    let weights_proj_name =
        require_name(&m5_names.dsa_indexer_weights_proj, i, "dsa weights_proj")?;

    let wq_b = load_mat(model, &wq_b_name, true, opts)?;
    let wk = load_mat(model, &wk_name, true, opts)?;
    let weights_proj = load_mat(model, &weights_proj_name, true, opts)?;
    expect_shaped(&wq_b, heads * head_dim, hidden, &wq_b_name)?;
    expect_shaped(&wk, head_dim, hidden, &wk_name)?;
    expect_shaped(&weights_proj, heads, hidden, &weights_proj_name)?;

    let q_norm = load_vec(model, &q_norm_name)?;
    let q_norm_bias = load_vec(model, &q_norm_bias_name)?;
    let k_norm = load_vec(model, &k_norm_name)?;
    let k_norm_bias = load_vec(model, &k_norm_bias_name)?;
    expect_len(&q_norm, hidden, &q_norm_name)?;
    expect_len(&q_norm_bias, hidden, &q_norm_bias_name)?;
    expect_len(&k_norm, head_dim, &k_norm_name)?;
    expect_len(&k_norm_bias, head_dim, &k_norm_bias_name)?;

    Ok(DsaIndexer {
        wq_b,
        wk,
        q_norm,
        q_norm_bias,
        k_norm,
        k_norm_bias,
        weights_proj,
        heads,
        head_dim,
        topk,
        norm_eps,
        key_cache: vec![0.0; max_context * head_dim],
        selected: None,
        selection: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mistral5_moe(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    m5_names: &Mistral5Names,
    m5_cfg: &Mistral5Config,
    layer: usize,
    hidden: usize,
    opts: &LoadOptions,
) -> Result<(Option<LoadedVec>, Box<LatentShortcutMoeLayer>), LoadError> {
    let names = &spec.names;
    let i = layer as i64;
    let streams = m5_cfg.num_residual_streams;
    let latent = m5_cfg.moe_latent_size;
    let num_experts = to_usize(cfg.num_experts, "num_experts")?;
    let top_k = to_usize(cfg.num_experts_per_tok, "num_experts_per_tok")?;
    let expert_hidden = to_usize(cfg.moe_intermediate_size, "moe_intermediate_size")?;
    let num_shared = to_usize(cfg.num_shared_experts.max(0), "num_shared_experts")?;
    if latent == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts || expert_hidden == 0 {
        return Err(LoadError::Shape {
            name: format!("layer {layer} moe"),
            message: "invalid mistral5 latent shortcut MoE dimensions".to_string(),
        });
    }
    let routed_scale = if cfg.route_scale != 0.0 {
        cfg.route_scale as f32
    } else {
        1.0
    };

    let sc_read_name = require_name(&m5_names.moe_shortcut_read, i, "shortcut_moe_reader")?;
    let sc_norm_name = require_name(&m5_names.moe_shortcut_norm, i, "shortcut_moe_pre_norm")?;
    let down_name = require_name(&m5_names.moe_latent_down, i, "routed_expert_down_proj")?;
    let up_name = require_name(&m5_names.moe_latent_up, i, "routed_expert_up_proj")?;
    let router_name = require_name(&names.moe_router, i, "moe router")?;

    let shortcut_read_logit = load_vec(model, &sc_read_name)?;
    let shortcut_pre_norm = load_vec(model, &sc_norm_name)?;
    expect_len(&shortcut_read_logit, streams, &sc_read_name)?;
    expect_len(&shortcut_pre_norm, hidden, &sc_norm_name)?;

    let down_proj = load_mat(model, &down_name, true, opts)?;
    let up_proj = load_mat(model, &up_name, true, opts)?;
    let router = load_mat(model, &router_name, true, opts)?;
    expect_shaped(&down_proj, latent, hidden, &down_name)?;
    expect_shaped(&up_proj, hidden, latent, &up_name)?;
    expect_shaped(&router, num_experts, hidden, &router_name)?;

    let latent_norm = if m5_cfg.moe_expert_latent_rms_norm {
        let norm_name = require_name(&m5_names.moe_latent_norm, i, "routed_expert_norm")?;
        let norm = load_vec(model, &norm_name)?;
        expect_len(&norm, latent, &norm_name)?;
        Some(norm)
    } else {
        None
    };

    let router_biases = if cfg.use_expert_bias {
        let bias_name = require_name(&names.moe_expert_bias, i, "router_biases")?;
        let bias = load_vec(model, &bias_name)?;
        expect_len(&bias, num_experts, &bias_name)?;
        Some(bias)
    } else {
        None
    };

    let stacked_w1 = m5_names
        .moe_experts_w1
        .as_ref()
        .map(|f| f(i))
        .filter(|n| !n.is_empty());
    let stacked_w2 = m5_names
        .moe_experts_w2
        .as_ref()
        .map(|f| f(i))
        .filter(|n| !n.is_empty());
    let experts = if let (Some(w1_name), Some(w2_name)) = (stacked_w1, stacked_w2)
        && (model.tensor(&w1_name).is_some() || model.tensor(&w2_name).is_some())
    {
        let w1 = load_stacked_mat(model, &w1_name, [num_experts, expert_hidden, latent])?;
        let w2 = load_stacked_mat(model, &w2_name, [num_experts, latent, expert_hidden])?;
        LatentMoeExperts::Stacked(Box::new(StackedLatentExperts {
            w1_name,
            w2_name,
            w1,
            w2,
            experts: num_experts,
            expert_hidden,
            latent,
        }))
    } else {
        let w1_fn = names
            .moe_expert_up
            .as_ref()
            .ok_or_else(|| LoadError::Unsupported("mistral5 missing moe_expert_up".to_string()))?;
        let w2_fn = names.moe_expert_down.as_ref().ok_or_else(|| {
            LoadError::Unsupported("mistral5 missing moe_expert_down".to_string())
        })?;
        let mut separate = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let e1_name = w1_fn(i, e as i64);
            let e2_name = w2_fn(i, e as i64);
            let w1 = load_mat(model, &e1_name, true, opts)?;
            let w2 = load_mat(model, &e2_name, true, opts)?;
            expect_shaped(&w1, expert_hidden, latent, &e1_name)?;
            expect_shaped(&w2, latent, expert_hidden, &e2_name)?;
            separate.push(LatentShortcutMoeExpert { w1, w2 });
        }
        LatentMoeExperts::Separate(separate)
    };

    let (ffn_norm, shared) = if num_shared > 0 {
        let ffn_norm_name = require_name(&names.ffn_norm, i, "mistral5 shared ffn_norm")?;
        let ffn_norm = load_vec(model, &ffn_norm_name)?;
        expect_len(&ffn_norm, hidden, &ffn_norm_name)?;
        let shared_dim = expert_hidden;
        let sw1_name = require_name(&names.moe_shared_up, i, "shared_experts.w1")?;
        let sw2_name = require_name(&names.moe_shared_down, i, "shared_experts.w2")?;
        let sw1 = load_mat(model, &sw1_name, true, opts)?;
        let sw2 = load_mat(model, &sw2_name, true, opts)?;
        expect_shaped(&sw1, shared_dim, hidden, &sw1_name)?;
        expect_shaped(&sw2, hidden, shared_dim, &sw2_name)?;
        (
            Some(ffn_norm),
            Some(LatentShortcutSharedExpert { w1: sw1, w2: sw2 }),
        )
    } else {
        (None, None)
    };

    Ok((
        ffn_norm,
        Box::new(LatentShortcutMoeLayer {
            shortcut_read_logit,
            shortcut_pre_norm,
            down_proj,
            latent_norm,
            up_proj,
            router,
            router_biases,
            top_k,
            routed_scale,
            router_bias_in_logit_space: m5_cfg.moe_router_bias_in_logit_space,
            experts,
            shared,
        }),
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_mistral5_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    m5_names: &Mistral5Names,
    index: usize,
    lc: &LayerLoadConfig,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Layer, LoadError> {
    let names = &spec.names;
    let m5_cfg = parse_mistral5_config(cfg)?;
    let streams = m5_cfg.num_residual_streams;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let i = index as i64;

    let attn_norm_name = require_name(&names.attn_norm, i, "mistral5 attention_norm")?;
    let attn_norm = load_vec(model, &attn_norm_name)?;
    expect_len(&attn_norm, hidden, &attn_norm_name)?;
    let residual = Residual::Single {
        attn_norm,
        ffn_norm: LoadedVec {
            name: String::new(),
            dtype: DType::F32,
            values: Vec::new(),
        },
    };
    let attn_conn = load_mistral5_wide_conn(
        model,
        &m5_names.attn_conn_read,
        &m5_names.attn_conn_write,
        &m5_names.attn_conn_retention,
        i,
        streams,
        "attention_connection",
    )?;

    let kv_stride = lc.head_kv * lc.head_dim;
    let attn_cache = if lc.attn_type == "full_attention" {
        AttnCache::new(opts.cache_type, kv_stride, max_context)
    } else {
        AttnCache::new(opts.cache_type, 0, 0)
    };
    let mut layer = blank_layer(
        index,
        cfg,
        lc,
        lc.head_dim,
        residual,
        None,
        None,
        attn_cache,
    );
    layer.no_rope = true;

    let dsa_indexer = match lc.attn_type.as_str() {
        "linear_attention" => {
            layer.is_recurrent = true;
            layer.head_kv = 0;
            layer.gdp = Some(Box::new(load_mistral5_gdp(
                model, cfg, spec, m5_names, index, hidden, opts,
            )?));
            DsaIndexerMode::None
        }
        "full_attention" => {
            let head_dim = lc.head_dim;
            let q_dim = lc.head_count * head_dim;
            let kv_dim = lc.head_kv * head_dim;
            let wq_name = require_name(&names.wq, i, "mistral5 full_attention wq")?;
            let wk_name = require_name(&names.wk, i, "mistral5 full_attention wk")?;
            let wv_name = require_name(&names.wv, i, "mistral5 full_attention wv")?;
            let wo_name = require_name(&names.wo, i, "mistral5 full_attention wo")?;
            let wq = load_mat(model, &wq_name, true, opts)?;
            let wk = load_mat(model, &wk_name, true, opts)?;
            let wv = load_mat(model, &wv_name, true, opts)?;
            let wo = load_mat(model, &wo_name, true, opts)?;
            expect_shaped(&wq, q_dim, hidden, &wq_name)?;
            expect_shaped(&wk, kv_dim, hidden, &wk_name)?;
            expect_shaped(&wv, kv_dim, hidden, &wv_name)?;
            expect_shaped(&wo, hidden, q_dim, &wo_name)?;
            layer.head_kv = lc.head_kv;
            layer.attn_scale = lc.attn_scale;
            layer.wq = Some(wq);
            layer.wk = Some(wk);
            layer.wv = Some(wv);
            layer.wo = Some(wo);

            let pattern = cfg
                .mistral5
                .as_ref()
                .map(|m| m.index_topk_pattern.as_slice())
                .unwrap_or(&[]);
            match pattern.get(index).map(String::as_str).unwrap_or("D") {
                "F" => DsaIndexerMode::Full(Box::new(load_mistral5_dsa_indexer(
                    model,
                    cfg,
                    m5_names,
                    index,
                    hidden,
                    max_context,
                    opts,
                )?)),
                "S" => {
                    let source_block = pattern[..index]
                        .iter()
                        .rposition(|mode| mode == "F")
                        .ok_or_else(|| LoadError::Shape {
                            name: format!("layer {index} dsa"),
                            message: "mistral5 shared DSA indexer has no preceding full indexer"
                                .to_string(),
                        })?;
                    DsaIndexerMode::Shared { source_block }
                }
                _ => DsaIndexerMode::None,
            }
        }
        other => {
            return Err(LoadError::Unsupported(format!(
                "layer {index}: unsupported mistral5 mixer {other:?}"
            )));
        }
    };

    let ffn_kind = cfg
        .ffn_layer_types
        .get(index)
        .map(String::as_str)
        .unwrap_or("none");
    let ffn = match ffn_kind {
        "none" => Mistral5Ffn::None,
        "dense" => {
            let ffn_conn = load_mistral5_wide_conn(
                model,
                &m5_names.ffn_conn_read,
                &m5_names.ffn_conn_write,
                &m5_names.ffn_conn_retention,
                i,
                streams,
                "ffn_connection",
            )?;
            let ffn_norm_name = require_name(&names.ffn_norm, i, "mistral5 ffn_norm")?;
            let ffn_norm = load_vec(model, &ffn_norm_name)?;
            expect_len(&ffn_norm, hidden, &ffn_norm_name)?;
            let intermediate = to_usize(cfg.intermediate_size.value(), "intermediate_size")?;
            let w1_name = require_name(&names.ffn_up, i, "mistral5 dense ffn w1")?;
            let w2_name = require_name(&names.ffn_down, i, "mistral5 dense ffn w2")?;
            let w1 = load_mat(model, &w1_name, true, opts)?;
            let w2 = load_mat(model, &w2_name, true, opts)?;
            expect_shaped(&w1, intermediate, hidden, &w1_name)?;
            expect_shaped(&w2, hidden, intermediate, &w2_name)?;
            Mistral5Ffn::Dense {
                ffn_conn,
                ffn_norm,
                w1,
                w2,
            }
        }
        "moe" => {
            let ffn_conn = load_mistral5_wide_conn(
                model,
                &m5_names.ffn_conn_read,
                &m5_names.ffn_conn_write,
                &m5_names.ffn_conn_retention,
                i,
                streams,
                "ffn_connection",
            )?;
            let (ffn_norm, moe) =
                load_mistral5_moe(model, cfg, spec, m5_names, &m5_cfg, index, hidden, opts)?;
            Mistral5Ffn::Moe {
                ffn_conn,
                ffn_norm,
                moe,
            }
        }
        other => {
            return Err(LoadError::Unsupported(format!(
                "layer {index}: unsupported mistral5 ffn_layer_types {other:?}"
            )));
        }
    };

    layer.mistral5 = Some(Box::new(Mistral5Layer {
        attn_conn,
        dsa_indexer,
        ffn,
    }));
    Ok(layer)
}

fn load_single_sublayer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    index: usize,
    lc: &LayerLoadConfig,
    max_context: usize,
    opts: &LoadOptions,
) -> Result<Layer, LoadError> {
    let names = &spec.names;
    let i = index as i64;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let norm_name = require_name(&names.attn_norm, i, "sublayer norm")?;
    let norm = load_vec(model, &norm_name)?;
    expect_len(&norm, hidden, &norm_name)?;
    let residual = Residual::Single {
        attn_norm: norm,
        ffn_norm: LoadedVec {
            name: String::new(),
            dtype: DType::F32,
            values: Vec::new(),
        },
    };
    let is_latent_loop = names.latent_loop.is_some();
    let loop_conditioning = if let Some(lp_names) = &names.latent_loop {
        let lp_cfg = parse_latent_loop_config(cfg)?;
        if index >= lp_cfg.n_input_layers {
            Some(Box::new(load_loop_conditioning(
                model, lp_names, &lp_cfg, index, hidden, opts,
            )?))
        } else {
            None
        }
    } else {
        None
    };

    // Latent-looped models own per-visit KV caches in the forward state.
    let kv_stride = lc.head_kv * lc.head_dim;
    let attn_cache = if is_latent_loop || lc.attn_type != "full_attention" {
        AttnCache::new(opts.cache_type, 0, 0)
    } else {
        AttnCache::new(opts.cache_type, kv_stride, max_context)
    };

    let mut layer = blank_layer(
        index,
        cfg,
        lc,
        lc.head_dim,
        residual,
        None,
        None,
        attn_cache,
    );
    layer.single_sublayer = true;
    layer.no_rope = spec.no_rope
        || (cfg.no_rope_layer_interval > 0 && (i + 1) % cfg.no_rope_layer_interval == 0)
        || cfg.layer_rope_theta.get(index).is_some_and(|&t| t == 0.0);
    layer.loop_conditioning = loop_conditioning;

    match lc.attn_type.as_str() {
        "linear_attention" => {
            layer.is_recurrent = true;
            layer.head_kv = 0;
            layer.gdp = Some(Box::new(load_gdp_layer(
                model,
                cfg,
                spec,
                index,
                hidden,
                !is_latent_loop,
                opts,
            )?));
        }
        "full_attention" => {
            let head_dim = lc.head_dim;
            let q_dim = lc.head_count * head_dim;
            let kv_dim = lc.head_kv * head_dim;
            let wq_name = require_name(&names.wq, i, "full_attention q_proj")?;
            let wk_name = require_name(&names.wk, i, "full_attention k_proj")?;
            let wv_name = require_name(&names.wv, i, "full_attention v_proj")?;
            let wo_name = require_name(&names.wo, i, "full_attention o_proj")?;
            let wq = load_mat(model, &wq_name, true, opts)?;
            let wk = load_mat(model, &wk_name, true, opts)?;
            let wv = load_mat(model, &wv_name, true, opts)?;
            let wo = load_mat(model, &wo_name, true, opts)?;
            expect_shaped(&wq, q_dim, hidden, &wq_name)?;
            expect_shaped(&wk, kv_dim, hidden, &wk_name)?;
            expect_shaped(&wv, kv_dim, hidden, &wv_name)?;
            expect_shaped(&wo, hidden, q_dim, &wo_name)?;
            layer.head_kv = lc.head_kv;
            layer.attn_scale = lc.attn_scale;
            layer.rope_inv_freq = lc.rope_inv_freq.clone();
            layer.rope_attn_scale = lc.rope_attn_scale;
            layer.wq = Some(wq);
            layer.wk = Some(wk);
            layer.wv = Some(wv);
            layer.wo = Some(wo);
        }
        "mlp" => {
            let intermediate = to_usize(cfg.intermediate_size.value(), "intermediate_size")?;
            let up_name = require_name(&names.ffn_up, i, "mlp up_proj")?;
            let down_name = require_name(&names.ffn_down, i, "mlp down_proj")?;
            let up = load_mat(model, &up_name, true, opts)?;
            let down = load_mat(model, &down_name, true, opts)?;
            expect_shaped(&up, intermediate, hidden, &up_name)?;
            expect_shaped(&down, hidden, intermediate, &down_name)?;
            layer.head_kv = 0;
            layer.ffn_up = Some(up);
            layer.ffn_down = Some(down);
        }
        other => {
            return Err(LoadError::Unsupported(format!(
                "layer {index}: unsupported single-sublayer layer_type {other:?}"
            )));
        }
    }
    Ok(layer)
}

/// One hyper-connection mixer. The norm is grouped over `hc_count` streams of
/// `hidden_size`, the mix is rank `hc_lowrank`, and the inject weights (when
/// named) give one write-back weight per stream.
fn load_stream_mixer(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &mantle_model::MixerNames,
    layer: i64,
    opts: &LoadOptions,
) -> Result<StreamMixer, LoadError> {
    let streams = to_usize(cfg.hc_count, "hc_count")?;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let rank = to_usize(cfg.hc_lowrank, "hc_lowrank")?;
    let width = streams
        .checked_mul(hidden)
        .ok_or_else(|| LoadError::Shape {
            name: "config".to_string(),
            message: "hc_count * hidden_size overflows".to_string(),
        })?;
    let norm = load_vec(model, &(names.norm)(layer))?;
    expect_len(&norm, width, &norm.name)?;
    let down = load_mat(model, &(names.down)(layer), true, opts)?;
    expect_shaped(&down, rank, width, down.name())?;
    let up = load_mat(model, &(names.up)(layer), true, opts)?;
    expect_shaped(&up, width, rank, up.name())?;
    let inject = match &names.inject {
        Some(name) => {
            let inject = load_mat(model, &name(layer), true, opts)?;
            expect_shaped(&inject, streams, width, inject.name())?;
            Some(inject)
        }
        None => None,
    };
    Ok(StreamMixer {
        streams,
        norm,
        down,
        up,
        inject,
    })
}

/// An I64 buffer, such as the n-gram hash parameters.
fn load_i64s(model: &ModelFile, name: &str, want: usize) -> Result<Vec<i64>, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    if entry.dtype != DType::I64 || entry.shape.iter().product::<usize>() != want {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!(
                "is {} {:?}, expected i64 with {want} values",
                entry.dtype, entry.shape
            ),
        });
    }
    let bytes = model.bytes(name).map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect())
}

/// The hashed n-gram block of layer `layer`, the `ple`-th such block.
///
/// The hash parameters are read from the container and checked against the
/// config: the head moduli must be the primes the config derives, and the
/// offsets their running sum, so a container and a config that disagree are
/// refused rather than hashed into the wrong rows.
fn load_ngram_embedding(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &mantle_model::NgramEmbedNames,
    layer: usize,
    ple: usize,
    opts: &LoadOptions,
) -> Result<NgramEmbedding, LoadError> {
    let l = layer as i64;
    let ngram_size = to_usize(cfg.ngram_size, "ngram_size")?;
    if ngram_size < 2 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("ngram_size {ngram_size} has no history to hash"),
        });
    }
    let heads_per_ngram = to_usize(cfg.heads_per_ngram, "heads_per_ngram")?;
    let heads = mantle_model::qwen4::ngram_heads(cfg);
    let embed = to_usize(cfg.ple_embed_dim, "ple_embed_dim")?;
    let streams = to_usize(cfg.hc_count, "hc_count")?;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let width = streams * hidden;
    let eos_token = cfg.eos_token_id.ok_or_else(|| LoadError::Shape {
        name: "config".to_string(),
        message: "the n-gram embedding needs eos_token_id".to_string(),
    })?;
    if heads == 0 || embed % heads != 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("ple_embed_dim {embed} does not split over {heads} n-gram heads"),
        });
    }
    let head_dim = embed / heads;

    let multipliers = load_i64s(model, &(names.multipliers)(l), ngram_size)?;
    let head_sizes = load_i64s(model, &(names.head_sizes)(l), heads)?;
    let head_offsets = load_i64s(model, &(names.head_offsets)(l), heads)?;
    let derived = mantle_model::qwen4::ngram_head_sizes(cfg, ple);
    let mut offset = 0i64;
    for head in 0..heads {
        if head_sizes[head] as u64 != derived[head] || head_offsets[head] != offset {
            return Err(LoadError::Shape {
                name: (names.head_sizes)(l),
                message: format!(
                    "head {head} has modulus {} at offset {}, the config derives {} at {offset}",
                    head_sizes[head], head_offsets[head], derived[head]
                ),
            });
        }
        offset += head_sizes[head];
    }

    let shard_rows =
        mantle_model::qwen4::ngram_shard_rows(cfg, ple).map_err(|message| LoadError::Shape {
            name: "config".to_string(),
            message,
        })? as usize;
    let parts = to_usize(cfg.split_ngram_parts, "split_ngram_parts")?;
    let mut shards = Vec::with_capacity(parts);
    for shard in 0..parts {
        let name = (names.table_shard)(l, shard as i64);
        let weight = load_raw_weight(model, &name)?;
        if weight.rows() != shard_rows || weight.cols() != head_dim {
            return Err(LoadError::Shape {
                name,
                message: format!(
                    "has shape [{},{}], expected [{shard_rows},{head_dim}]",
                    weight.rows(),
                    weight.cols()
                ),
            });
        }
        shards.push(weight);
    }

    let key_proj = load_mat(model, &(names.key_proj)(l), true, opts)?;
    expect_shaped(&key_proj, width, embed, key_proj.name())?;
    let value_proj = load_mat(model, &(names.value_proj)(l), true, opts)?;
    expect_shaped(&value_proj, hidden, embed, value_proj.name())?;
    let norm_key = load_vec(model, &(names.norm_key)(l))?;
    let norm_query = load_vec(model, &(names.norm_query)(l))?;
    let norm_conv = load_vec(model, &(names.norm_conv)(l))?;
    for norm in [&norm_key, &norm_query, &norm_conv] {
        expect_len(norm, width, &norm.name)?;
    }
    let conv = load_conv_kernel(model, &(names.conv)(l))?;
    let kernel = to_usize(cfg.ple_conv_kernel_size, "ple_conv_kernel_size")?;
    if conv.rows != width || conv.cols != kernel {
        return Err(LoadError::Shape {
            name: conv.name.clone(),
            message: format!(
                "has {} channels of {} taps, expected {width} of {kernel}",
                conv.rows, conv.cols
            ),
        });
    }
    Ok(NgramEmbedding {
        ngram_size,
        heads_per_ngram,
        eos_token,
        multipliers,
        head_offsets,
        head_sizes,
        shards,
        shard_rows,
        head_dim,
        key_proj,
        value_proj,
        norm_key,
        norm_query,
        norm_conv,
        conv,
        // The reference spaces the taps by the n-gram length.
        conv_dilation: ngram_size,
        history: vec![eos_token; ngram_size - 1],
        conv_state: vec![0.0; mantle_ops::conv::causal_conv_state_len(kernel, ngram_size, width)],
    })
}

/// The QSA indexer of attention layer `layer`.
fn load_qsa_indexer(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &mantle_model::QsaIndexerNames,
    layer: usize,
    opts: &LoadOptions,
) -> Result<QsaIndexer, LoadError> {
    let l = layer as i64;
    let heads = to_usize(cfg.indexer_n_heads, "indexer_n_heads")?;
    let kv_heads = to_usize(cfg.indexer_kv_heads, "indexer_kv_heads")?;
    let head_dim = to_usize(cfg.indexer_head_dim, "indexer_head_dim")?;
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let qk_proj = load_mat(model, &(names.qk_proj)(l), true, opts)?;
    expect_shaped(
        &qk_proj,
        (heads + kv_heads) * head_dim,
        hidden,
        qk_proj.name(),
    )?;
    let q_norm = load_vec(model, &(names.q_norm)(l))?;
    let k_norm = load_vec(model, &(names.k_norm)(l))?;
    expect_len(&q_norm, head_dim, &q_norm.name)?;
    expect_len(&k_norm, head_dim, &k_norm.name)?;
    if kv_heads != 1 {
        return Err(LoadError::Shape {
            name: qk_proj.name().to_string(),
            message: format!("{kv_heads} indexer key heads; blocks are scored against one"),
        });
    }
    let budget = to_usize(cfg.indexer_budget, "indexer_budget")?;
    let compress_ratio = to_usize(cfg.indexer_compress_ratio, "indexer_compress_ratio")?;
    if compress_ratio == 0 || budget < compress_ratio {
        return Err(LoadError::Shape {
            name: qk_proj.name().to_string(),
            message: format!("budget {budget} holds no block of {compress_ratio}"),
        });
    }
    Ok(QsaIndexer {
        qk_proj,
        q_norm,
        k_norm,
        heads,
        head_dim,
        budget,
        compress_ratio,
        tail: vec![0.0; compress_ratio * head_dim],
        blocks: Vec::new(),
        selected: None,
        selection: Vec::new(),
    })
}

/// The shared expert's width: `shared_expert_intermediate_size` when the
/// config gives it, else `moe_intermediate_size` times the shared-expert
/// count (one when unset).
fn shared_expert_width(cfg: &HFConfig) -> Result<i64, LoadError> {
    if cfg.shared_expert_intermediate_size > 0 {
        return Ok(cfg.shared_expert_intermediate_size);
    }
    cfg.moe_intermediate_size
        .checked_mul(cfg.num_shared_experts.max(1))
        .ok_or_else(|| LoadError::Shape {
            name: "config".to_string(),
            message: "shared expert width overflows".to_string(),
        })
}

/// The DeltaNet output gate's activation: `output_gate_type`, or SiLU for
/// the configs that predate the field (Qwen3.5, whose `hidden_act` is SiLU).
fn delta_output_gate(cfg: &HFConfig) -> Result<mantle_ops::GateActivation, LoadError> {
    match cfg.output_gate_type.as_str() {
        "" | "silu" => Ok(mantle_ops::GateActivation::Silu),
        "sigmoid" => Ok(mantle_ops::GateActivation::Sigmoid),
        other => Err(LoadError::Unsupported(format!(
            "output_gate_type {other:?} is not silu or sigmoid"
        ))),
    }
}

/// Mamba geometry recorded on the model config from the first Mamba layer.
#[derive(Clone, Copy, Debug, Default)]
struct MambaGeometry {
    inner: usize,
    head_count: usize,
    head_dim: usize,
    d_state: usize,
    groups: usize,
    conv_channels: usize,
    conv_kernel: usize,
}

/// Cross-layer check: every Mamba layer must agree on the geometry.
fn mamba_geometry(layers: &[Layer]) -> Result<MambaGeometry, LoadError> {
    let mut found: Option<MambaGeometry> = None;
    for (index, layer) in layers.iter().enumerate() {
        let Some(ml) = &layer.mamba else {
            continue;
        };
        let geometry = MambaGeometry {
            inner: ml.inner,
            head_count: ml.head_count,
            head_dim: ml.head_dim,
            d_state: ml.d_state,
            groups: ml.groups,
            conv_channels: ml.conv_channels,
            conv_kernel: ml.conv_kernel,
        };
        match found {
            None => found = Some(geometry),
            Some(previous)
                if previous.inner != geometry.inner
                    || previous.head_count != geometry.head_count
                    || previous.head_dim != geometry.head_dim
                    || previous.d_state != geometry.d_state
                    || previous.groups != geometry.groups
                    || previous.conv_channels != geometry.conv_channels
                    || previous.conv_kernel != geometry.conv_kernel =>
            {
                return Err(LoadError::Shape {
                    name: format!("layer {index} mamba"),
                    message: "inconsistent mamba dimensions across layers".to_string(),
                });
            }
            Some(_) => {}
        }
    }
    Ok(found.unwrap_or_default())
}

/// Load the Mamba-2 mixer.
///
/// Derives the head count from `A_log`, the inner width from `out_proj`, and
/// `d_state` from the conv channels when the config leaves it unset.
fn load_mamba_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    names: &ArchNames,
    layer: usize,
    opts: &LoadOptions,
) -> Result<Option<MambaLayer>, LoadError> {
    let (
        Some(in_proj_fn),
        Some(out_proj_fn),
        Some(conv_fn),
        Some(a_log_fn),
        Some(d_fn),
        Some(dt_bias_fn),
    ) = (
        &names.mamba_in_proj,
        &names.mamba_out_proj,
        &names.mamba_conv,
        &names.mamba_a_log,
        &names.mamba_d,
        &names.mamba_dt_bias,
    )
    else {
        return Ok(None);
    };
    let i = layer as i64;
    let in_proj_name = in_proj_fn(i);
    let out_proj_name = out_proj_fn(i);
    let conv_name = conv_fn(i);
    let a_log_name = a_log_fn(i);
    let d_name = d_fn(i);
    let dt_bias_name = dt_bias_fn(i);
    let shape_err = |name: &str, message: String| LoadError::Shape {
        name: name.to_string(),
        message: format!("layer {layer}: {message}"),
    };

    let in_proj = load_mat(model, &in_proj_name, true, opts)?;
    let out_proj = load_mat(model, &out_proj_name, true, opts)?;
    let conv = load_conv_kernel(model, &conv_name)?;
    let conv_bias = if cfg.mamba_conv_bias {
        let bias = load_vec(
            model,
            &require_name(&names.mamba_conv_bias, i, "mamba conv bias")?,
        )?;
        expect_len(&bias, conv.rows, &bias.name)?;
        Some(bias)
    } else {
        None
    };
    let a_log = load_vec(model, &a_log_name)?;
    let d = load_vec(model, &d_name)?;
    let dt_bias = load_vec(model, &dt_bias_name)?;
    let norm = if cfg.mamba_rms_norm {
        let weight = load_vec(model, &require_name(&names.mamba_norm, i, "mamba norm")?)?;
        expect_len(&weight, out_proj.cols(), &weight.name)?;
        Some(weight)
    } else {
        None
    };

    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    if in_proj.cols() != hidden {
        return Err(shape_err(
            &in_proj_name,
            format!(
                "mamba in_proj cols {} incompatible with hidden={hidden}",
                in_proj.cols()
            ),
        ));
    }
    if out_proj.rows() != hidden {
        return Err(shape_err(
            &out_proj_name,
            format!(
                "mamba out_proj rows {} incompatible with hidden={hidden}",
                out_proj.rows()
            ),
        ));
    }
    let inner = out_proj.cols();
    if inner == 0 {
        return Err(shape_err(
            &out_proj_name,
            "invalid mamba inner dimension".to_string(),
        ));
    }
    let head_count = a_log.len();
    if head_count == 0 || d.len() != head_count || dt_bias.len() != head_count {
        return Err(shape_err(
            &a_log_name,
            "mamba A/D/dt_bias head counts mismatch".to_string(),
        ));
    }
    if !inner.is_multiple_of(head_count) {
        return Err(shape_err(
            &out_proj_name,
            format!("mamba inner={inner} not divisible by heads={head_count}"),
        ));
    }
    let head_dim = inner / head_count;
    if head_dim == 0 {
        return Err(shape_err(
            &out_proj_name,
            format!("mamba inner={inner} gives a zero head dim"),
        ));
    }

    let groups = if cfg.mamba_n_groups <= 0 {
        1
    } else {
        to_usize(cfg.mamba_n_groups, "mamba_n_groups")?
    };
    if !head_count.is_multiple_of(groups) {
        return Err(shape_err(
            &a_log_name,
            format!("mamba heads={head_count} not divisible by groups={groups}"),
        ));
    }
    let group_size = head_count / groups;
    let conv_channels = conv.rows;
    if conv_channels == 0 {
        return Err(shape_err(
            &conv_name,
            "invalid mamba conv channels".to_string(),
        ));
    }
    let d_state = if cfg.mamba_d_state <= 0 {
        let remaining = conv_channels.checked_sub(inner).ok_or_else(|| {
            shape_err(
                &conv_name,
                format!("mamba conv channels {conv_channels} incompatible with inner={inner}"),
            )
        })?;
        if remaining == 0 || !remaining.is_multiple_of(2 * groups) {
            return Err(shape_err(
                &conv_name,
                format!("mamba conv channels {conv_channels} incompatible with inner={inner}"),
            ));
        }
        let d_state = remaining / (2 * groups);
        if d_state == 0 {
            return Err(shape_err(
                &conv_name,
                "invalid inferred mamba d_state".to_string(),
            ));
        }
        d_state
    } else {
        let d_state = to_usize(cfg.mamba_d_state, "mamba_d_state")?;
        let want_channels = inner
            .checked_add(
                2usize
                    .checked_mul(groups)
                    .and_then(|v| v.checked_mul(d_state))
                    .ok_or_else(|| {
                        shape_err(&conv_name, "mamba channel size overflow".to_string())
                    })?,
            )
            .ok_or_else(|| shape_err(&conv_name, "mamba channel size overflow".to_string()))?;
        if conv_channels != want_channels {
            return Err(shape_err(
                &conv_name,
                format!(
                    "mamba conv channels {conv_channels} incompatible with inner={inner} groups={groups} d_state={d_state}"
                ),
            ));
        }
        d_state
    };

    if cfg.mamba_n_heads > 0 && cfg.mamba_n_heads != head_count as i64 {
        return Err(shape_err(
            &a_log_name,
            format!(
                "mamba head count {head_count} != config mamba_n_heads {}",
                cfg.mamba_n_heads
            ),
        ));
    }
    if cfg.mamba_d_head > 0 && cfg.mamba_d_head != head_dim as i64 {
        return Err(shape_err(
            &out_proj_name,
            format!(
                "mamba head_dim {head_dim} != config mamba_d_head {}",
                cfg.mamba_d_head
            ),
        ));
    }

    let two_groups_dstate = groups
        .checked_mul(d_state)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| shape_err(&in_proj_name, "mamba in_proj size overflow".to_string()))?;
    let d_in_proj = inner
        .checked_mul(2)
        .and_then(|v| v.checked_add(two_groups_dstate))
        .and_then(|v| v.checked_add(head_count))
        .ok_or_else(|| shape_err(&in_proj_name, "mamba in_proj size overflow".to_string()))?;
    if in_proj.rows() != d_in_proj {
        return Err(shape_err(
            &in_proj_name,
            format!(
                "mamba in_proj rows {} incompatible with expected {d_in_proj}",
                in_proj.rows()
            ),
        ));
    }
    let expected_inner = if cfg.mamba_d_ssm > 0 {
        cfg.mamba_d_ssm
    } else {
        (cfg.hidden_size as f64 * cfg.mamba_expand) as i64
    };
    if expected_inner > 0 && expected_inner != inner as i64 {
        return Err(shape_err(
            &out_proj_name,
            format!("inner={inner} does not match {expected_inner}"),
        ));
    }
    if cfg.mamba_d_conv > 0 && cfg.mamba_d_conv != conv.cols as i64 {
        return Err(shape_err(
            &conv_name,
            format!(
                "kernel {} does not match mamba_d_conv {}",
                conv.cols, cfg.mamba_d_conv
            ),
        ));
    }

    let kernel_len = conv.cols;
    if kernel_len < 1 {
        return Err(shape_err(
            &conv_name,
            "invalid mamba conv kernel length".to_string(),
        ));
    }
    let conv_len = (kernel_len - 1)
        .checked_mul(conv_channels)
        .ok_or_else(|| shape_err(&conv_name, "mamba conv state too large".to_string()))?;
    let ssm_len = head_count
        .checked_mul(head_dim)
        .and_then(|n| n.checked_mul(d_state))
        .ok_or_else(|| shape_err(&out_proj_name, "mamba ssm state too large".to_string()))?;

    Ok(Some(MambaLayer {
        controls: cfg.mamba_controls,
        in_proj,
        out_proj,
        conv,
        conv_bias,
        a_log,
        d,
        dt_bias,
        norm,
        inner,
        head_count,
        head_dim,
        d_state,
        groups,
        group_size,
        conv_kernel: kernel_len,
        conv_channels,
        conv_state: vec![0.0; conv_len],
        ssm_state: vec![0.0; ssm_len],
    }))
}

/// Load an MoE layer, generalised over the routed-block layouts: an optional
/// shared expert, per-expert or stacked gate/up storage, the activation the
/// architecture declares and the router's sigmoid.
pub(crate) fn load_moe_layer(
    model: &ModelFile,
    cfg: &HFConfig,
    spec: &ArchSpec,
    layer: usize,
    opts: &LoadOptions,
) -> Result<crate::runtime::MoELayer, LoadError> {
    let names = &spec.names;
    let i = layer as i64;
    if cfg.num_experts <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: num_experts must be positive for a MoE layer"),
        });
    }
    if cfg.moe_intermediate_size <= 0 {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!("layer {layer}: moe_intermediate_size must be positive"),
        });
    }
    let Some(router_fn) = &names.moe_router else {
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: MoE router tensor name is not defined for this architecture"
        )));
    };
    let hidden = to_usize(cfg.hidden_size, "hidden_size")?;
    let num_experts = to_usize(cfg.num_experts, "num_experts")?;
    let moe_intermediate = to_usize(cfg.moe_intermediate_size, "moe_intermediate_size")?;
    let top_k = if cfg.num_experts_per_tok <= 0 {
        1
    } else {
        to_usize(cfg.num_experts_per_tok, "num_experts_per_tok")?
    };
    if top_k > mantle_ops::MAX_TOP_K {
        // Checked before the expert count, so a config that is wide on both
        // reports the limit this build owns rather than the one it does not.
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: num_experts_per_tok {top_k} is above the {} the shared router holds",
            mantle_ops::MAX_TOP_K
        )));
    }
    if top_k > num_experts {
        return Err(LoadError::Shape {
            name: "config".to_string(),
            message: format!(
                "layer {layer}: num_experts_per_tok {top_k} exceeds num_experts {num_experts}"
            ),
        });
    }
    if cfg.n_group > 1 || cfg.topk_group > 1 {
        // Selecting inside a group of groups is a different router, not a flag
        // on this one: the reference masks every group outside the best
        // `topk_group` before its top-k. Ignoring it would pick different
        // experts without failing.
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: group-limited routing (n_group {}, topk_group {}) is not implemented",
            cfg.n_group, cfg.topk_group
        )));
    }
    if !cfg.norm_topk_prob {
        return Err(LoadError::Unsupported(format!(
            "layer {layer}: norm_topk_prob false (unnormalised routed weights) is not implemented"
        )));
    }

    let router_name = router_fn(i);
    let router = load_mat(model, &router_name, true, opts)?;
    if router.rows() != num_experts || router.cols() != hidden {
        return Err(LoadError::Shape {
            name: router_name,
            message: format!(
                "layer {layer}: router shape [{},{}] incompatible with [{num_experts},{hidden}]",
                router.rows(),
                router.cols()
            ),
        });
    }
    let mut expert_bias = LoadedVec {
        name: names
            .moe_expert_bias
            .as_ref()
            .map(|f| f(i))
            .unwrap_or_default(),
        dtype: mcf::DType::F32,
        values: vec![0.0f32; num_experts],
    };
    if let Some(bias_fn) = &names.moe_expert_bias {
        let name = bias_fn(i);
        if model.tensor(&name).is_some() {
            let bias = load_vec(model, &name)?;
            if bias.len() != num_experts {
                return Err(LoadError::Shape {
                    name: bias.name.clone(),
                    message: format!(
                        "layer {layer}: expert_bias len {} incompatible with experts={num_experts}",
                        bias.len()
                    ),
                });
            }
            expert_bias = bias;
        } else if cfg.use_expert_bias {
            // The config turns the selection bias on, so a checkpoint without
            // one would route to the wrong experts.
            return Err(LoadError::MissingTensor { name });
        }
    }

    let shared = match (
        &names.moe_shared_up,
        &names.moe_shared_gate,
        &names.moe_shared_down,
    ) {
        (Some(up_fn), Some(gate_fn), Some(down_fn)) => {
            let shared_intermediate = to_usize(shared_expert_width(cfg)?, "shared expert width")?;
            let shared_up_name = up_fn(i);
            let shared_gate_name = gate_fn(i);
            let shared_down_name = down_fn(i);
            let shared_up = load_mat(model, &shared_up_name, true, opts)?;
            let shared_gate = load_mat(model, &shared_gate_name, true, opts)?;
            let shared_down = load_mat(model, &shared_down_name, true, opts)?;
            for (name, weight) in [
                (&shared_up_name, &shared_up),
                (&shared_gate_name, &shared_gate),
            ] {
                if weight.cols() != hidden || weight.rows() != shared_intermediate {
                    return Err(LoadError::Shape {
                        name: name.clone(),
                        message: format!(
                            "layer {layer}: shared expert shape [{},{}] incompatible with [{shared_intermediate},{hidden}]",
                            weight.rows(),
                            weight.cols()
                        ),
                    });
                }
            }
            if shared_down.rows() != hidden || shared_down.cols() != shared_intermediate {
                return Err(LoadError::Shape {
                    name: shared_down_name,
                    message: format!(
                        "layer {layer}: shared down shape [{},{}] incompatible with [{hidden},{shared_intermediate}]",
                        shared_down.rows(),
                        shared_down.cols()
                    ),
                });
            }
            let output_gate = match &names.moe_shared_output_gate {
                Some(name_fn) => {
                    let name = name_fn(i);
                    let weight = load_mat(model, &name, true, opts)?;
                    if weight.rows() != 1 || weight.cols() != hidden {
                        return Err(LoadError::Shape {
                            name,
                            message: format!(
                                "layer {layer}: shared output gate shape [{},{}] incompatible with [1,{hidden}]",
                                weight.rows(),
                                weight.cols()
                            ),
                        });
                    }
                    Some(weight)
                }
                None => None,
            };
            Some(MoEShared {
                up: shared_up,
                gate: shared_gate,
                down: shared_down,
                intermediate: shared_intermediate,
                output_gate,
            })
        }
        (None, None, None) => None,
        _ => {
            return Err(LoadError::Unsupported(format!(
                "layer {layer}: a shared expert needs all three tensor names"
            )));
        }
    };

    let layout = if spec.name == "minicpmo" {
        let stacked = names
            .moe_experts_gate_up
            .as_ref()
            .is_some_and(|f| model.tensor(&f(i)).is_some())
            || names
                .moe_experts_down
                .as_ref()
                .is_some_and(|f| model.tensor(&f(i)).is_some());
        let separate = names
            .moe_expert_gate
            .as_ref()
            .is_some_and(|f| model.tensor(&f(i, 0)).is_some())
            || names
                .moe_expert_up
                .as_ref()
                .is_some_and(|f| model.tensor(&f(i, 0)).is_some())
            || names
                .moe_expert_down
                .as_ref()
                .is_some_and(|f| model.tensor(&f(i, 0)).is_some());
        match (stacked, separate) {
            (true, false) => MoEExpertLayout::StackedHalves,
            (false, true) => MoEExpertLayout::Separate,
            (true, true) => {
                return Err(LoadError::Unsupported(format!(
                    "layer {layer}: MiniCPM-o carries both stacked and per-expert MoE tensors"
                )));
            }
            (false, false) => {
                return Err(LoadError::MissingTensor {
                    name: format!(
                        "layer {layer}: llm.model.layers.{layer}.mlp.experts.gate_up_proj or experts.0.gate_proj.weight"
                    ),
                });
            }
        }
    } else {
        spec.moe_expert_layout
    };
    let experts = match layout {
        MoEExpertLayout::Separate => {
            let (Some(up_fn), Some(gate_fn), Some(down_fn)) = (
                &names.moe_expert_up,
                &names.moe_expert_gate,
                &names.moe_expert_down,
            ) else {
                return Err(LoadError::Unsupported(format!(
                    "layer {layer}: per-expert MoE tensor names are not defined"
                )));
            };
            let mut experts = Vec::with_capacity(num_experts);
            for expert in 0..num_experts {
                let up_name = up_fn(i, expert as i64);
                let gate_name = gate_fn(i, expert as i64);
                let down_name = down_fn(i, expert as i64);
                let up = load_mat(model, &up_name, true, opts)?;
                let gate = load_mat(model, &gate_name, true, opts)?;
                let down = load_mat(model, &down_name, true, opts)?;
                for (name, weight) in [(&up_name, &up), (&gate_name, &gate)] {
                    if weight.cols() != hidden || weight.rows() != moe_intermediate {
                        return Err(LoadError::Shape {
                            name: name.clone(),
                            message: format!(
                                "layer {layer} expert {expert}: shape [{},{}] incompatible with [{moe_intermediate},{hidden}]",
                                weight.rows(),
                                weight.cols()
                            ),
                        });
                    }
                }
                if down.rows() != hidden || down.cols() != moe_intermediate {
                    return Err(LoadError::Shape {
                        name: down_name,
                        message: format!(
                            "layer {layer} expert {expert}: down shape [{},{}] incompatible with [{hidden},{moe_intermediate}]",
                            down.rows(),
                            down.cols()
                        ),
                    });
                }
                experts.push(MoEExpert { up, gate, down });
            }
            MoEExperts::Separate(experts)
        }
        layout @ (MoEExpertLayout::Interleaved | MoEExpertLayout::StackedHalves) => {
            let (Some(gate_up_fn), Some(down_fn)) =
                (&names.moe_experts_gate_up, &names.moe_experts_down)
            else {
                return Err(LoadError::Unsupported(format!(
                    "layer {layer}: stacked MoE tensor names are not defined"
                )));
            };
            let gate_up_name = gate_up_fn(i);
            let down_name = down_fn(i);
            let gate_up_rows = moe_intermediate
                .checked_mul(2)
                .ok_or_else(|| LoadError::Shape {
                    name: gate_up_name.clone(),
                    message: "gate/up row count overflow".to_string(),
                })?;
            let gate_up =
                load_stacked_mat(model, &gate_up_name, [num_experts, gate_up_rows, hidden])?;
            let down =
                load_stacked_mat(model, &down_name, [num_experts, hidden, moe_intermediate])?;
            MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up_name,
                down_name,
                gate_up,
                down,
                experts: num_experts,
                intermediate: moe_intermediate,
                rows: if layout == MoEExpertLayout::StackedHalves {
                    StackedRows::Halves
                } else {
                    StackedRows::Interleaved
                },
            }))
        }
    };

    let activation = match spec.moe_activation {
        MoEActivationKind::ClampedRelu2 => {
            return Err(LoadError::Unsupported(format!(
                "layer {layer}: ungated ReLU² experts cannot use the gated MoE path"
            )));
        }
        MoEActivationKind::Silu => MoEActivation::Silu,
        MoEActivationKind::SoftcappedSwiglu => {
            let gate_cap = cfg.mlp_gate_softcap as f32;
            let up_cap = cfg.mlp_up_softcap as f32;
            if !gate_cap.is_finite() || gate_cap == 0.0 || !up_cap.is_finite() || up_cap == 0.0 {
                return Err(LoadError::Shape {
                    name: "config".to_string(),
                    message: format!(
                        "layer {layer}: softcapped SwiGLU needs finite non-zero caps, got {gate_cap} and {up_cap}"
                    ),
                });
            }
            MoEActivation::SoftcappedSwiglu { gate_cap, up_cap }
        }
    };
    let router_score = match spec.moe_router_score {
        RouterScoreKind::FastSigmoid => mantle_ops::RouterScore::FastSigmoid,
        RouterScoreKind::ExactSigmoid => mantle_ops::RouterScore::ExactSigmoid,
        RouterScoreKind::Softmax => mantle_ops::RouterScore::Softmax,
    };
    let route_scale = if cfg.route_scale == 0.0 {
        1.0
    } else {
        cfg.route_scale as f32
    };
    Ok(crate::runtime::MoELayer {
        router,
        expert_bias,
        shared,
        experts,
        activation,
        router_score,
        top_k,
        route_scale,
        norm_eps: spec.moe_router_norm_eps,
    })
}

/// A stacked expert payload (`[experts, rows, cols]`), either a flattened
/// dense matrix, a zero-copy native `NVFP4`/`MXFP8` block view, or a
/// row-coded quantised (`nq4`/`tq`) stack.
fn load_stacked_mat(
    model: &ModelFile,
    name: &str,
    want: [usize; 3],
) -> Result<StackedMat, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    if entry.shape.as_slice() != want.as_slice() {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("has shape {:?}, expected {want:?}", entry.shape),
        });
    }
    match entry.dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            Ok(StackedMat::Dense(Mat::from_model_flattened(model, name)?))
        }
        DType::NVFP4 | DType::MXFP8 | DType::MXFP4 => Ok(StackedMat::Native(
            NativeExpertMat::from_model(model, name, want)?,
        )),
        dtype if is_stacked_quant_dtype(dtype) => {
            Ok(StackedMat::Quant(Mat::from_model_flattened(model, name)?))
        }
        other => Err(LoadError::Unsupported(format!(
            "{name}: stacked expert dtype {other} is outside the stacked slice"
        ))),
    }
}

/// A shape or consistency error naming the tensor or config block it is about.
pub(crate) fn invalid(name: &str, message: &str) -> LoadError {
    LoadError::Shape {
        name: name.to_string(),
        message: message.to_string(),
    }
}

/// Checks a decoded 1-D tensor against the length the config declares.
pub(crate) fn expect_len(vec: &LoadedVec, want: usize, name: &str) -> Result<(), LoadError> {
    if vec.len() != want {
        return Err(invalid(name, &format!("{} values, want {want}", vec.len())));
    }
    Ok(())
}

/// Checks a loaded matrix against the shape the config declares.
pub(crate) fn expect_shaped(
    weight: &Weight,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<(), LoadError> {
    if weight.rows() != rows || weight.cols() != cols {
        return Err(invalid(
            name,
            &format!(
                "shape [{} {}], want [{rows} {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    Ok(())
}

fn load_validated_mat(model: &ModelFile, name: &str) -> Result<Mat, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let (rows, cols) = entry.rows_cols().map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    if rows == 0 || cols == 0 {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("invalid shape {:?}", entry.shape),
        });
    }
    let dtype = entry.dtype;
    let payload_len = usize::try_from(entry.len).map_err(|_| LoadError::Shape {
        name: name.to_string(),
        message: "payload too large".to_string(),
    })?;

    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => {
            let elem = element_size(dtype).ok_or_else(|| LoadError::Shape {
                name: name.to_string(),
                message: format!("unsupported dtype {dtype}"),
            })?;
            let want = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(|| LoadError::Shape {
                    name: name.to_string(),
                    message: "size overflow".to_string(),
                })?;
            if payload_len != want {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: format!("payload {payload_len} bytes, matrix needs {want}"),
                });
            }
            Ok(Mat::from_model(model, name)?)
        }
        other if other.requires_aligned64() => {
            let shape = entry
                .shape
                .iter()
                .map(|&dim| dim as u64)
                .collect::<Vec<_>>();
            let want = mcf::quant_payload_size(&shape, other).map_err(|err| LoadError::Quant {
                name: name.to_string(),
                message: err.to_string(),
            })?;
            if usize::try_from(want).ok() != Some(payload_len) {
                return Err(LoadError::Quant {
                    name: name.to_string(),
                    message: format!("payload {payload_len} bytes, layout wants {want}"),
                });
            }
            Ok(Mat::from_model_raw(model, name)?)
        }
        other => Err(LoadError::Unsupported(format!(
            "{name}: dtype {other} is outside the dense slice"
        ))),
    }
}

/// Loads a matrix without building any repacked or int8-cached copy in host RAM,
/// so large row-indexed tables (such as n-gram PLE shards) stay mmap'd.
pub(crate) fn load_raw_weight(model: &ModelFile, name: &str) -> Result<Weight, LoadError> {
    let mat = load_validated_mat(model, name)?;
    match mat.dtype {
        DType::F32 | DType::BF16 | DType::F16 => Ok(Weight::Dense {
            name: name.to_string(),
            mat,
        }),
        other if other.requires_aligned64() && !matches!(other, DType::NVFP4 | DType::MXFP8) => {
            Ok(Weight::QuantRaw {
                name: name.to_string(),
                mat,
            })
        }
        other => Err(LoadError::Unsupported(format!(
            "{name}: dtype {other} is not supported as a raw embedding weight"
        ))),
    }
}

pub(crate) fn load_mat(
    model: &ModelFile,
    name: &str,
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Weight, LoadError> {
    let mat = load_validated_mat(model, name)?;
    let key = model.tensor(name).map(|entry| QuantCacheKey {
        shard: entry.shard,
        offset: entry.offset,
        len: entry.len,
        dtype: mat.dtype,
        rows: mat.rows,
        cols: mat.cols,
    });
    weight_from_mat_with_pool(name, mat, allow_repack, opts, key.map(|k| (model, k)))
}

pub(crate) fn load_conv_as_mat(
    model: &ModelFile,
    name: &str,
    expected_shape: &[usize],
    opts: &LoadOptions,
) -> Result<Weight, LoadError> {
    let mat = Mat::from_model_conv_as_mat(model, name, expected_shape)?;
    weight_from_mat(name, mat, false, opts)
}

/// Wraps a matrix in the [`Weight`] variant the forward reads, building the
/// int8 cache or the packed 4-bit repack exactly as a load would.
///
/// The loader calls this for every matrix it reads; a caller that swaps an
/// in-memory candidate into a loaded model calls it too, so the candidate runs
/// on the same kernels a container with that dtype would.
pub fn weight_from_mat(
    name: &str,
    mat: Mat,
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Weight, LoadError> {
    weight_from_mat_with_pool(name, mat, allow_repack, opts, None)
}

fn weight_from_mat_with_pool(
    name: &str,
    mat: Mat,
    allow_repack: bool,
    opts: &LoadOptions,
    pool: Option<(&ModelFile, QuantCacheKey)>,
) -> Result<Weight, LoadError> {
    let (rows, cols) = (mat.rows, mat.cols);
    match mat.dtype {
        DType::F32 | DType::BF16 | DType::F16 => Ok(Weight::Dense {
            name: name.to_string(),
            mat,
        }),
        other if other.requires_aligned64() => {
            let quant = QuantMat {
                rows,
                cols,
                dtype: other,
                raw: mat.raw(),
                cache: None,
                packed4x8: None,
            };
            if quant_cache_wanted(other, opts) {
                let build = || {
                    build_quant_cache(&quant).map_err(|message| LoadError::Quant {
                        name: name.to_string(),
                        message,
                    })
                };
                let cache = match pool {
                    Some((model, key)) => model.shared_quant_cache(key, build)?,
                    None => Arc::new(build()?),
                };
                Ok(Weight::Quant {
                    name: name.to_string(),
                    mat,
                    cache,
                })
            } else if allow_repack && packed4x8_wanted(other, rows, cols, opts) {
                let build = || {
                    build_packed4x8(&quant).map_err(|message| LoadError::Quant {
                        name: name.to_string(),
                        message,
                    })
                };
                let packed = match pool {
                    Some((model, key)) => model.shared_packed4(key, build)?,
                    None => Arc::new(build()?),
                };
                Ok(Weight::Packed4 {
                    name: name.to_string(),
                    mat,
                    packed,
                })
            } else {
                Ok(Weight::QuantRaw {
                    name: name.to_string(),
                    mat,
                })
            }
        }
        other => Err(LoadError::Unsupported(format!(
            "{name}: dtype {other} is outside the dense slice"
        ))),
    }
}

/// Every quantized dtype without a direct raw kernel builds the resident int8
/// cache (`q8` skips it unless [`LoadOptions::cache_q8`] is set; packed 4-bit,
/// `k6`, `nq4`, `tq` and `tc` read directly from the mapping).
fn quant_cache_wanted(dtype: DType, opts: &LoadOptions) -> bool {
    opts.build_quant_cache
        && !is_packed4_dtype(dtype)
        && dtype != DType::K6
        && !dtype.is_nq()
        && !dtype.is_tq()
        && !dtype.is_tc()
        && !dtype.is_aq()
        && (dtype != DType::Q8 || opts.cache_q8)
}

/// Whether packed 4x8 repack is wanted for this weight, including the AVX2
/// host check.
fn packed4x8_wanted(dtype: DType, rows: usize, cols: usize, opts: &LoadOptions) -> bool {
    cpu::features().avx2
        && opts.build_quant_cache
        && is_packed4_dtype(dtype)
        && rows >= 8
        && cols > 0
        && cols.is_multiple_of(32)
}

fn load_mat_candidates(
    model: &ModelFile,
    candidates: &[String],
    allow_repack: bool,
    opts: &LoadOptions,
) -> Result<Option<Weight>, LoadError> {
    for name in candidates {
        if name.is_empty() || model.tensor(name).is_none() {
            continue;
        }
        return load_mat(model, name, allow_repack, opts).map(Some);
    }
    Ok(None)
}

pub(crate) fn load_vec(model: &ModelFile, name: &str) -> Result<LoadedVec, LoadError> {
    load_dense_f32_checked(model, name, None)
}

pub(crate) fn load_f32_table(
    model: &ModelFile,
    name: &str,
    expected_shape: &[usize],
) -> Result<LoadedVec, LoadError> {
    load_dense_f32_checked(model, name, Some(expected_shape))
}

fn load_dense_f32_checked(
    model: &ModelFile,
    name: &str,
    expected_shape: Option<&[usize]>,
) -> Result<LoadedVec, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let count = match expected_shape {
        None => {
            if entry.shape.len() != 1 {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: "expected 1D tensor".to_string(),
                });
            }
            entry.shape[0]
        }
        Some(want_shape) => {
            if entry.shape != want_shape {
                return Err(LoadError::Shape {
                    name: name.to_string(),
                    message: format!("shape {:?}, expected {want_shape:?}", entry.shape),
                });
            }
            entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| LoadError::Shape {
                    name: name.to_string(),
                    message: "element count overflow".to_string(),
                })?
        }
    };
    let dtype = entry.dtype;
    let elem = match dtype {
        DType::F32 => 4,
        DType::BF16 | DType::F16 => 2,
        other => {
            return Err(LoadError::Unsupported(format!(
                "{name}: dtype {other} is not a decodable vector"
            )));
        }
    };
    let want = count.checked_mul(elem).ok_or_else(|| LoadError::Shape {
        name: name.to_string(),
        message: "size overflow".to_string(),
    })?;
    let payload_len = usize::try_from(entry.len).map_err(|_| LoadError::Shape {
        name: name.to_string(),
        message: "payload too large".to_string(),
    })?;
    if payload_len != want {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("payload {payload_len} bytes, tensor needs {want}"),
        });
    }
    let values = model.read_f32(name)?;
    if values.len() != count {
        return Err(LoadError::Shape {
            name: name.to_string(),
            message: format!("{} values, expected {count}", values.len()),
        });
    }
    Ok(LoadedVec {
        name: name.to_string(),
        dtype,
        values,
    })
}

fn resolve_mrope(
    cfg: &HFConfig,
    rope_inv_freq: &[f64],
    layers: &[Layer],
) -> Result<Option<mantle_ops::rope::MropeSpec>, LoadError> {
    let spec = cfg
        .rope_parameters
        .as_ref()
        .filter(|rp| !rp.mrope_section.is_empty())
        .or_else(|| {
            cfg.rope_parameters_by_type
                .as_ref()
                .and_then(|by_type| by_type.get("full_attention"))
                .filter(|rp| !rp.mrope_section.is_empty())
        })
        .map(|rp| (rp.mrope_section.as_slice(), rp.mrope_interleaved))
        .or_else(|| {
            cfg.rope_scaling
                .as_ref()
                .filter(|rs| !rs.mrope_section.is_empty())
                .map(|rs| (rs.mrope_section.as_slice(), rs.mrope_interleaved))
        });
    let Some((mrope_section, mrope_interleaved)) = spec else {
        return Ok(None);
    };
    let mut sections = Vec::with_capacity(mrope_section.len());
    for &entry in mrope_section {
        if entry <= 0 {
            return Err(invalid(
                "rope_parameters",
                &format!("mrope_section entry {entry} must be positive"),
            ));
        }
        sections.push(to_usize(entry, "mrope_section")?);
    }
    let half = rope_inv_freq.len();
    for (idx, layer) in layers.iter().enumerate() {
        if layer.attn_type == "full_attention"
            && let Some(freq) = &layer.rope_inv_freq
            && freq.len() != half
        {
            return Err(invalid(
                "rope_parameters",
                &format!(
                    "layer {idx} full_attention rotary half {} does not match model rotary half {half}",
                    freq.len()
                ),
            ));
        }
    }
    mantle_ops::rope::MropeSpec::from_sections(&sections, mrope_interleaved, half)
        .map(Some)
        .map_err(|msg| invalid("rope_parameters", &msg))
}

fn load_vec_candidates(
    model: &ModelFile,
    candidates: &[String],
) -> Result<Option<LoadedVec>, LoadError> {
    for name in candidates {
        if name.is_empty() || model.tensor(name).is_none() {
            continue;
        }
        return load_vec(model, name).map(Some);
    }
    Ok(None)
}

/// Resolve the instance-level RoPE vectors, port of `updateInstanceRoPE`.
fn instance_rope(cfg: &ModelConfig) -> (Vec<f64>, f32, Option<Vec<f64>>, f32) {
    let mut head_dim = cfg.head_dim;
    if head_dim == 0 {
        head_dim = cfg
            .embedding_length
            .checked_div(cfg.head_count)
            .unwrap_or(0);
    }
    let mut rotary_dim = cfg.rotary_dim;
    if rotary_dim == 0 || rotary_dim > head_dim {
        rotary_dim = head_dim;
    }
    if !rotary_dim.is_multiple_of(2) {
        rotary_dim -= 1;
    }
    if rotary_dim == 0 {
        rotary_dim = head_dim;
    }

    // `rope_scaling` stretches the global base only; the local base keeps
    // its own frequencies, as Gemma 3's sliding layers do in HF.
    let calc = |base: f64, scaling: Option<&mantle_model::RopeScaling>| -> (Vec<f64>, f32) {
        let base = if base <= 0.0 { 10_000.0 } else { base };
        let mut inv_freq = vec![0.0; rotary_dim / 2];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            let power = (2 * i) as f64 / rotary_dim as f64;
            *slot = 1.0 / base.powf(power);
        }
        let mut attn_scale = 1.0f64;
        if let Some(scaling) = scaling {
            attn_scale = mantle_model::apply_rope_scaling(
                &mut inv_freq,
                base,
                cfg.context_length as i64,
                Some(scaling),
            );
        }
        (inv_freq, attn_scale as f32)
    };

    let (inv_freq, attn_scale) = calc(cfg.rope_freq_base, cfg.rope_scaling.as_ref());
    // A local base equal to the global one means the config declared none,
    // and then sliding layers share the global (scaled) vector, as in HF.
    if cfg.rope_freq_base_local == 0.0 || cfg.rope_freq_base_local == cfg.rope_freq_base {
        (inv_freq, attn_scale, None, attn_scale)
    } else {
        let (local_freq, local_scale) = calc(cfg.rope_freq_base_local, None);
        (inv_freq, attn_scale, Some(local_freq), local_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[cfg(feature = "full-parity")]
    fn model_dir() -> PathBuf {
        PathBuf::from(std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".into()))
    }

    fn bits64(value: f64) -> String {
        format!("0x{:016x}", value.to_bits())
    }

    /// The committed LFM2-MoE fixture, whose routed layers all carry a bias.
    fn tiny_lfm2_moe() -> OpenedContainer {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/lfm2_moe/tiny-model/tiny.mcf");
        open_container(&path).expect("open the tiny LFM2-MoE container")
    }

    /// A config that turns the selection bias on makes the bias tensor
    /// mandatory: routing without it selects different experts.
    #[test]
    fn lfm2_moe_requires_the_expert_bias_when_the_config_asks_for_it() {
        let opened = tiny_lfm2_moe();
        let mut spec = opened.spec.clone();
        spec.names.moe_expert_bias = Some(std::sync::Arc::new(|layer: i64| {
            format!("model.layers.{layer}.feed_forward.absent_bias")
        }));
        let opts = LoadOptions::default();

        let mut cfg = opened.config.clone();
        cfg.use_expert_bias = true;
        let error = match load_moe_layer(&opened.model, &cfg, &spec, 1, &opts) {
            Ok(_) => panic!("a missing bias must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, LoadError::MissingTensor { .. }),
            "unexpected error: {error}"
        );

        // Without the flag the block keeps the zero-bias fallback.
        cfg.use_expert_bias = false;
        let block = load_moe_layer(&opened.model, &cfg, &spec, 1, &opts).expect("block");
        assert_eq!(block.expert_bias.values, vec![0.0; block.expert_bias.len()]);
    }

    #[test]
    fn lfm2_moe_refuses_unnormalised_router_weights() {
        let opened = tiny_lfm2_moe();
        let mut cfg = opened.config.clone();
        cfg.norm_topk_prob = false;
        let error = match load_moe_layer(
            &opened.model,
            &cfg,
            &opened.spec,
            1,
            &LoadOptions::default(),
        ) {
            Ok(_) => panic!("norm_topk_prob false must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, LoadError::Unsupported(_)),
            "unexpected error: {error}"
        );
    }

    #[cfg(feature = "full-parity")]
    fn load(file: &str) -> Option<Instance> {
        let path = model_dir().join(file);
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return None;
        }
        Some(load_model(&path, 0, &LoadOptions::default()).expect("load model"))
    }

    /// A q8 model must not carry a second private copy of its weights: the
    /// decode kernel reads the on-disk blocks unless the caller asks for the
    /// resident one.
    #[test]
    #[cfg(feature = "full-parity")]
    fn q8_weights_stay_in_the_mapping() {
        let path = model_dir().join("LFM3-1.7B.q8.mcf");
        if !path.exists() {
            mantle_testkit::skip!("skip: {} not present", path.display());
            return;
        }
        let on_disk = load_model(&path, 0, &LoadOptions::default()).expect("load on disk");
        let mut raw = 0usize;
        let mut cached = 0usize;
        for layer in &on_disk.layers {
            for weight in [
                layer.ffn_gate.as_ref(),
                layer.ffn_up.as_ref(),
                layer.ffn_down.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                if matches!(weight.mat().dtype, DType::Q8) {
                    match weight {
                        Weight::QuantRaw { .. } => raw += 1,
                        Weight::Quant { .. } => cached += 1,
                        _ => {}
                    }
                }
            }
        }
        assert!(
            raw > 0,
            "a q8 fixture should load at least one raw q8 weight"
        );
        assert_eq!(cached, 0, "q8 must not build the resident int8 cache");

        let options = LoadOptions {
            cache_q8: true,
            ..LoadOptions::default()
        };
        let resident = load_model(&path, 0, &options).expect("load resident");
        let mut resident_cached = 0usize;
        for layer in &resident.layers {
            for weight in [
                layer.ffn_gate.as_ref(),
                layer.ffn_up.as_ref(),
                layer.ffn_down.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                if weight.quant_cache().is_some() {
                    resident_cached += 1;
                }
            }
        }
        assert_eq!(
            resident_cached, raw,
            "the opt-in must cache every q8 weight"
        );
    }

    #[test]
    fn an_untied_config_refuses_the_embedding_as_output() {
        let candidates = vec!["lm_head.weight".to_string(), "embed.weight".to_string()];
        let refused = check_untied_output(Some(false), "embed.weight", "embed.weight", &candidates)
            .expect_err("untied config resolved to the embeddings");
        assert!(refused.to_string().contains("lm_head.weight"), "{refused}");
        assert!(
            !refused
                .to_string()
                .contains("[\"lm_head.weight\", \"embed.weight\"]")
        );
        for tie in [Some(true), None] {
            check_untied_output(tie, "embed.weight", "embed.weight", &candidates)
                .expect("tied or unstated configs may share the matrix");
        }
        check_untied_output(Some(false), "embed.weight", "lm_head.weight", &candidates)
            .expect("a separate head is what an untied config wants");
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn loads_qwen3_bf16_dense_tensors() {
        let Some(instance) = load("Qwen3-0.6B.mcf") else {
            return;
        };
        assert_eq!(instance.config.arch, "qwen3");
        assert_eq!(instance.layers.len(), 28);
        assert_eq!(instance.max_context, 40960);
        assert_eq!(instance.config.head_count, 16);
        assert_eq!(instance.config.head_dim, 128);
        assert_eq!(instance.max_head_kv, 8);
        assert_eq!(instance.embeddings.name(), "model.embed_tokens.weight");
        assert_eq!(instance.output.name(), "lm_head.weight");
        let layer = &instance.layers[0];
        let wq = layer.wq.as_ref().expect("q_proj");
        assert_eq!(wq.name(), "model.layers.0.self_attn.q_proj.weight");
        assert_eq!((wq.rows(), wq.cols()), (2048, 1024));
        assert!(layer.attn_q_norm.is_some());
        assert!(layer.attn_k_norm.is_some());
        assert!(layer.attn_cache.kv_stride() == 1024);
        // bf16 weights carry no load-time cache.
        assert!(wq.quant_cache().is_none());
        assert!(wq.packed4().is_none());
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn qwen3_k4_builds_packed4_but_not_int8_caches() {
        // The eight-row repack is a load-time cache for the AVX2 kernels and is
        // never built elsewhere.
        if !cpu::features().avx2 {
            return;
        }
        let Some(instance) = load("Qwen3-0.6B.k4.mcf") else {
            return;
        };
        let layer = &instance.layers[0];
        let wq = layer.wq.as_ref().expect("q_proj");
        assert_eq!(format!("{}", wq.mat().dtype), "k4");
        assert!(wq.quant_cache().is_none());
        let packed = wq.packed4().expect("q_proj packed4");
        assert_eq!(packed.groups, 256);
        assert_eq!(packed.blocks_per_row, 32);
        // The embedding is loaded with allowRepack == false: raw payload only.
        assert!(instance.embeddings.packed4().is_none());
        assert!(instance.embeddings.quant_cache().is_none());
    }

    #[test]
    #[cfg(feature = "full-parity")]
    fn minicpm5_k4m_reads_k6_raw_and_builds_repack_for_k4() {
        let Some(instance) = load("MiniCPM5-2B.k4m.mcf") else {
            return;
        };
        assert_eq!(instance.config.arch, "llama");
        assert_eq!(instance.layers.len(), 42);
        assert_eq!(instance.max_context, 131072);
        assert_eq!(instance.max_head_kv, 2);
        let layer = &instance.layers[0];
        assert_eq!(
            format!("{}", layer.wv.as_ref().expect("wv").mat().dtype),
            "k6"
        );
        assert!(layer.wv.as_ref().expect("wv").quant_cache().is_none());
        assert!(
            layer
                .ffn_down
                .as_ref()
                .expect("down")
                .quant_cache()
                .is_none()
        );
        assert!(layer.ffn_gate.as_ref().expect("gate").packed4().is_some());
        // The lm_head is k6, so it also reads straight from the mapping.
        assert_eq!(format!("{}", instance.output.mat().dtype), "k6");
        assert!(instance.output.quant_cache().is_none());
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn missing_tensor_error_names_the_tensor() {
        let Some(instance) = load("Qwen3-0.6B.mcf") else {
            return;
        };
        let path = model_dir().join("Qwen3-0.6B.mcf");
        let model = ModelFile::map(&path).expect("map model");
        let err = load_mat(&model, "model.nope.weight", false, &LoadOptions::default())
            .expect_err("missing tensor must fail");
        match err {
            LoadError::MissingTensor { name } => assert_eq!(name, "model.nope.weight"),
            other => panic!("unexpected error: {other}"),
        }
        // Keep the loaded instance alive so the mapping stays mapped while the
        // second mapping is opened and used.
        assert_eq!(instance.layers.len(), 28);
    }

    #[test]
    fn unsupported_architecture_is_typed() {
        let spec = ArchSpec {
            name: "gemma3n_text".to_string(),
            ..ArchSpec::default()
        };
        assert!(matches!(
            ensure_supported_arch(&spec, &HFConfig::default()),
            Err(LoadError::Unsupported(_))
        ));
        let ok = ArchSpec {
            name: "llama".to_string(),
            ..ArchSpec::default()
        };
        assert!(ensure_supported_arch(&ok, &HFConfig::default()).is_ok());
    }

    #[test]
    fn non_attention_layer_types_are_rejected() {
        assert!(is_non_attention_layer_type("linear_attention"));
        assert!(is_non_attention_layer_type("conv"));
        assert!(is_non_attention_layer_type("mlp"));
        assert!(!is_non_attention_layer_type("full_attention"));
        assert!(!is_non_attention_layer_type("sliding_attention"));
    }

    fn test_model_config() -> ModelConfig {
        ModelConfig {
            arch: "test".to_string(),
            block_count: 2,
            embedding_length: 1024,
            ffn_length: 3072,
            head_count: 16,
            head_dim: 128,
            rotary_dim: 128,
            head_count_kv: vec![8, 8],
            rms_epsilon: 1e-6,
            post_norm_eps: 0.0,
            rope_freq_base: 1_000_000.0,
            rope_freq_base_local: 1_000_000.0,
            rope_scaling: None,
            context_length: 40960,
            vocab_size: 151936,
            sliding_window: 0,
            block_residual_layers: 0,
            loop_layer_start: 0,
            loop_layer_end: 0,
            loop_passes_max: 0,
            qk_l2_clip_threshold: 0.0,
            rel_l2_clip_threshold: 0.0,
            log_scaling_alpha: 0.0,
            log_scaling_n_floor: 0,
            d_rel: 0,
            unpadded_vocab_size: 0,
            layer_types: Vec::new(),
            attention_bias: false,
            hidden_act: String::new(),
            cache_type: KvDtype::F32,
            embedding_multiplier: 0.0,
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            residual_scale: 1.0,
            attention_in_multiplier: 0.0,
            attention_out_multiplier: 0.0,
            ssm_in_multiplier: 0.0,
            ssm_out_multiplier: 0.0,
            mamba_rms_norm: false,
            mamba_norm_before_gate: false,
            time_step_min: 0.0,
            time_step_max: 0.0,
            time_step_floor: 0.0,
            mamba_inner: 0,
            mamba_head_count: 0,
            mamba_head_dim: 0,
            mamba_d_state: 0,
            mamba_groups: 0,
            mamba_conv_channels: 0,
            mamba_conv_kernel: 0,
            mtp_config: None,
            single_forward: None,
            latent_loop: None,
            mistral5: None,
        }
    }

    #[test]
    fn instance_rope_matches_one_over_sqrt_scale_and_known_frequencies() {
        let config = test_model_config();
        let (inv, scale, local, local_scale) = instance_rope(&config);
        assert_eq!(inv.len(), 64);
        assert_eq!(scale.to_bits(), 1.0f32.to_bits());
        assert!(local.is_none());
        assert_eq!(local_scale.to_bits(), 1.0f32.to_bits());
        // Qwen3-0.6B's loader fixture pins these bits.
        assert_eq!(bits64(inv[0]), "0x3ff0000000000000");
        let expected_last = 1.0 / 1_000_000f64.powf(126.0 / 128.0);
        assert_eq!(inv[63].to_bits(), expected_last.to_bits());
    }

    /// `rope_scaling` stretches the global vector and leaves the local one at
    /// its own base.
    #[test]
    fn instance_rope_scales_the_global_base_only() {
        let mut config = test_model_config();
        config.rope_freq_base_local = 10_000.0;
        config.rope_scaling = Some(mantle_model::RopeScaling {
            type_field: "linear".to_string(),
            factor: 8.0,
            attention_factor: 1.0,
            ..mantle_model::RopeScaling::default()
        });
        let (inv, _, local, local_scale) = instance_rope(&config);
        let local = local.expect("distinct local base");
        let base = |theta: f64, i: usize| 1.0 / theta.powf((2 * i) as f64 / 128.0);
        for i in 0..64 {
            assert_eq!(
                inv[i].to_bits(),
                (base(1e6, i) / 8.0).to_bits(),
                "global[{i}]"
            );
            assert_eq!(local[i].to_bits(), base(1e4, i).to_bits(), "local[{i}]");
        }
        assert_eq!(local_scale.to_bits(), 1.0f32.to_bits());
    }

    /// The tiny Inkling container loads through the shared loader and lands
    /// in the shared `Instance`/`Layer` fields.
    /// A native expert payload reaches the forward as BF16 rows in
    /// Native stacked experts stay in their compound `NVFP4`/`MXFP8` layout
    /// without expanding to BF16, and `expert_slices(e)` isolates expert `e`'s
    /// codes, scales, and factor.
    #[test]
    fn native_experts_load_zero_copy_with_per_expert_slices() {
        const EXPERTS: usize = 2;
        const ROWS: usize = 2;
        const COLS: usize = 32;
        let shape = [EXPERTS as u64, ROWS as u64, COLS as u64];
        for (format, dtype) in [
            (mcf::ExpertFormat::NvFp4, DType::NVFP4),
            (mcf::ExpertFormat::MxFp8, DType::MXFP8),
            (mcf::ExpertFormat::MxFp4, DType::MXFP4),
        ] {
            let (codes, scales) = match format {
                mcf::ExpertFormat::NvFp4 => (
                    vec![0x31u8; EXPERTS * ROWS * COLS / 2],
                    vec![0x38u8; EXPERTS * ROWS * COLS / 16],
                ),
                mcf::ExpertFormat::MxFp8 => (
                    vec![0x40u8; EXPERTS * ROWS * COLS],
                    vec![0x7fu8; EXPERTS * ROWS * COLS / 32],
                ),
                mcf::ExpertFormat::MxFp4 => (
                    vec![0x31u8; EXPERTS * ROWS * COLS / 2],
                    vec![0x7fu8; EXPERTS * ROWS * COLS / 32],
                ),
            };
            let build = |factors: [f32; EXPERTS]| {
                let payload = mcf::encode_native_experts(
                    format,
                    &shape,
                    &codes,
                    &scales,
                    match format {
                        mcf::ExpertFormat::NvFp4 => Some(factors.as_slice()),
                        mcf::ExpertFormat::MxFp8 | mcf::ExpertFormat::MxFp4 => None,
                    },
                )
                .expect("encode native experts");
                NativeExpertMat::from_owned(dtype, [EXPERTS, ROWS, COLS], payload)
                    .expect("native expert mat")
            };

            let both_one = build([1.0, 1.0]);
            assert_eq!(both_one.dtype, dtype);
            assert_eq!(both_one.layout.experts, EXPERTS);
            assert_eq!(both_one.layout.rows, ROWS);
            assert_eq!(both_one.layout.cols, COLS);
            let (c0, s0, f0) = both_one.expert_slices(0).expect("expert 0");
            let (c1, s1, f1) = both_one.expert_slices(1).expect("expert 1");
            assert!(both_one.expert_slices(2).is_none());
            assert_eq!(c0.len(), codes.len() / EXPERTS);
            assert_eq!(s0.len(), scales.len() / EXPERTS);
            assert_eq!(f0, 1.0);
            assert_eq!(f1, 1.0);
            assert_eq!(c0, &codes[..c0.len()]);
            assert_eq!(c1, &codes[c0.len()..]);
            assert_eq!(s0, &scales[..s0.len()]);
            assert_eq!(s1, &scales[s0.len()..]);

            if format == mcf::ExpertFormat::NvFp4 {
                let scaled = build([1.0, 0.5]);
                assert_eq!(scaled.expert_slices(0).unwrap().2, 1.0);
                assert_eq!(scaled.expert_slices(1).unwrap().2, 0.5);
            }
        }
    }

    #[test]
    fn tiny_inkling_loads_into_the_shared_layers() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        let instance = load_model(&path, 0, &LoadOptions::default()).expect("load tiny");
        assert_eq!(instance.config.arch, "inkling2_loop");
        assert_eq!(instance.layers.len(), 12);
        assert_eq!(instance.config.block_residual_layers, 3);
        assert!(instance.embedding_norm.is_some());
        assert!(instance.attention_residual_output_query.is_some());
        let message_queries = instance.message_queries.as_ref().expect("message queries");
        assert_eq!(message_queries.rows, 6);
        assert_eq!(message_queries.values.len(), 6 * 4 * 64);
        assert!(instance.layers[3].controllers.is_some());
        assert!(instance.layers[2].controllers.is_none());
        assert!(instance.layers[8].controllers.is_some());
        assert!(instance.layers[9].controllers.is_none());

        let sliding = &instance.layers[0];
        let layer0 = sliding.block_residual.as_ref().expect("ffn query");
        assert!(layer0.attn.is_none(), "layer 0 has no attention query");
        assert_eq!(sliding.head_count, 4);
        assert_eq!(sliding.head_kv, 2);
        assert!(sliding.relative_bias.is_some());
        assert!(sliding.attn_sink.is_some());
        assert!(sliding.q_l2_clip.is_some());
        assert!(sliding.key_input_norm.is_none());
        assert!(matches!(
            sliding.key_conv,
            Some(crate::runtime::DepthwiseConv::Static(_))
        ));
        assert!(sliding.ffn_up.is_none());
        assert!(sliding.moe.is_some());
        assert_eq!(sliding.attn_cache.cache_len(), 0);

        let full = &instance.layers[5];
        let queries = full.block_residual.as_ref().expect("block residual");
        assert_eq!(queries.attn_rows, 3);
        assert_eq!(
            queries
                .attn
                .as_ref()
                .expect("attention queries")
                .values
                .len(),
            3 * 64
        );
        assert!(full.key_input_norm.is_some());
        assert!(full.value_input_norm.is_some());
        assert!(matches!(
            full.key_conv,
            Some(crate::runtime::DepthwiseConv::Dynamic(_))
        ));
        assert_eq!(full.relative_bias.as_ref().expect("bias").extent, 16);
    }

    /// The softcapped activation refuses zero caps, and the message has no
    /// formatting artefacts.
    #[test]
    fn softcapped_activation_requires_caps() {
        let container =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        let opened = open_container(&container).expect("open container");
        let mut cfg = opened.config.clone();
        cfg.mlp_gate_softcap = 0.0;
        let error = match load_moe_layer(
            &opened.model,
            &cfg,
            &opened.spec,
            0,
            &LoadOptions::default(),
        ) {
            Ok(_) => panic!("zero caps must be refused"),
            Err(error) => error.to_string(),
        };
        assert_eq!(
            error,
            "config: layer 0: softcapped SwiGLU needs finite non-zero caps, got 0 and 25"
        );
    }

    /// `llama_4_scaling_beta` reaches every layer from the config's rope
    /// profile, with `original_max_position_embeddings` beside it; a config
    /// without the key leaves the scale unset.
    #[test]
    fn sigma_config_carries_the_llama4_query_scale_to_every_layer() {
        let raw = br#"{
            "model_type": "nemotron_labs_sigma",
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "max_position_embeddings": 4096, "vocab_size": 64,
            "rope_parameters": {
                "rope_type": "yarn", "factor": 16.0,
                "original_max_position_embeddings": 16384,
                "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale": 1.0, "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.1
            }
        }"#;
        let mut cfg = load_hf_config_bytes(raw).expect("config");
        let spec = detect_arch(&mut cfg).expect("architecture");
        assert_eq!(spec.name, "nemotron_labs_sigma");
        let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
        assert_eq!(configs.len(), 2);
        for config in &configs {
            let scale = config.llama4_query_scale.expect("the beta applies");
            assert_eq!(scale.beta, 0.1);
            assert_eq!(scale.original_max, 16384);
        }

        let plain = br#"{
            "model_type": "nemotron_labs_sigma",
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "max_position_embeddings": 4096, "vocab_size": 64,
            "rope_parameters": {
                "rope_type": "yarn", "factor": 16.0,
                "original_max_position_embeddings": 16384,
                "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale": 1.0, "mscale_all_dim": 1.0
            }
        }"#;
        let mut cfg = load_hf_config_bytes(plain).expect("config");
        let spec = detect_arch(&mut cfg).expect("architecture");
        let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
        assert!(
            configs
                .iter()
                .all(|config| config.llama4_query_scale.is_none())
        );
    }

    /// A config with no `layer_types` derives them from the layer index:
    /// full attention exactly at layers 5, 11, 17 and 23.
    #[test]
    fn derived_layer_types_are_full_every_sixth_layer() {
        let raw = br#"{
            "model_type": "inkling2_loop_text",
            "hidden_size": 64, "num_hidden_layers": 24,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "sliding_window": 8
        }"#;
        let mut cfg = load_hf_config_bytes(raw).expect("config");
        let spec = detect_arch(&mut cfg).expect("architecture");
        let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
        let full: Vec<usize> = configs
            .iter()
            .enumerate()
            .filter(|(_, config)| config.attn_type == "full_attention")
            .map(|(layer, _)| layer)
            .collect();
        assert_eq!(full, [5, 11, 17, 23]);
    }

    /// The tiny and published checkpoints set the sliding head counts equal to
    /// the base values, so they cannot show that the per-type override applies
    /// to sliding layers only. This config makes them differ.
    #[test]
    fn sliding_head_overrides_apply_per_layer_type() {
        let raw = br#"{
            "model_type": "inkling2_loop_text",
            "hidden_size": 64, "num_hidden_layers": 6,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "swa_num_attention_heads": 3, "swa_num_key_value_heads": 1,
            "swa_head_dim": 8, "sliding_window_size": 8,
            "d_rel": 4, "rel_extent": 16, "conv_kernel_size": 4,
            "n_routed_experts": 4, "moe_intermediate_size": 16,
            "n_layers_per_attn_res_block": 3, "vocab_size": 64,
            "unpadded_vocab_size": 64, "rms_norm_eps": 1e-6
        }"#;
        let mut cfg = load_hf_config_bytes(raw).expect("config");
        let spec = detect_arch(&mut cfg).expect("architecture");
        let configs = resolve_layer_configs(&cfg, &spec).expect("layer configs");
        assert_eq!(configs.len(), 6);
        assert_eq!(configs[0].attn_type, "sliding_attention");
        assert_eq!(configs[0].attn_window, 8);
        assert_eq!(
            (
                configs[0].head_count,
                configs[0].head_kv,
                configs[0].head_dim
            ),
            (3, 1, 8)
        );
        assert_eq!(configs[5].attn_type, "full_attention");
        assert_eq!(configs[5].attn_window, 0);
        assert_eq!(
            (
                configs[5].head_count,
                configs[5].head_kv,
                configs[5].head_dim
            ),
            (4, 2, 16)
        );
    }

    #[test]
    fn disable_swa_zeroes_windows_without_altering_layer_geometry() {
        let raw = br#"{
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "global_head_dim": 32,
                "sliding_window": 128,
                "layer_types": ["sliding_attention", "full_attention"],
                "vocab_size": 64,
                "rms_norm_eps": 1e-6
            }
        }"#;
        let mut cfg = load_hf_config_bytes(raw).expect("config");
        let spec = detect_arch(&mut cfg).expect("arch");
        let (mut layer_cfgs, _) =
            build_layer_load_configs(&cfg, &spec, 2, 16).expect("layer configs");
        assert_eq!(layer_cfgs[0].attn_window, 128);
        assert_eq!(layer_cfgs[0].head_dim, 16);
        assert_eq!(layer_cfgs[1].attn_window, 0);
        assert_eq!(layer_cfgs[1].head_dim, 32);

        for lc in &mut layer_cfgs {
            lc.attn_window = 0;
        }
        assert_eq!(layer_cfgs[0].attn_window, 0);
        assert_eq!(layer_cfgs[0].head_dim, 16);
        assert_eq!(layer_cfgs[1].head_dim, 32);
    }

    #[test]
    fn tq_stacked_experts_load_as_quant_stacks() {
        const EXPERTS: usize = 2;
        const ROWS: usize = 4;
        const COLS: usize = 384; // non-256-multiple, exercises partial super-blocks
        let values: Vec<f32> = (0..EXPERTS * ROWS * COLS)
            .map(|i| (((i * 19 + 7) % 53) as f32 / 26.0 - 1.0) * 0.4)
            .collect();

        let dir = std::env::temp_dir().join(format!("mantle-loader-tq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        for group in [64u32, 128, 256] {
            let (dtype, payload) =
                mcf::encode_tq_tensor(&values, EXPERTS * ROWS, COLS, group).expect("encode tq");
            let path = dir.join(format!("tq-{group}.mcf"));
            let mut writer =
                mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
            writer
                .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
                .expect("align64 flag");
            let mut td = writer
                .begin_section(SectionType::TENSOR_DATA, 1)
                .expect("begin tensor data");
            td.align(64).expect("align64");
            let off = td.current_abs_offset().expect("offset");
            td.write_all(&payload).expect("write payload");
            td.end().expect("end tensor data");
            let records = vec![mcf::TensorIndexRecord {
                name: "experts.w13".to_string(),
                dtype,
                shape: vec![EXPERTS as u64, ROWS as u64, COLS as u64],
                shard_index: 0,
                data_off: off,
                data_size: payload.len() as u64,
            }];
            let idx = mcf::encode_tensor_index_section(&records).expect("encode index");
            writer
                .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
                .expect("write index");
            writer.finalise().expect("finalise");

            let model = ModelFile::map(&path).expect("map tq mcf");
            let loaded =
                load_stacked_mat(&model, "experts.w13", [EXPERTS, ROWS, COLS]).expect("load tq");
            match loaded {
                StackedMat::Quant(mat) => {
                    assert_eq!(mat.dtype, dtype);
                    assert_eq!((mat.rows, mat.cols), (EXPERTS * ROWS, COLS));
                    assert_eq!(mat.raw(), payload.as_slice());
                }
                other => panic!("tq-{group} loaded as {other:?}, expected StackedMat::Quant"),
            }
            assert!(is_stacked_quant_dtype(dtype));
        }
        for (bits, group) in [(2u32, 64u32), (2, 128), (3, 64), (3, 128)] {
            assert!(is_stacked_quant_dtype(mcf::tc_dtype(bits, group).unwrap()));
        }

        // Unsupported and removed quant dtypes remain rejected by both checks.
        assert!(is_stacked_quant_dtype(DType::Q8));
        assert!(!is_stacked_quant_dtype(DType::K4));
        assert!(!is_stacked_quant_dtype(DType(0x0021)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_embedding_weight_loads_q8_and_dequantizes_rows() {
        const ROWS: usize = 4;
        const COLS: usize = 128;
        let values: Vec<f32> = (0..ROWS * COLS)
            .map(|i| (((i * 29 + 11) % 71) as f32 / 35.0 - 1.0) * 0.6)
            .collect();
        let payload = mcf::encode_q_tensor(&values, ROWS, COLS, 8).expect("encode q8");

        let dir = std::env::temp_dir().join(format!("mantle-loader-pleq8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("ple-q8.mcf");

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("align64 flag");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        td.align(64).expect("align64");
        let off = td.current_abs_offset().expect("offset");
        td.write_all(&payload).expect("write payload");
        td.end().expect("end tensor data");
        let records = vec![mcf::TensorIndexRecord {
            name: "ple.ngram_embedding.shard_0.weight".to_string(),
            dtype: DType::Q8,
            shape: vec![ROWS as u64, COLS as u64],
            shard_index: 0,
            data_off: off,
            data_size: payload.len() as u64,
        }];
        let idx = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
            .expect("write index");
        writer.finalise().expect("finalise");

        let model = ModelFile::map(&path).expect("map q8 mcf");
        let weight =
            load_raw_weight(&model, "ple.ngram_embedding.shard_0.weight").expect("load raw");
        assert!(matches!(weight, Weight::QuantRaw { .. }));
        assert!(weight.quant_cache().is_none());
        assert_eq!((weight.rows(), weight.cols()), (ROWS, COLS));

        let mut decoded = vec![0.0f32; COLS];
        crate::forward::embed_row(&weight, 2, &mut decoded).expect("embed_row");
        let expected = &values[2 * COLS..3 * COLS];
        let max_err = decoded
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.01, "max Q8 row error {max_err} too large");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtp_load_on_model_without_mtp_head_reports_missing_head() {
        let dir = std::env::temp_dir().join(format!("mantle-loader-nomtp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("no-mtp.mcf");

        let raw = br#"{
            "model_type": "minicpm5_moe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6
        }"#;
        let cfg = load_hf_config_bytes(raw).expect("config");
        let mut w =
            mcf::Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
        w.write_section(SectionType::HF_CONFIG_JSON, 1, raw)
            .expect("write cfg");
        let mut td = w
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        let off = td.current_abs_offset().expect("offset");
        td.write_all(&[0u8; 8]).expect("write payload");
        td.end().expect("end tensor data");
        let idx = mcf::encode_tensor_index_section(&[mcf::TensorIndexRecord {
            name: "dummy.weight".to_string(),
            dtype: DType::F32,
            shape: vec![2],
            shard_index: 0,
            data_off: off,
            data_size: 8,
        }])
        .expect("encode index");
        w.write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
            .expect("write index");
        w.finalise().expect("finalise");

        let file = mcf::File::map(&path).expect("map mcf");
        let model = ModelFile::from_mcf(&file).expect("model");
        let err = match load_tap_drafter_weights(&model, &cfg, &LoadOptions::default()) {
            Ok(_) => panic!("model without mtp_config must fail"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(msg.contains("no MTP head"), "{msg}");
        assert!(!msg.contains("inkling2_loop"), "{msg}");

        let opts = LoadOptions {
            load_mtp: true,
            ..LoadOptions::default()
        };
        let err = match load_model_from_file(&file, "minicpm5", 64, &opts) {
            Ok(_) => panic!("load_model_from_file with load_mtp on non-MTP model must fail"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(msg.contains("no MTP head"), "{msg}");
        assert!(!msg.contains("inkling2_loop"), "{msg}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aliased_quant_tensors_share_cache_and_packed4_via_arc() {
        let dir =
            std::env::temp_dir().join(format!("mantle-alias-quant-cache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("alias.mcf");

        let rows = 8usize;
        let cols = 64usize;
        let q8_len = usize::try_from(
            mcf::quant_payload_size(&[rows as u64, cols as u64], DType::Q8).unwrap(),
        )
        .unwrap();
        let k4_len = usize::try_from(
            mcf::quant_payload_size(&[rows as u64, cols as u64], DType::K4).unwrap(),
        )
        .unwrap();
        let q8_a = vec![0x11u8; q8_len];
        let q8_b = vec![0x22u8; q8_len];
        let k4_a = vec![0x33u8; k4_len];
        let k4_b = vec![0x44u8; k4_len];

        let mut w = mcf::Writer::new(std::fs::File::create(&path).unwrap()).unwrap();
        w.add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64).unwrap();
        let mut td = w.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
        td.align(64).unwrap();
        let q8_a_off = td.current_abs_offset().unwrap();
        td.write_all(&q8_a).unwrap();
        td.align(64).unwrap();
        let q8_b_off = td.current_abs_offset().unwrap();
        td.write_all(&q8_b).unwrap();
        td.align(64).unwrap();
        let k4_a_off = td.current_abs_offset().unwrap();
        td.write_all(&k4_a).unwrap();
        td.align(64).unwrap();
        let k4_b_off = td.current_abs_offset().unwrap();
        td.write_all(&k4_b).unwrap();
        td.end().unwrap();

        let idx = mcf::encode_tensor_index_section(&[
            mcf::TensorIndexRecord {
                name: "l0.q8".to_string(),
                dtype: DType::Q8,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: q8_a_off,
                data_size: q8_len as u64,
            },
            mcf::TensorIndexRecord {
                name: "l1.q8".to_string(),
                dtype: DType::Q8,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: q8_a_off,
                data_size: q8_len as u64,
            },
            mcf::TensorIndexRecord {
                name: "l2.q8".to_string(),
                dtype: DType::Q8,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: q8_b_off,
                data_size: q8_len as u64,
            },
            mcf::TensorIndexRecord {
                name: "l0.k4".to_string(),
                dtype: DType::K4,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: k4_a_off,
                data_size: k4_len as u64,
            },
            mcf::TensorIndexRecord {
                name: "l1.k4".to_string(),
                dtype: DType::K4,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: k4_a_off,
                data_size: k4_len as u64,
            },
            mcf::TensorIndexRecord {
                name: "l2.k4".to_string(),
                dtype: DType::K4,
                shape: vec![rows as u64, cols as u64],
                shard_index: 0,
                data_off: k4_b_off,
                data_size: k4_len as u64,
            },
        ])
        .unwrap();
        w.write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
            .unwrap();
        w.finalise().unwrap();

        let file = mcf::File::map(&path).unwrap();
        let model = ModelFile::from_mcf(&file).unwrap();
        let opts = LoadOptions {
            build_quant_cache: true,
            cache_q8: true,
            ..LoadOptions::default()
        };

        let w0 = load_mat(&model, "l0.q8", true, &opts).unwrap();
        let w1 = load_mat(&model, "l1.q8", true, &opts).unwrap();
        let w2 = load_mat(&model, "l2.q8", true, &opts).unwrap();
        assert!(Arc::ptr_eq(
            w0.quant_cache_arc().expect("w0 cache"),
            w1.quant_cache_arc().expect("w1 cache"),
        ));
        assert!(!Arc::ptr_eq(
            w0.quant_cache_arc().expect("w0 cache"),
            w2.quant_cache_arc().expect("w2 cache"),
        ));

        if cpu::features().avx2 {
            let p0 = load_mat(&model, "l0.k4", true, &opts).unwrap();
            let p1 = load_mat(&model, "l1.k4", true, &opts).unwrap();
            let p2 = load_mat(&model, "l2.k4", true, &opts).unwrap();
            assert!(Arc::ptr_eq(
                p0.packed4_arc().expect("p0 packed4"),
                p1.packed4_arc().expect("p1 packed4"),
            ));
            assert!(!Arc::ptr_eq(
                p0.packed4_arc().expect("p0 packed4"),
                p2.packed4_arc().expect("p2 packed4"),
            ));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agnes_moe_uses_one_centered_rms_norm() {
        for (model_type, arch) in [
            ("agnes_moe", "AgnesMoeForConditionalGeneration"),
            ("agnes_moe_text", "AgnesMoeForCausalLM"),
            ("", "AgnesMoeForConditionalGeneration"),
        ] {
            let cfg = HFConfig {
                model_type: model_type.to_string(),
                architectures: vec![arch.to_string()],
                ..HFConfig::default()
            };
            assert!(
                needs_one_centered_rms_norm(&cfg),
                "expected one-centred RMSNorm for model_type={model_type:?} arch={arch:?}"
            );
        }
    }
}
