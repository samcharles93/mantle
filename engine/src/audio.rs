//! Audio towers and projectors: LFM3-Omni and MiniCPM-o 5.5 Whisper.
//!
//! One clip of log-mel frames becomes the text-embedding rows the decoder
//! splices into the prompt. LFM3-Omni runs a stride-8 convolution downsampler
//! over the (mel bin, frame) plane, a pre-norm stack of short-conv and
//! sliding-window-attention blocks, and a LayerNorm/GELU projector onto the
//! decoder's hidden size; HF's `Lfm3OmniDownsampler`, `Lfm2Model` and
//! `Lfm3OmniProjector` are the reference implementations. MiniCPM-o runs
//! Whisper's two convolutions, a pre-norm bidirectional encoder, a two-layer
//! ReLU projector and an `AvgPool1d` over the projected frames.
//!
//! The front end is not here: `mantle-audio` owns WAV to log-mel in f64, and
//! each tower narrows that to f32 as it builds its first convolution's input.
//! That cast belongs to the tower; narrowing earlier changes the values a
//! fixture sees and reads as a front-end bug.
//!
//! Weights stay in the container mapping and matvecs go through the engine's
//! `matvec`, so a quantized tower costs no separate decode path. The only
//! weights read out as f32 are the convolution kernels, whose taps a matvec
//! cannot express.

use std::fmt;

use mantle_audio::{
    FeatureExtractorConfig, WhisperFeatureConfig, whisper_conv_frames, whisper_pooled_tokens,
};
pub use mantle_audio::{SAMPLE_RATE, decode_wav};
use mantle_model::arch::is_full_attention_layer_type;
use mantle_model::{HFConfig, ProcessorConfig, WhisperAudioHFConfig};
use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::attention::{
    AttentionMask, CachedAttentionGeometry, CachedAttentionInputs, EncoderAttentionGeometry,
    EncoderAttentionInputs, cached_attention, encoder_attention,
};
use mantle_ops::conv::{Conv2dGeometry, conv2d_3x3};
use mantle_ops::norm::{layer_norm, rms_norm};
use mantle_ops::rope::apply_rope;

use crate::forward::{MatvecScratch, ShortConvScratch, linear, short_conv_token};
use crate::loader::{
    LoadError, LoadOptions, expect_len, expect_shaped, invalid, load_conv_kernel, load_f32_table,
    load_mat, load_vec, to_usize,
};
use crate::model::{Mat, ModelFile};
use crate::runtime::{ConvKernel, LoadedVec, Weight};

/// `nn.LayerNorm`'s default epsilon, which the audio projector uses. It is not
/// the `projector_layer_norm_eps` the Omni config also carries.
pub const PROJECTOR_LAYER_NORM_EPS: f32 = 1e-5;

/// Which encoder stack an [`AudioTower`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioTowerKind {
    Lfm3Omni,
    MiniCpmoWhisper,
}

/// Why an audio encode stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// The clip's log-mel shape, or the sequence the tower built from it, does
    /// not match the configuration.
    Shape(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for AudioError {}

/// Failures out of the engine's shared kernels keep the tower's error type, so
/// the tower's own call sites stay plain `?`.
impl From<crate::forward::ForwardError> for AudioError {
    fn from(err: crate::forward::ForwardError) -> Self {
        Self::Shape(err.to_string())
    }
}

/// The audio tower's shape, resolved from the HF config and the processor's
/// feature extractor block.
#[derive(Clone, Debug)]
pub struct AudioConfig {
    pub feature_extractor: FeatureExtractorConfig,
    /// Downsampler width.
    pub conv_channels: usize,
    /// Tower hidden size, which is also the projector's input width.
    pub hidden_size: usize,
    pub num_mel_bins: usize,
    /// Causal attention window of the `full_attention` layers.
    pub sliding_window: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Feed-forward width after the block size adjustment.
    pub ffn_dim: usize,
    /// `"full_attention"` or `"conv"` per layer.
    pub layer_types: Vec<String>,
    pub norm_eps: f32,
    /// Short-conv kernel length of the `conv` layers.
    pub conv_kernel_size: usize,
    pub rope_theta: f64,
    /// Decoder hidden size: the projector's output width.
    pub text_hidden_size: usize,
    /// The decoder token one audio placeholder is, expanded into one token per
    /// projected row.
    pub audio_token_id: i32,
    /// Which audio tower the config builds.
    pub kind: AudioTowerKind,
    /// Whisper log-mel parameters, present for MiniCPM-o only.
    pub whisper: Option<WhisperFeatureConfig>,
    /// MiniCPM-o's `AvgPool1d` step over encoder frames.
    pub audio_pool_step: usize,
    /// MiniCPM-o streaming chunk length in seconds.
    pub audio_chunk_length: f64,
    /// Whether MiniCPM-o consumes streaming audio input.
    pub stream_input: bool,
    /// Token id opening a MiniCPM-o audio prompt span.
    pub audio_start_id: i32,
    /// Token id closing a MiniCPM-o audio prompt span.
    pub audio_end_id: i32,
    /// Token id one audio placeholder is, expanded into one token per row.
    pub audio_placeholder_id: i32,
}

impl AudioConfig {
    /// Tokens one clip of `mel_frames` log-mel frames becomes.
    pub fn num_audio_tokens(&self, mel_frames: usize) -> usize {
        match self.kind {
            AudioTowerKind::Lfm3Omni => self.feature_extractor.num_encoder_tokens(mel_frames),
            AudioTowerKind::MiniCpmoWhisper => {
                whisper_pooled_tokens(mel_frames, self.audio_pool_step)
            }
        }
    }

    /// Tokens one clip of `frames` log-mel frames becomes.
    pub fn num_encoder_tokens(&self, frames: usize) -> usize {
        self.num_audio_tokens(frames)
    }

    /// Whether layer `index` attends, as opposed to running a short
    /// convolution.
    fn is_attention(&self, index: usize) -> bool {
        is_full_attention_layer_type(&self.layer_types, index)
    }
}

/// Builds the runtime audio config from the merged HF config plus the packed
/// `processor_config.json`.
///
/// `None` when the config declares neither `audio_encoder_config` (LFM3-Omni)
/// nor `audio_config` (MiniCPM-o): the model has no audio tower, which is not
/// an error.
pub fn audio_config_from_hf_config(
    cfg: &HFConfig,
    processor: Option<&ProcessorConfig>,
) -> Result<Option<AudioConfig>, LoadError> {
    if cfg.audio_encoder_config.is_some() {
        return audio_config_from_lfm3(cfg, processor);
    }
    let Some(whisper) = &cfg.audio_config else {
        return Ok(None);
    };
    audio_config_from_minicpmo(cfg, whisper, processor).map(Some)
}

fn audio_config_from_lfm3(
    cfg: &HFConfig,
    processor: Option<&ProcessorConfig>,
) -> Result<Option<AudioConfig>, LoadError> {
    let Some(encoder) = &cfg.audio_encoder_config else {
        return Ok(None);
    };
    let tower = encoder
        .text_config
        .as_ref()
        .ok_or_else(|| LoadError::Shape {
            name: "audio_encoder_config".to_string(),
            message: "missing nested text_config (the tower stack)".to_string(),
        })?;
    if encoder.hidden_size <= 0 || encoder.conv_channels <= 0 || encoder.num_mel_bins <= 0 {
        return Err(invalid(
            "audio_encoder_config",
            "hidden_size, conv_channels and num_mel_bins must be positive",
        ));
    }
    if tower.hidden_size != encoder.hidden_size {
        return Err(invalid(
            "audio_encoder_config",
            &format!(
                "tower hidden_size {} != encoder hidden_size {}",
                tower.hidden_size, encoder.hidden_size
            ),
        ));
    }
    if tower.num_attention_heads <= 0 || tower.num_hidden_layers <= 0 {
        return Err(invalid(
            "audio_encoder_config",
            "num_attention_heads and num_hidden_layers must be positive",
        ));
    }
    let head_dim = tower.hidden_size / tower.num_attention_heads;
    if head_dim <= 0 || head_dim % 2 != 0 {
        return Err(invalid(
            "audio_encoder_config",
            &format!("head_dim {head_dim} must be positive and even"),
        ));
    }
    let num_kv_heads = if tower.num_key_value_heads > 0 {
        tower.num_key_value_heads
    } else {
        tower.num_attention_heads
    };

    // LFM2's block_auto_adjust_ff_dim: int(2 * intermediate / 3), times the
    // multiplier, rounded up to a multiple of block_multiple_of.
    let mut ffn_dim = tower.intermediate_size;
    if tower.block_auto_adjust_ff_dim {
        ffn_dim = 2 * tower.intermediate_size / 3;
        if tower.block_ffn_dim_multiplier != 0.0 {
            ffn_dim = (tower.block_ffn_dim_multiplier * ffn_dim as f64) as i64;
        }
        if tower.block_multiple_of > 1 {
            let multiple = tower.block_multiple_of;
            ffn_dim = multiple * ((ffn_dim + multiple - 1) / multiple);
        }
    }
    if ffn_dim <= 0 {
        return Err(invalid(
            "audio_encoder_config",
            &format!("feed-forward width {ffn_dim} must be positive"),
        ));
    }
    let conv_kernel_size = if tower.conv_l_cache > 0 {
        tower.conv_l_cache
    } else {
        3
    };
    let rope_theta = match &tower.rope_parameters {
        Some(rope) if rope.rope_theta > 0.0 => rope.rope_theta,
        _ => 1e6,
    };
    let num_layers = to_usize(tower.num_hidden_layers, "audio num_hidden_layers")?;
    if num_layers > 4_096 {
        return Err(invalid(
            "audio_encoder_config",
            &format!("num_hidden_layers {num_layers} exceeds limit 4096"),
        ));
    }
    if !tower.norm_eps.is_finite() || tower.norm_eps < 0.0 {
        return Err(invalid(
            "audio_encoder_config",
            &format!("invalid norm_eps {}", tower.norm_eps),
        ));
    }
    let layer_types = if tower.layer_types.is_empty() {
        vec!["full_attention".to_string(); num_layers]
    } else {
        tower.layer_types.clone()
    };
    if layer_types.len() != num_layers {
        return Err(invalid(
            "audio_encoder_config",
            &format!(
                "layer_types has {} entries, want {num_layers}",
                layer_types.len()
            ),
        ));
    }

    let feature_extractor = match processor.and_then(|proc| proc.feature_extractor.as_ref()) {
        Some(block) => FeatureExtractorConfig {
            feature_size: to_usize(block.feature_size, "feature_size")?,
            sampling_rate: to_usize(block.sampling_rate, "sampling_rate")?,
            n_fft: to_usize(block.n_fft, "n_fft")?,
            hop_length: to_usize(block.hop_length, "hop_length")?,
            win_length: to_usize(block.win_length, "win_length")?,
            log_floor: block.log_floor,
            normalization_offset: block.normalization_offset,
            normalization_divisor: block.normalization_divisor,
            encoder_stride: to_usize(block.encoder_stride, "encoder_stride")?,
            padding_value: block.padding_value,
        },
        None => FeatureExtractorConfig::default(),
    };
    if feature_extractor.feature_size == 0
        || feature_extractor.sampling_rate == 0
        || feature_extractor.n_fft == 0
        || feature_extractor.hop_length == 0
        || feature_extractor.encoder_stride == 0
    {
        return Err(invalid(
            "audio feature_extractor",
            "feature_size, sampling_rate, n_fft, hop_length and encoder_stride \
             must be positive",
        ));
    }
    let num_mel_bins = to_usize(encoder.num_mel_bins, "audio num_mel_bins")?;
    if feature_extractor.feature_size != num_mel_bins {
        return Err(invalid(
            "audio feature_extractor",
            &format!(
                "feature_size {} != num_mel_bins {num_mel_bins}",
                feature_extractor.feature_size
            ),
        ));
    }

    let sliding_window = if encoder.sliding_window > 0 {
        to_usize(encoder.sliding_window, "audio sliding_window")?
    } else {
        // A missing window means unbounded causal attention.
        usize::MAX
    };
    let audio_token_id = i32::try_from(cfg.audio_token_id).map_err(|_| {
        invalid(
            "audio_encoder_config",
            &format!("audio_token_id {} is not a token id", cfg.audio_token_id),
        )
    })?;
    let audio_start_id = i32::try_from(cfg.audio_start_token_id).map_err(|_| {
        invalid(
            "audio_encoder_config",
            &format!(
                "audio_start_token_id {} is not a token id",
                cfg.audio_start_token_id
            ),
        )
    })?;
    let audio_end_id = i32::try_from(cfg.audio_out_token_id).map_err(|_| {
        invalid(
            "audio_encoder_config",
            &format!(
                "audio_out_token_id {} is not a token id",
                cfg.audio_out_token_id
            ),
        )
    })?;
    Ok(Some(AudioConfig {
        feature_extractor,
        conv_channels: to_usize(encoder.conv_channels, "audio conv_channels")?,
        hidden_size: to_usize(encoder.hidden_size, "audio hidden_size")?,
        num_mel_bins,
        sliding_window,
        num_layers,
        num_heads: to_usize(tower.num_attention_heads, "audio num_attention_heads")?,
        num_kv_heads: to_usize(num_kv_heads, "audio num_key_value_heads")?,
        head_dim: to_usize(head_dim, "audio head_dim")?,
        ffn_dim: to_usize(ffn_dim, "audio ffn dim")?,
        layer_types,
        norm_eps: tower.norm_eps as f32,
        conv_kernel_size: to_usize(conv_kernel_size, "audio conv_L_cache")?,
        rope_theta,
        text_hidden_size: to_usize(cfg.hidden_size, "text hidden_size")?,
        audio_token_id,
        kind: AudioTowerKind::Lfm3Omni,
        whisper: None,
        audio_pool_step: to_usize(cfg.audio_pool_step.max(1), "audio_pool_step")?,
        audio_chunk_length: cfg.audio_chunk_length,
        stream_input: cfg.stream_input,
        audio_start_id,
        audio_end_id,
        audio_placeholder_id: audio_token_id,
    }))
}

fn whisper_feature_config_from_processor(
    processor: Option<&ProcessorConfig>,
) -> Result<WhisperFeatureConfig, LoadError> {
    let Some(block) = processor.and_then(|proc| proc.audio_processor.as_ref()) else {
        return Ok(WhisperFeatureConfig {
            feature_size: 80,
            sampling_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            n_samples: 480_000,
            nb_max_frames: 3000,
            dynamic_log_norm: true,
            dynamic_range_db: 8.0,
            log_floor_db: -10.0,
            padding_value: 0.0,
        });
    };
    let sampling_rate = to_usize(block.sampling_rate, "audio_processor sampling_rate")?;
    let n_samples = if block.n_samples > 0 {
        to_usize(block.n_samples, "audio_processor n_samples")?
    } else if block.chunk_length > 0.0 {
        (block.chunk_length * sampling_rate as f64).round() as usize
    } else {
        0
    };
    let config = WhisperFeatureConfig {
        feature_size: to_usize(block.feature_size, "audio_processor feature_size")?,
        sampling_rate,
        n_fft: to_usize(block.n_fft, "audio_processor n_fft")?,
        hop_length: to_usize(block.hop_length, "audio_processor hop_length")?,
        n_samples,
        nb_max_frames: to_usize(block.nb_max_frames, "audio_processor nb_max_frames")?,
        dynamic_log_norm: block.dynamic_log_norm,
        dynamic_range_db: block.dynamic_range_db,
        log_floor_db: block.log_floor_db,
        padding_value: block.padding_value,
    };
    if config.feature_size == 0
        || config.sampling_rate == 0
        || config.n_fft == 0
        || config.hop_length == 0
        || config.n_samples == 0
        || config.nb_max_frames == 0
    {
        return Err(invalid(
            "audio_processor",
            "feature_size, sampling_rate, n_fft, hop_length, n_samples and \
             nb_max_frames must be positive",
        ));
    }
    Ok(config)
}

fn audio_config_from_minicpmo(
    cfg: &HFConfig,
    audio: &WhisperAudioHFConfig,
    processor: Option<&ProcessorConfig>,
) -> Result<AudioConfig, LoadError> {
    if audio.d_model <= 0
        || audio.encoder_attention_heads <= 0
        || audio.encoder_layers <= 0
        || audio.encoder_ffn_dim <= 0
        || audio.num_mel_bins <= 0
    {
        return Err(invalid(
            "audio_config",
            "d_model, encoder_attention_heads, encoder_layers, \
             encoder_ffn_dim and num_mel_bins must be positive",
        ));
    }
    let d_model = to_usize(audio.d_model, "audio_config d_model")?;
    let num_heads = to_usize(
        audio.encoder_attention_heads,
        "audio_config encoder_attention_heads",
    )?;
    let num_layers = to_usize(audio.encoder_layers, "audio_config encoder_layers")?;
    let ffn_dim = to_usize(audio.encoder_ffn_dim, "audio_config encoder_ffn_dim")?;
    let num_mel_bins = to_usize(audio.num_mel_bins, "audio_config num_mel_bins")?;
    if !d_model.is_multiple_of(num_heads) {
        return Err(invalid(
            "audio_config",
            &format!("d_model {d_model} is not divisible by encoder_attention_heads {num_heads}"),
        ));
    }
    let head_dim = d_model / num_heads;
    let whisper = whisper_feature_config_from_processor(processor)?;
    Ok(AudioConfig {
        kind: AudioTowerKind::MiniCpmoWhisper,
        feature_extractor: FeatureExtractorConfig::default(),
        whisper: Some(whisper),
        conv_channels: 1024,
        hidden_size: d_model,
        num_mel_bins,
        sliding_window: usize::MAX,
        num_layers,
        num_heads,
        num_kv_heads: num_heads,
        head_dim,
        ffn_dim,
        layer_types: vec!["full_attention".to_string(); num_layers],
        norm_eps: 1e-5,
        conv_kernel_size: 3,
        rope_theta: 0.0,
        text_hidden_size: to_usize(cfg.hidden_size, "text hidden_size")?,
        audio_token_id: 0,
        audio_pool_step: to_usize(cfg.audio_pool_step.max(1), "audio_pool_step")?,
        audio_chunk_length: cfg.audio_chunk_length,
        stream_input: cfg.stream_input,
        audio_start_id: 0,
        audio_end_id: 0,
        audio_placeholder_id: 0,
    })
}

/// In-place SiLU, in the exact form the tower uses.
fn silu_in_place(x: &mut [f32]) {
    for value in x.iter_mut() {
        *value = exact_silu(*value);
    }
}

/// A 3x3 convolution's taps and bias, read out as f32.
///
/// `[out_channels][in_channels / groups][3][3]` has no matrix view, so the taps
/// are copied rather than borrowed.
pub struct ConvTaps {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// The stride-8 downsample: three stride-2 3x3 convolutions interleaved with
/// 1x1 projections over the (mel bin, frame) plane, then a 1x1 projection of
/// the flattened plane onto the tower hidden size. Mel bins and frames both
/// halve, so 8 mel bins and 8 frames become one tower token.
pub struct Downsampler {
    pub conv_in: ConvTaps,
    pub conv_mid: ConvTaps,
    pub conv_end: ConvTaps,
    pub lin_mid: Weight,
    pub lin_mid_bias: LoadedVec,
    pub lin_end: Weight,
    pub lin_end_bias: LoadedVec,
    pub lin_out: Weight,
    pub lin_out_bias: LoadedVec,
}

/// One short-conv block: the depthwise causal convolution over the gated
/// `in_proj` chunks.
pub struct ShortConvBlock {
    pub in_proj: Weight,
    pub out_proj: Weight,
    pub kernel: ConvKernel,
}

/// One attention block's projections and their per-head-dim norms.
pub struct AttentionBlock {
    pub q: Weight,
    pub k: Weight,
    pub v: Weight,
    pub o: Weight,
    pub q_norm: LoadedVec,
    pub k_norm: LoadedVec,
}

/// One tower layer: a pre-norm operator (attention or short conv) plus a
/// pre-norm SwiGLU feed-forward.
pub struct TowerLayer {
    pub operator_norm: LoadedVec,
    pub ffn_norm: LoadedVec,
    pub attention: Option<AttentionBlock>,
    pub short_conv: Option<ShortConvBlock>,
    pub w1: Weight,
    pub w2: Weight,
    pub w3: Weight,
}

/// The audio projector: LayerNorm, a linear onto the projector width, exact
/// GELU, and a linear onto the decoder hidden size.
pub struct Projector {
    pub norm_w: LoadedVec,
    pub norm_b: LoadedVec,
    pub linear1: Weight,
    pub linear1_bias: LoadedVec,
    pub linear2: Weight,
    pub linear2_bias: LoadedVec,
}

/// One Whisper stride-1/stride-2 `Conv1d` across the mel plane.
struct WhisperConv1d {
    /// `[out_channels][in_channels][3]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_channels: usize,
    out_channels: usize,
}

/// One MiniCPM-o Whisper encoder layer: pre-norm attention and GELU FFN.
struct MiniCpmoWhisperLayer {
    self_attn_layer_norm_w: LoadedVec,
    self_attn_layer_norm_b: LoadedVec,
    q: Weight,
    q_b: LoadedVec,
    k: Weight,
    v: Weight,
    v_b: LoadedVec,
    out: Weight,
    out_b: LoadedVec,
    final_layer_norm_w: LoadedVec,
    final_layer_norm_b: LoadedVec,
    fc1: Weight,
    fc1_b: LoadedVec,
    fc2: Weight,
    fc2_b: LoadedVec,
}

/// MiniCPM-o's `MultiModalProjector`: linear1 with bias, ReLU, linear2 with
/// bias.
struct MiniCpmoProjector {
    linear1: Weight,
    linear1_bias: LoadedVec,
    linear2: Weight,
    linear2_bias: LoadedVec,
}

/// MiniCPM-o's Whisper encoder and audio projector.
struct MiniCpmoWhisperTower {
    conv1: WhisperConv1d,
    conv2: WhisperConv1d,
    embed_positions: LoadedVec,
    max_source_positions: usize,
    layer_norm_w: LoadedVec,
    layer_norm_b: LoadedVec,
    layers: Vec<MiniCpmoWhisperLayer>,
    projector: MiniCpmoProjector,
    /// Widest activation any tower matvec consumes, for [`MatvecScratch`].
    matvec_columns: usize,
}

/// Architecture-specific tower weights inside [`AudioTower`].
/// The LFM3 variant carries the full downsampler/projector geometry; the
/// MiniCPM-o variant is a boxed Whisper tower, so the size difference is real
/// and the outer struct is allocated once per model.
#[allow(clippy::large_enum_variant)]
enum AudioTowerInner {
    Lfm3 {
        downsampler: Downsampler,
        embedding_norm: LoadedVec,
        layers: Vec<TowerLayer>,
        projector: Projector,
        /// RoPE inverse frequencies, `head_dim / 2` of them, full rotation.
        inv_freq: Vec<f64>,
        /// Widest activation any tower matvec consumes, for [`MatvecScratch`].
        matvec_columns: usize,
    },
    MiniCpmo(Box<MiniCpmoWhisperTower>),
}

/// Borrowed LFM3 fields so its encode helpers stay one implementation.
struct Lfm3TowerView<'a> {
    cfg: &'a AudioConfig,
    downsampler: &'a Downsampler,
    embedding_norm: &'a LoadedVec,
    layers: &'a [TowerLayer],
    projector: &'a Projector,
    inv_freq: &'a [f64],
    matvec_columns: usize,
}

/// The audio tower: downsampler, layer stack and projector.
pub struct AudioTower {
    cfg: AudioConfig,
    inner: AudioTowerInner,
}

/// Reads the audio tower and projector out of the container, dispatching on
/// [`AudioConfig::kind`].
///
/// Tensor names follow the checkpoint family: LFM3-Omni uses
/// `model.audio_encoder.*` and `model.audio_projector.*`; MiniCPM-o uses
/// `apm.*` and `audio_projection_layer.*`. Every shape is checked against the
/// config rather than assumed.
pub fn load_audio_tower(
    model: &ModelFile,
    cfg: &AudioConfig,
    opts: &LoadOptions,
) -> Result<AudioTower, LoadError> {
    match cfg.kind {
        AudioTowerKind::Lfm3Omni => load_lfm3_audio_tower(model, cfg, opts),
        AudioTowerKind::MiniCpmoWhisper => load_minicpmo_audio_tower(model, cfg, opts),
    }
}

fn load_lfm3_audio_tower(
    model: &ModelFile,
    cfg: &AudioConfig,
    opts: &LoadOptions,
) -> Result<AudioTower, LoadError> {
    let channels = cfg.conv_channels;
    let hidden = cfg.hidden_size;

    let conv_taps =
        |name: &str, in_channels: usize, groups: usize| -> Result<ConvTaps, LoadError> {
            let tensor = format!("{name}.weight");
            let entry = model
                .tensor(&tensor)
                .ok_or_else(|| LoadError::MissingTensor {
                    name: tensor.clone(),
                })?;
            let per_group = in_channels / groups;
            if entry.shape != [channels, per_group, 3, 3] {
                return Err(invalid(
                    &tensor,
                    &format!("shape {:?}, want [{channels} {per_group} 3 3]", entry.shape),
                ));
            }
            let weight = model.read_f32(&tensor).map_err(|err| LoadError::Shape {
                name: tensor.clone(),
                message: err.to_string(),
            })?;
            if weight.len() != channels * per_group * 9 {
                return Err(invalid(
                    &tensor,
                    &format!("{} values, want {}", weight.len(), channels * per_group * 9),
                ));
            }
            let bias = model.read_f32(&format!("{name}.bias"))?;
            if bias.len() != channels {
                return Err(invalid(
                    &format!("{name}.bias"),
                    &format!("{} values, want {channels}", bias.len()),
                ));
            }
            Ok(ConvTaps { weight, bias })
        };

    // A 1x1 convolution stores its weight with trailing 1s; the matrix view
    // covers the same row-major payload.
    let pointwise = |name: &str, rows: usize, cols: usize| -> Result<Weight, LoadError> {
        let tensor = format!("{name}.weight");
        let mat =
            Mat::from_model_shaped(model, &tensor, rows, cols).map_err(|err| LoadError::Shape {
                name: tensor.clone(),
                message: err.to_string(),
            })?;
        if mat.dtype.requires_aligned64() {
            return Err(invalid(
                &tensor,
                "a 1x1 convolution weight must be dense, not block-quantized",
            ));
        }
        Ok(Weight::Dense { name: tensor, mat })
    };

    let lin_out_in = channels * cfg.num_mel_bins / 8;
    let downsampler = Downsampler {
        conv_in: conv_taps("model.audio_encoder.downsample.conv_in", 1, 1)?,
        conv_mid: conv_taps(
            "model.audio_encoder.downsample.conv_mid",
            channels,
            channels,
        )?,
        conv_end: conv_taps(
            "model.audio_encoder.downsample.conv_end",
            channels,
            channels,
        )?,
        lin_mid: pointwise("model.audio_encoder.downsample.lin_mid", channels, channels)?,
        lin_mid_bias: load_vec(model, "model.audio_encoder.downsample.lin_mid.bias")?,
        lin_end: pointwise("model.audio_encoder.downsample.lin_end", channels, channels)?,
        lin_end_bias: load_vec(model, "model.audio_encoder.downsample.lin_end.bias")?,
        lin_out: pointwise("model.audio_encoder.downsample.lin_out", hidden, lin_out_in)?,
        lin_out_bias: load_vec(model, "model.audio_encoder.downsample.lin_out.bias")?,
    };
    expect_len(&downsampler.lin_mid_bias, channels, "lin_mid.bias")?;
    expect_len(&downsampler.lin_end_bias, channels, "lin_end.bias")?;
    expect_len(&downsampler.lin_out_bias, hidden, "lin_out.bias")?;

    let embedding_norm = load_vec(model, "model.audio_encoder.lfm.embedding_norm.weight")?;
    expect_len(&embedding_norm, hidden, "lfm.embedding_norm")?;

    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for index in 0..cfg.num_layers {
        let prefix = format!("model.audio_encoder.lfm.layers.{index}");
        let operator_norm = load_vec(model, &format!("{prefix}.operator_norm.weight"))?;
        let ffn_norm = load_vec(model, &format!("{prefix}.ffn_norm.weight"))?;
        expect_len(&operator_norm, hidden, &format!("{prefix}.operator_norm"))?;
        expect_len(&ffn_norm, hidden, &format!("{prefix}.ffn_norm"))?;
        let w1 = load_mat(
            model,
            &format!("{prefix}.feed_forward.w1.weight"),
            false,
            opts,
        )?;
        let w2 = load_mat(
            model,
            &format!("{prefix}.feed_forward.w2.weight"),
            false,
            opts,
        )?;
        let w3 = load_mat(
            model,
            &format!("{prefix}.feed_forward.w3.weight"),
            false,
            opts,
        )?;
        expect_shaped(&w1, cfg.ffn_dim, hidden, &prefix)?;
        expect_shaped(&w2, hidden, cfg.ffn_dim, &prefix)?;
        expect_shaped(&w3, cfg.ffn_dim, hidden, &prefix)?;

        let (attention, short_conv) = if cfg.is_attention(index) {
            let q = load_mat(
                model,
                &format!("{prefix}.self_attn.q_proj.weight"),
                false,
                opts,
            )?;
            let k = load_mat(
                model,
                &format!("{prefix}.self_attn.k_proj.weight"),
                false,
                opts,
            )?;
            let v = load_mat(
                model,
                &format!("{prefix}.self_attn.v_proj.weight"),
                false,
                opts,
            )?;
            let o = load_mat(
                model,
                &format!("{prefix}.self_attn.out_proj.weight"),
                false,
                opts,
            )?;
            expect_shaped(&q, q_dim, hidden, &prefix)?;
            expect_shaped(&k, kv_dim, hidden, &prefix)?;
            expect_shaped(&v, kv_dim, hidden, &prefix)?;
            expect_shaped(&o, hidden, q_dim, &prefix)?;
            let q_norm = load_vec(model, &format!("{prefix}.self_attn.q_layernorm.weight"))?;
            let k_norm = load_vec(model, &format!("{prefix}.self_attn.k_layernorm.weight"))?;
            expect_len(&q_norm, cfg.head_dim, &format!("{prefix}.q_layernorm"))?;
            expect_len(&k_norm, cfg.head_dim, &format!("{prefix}.k_layernorm"))?;
            (
                Some(AttentionBlock {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                }),
                None,
            )
        } else {
            let in_proj = load_mat(model, &format!("{prefix}.conv.in_proj.weight"), false, opts)?;
            let out_proj = load_mat(
                model,
                &format!("{prefix}.conv.out_proj.weight"),
                false,
                opts,
            )?;
            expect_shaped(&in_proj, 3 * hidden, hidden, &prefix)?;
            expect_shaped(&out_proj, hidden, hidden, &prefix)?;
            let kernel = load_conv_kernel(model, &format!("{prefix}.conv.conv.weight"))?;
            if kernel.rows != hidden || kernel.cols != cfg.conv_kernel_size {
                return Err(invalid(
                    &format!("{prefix}.conv.conv.weight"),
                    &format!(
                        "shape [{} {}], want [{hidden} {}]",
                        kernel.rows, kernel.cols, cfg.conv_kernel_size
                    ),
                ));
            }
            (
                None,
                Some(ShortConvBlock {
                    in_proj,
                    out_proj,
                    kernel,
                }),
            )
        };
        layers.push(TowerLayer {
            operator_norm,
            ffn_norm,
            attention,
            short_conv,
            w1,
            w2,
            w3,
        });
    }

    let projector = Projector {
        norm_w: load_vec(model, "model.audio_projector.layer_norm.weight")?,
        norm_b: load_vec(model, "model.audio_projector.layer_norm.bias")?,
        linear1: load_mat(model, "model.audio_projector.linear_1.weight", false, opts)?,
        linear1_bias: load_vec(model, "model.audio_projector.linear_1.bias")?,
        linear2: load_mat(model, "model.audio_projector.linear_2.weight", false, opts)?,
        linear2_bias: load_vec(model, "model.audio_projector.linear_2.bias")?,
    };
    expect_len(
        &projector.norm_w,
        hidden,
        "audio_projector.layer_norm.weight",
    )?;
    expect_len(&projector.norm_b, hidden, "audio_projector.layer_norm.bias")?;
    expect_shaped(
        &projector.linear1,
        cfg.text_hidden_size,
        hidden,
        "audio_projector.linear_1",
    )?;
    expect_shaped(
        &projector.linear2,
        cfg.text_hidden_size,
        cfg.text_hidden_size,
        "audio_projector.linear_2",
    )?;
    expect_len(
        &projector.linear1_bias,
        cfg.text_hidden_size,
        "audio_projector.linear_1.bias",
    )?;
    expect_len(
        &projector.linear2_bias,
        cfg.text_hidden_size,
        "audio_projector.linear_2.bias",
    )?;

    // Full 1D RoPE: 1 / theta^(2i/head_dim) for i in [0, head_dim/2).
    let inv_freq = (0..cfg.head_dim / 2)
        .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f64 / cfg.head_dim as f64))
        .collect();

    let matvec_columns = q_dim.max(kv_dim).max(cfg.ffn_dim).max(hidden);
    Ok(AudioTower {
        cfg: cfg.clone(),
        inner: AudioTowerInner::Lfm3 {
            downsampler,
            embedding_norm,
            layers,
            projector,
            inv_freq,
            matvec_columns,
        },
    })
}

fn load_minicpmo_audio_tower(
    model: &ModelFile,
    cfg: &AudioConfig,
    opts: &LoadOptions,
) -> Result<AudioTower, LoadError> {
    let hidden = cfg.hidden_size;
    let load_conv = |name: &str, in_channels: usize| -> Result<WhisperConv1d, LoadError> {
        let weight_name = format!("{name}.weight");
        let entry = model
            .tensor(&weight_name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: weight_name.clone(),
            })?;
        if entry.shape != [hidden, in_channels, 3] {
            return Err(invalid(
                &weight_name,
                &format!("shape {:?}, want [{hidden} {in_channels} 3]", entry.shape),
            ));
        }
        let weight = model
            .read_f32(&weight_name)
            .map_err(|err| LoadError::Shape {
                name: weight_name.clone(),
                message: err.to_string(),
            })?;
        let want = hidden * in_channels * 3;
        if weight.len() != want {
            return Err(invalid(
                &weight_name,
                &format!("{} values, want {want}", weight.len()),
            ));
        }
        let bias_name = format!("{name}.bias");
        let bias = load_vec(model, &bias_name)?;
        expect_len(&bias, hidden, &bias_name)?;
        Ok(WhisperConv1d {
            weight,
            bias: bias.values,
            in_channels,
            out_channels: hidden,
        })
    };
    let conv1 = load_conv("apm.conv1", cfg.num_mel_bins)?;
    let conv2 = load_conv("apm.conv2", hidden)?;

    let embed_name = "apm.embed_positions.weight";
    let max_source_positions = {
        let entry = model
            .tensor(embed_name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: embed_name.to_string(),
            })?;
        if entry.shape.len() != 2 || entry.shape[1] != hidden {
            return Err(invalid(
                embed_name,
                &format!(
                    "shape {:?}, want [max_source_positions {hidden}]",
                    entry.shape
                ),
            ));
        }
        entry.shape[0]
    };
    let embed_positions = load_f32_table(model, embed_name, &[max_source_positions, hidden])?;

    let layer_norm_w = load_vec(model, "apm.layer_norm.weight")?;
    let layer_norm_b = load_vec(model, "apm.layer_norm.bias")?;
    expect_len(&layer_norm_w, hidden, "apm.layer_norm.weight")?;
    expect_len(&layer_norm_b, hidden, "apm.layer_norm.bias")?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for index in 0..cfg.num_layers {
        let prefix = format!("apm.layers.{index}");
        let attn_norm = format!("{prefix}.self_attn_layer_norm");
        let self_attn_layer_norm_w = load_vec(model, &format!("{attn_norm}.weight"))?;
        let self_attn_layer_norm_b = load_vec(model, &format!("{attn_norm}.bias"))?;
        expect_len(
            &self_attn_layer_norm_w,
            hidden,
            &format!("{attn_norm}.weight"),
        )?;
        expect_len(
            &self_attn_layer_norm_b,
            hidden,
            &format!("{attn_norm}.bias"),
        )?;

        let attn = format!("{prefix}.self_attn");
        let q = load_mat(model, &format!("{attn}.q_proj.weight"), false, opts)?;
        let q_b = load_vec(model, &format!("{attn}.q_proj.bias"))?;
        let k = load_mat(model, &format!("{attn}.k_proj.weight"), false, opts)?;
        let v = load_mat(model, &format!("{attn}.v_proj.weight"), false, opts)?;
        let v_b = load_vec(model, &format!("{attn}.v_proj.bias"))?;
        let out = load_mat(model, &format!("{attn}.out_proj.weight"), false, opts)?;
        let out_b = load_vec(model, &format!("{attn}.out_proj.bias"))?;
        expect_shaped(&q, hidden, hidden, &format!("{attn}.q_proj"))?;
        expect_shaped(&k, hidden, hidden, &format!("{attn}.k_proj"))?;
        expect_shaped(&v, hidden, hidden, &format!("{attn}.v_proj"))?;
        expect_shaped(&out, hidden, hidden, &format!("{attn}.out_proj"))?;
        expect_len(&q_b, hidden, &format!("{attn}.q_proj.bias"))?;
        expect_len(&v_b, hidden, &format!("{attn}.v_proj.bias"))?;
        expect_len(&out_b, hidden, &format!("{attn}.out_proj.bias"))?;

        let ffn_norm = format!("{prefix}.final_layer_norm");
        let final_layer_norm_w = load_vec(model, &format!("{ffn_norm}.weight"))?;
        let final_layer_norm_b = load_vec(model, &format!("{ffn_norm}.bias"))?;
        expect_len(&final_layer_norm_w, hidden, &format!("{ffn_norm}.weight"))?;
        expect_len(&final_layer_norm_b, hidden, &format!("{ffn_norm}.bias"))?;

        let fc1 = load_mat(model, &format!("{prefix}.fc1.weight"), false, opts)?;
        let fc1_b = load_vec(model, &format!("{prefix}.fc1.bias"))?;
        let fc2 = load_mat(model, &format!("{prefix}.fc2.weight"), false, opts)?;
        let fc2_b = load_vec(model, &format!("{prefix}.fc2.bias"))?;
        expect_shaped(&fc1, cfg.ffn_dim, hidden, &format!("{prefix}.fc1"))?;
        expect_shaped(&fc2, hidden, cfg.ffn_dim, &format!("{prefix}.fc2"))?;
        expect_len(&fc1_b, cfg.ffn_dim, &format!("{prefix}.fc1.bias"))?;
        expect_len(&fc2_b, hidden, &format!("{prefix}.fc2.bias"))?;

        layers.push(MiniCpmoWhisperLayer {
            self_attn_layer_norm_w,
            self_attn_layer_norm_b,
            q,
            q_b,
            k,
            v,
            v_b,
            out,
            out_b,
            final_layer_norm_w,
            final_layer_norm_b,
            fc1,
            fc1_b,
            fc2,
            fc2_b,
        });
    }

    let projector_in = cfg.ffn_dim / 4;
    let projector = MiniCpmoProjector {
        linear1: load_mat(model, "audio_projection_layer.linear1.weight", false, opts)?,
        linear1_bias: load_vec(model, "audio_projection_layer.linear1.bias")?,
        linear2: load_mat(model, "audio_projection_layer.linear2.weight", false, opts)?,
        linear2_bias: load_vec(model, "audio_projection_layer.linear2.bias")?,
    };
    expect_shaped(
        &projector.linear1,
        cfg.text_hidden_size,
        projector_in,
        "audio_projection_layer.linear1",
    )?;
    expect_len(
        &projector.linear1_bias,
        cfg.text_hidden_size,
        "audio_projection_layer.linear1.bias",
    )?;
    expect_shaped(
        &projector.linear2,
        cfg.text_hidden_size,
        cfg.text_hidden_size,
        "audio_projection_layer.linear2",
    )?;
    expect_len(
        &projector.linear2_bias,
        cfg.text_hidden_size,
        "audio_projection_layer.linear2.bias",
    )?;

    let q_width = cfg.num_heads * cfg.head_dim;
    let matvec_columns = hidden
        .max(q_width)
        .max(cfg.ffn_dim)
        .max(cfg.text_hidden_size)
        .max(projector_in);
    Ok(AudioTower {
        cfg: cfg.clone(),
        inner: AudioTowerInner::MiniCpmo(Box::new(MiniCpmoWhisperTower {
            conv1,
            conv2,
            embed_positions,
            max_source_positions,
            layer_norm_w,
            layer_norm_b,
            layers,
            projector,
            matvec_columns,
        })),
    })
}

impl AudioTower {
    pub fn config(&self) -> &AudioConfig {
        &self.cfg
    }

    /// Whether this tower is the LFM3-Omni variant whose device kernels exist.
    pub fn is_lfm3(&self) -> bool {
        matches!(self.inner, AudioTowerInner::Lfm3 { .. })
    }

    fn lfm3(&self) -> Lfm3TowerView<'_> {
        match &self.inner {
            AudioTowerInner::Lfm3 {
                downsampler,
                embedding_norm,
                layers,
                projector,
                inv_freq,
                matvec_columns,
            } => Lfm3TowerView {
                cfg: &self.cfg,
                downsampler,
                embedding_norm,
                layers,
                projector,
                inv_freq,
                matvec_columns: *matvec_columns,
            },
            AudioTowerInner::MiniCpmo(_) => {
                panic!("audio tower is MiniCPM-o Whisper, not LFM3-Omni")
            }
        }
    }

    pub fn downsampler(&self) -> &Downsampler {
        self.lfm3().downsampler
    }

    pub fn layers(&self) -> &[TowerLayer] {
        self.lfm3().layers
    }

    pub fn projector(&self) -> &Projector {
        self.lfm3().projector
    }

    pub fn embedding_norm(&self) -> &[f32] {
        &self.lfm3().embedding_norm.values
    }

    pub fn inv_freq(&self) -> &[f64] {
        self.lfm3().inv_freq
    }

    /// Runs the tower over one log-mel matrix per clip and returns, per clip,
    /// one projected row per audio token: `[clip][token][text_hidden_size]`.
    ///
    /// `log_mels[clip][mel_bin][frame]` is what the front end produces.
    pub fn encode(&self, log_mels: &[Vec<Vec<f64>>]) -> Result<Vec<Vec<Vec<f32>>>, AudioError> {
        match &self.inner {
            AudioTowerInner::Lfm3 { .. } => self.lfm3().encode(log_mels),
            AudioTowerInner::MiniCpmo(tower) => tower.encode(&self.cfg, log_mels),
        }
    }
}

impl Lfm3TowerView<'_> {
    /// Runs the tower over one log-mel matrix per clip and returns, per clip,
    /// one projected row per audio token: `[clip][token][text_hidden_size]`.
    ///
    /// `log_mels[clip][mel_bin][frame]` is what
    /// `FeatureExtractor::log_mel` produces.
    fn encode(&self, log_mels: &[Vec<Vec<f64>>]) -> Result<Vec<Vec<Vec<f32>>>, AudioError> {
        let cfg = self.cfg;
        let mut clips = Vec::with_capacity(log_mels.len());
        for (index, mel) in log_mels.iter().enumerate() {
            if mel.len() != cfg.num_mel_bins {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} has {} mel bins, want {}",
                    mel.len(),
                    cfg.num_mel_bins
                )));
            }
            let frames = mel.first().map_or(0, Vec::len);
            if mel.iter().any(|row| row.len() != frames) {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} has ragged mel rows"
                )));
            }
            let mut scratch = MatvecScratch::new(self.matvec_columns);
            let (sequence, tokens) = self.downsample(mel, frames, &mut scratch)?;
            let encoded = self.stack(&sequence, tokens, &mut scratch)?;
            let want = cfg.num_encoder_tokens(frames);
            if tokens != want {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} downsampled to {tokens} tokens, want \
                     ceil({frames}/{})={want}",
                    cfg.feature_extractor.encoder_stride
                )));
            }
            let mut rows = Vec::with_capacity(tokens);
            for t in 0..tokens {
                rows.push(self.project(
                    &encoded[t * cfg.hidden_size..(t + 1) * cfg.hidden_size],
                    &mut scratch,
                )?);
            }
            clips.push(rows);
        }
        Ok(clips)
    }

    /// The convolution downsampler over one clip:
    /// `[mel_bin][frames]` f64 becomes `[tokens][hidden]` f32, returned flat
    /// with the token count.
    fn downsample(
        &self,
        mel: &[Vec<f64>],
        frames: usize,
        scratch: &mut MatvecScratch,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let cfg = self.cfg;
        let channels = cfg.conv_channels;
        if frames == 0 {
            return Err(AudioError::Shape("audio: empty mel clip".to_string()));
        }
        let mut plane = vec![0.0f32; cfg.num_mel_bins * frames];
        for bin in 0..cfg.num_mel_bins {
            for frame in 0..frames {
                plane[bin * frames + frame] = mel[bin][frame] as f32;
            }
        }
        let mut height = cfg.num_mel_bins;
        let mut width = frames;

        // conv_in is dense (one input channel); conv_mid and conv_end are
        // depthwise, one 3x3 tap set per channel. Each convolution halves both
        // dimensions, and a SiLU follows every convolution and projection except
        // the final lin_out.
        let (next, out_height, out_width) =
            self.convolve(&plane, &self.downsampler.conv_in, 1, 1, height, width)?;
        plane = next;
        (height, width) = (out_height, out_width);
        silu_in_place(&mut plane);

        let (next, out_height, out_width) = self.convolve(
            &plane,
            &self.downsampler.conv_mid,
            channels,
            channels,
            height,
            width,
        )?;
        (height, width) = (out_height, out_width);
        plane = self.pointwise(
            &next,
            channels,
            height,
            width,
            &self.downsampler.lin_mid,
            &self.downsampler.lin_mid_bias,
            scratch,
        )?;
        silu_in_place(&mut plane);

        let (next, out_height, out_width) = self.convolve(
            &plane,
            &self.downsampler.conv_end,
            channels,
            channels,
            height,
            width,
        )?;
        (height, width) = (out_height, out_width);
        plane = self.pointwise(
            &next,
            channels,
            height,
            width,
            &self.downsampler.lin_end,
            &self.downsampler.lin_end_bias,
            scratch,
        )?;
        silu_in_place(&mut plane);

        // lin_out sees the plane flattened as [channel][row] per frame, with the
        // frame as the sequence axis of the length-1 convolution.
        let hidden = cfg.hidden_size;
        let flattened = channels * height;
        let mut sequence = vec![0.0f32; width * hidden];
        let mut column = vec![0.0f32; flattened];
        let mut projected = vec![0.0f32; hidden];
        for frame in 0..width {
            for channel in 0..channels {
                let base = channel * height * width;
                for row in 0..height {
                    column[channel * height + row] = plane[base + row * width + frame];
                }
            }
            linear(&mut projected, &self.downsampler.lin_out, &column, scratch)?;
            for out in 0..hidden {
                sequence[frame * hidden + out] =
                    projected[out] + self.downsampler.lin_out_bias.values[out];
            }
        }
        Ok((sequence, width))
    }

    /// One stride-2 3x3 convolution stage, run into a freshly sized plane.
    fn convolve(
        &self,
        src: &[f32],
        taps: &ConvTaps,
        in_channels: usize,
        groups: usize,
        height: usize,
        width: usize,
    ) -> Result<(Vec<f32>, usize, usize), AudioError> {
        let channels = self.cfg.conv_channels;
        let geometry = Conv2dGeometry {
            in_channels,
            height,
            width,
            out_channels: channels,
            groups,
            stride: 2,
        };
        let (out_height, out_width) = (geometry.out_height(), geometry.out_width());
        let mut dst = vec![0.0f32; channels * out_height * out_width];
        conv2d_3x3(&mut dst, src, &taps.weight, &taps.bias, geometry)
            .map_err(|err| AudioError::Shape(format!("audio: {err}")))?;
        Ok((dst, out_height, out_width))
    }

    /// One 1x1 convolution over a channel-major plane: a matvec per pixel.
    #[allow(clippy::too_many_arguments)]
    fn pointwise(
        &self,
        src: &[f32],
        channels: usize,
        height: usize,
        width: usize,
        weight: &Weight,
        bias: &LoadedVec,
        scratch: &mut MatvecScratch,
    ) -> Result<Vec<f32>, AudioError> {
        let pixels = height * width;
        let mut dst = vec![0.0f32; src.len()];
        let mut column = vec![0.0f32; channels];
        let mut projected = vec![0.0f32; channels];
        for pixel in 0..pixels {
            for channel in 0..channels {
                column[channel] = src[channel * pixels + pixel];
            }
            linear(&mut projected, weight, &column, scratch)?;
            for channel in 0..channels {
                dst[channel * pixels + pixel] = projected[channel] + bias.values[channel];
            }
        }
        Ok(dst)
    }

    /// The pre-norm layer stack plus the final embedding norm: `[tokens][hidden]`
    /// in and out, flat.
    fn stack(
        &self,
        sequence: &[f32],
        tokens: usize,
        scratch: &mut MatvecScratch,
    ) -> Result<Vec<f32>, AudioError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size;
        let mut h = sequence.to_vec();
        let mut normed = vec![0.0f32; hidden];
        for layer in self.layers {
            if let Some(attention) = &layer.attention {
                self.attend(
                    attention,
                    &layer.operator_norm,
                    &mut h,
                    tokens,
                    &mut normed,
                    scratch,
                )?;
            } else if let Some(short_conv) = &layer.short_conv {
                self.short_conv(
                    short_conv,
                    &layer.operator_norm,
                    &mut h,
                    tokens,
                    &mut normed,
                    scratch,
                )?;
            }
            crate::multimodal::tower_feed_forward(
                &layer.w1,
                &layer.w2,
                &layer.w3,
                &layer.ffn_norm.values,
                self.cfg.norm_eps,
                self.cfg.hidden_size,
                self.cfg.ffn_dim,
                &mut h,
                scratch,
            )?;
        }
        let mut out = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            rms_norm(
                &mut out[t * hidden..(t + 1) * hidden],
                &h[t * hidden..(t + 1) * hidden],
                &self.embedding_norm.values,
                cfg.norm_eps,
            );
        }
        Ok(out)
    }

    /// One causal sliding-window attention block: pre-norm, Q/K/V, a per-head
    /// RMSNorm on Q and K, full 1D RoPE, then windowed causal attention and the
    /// output projection, added to the residual stream.
    fn attend(
        &self,
        block: &AttentionBlock,
        operator_norm: &LoadedVec,
        h: &mut [f32],
        tokens: usize,
        normed: &mut [f32],
        scratch: &mut MatvecScratch,
    ) -> Result<(), AudioError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let mut q = vec![0.0f32; tokens * q_dim];
        let mut k = vec![0.0f32; tokens * kv_dim];
        let mut v = vec![0.0f32; tokens * kv_dim];
        for t in 0..tokens {
            rms_norm(
                normed,
                &h[t * hidden..(t + 1) * hidden],
                &operator_norm.values,
                cfg.norm_eps,
            );
            linear(
                &mut q[t * q_dim..(t + 1) * q_dim],
                &block.q,
                normed,
                scratch,
            )?;
            linear(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                &block.k,
                normed,
                scratch,
            )?;
            linear(
                &mut v[t * kv_dim..(t + 1) * kv_dim],
                &block.v,
                normed,
                scratch,
            )?;
        }

        let mut head = vec![0.0f32; head_dim];
        for t in 0..tokens {
            for hi in 0..heads {
                let base = t * q_dim + hi * head_dim;
                rms_norm(
                    &mut head,
                    &q[base..base + head_dim],
                    &block.q_norm.values,
                    cfg.norm_eps,
                );
                q[base..base + head_dim].copy_from_slice(&head);
            }
            for hi in 0..kv_heads {
                let base = t * kv_dim + hi * head_dim;
                rms_norm(
                    &mut head,
                    &k[base..base + head_dim],
                    &block.k_norm.values,
                    cfg.norm_eps,
                );
                k[base..base + head_dim].copy_from_slice(&head);
            }
            apply_rope(
                &mut q[t * q_dim..(t + 1) * q_dim],
                heads,
                head_dim,
                t,
                self.inv_freq,
                1.0,
            );
            apply_rope(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                kv_heads,
                head_dim,
                t,
                self.inv_freq,
                1.0,
            );
        }

        let mut attended = vec![0.0f32; tokens * q_dim];
        let mut scores = vec![0.0f32; tokens];
        // Query t sees keys in [t - window + 1, t], which is the cached form's
        // window at position t; an unbounded window is the plain causal mask.
        let mask = match cfg.sliding_window {
            usize::MAX => AttentionMask::Causal,
            window => AttentionMask::CausalWindow(window),
        };
        for t in 0..tokens {
            cached_attention(
                &mut attended[t * q_dim..(t + 1) * q_dim],
                CachedAttentionInputs {
                    query: &q[t * q_dim..(t + 1) * q_dim],
                    keys: &k,
                    values: &v,
                    sinks: None,
                    bias: None,
                },
                &mut scores,
                CachedAttentionGeometry {
                    heads,
                    kv_heads,
                    head_dim,
                    position: t,
                    count: 1,
                    mask,
                    scaling: 1.0 / (head_dim as f32).sqrt(),
                },
            )
            .map_err(AudioError::Shape)?;
        }

        let mut projected = vec![0.0f32; hidden];
        for t in 0..tokens {
            linear(
                &mut projected,
                &block.o,
                &attended[t * q_dim..(t + 1) * q_dim],
                scratch,
            )?;
            for d in 0..hidden {
                h[t * hidden + d] += projected[d];
            }
        }
        Ok(())
    }

    /// One LFM2 short-conv block: pre-norm, then one shared short-conv step per
    /// token, added to the residual stream.
    ///
    /// The clip has no state of its own: the step's recurrent buffer starts
    /// zeroed and every token advances it, which is the same arithmetic as
    /// holding the whole clip's gated inputs.
    fn short_conv(
        &self,
        block: &ShortConvBlock,
        operator_norm: &LoadedVec,
        h: &mut [f32],
        tokens: usize,
        normed: &mut [f32],
        scratch: &mut MatvecScratch,
    ) -> Result<(), AudioError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size;
        let mut state = vec![0.0f32; (cfg.conv_kernel_size - 1) * hidden];
        let mut proj = vec![0.0f32; 3 * hidden];
        let mut gated = vec![0.0f32; hidden];
        let mut conv = vec![0.0f32; hidden];
        let mut residual = vec![0.0f32; hidden];
        for t in 0..tokens {
            rms_norm(
                normed,
                &h[t * hidden..(t + 1) * hidden],
                &operator_norm.values,
                cfg.norm_eps,
            );
            short_conv_token(
                &mut residual,
                normed,
                &block.in_proj,
                &block.out_proj,
                &block.kernel,
                &mut state,
                ShortConvScratch {
                    proj: &mut proj,
                    gated: &mut gated,
                    conv: &mut conv,
                    quant_q16: &mut scratch.q16,
                    quant_scales: &mut scratch.scales,
                },
            )?;
            for d in 0..hidden {
                h[t * hidden + d] += residual[d];
            }
        }
        Ok(())
    }

    /// The projector: LayerNorm, `linear_1`, exact GELU, `linear_2`.
    fn project(&self, x: &[f32], scratch: &mut MatvecScratch) -> Result<Vec<f32>, AudioError> {
        let cfg = self.cfg;
        let hidden = cfg.hidden_size;
        let out_dim = cfg.text_hidden_size;
        let mut normed = vec![0.0f32; hidden];
        layer_norm(
            x,
            &mut normed,
            &self.projector.norm_w.values,
            &self.projector.norm_b.values,
            PROJECTOR_LAYER_NORM_EPS,
        );
        let out = crate::multimodal::tower_mlp_project(
            &self.projector.linear1,
            Some(&self.projector.linear1_bias.values),
            &self.projector.linear2,
            Some(&self.projector.linear2_bias.values),
            out_dim,
            out_dim,
            &normed,
            scratch,
        )?;
        Ok(out)
    }
}

impl MiniCpmoWhisperTower {
    /// Runs Whisper's convolutions, bidirectional encoder layers, ReLU
    /// projector and `AvgPool1d` over one clip per entry of `log_mels`, each
    /// `[mel_bin][frame]`.
    fn encode(
        &self,
        cfg: &AudioConfig,
        log_mels: &[Vec<Vec<f64>>],
    ) -> Result<Vec<Vec<Vec<f32>>>, AudioError> {
        let hidden = cfg.hidden_size;
        let out_dim = cfg.text_hidden_size;
        let pool_step = cfg.audio_pool_step;
        if cfg.ffn_dim / 4 != hidden {
            return Err(AudioError::Shape(format!(
                "audio: projector input width {} != encoder hidden {hidden}",
                cfg.ffn_dim / 4
            )));
        }
        let mut scratch = MatvecScratch::new(self.matvec_columns);
        let mut clips = Vec::with_capacity(log_mels.len());
        for (index, mel) in log_mels.iter().enumerate() {
            if mel.len() != cfg.num_mel_bins {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} has {} mel bins, want {}",
                    mel.len(),
                    cfg.num_mel_bins
                )));
            }
            let frames = mel.first().map_or(0, Vec::len);
            if mel.iter().any(|row| row.len() != frames) {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} has ragged mel rows"
                )));
            }
            let t_frames = whisper_conv_frames(frames);
            if t_frames > self.max_source_positions {
                return Err(AudioError::Shape(format!(
                    "audio: clip {index} has {t_frames} encoder frames, exceeding \
                     max_source_positions {}",
                    self.max_source_positions
                )));
            }
            if t_frames < pool_step {
                clips.push(Vec::new());
                continue;
            }

            let mut plane = vec![0.0f32; cfg.num_mel_bins * frames];
            for bin in 0..cfg.num_mel_bins {
                for frame in 0..frames {
                    plane[bin * frames + frame] = mel[bin][frame] as f32;
                }
            }
            let mut conv1 = conv1d_3_tap(&plane, &self.conv1, frames, 1);
            for value in &mut conv1 {
                *value = gelu_exact(*value);
            }
            let mut conv2 = conv1d_3_tap(&conv1, &self.conv2, frames, 2);
            for value in &mut conv2 {
                *value = gelu_exact(*value);
            }
            debug_assert_eq!(conv2.len(), hidden * t_frames);

            let mut h = vec![0.0f32; t_frames * hidden];
            for t in 0..t_frames {
                for d in 0..hidden {
                    h[t * hidden + d] =
                        conv2[d * t_frames + t] + self.embed_positions.values[t * hidden + d];
                }
            }

            let heads = cfg.num_heads;
            let head_dim = cfg.head_dim;
            // Whisper prescales the query projection by `1 / sqrt(head_dim)`
            // before the dot product.
            let scaling = 1.0 / (head_dim as f32).sqrt();
            let geometry = EncoderAttentionGeometry {
                heads,
                kv_heads: heads,
                head_dim,
                scaling: 1.0,
            };
            let mut normed = vec![0.0f32; hidden];
            let mut q = vec![0.0f32; t_frames * hidden];
            let mut k = vec![0.0f32; t_frames * hidden];
            let mut v = vec![0.0f32; t_frames * hidden];
            let mut attended = vec![0.0f32; t_frames * hidden];
            let mut scores = vec![0.0f32; t_frames];
            let mut layer_out = vec![0.0f32; hidden];
            let mut ffn_mid = vec![0.0f32; cfg.ffn_dim];

            for layer in &self.layers {
                for t in 0..t_frames {
                    layer_norm(
                        &h[t * hidden..(t + 1) * hidden],
                        &mut normed,
                        &layer.self_attn_layer_norm_w.values,
                        &layer.self_attn_layer_norm_b.values,
                        cfg.norm_eps,
                    );
                    let q_row = &mut q[t * hidden..(t + 1) * hidden];
                    linear(&mut *q_row, &layer.q, &normed, &mut scratch)?;
                    for (slot, &bias) in q_row.iter_mut().zip(&layer.q_b.values) {
                        *slot = (*slot + bias) * scaling;
                    }
                    let k_row = &mut k[t * hidden..(t + 1) * hidden];
                    linear(&mut *k_row, &layer.k, &normed, &mut scratch)?;
                    let v_row = &mut v[t * hidden..(t + 1) * hidden];
                    linear(&mut *v_row, &layer.v, &normed, &mut scratch)?;
                    for (slot, &bias) in v_row.iter_mut().zip(&layer.v_b.values) {
                        *slot += bias;
                    }
                }
                encoder_attention(
                    &mut attended,
                    EncoderAttentionInputs {
                        query: &q,
                        keys: &k,
                        values: &v,
                    },
                    &mut scores,
                    geometry,
                )
                .map_err(AudioError::Shape)?;
                for t in 0..t_frames {
                    linear(
                        &mut layer_out,
                        &layer.out,
                        &attended[t * hidden..(t + 1) * hidden],
                        &mut scratch,
                    )?;
                    for (slot, &bias) in layer_out.iter_mut().zip(&layer.out_b.values) {
                        *slot += bias;
                    }
                    for (slot, &value) in h[t * hidden..(t + 1) * hidden].iter_mut().zip(&layer_out)
                    {
                        *slot += value;
                    }
                }

                for t in 0..t_frames {
                    layer_norm(
                        &h[t * hidden..(t + 1) * hidden],
                        &mut normed,
                        &layer.final_layer_norm_w.values,
                        &layer.final_layer_norm_b.values,
                        cfg.norm_eps,
                    );
                    linear(&mut ffn_mid, &layer.fc1, &normed, &mut scratch)?;
                    for (slot, &bias) in ffn_mid.iter_mut().zip(&layer.fc1_b.values) {
                        *slot += bias;
                    }
                    for value in &mut ffn_mid {
                        *value = gelu_exact(*value);
                    }
                    linear(&mut layer_out, &layer.fc2, &ffn_mid, &mut scratch)?;
                    for (slot, &bias) in layer_out.iter_mut().zip(&layer.fc2_b.values) {
                        *slot += bias;
                    }
                    for (slot, &value) in h[t * hidden..(t + 1) * hidden].iter_mut().zip(&layer_out)
                    {
                        *slot += value;
                    }
                }
            }

            let mut encoded = vec![0.0f32; t_frames * hidden];
            for t in 0..t_frames {
                layer_norm(
                    &h[t * hidden..(t + 1) * hidden],
                    &mut encoded[t * hidden..(t + 1) * hidden],
                    &self.layer_norm_w.values,
                    &self.layer_norm_b.values,
                    cfg.norm_eps,
                );
            }

            let mut projected = vec![0.0f32; t_frames * out_dim];
            let mut projector_mid = vec![0.0f32; out_dim];
            let mut projector_out = vec![0.0f32; out_dim];
            for t in 0..t_frames {
                linear(
                    &mut projector_mid,
                    &self.projector.linear1,
                    &encoded[t * hidden..(t + 1) * hidden],
                    &mut scratch,
                )?;
                for (slot, &bias) in projector_mid
                    .iter_mut()
                    .zip(&self.projector.linear1_bias.values)
                {
                    *slot = (*slot + bias).max(0.0);
                }
                linear(
                    &mut projector_out,
                    &self.projector.linear2,
                    &projector_mid,
                    &mut scratch,
                )?;
                for (slot, &bias) in projector_out
                    .iter_mut()
                    .zip(&self.projector.linear2_bias.values)
                {
                    *slot += bias;
                }
                projected[t * out_dim..(t + 1) * out_dim].copy_from_slice(&projector_out);
            }

            let tokens = whisper_pooled_tokens(frames, pool_step);
            debug_assert_eq!(tokens, t_frames / pool_step);
            let mut rows = Vec::with_capacity(tokens);
            for token in 0..tokens {
                let start = token * pool_step;
                let mut row = vec![0.0f32; out_dim];
                for j in 0..pool_step {
                    let frame = &projected[(start + j) * out_dim..(start + j + 1) * out_dim];
                    for (slot, &value) in row.iter_mut().zip(frame) {
                        *slot += value;
                    }
                }
                let divisor = pool_step as f32;
                for value in &mut row {
                    *value /= divisor;
                }
                rows.push(row);
            }
            clips.push(rows);
        }
        Ok(clips)
    }
}

/// One padded `Conv1d(kernel=3)` over a `[in_channels][frames]` plane, written
/// as `[out_channels][out_frames]`; `stride` 1 keeps the frame count, stride 2
/// halves it with ceiling.
fn conv1d_3_tap(src: &[f32], taps: &WhisperConv1d, frames: usize, stride: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), taps.in_channels * frames);
    let out_frames = if frames == 0 {
        0
    } else {
        (frames - 1) / stride + 1
    };
    let mut dst = vec![0.0f32; taps.out_channels * out_frames];
    for out_channel in 0..taps.out_channels {
        let weight_base = out_channel * taps.in_channels * 3;
        let dst_base = out_channel * out_frames;
        for t in 0..out_frames {
            let mut acc = taps.bias[out_channel];
            let first = t as isize * stride as isize - 1;
            for in_channel in 0..taps.in_channels {
                let src_base = in_channel * frames;
                let weight = weight_base + in_channel * 3;
                for tap in 0..3isize {
                    let index = first + tap;
                    if index >= 0 && (index as usize) < frames {
                        acc += taps.weight[weight + tap as usize] * src[src_base + index as usize];
                    }
                }
            }
            dst[dst_base + t] = acc;
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_from(json: &str) -> Result<Option<AudioConfig>, LoadError> {
        let cfg = mantle_model::load_hf_config_bytes(json.as_bytes()).expect("parse the config");
        audio_config_from_hf_config(&cfg, None)
    }

    /// The Omni tower config with the block size adjustment the checkpoint
    /// declares. `text_config` is overridable per test.
    fn omni_json(text: &str) -> String {
        format!(
            r#"{{
                "model_type": "lfm3_omni",
                "hidden_size": 2048,
                "audio_encoder_config": {{
                    "model_type": "lfm3_omni_encoder",
                    "conv_channels": 256,
                    "hidden_size": 768,
                    "num_mel_bins": 128,
                    "sliding_window": 32,
                    "text_config": {text}
                }}
            }}"#
        )
    }

    fn lfm_text(hidden: usize, intermediate: usize, adjust: bool) -> String {
        format!(
            r#"{{
                "model_type": "lfm2",
                "hidden_size": {hidden},
                "intermediate_size": {intermediate},
                "block_auto_adjust_ff_dim": {adjust},
                "block_ffn_dim_multiplier": 1.0,
                "block_multiple_of": 256,
                "conv_L_cache": 3,
                "norm_eps": 1e-5,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "num_hidden_layers": 2,
                "layer_types": ["conv", "full_attention"],
                "rope_parameters": {{"rope_theta": 1000000.0, "rope_type": "default"}}
            }}"#
        )
    }

    #[test]
    fn the_feed_forward_width_follows_the_block_adjustment() {
        let cfg = config_from(&omni_json(&lfm_text(768, 2560, true)))
            .expect("build")
            .expect("declared");
        // int(2 * 2560 / 3) = 1706, rounded up to a multiple of 256.
        assert_eq!(cfg.ffn_dim, 1792);
        assert_eq!(cfg.head_dim, 96);
        assert_eq!(cfg.text_hidden_size, 2048);
        assert_eq!(cfg.sliding_window, 32);
        assert_eq!(cfg.conv_kernel_size, 3);
        assert_eq!(cfg.num_layers, 2);
        assert!(!cfg.is_attention(0) && cfg.is_attention(1));

        let cfg = config_from(&omni_json(&lfm_text(768, 2560, false)))
            .expect("build")
            .expect("declared");
        assert_eq!(cfg.ffn_dim, 2560, "the adjustment is off");
    }

    #[test]
    fn a_tower_without_a_nested_text_config_is_refused() {
        let json = r#"{
            "model_type": "lfm3_omni",
            "hidden_size": 2048,
            "audio_encoder_config": {"conv_channels": 256, "hidden_size": 768, "num_mel_bins": 128}
        }"#;
        let err = config_from(json).expect_err("no tower stack");
        assert!(
            err.to_string().contains("text_config"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_hidden_size_mismatch_between_encoder_and_tower_is_refused() {
        let err = config_from(&omni_json(&lfm_text(768, 2560, true).replace("768", "512")))
            .expect_err("tower and encoder widths disagree");
        assert!(
            err.to_string().contains("hidden_size 512"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn layer_types_default_to_attention_for_every_layer() {
        let text =
            lfm_text(768, 2560, true).replace(r#""layer_types": ["conv", "full_attention"],"#, "");
        let cfg = config_from(&omni_json(&text))
            .expect("build")
            .expect("declared");
        assert_eq!(cfg.layer_types, vec!["full_attention"; 2]);
    }

    #[test]
    fn a_processor_block_replaces_the_canonical_front_end() {
        let cfg =
            mantle_model::load_hf_config_bytes(omni_json(&lfm_text(768, 2560, true)).as_bytes())
                .expect("parse the config");
        let processor = mantle_model::load_processor_config_bytes(
            br#"{"feature_extractor": {
                "feature_size": 128, "sampling_rate": 16000, "n_fft": 400,
                "hop_length": 160, "win_length": 400, "log_floor": -12.0,
                "normalization_offset": 4.0, "normalization_divisor": 4.0,
                "encoder_stride": 8, "padding_value": 0.0
            }}"#,
        )
        .expect("parse the processor")
        .expect("a feature extractor");
        let audio = audio_config_from_hf_config(&cfg, Some(&processor))
            .expect("build")
            .expect("declared");
        assert_eq!(audio.feature_extractor, FeatureExtractorConfig::default());

        // A block replacing the front end with a different mel count than the
        // tower declares is refused rather than resized.
        let processor = mantle_model::load_processor_config_bytes(
            br#"{"feature_extractor": {"feature_size": 80, "sampling_rate": 16000,
                "n_fft": 400, "hop_length": 160, "encoder_stride": 8}}"#,
        )
        .expect("parse the processor");
        let err = audio_config_from_hf_config(&cfg, processor.as_ref())
            .expect_err("feature_size 80 does not match 128 mel bins");
        assert!(
            err.to_string().contains("feature_size 80"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_config_without_an_audio_encoder_has_no_tower() {
        let cfg = mantle_model::load_hf_config_bytes(br#"{"model_type": "lfm3"}"#)
            .expect("parse the config");
        assert!(
            audio_config_from_hf_config(&cfg, None)
                .expect("build")
                .is_none()
        );
    }
}
