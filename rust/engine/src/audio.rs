//! LFM3-Omni audio tower and projector, ported from
//! `internal/backend/simd/audio_lfm3omni.go`.
//!
//! One clip of log-mel frames becomes the text-embedding rows the decoder
//! splices into the prompt: a stride-8 convolution downsampler over the
//! (mel bin, frame) plane, a pre-norm stack of short-conv and
//! sliding-window-attention blocks, and a LayerNorm/GELU projector onto the
//! decoder's hidden size. HF's `Lfm3OmniDownsampler`, `Lfm2Model` and
//! `Lfm3OmniProjector` are the reference implementations.
//!
//! The front end is not here: `mantle-audio` owns WAV to log-mel in f64, and
//! the downsampler narrows that to f32 as it builds the first convolution's
//! input. That cast belongs to the tower; narrowing earlier changes the values a
//! fixture sees and reads as a front-end bug.
//!
//! Weights stay in the container mapping and matvecs go through the engine's
//! `matvec`, so a quantized tower costs no separate decode path. The only
//! weights read out as f32 are the convolution kernels, whose taps a matvec
//! cannot express.

use std::fmt;

use mantle_audio::FeatureExtractorConfig;
use mantle_model::{HFConfig, ProcessorConfig};
use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::conv::{Conv2dGeometry, conv2d_s2_p1_k3};
use mantle_ops::norm::{layer_norm, rms_norm};
use mantle_ops::rope::apply_rope;
use mantle_ops::softmax::softmax;

use crate::forward::matvec;
use crate::loader::{LoadError, LoadOptions, load_conv_kernel, load_mat, load_vec, to_usize};
use crate::model::{Mat, ModelFile};
use crate::runtime::{ConvKernel, LoadedVec, Weight};

/// `nn.LayerNorm`'s default epsilon, which the audio projector uses. It is not
/// the `projector_layer_norm_eps` the Omni config also carries.
const PROJECTOR_LAYER_NORM_EPS: f32 = 1e-5;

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
}

impl AudioConfig {
    /// Tokens one clip of `frames` log-mel frames becomes: `ceil(frames / 8)`.
    pub fn num_encoder_tokens(&self, frames: usize) -> usize {
        self.feature_extractor.num_encoder_tokens(frames)
    }

    /// Whether layer `index` attends, as opposed to running a short
    /// convolution.
    fn is_attention(&self, index: usize) -> bool {
        self.layer_types
            .get(index)
            .is_some_and(|kind| kind == "full_attention")
    }
}

/// Builds the runtime audio config from the merged HF config plus the packed
/// `processor_config.json`.
///
/// `None` when the config declares no `audio_encoder_config`: the model has no
/// audio tower, which is not an error.
pub fn audio_config_from_hf_config(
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
    }))
}

fn invalid(name: &str, message: &str) -> LoadError {
    LoadError::Shape {
        name: name.to_string(),
        message: message.to_string(),
    }
}

/// Matvec scratch, one per encode call rather than one per matvec.
///
/// The buffers only hold anything for a quantized weight; a dense one ignores
/// them. Both are sized from the widest activation the tower feeds a matvec.
struct Scratch {
    q16: Vec<i16>,
    scales: Vec<f32>,
}

impl Scratch {
    fn new(columns: usize) -> Self {
        Self {
            q16: vec![0i16; columns],
            scales: vec![0.0f32; columns / 32 + 1],
        }
    }
}

/// In-place SiLU, in the exact form the tower uses.
fn silu_in_place(x: &mut [f32]) {
    for value in x.iter_mut() {
        *value = exact_silu(*value);
    }
}

/// One matvec through the engine's shared kernel.
fn linear(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    scratch: &mut Scratch,
) -> Result<(), AudioError> {
    matvec(dst, weight, x, &mut scratch.q16, &mut scratch.scales)
        .map_err(|err| AudioError::Shape(format!("{}: {err}", weight.name())))
}

/// A 3x3 convolution's taps and bias, read out as f32.
///
/// `[out_channels][in_channels / groups][3][3]` has no matrix view, so the taps
/// are copied rather than borrowed.
struct ConvTaps {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

/// The stride-8 downsample: three stride-2 3x3 convolutions interleaved with
/// 1x1 projections over the (mel bin, frame) plane, then a 1x1 projection of
/// the flattened plane onto the tower hidden size. Mel bins and frames both
/// halve, so 8 mel bins and 8 frames become one tower token.
struct Downsampler {
    conv_in: ConvTaps,
    conv_mid: ConvTaps,
    conv_end: ConvTaps,
    lin_mid: Weight,
    lin_mid_bias: LoadedVec,
    lin_end: Weight,
    lin_end_bias: LoadedVec,
    lin_out: Weight,
    lin_out_bias: LoadedVec,
}

/// One short-conv block: the depthwise causal convolution over the gated
/// `in_proj` chunks.
struct ShortConvBlock {
    in_proj: Weight,
    out_proj: Weight,
    kernel: ConvKernel,
}

/// One attention block's projections and their per-head-dim norms.
struct AttentionBlock {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: LoadedVec,
    k_norm: LoadedVec,
}

/// One tower layer: a pre-norm operator (attention or short conv) plus a
/// pre-norm SwiGLU feed-forward.
struct TowerLayer {
    operator_norm: LoadedVec,
    ffn_norm: LoadedVec,
    attention: Option<AttentionBlock>,
    short_conv: Option<ShortConvBlock>,
    w1: Weight,
    w2: Weight,
    w3: Weight,
}

/// The audio projector: LayerNorm, a linear onto the projector width, exact
/// GELU, and a linear onto the decoder hidden size.
struct Projector {
    norm_w: LoadedVec,
    norm_b: LoadedVec,
    linear1: Weight,
    linear1_bias: LoadedVec,
    linear2: Weight,
    linear2_bias: LoadedVec,
}

/// The audio tower: downsampler, layer stack and projector.
pub struct AudioTower {
    cfg: AudioConfig,
    downsampler: Downsampler,
    embedding_norm: LoadedVec,
    layers: Vec<TowerLayer>,
    projector: Projector,
    /// RoPE inverse frequencies, `head_dim / 2` of them, full rotation.
    inv_freq: Vec<f64>,
    /// Widest activation any tower matvec consumes, for [`Scratch`].
    matvec_columns: usize,
}

/// Reads the audio tower and projector out of the container.
///
/// Tensor names are the HF Omni checkpoint's (`model.audio_encoder.*` and
/// `model.audio_projector.*`); every shape is checked against the config rather
/// than assumed.
pub fn load_audio_tower(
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
        downsampler,
        embedding_norm,
        layers,
        projector,
        inv_freq,
        matvec_columns,
    })
}

fn expect_len(vec: &LoadedVec, want: usize, name: &str) -> Result<(), LoadError> {
    if vec.len() != want {
        return Err(invalid(name, &format!("{} values, want {want}", vec.len())));
    }
    Ok(())
}

fn expect_shaped(weight: &Weight, rows: usize, cols: usize, name: &str) -> Result<(), LoadError> {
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

impl AudioTower {
    pub fn config(&self) -> &AudioConfig {
        &self.cfg
    }

    /// Runs the tower over one log-mel matrix per clip and returns, per clip,
    /// one projected row per audio token: `[clip][token][text_hidden_size]`.
    ///
    /// `log_mels[clip][mel_bin][frame]` is what
    /// `FeatureExtractor::log_mel` produces.
    pub fn encode(&self, log_mels: &[Vec<Vec<f64>>]) -> Result<Vec<Vec<Vec<f32>>>, AudioError> {
        let cfg = &self.cfg;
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
            let mut scratch = Scratch::new(self.matvec_columns);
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
        scratch: &mut Scratch,
    ) -> Result<(Vec<f32>, usize), AudioError> {
        let cfg = &self.cfg;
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
        };
        let (out_height, out_width) = (geometry.out_height(), geometry.out_width());
        let mut dst = vec![0.0f32; channels * out_height * out_width];
        conv2d_s2_p1_k3(&mut dst, src, &taps.weight, &taps.bias, geometry)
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
        scratch: &mut Scratch,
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
        scratch: &mut Scratch,
    ) -> Result<Vec<f32>, AudioError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let mut h = sequence.to_vec();
        let mut normed = vec![0.0f32; hidden];
        for layer in &self.layers {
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
            self.feed_forward(layer, &mut h, tokens, &mut normed, scratch)?;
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
        scratch: &mut Scratch,
    ) -> Result<(), AudioError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let groups = heads / kv_heads;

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
                &self.inv_freq,
                1.0,
            );
            apply_rope(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                kv_heads,
                head_dim,
                t,
                &self.inv_freq,
                1.0,
            );
        }

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; tokens * q_dim];
        let mut scores = Vec::with_capacity(cfg.sliding_window.min(tokens));
        for t in 0..tokens {
            // Query t sees keys in [t - window + 1, t].
            let first = t + 1 - cfg.sliding_window.min(t + 1);
            scores.clear();
            for hi in 0..heads {
                let kvh = hi / groups;
                let q_base = t * q_dim + hi * head_dim;
                for key in first..=t {
                    let k_base = key * kv_dim + kvh * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[q_base + d] * k[k_base + d];
                    }
                    scores.push(dot * scale);
                }
                softmax(&mut scores);
                let out_base = t * q_dim + hi * head_dim;
                for (index, key) in (first..=t).enumerate() {
                    let v_base = key * kv_dim + kvh * head_dim;
                    let weight = scores[index];
                    for d in 0..head_dim {
                        attended[out_base + d] += weight * v[v_base + d];
                    }
                }
                scores.clear();
            }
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

    /// One LFM2 short-conv block: pre-norm, `in_proj` into three chunks, a
    /// gated causal depthwise convolution, a multiply by the third chunk and the
    /// output projection, added to the residual stream.
    fn short_conv(
        &self,
        block: &ShortConvBlock,
        operator_norm: &LoadedVec,
        h: &mut [f32],
        tokens: usize,
        normed: &mut [f32],
        scratch: &mut Scratch,
    ) -> Result<(), AudioError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let kernel_len = cfg.conv_kernel_size;
        let pad = kernel_len - 1;

        let mut projected = vec![0.0f32; tokens * 3 * hidden];
        for t in 0..tokens {
            rms_norm(
                normed,
                &h[t * hidden..(t + 1) * hidden],
                &operator_norm.values,
                cfg.norm_eps,
            );
            linear(
                &mut projected[t * 3 * hidden..(t + 1) * 3 * hidden],
                &block.in_proj,
                normed,
                scratch,
            )?;
        }
        // Chunk 0 gates chunk 2; chunk 1 multiplies the convolution's output.
        let mut gated = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            let base = t * 3 * hidden;
            for channel in 0..hidden {
                gated[t * hidden + channel] =
                    projected[base + channel] * projected[base + 2 * hidden + channel];
            }
        }
        let mut convolved = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            let gate_base = t * 3 * hidden + hidden;
            for channel in 0..hidden {
                let taps = block.kernel.row(channel);
                let mut acc = 0.0f32;
                for (index, tap) in taps.iter().enumerate() {
                    let source = t + index;
                    if source < pad {
                        continue;
                    }
                    acc += tap * gated[(source - pad) * hidden + channel];
                }
                convolved[t * hidden + channel] = acc * projected[gate_base + channel];
            }
        }

        let mut residual = vec![0.0f32; hidden];
        for t in 0..tokens {
            linear(
                &mut residual,
                &block.out_proj,
                &convolved[t * hidden..(t + 1) * hidden],
                scratch,
            )?;
            for d in 0..hidden {
                h[t * hidden + d] += residual[d];
            }
        }
        Ok(())
    }

    /// The pre-norm SwiGLU feed-forward: `w2(silu(w1(x)) * w3(x))`.
    fn feed_forward(
        &self,
        layer: &TowerLayer,
        h: &mut [f32],
        tokens: usize,
        normed: &mut [f32],
        scratch: &mut Scratch,
    ) -> Result<(), AudioError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let ffn = cfg.ffn_dim;
        let mut up = vec![0.0f32; ffn];
        let mut gate = vec![0.0f32; ffn];
        let mut down = vec![0.0f32; hidden];
        for t in 0..tokens {
            rms_norm(
                normed,
                &h[t * hidden..(t + 1) * hidden],
                &layer.ffn_norm.values,
                cfg.norm_eps,
            );
            linear(&mut up, &layer.w1, normed, scratch)?;
            linear(&mut gate, &layer.w3, normed, scratch)?;
            for i in 0..ffn {
                up[i] = gate[i] * exact_silu(up[i]);
            }
            linear(&mut down, &layer.w2, &up, scratch)?;
            for d in 0..hidden {
                h[t * hidden + d] += down[d];
            }
        }
        Ok(())
    }

    /// The projector: LayerNorm, `linear_1`, exact GELU, `linear_2`.
    fn project(&self, x: &[f32], scratch: &mut Scratch) -> Result<Vec<f32>, AudioError> {
        let cfg = &self.cfg;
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
        let mut projected = vec![0.0f32; out_dim];
        linear(&mut projected, &self.projector.linear1, &normed, scratch)?;
        for (i, value) in projected.iter_mut().enumerate() {
            *value = gelu_exact(*value + self.projector.linear1_bias.values[i]);
        }
        let mut out = vec![0.0f32; out_dim];
        linear(&mut out, &self.projector.linear2, &projected, scratch)?;
        for (i, value) in out.iter_mut().enumerate() {
            *value += self.projector.linear2_bias.values[i];
        }
        Ok(out)
    }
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
