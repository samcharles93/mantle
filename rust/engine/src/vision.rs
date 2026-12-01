//! LFM3-VL vision tower and multimodal projector, ported from
//! `internal/backend/simd/vision_lfm3vl.go`.
//!
//! A patch payload becomes the text-embedding rows the decoder splices into the
//! prompt: a linear patchifier, a stack of gated depthwise-convolution and
//! bidirectional-attention layers, and a LayerNorm/GELU projector that folds
//! `downsample_factor^2` patches into one output row. HF's `Lfm3VlVisionModel`
//! and `Lfm3VlMultiModalProjector` are the reference implementations.
//!
//! Preprocessing is not here: `mantle_ops::vision` decodes, resizes, normalises
//! and patchifies an image, and hands over patches in merge-block-major order.
//! That order is the tower's index space: positions follow it, the projector
//! merges consecutive runs of it, and only the convolution reindexes onto the
//! raster grid, because a 3x3 window needs spatial neighbours.
//!
//! Weights stay in the container mapping and matvecs go through the engine's
//! `matvec`, so a quantized tower costs no separate decode path. The only
//! weights read out as f32 are the convolution taps, which a matvec cannot
//! express.

use std::fmt;

use mantle_model::{HFConfig, ProcessorConfig};
use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::conv::{Conv2dGeometry, conv2d_3x3};
use mantle_ops::norm::{layer_norm, rms_norm};
use mantle_ops::softmax::softmax;
use mantle_ops::vision::PreprocessConfig;

use crate::forward::{MatvecScratch, linear};
use crate::loader::{
    LoadError, LoadOptions, expect_len, expect_shaped, invalid, load_mat, load_vec, to_usize,
};
use crate::model::ModelFile;
use crate::runtime::{ConvKernel, LoadedVec, Weight};

/// The `model_type` of the vision encoder this build constructs.
///
/// A container whose `vision_config` names another encoder still loads: the
/// text decoder runs, and a media request is refused by name at request time.
const CONSTRUCTED_VISION_MODEL_TYPE: &str = "lfm3_vl_vision";

/// Why a vision encode stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisionError {
    /// The patch payload, its grids, or the sequence the tower built from them
    /// do not match the configuration.
    Shape(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for VisionError {}

/// Failures out of the engine's shared kernels keep the tower's error type, so
/// the tower's own call sites stay plain `?`.
impl From<crate::forward::ForwardError> for VisionError {
    fn from(err: crate::forward::ForwardError) -> Self {
        Self::Shape(err.to_string())
    }
}

/// The vision tower's shape, resolved from the HF config and the processor's
/// image and video blocks.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    /// Patch and merge geometry, the pixel bounds and the normalisation, which
    /// is also the input shape of the patchifier.
    pub preprocess: PreprocessConfig,
    /// Tower width, and the projector's input width.
    pub hidden_size: usize,
    /// Spatial convolution kernel side.
    pub conv_kernel_size: usize,
    /// Feed-forward width.
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// `"full_attention"` or `"conv"` per layer.
    pub layer_types: Vec<String>,
    pub norm_eps: f32,
    pub rope_theta: f64,
    /// Patches per projected row, squared: the projector's merge factor.
    pub downsample_factor: usize,
    pub projector_hidden_size: usize,
    pub projector_layer_norm_eps: f32,
    pub projector_bias: bool,
    /// Decoder hidden size: the projector's output width.
    pub text_hidden_size: usize,
    /// The decoder token one image placeholder is, and one video placeholder.
    pub image_token_id: i32,
    pub video_token_id: i32,
    /// The delimiters a video segment's rows are wrapped in.
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    /// Frame sampling rate the processor declares. A video segment's timestamp
    /// text is derived from it.
    pub video_fps: f64,
}

impl VisionConfig {
    /// Floats per patch row: the patchifier's input width.
    pub fn patch_dim(&self) -> usize {
        self.preprocess.patch_dim()
    }

    /// Rows one image with this `(t, h, w)` patch grid projects to.
    pub fn tokens_per_image(&self, grid: [usize; 3]) -> usize {
        let merge = self.preprocess.merge_size.max(1);
        grid[0] * grid[1] * grid[2] / (merge * merge)
    }

    /// Whether layer `index` attends, as opposed to running a gated
    /// depthwise convolution.
    fn is_attention(&self, index: usize) -> bool {
        self.layer_types
            .get(index)
            .is_some_and(|kind| kind == "full_attention")
    }
}

/// Builds the runtime vision config from the merged HF config plus the packed
/// `processor_config.json`.
///
/// `None` when the config declares no vision encoder, or one this build does
/// not construct. Neither is an error: a checkpoint whose text decoder runs is
/// worth loading, and the refusal belongs at the request that needs the tower.
pub fn vision_config_from_hf_config(
    cfg: &HFConfig,
    processor: Option<&ProcessorConfig>,
) -> Result<Option<VisionConfig>, LoadError> {
    let Some(vision) = &cfg.vision_config else {
        return Ok(None);
    };
    if vision.model_type != CONSTRUCTED_VISION_MODEL_TYPE {
        return Ok(None);
    }
    if vision.hidden_size <= 0 || vision.num_attention_heads <= 0 || vision.num_hidden_layers <= 0 {
        return Err(invalid(
            "vision_config",
            "hidden_size, num_attention_heads and num_hidden_layers must be positive",
        ));
    }
    if vision.num_key_value_heads <= 0 {
        return Err(invalid(
            "vision_config",
            "num_key_value_heads must be positive",
        ));
    }
    if vision.in_channels <= 0 || vision.patch_size <= 0 {
        return Err(invalid(
            "vision_config",
            "patch_size and in_channels must be positive",
        ));
    }
    let hidden_size = to_usize(vision.hidden_size, "vision hidden_size")?;
    let num_heads = to_usize(vision.num_attention_heads, "vision num_attention_heads")?;
    let num_kv_heads = to_usize(vision.num_key_value_heads, "vision num_key_value_heads")?;
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(invalid(
            "vision_config",
            &format!(
                "num_attention_heads {num_heads} is not a multiple of num_key_value_heads {num_kv_heads}"
            ),
        ));
    }
    let head_dim = hidden_size / num_heads;
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(invalid(
            "vision_config",
            &format!("head_dim {head_dim} must be positive and even"),
        ));
    }
    let rope_theta = match &vision.rope_parameters {
        Some(rope) if rope.rope_theta > 0.0 => rope.rope_theta,
        _ => 1e6,
    };
    let merge = if vision.spatial_merge_size > 0 {
        to_usize(vision.spatial_merge_size, "vision spatial_merge_size")?
    } else {
        1
    };
    let temporal = if vision.temporal_patch_size > 0 {
        to_usize(vision.temporal_patch_size, "vision temporal_patch_size")?
    } else {
        1
    };
    let downsample_factor = if cfg.downsample_factor > 0 {
        to_usize(cfg.downsample_factor, "downsample_factor")?
    } else {
        merge
    };
    let num_layers = to_usize(vision.num_hidden_layers, "vision num_hidden_layers")?;
    let layer_types = if vision.layer_types.is_empty() {
        vec!["full_attention".to_string(); num_layers]
    } else {
        vision.layer_types.clone()
    };
    if layer_types.len() != num_layers {
        return Err(invalid(
            "vision_config",
            &format!(
                "layer_types has {} entries, want {num_layers}",
                layer_types.len()
            ),
        ));
    }

    let token_id = |value: i64, name: &str| -> Result<i32, LoadError> {
        i32::try_from(value).map_err(|_| {
            invalid(
                "vision_config",
                &format!("{name} {value} is not a token id"),
            )
        })
    };

    // The tower's own defaults are the canonical LFM3-VL front end: half-and-half
    // normalisation, [65536, 16777216] pixels for an image and [4096, 25165824]
    // for a video frame. A packed processor block replaces them whole.
    let mut preprocess = PreprocessConfig {
        in_channels: to_usize(vision.in_channels, "vision in_channels")?,
        patch_size: to_usize(vision.patch_size, "vision patch_size")?,
        merge_size: merge,
        temporal_patch: temporal,
        image_mean: vec![0.5, 0.5, 0.5],
        image_std: vec![0.5, 0.5, 0.5],
        rescale_factor: 1.0 / 255.0,
        min_pixels: 65536,
        max_pixels: 16777216,
        video_min_pixels: 4096,
        video_max_pixels: 25165824,
    };
    // Two frames per second, as the processor's own default; a declared rate
    // replaces it. The timestamps the video expansion writes come from here.
    let mut video_fps = 2.0;
    if let Some(processor) = processor {
        if let Some(video) = &processor.video_processor
            && video.fps > 0.0
        {
            video_fps = video.fps;
        }
        if let Some(size) = processor
            .video_processor
            .as_ref()
            .and_then(|video| video.size.as_ref())
        {
            if size.shortest_edge > 0 {
                preprocess.video_min_pixels = to_usize(size.shortest_edge, "video shortest_edge")?;
            }
            if size.longest_edge > 0 {
                preprocess.video_max_pixels = to_usize(size.longest_edge, "video longest_edge")?;
            }
        }
        if let Some(image) = &processor.image_processor {
            if image.image_mean.len() == 3 {
                preprocess.image_mean = image.image_mean.clone();
            }
            if image.image_std.len() == 3 {
                preprocess.image_std = image.image_std.clone();
            }
            if image.rescale_factor != 0.0 {
                preprocess.rescale_factor = image.rescale_factor;
            }
            if let Some(size) = &image.size {
                if size.shortest_edge > 0 {
                    preprocess.min_pixels = to_usize(size.shortest_edge, "image shortest_edge")?;
                }
                if size.longest_edge > 0 {
                    preprocess.max_pixels = to_usize(size.longest_edge, "image longest_edge")?;
                }
            }
            if image.patch_size > 0 {
                preprocess.patch_size = to_usize(image.patch_size, "image patch_size")?;
            }
            if image.merge_size > 0 {
                preprocess.merge_size = to_usize(image.merge_size, "image merge_size")?;
            }
            if image.temporal_patch_size > 0 {
                preprocess.temporal_patch =
                    to_usize(image.temporal_patch_size, "image temporal_patch_size")?;
            }
        }
    }

    Ok(Some(VisionConfig {
        preprocess,
        hidden_size,
        conv_kernel_size: to_usize(vision.conv_kernel_size, "vision conv_kernel_size")?,
        intermediate_size: to_usize(vision.intermediate_size, "vision intermediate_size")?,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        layer_types,
        norm_eps: vision.norm_eps as f32,
        rope_theta,
        downsample_factor,
        projector_hidden_size: to_usize(cfg.projector_hidden_size, "projector_hidden_size")?,
        projector_layer_norm_eps: cfg.projector_layer_norm_eps as f32,
        projector_bias: cfg.projector_bias,
        text_hidden_size: to_usize(cfg.hidden_size, "text hidden_size")?,
        image_token_id: token_id(cfg.image_token_id, "image_token_id")?,
        video_token_id: token_id(cfg.video_token_id, "video_token_id")?,
        vision_start_token_id: token_id(cfg.vision_start_token_id, "vision_start_token_id")?,
        vision_end_token_id: token_id(cfg.vision_end_token_id, "vision_end_token_id")?,
        video_fps,
    }))
}

/// One attention segment: the patches of a single frame, `[start, end)` of the
/// flattened patch sequence, on a `height` x `width` patch grid.
struct Frame {
    start: usize,
    end: usize,
    height: usize,
    width: usize,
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

/// One gated depthwise-convolution block: the `in_proj` chunks, the spatial
/// taps and the output projection.
struct ConvBlock {
    in_proj: Weight,
    out_proj: Weight,
    /// `[hidden][kernel][kernel]`, one tap row per channel.
    kernel: ConvKernel,
}

/// One tower layer: a pre-norm operator (attention or convolution) plus a
/// pre-norm SwiGLU feed-forward.
struct TowerLayer {
    operator_norm: LoadedVec,
    ffn_norm: LoadedVec,
    attention: Option<AttentionBlock>,
    conv: Option<ConvBlock>,
    w1: Weight,
    w2: Weight,
    w3: Weight,
}

/// The multimodal projector: LayerNorm, a linear onto the projector width,
/// exact GELU, and a linear onto the decoder hidden size.
///
/// Its LayerNorm epsilon is the config's `projector_layer_norm_eps`, unlike the
/// audio projector, which uses `nn.LayerNorm`'s default.
struct Projector {
    norm_w: LoadedVec,
    norm_b: Option<LoadedVec>,
    linear1: Weight,
    linear1_bias: Option<LoadedVec>,
    linear2: Weight,
    linear2_bias: Option<LoadedVec>,
}

/// The vision tower: patchifier, layer stack and projector.
pub struct VisionTower {
    cfg: VisionConfig,
    patchifier: Weight,
    embedding_norm: LoadedVec,
    layers: Vec<TowerLayer>,
    projector: Projector,
    /// Axial RoPE inverse frequencies, `head_dim / 4` of them per axis.
    inv_freq: Vec<f64>,
    /// Widest activation any tower matvec consumes, for [`MatvecScratch`].
    matvec_columns: usize,
}

fn optional_vec(model: &ModelFile, name: &str) -> Result<Option<LoadedVec>, LoadError> {
    if model.tensor(name).is_none() {
        return Ok(None);
    }
    load_vec(model, name).map(Some)
}

/// Reads the vision tower and projector out of the container.
///
/// Tensor names are the HF LFM3-VL checkpoint's (`model.vision_tower.*` and
/// `model.multi_modal_projector.*`); every shape is checked against the config
/// rather than assumed.
pub fn load_vision_tower(
    model: &ModelFile,
    cfg: &VisionConfig,
    opts: &LoadOptions,
) -> Result<VisionTower, LoadError> {
    let hidden = cfg.hidden_size;
    let patch_dim = cfg.patch_dim();

    let patchifier = load_mat(model, "model.vision_tower.patchifier.weight", false, opts)?;
    expect_shaped(&patchifier, hidden, patch_dim, "vision_tower.patchifier")?;
    let embedding_norm = load_vec(model, "model.vision_tower.embedding_norm.weight")?;
    expect_len(&embedding_norm, hidden, "vision_tower.embedding_norm")?;

    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for index in 0..cfg.num_layers {
        let prefix = format!("model.vision_tower.layers.{index}");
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
        expect_shaped(&w1, cfg.intermediate_size, hidden, &prefix)?;
        expect_shaped(&w2, hidden, cfg.intermediate_size, &prefix)?;
        expect_shaped(&w3, cfg.intermediate_size, hidden, &prefix)?;

        let (attention, conv) = if cfg.is_attention(index) {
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
            let kernel =
                load_spatial_kernel(model, &format!("{prefix}.conv.spatial_conv.weight"), cfg)?;
            (
                None,
                Some(ConvBlock {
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
            conv,
            w1,
            w2,
            w3,
        });
    }

    let projector = Projector {
        norm_w: load_vec(model, "model.multi_modal_projector.layer_norm.weight")?,
        norm_b: optional_vec(model, "model.multi_modal_projector.layer_norm.bias")?,
        linear1: load_mat(
            model,
            "model.multi_modal_projector.linear_1.weight",
            false,
            opts,
        )?,
        linear1_bias: optional_vec(model, "model.multi_modal_projector.linear_1.bias")?,
        linear2: load_mat(
            model,
            "model.multi_modal_projector.linear_2.weight",
            false,
            opts,
        )?,
        linear2_bias: optional_vec(model, "model.multi_modal_projector.linear_2.bias")?,
    };
    if cfg.projector_bias {
        for (bias, want, name) in [
            (&projector.norm_b, hidden, "layer_norm.bias"),
            (
                &projector.linear1_bias,
                cfg.projector_hidden_size,
                "linear_1.bias",
            ),
            (
                &projector.linear2_bias,
                cfg.text_hidden_size,
                "linear_2.bias",
            ),
        ] {
            let bias = bias.as_ref().ok_or_else(|| LoadError::MissingTensor {
                name: format!("model.multi_modal_projector.{name}"),
            })?;
            expect_len(bias, want, &format!("multi_modal_projector.{name}"))?;
        }
    }
    expect_len(
        &projector.norm_w,
        hidden,
        "multi_modal_projector.layer_norm",
    )?;
    expect_shaped(
        &projector.linear1,
        cfg.projector_hidden_size,
        hidden * cfg.downsample_factor * cfg.downsample_factor,
        "multi_modal_projector.linear_1",
    )?;
    expect_shaped(
        &projector.linear2,
        cfg.text_hidden_size,
        cfg.projector_hidden_size,
        "multi_modal_projector.linear_2",
    )?;

    // Axial RoPE: one frequency per axis pair, so head_dim / 4 of them.
    let inv_freq = (0..cfg.head_dim / 4)
        .map(|i| {
            1.0 / cfg
                .rope_theta
                .powf(2.0 * i as f64 / (cfg.head_dim / 2) as f64)
        })
        .collect();

    let group = cfg.downsample_factor * cfg.downsample_factor;
    let matvec_columns = patch_dim
        .max(3 * hidden)
        .max(cfg.intermediate_size)
        .max(hidden * group)
        .max(cfg.projector_hidden_size);
    Ok(VisionTower {
        cfg: cfg.clone(),
        patchifier,
        embedding_norm,
        layers,
        projector,
        inv_freq,
        matvec_columns,
    })
}

/// The `[hidden][1][k][k]` spatial convolution taps, decoded to f32.
///
/// `load_conv_kernel` reads the rank-3 short-conv layout; this one carries the
/// kernel side in a second dimension, so its shape is checked here.
fn load_spatial_kernel(
    model: &ModelFile,
    name: &str,
    cfg: &VisionConfig,
) -> Result<ConvKernel, LoadError> {
    let entry = model.tensor(name).ok_or_else(|| LoadError::MissingTensor {
        name: name.to_string(),
    })?;
    let (hidden, side) = (cfg.hidden_size, cfg.conv_kernel_size);
    if entry.shape != [hidden, 1, side, side] {
        return Err(invalid(
            name,
            &format!("shape {:?}, want [{hidden} 1 {side} {side}]", entry.shape),
        ));
    }
    let data = model.read_f32(name).map_err(|err| LoadError::Shape {
        name: name.to_string(),
        message: err.to_string(),
    })?;
    if data.len() != hidden * side * side {
        return Err(invalid(
            name,
            &format!("{} values, want {}", data.len(), hidden * side * side),
        ));
    }
    Ok(ConvKernel {
        name: name.to_string(),
        dtype: entry.dtype,
        rows: hidden,
        cols: side * side,
        data,
    })
}

impl VisionTower {
    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    /// Runs the tower and projector over a preprocessed patch payload and
    /// returns, per image, one projected row per image token:
    /// `[image][token][text_hidden_size]`.
    ///
    /// `pixel_values` is `mantle_ops::vision::process_images`'s output:
    /// `num_patches` rows of `patch_dim` floats in merge-block-major order.
    /// `grids` is one `(t, h, w)` patch grid per image, in the same order.
    pub fn encode(
        &self,
        pixel_values: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>, VisionError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let patch_dim = cfg.patch_dim();
        if patch_dim == 0 || !pixel_values.len().is_multiple_of(patch_dim) {
            return Err(VisionError::Shape(format!(
                "vision: pixel payload size {} is not a multiple of patch dim {patch_dim}",
                pixel_values.len()
            )));
        }
        let patches = pixel_values.len() / patch_dim;
        let covered: usize = grids.iter().map(|grid| grid[0] * grid[1] * grid[2]).sum();
        if covered != patches {
            return Err(VisionError::Shape(format!(
                "vision: grids cover {covered} patches, payload has {patches}"
            )));
        }
        let merge = cfg.preprocess.merge_size.max(1);
        for grid in grids {
            if !grid[1].is_multiple_of(merge) || !grid[2].is_multiple_of(merge) {
                return Err(VisionError::Shape(format!(
                    "vision: patch grid {}x{} is not a whole number of {merge}x{merge} \
                     merge blocks",
                    grid[1], grid[2]
                )));
            }
        }
        let tokens: usize = grids.iter().map(|grid| cfg.tokens_per_image(*grid)).sum();
        let group = cfg.downsample_factor * cfg.downsample_factor;
        if tokens * group != patches {
            return Err(VisionError::Shape(format!(
                "vision: {patches} patches group into {tokens} projected rows of \
                 {group} patches"
            )));
        }

        let mut scratch = MatvecScratch::new(self.matvec_columns);
        let mut h = vec![0.0f32; patches * hidden];
        let mut embedded = vec![0.0f32; hidden];
        for patch in 0..patches {
            linear(
                &mut embedded,
                &self.patchifier,
                &pixel_values[patch * patch_dim..(patch + 1) * patch_dim],
                &mut scratch,
            )?;
            rms_norm(
                &mut h[patch * hidden..(patch + 1) * hidden],
                &embedded,
                &self.embedding_norm.values,
                cfg.norm_eps,
            );
        }

        let head_dim = cfg.head_dim;
        let mut cos = vec![0.0f32; patches * head_dim];
        let mut sin = vec![0.0f32; patches * head_dim];
        let frames = self.axial_tables(&mut cos, &mut sin, grids);

        let mut normed = vec![0.0f32; hidden];
        for layer in &self.layers {
            if let Some(attention) = &layer.attention {
                self.attend(
                    attention,
                    &layer.operator_norm,
                    &mut h,
                    &cos,
                    &sin,
                    &frames,
                    &mut normed,
                    &mut scratch,
                )?;
            } else if let Some(conv) = &layer.conv {
                self.convolve(
                    conv,
                    &layer.operator_norm,
                    &mut h,
                    &frames,
                    &mut normed,
                    &mut scratch,
                )?;
            }
            self.feed_forward(layer, &mut h, &mut scratch)?;
        }

        let mut normed_patches = vec![0.0f32; patches * hidden];
        let norm_b = self
            .projector
            .norm_b
            .as_ref()
            .map_or(&[][..], |bias| bias.values.as_slice());
        for patch in 0..patches {
            layer_norm(
                &h[patch * hidden..(patch + 1) * hidden],
                &mut normed_patches[patch * hidden..(patch + 1) * hidden],
                &self.projector.norm_w.values,
                norm_b,
                cfg.projector_layer_norm_eps,
            );
        }

        let out_dim = cfg.text_hidden_size;
        let merged = patches / group;
        let mut out = vec![0.0f32; merged * out_dim];
        let mut block = vec![0.0f32; hidden * group];
        for index in 0..merged {
            block.copy_from_slice(
                &normed_patches[index * group * hidden..(index + 1) * group * hidden],
            );
            let row = self.project(&block, &mut scratch)?;
            out[index * out_dim..(index + 1) * out_dim].copy_from_slice(&row);
        }

        let mut images = Vec::with_capacity(grids.len());
        let mut first = 0usize;
        for grid in grids {
            let count = cfg.tokens_per_image(*grid);
            images.push(
                (first..first + count)
                    .map(|index| out[index * out_dim..(index + 1) * out_dim].to_vec())
                    .collect(),
            );
            first += count;
        }
        Ok(images)
    }

    /// Builds the axial 2D RoPE tables and the attention segments.
    ///
    /// A position is a patch's `(h, w)` coordinates on its frame's patch grid,
    /// laid out merge-block-major like the payload. The two axes each take half
    /// the head dimension, and the resulting cos/sin are duplicated over both
    /// halves so the rotation is a plain rotate-half. Frames repeat the same
    /// positions, so a patch's table row depends only on where it sits in its
    /// frame.
    fn axial_tables(&self, cos: &mut [f32], sin: &mut [f32], grids: &[[usize; 3]]) -> Vec<Frame> {
        let cfg = &self.cfg;
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        let per_axis = self.inv_freq.len();
        let merge = cfg.preprocess.merge_size.max(1);
        let mut frames = Vec::new();
        let mut offset = 0usize;
        for grid in grids {
            let (steps, height, width) = (grid[0], grid[1], grid[2]);
            let per_frame = height * width;
            // A frame's positions in payload order: merge block, then the block's
            // own m x m patches.
            let mut rows = Vec::with_capacity(per_frame);
            let mut columns = Vec::with_capacity(per_frame);
            for block_h in 0..height / merge {
                for block_w in 0..width / merge {
                    for patch_h in 0..merge {
                        for patch_w in 0..merge {
                            rows.push(block_h * merge + patch_h);
                            columns.push(block_w * merge + patch_w);
                        }
                    }
                }
            }
            for _ in 0..steps {
                frames.push(Frame {
                    start: offset,
                    end: offset + per_frame,
                    height,
                    width,
                });
                for patch in 0..per_frame {
                    let (row, column) = (rows[patch], columns[patch]);
                    for d in 0..half {
                        let angle = if d < per_axis {
                            row as f64 * self.inv_freq[d]
                        } else {
                            column as f64 * self.inv_freq[d - per_axis]
                        };
                        let c = angle.cos() as f32;
                        let s = angle.sin() as f32;
                        let base = offset * head_dim;
                        cos[base + d] = c;
                        sin[base + d] = s;
                        cos[base + half + d] = c;
                        sin[base + half + d] = s;
                    }
                    offset += 1;
                }
            }
        }
        frames
    }

    /// One bidirectional-attention layer: pre-norm, Q/K/V, a per-head RMSNorm on
    /// Q and K, axial RoPE, then attention inside each frame and the output
    /// projection, added to the residual stream.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        block: &AttentionBlock,
        operator_norm: &LoadedVec,
        h: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        frames: &[Frame],
        normed: &mut [f32],
        scratch: &mut MatvecScratch,
    ) -> Result<(), VisionError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_heads;
        let kv_heads = cfg.num_kv_heads;
        let head_dim = cfg.head_dim;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let groups = heads / kv_heads;
        let patches = h.len() / hidden;

        let mut q = vec![0.0f32; patches * q_dim];
        let mut k = vec![0.0f32; patches * kv_dim];
        let mut v = vec![0.0f32; patches * kv_dim];
        for patch in 0..patches {
            rms_norm(
                normed,
                &h[patch * hidden..(patch + 1) * hidden],
                &operator_norm.values,
                cfg.norm_eps,
            );
            linear(
                &mut q[patch * q_dim..(patch + 1) * q_dim],
                &block.q,
                normed,
                scratch,
            )?;
            linear(
                &mut k[patch * kv_dim..(patch + 1) * kv_dim],
                &block.k,
                normed,
                scratch,
            )?;
            linear(
                &mut v[patch * kv_dim..(patch + 1) * kv_dim],
                &block.v,
                normed,
                scratch,
            )?;
        }

        let mut head = vec![0.0f32; head_dim];
        for patch in 0..patches {
            for hi in 0..heads {
                let base = patch * q_dim + hi * head_dim;
                rms_norm(
                    &mut head,
                    &q[base..base + head_dim],
                    &block.q_norm.values,
                    cfg.norm_eps,
                );
                q[base..base + head_dim].copy_from_slice(&head);
            }
            for hi in 0..kv_heads {
                let base = patch * kv_dim + hi * head_dim;
                rms_norm(
                    &mut head,
                    &k[base..base + head_dim],
                    &block.k_norm.values,
                    cfg.norm_eps,
                );
                k[base..base + head_dim].copy_from_slice(&head);
            }
        }
        apply_axial_rope(&mut q, cos, sin, patches, heads, head_dim);
        apply_axial_rope(&mut k, cos, sin, patches, kv_heads, head_dim);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attended = vec![0.0f32; patches * q_dim];
        let mut scores = Vec::new();
        for frame in frames {
            let length = frame.end - frame.start;
            if scores.len() < length * length {
                scores = vec![0.0f32; length * length];
            }
            scores.truncate(length * length);
            for hi in 0..heads {
                let kvh = hi / groups;
                for qi in 0..length {
                    let q_base = (frame.start + qi) * q_dim + hi * head_dim;
                    let row = &mut scores[qi * length..(qi + 1) * length];
                    for (ki, score) in row.iter_mut().enumerate() {
                        let k_base = (frame.start + ki) * kv_dim + kvh * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        *score = dot * scale;
                    }
                    softmax(row);
                    let out_base = (frame.start + qi) * q_dim + hi * head_dim;
                    for (ki, weight) in row.iter().enumerate() {
                        let v_base = (frame.start + ki) * kv_dim + kvh * head_dim;
                        for d in 0..head_dim {
                            attended[out_base + d] += *weight * v[v_base + d];
                        }
                    }
                }
            }
        }

        let mut projected = vec![0.0f32; hidden];
        for patch in 0..patches {
            linear(
                &mut projected,
                &block.o,
                &attended[patch * q_dim..(patch + 1) * q_dim],
                scratch,
            )?;
            for d in 0..hidden {
                h[patch * hidden + d] += projected[d];
            }
        }
        Ok(())
    }

    /// One gated depthwise-convolution layer: pre-norm, `in_proj` into three
    /// chunks, a 3x3 convolution over each frame's raster grid gated by the
    /// first and third chunks, then the output projection, added to the
    /// residual stream.
    fn convolve(
        &self,
        block: &ConvBlock,
        operator_norm: &LoadedVec,
        h: &mut [f32],
        frames: &[Frame],
        normed: &mut [f32],
        scratch: &mut MatvecScratch,
    ) -> Result<(), VisionError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let merge = cfg.preprocess.merge_size.max(1);
        let patches = h.len() / hidden;

        let mut projected = vec![0.0f32; patches * 3 * hidden];
        for patch in 0..patches {
            rms_norm(
                normed,
                &h[patch * hidden..(patch + 1) * hidden],
                &operator_norm.values,
                cfg.norm_eps,
            );
            linear(
                &mut projected[patch * 3 * hidden..(patch + 1) * 3 * hidden],
                &block.in_proj,
                normed,
                scratch,
            )?;
        }

        let mut convolved_tokens = vec![0.0f32; patches * hidden];
        let mut raster = Vec::new();
        let mut convolved = Vec::new();
        for frame in frames {
            let (height, width) = (frame.height, frame.width);
            let plane = height * width;
            if raster.len() < hidden * plane {
                raster = vec![0.0f32; hidden * plane];
                convolved = vec![0.0f32; hidden * plane];
            }
            // Chunk 0 gates chunk 2. The product lives on the raster grid, which
            // is where a 3x3 window has spatial neighbours.
            for index in 0..plane {
                let patch = frame.start + index;
                let (y, x) = block_major_to_raster(index, width, merge);
                let base = patch * 3 * hidden;
                for channel in 0..hidden {
                    raster[channel * plane + y * width + x] =
                        projected[base + channel] * projected[base + 2 * hidden + channel];
                }
            }
            conv2d_3x3(
                &mut convolved[..hidden * plane],
                &raster[..hidden * plane],
                &block.kernel.data,
                &[],
                Conv2dGeometry {
                    in_channels: hidden,
                    height,
                    width,
                    out_channels: hidden,
                    groups: hidden,
                    stride: 1,
                },
            )
            .map_err(|err| VisionError::Shape(format!("vision: {err}")))?;
            // Back to payload order, gated by chunk 1.
            for index in 0..plane {
                let patch = frame.start + index;
                let (y, x) = block_major_to_raster(index, width, merge);
                let gate = patch * 3 * hidden + hidden;
                for channel in 0..hidden {
                    convolved_tokens[patch * hidden + channel] =
                        convolved[channel * plane + y * width + x] * projected[gate + channel];
                }
            }
        }

        let mut residual = vec![0.0f32; hidden];
        for patch in 0..patches {
            linear(
                &mut residual,
                &block.out_proj,
                &convolved_tokens[patch * hidden..(patch + 1) * hidden],
                scratch,
            )?;
            for d in 0..hidden {
                h[patch * hidden + d] += residual[d];
            }
        }
        Ok(())
    }

    /// The pre-norm SwiGLU feed-forward: `w2(silu(w1(x)) * w3(x))`.
    fn feed_forward(
        &self,
        layer: &TowerLayer,
        h: &mut [f32],
        scratch: &mut MatvecScratch,
    ) -> Result<(), VisionError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let ffn = cfg.intermediate_size;
        let patches = h.len() / hidden;
        let mut ffn_in = vec![0.0f32; patches * hidden];
        for patch in 0..patches {
            rms_norm(
                &mut ffn_in[patch * hidden..(patch + 1) * hidden],
                &h[patch * hidden..(patch + 1) * hidden],
                &layer.ffn_norm.values,
                cfg.norm_eps,
            );
        }
        let mut up = vec![0.0f32; ffn];
        let mut gate = vec![0.0f32; ffn];
        let mut down = vec![0.0f32; hidden];
        for patch in 0..patches {
            let x = &ffn_in[patch * hidden..(patch + 1) * hidden];
            linear(&mut up, &layer.w1, x, scratch)?;
            linear(&mut gate, &layer.w3, x, scratch)?;
            for i in 0..ffn {
                up[i] = gate[i] * exact_silu(up[i]);
            }
            linear(&mut down, &layer.w2, &up, scratch)?;
            for d in 0..hidden {
                h[patch * hidden + d] += down[d];
            }
        }
        Ok(())
    }

    /// The projector over one merge block: `linear_1`, exact GELU, `linear_2`.
    ///
    /// `block` is `downsample_factor^2` layer-normed patch rows concatenated.
    /// The activation is exact GELU whatever `projector_hidden_act` says, which
    /// is what the reference implementation does.
    fn project(&self, block: &[f32], scratch: &mut MatvecScratch) -> Result<Vec<f32>, VisionError> {
        let cfg = &self.cfg;
        let mut projected = vec![0.0f32; cfg.projector_hidden_size];
        linear(&mut projected, &self.projector.linear1, block, scratch)?;
        for (index, value) in projected.iter_mut().enumerate() {
            if let Some(bias) = &self.projector.linear1_bias {
                *value += bias.values[index];
            }
            *value = gelu_exact(*value);
        }
        let mut out = vec![0.0f32; cfg.text_hidden_size];
        linear(&mut out, &self.projector.linear2, &projected, scratch)?;
        if let Some(bias) = &self.projector.linear2_bias {
            for (value, bias) in out.iter_mut().zip(&bias.values) {
                *value += *bias;
            }
        }
        Ok(out)
    }
}

/// Maps a merge-block-major token index to its `(y, x)` raster position in a
/// `width`-wide patch grid of `merge` x `merge` blocks.
fn block_major_to_raster(index: usize, width: usize, merge: usize) -> (usize, usize) {
    let blocks_per_row = width / merge;
    let block = index / (merge * merge);
    let in_block = index % (merge * merge);
    let block_y = block / blocks_per_row;
    let block_x = block % blocks_per_row;
    (
        block_y * merge + in_block / merge,
        block_x * merge + in_block % merge,
    )
}

/// Applies the recomposed axial 2D rotary embedding in place:
/// `x*cos + rotate_half(x)*sin`, with cos/sin duplicated over both halves.
fn apply_axial_rope(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    patches: usize,
    heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    for patch in 0..patches {
        let cos = &cos[patch * head_dim..(patch + 1) * head_dim];
        let sin = &sin[patch * head_dim..(patch + 1) * head_dim];
        for hi in 0..heads {
            let base = patch * heads * head_dim + hi * head_dim;
            for d in 0..half {
                let first = x[base + d];
                let second = x[base + half + d];
                x[base + d] = first * cos[d] - second * sin[d];
                x[base + half + d] = second * cos[half + d] + first * sin[half + d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_from(json: &str) -> Result<Option<VisionConfig>, LoadError> {
        let cfg = mantle_model::load_hf_config_bytes(json.as_bytes()).expect("parse the config");
        vision_config_from_hf_config(&cfg, None)
    }

    fn lfm3vl_json(vision: &str) -> String {
        format!(
            r#"{{
                "model_type": "lfm3_vl",
                "hidden_size": 2048,
                "downsample_factor": 2,
                "projector_hidden_size": 4096,
                "projector_hidden_act": "gelu",
                "projector_layer_norm_eps": 1e-06,
                "projector_bias": true,
                "vision_config": {vision}
            }}"#
        )
    }

    fn vision_block(overrides: &str) -> String {
        format!(
            r#"{{
                "model_type": "lfm3_vl_vision",
                "hidden_size": 1024,
                "in_channels": 3,
                "patch_size": 16,
                "conv_kernel_size": 3,
                "intermediate_size": 2560,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "norm_eps": 1e-05,
                "layer_types": ["conv", "full_attention", "conv", "full_attention"],
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
                {overrides}
            }}"#
        )
    }

    #[test]
    fn the_lfm3vl_tower_shape_comes_out_of_the_config() {
        let cfg = config_from(&lfm3vl_json(&vision_block("")))
            .expect("build")
            .expect("declared");
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.num_kv_heads, 8);
        assert_eq!(cfg.patch_dim(), 3 * 2 * 16 * 16);
        assert_eq!(cfg.downsample_factor, 2);
        assert_eq!(cfg.projector_layer_norm_eps, 1e-6);
        assert_eq!(
            cfg.rope_theta, 1e6,
            "a config without rope_parameters keeps the tower default"
        );
        assert!(!cfg.is_attention(0) && cfg.is_attention(1));
        assert_eq!(cfg.tokens_per_image([1, 16, 16]), 64);
        assert_eq!(cfg.tokens_per_image([2, 16, 16]), 128);

        let cfg = config_from(&lfm3vl_json(&vision_block(
            r#", "rope_parameters": {"rope_theta": 5000.0, "rope_type": "axial"}"#,
        )))
        .expect("build")
        .expect("declared");
        assert_eq!(cfg.rope_theta, 5000.0);
    }

    #[test]
    fn layer_types_default_to_attention_for_every_layer() {
        let block = vision_block("").replace(
            r#"                "layer_types": ["conv", "full_attention", "conv", "full_attention"],
"#,
            "",
        );
        let cfg = config_from(&lfm3vl_json(&block))
            .expect("build")
            .expect("declared");
        assert_eq!(cfg.layer_types, vec!["full_attention"; 4]);
    }

    #[test]
    fn a_vision_encoder_this_build_does_not_construct_has_no_tower() {
        let block = vision_block("").replace("lfm3_vl_vision", "gemma4_vision");
        assert!(config_from(&lfm3vl_json(&block)).expect("build").is_none());
    }

    #[test]
    fn a_config_without_a_vision_encoder_has_no_tower() {
        let cfg = mantle_model::load_hf_config_bytes(br#"{"model_type": "lfm3"}"#)
            .expect("parse the config");
        assert!(
            vision_config_from_hf_config(&cfg, None)
                .expect("build")
                .is_none()
        );
    }

    #[test]
    fn a_layer_type_count_that_disagrees_with_the_layer_count_is_refused() {
        let block =
            vision_block("").replace(r#""num_hidden_layers": 4"#, r#""num_hidden_layers": 5"#);
        let err = config_from(&lfm3vl_json(&block)).expect_err("four layer types, five layers");
        assert!(
            err.to_string().contains("layer_types has 4 entries"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn head_groups_that_do_not_divide_are_refused() {
        let block =
            vision_block("").replace(r#""num_key_value_heads": 8"#, r#""num_key_value_heads": 6"#);
        let err = config_from(&lfm3vl_json(&block)).expect_err("16 heads over 6 kv heads");
        assert!(
            err.to_string().contains("not a multiple"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_processor_block_replaces_the_canonical_front_end() {
        let processor = mantle_model::load_processor_config_bytes(
            br#"{"image_processor": {"image_mean": [0.0, 0.0, 0.0],
                "image_std": [1.0, 1.0, 1.0], "rescale_factor": 0.5,
                "patch_size": 8, "merge_size": 4, "temporal_patch_size": 1,
                "size": {"shortest_edge": 1024, "longest_edge": 4096}},
                "video_processor": {"fps": 3.0,
                "size": {"shortest_edge": 8192, "longest_edge": 16384}}}"#,
        )
        .expect("parse the processor");
        let cfg = mantle_model::load_hf_config_bytes(lfm3vl_json(&vision_block("")).as_bytes())
            .expect("parse the config");
        let vision = vision_config_from_hf_config(&cfg, processor.as_ref())
            .expect("build")
            .expect("declared");
        assert_eq!(vision.preprocess.image_mean, vec![0.0, 0.0, 0.0]);
        assert_eq!(vision.preprocess.image_std, vec![1.0, 1.0, 1.0]);
        assert_eq!(vision.preprocess.rescale_factor, 0.5);
        assert_eq!(vision.preprocess.patch_size, 8);
        assert_eq!(vision.preprocess.merge_size, 4);
        assert_eq!(vision.preprocess.temporal_patch, 1);
        assert_eq!(vision.preprocess.min_pixels, 1024);
        assert_eq!(vision.preprocess.max_pixels, 4096);
        assert_eq!(vision.preprocess.video_min_pixels, 8192);
        assert_eq!(vision.preprocess.video_max_pixels, 16384);
        assert_eq!(vision.video_fps, 3.0, "the processor's frame rate");

        // A block missing a size keeps the tower default on that side only.
        let processor = mantle_model::load_processor_config_bytes(
            br#"{"image_processor": {"image_mean": [0.5, 0.5, 0.5]}}"#,
        )
        .expect("parse the processor");
        let vision = vision_config_from_hf_config(&cfg, processor.as_ref())
            .expect("build")
            .expect("declared");
        assert_eq!(vision.preprocess.min_pixels, 65536);
        assert_eq!(
            vision.preprocess.patch_size, 16,
            "patch size from vision_config"
        );
        assert_eq!(
            vision.video_fps, 2.0,
            "a processor without a video block keeps the tower's frame rate"
        );
    }

    #[test]
    fn the_merge_block_index_maps_onto_the_raster_grid() {
        // A 4x4 patch grid of 2x2 merge blocks: payload order is block, then the
        // block's own m x m patches.
        let at = |index| block_major_to_raster(index, 4, 2);
        assert_eq!(at(0), (0, 0));
        assert_eq!(at(1), (0, 1));
        assert_eq!(at(2), (1, 0));
        assert_eq!(at(3), (1, 1));
        assert_eq!(at(4), (0, 2), "the next block is a column to the right");
        assert_eq!(at(7), (1, 3));
        assert_eq!(at(8), (2, 0), "block row 1 starts the third patch row");
        assert_eq!(at(15), (3, 3));
    }
}
