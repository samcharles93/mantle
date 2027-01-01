//! `processor_config.json` parsing.
//!
//! Only the fields the runtime reads are carried: the vision config build takes
//! `patch_size`, `merge_size`, `temporal_patch_size`, `image_mean`, `image_std`,
//! `rescale_factor`, `do_normalize`, `max_soft_tokens`, `pooling_kernel_size`,
//! `resample` and `size` from `image_processor`, and `fps` and `size` from
//! `video_processor`; the audio config build takes the whole `feature_extractor`
//! block. Everything else in the file (`max_frames`, `auto_map`, ...) is never
//! read, so it is not parsed here.

use serde::Deserialize;

use crate::arch::null_or;
use crate::error::ModelError;

/// The multimodal preprocessing half of a HF `processor_config.json`.
///
/// This is an extension of the config surface, not a second copy of it:
/// `HFConfig::vision_config` and the `image_processor` block both carry a patch
/// size, a merge size and a temporal patch size, and HF repeats them on
/// purpose. The runtime resolves the overlap by taking the processor's value
/// when it is non-zero and the `vision_config` one otherwise, so neither side
/// may drop its copy.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ProcessorConfig {
    #[serde(default)]
    pub image_processor: Option<ImageProcessorConfig>,
    #[serde(default)]
    pub video_processor: Option<VideoProcessorConfig>,
    #[serde(default)]
    pub feature_extractor: Option<ProcessorFeatureExtractor>,
    #[serde(default)]
    pub audio_processor: Option<ProcessorFeatureExtractor>,
}

/// The `feature_extractor` block, the log-mel front end's parameters.
///
/// This is the JSON surface of `mantle_audio::FeatureExtractorConfig`, which
/// carries no serde dependency because `mantle-audio` depends on nothing. The
/// fields default to zero when absent: a block replaces the whole configuration
/// rather than merging with the canonical values, so a missing `log_floor`
/// decodes to 0 and is rejected by the audio config build rather than silently
/// defaulting to -12.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
pub struct ProcessorFeatureExtractor {
    #[serde(default, deserialize_with = "null_or")]
    pub feature_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub sampling_rate: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_fft: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub hop_length: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub win_length: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub log_floor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub normalization_offset: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub normalization_divisor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub encoder_stride: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub padding_value: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub chunk_length: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub n_samples: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub nb_max_frames: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub dynamic_log_norm: bool,
    #[serde(default, deserialize_with = "null_or")]
    pub dynamic_range_db: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub log_floor_db: f64,
}

/// A processor `size` block: the pixel bounds `smart_resize` scales into or
/// the fixed `height` and `width` target used by square-resize processors.
///
/// The names are HF's; `shortest_edge` is the minimum pixel count and
/// `longest_edge` the maximum, not edge lengths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct ProcessorSize {
    #[serde(default, deserialize_with = "null_or")]
    pub shortest_edge: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub longest_edge: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub height: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub width: i64,
}

/// The `image_processor` block.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ImageProcessorConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub image_mean: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub image_std: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub rescale_factor: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub patch_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub merge_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub temporal_patch_size: i64,
    #[serde(default)]
    pub do_normalize: Option<bool>,
    #[serde(default, deserialize_with = "null_or")]
    pub max_soft_tokens: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub pooling_kernel_size: i64,
    #[serde(default)]
    pub resample: Option<i64>,
    #[serde(default)]
    pub size: Option<ProcessorSize>,
    #[serde(default, deserialize_with = "null_or")]
    pub max_slice_nums: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub scale_resolution: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub image_feature_size: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub size_divisor: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub version: f64,
    #[serde(default, deserialize_with = "null_or")]
    pub slice_mode: Option<bool>,
    #[serde(default, deserialize_with = "null_or")]
    pub use_image_id: Option<bool>,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_mean: Vec<f64>,
    #[serde(default, deserialize_with = "null_or")]
    pub norm_std: Vec<f64>,
}

/// The `video_processor` block. Per-frame resizing uses `size`; `fps` is the
/// frame sampling rate. The block also repeats the image processor's mean,
/// std, rescale and patch sizes, which the runtime takes from
/// `image_processor` instead.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct VideoProcessorConfig {
    #[serde(default, deserialize_with = "null_or")]
    pub fps: f64,
    #[serde(default)]
    pub size: Option<ProcessorSize>,
}

/// Parses a `processor_config.json` or flat `preprocessor_config.json`.
///
/// Empty input yields `None`: a text-only model, or a container packed
/// without the section, has no processor config. When no nested
/// `image_processor` block is present, top-level image processor fields
/// populate `image_processor` if any of them are set.
pub fn load_processor_config_bytes(raw: &[u8]) -> Result<Option<ProcessorConfig>, ModelError> {
    if raw.is_empty() {
        return Ok(None);
    }
    let mut cfg: ProcessorConfig = serde_json::from_slice(raw)?;
    if cfg.image_processor.is_none() {
        let flat: ImageProcessorConfig = serde_json::from_slice(raw)?;
        let has_any = !flat.image_mean.is_empty()
            || !flat.image_std.is_empty()
            || flat.rescale_factor != 0.0
            || flat.patch_size > 0
            || flat.merge_size > 0
            || flat.temporal_patch_size > 0
            || flat.size.is_some()
            || flat.do_normalize.is_some()
            || flat.max_soft_tokens > 0
            || flat.pooling_kernel_size > 0
            || flat.resample.is_some()
            || flat.max_slice_nums > 0
            || flat.scale_resolution > 0
            || flat.image_feature_size > 0
            || flat.size_divisor > 0
            || flat.version != 0.0
            || flat.slice_mode.is_some()
            || flat.use_image_id.is_some()
            || !flat.norm_mean.is_empty()
            || !flat.norm_std.is_empty();
        if has_any {
            cfg.image_processor = Some(flat);
        }
    }
    if cfg.audio_processor.is_none() {
        let flat: ProcessorFeatureExtractor = serde_json::from_slice(raw)?;
        let has_any = flat.feature_size > 0
            || flat.sampling_rate > 0
            || flat.n_fft > 0
            || flat.hop_length > 0
            || flat.win_length > 0
            || flat.log_floor != 0.0
            || flat.normalization_offset != 0.0
            || flat.normalization_divisor != 0.0
            || flat.encoder_stride > 0
            || flat.padding_value != 0.0
            || flat.chunk_length != 0.0
            || flat.n_samples > 0
            || flat.nb_max_frames > 0
            || flat.dynamic_log_norm
            || flat.dynamic_range_db != 0.0
            || flat.log_floor_db != 0.0;
        if has_any {
            cfg.audio_processor = Some(flat);
        }
    }
    Ok(Some(cfg))
}
