//! `processor_config.json` parsing, ported from `internal/model/processor.go`.
//!
//! Only the fields the runtime reads are carried: the vision config build in
//! `internal/backend/simd/vision_lfm3vl.go:74-131` takes `patch_size`,
//! `merge_size`, `temporal_patch_size`, `image_mean`, `image_std`,
//! `rescale_factor` and `size` from `image_processor`, and `fps` and `size`
//! from `video_processor`. Everything else in the file (`do_*` switches,
//! `resample`, `max_frames`, `auto_map`, ...) is never read, so it is not
//! parsed here.

use serde::Deserialize;

use crate::arch::null_or;
use crate::error::ModelError;

/// The multimodal preprocessing half of a HF `processor_config.json`.
///
/// This is an extension of the config surface, not a second copy of it:
/// `HFConfig::vision_config` and the `image_processor` block both carry a patch
/// size, a merge size and a temporal patch size, and HF repeats them on
/// purpose. The runtime resolves the overlap the way the Go reference does,
/// taking the processor's value when it is non-zero and the `vision_config`
/// one otherwise, so neither side may drop its copy.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ProcessorConfig {
    #[serde(default)]
    pub image_processor: Option<ImageProcessorConfig>,
    #[serde(default)]
    pub video_processor: Option<VideoProcessorConfig>,
}

/// A processor `size` block: the pixel bounds `smart_resize` scales into.
///
/// The names are HF's; `shortest_edge` is the minimum pixel count and
/// `longest_edge` the maximum, not edge lengths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct ProcessorSize {
    #[serde(default, deserialize_with = "null_or")]
    pub shortest_edge: i64,
    #[serde(default, deserialize_with = "null_or")]
    pub longest_edge: i64,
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
    pub size: Option<ProcessorSize>,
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

/// Parses a `processor_config.json`.
///
/// Empty input yields `None`, like the Go reference's `(nil, nil)`: a
/// text-only model, or a container packed without the section, has no
/// processor config.
pub fn load_processor_config_bytes(raw: &[u8]) -> Result<Option<ProcessorConfig>, ModelError> {
    if raw.is_empty() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(raw)?))
}
