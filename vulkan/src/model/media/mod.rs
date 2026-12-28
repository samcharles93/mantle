//! Device-resident encoder weights. Only preprocessing, position tables and the
//! final projected rows cross the host boundary (the shared prompt contract).

mod decoder;
mod encode;
mod plan;

use std::sync::Mutex;

use mantle_engine::audio::AudioConfig;
use mantle_engine::multimodal::{ExpandedPrompt, MediaInput, expand_with_towers};
use mantle_engine::vision::VisionConfig;

use super::{BufferSlice, DeviceWeight, VulkanModel};
use crate::error::VulkanError;
pub(super) use decoder::Chunk;
pub(super) use plan::Plan;

type Result<T> = std::result::Result<T, VulkanError>;

fn shape(message: impl Into<String>) -> VulkanError {
    VulkanError::Shape {
        tensor: "media".into(),
        message: message.into(),
    }
}

#[derive(Clone, Copy)]
struct Vector(usize);

#[derive(Clone, Copy)]
struct Linear {
    weight: usize,
    bias: Option<Vector>,
}

#[derive(Clone, Copy)]
struct Norm {
    weight: Vector,
    bias: Option<Vector>,
}

struct Projector {
    norm: Norm,
    first: Linear,
    second: Linear,
}

enum Mixer {
    Gqa {
        qkv: [Linear; 3],
        norms: [Vector; 2],
        output: Linear,
    },
    Conv {
        input: Linear,
        kernel: Vector,
        output: Linear,
    },
}

struct Layer {
    norm: Vector,
    mixer: Mixer,
    ffn_norm: Vector,
    ffn: [Linear; 3],
}

struct VitBlock {
    norm1: Norm,
    qkv: Linear,
    output: Linear,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
}

enum VisionBody {
    Lfm {
        norm: Vector,
        layers: Vec<Layer>,
    },
    Qwen {
        positions: Vector,
        blocks: Vec<VitBlock>,
    },
}

struct Vision {
    cfg: VisionConfig,
    inv_freq: Vec<f64>,
    patch: Linear,
    body: VisionBody,
    projector: Projector,
}

struct Audio {
    cfg: AudioConfig,
    inv_freq: Vec<f32>,
    conv: [(Vector, Vector); 3],
    pointwise: [Linear; 2],
    lin_out: Linear,
    layers: Vec<Layer>,
    norm: Vector,
    projector: Projector,
}

#[derive(Default)]
pub(super) struct Media {
    vision: Option<Box<Vision>>,
    audio: Option<Box<Audio>>,
    matrices: Vec<DeviceWeight>,
    vectors: Vec<BufferSlice>,
    // The app's expansion interface takes &self, but the command pool and
    // queue still require exclusive access during encoder submissions.
    encode_lock: Mutex<()>,
    axes: Vec<u32>,
    pub(super) rope_delta: isize,
    pub(super) prompt_end: usize,
}

impl VulkanModel {
    /// Expand image, video and WAV placeholders with Vulkan encoder outputs.
    pub fn expand_media_prompt(
        &self,
        input: &MediaInput,
        tokens: &[i32],
        encode_text: &mut dyn FnMut(&str) -> std::result::Result<Vec<i32>, String>,
    ) -> std::result::Result<ExpandedPrompt, String> {
        let vision = self.media.vision.as_deref();
        let audio = self.media.audio.as_deref();
        if vision.is_none() && (!input.images.is_empty() || !input.videos.is_empty()) {
            return Err(format!(
                "{}: no vision tower supported on Vulkan",
                self.arch
            ));
        }
        if audio.is_none() && !input.audio.is_empty() {
            return Err(format!("{}: no audio tower supported on Vulkan", self.arch));
        }
        expand_with_towers(
            vision.map(|v| &v.cfg),
            audio.map(|a| &a.cfg),
            input,
            tokens,
            encode_text,
            |pixels, grids| self.encode_vision(pixels, grids).map_err(String::from),
            |mels| {
                let tower = audio.expect("configured audio tower");
                mels.iter()
                    .map(|mel| tower.encode(self, mel).map_err(String::from))
                    .collect()
            },
        )
        .map_err(|err| err.to_string())
    }

    /// Project already patchified images/videos in merge-block order. Each
    /// temporal segment is independent, so scratch is bounded by one frame.
    pub fn encode_vision(
        &self,
        pixels: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let tower =
            self.media.vision.as_deref().ok_or_else(|| {
                VulkanError::Unsupported(format!("{}: no vision tower", self.arch))
            })?;
        tower.encode(self, pixels, grids)
    }
}
