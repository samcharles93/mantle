//! Media prompts: tower encode, placeholder expansion and the embedding splice.
//!
//! One path serves images, videos and audio clips. The prompt arrives with one
//! placeholder token per attached item (`<|image|>`, `<|video|>`, `<|audio|>`,
//! which the chat template's content blocks place); each placeholder becomes the
//! rows its tower projects, in prompt order. The result is what
//! [`crate::forward::Model::prefill_embeds`] runs: a token slice, and a parallel
//! row per position that is `None` wherever the token embedding applies.

use std::fmt;

use mantle_audio::{FeatureExtractor, decode_wav};
use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::norm::rms_norm;
use mantle_ops::vision::{process_images, process_video_frames};

use crate::forward::{ForwardError, MatvecScratch, linear};
use crate::loader::LoadError;
use crate::runtime::{Instance, Tower, Weight};
use crate::vision::VisionConfig;

/// The media a request carries, in the order the caller read it.
#[derive(Clone, Debug, Default)]
pub struct MediaInput {
    pub images: Vec<Vec<u8>>,
    /// One entry per video: its frames, in temporal order.
    pub videos: Vec<Vec<Vec<u8>>>,
    pub audio: Vec<Vec<u8>>,
}

impl MediaInput {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.videos.is_empty() && self.audio.is_empty()
    }
}

/// Why a media prompt could not be expanded.
#[derive(Debug)]
pub enum MultimodalError {
    /// The request needs a tower this load cannot serve.
    Tower(LoadError),
    /// The prompt, the media or the tower's output disagree.
    Media { what: String, message: String },
}

impl fmt::Display for MultimodalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tower(err) => write!(f, "{err}"),
            Self::Media { what, message } => write!(f, "{what}: {message}"),
        }
    }
}

impl std::error::Error for MultimodalError {}

impl From<LoadError> for MultimodalError {
    fn from(err: LoadError) -> Self {
        Self::Tower(err)
    }
}

fn media_error(what: impl Into<String>, message: impl Into<String>) -> MultimodalError {
    MultimodalError::Media {
        what: what.into(),
        message: message.into(),
    }
}

/// A prompt whose media placeholders have been expanded, ready to prefill.
#[derive(Clone, Debug, Default)]
pub struct ExpandedPrompt {
    pub tokens: Vec<i32>,
    /// Parallel to `tokens`: the projected row for a media position, `None`
    /// where the decoder uses the token embedding.
    pub embeds: Vec<Option<Vec<f32>>>,
}

fn push(expanded: &mut ExpandedPrompt, id: i32, row: Option<&[f32]>) {
    expanded.tokens.push(id);
    expanded.embeds.push(row.map(<[f32]>::to_vec));
}

/// Encodes `media` through the towers and expands `tokens`' placeholders.
///
/// `encode_text` tokenizes the timestamp text each video segment contributes;
/// the engine holds no tokenizer, so the caller supplies its own.
///
/// Every list of media is consumed in prompt order: the n-th image placeholder
/// takes the n-th image. A placeholder count that disagrees with the media
/// count is an error rather than a truncation, and a declared tower this build
/// did not construct is refused by [`Instance::require_tower`] instead of being
/// answered as text.
pub fn expand_prompt(
    instance: &Instance,
    media: &MediaInput,
    tokens: &[i32],
    encode_text: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
) -> Result<ExpandedPrompt, MultimodalError> {
    if !media.images.is_empty() || !media.videos.is_empty() {
        instance.require_tower(Tower::Vision)?;
    }
    if !media.audio.is_empty() {
        instance.require_tower(Tower::Audio)?;
    }
    expand_with_towers(
        instance.vision.as_ref().map(|tower| tower.config()),
        instance.audio.as_ref().map(|tower| tower.config()),
        media,
        tokens,
        encode_text,
        |pixels, grids| {
            instance
                .vision
                .as_ref()
                .expect("configured vision tower")
                .encode(pixels, grids)
                .map_err(|err| err.to_string())
        },
        |mels| {
            instance
                .audio
                .as_ref()
                .expect("configured audio tower")
                .encode(mels)
                .map_err(|err| err.to_string())
        },
    )
}

pub fn expand_with_towers(
    vision_config: Option<&VisionConfig>,
    audio_config: Option<&crate::audio::AudioConfig>,
    media: &MediaInput,
    tokens: &[i32],
    encode_text: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    encode_vision: impl FnOnce(&[f32], &[[usize; 3]]) -> Result<Vec<Vec<Vec<f32>>>, String>,
    encode_audio: impl FnOnce(&[Vec<Vec<f64>>]) -> Result<Vec<Vec<Vec<f32>>>, String>,
) -> Result<ExpandedPrompt, MultimodalError> {
    if vision_config.is_none() && (!media.images.is_empty() || !media.videos.is_empty()) {
        return Err(media_error("media", "no vision tower"));
    }
    if audio_config.is_none() && !media.audio.is_empty() {
        return Err(media_error("media", "no audio tower"));
    }

    // Vision payload: every image, then every video, as one patch payload whose
    // grids are in the same order.
    let mut grids: Vec<[usize; 3]> = Vec::new();
    let mut vision_rows: Vec<Vec<Vec<f32>>> = Vec::new();
    if let Some(config) = vision_config {
        if config.image_token_id <= 0 {
            return Err(media_error(
                "vision tower",
                "the config carries no image token id",
            ));
        }
        if !media.videos.is_empty() && config.video_token_id <= 0 {
            return Err(media_error(
                "vision tower",
                "the config carries no video token id",
            ));
        }
        let mut pixels = Vec::new();
        for (index, image) in media.images.iter().enumerate() {
            let (payload, image_grids) =
                process_images(std::slice::from_ref(image), &config.preprocess)
                    .map_err(|message| media_error(format!("image {}", index + 1), message))?;
            pixels.extend_from_slice(&payload);
            grids.push(image_grids[0]);
        }
        for (index, frames) in media.videos.iter().enumerate() {
            let (payload, grid) = process_video_frames(frames, &config.preprocess)
                .map_err(|message| media_error(format!("video {}", index + 1), message))?;
            pixels.extend_from_slice(&payload);
            grids.push(grid);
        }
        if !grids.is_empty() {
            vision_rows = encode_vision(&pixels, &grids)
                .map_err(|error| media_error("vision tower", error))?;
            if vision_rows.len() != grids.len() {
                return Err(media_error(
                    "vision tower",
                    format!(
                        "projected {} item(s) for {} media item(s)",
                        vision_rows.len(),
                        grids.len()
                    ),
                ));
            }
        }
    }

    // Audio payload: each clip's WAV, through the front end and then the tower.
    let mut audio_rows: Vec<Vec<Vec<f32>>> = Vec::new();
    if let Some(config) = audio_config {
        if config.audio_token_id <= 0 {
            return Err(media_error(
                "audio tower",
                "the config carries no audio token id",
            ));
        }
        let extractor = FeatureExtractor::new(config.feature_extractor);
        let mut mels = Vec::with_capacity(media.audio.len());
        for (index, wav) in media.audio.iter().enumerate() {
            let (samples, sample_rate) = decode_wav(wav).map_err(|error| {
                media_error(format!("audio clip {}", index + 1), error.to_string())
            })?;
            let want = config.feature_extractor.sampling_rate;
            if sample_rate != want {
                return Err(media_error(
                    format!("audio clip {}", index + 1),
                    format!("sampled at {sample_rate} Hz, the front end expects {want} Hz"),
                ));
            }
            let mel = extractor.log_mel(&samples);
            if mel.len() != config.num_mel_bins {
                return Err(media_error(
                    format!("audio clip {}", index + 1),
                    format!("{} log-mel bin(s), want {}", mel.len(), config.num_mel_bins),
                ));
            }
            mels.push(mel);
        }
        if !mels.is_empty() {
            audio_rows = encode_audio(&mels).map_err(|error| media_error("audio tower", error))?;
            if audio_rows.len() != media.audio.len() {
                return Err(media_error(
                    "audio tower",
                    format!(
                        "projected {} clip(s) for {} clip(s)",
                        audio_rows.len(),
                        media.audio.len()
                    ),
                ));
            }
        }
    }

    // A placeholder without its media would drop the media, and media without
    // its placeholder would be encoded and then never spliced.
    let mut image_placeholders = 0usize;
    let mut video_placeholders = 0usize;
    let mut audio_placeholders = 0usize;
    for &id in tokens {
        if let Some(config) = vision_config {
            if id == config.image_token_id {
                image_placeholders += 1;
                continue;
            }
            if id == config.video_token_id {
                video_placeholders += 1;
                continue;
            }
        }
        if audio_config.is_some_and(|config| id == config.audio_token_id) {
            audio_placeholders += 1;
        }
    }
    for (count, provided, what) in [
        (image_placeholders, media.images.len(), "image"),
        (video_placeholders, media.videos.len(), "video"),
        (audio_placeholders, media.audio.len(), "audio"),
    ] {
        if count != provided {
            return Err(media_error(
                "prompt",
                format!("{count} {what} placeholder(s) for {provided} {what} item(s) provided"),
            ));
        }
    }

    let mut expanded = ExpandedPrompt {
        tokens: Vec::with_capacity(tokens.len()),
        embeds: Vec::with_capacity(tokens.len()),
    };
    // The grids are images first, so a video's grid sits past every image's.
    let video_grid_base = media.images.len();
    let (mut image_index, mut video_index, mut audio_index) = (0usize, 0usize, 0usize);
    for &id in tokens {
        if let Some(config) = vision_config {
            if id == config.image_token_id {
                for row in &vision_rows[image_index] {
                    push(&mut expanded, id, Some(row));
                }
                image_index += 1;
                continue;
            }
            if id == config.video_token_id {
                push_video(
                    &mut expanded,
                    config,
                    grids[video_grid_base + video_index],
                    &vision_rows[video_grid_base + video_index],
                    encode_text,
                )?;
                video_index += 1;
                continue;
            }
        }
        if audio_config.is_some_and(|config| id == config.audio_token_id) {
            for row in &audio_rows[audio_index] {
                push(&mut expanded, id, Some(row));
            }
            audio_index += 1;
            continue;
        }
        push(&mut expanded, id, None);
    }
    Ok(expanded)
}

/// Expands one video placeholder into its per-segment blocks: a timestamp, then
/// the segment's rows between a vision start and a vision end.
fn push_video(
    expanded: &mut ExpandedPrompt,
    config: &VisionConfig,
    grid: [usize; 3],
    rows: &[Vec<f32>],
    encode_text: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
) -> Result<(), MultimodalError> {
    let segment_rows = config.tokens_per_image([1, grid[1], grid[2]]);
    let segments = grid[0];
    let wanted = segments * segment_rows;
    if rows.len() != wanted {
        return Err(media_error(
            "video placeholder",
            format!(
                "{} projected row(s) for a {segments}-segment video that needs {wanted}",
                rows.len()
            ),
        ));
    }
    // Two frames per second unless the processor declares another rate. A
    // segment's timestamp is the mean of its first and last frame's time.
    let fps = if config.video_fps > 0.0 {
        config.video_fps
    } else {
        2.0
    };
    for segment in 0..segments {
        let seconds = (4 * segment + 1) as f64 / (2.0 * fps);
        let tokens = encode_text(&format!("<{seconds:.1} seconds>"))
            .map_err(|message| media_error("video timestamp", message))?;
        for id in tokens {
            push(expanded, id, None);
        }
        push(expanded, config.vision_start_token_id, None);
        let base = segment * segment_rows;
        for row in &rows[base..base + segment_rows] {
            push(expanded, config.video_token_id, Some(row));
        }
        push(expanded, config.vision_end_token_id, None);
    }
    Ok(())
}

/// Pre-norm SwiGLU feed-forward shared by multimodal encoder towers:
/// `w2(silu(w1(x)) * w3(x))` with residual add into `h`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tower_feed_forward(
    w1: &Weight,
    w2: &Weight,
    w3: &Weight,
    ffn_norm: &[f32],
    norm_eps: f32,
    hidden: usize,
    ffn: usize,
    h: &mut [f32],
    scratch: &mut MatvecScratch,
) -> Result<(), ForwardError> {
    let tokens = h.len() / hidden;
    let mut normed = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; ffn];
    let mut gate = vec![0.0f32; ffn];
    let mut down = vec![0.0f32; hidden];
    for t in 0..tokens {
        rms_norm(
            &mut normed,
            &h[t * hidden..(t + 1) * hidden],
            ffn_norm,
            norm_eps,
        );
        linear(&mut up, w1, &normed, scratch)?;
        linear(&mut gate, w3, &normed, scratch)?;
        for i in 0..ffn {
            up[i] = gate[i] * exact_silu(up[i]);
        }
        linear(&mut down, w2, &up, scratch)?;
        for d in 0..hidden {
            h[t * hidden + d] += down[d];
        }
    }
    Ok(())
}

/// Two-layer GELU MLP projector shared by multimodal encoder towers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tower_mlp_project(
    linear1: &Weight,
    linear1_bias: Option<&[f32]>,
    linear2: &Weight,
    linear2_bias: Option<&[f32]>,
    hidden_dim: usize,
    out_dim: usize,
    input: &[f32],
    scratch: &mut MatvecScratch,
) -> Result<Vec<f32>, ForwardError> {
    let mut projected = vec![0.0f32; hidden_dim];
    linear(&mut projected, linear1, input, scratch)?;
    for (index, value) in projected.iter_mut().enumerate() {
        if let Some(bias) = linear1_bias {
            *value += bias[index];
        }
        *value = gelu_exact(*value);
    }
    let mut out = vec![0.0f32; out_dim];
    linear(&mut out, linear2, &projected, scratch)?;
    if let Some(bias) = linear2_bias {
        for (value, bias) in out.iter_mut().zip(bias) {
            *value += *bias;
        }
    }
    Ok(out)
}
