//! Media prompts: tower encode, placeholder expansion and the embedding splice.
//!
//! One path serves images, videos and audio clips. The prompt arrives with one
//! placeholder token per attached item (`<|image|>`, `<|video|>`, `<|audio|>`,
//! which the chat template's content blocks place); each placeholder becomes the
//! rows its tower projects, in prompt order. The result is what
//! [`crate::forward::Model::prefill_embeds`] runs: a token slice, and a parallel
//! row per position that is `None` wherever the token embedding applies.

use std::fmt;

use mantle_audio::{
    FeatureExtractor, WhisperFeatureExtractor, decode_wav, whisper_feature_frames,
    whisper_pooled_tokens,
};
use mantle_model::modelspec::minicpmo_token_names;
use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::norm::rms_norm;
use mantle_ops::vision::{
    ImageTokenCounts, process_images, process_minicpm_image, process_video_frames,
};

use crate::canvas::{CanvasImage, assign_canvas_positions};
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
    /// Optional per-token `[t, h, w]` position IDs for 3D MRoPE decoders.
    pub positions_3d: Option<Vec<[usize; 3]>>,
    /// Signed offset `next_rope_pos - tokens.len()` applied to subsequent 1D
    /// decode positions after a 3D MRoPE prefill.
    pub rope_delta: isize,
    /// Per-axis decode offset `last_axis + 1 - tokens.len()` when the prompt
    /// ends on a canvas tile. `None` applies `rope_delta` to every axis.
    pub decode_axis_delta: Option<[isize; 3]>,
    /// Expanded token index spans belonging to each image block.
    pub image_spans: Vec<std::ops::Range<usize>>,
    /// Expanded token index spans belonging to each audio clip's `<unk>` run.
    pub audio_spans: Vec<std::ops::Range<usize>>,
    /// Whether image spans require bidirectional intra-span attention.
    pub bidirectional_image_attn: bool,
}

/// Token ids of the MiniCPM-o multimodal prompt syntax.
#[derive(Clone, Debug)]
pub struct MiniCpmoSyntax {
    pub image: i32,
    pub image_end: i32,
    pub slice: i32,
    pub slice_end: i32,
    pub image_id_start: i32,
    pub image_id_end: i32,
    pub audio_start: i32,
    pub audio_end: i32,
    pub unk: i32,
    pub listen: Option<i32>,
    pub newline: Option<i32>,
    pub use_image_id: bool,
    pub slice_mode: bool,
}

fn push(
    expanded: &mut ExpandedPrompt,
    id: i32,
    row: Option<&[f32]>,
    positions_3d: Option<&mut Vec<[usize; 3]>>,
    st_idx: &mut usize,
) {
    expanded.tokens.push(id);
    expanded.embeds.push(row.map(<[f32]>::to_vec));
    if let Some(pos) = positions_3d {
        pos.push([*st_idx, *st_idx, *st_idx]);
        *st_idx += 1;
    }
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
        positions_3d: None,
        rope_delta: 0,
        decode_axis_delta: None,
        image_spans: Vec::new(),
        audio_spans: Vec::new(),
        bidirectional_image_attn: false,
    };
    let use_mrope = vision_config.is_some_and(|c| c.uses_mrope)
        && (!media.images.is_empty() || !media.videos.is_empty());
    let mut positions_3d = use_mrope.then(|| Vec::with_capacity(tokens.len()));
    let mut st_idx = 0usize;

    // The grids are images first, so a video's grid sits past every image's.
    let video_grid_base = media.images.len();
    let (mut image_index, mut video_index, mut audio_index) = (0usize, 0usize, 0usize);
    let mut i = 0usize;
    while i < tokens.len() {
        let id = tokens[i];
        if let Some(config) = vision_config {
            if config.collapse_video_wrapper
                && i + 2 < tokens.len()
                && id == config.vision_start_token_id
                && tokens[i + 1] == config.video_token_id
                && tokens[i + 2] == config.vision_end_token_id
            {
                push_video(
                    &mut expanded,
                    config,
                    grids[video_grid_base + video_index],
                    &vision_rows[video_grid_base + video_index],
                    positions_3d.as_mut(),
                    &mut st_idx,
                    encode_text,
                )?;
                video_index += 1;
                i += 3;
                continue;
            }
            if id == config.image_token_id {
                let grid = grids[image_index];
                let rows = &vision_rows[image_index];
                let merge = config.preprocess.merge_size.max(1);
                if let Some(pos) = positions_3d.as_mut() {
                    if !grid[1].is_multiple_of(merge) || !grid[2].is_multiple_of(merge) {
                        return Err(media_error(
                            "image placeholder",
                            format!(
                                "grid {:?} spatial dims are not divisible by merge {merge}",
                                grid
                            ),
                        ));
                    }
                    let (llm_t, llm_h, llm_w) = (grid[0], grid[1] / merge, grid[2] / merge);
                    let want = llm_t * llm_h * llm_w;
                    if rows.len() != want {
                        return Err(media_error(
                            "image placeholder",
                            format!(
                                "{} projected row(s) for grid {grid:?} (merge {merge}) that needs {want}",
                                rows.len()
                            ),
                        ));
                    }
                    for it in 0..llm_t {
                        for ih in 0..llm_h {
                            for iw in 0..llm_w {
                                pos.push([st_idx + it, st_idx + ih, st_idx + iw]);
                            }
                        }
                    }
                    st_idx += llm_t.max(llm_h).max(llm_w);
                }
                let start = expanded.tokens.len();
                for row in rows {
                    expanded.tokens.push(id);
                    expanded.embeds.push(Some(row.clone()));
                }
                expanded.image_spans.push(start..expanded.tokens.len());
                image_index += 1;
                i += 1;
                continue;
            }
            if id == config.video_token_id {
                push_video(
                    &mut expanded,
                    config,
                    grids[video_grid_base + video_index],
                    &vision_rows[video_grid_base + video_index],
                    positions_3d.as_mut(),
                    &mut st_idx,
                    encode_text,
                )?;
                video_index += 1;
                i += 1;
                continue;
            }
        }
        if audio_config.is_some_and(|config| id == config.audio_token_id) {
            for row in &audio_rows[audio_index] {
                push(
                    &mut expanded,
                    id,
                    Some(row),
                    positions_3d.as_mut(),
                    &mut st_idx,
                );
            }
            audio_index += 1;
            i += 1;
            continue;
        }
        push(&mut expanded, id, None, positions_3d.as_mut(), &mut st_idx);
        i += 1;
    }
    if let Some(pos) = positions_3d {
        expanded.rope_delta = (st_idx as isize) - (expanded.tokens.len() as isize);
        expanded.positions_3d = Some(pos);
    }
    Ok(expanded)
}

const MINICPMO_IMAGE_SENTINEL: &str = "<image>./</image>";
const MINICPMO_AUDIO_SENTINEL: &str = "<audio>./</audio>";

fn normalize_minicpmo_sentinels(prompt: &str) -> String {
    prompt
        .replace("(<image>./</image>)", MINICPMO_IMAGE_SENTINEL)
        .replace("(<audio>./</audio>)", MINICPMO_AUDIO_SENTINEL)
}

fn minicpmo_image_placeholder(
    index: usize,
    counts: &ImageTokenCounts,
    syntax: &MiniCpmoSyntax,
) -> String {
    let names = minicpmo_token_names();
    let mut placeholder = String::new();
    if syntax.use_image_id {
        placeholder.push_str(names.image_id_start);
        placeholder.push_str(&index.to_string());
        placeholder.push_str(names.image_id_end);
    }
    placeholder.push_str(names.image);
    placeholder.push_str(&names.unk.repeat(counts.source));
    placeholder.push_str(names.image_end);
    if syntax.slice_mode
        && let Some([cols, rows]) = counts.grid
    {
        let slice = format!(
            "{}{}{}",
            names.slice,
            names.unk.repeat(counts.patch),
            names.slice_end
        );
        for row in 0..rows {
            if row > 0 {
                placeholder.push('\n');
            }
            for _ in 0..cols {
                placeholder.push_str(&slice);
            }
        }
    }
    placeholder
}

fn minicpmo_audio_placeholder(tokens: usize) -> String {
    let names = minicpmo_token_names();
    let mut placeholder = String::new();
    placeholder.push_str(names.audio_start);
    placeholder.push_str(&names.unk.repeat(tokens));
    placeholder.push_str(names.audio_end);
    placeholder
}

fn expand_minicpmo_sentinels(
    prompt: &str,
    image_placeholders: &[String],
    audio_placeholders: &[String],
) -> Result<String, MultimodalError> {
    let mut expanded = String::with_capacity(prompt.len());
    let mut rest = prompt;
    let (mut image_index, mut audio_index) = (0usize, 0usize);
    loop {
        let next_image = rest.find(MINICPMO_IMAGE_SENTINEL);
        let next_audio = rest.find(MINICPMO_AUDIO_SENTINEL);
        let (position, is_image) = match (next_image, next_audio) {
            (None, None) => break,
            (Some(image), None) => (image, true),
            (None, Some(audio)) => (audio, false),
            (Some(image), Some(audio)) => {
                if image <= audio {
                    (image, true)
                } else {
                    (audio, false)
                }
            }
        };
        expanded.push_str(&rest[..position]);
        if is_image {
            let placeholder = image_placeholders.get(image_index).ok_or_else(|| {
                media_error(
                    "prompt",
                    format!("image sentinel {} has no media item", image_index + 1),
                )
            })?;
            expanded.push_str(placeholder);
            image_index += 1;
            rest = &rest[position + MINICPMO_IMAGE_SENTINEL.len()..];
        } else {
            let placeholder = audio_placeholders.get(audio_index).ok_or_else(|| {
                media_error(
                    "prompt",
                    format!("audio sentinel {} has no media item", audio_index + 1),
                )
            })?;
            expanded.push_str(placeholder);
            audio_index += 1;
            rest = &rest[position + MINICPMO_AUDIO_SENTINEL.len()..];
        }
    }
    expanded.push_str(rest);
    Ok(expanded)
}

fn scan_minicpmo_image_spans(
    tokens: &[i32],
    syntax: &MiniCpmoSyntax,
) -> Result<Vec<std::ops::Range<usize>>, MultimodalError> {
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for (index, &token) in tokens.iter().enumerate() {
        if token == syntax.image || token == syntax.slice {
            starts.push(index + 1);
        }
        if token == syntax.image_end || token == syntax.slice_end {
            ends.push(index);
        }
    }
    if starts.len() != ends.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{} image delimiter start(s) for {} end(s)",
                starts.len(),
                ends.len()
            ),
        ));
    }
    starts
        .into_iter()
        .zip(ends)
        .map(|(start, end)| {
            if start > end || end > tokens.len() {
                return Err(media_error(
                    "prompt",
                    format!(
                        "image span {start}..{end} is outside {} token(s)",
                        tokens.len()
                    ),
                ));
            }
            Ok(start..end)
        })
        .collect()
}

fn scan_minicpmo_audio_spans(
    tokens: &[i32],
    syntax: &MiniCpmoSyntax,
) -> Result<Vec<std::ops::Range<usize>>, MultimodalError> {
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for (index, &token) in tokens.iter().enumerate() {
        if token == syntax.audio_start {
            starts.push(index + 1);
        }
        if token == syntax.audio_end {
            ends.push(index);
        }
    }
    if starts.len() != ends.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{} audio start delimiter(s) for {} end delimiter(s)",
                starts.len(),
                ends.len()
            ),
        ));
    }
    starts
        .into_iter()
        .zip(ends)
        .map(|(start, end)| {
            if start > end || end > tokens.len() {
                return Err(media_error(
                    "prompt",
                    format!(
                        "audio span {start}..{end} is outside {} token(s)",
                        tokens.len()
                    ),
                ));
            }
            Ok(start..end)
        })
        .collect()
}

/// Expands a MiniCPM-o prompt string whose image and audio sentinels were left
/// as text by the chat template.
///
/// The sentinels are replaced with the structured `<image>`/`<slice>` and
/// `<|audio_start|>`/`<|audio_end|>` placeholders, the expanded text is
/// tokenized once, and the `<unk>` runs between those delimiters are filled
/// with the image and audio tower rows in prompt order. Canvas MRoPE positions
/// are computed from the image spans and their patch-grid target sizes.
pub fn expand_minicpmo_prompt(
    instance: &Instance,
    media: &MediaInput,
    prompt: &str,
    syntax: &MiniCpmoSyntax,
    encode_text: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
) -> Result<ExpandedPrompt, MultimodalError> {
    if !media.videos.is_empty() {
        return Err(media_error(
            "media",
            "MiniCPM-o prompt expansion does not accept video",
        ));
    }
    if !media.images.is_empty() {
        instance.require_tower(Tower::Vision)?;
    }
    if !media.audio.is_empty() {
        instance.require_tower(Tower::Audio)?;
    }

    let normalized = normalize_minicpmo_sentinels(prompt);
    let image_sentinels = normalized.matches(MINICPMO_IMAGE_SENTINEL).count();
    let audio_sentinels = normalized.matches(MINICPMO_AUDIO_SENTINEL).count();
    if image_sentinels != media.images.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{image_sentinels} image sentinel(s) for {} image item(s) provided",
                media.images.len()
            ),
        ));
    }
    if audio_sentinels != media.audio.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{audio_sentinels} audio sentinel(s) for {} audio clip(s) provided",
                media.audio.len()
            ),
        ));
    }

    let vision_config = instance.vision.as_ref().map(|tower| tower.config());
    let audio_config = instance.audio.as_ref().map(|tower| tower.config());

    struct ImageBlocks {
        tgt_sizes: Vec<[usize; 2]>,
        grid: Option<[usize; 2]>,
    }

    let mut image_placeholders = Vec::with_capacity(media.images.len());
    let mut image_blocks: Vec<ImageBlocks> = Vec::with_capacity(media.images.len());
    let mut pixels: Vec<f32> = Vec::new();
    let mut grids: Vec<[usize; 3]> = Vec::new();
    if !media.images.is_empty() {
        let preprocess = vision_config
            .and_then(|config| config.minicpm_preprocess.as_ref())
            .ok_or_else(|| {
                media_error(
                    "vision tower",
                    "the config carries no MiniCPM-o image preprocessor",
                )
            })?;
        for (index, raw) in media.images.iter().enumerate() {
            let processed = process_minicpm_image(raw, preprocess)
                .map_err(|message| media_error(format!("image {}", index + 1), message))?;
            let expected_blocks = 1 + if syntax.slice_mode {
                processed.counts.grid.map_or(0, |[cols, rows]| cols * rows)
            } else {
                0
            };
            if processed.grids.len() != expected_blocks
                || processed.tgt_sizes.len() != expected_blocks
            {
                return Err(media_error(
                    format!("image {}", index + 1),
                    format!(
                        "preprocessed {} block(s) and {} target size(s) for {expected_blocks} placeholder block(s)",
                        processed.grids.len(),
                        processed.tgt_sizes.len()
                    ),
                ));
            }
            pixels.extend_from_slice(&processed.pixels);
            grids.extend_from_slice(&processed.grids);
            image_placeholders.push(minicpmo_image_placeholder(index, &processed.counts, syntax));
            image_blocks.push(ImageBlocks {
                tgt_sizes: processed.tgt_sizes,
                grid: processed.counts.grid,
            });
        }
    }
    let vision_rows = if !grids.is_empty() {
        let tower = instance
            .vision
            .as_ref()
            .ok_or_else(|| media_error("vision tower", "the tower is not loaded"))?;
        let rows = tower
            .encode(&pixels, &grids)
            .map_err(|error| media_error("vision tower", error.to_string()))?;
        if rows.len() != grids.len() {
            return Err(media_error(
                "vision tower",
                format!(
                    "projected {} block(s) for {} block(s) requested",
                    rows.len(),
                    grids.len()
                ),
            ));
        }
        rows
    } else {
        Vec::new()
    };

    let mut audio_placeholders = Vec::with_capacity(media.audio.len());
    let mut audio_rows: Vec<Vec<Vec<f32>>> = Vec::with_capacity(media.audio.len());
    if !media.audio.is_empty() {
        let config = audio_config
            .ok_or_else(|| media_error("audio tower", "no audio tower configuration"))?;
        let whisper = config.whisper.as_ref().ok_or_else(|| {
            media_error(
                "audio tower",
                "the config carries no Whisper feature extractor",
            )
        })?;
        let extractor = WhisperFeatureExtractor::new(whisper.clone())
            .map_err(|message| media_error("audio front end", message))?;
        let pool_step = config.audio_pool_step.max(1);
        let mut mels: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut clip_chunks: Vec<std::ops::Range<usize>> = Vec::with_capacity(media.audio.len());
        let mut clip_tokens: Vec<usize> = Vec::with_capacity(media.audio.len());
        for (index, wav) in media.audio.iter().enumerate() {
            let (samples, sample_rate) = decode_wav(wav).map_err(|error| {
                media_error(format!("audio clip {}", index + 1), error.to_string())
            })?;
            if sample_rate != whisper.sampling_rate {
                return Err(media_error(
                    format!("audio clip {}", index + 1),
                    format!(
                        "sampled at {sample_rate} Hz, the front end expects {} Hz",
                        whisper.sampling_rate
                    ),
                ));
            }
            let tokens = whisper_pooled_tokens(
                whisper_feature_frames(samples.len(), whisper.hop_length),
                pool_step,
            );
            let chunk_start = mels.len();
            for chunk in samples.chunks(whisper.n_samples) {
                let mel = extractor
                    .log_mel(chunk)
                    .map_err(|message| media_error(format!("audio clip {}", index + 1), message))?;
                mels.push(mel);
            }
            let chunk_end = mels.len();
            clip_chunks.push(chunk_start..chunk_end);
            clip_tokens.push(tokens);
            audio_placeholders.push(minicpmo_audio_placeholder(tokens));
        }
        let encoded = if mels.is_empty() {
            Vec::new()
        } else {
            let tower = instance
                .audio
                .as_ref()
                .ok_or_else(|| media_error("audio tower", "the tower is not loaded"))?;
            let rows = tower
                .encode(&mels)
                .map_err(|error| media_error("audio tower", error.to_string()))?;
            if rows.len() != mels.len() {
                return Err(media_error(
                    "audio tower",
                    format!(
                        "projected {} chunk(s) for {} chunk(s) requested",
                        rows.len(),
                        mels.len()
                    ),
                ));
            }
            rows
        };
        for (index, chunk_range) in clip_chunks.iter().enumerate() {
            let mut rows: Vec<Vec<f32>> = Vec::new();
            for chunk_index in chunk_range.clone() {
                rows.extend(encoded[chunk_index].iter().cloned());
            }
            if rows.len() != clip_tokens[index] {
                return Err(media_error(
                    format!("audio clip {}", index + 1),
                    format!(
                        "projected {} row(s), the placeholder has {} token(s)",
                        rows.len(),
                        clip_tokens[index]
                    ),
                ));
            }
            audio_rows.push(rows);
        }
    }

    let expanded_text =
        expand_minicpmo_sentinels(&normalized, &image_placeholders, &audio_placeholders)?;
    let raw_tokens =
        encode_text(&expanded_text).map_err(|message| media_error("prompt", message))?;
    let tokens: Vec<i32> = match syntax.listen {
        Some(listen) => raw_tokens.into_iter().filter(|&id| id != listen).collect(),
        None => raw_tokens,
    };

    let image_spans = scan_minicpmo_image_spans(&tokens, syntax)?;
    if image_spans.len() != grids.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{} image token span(s) for {} preprocessed image block(s)",
                image_spans.len(),
                grids.len()
            ),
        ));
    }
    let audio_spans = scan_minicpmo_audio_spans(&tokens, syntax)?;
    if audio_spans.len() != audio_rows.len() {
        return Err(media_error(
            "prompt",
            format!(
                "{} audio token span(s) for {} audio clip(s) provided",
                audio_spans.len(),
                audio_rows.len()
            ),
        ));
    }

    let mut embeds: Vec<Option<Vec<f32>>> = vec![None; tokens.len()];
    for (block_index, span) in image_spans.iter().enumerate() {
        let rows = &vision_rows[block_index];
        if rows.len() != span.len() {
            return Err(media_error(
                "image placeholder",
                format!(
                    "{} projected row(s) for {} image token(s)",
                    rows.len(),
                    span.len()
                ),
            ));
        }
        for (offset, row) in rows.iter().enumerate() {
            embeds[span.start + offset] = Some(row.clone());
        }
    }
    for (clip_index, span) in audio_spans.iter().enumerate() {
        let rows = &audio_rows[clip_index];
        if rows.len() != span.len() {
            return Err(media_error(
                "audio placeholder",
                format!(
                    "{} projected row(s) for {} audio token(s)",
                    rows.len(),
                    span.len()
                ),
            ));
        }
        for (offset, row) in rows.iter().enumerate() {
            embeds[span.start + offset] = Some(row.clone());
        }
    }

    let mut canvas_images = Vec::with_capacity(image_blocks.len());
    let mut span_cursor = 0usize;
    for blocks in &image_blocks {
        let block_count = blocks.tgt_sizes.len();
        if block_count == 0 {
            return Err(media_error("image placeholder", "no image blocks"));
        }
        let block_spans = image_spans
            .get(span_cursor..span_cursor + block_count)
            .ok_or_else(|| media_error("image placeholder", "image spans ended early"))?;
        let source_span = &block_spans[0];
        let source_target = blocks.tgt_sizes[0];
        let slices = block_spans[1..]
            .iter()
            .zip(&blocks.tgt_sizes[1..])
            .map(|(span, target)| (span.start, span.end, (target[0], target[1])))
            .collect();
        canvas_images.push(CanvasImage {
            source_start: source_span.start,
            source_end: source_span.end,
            target: (source_target[0], source_target[1]),
            slices,
            slice_grid: blocks.grid.map(|[cols, rows]| (cols, rows)),
        });
        span_cursor += block_count;
    }

    let (positions, rope_delta, decode_axis_delta) =
        assign_canvas_positions(&tokens, &canvas_images, syntax, 0);
    Ok(ExpandedPrompt {
        tokens,
        embeds,
        positions_3d: Some(positions),
        rope_delta,
        decode_axis_delta,
        image_spans,
        audio_spans,
        bidirectional_image_attn: false,
    })
}

/// Expands one video placeholder into its per-segment blocks: a timestamp, then
/// the segment's rows between a vision start and a vision end.
#[allow(clippy::too_many_arguments)]
fn push_video(
    expanded: &mut ExpandedPrompt,
    config: &VisionConfig,
    grid: [usize; 3],
    rows: &[Vec<f32>],
    mut positions_3d: Option<&mut Vec<[usize; 3]>>,
    st_idx: &mut usize,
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
    let merge = config.preprocess.merge_size.max(1);
    if positions_3d.is_some()
        && (!grid[1].is_multiple_of(merge)
            || !grid[2].is_multiple_of(merge)
            || (grid[1] / merge) * (grid[2] / merge) != segment_rows)
    {
        return Err(media_error(
            "video placeholder",
            format!("grid {grid:?} is incompatible with merge {merge} and {segment_rows} rows"),
        ));
    }
    let (llm_h, llm_w) = (grid[1] / merge, grid[2] / merge);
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
            push(expanded, id, None, positions_3d.as_deref_mut(), st_idx);
        }
        push(
            expanded,
            config.vision_start_token_id,
            None,
            positions_3d.as_deref_mut(),
            st_idx,
        );
        let base = segment * segment_rows;
        for row in &rows[base..base + segment_rows] {
            expanded.tokens.push(config.video_token_id);
            expanded.embeds.push(Some(row.clone()));
        }
        if let Some(pos) = positions_3d.as_deref_mut() {
            for ih in 0..llm_h {
                for iw in 0..llm_w {
                    pos.push([*st_idx, *st_idx + ih, *st_idx + iw]);
                }
            }
            *st_idx += 1usize.max(llm_h).max(llm_w);
        }
        push(
            expanded,
            config.vision_end_token_id,
            None,
            positions_3d.as_deref_mut(),
            st_idx,
        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::VisionTowerKind;
    use mantle_ops::vision::PreprocessConfig;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg() & 0xedb8_8320;
                crc = (crc >> 1) ^ mask;
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in data {
            a = (a + u32::from(byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    fn png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    fn synthetic_rgb_png(width: usize, height: usize, fill: u8) -> Vec<u8> {
        let mut raw = Vec::with_capacity(height * (1 + width * 3));
        for y in 0..height {
            raw.push(0);
            for x in 0..width {
                let v = fill.wrapping_add((x ^ y) as u8);
                raw.extend_from_slice(&[v, v.wrapping_add(1), v.wrapping_add(2)]);
            }
        }
        let mut zlib = Vec::with_capacity(raw.len() + 32);
        zlib.extend_from_slice(&[0x78, 0x01]);
        let mut pos = 0;
        while pos < raw.len() {
            let end = (pos + 65_535).min(raw.len());
            let chunk = &raw[pos..end];
            let last = u8::from(end == raw.len());
            zlib.push(last);
            let len = chunk.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(chunk);
            pos = end;
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        png_chunk(&mut png, b"IHDR", &ihdr);
        png_chunk(&mut png, b"IDAT", &zlib);
        png_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn qwen35_cfg(
        patch_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        video_min_pixels: usize,
        video_max_pixels: usize,
        collapse_video_wrapper: bool,
    ) -> VisionConfig {
        VisionConfig {
            kind: VisionTowerKind::Qwen35,
            preprocess: PreprocessConfig {
                in_channels: 3,
                patch_size,
                merge_size: 2,
                temporal_patch: 2,
                image_mean: vec![0.5; 3],
                image_std: vec![0.5; 3],
                rescale_factor: 1.0 / 255.0,
                min_pixels,
                max_pixels,
                video_min_pixels,
                video_max_pixels,
            },
            hidden_size: 8,
            conv_kernel_size: 0,
            intermediate_size: 16,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 4,
            num_position_embeddings: 16,
            layer_types: vec!["full_attention".to_string()],
            norm_eps: 1e-6,
            rope_theta: 10_000.0,
            downsample_factor: 2,
            projector_hidden_size: 32,
            projector_layer_norm_eps: 1e-6,
            projector_bias: true,
            text_hidden_size: 4,
            image_token_id: 60,
            video_token_id: 61,
            vision_start_token_id: 58,
            vision_end_token_id: 59,
            video_fps: 2.0,
            uses_mrope: true,
            collapse_video_wrapper,
            insert_layer_id: 0,
            window_kernel_size: [1, 1],
            merge_kernel_size: [1, 1],
            merger_times: 1,
            image_feature_size: 0,
            slice_mode: false,
            use_image_id: false,
            minicpm_preprocess: None,
        }
    }

    fn stub_vision_rows(
        _pixels: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        Ok(grids
            .iter()
            .enumerate()
            .map(|(gi, g)| {
                let count = g[0] * (g[1] / 2) * (g[2] / 2);
                (0..count).map(|r| vec![(gi * 100 + r) as f32; 4]).collect()
            })
            .collect())
    }

    #[test]
    fn mrope_image_grid_1x4x6_matches_hf_positions_and_delta() {
        let cfg = qwen35_cfg(8, 1024, 4096, 512, 4096, true);
        let media = MediaInput {
            images: vec![synthetic_rgb_png(48, 32, 10)],
            ..Default::default()
        };
        let prompt = [2, 3, 58, 60, 59, 4, 5, 6];
        let expanded = expand_with_towers(
            Some(&cfg),
            None,
            &media,
            &prompt,
            &mut |_| Ok(vec![]),
            stub_vision_rows,
            |_| Ok(vec![]),
        )
        .expect("expand 1x4x6");
        assert_eq!(
            expanded.tokens,
            vec![2, 3, 58, 60, 60, 60, 60, 60, 60, 59, 4, 5, 6]
        );
        assert_eq!(expanded.image_spans, vec![3..9]);
        assert!(!expanded.bidirectional_image_attn);
        assert_eq!(expanded.rope_delta, -3);
        assert_eq!(
            expanded.positions_3d,
            Some(vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 3, 5],
                [3, 4, 3],
                [3, 4, 4],
                [3, 4, 5],
                [6, 6, 6],
                [7, 7, 7],
                [8, 8, 8],
                [9, 9, 9],
            ])
        );
    }

    #[test]
    fn mrope_image_grid_1x14x20_gives_rope_delta_minus_60() {
        let cfg = qwen35_cfg(16, 65_536, 16_777_216, 4096, 25_165_824, true);
        let media = MediaInput {
            images: vec![synthetic_rgb_png(320, 224, 33)],
            ..Default::default()
        };
        let prompt = [10, 58, 60, 59, 11];
        let expanded = expand_with_towers(
            Some(&cfg),
            None,
            &media,
            &prompt,
            &mut |_| Ok(vec![]),
            stub_vision_rows,
            |_| Ok(vec![]),
        )
        .expect("expand 1x14x20");
        assert_eq!(expanded.tokens.len(), 74);
        assert_eq!(expanded.image_spans, vec![2..72]);
        assert_eq!(expanded.rope_delta, -60);
        let pos = expanded.positions_3d.expect("positions_3d");
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        assert_eq!(pos[2], [2, 2, 2]);
        assert_eq!(pos[11], [2, 2, 11]);
        assert_eq!(pos[12], [2, 3, 2]);
        assert_eq!(pos[71], [2, 8, 11]);
        assert_eq!(pos[72], [12, 12, 12]);
        assert_eq!(pos[73], [13, 13, 13]);
    }

    #[test]
    fn video_wrapper_collapse_and_preserve_match_mrope_positions() {
        let frames = vec![
            synthetic_rgb_png(16, 32, 1),
            synthetic_rgb_png(16, 32, 2),
            synthetic_rgb_png(16, 32, 3),
            synthetic_rgb_png(16, 32, 4),
        ];
        let media = MediaInput {
            videos: vec![frames],
            ..Default::default()
        };
        let prompt = [2, 58, 61, 59, 4];

        let collapsed_cfg = qwen35_cfg(8, 1024, 4096, 512, 4096, true);
        let mut call = 0usize;
        let collapsed = expand_with_towers(
            Some(&collapsed_cfg),
            None,
            &media,
            &prompt,
            &mut |_| {
                call += 1;
                Ok(if call == 2 { vec![7] } else { vec![] })
            },
            stub_vision_rows,
            |_| Ok(vec![]),
        )
        .expect("expand collapsed video");
        assert_eq!(
            collapsed.tokens,
            vec![2, 58, 61, 61, 59, 7, 58, 61, 61, 59, 4]
        );
        assert_eq!(collapsed.rope_delta, 0);
        assert_eq!(
            collapsed.positions_3d,
            Some(vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 3, 2],
                [4, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
                [7, 8, 7],
                [9, 9, 9],
                [10, 10, 10],
            ])
        );

        let preserved_cfg = qwen35_cfg(8, 1024, 4096, 512, 4096, false);
        let mut call = 0usize;
        let preserved = expand_with_towers(
            Some(&preserved_cfg),
            None,
            &media,
            &prompt,
            &mut |_| {
                call += 1;
                Ok(if call == 2 { vec![7] } else { vec![] })
            },
            stub_vision_rows,
            |_| Ok(vec![]),
        )
        .expect("expand preserved video");
        assert_eq!(
            preserved.tokens,
            vec![2, 58, 58, 61, 61, 59, 7, 58, 61, 61, 59, 59, 4]
        );
        assert_eq!(preserved.rope_delta, 0);
    }

    #[test]
    fn two_image_prompt_accumulates_st_idx_and_image_spans() {
        let cfg = qwen35_cfg(8, 1024, 4096, 512, 4096, true);
        let media = MediaInput {
            images: vec![synthetic_rgb_png(48, 32, 10), synthetic_rgb_png(32, 32, 20)],
            ..Default::default()
        };
        let prompt = [1, 58, 60, 59, 2, 58, 60, 59, 3];
        let expanded = expand_with_towers(
            Some(&cfg),
            None,
            &media,
            &prompt,
            &mut |_| Ok(vec![]),
            stub_vision_rows,
            |_| Ok(vec![]),
        )
        .expect("expand two images");
        assert_eq!(expanded.image_spans, vec![2..8, 11..15]);
        assert_eq!(expanded.tokens.len(), 17);
        // Image 1: 6 tokens advance st_idx by max(1, 2, 3) = 3 (-3 delta).
        // Image 2: 4 tokens advance st_idx by max(1, 2, 2) = 2 (-2 delta).
        assert_eq!(expanded.rope_delta, -5);
        let pos = expanded.positions_3d.expect("positions_3d");
        assert_eq!(pos[2], [2, 2, 2]);
        assert_eq!(pos[7], [2, 3, 4]);
        assert_eq!(pos[8], [5, 5, 5]);
        assert_eq!(pos[11], [8, 8, 8]);
        assert_eq!(pos[14], [8, 9, 9]);
        assert_eq!(pos[15], [10, 10, 10]);
        assert_eq!(pos[16], [11, 11, 11]);
    }

    fn minicpmo_syntax_for_tests(use_image_id: bool, slice_mode: bool) -> MiniCpmoSyntax {
        MiniCpmoSyntax {
            image: 248078,
            image_end: 248079,
            slice: 248088,
            slice_end: 248089,
            image_id_start: 248090,
            image_id_end: 248091,
            audio_start: 248070,
            audio_end: 248071,
            unk: 248077,
            listen: Some(248102),
            newline: Some(198),
            use_image_id,
            slice_mode,
        }
    }

    #[test]
    fn minicpmo_placeholders_match_reference_layout() {
        let counts = ImageTokenCounts {
            source: 2,
            patch: 1,
            grid: Some([2, 2]),
        };
        let rendered =
            minicpmo_image_placeholder(3, &counts, &minicpmo_syntax_for_tests(true, true));
        assert_eq!(
            rendered,
            "<image_id>3</image_id><image><unk><unk></image>\
<slice><unk></slice><slice><unk></slice>\n\
<slice><unk></slice><slice><unk></slice>"
        );
        assert_eq!(
            minicpmo_image_placeholder(0, &counts, &minicpmo_syntax_for_tests(false, false)),
            "<image><unk><unk></image>"
        );
        assert_eq!(
            minicpmo_audio_placeholder(3),
            "<|audio_start|><unk><unk><unk><|audio_end|>"
        );
    }

    #[test]
    fn minicpmo_sentinels_normalise_and_expand_in_prompt_order() {
        let normalized = normalize_minicpmo_sentinels(
            "a(<image>./</image>)b<audio>./</audio>c(<audio>./</audio>)",
        );
        assert_eq!(normalized.matches(MINICPMO_IMAGE_SENTINEL).count(), 1);
        assert_eq!(normalized.matches(MINICPMO_AUDIO_SENTINEL).count(), 2);
        let expanded = expand_minicpmo_sentinels(
            &normalized,
            &["IMG".to_string()],
            &["AUD1".to_string(), "AUD2".to_string()],
        )
        .expect("expand sentinels");
        assert_eq!(expanded, "aIMGbAUD1cAUD2");
        assert!(expand_minicpmo_sentinels(&normalized, &[], &[]).is_err());
    }

    #[test]
    fn minicpmo_span_scans_pair_image_and_audio_delimiters() {
        let syntax = minicpmo_syntax_for_tests(true, true);
        let tokens = vec![
            5,
            syntax.image,
            syntax.unk,
            syntax.unk,
            syntax.image_end,
            syntax.slice,
            syntax.unk,
            syntax.slice_end,
            syntax.audio_start,
            syntax.unk,
            syntax.audio_end,
            6,
        ];
        assert_eq!(
            scan_minicpmo_image_spans(&tokens, &syntax).expect("image spans"),
            vec![2..4, 6..7]
        );
        assert_eq!(
            scan_minicpmo_audio_spans(&tokens, &syntax).expect("audio spans"),
            vec![9..10]
        );
        let unmatched = vec![syntax.image, syntax.unk];
        assert!(scan_minicpmo_image_spans(&unmatched, &syntax).is_err());
        let reversed = vec![syntax.image_end, syntax.unk, syntax.image];
        assert!(scan_minicpmo_image_spans(&reversed, &syntax).is_err());
    }
}
