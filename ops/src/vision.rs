//! Image and video preprocessing for patch-based vision towers.
//!
//! Decoding produces channel-first RGB8; `patchify` cuts a grid of square
//! patches, normalises them and stacks them merge-block-major. Every parameter
//! these need, the patch and merge grid, channel count, temporal slot count,
//! mean, std, rescale factor and pixel bounds, arrives on
//! [`PreprocessConfig`]; nothing here is specific to a checkpoint.
//!
//! The resize is torchvision's `Resize(interpolation=BICUBIC, antialias=True)`
//! on uint8 data, which is integer arithmetic end to end: the cubic kernel
//! (`a = -0.5`) is evaluated in `f64`, normalised over the in-range taps and
//! quantised to int16 fixed point at the smallest precision `p` with
//! `wt_max * 2^(p+1) < 2^15`; the horizontal pass runs first, then the
//! vertical, with a round back to uint8 between them. Only the final rescale
//! and normalise are floating point, so a correct port is bit-exact against
//! the reference's dumped fixtures, not merely within a tolerance.
//!
//! Traps, each load-bearing and each gated in the tests below:
//!
//! - **Alpha composites over white, not black.** HF's `convert_to_rgb` pastes
//!   the image onto a white background, so a fully transparent pixel becomes
//!   255, not 0. The committed fixtures are all opaque, so this branch is
//!   covered with a crafted RGBA PNG instead.
//! - **`smart_resize` clamps instead of raising when the aspect ratio exceeds
//!   200.** HF raises; this returns the input size and the runtime keeps
//!   going. This is a deliberate deviation from HF.
//! - **Merge-block-major patch order is load-bearing in three places**: the row
//!   order in [`patchify`], the block and in-block offsets the row writer
//!   derives from them, and the video header of segment, then block, then
//!   in-block. Raster order yields a payload of the right length and the wrong
//!   content.
//! - **Video temporal slots pair frames `(2s, 2s+1)`**: the slot is the
//!   position inside the segment, and an odd frame count repeats the last
//!   frame rather than dropping it.
//! - **Every video frame must resize to one shape**, else the call is an error.
//!   The patch grid is shared by all segments, so a differing frame has
//!   nowhere to go.
//! - **JPEG decode is not bit-comparable to the reference fixtures.** PNG goes
//!   through integer arithmetic on both sides and is bit-exact; JPEG does not,
//!   because `jpeg-decoder`'s integer IDCT rounds differently (a grayscale
//!   probe differs by at most 1 per channel) and its 4:2:0 chroma upsampling
//!   differs from fancy upsampling. The tests below measure the gap on a
//!   committed probe and bound it. The decoder covers the formats the
//!   reference emits, 8-bit RGB and grayscale; CMYK and 16-bit grayscale are
//!   refused rather than decoded through a different colour convention.

use std::io::Cursor;

/// Preprocessing parameters: the subset of the vision config this module
/// reads.
#[derive(Clone, Debug)]
pub struct PreprocessConfig {
    pub in_channels: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch: usize,
    pub image_mean: Vec<f64>,
    pub image_std: Vec<f64>,
    pub rescale_factor: f64,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub video_min_pixels: usize,
    pub video_max_pixels: usize,
}

impl PreprocessConfig {
    /// Floats per patch row: `in_channels * temporal_patch * patch_size^2`.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch * self.patch_size * self.patch_size
    }
}

/// Strategy used to pick resized image dimensions before patchifying.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ResizeMode {
    #[default]
    SmartResize,
    Fixed {
        height: usize,
        width: usize,
    },
    PatchBudget {
        max_patches: usize,
        pooling_kernel_size: usize,
    },
}

/// Computes resized `(height, width)` preserving aspect ratio within a patch
/// budget, rounding both sides down to multiples of `pooling_kernel_size * patch_size`.
///
/// Matches HF `transformers/models/gemma4/image_processing_gemma4.py`.
pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err(format!(
            "vision: aspect_ratio_preserving_size requires positive dimensions, got {height}x{width}"
        ));
    }
    let side_mult = pooling_kernel_size
        .checked_mul(patch_size)
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            format!(
                "vision: invalid side multiplier for pooling_kernel_size={pooling_kernel_size}, patch_size={patch_size}"
            )
        })?;
    let total_px = height
        .checked_mul(width)
        .ok_or_else(|| format!("vision: pixel count overflow for {height}x{width}"))?;
    let patch_px = patch_size
        .checked_mul(patch_size)
        .ok_or_else(|| format!("vision: patch pixel overflow for patch_size={patch_size}"))?;
    let target_px = max_patches
        .checked_mul(patch_px)
        .ok_or_else(|| format!("vision: target pixel overflow for max_patches={max_patches}"))?;
    let pool_area = pooling_kernel_size
        .checked_mul(pooling_kernel_size)
        .ok_or_else(|| {
            format!("vision: pooling area overflow for pooling_kernel_size={pooling_kernel_size}")
        })?;

    let factor = (target_px as f64 / total_px as f64).sqrt();
    let mut target_h = (factor * height as f64 / side_mult as f64).floor() as usize * side_mult;
    let mut target_w = (factor * width as f64 / side_mult as f64).floor() as usize * side_mult;

    if target_h == 0 && target_w == 0 {
        return Err(format!(
            "vision: cannot fit {height}x{width} into max_patches={max_patches} \
             (patch_size={patch_size}, pooling_kernel_size={pooling_kernel_size})"
        ));
    }

    let max_side = (max_patches / pool_area) * side_mult;
    if target_h == 0 {
        target_h = side_mult;
        target_w = ((width as f64 / height as f64).floor() as usize * side_mult).min(max_side);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = ((height as f64 / width as f64).floor() as usize * side_mult).min(max_side);
    }

    if target_h == 0 || target_w == 0 {
        return Err(format!(
            "vision: degenerate resized size {target_h}x{target_w} for {height}x{width}"
        ));
    }
    if target_h
        .checked_mul(target_w)
        .is_none_or(|px| px > target_px)
    {
        return Err(format!(
            "vision: resized size {target_h}x{target_w} exceeds target_px={target_px}"
        ));
    }
    Ok((target_h, target_w))
}

/// Computes resized `(height, width)` according to `mode` and `config`.
pub fn compute_resized_dims(
    height: usize,
    width: usize,
    mode: ResizeMode,
    config: &PreprocessConfig,
) -> Result<(usize, usize), String> {
    match mode {
        ResizeMode::SmartResize => {
            if height == 0 || width == 0 {
                return Err(format!(
                    "vision: smart_resize requires positive dimensions, got {height}x{width}"
                ));
            }
            if config.patch_size == 0 || config.merge_size == 0 {
                return Err("vision: invalid patch/merge size".to_string());
            }
            let factor = config.patch_size * config.merge_size;
            Ok(smart_resize(
                height,
                width,
                factor,
                config.min_pixels,
                config.max_pixels,
            ))
        }
        ResizeMode::Fixed {
            height: target_h,
            width: target_w,
        } => {
            if target_h == 0 || target_w == 0 {
                return Err(format!(
                    "vision: fixed resize requires positive dimensions, got {target_h}x{target_w}"
                ));
            }
            Ok((target_h, target_w))
        }
        ResizeMode::PatchBudget {
            max_patches,
            pooling_kernel_size,
        } => aspect_ratio_preserving_size(
            height,
            width,
            config.patch_size,
            max_patches,
            pooling_kernel_size,
        ),
    }
}

fn axis_bilinear_taps(
    size: usize,
    side: usize,
    align_corners: bool,
) -> Vec<(usize, usize, f32, f32)> {
    let last = (side - 1) as isize;
    (0..size)
        .map(|index| {
            let src = if align_corners {
                (index as f32) * ((side - 1) as f32) / (size.saturating_sub(1).max(1) as f32)
            } else {
                (index as f32 + 0.5) * (side as f32) / (size as f32) - 0.5
            };
            let floor = src.floor();
            let f_i = floor as isize;
            let t0 = f_i.clamp(0, last) as usize;
            let t1 = (f_i + 1).clamp(0, last) as usize;
            let w0 = (1.0f32 - (src - floor).abs()).max(0.0);
            let w1 = (1.0f32 - (src - floor - 1.0).abs()).max(0.0);
            (t0, t1, w0, w1)
        })
        .collect()
}

/// Four-tap bilinear gather indices and weights returned by [`bilinear_pos_embed_taps`].
pub type BilinearPosTaps = (Vec<[usize; 4]>, Vec<[f32; 4]>);

/// Per-patch 4-tap bilinear gather indices and weights into a `side x side`
/// learned position embedding table, ordered merge-block-major when `merge > 1`
/// (or raster order when `merge == 1`), repeated across each frame `t`.
///
/// Matches HF `vision_utils.get_vision_interpolation_indices_and_weights(mode="bilinear", padding="border")`.
pub fn bilinear_pos_embed_taps(
    grids: &[[usize; 3]],
    side: usize,
    merge: usize,
    align_corners: bool,
) -> Result<BilinearPosTaps, String> {
    if side == 0 || merge == 0 {
        return Err(format!(
            "vision: bilinear_pos_embed_taps requires side > 0 and merge > 0, got side={side}, merge={merge}"
        ));
    }
    let mut total_patches = 0usize;
    for &[t, h, w] in grids {
        if h == 0 || w == 0 || !h.is_multiple_of(merge) || !w.is_multiple_of(merge) {
            return Err(format!(
                "vision: invalid grid [{t}, {h}, {w}] for merge={merge}"
            ));
        }
        let grid_patches = t
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .ok_or_else(|| format!("vision: patch count overflow for grid [{t}, {h}, {w}]"))?;
        total_patches = total_patches
            .checked_add(grid_patches)
            .ok_or_else(|| "vision: total patch count overflow".to_string())?;
    }

    let mut indices = Vec::with_capacity(total_patches);
    let mut weights = Vec::with_capacity(total_patches);
    for &[t, h, w] in grids {
        let row_taps = axis_bilinear_taps(h, side, align_corners);
        let col_taps = axis_bilinear_taps(w, side, align_corners);
        for _frame in 0..t {
            for block_row in 0..(h / merge) {
                for block_col in 0..(w / merge) {
                    for in_row in 0..merge {
                        let (h0, h1, wh0, wh1) = row_taps[block_row * merge + in_row];
                        for in_col in 0..merge {
                            let (w0, w1, ww0, ww1) = col_taps[block_col * merge + in_col];
                            indices.push([
                                h0 * side + w0,
                                h0 * side + w1,
                                h1 * side + w0,
                                h1 * side + w1,
                            ]);
                            weights.push([wh0 * ww0, wh0 * ww1, wh1 * ww0, wh1 * ww1]);
                        }
                    }
                }
            }
        }
    }
    Ok((indices, weights))
}

/// Adds bilinearly interpolated 2D learned position embeddings from a
/// `side x side x hidden_size` table into `hidden` in place.
pub fn apply_bilinear_pos_embed_2d(
    hidden: &mut [f32],
    pos_table: &[f32],
    hidden_size: usize,
    grids: &[[usize; 3]],
    side: usize,
    merge: usize,
    align_corners: bool,
) -> Result<(), String> {
    if hidden_size == 0 {
        return Err("vision: apply_bilinear_pos_embed_2d requires hidden_size > 0".to_string());
    }
    let want_table = side
        .checked_mul(side)
        .and_then(|n| n.checked_mul(hidden_size))
        .ok_or_else(|| "vision: pos_table size overflow".to_string())?;
    if pos_table.len() != want_table {
        return Err(format!(
            "vision: pos_table len {} does not match {side}x{side}x{hidden_size} ({want_table})",
            pos_table.len()
        ));
    }
    let (indices, weights) = bilinear_pos_embed_taps(grids, side, merge, align_corners)?;
    let want_hidden = indices
        .len()
        .checked_mul(hidden_size)
        .ok_or_else(|| "vision: hidden size overflow".to_string())?;
    if hidden.len() != want_hidden {
        return Err(format!(
            "vision: hidden len {} does not match {} patches x {hidden_size} ({want_hidden})",
            hidden.len(),
            indices.len()
        ));
    }

    for (patch, (tap_idx, tap_w)) in indices.iter().zip(&weights).enumerate() {
        let dst = &mut hidden[patch * hidden_size..(patch + 1) * hidden_size];
        let r0 = &pos_table[tap_idx[0] * hidden_size..(tap_idx[0] + 1) * hidden_size];
        let r1 = &pos_table[tap_idx[1] * hidden_size..(tap_idx[1] + 1) * hidden_size];
        let r2 = &pos_table[tap_idx[2] * hidden_size..(tap_idx[2] + 1) * hidden_size];
        let r3 = &pos_table[tap_idx[3] * hidden_size..(tap_idx[3] + 1) * hidden_size];
        let [w0, w1, w2, w3] = *tap_w;
        for c in 0..hidden_size {
            dst[c] += w0 * r0[c] + w1 * r1[c] + w2 * r2[c] + w3 * r3[c];
        }
    }
    Ok(())
}

/// A decoded image: channel-first RGB8, `3 * height * width` bytes.
struct RgbImage {
    pub pixels: Vec<u8>,
    pub height: usize,
    pub width: usize,
}

/// Decodes PNG or JPEG bytes to channel-first RGB8, compositing any alpha over
/// white the way HF's `convert_to_rgb` does.
fn decode_image_rgb(raw: &[u8]) -> Result<RgbImage, String> {
    if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        decode_png(raw)
    } else if raw.starts_with(&[0xff, 0xd8]) {
        decode_jpeg(raw)
    } else {
        Err("vision: decode image: not PNG or JPEG".to_string())
    }
}

fn decode_png(raw: &[u8]) -> Result<RgbImage, String> {
    let mut decoder = png::Decoder::new(Cursor::new(raw));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .map_err(|error| format!("vision: decode image: {error}"))?;
    let mut buffer = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|error| format!("vision: decode image: {error}"))?;
    let width = info.width as usize;
    let height = info.height as usize;
    let (samples, channels) = expand_png_samples(
        &buffer[..info.buffer_size()],
        info.color_type,
        info.bit_depth,
    )?;
    Ok(compose_rgb8(&samples, channels, height, width))
}

/// Widens PNG samples to 16 bits.
fn expand_png_samples(
    data: &[u8],
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
) -> Result<(Vec<u16>, usize), String> {
    let channels = match color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => {
            return Err("vision: decode image: unexpanded palette".to_string());
        }
    };
    let samples: Vec<u16> = match bit_depth {
        png::BitDepth::Eight => data.iter().map(|&v| u16::from(v) * 0x101).collect(),
        png::BitDepth::Sixteen => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_be_bytes(*pair))
            .collect(),
        other => {
            return Err(format!("vision: decode image: unsupported depth {other:?}"));
        }
    };
    Ok((samples, channels))
}

fn decode_jpeg(raw: &[u8]) -> Result<RgbImage, String> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(raw));
    let decoded = decoder
        .decode()
        .map_err(|error| format!("vision: decode image: {error}"))?;
    let info = decoder
        .info()
        .ok_or_else(|| "vision: decode image: no JPEG header".to_string())?;
    let width = info.width as usize;
    let height = info.height as usize;
    match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            let samples: Vec<u16> = decoded.iter().map(|&v| u16::from(v) * 0x101).collect();
            Ok(compose_rgb8(&samples, 1, height, width))
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            let samples: Vec<u16> = decoded.iter().map(|&v| u16::from(v) * 0x101).collect();
            Ok(compose_rgb8(&samples, 3, height, width))
        }
        other => Err(format!(
            "vision: decode image: unsupported JPEG pixel format {other:?}"
        )),
    }
}

/// Composites one non-premultiplied 16-bit channel over white.
///
/// Premultiplies in integer arithmetic (`c*a/0xffff`, truncating) before
/// building the float, so the composite truncates at the right place rather
/// than landing one LSB off.
fn composite_over_white(channel: u16, alpha: u16) -> u8 {
    let premultiplied = u64::from(channel) * u64::from(alpha) / 0xffff;
    let alpha = f64::from(alpha) / 65535.0;
    let value = f64::from(premultiplied as u16) / 65535.0 * alpha + (1.0 - alpha);
    (value * 255.0).round() as u8
}

fn compose_rgb8(samples: &[u16], channels: usize, height: usize, width: usize) -> RgbImage {
    let plane = height * width;
    let mut pixels = vec![0u8; 3 * plane];
    for index in 0..plane {
        let at = index * channels;
        let (r, g, b, a) = match channels {
            1 => (samples[at], samples[at], samples[at], u16::MAX),
            2 => (samples[at], samples[at], samples[at], samples[at + 1]),
            3 => (samples[at], samples[at + 1], samples[at + 2], u16::MAX),
            _ => (
                samples[at],
                samples[at + 1],
                samples[at + 2],
                samples[at + 3],
            ),
        };
        pixels[index] = composite_over_white(r, a);
        pixels[plane + index] = composite_over_white(g, a);
        pixels[2 * plane + index] = composite_over_white(b, a);
    }
    RgbImage {
        pixels,
        height,
        width,
    }
}

/// HF's `smart_resize`: round both dimensions to a multiple of `factor`, then
/// scale to fit `[min_pixels, max_pixels]` preserving the aspect ratio.
///
/// Above a 200:1 aspect ratio HF raises and this clamps to the input size,
/// which is a deliberate deviation from HF.
fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let factor = factor.max(1);
    let longer = height.max(width);
    if longer > 0 && longer as f64 / height.min(width) as f64 > 200.0 {
        return (height, width);
    }
    let mut h_bar = (height as f64 / factor as f64).round() as usize * factor;
    let mut w_bar = (width as f64 / factor as f64).round() as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / factor as f64).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / factor as f64).floor() as usize * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        w_bar = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }
    (h_bar, w_bar)
}

/// One axis of torchvision's uint8 antialias bicubic resize, quantised.
///
/// `xmin` and `q` are indexed `[output][taps]`: output `o` reads input samples
/// `xmin[o] .. xmin[o] + taps`, weighting sample `j` by `q[o][j] / 2^p`.
struct AxisCoeffs {
    xmin: Vec<i64>,
    q: Vec<i32>,
    p: u32,
    taps: usize,
}

/// Builds the fixed-point coefficients for one axis, following aten's
/// `HelperInterpCubic` antialias path.
fn compute_resize_axis(input: usize, output: usize) -> AxisCoeffs {
    let r = input as f64 / output as f64;
    let support = if r >= 1.0 { 2.0 * r } else { 2.0 };
    let taps = support.ceil() as usize * 2 + 1;
    let invscale = if r >= 1.0 { 1.0 / r } else { 1.0 };
    let mut weights = vec![0.0f64; output * taps];
    let mut xmin = vec![0i64; output];
    let mut wt_max = 0.0f64;
    for o in 0..output {
        let center = r * (o as f64 + 0.5);
        let start = ((center - support + 0.5) as i64).max(0);
        let end = ((center + support + 0.5) as i64).min(input as i64);
        let size = (end - start).clamp(0, taps as i64) as usize;
        xmin[o] = start;
        let mut total = 0.0;
        for j in 0..size {
            let weight = cubic_bicubic_aa((j as f64 + start as f64 - center + 0.5) * invscale);
            weights[o * taps + j] = weight;
            total += weight;
        }
        if total != 0.0 {
            let mut maximum = 0.0f64;
            for j in 0..size {
                weights[o * taps + j] /= total;
                if weights[o * taps + j] > maximum {
                    maximum = weights[o * taps + j];
                }
            }
            if maximum > wt_max {
                wt_max = maximum;
            }
        }
    }
    let mut p = 0u32;
    while p < 22 {
        let next = (0.5 + wt_max * (1u64 << (p + 1)) as f64) as i64;
        if next >= 1 << 15 {
            break;
        }
        p += 1;
    }
    let scale = (1u64 << p) as f64;
    let q = weights
        .iter()
        .map(|&weight| {
            let scaled = weight * scale;
            if scaled < 0.0 {
                (-0.5 + scaled) as i32
            } else {
                (0.5 + scaled) as i32
            }
        })
        .collect();
    AxisCoeffs { xmin, q, p, taps }
}

/// The PIL-compatible bicubic kernel (`a = -0.5`) used on the antialias path.
fn cubic_bicubic_aa(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0
    } else if ax < 2.0 {
        -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0
    } else {
        0.0
    }
}

/// Resizes one axis of uint8 samples: `clamp((sum(x*q) + 2^(p-1)) >> p)`.
fn resize_axis_u8(input: &[u8], axis: &AxisCoeffs, out: &mut [u8]) {
    // Normalised weights cap wt_max at 1, so the precision loop stops at p >= 14.
    let half = 1i32 << (axis.p - 1);
    for (o, slot) in out.iter_mut().enumerate() {
        let mut acc = half;
        let base = o * axis.taps;
        let start = axis.xmin[o];
        for j in 0..axis.taps {
            let weight = axis.q[base + j];
            if weight == 0 {
                continue;
            }
            let index = start + j as i64;
            if index < 0 || index as usize >= input.len() {
                continue;
            }
            acc += i32::from(input[index as usize]) * weight;
        }
        *slot = (acc >> axis.p).clamp(0, 255) as u8;
    }
}

/// Resizes a channel-first uint8 image to `new_height x new_width` with
/// torchvision's uint8 antialias bicubic: horizontal pass first, then vertical,
/// each rounding back to uint8.
fn resize_bicubic_u8(
    pixels: &[u8],
    height: usize,
    width: usize,
    new_height: usize,
    new_width: usize,
) -> Result<Vec<u8>, String> {
    let plane = height * width;
    if plane == 0 || !pixels.len().is_multiple_of(plane) {
        return Err(format!(
            "vision: resize of {height}x{width} cannot tile {} pixel bytes",
            pixels.len()
        ));
    }
    let channels = pixels.len() / plane;
    let horizontal = compute_resize_axis(width, new_width);
    let mut middle = vec![0u8; channels * height * new_width];
    for channel in 0..channels {
        for y in 0..height {
            let row = &pixels[channel * height * width + y * width..][..width];
            let target = &mut middle[channel * height * new_width + y * new_width..][..new_width];
            resize_axis_u8(row, &horizontal, target);
        }
    }
    let vertical = compute_resize_axis(height, new_height);
    let mut out = vec![0u8; channels * new_height * new_width];
    let mut column = vec![0u8; height];
    let mut resized = vec![0u8; new_height];
    for channel in 0..channels {
        for x in 0..new_width {
            for (y, slot) in column.iter_mut().enumerate() {
                *slot = middle[channel * height * new_width + y * new_width + x];
            }
            resize_axis_u8(&column, &vertical, &mut resized);
            for y in 0..new_height {
                out[channel * new_height * new_width + y * new_width + x] = resized[y];
            }
        }
    }
    Ok(out)
}

/// Rejects a config whose grid is empty or whose per-channel parameters do not
/// cover its channel count.
fn validate(config: &PreprocessConfig) -> Result<(), String> {
    if config.patch_size == 0 || config.merge_size == 0 {
        return Err("vision: invalid patch/merge size".to_string());
    }
    if config.image_mean.len() < config.in_channels || config.image_std.len() < config.in_channels {
        return Err(format!(
            "vision: image_mean and image_std must cover {} channels, got {} and {}",
            config.in_channels,
            config.image_mean.len(),
            config.image_std.len()
        ));
    }
    Ok(())
}

/// Patch grid dimensions, refusing a size the patchifier cannot tile into
/// merge blocks.
fn patch_grid(
    height: usize,
    width: usize,
    config: &PreprocessConfig,
) -> Result<(usize, usize), String> {
    validate(config)?;
    let (patch, merge) = (config.patch_size, config.merge_size);
    if !height.is_multiple_of(patch) || !width.is_multiple_of(patch) {
        return Err(format!(
            "vision: image {height}x{width} not divisible by patch {patch}"
        ));
    }
    let (gh, gw) = (height / patch, width / patch);
    if !gh.is_multiple_of(merge) || !gw.is_multiple_of(merge) {
        return Err(format!(
            "vision: patch grid {gh}x{gw} not divisible by merge {merge}"
        ));
    }
    Ok((gh, gw))
}

/// Converts one channel-first uint8 image into flattened patch rows, ordered
/// merge-block-major, each row `[channel][temporal][patch row][patch col]` with
/// the temporal slots duplicated. Values are rescaled and normalised.
fn patchify(
    pixels: &[u8],
    height: usize,
    width: usize,
    config: &PreprocessConfig,
) -> Result<Vec<f32>, String> {
    let (gh, gw) = patch_grid(height, width, config)?;
    if pixels.len() != config.in_channels * height * width {
        return Err(format!(
            "vision: patchify expects {} pixel bytes, got {}",
            config.in_channels * height * width,
            pixels.len()
        ));
    }
    let patch_dim = config.patch_dim();
    let frames = vec![pixels; config.temporal_patch];
    let merge = config.merge_size;
    let mut out = vec![0f32; gh * gw * patch_dim];
    for block in 0..(gh / merge) * (gw / merge) {
        for in_block in 0..merge * merge {
            let row = (block * merge * merge + in_block) * patch_dim;
            write_patch(
                &mut out[row..row + patch_dim],
                &frames,
                height,
                width,
                config,
                block,
                in_block,
            );
        }
    }
    Ok(out)
}

/// Writes one patch row from `frames`, the channel-first uint8 images of each
/// temporal slot.
fn write_patch(
    dst: &mut [f32],
    frames: &[&[u8]],
    height: usize,
    width: usize,
    config: &PreprocessConfig,
    block: usize,
    in_block: usize,
) {
    let (patch, merge) = (config.patch_size, config.merge_size);
    let blocks_per_row = width / patch / merge;
    let block_y = block / blocks_per_row;
    let block_x = block % blocks_per_row;
    let patch_y = (block_y * merge + in_block / merge) * patch;
    let patch_x = (block_x * merge + in_block % merge) * patch;
    let mut offset = 0;
    for channel in 0..config.in_channels {
        let mean = config.image_mean[channel];
        let std = config.image_std[channel];
        for frame in frames.iter().take(config.temporal_patch) {
            for py in 0..patch {
                for px in 0..patch {
                    let sample =
                        frame[channel * height * width + (patch_y + py) * width + patch_x + px];
                    let value = f64::from(sample) * config.rescale_factor;
                    dst[offset] = ((value - mean) / std) as f32;
                    offset += 1;
                }
            }
        }
    }
}

/// Preprocesses encoded images, returning the flattened patch payload and one
/// `(t, h, w)` patch grid per image.
pub fn process_images(
    images: &[Vec<u8>],
    config: &PreprocessConfig,
) -> Result<(Vec<f32>, Vec<[usize; 3]>), String> {
    validate(config)?;
    let factor = config.patch_size * config.merge_size;
    let mut pixel_values = Vec::new();
    let mut grids = Vec::with_capacity(images.len());
    for raw in images {
        let image = decode_image_rgb(raw)?;
        let (height, width) = smart_resize(
            image.height,
            image.width,
            factor,
            config.min_pixels,
            config.max_pixels,
        );
        let pixels = if height != image.height || width != image.width {
            resize_bicubic_u8(&image.pixels, image.height, image.width, height, width)?
        } else {
            image.pixels
        };
        let (gh, gw) = patch_grid(height, width, config)?;
        pixel_values.extend(patchify(&pixels, height, width, config)?);
        grids.push([1, gh, gw]);
    }
    Ok((pixel_values, grids))
}

/// Preprocesses one video given as encoded frames in temporal order, returning
/// the flattened patch payload (segment-major, then merge-block-major) and its
/// `(t, h, w)` grid.
pub fn process_video_frames(
    frames: &[Vec<u8>],
    config: &PreprocessConfig,
) -> Result<(Vec<f32>, [usize; 3]), String> {
    validate(config)?;
    let (patch, merge) = (config.patch_size, config.merge_size);
    if frames.is_empty() {
        return Err("vision: no video frames".to_string());
    }
    let factor = patch * merge;
    let temporal = config.temporal_patch.max(1);
    let mut decoded: Vec<Vec<u8>> = Vec::with_capacity(frames.len() + temporal);
    let (mut height, mut width) = (0usize, 0usize);
    for (index, raw) in frames.iter().enumerate() {
        let image =
            decode_image_rgb(raw).map_err(|error| format!("vision: frame {index}: {error}"))?;
        let (resized_height, resized_width) = smart_resize(
            image.height,
            image.width,
            factor,
            config.video_min_pixels,
            config.video_max_pixels,
        );
        let pixels = if resized_height != image.height || resized_width != image.width {
            resize_bicubic_u8(
                &image.pixels,
                image.height,
                image.width,
                resized_height,
                resized_width,
            )?
        } else {
            image.pixels
        };
        if index == 0 {
            height = resized_height;
            width = resized_width;
        } else if resized_height != height || resized_width != width {
            return Err(format!(
                "vision: frame {index} is {resized_height}x{resized_width}, want {height}x{width} \
                 (all frames must resize to one shape)"
            ));
        }
        decoded.push(pixels);
    }
    if let Some(last) = decoded.last().cloned() {
        while !decoded.len().is_multiple_of(temporal) {
            decoded.push(last.clone());
        }
    }
    let (gh, gw) = patch_grid(height, width, config)?;
    let segments = decoded.len() / temporal;
    let patch_dim = config.patch_dim();
    let mut out = vec![0f32; segments * gh * gw * patch_dim];
    for segment in 0..segments {
        let slots: Vec<&[u8]> = (0..temporal)
            .map(|slot| &decoded[segment * temporal + slot][..])
            .collect();
        for block in 0..(gh / merge) * (gw / merge) {
            for in_block in 0..merge * merge {
                let row = (segment * gh * gw + block * merge * merge + in_block) * patch_dim;
                write_patch(
                    &mut out[row..row + patch_dim],
                    &slots,
                    height,
                    width,
                    config,
                    block,
                    in_block,
                );
            }
        }
    }
    Ok((out, [segments, gh, gw]))
}

#[cfg(test)]
mod tests {
    // Vision preprocessing against dumped reference fixtures. The image path is
    // integer arithmetic until the final normalise, so the gates are bit
    // equality, not a tolerance. Each prints the measured difference beside the
    // error of a deliberately wrong variant, so the comparison is shown to
    // discriminate rather than merely pass.
    //
    // What the fixtures cannot see: `lfm3vl_test_256.png` and all four video frames
    // are already inside `[min_pixels, max_pixels]`, so they never enter the
    // resampler; only the 100x70 image does, and `resized_bytes_match_the_reference`
    // is the one gate on it. No fixture carries alpha and none is a JPEG, so those
    // branches are covered by crafted cases instead.

    use std::path::{Path, PathBuf};

    use mantle_model::load_processor_config_bytes;
    use mantle_testkit::read_f32;
    use serde_json::Value;

    use super::*;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/vision")
            .join(name)
    }

    fn read_fixture(name: &str) -> Vec<u8> {
        let path = fixture(name);
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn read_meta(name: &str) -> Value {
        serde_json::from_slice(&read_fixture(name))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    fn meta_dims(value: &Value, key: &str) -> (usize, usize) {
        let dims = value[key].as_array().expect("dimension pair");
        (
            dims[0].as_u64().expect("dim") as usize,
            dims[1].as_u64().expect("dim") as usize,
        )
    }

    /// The preprocessing half of the LFM3-VL vision config: everything the
    /// preprocessing reads comes out of the packed `processor_config.json` except
    /// the channel count, which lives in `config.json`'s `vision_config`.
    fn lfm3vl_config() -> PreprocessConfig {
        let config = load_processor_config_bytes(&read_fixture("lfm3vl_processor_config.json"))
            .expect("parse processor_config.json")
            .expect("the packed payload is not empty");
        let image = config.image_processor.expect("image_processor");
        let video = config.video_processor.expect("video_processor");
        let image_size = image.size.expect("image size block");
        let video_size = video.size.expect("video size block");
        PreprocessConfig {
            in_channels: 3,
            patch_size: image.patch_size as usize,
            merge_size: image.merge_size as usize,
            temporal_patch: image.temporal_patch_size as usize,
            image_mean: image.image_mean,
            image_std: image.image_std,
            rescale_factor: image.rescale_factor,
            min_pixels: image_size.shortest_edge as usize,
            max_pixels: image_size.longest_edge as usize,
            video_min_pixels: video_size.shortest_edge as usize,
            video_max_pixels: video_size.longest_edge as usize,
        }
    }

    fn max_abs_diff_f64(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len(), "length mismatch");
        got.iter()
            .zip(want)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0, f64::max)
    }

    /// Bit equality, reporting the first divergence with both values.
    fn assert_bit_exact(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(
            got.len(),
            want.len(),
            "{what}: {} vs {} values",
            got.len(),
            want.len()
        );
        for (index, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}: first divergence at {index}: got {a:e} (0x{:08x}), want {b:e} (0x{:08x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    fn assert_bytes_equal(got: &[u8], want: &[u8], what: &str) {
        assert_eq!(
            got.len(),
            want.len(),
            "{what}: {} vs {} bytes",
            got.len(),
            want.len()
        );
        for (index, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                a, b,
                "{what}: first divergence at {index}: got {a}, want {b}"
            );
        }
    }

    /// Non-matching byte count, for showing what a wrong kernel costs.
    fn byte_mismatches(got: &[u8], want: &[u8]) -> usize {
        got.iter().zip(want).filter(|(a, b)| a != b).count()
    }

    struct ImageCase {
        png: &'static str,
        meta: &'static str,
        resized: &'static str,
        pixels: &'static str,
    }

    const IMAGE_CASES: [ImageCase; 2] = [
        ImageCase {
            png: "lfm3vl_test_256.png",
            meta: "lfm3vl_resized_256.json",
            resized: "lfm3vl_resized_256.u8",
            pixels: "lfm3vl_image_256_pixels.f32",
        },
        ImageCase {
            png: "lfm3vl_test_100x70.png",
            meta: "lfm3vl_resized_100x70.json",
            resized: "lfm3vl_resized_100x70.u8",
            pixels: "lfm3vl_image_100x70_pixels.f32",
        },
    ];

    /// Bicubic resize replaced by a bilinear kernel, to show the gate
    /// separates the two.
    fn resize_bilinear_u8(
        pixels: &[u8],
        height: usize,
        width: usize,
        new_h: usize,
        new_w: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; 3 * new_h * new_w];
        let sample = |channel: usize, y: f64, x: f64| -> f64 {
            let y = y.clamp(0.0, (height - 1) as f64);
            let x = x.clamp(0.0, (width - 1) as f64);
            let (y0, y1) = (y.floor() as usize, (y.ceil() as usize).min(height - 1));
            let (x0, x1) = (x.floor() as usize, (x.ceil() as usize).min(width - 1));
            let (fy, fx) = (y - y0 as f64, x - x0 as f64);
            let at =
                |y: usize, x: usize| f64::from(pixels[channel * height * width + y * width + x]);
            let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
            let bottom = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        for channel in 0..3 {
            for y in 0..new_h {
                for x in 0..new_w {
                    let scale_y = (y as f64 + 0.5) * height as f64 / new_h as f64 - 0.5;
                    let scale_x = (x as f64 + 0.5) * width as f64 / new_w as f64 - 0.5;
                    out[channel * new_h * new_w + y * new_w + x] =
                        sample(channel, scale_y, scale_x).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn resized_pixels_match_reference_byte_for_byte() {
        let config = lfm3vl_config();
        let factor = config.patch_size * config.merge_size;
        for case in IMAGE_CASES {
            let meta = read_meta(case.meta);
            let (orig_h, orig_w) = meta_dims(&meta, "orig");
            let (want_h, want_w) = meta_dims(&meta, "resized");
            let image = decode_image_rgb(&read_fixture(case.png)).expect("decode");
            assert_eq!(
                (image.height, image.width),
                (orig_h, orig_w),
                "{} decode",
                case.png
            );

            let (height, width) = smart_resize(
                image.height,
                image.width,
                factor,
                config.min_pixels,
                config.max_pixels,
            );
            assert_eq!(
                (height, width),
                (want_h, want_w),
                "{} smart_resize",
                case.png
            );

            let got = resize_bicubic_u8(&image.pixels, image.height, image.width, height, width)
                .expect("resize");
            let want = read_fixture(case.resized);
            assert_bytes_equal(&got, &want, case.resized);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            println!(
                "{}: {} resized bytes, max|diff| {worst} and {} mismatches",
                case.resized,
                want.len(),
                byte_mismatches(&got, &want),
            );
            if (height, width) == (image.height, image.width) {
                // A no-op resize cannot see the resampler at all.
                println!(
                    "{}: {}x{} is already in range, so nothing is resampled",
                    case.png, height, width
                );
                continue;
            }
            let bilinear =
                resize_bilinear_u8(&image.pixels, image.height, image.width, height, width);
            let bilinear_worst = bilinear
                .iter()
                .zip(&want)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            println!(
                "{}: bilinear max|diff| {bilinear_worst} and {} mismatches, so the gate separates them",
                case.resized,
                byte_mismatches(&bilinear, &want),
            );
            assert!(
                bilinear_worst > 8,
                "the gate must separate bicubic from bilinear"
            );
        }
    }

    #[test]
    fn image_patch_vectors_match_reference_bit_for_bit() {
        let config = lfm3vl_config();
        for case in IMAGE_CASES {
            let got = process_images(&[read_fixture(case.png)], &config).expect("preprocess");
            let (pixels, grids) = got;
            let want = read_f32(&fixture(case.pixels));
            assert_bit_exact(&pixels, &want, case.pixels);
            let (want_h, want_w) = meta_dims(&read_meta(case.meta), "resized");
            assert_eq!(
                grids,
                vec![[1, want_h / config.patch_size, want_w / config.patch_size]],
                "{} grid",
                case.png
            );
            println!(
                "{}: {} floats, max|diff| {:e}, grid {:?}",
                case.pixels,
                want.len(),
                max_abs_diff_f64(&pixels, &want),
                grids[0]
            );
        }
    }

    #[test]
    fn video_frames_match_reference_bit_for_bit() {
        let config = lfm3vl_config();
        let frames: Vec<Vec<u8>> = (0..4)
            .map(|index| read_fixture(&format!("lfm3vl_video_frame{index}.png")))
            .collect();
        let (pixels, grid) = process_video_frames(&frames, &config).expect("preprocess video");
        let want = read_f32(&fixture("lfm3vl_video_pixels.f32"));
        assert_bit_exact(&pixels, &want, "lfm3vl_video_pixels.f32");

        let meta = read_meta("lfm3vl_video_meta.json");
        let want_grid = meta["grid"][0]
            .as_array()
            .expect("grid")
            .iter()
            .map(|value| value.as_u64().expect("dim") as usize)
            .collect::<Vec<_>>();
        assert_eq!(grid.to_vec(), want_grid, "lfm3vl_video_meta.json grid");
        let want_shape = meta_dims(&meta, "shape");
        assert_eq!(
            (want.len() / config.patch_dim(), config.patch_dim()),
            want_shape,
            "lfm3vl_video_meta.json shape"
        );
        println!(
            "lfm3vl_video_pixels.f32: {} floats, max|diff| {:e}, grid {grid:?}",
            want.len(),
            max_abs_diff_f64(&pixels, &want)
        );
    }

    #[test]
    fn a_raster_patch_order_is_what_the_gate_rejects() {
        // Reordering the fixture's rows rasterly is exactly what a patchifier that
        // ignored the merge blocks would have produced, so comparing that
        // permutation against the fixture shows the ordering is discriminating.
        let config = lfm3vl_config();
        let (pixels, grids) =
            process_images(&[read_fixture("lfm3vl_test_256.png")], &config).expect("preprocess");
        let want = read_f32(&fixture("lfm3vl_image_256_pixels.f32"));
        let patch_dim = config.patch_dim();
        let merge = config.merge_size;
        let gw = grids[0][2];
        let blocks_per_row = gw / merge;

        let mut raster = vec![0f32; pixels.len()];
        for y in 0..grids[0][1] {
            for x in 0..gw {
                let block = (y / merge) * blocks_per_row + x / merge;
                let in_block = (y % merge) * merge + x % merge;
                let ordered = (block * merge * merge + in_block) * patch_dim;
                let rasterly = (y * gw + x) * patch_dim;
                raster[rasterly..rasterly + patch_dim]
                    .copy_from_slice(&want[ordered..ordered + patch_dim]);
            }
        }
        let mismatched = raster
            .chunks_exact(patch_dim)
            .zip(want.chunks_exact(patch_dim))
            .filter(|(a, b)| a != b)
            .count();
        assert_bit_exact(&pixels, &want, "block-major order");
        assert!(mismatched > 0, "raster order must differ from the fixture");
        println!(
            "block-major max|diff| {:e} over {} rows; raster order differs in {mismatched} rows \
             (max|diff| {:e})",
            max_abs_diff_f64(&pixels, &want),
            want.len() / patch_dim,
            max_abs_diff_f64(&raster, &want)
        );
    }

    #[test]
    fn the_channel_count_comes_from_the_buffer() {
        // Nothing here assumes three channels: the plane count is derived.
        let pixels: Vec<u8> = (0..16u8).map(|v| v * 4).collect();
        let resized = resize_bicubic_u8(&pixels, 4, 4, 2, 2).expect("single channel");
        assert_eq!(resized.len(), 4, "one channel in, one channel out");
        assert!(resize_bicubic_u8(&pixels, 4, 4, 3, 3).is_ok());
        assert!(
            resize_bicubic_u8(&pixels, 3, 5, 2, 2).is_err(),
            "ragged buffer"
        );
    }

    #[test]
    fn a_config_without_covering_mean_or_std_is_refused() {
        // The reference defaulted a missing mean/std to 0.5; a generic crate
        // takes both from the config, so a short one is an error rather than a
        // silent model constant.
        let mut config = lfm3vl_config();
        config.image_std = vec![0.5];
        let error = process_images(&[read_fixture("lfm3vl_test_256.png")], &config)
            .expect_err("short image_std");
        assert!(error.contains("must cover"), "{error}");
        config.image_std = vec![0.5; 3];
        config.patch_size = 0;
        assert!(process_images(&[], &config).is_err(), "empty patch size");
        println!("short image_std: {error}");
    }

    #[test]
    fn the_pixel_bounds_drive_the_grid() {
        // max_pixels is a parameter, so the downscale branch is reachable
        // without a 16-megapixel image; the grid reports the result.
        let mut config = lfm3vl_config();
        config.patch_size = 1;
        config.merge_size = 1;
        config.temporal_patch = 1;
        let image = rgba_png(&vec![[120, 130, 140, 255]; 100 * 100], 100, 100);
        config.min_pixels = 1024;
        config.max_pixels = 1024;
        let (_, grids) = process_images(&[image], &config).expect("downscale to max_pixels");
        assert_eq!(grids, vec![[1, 32, 32]], "100x100 shrinks to 32x32");

        config.min_pixels = 1 << 20;
        config.max_pixels = 1 << 24;
        let wide = rgba_png(&[[0, 0, 0, 255]; 4], 4, 1);
        let (_, grids) = process_images(&[wide], &config).expect("upscale to min_pixels");
        assert_eq!(
            grids,
            vec![[1, 512, 2048]],
            "a 1x4 image scales to 512x2048"
        );
        println!("bounds 1024: grid {:?}", grids[0]);
    }

    #[test]
    fn smart_resize_rounds_scales_and_clamps_the_aspect_ratio() {
        let config = lfm3vl_config();
        let factor = config.patch_size * config.merge_size;
        let resize = |h, w| smart_resize(h, w, factor, config.min_pixels, config.max_pixels);
        assert_eq!(
            resize(256, 256),
            (256, 256),
            "in range and tiled: unchanged"
        );
        assert_eq!(resize(100, 70), (320, 224), "upscale to the shortest edge");
        assert_eq!(resize(70, 100), (224, 320), "the same image rotated");
        assert_eq!(
            resize(1000, 1000),
            (992, 992),
            "downscale to the longest edge"
        );
        // HF raises above 200:1; this returns the input untouched.
        assert_eq!(resize(10, 4000), (10, 4000), "aspect clamp, not an error");
        assert_eq!(resize(4000, 19), (4000, 19), "200:1 in the other direction");
    }

    /// Builds an RGBA PNG in memory, so the alpha branch has a fixture.
    fn rgba_png(pixels: &[[u8; 4]], width: usize, height: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, width as u32, height as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("png header");
            let flat: Vec<u8> = pixels.iter().flatten().copied().collect();
            writer.write_image_data(&flat).expect("png data");
        }
        bytes
    }

    #[test]
    fn alpha_composites_over_white() {
        // HF's convert_to_rgb pastes onto white; a transparent pixel is 255, not 0.
        // Expected RGB values for the four test pixels after compositing.
        let pixels = [
            [0, 0, 0, 0],
            [255, 0, 0, 255],
            [255, 0, 0, 128],
            [10, 200, 30, 1],
        ];
        let decoded = decode_image_rgb(&rgba_png(&pixels, 4, 1)).expect("decode");
        assert_eq!((decoded.height, decoded.width), (1, 4));
        let at = |x: usize| -> [u8; 3] {
            [
                decoded.pixels[x],
                decoded.pixels[4 + x],
                decoded.pixels[8 + x],
            ]
        };
        assert_eq!(at(0), [255, 255, 255], "transparent is white, not black");
        assert_eq!(at(1), [255, 0, 0], "opaque is the pixel itself");
        assert_eq!(at(2), [191, 127, 127], "half alpha blends toward white");
        assert_eq!(at(3), [254, 254, 254], "near-transparent is nearly white");
        // The same image over black would be dark, which is the trap.
        assert_ne!(at(0), [0, 0, 0]);
        println!(
            "alpha over white: {:?} {:?} {:?} {:?}",
            at(0),
            at(1),
            at(2),
            at(3)
        );
    }

    /// The most a JPEG decode may differ from the reference, per channel.
    ///
    /// Measured on `probe_16x16.jpg` against the reference fixture: max|diff|
    /// 3, with 429 of 768 channels differing at all. Two causes, neither of them
    /// avoidable through the approved `jpeg-decoder` crate: its integer IDCT
    /// rounds differently (a grayscale probe differs by at most 1), and its
    /// 4:2:0 chroma upsampling differs from fancy upsampling. On a deliberately
    /// high-frequency 7x5 probe the same two effects reach 29. Every other gate
    /// in this file runs on PNG, which is bit-exact.
    const JPEG_PIXEL_BOUND: u8 = 3;

    #[test]
    fn jpeg_decode_tracks_reference_within_the_decoder_gap() {
        let image = decode_image_rgb(&read_fixture("probe_16x16.jpg")).expect("decode jpeg");
        let meta = read_meta("probe_16x16_rgb.json");
        let (height, width) = (
            meta["height"].as_u64().expect("height") as usize,
            meta["width"].as_u64().expect("width") as usize,
        );
        assert_eq!((image.height, image.width), (height, width));
        let want: Vec<u8> = meta["chw"]
            .as_array()
            .expect("chw")
            .iter()
            .map(|value| value.as_u64().expect("byte") as u8)
            .collect();
        let worst = image
            .pixels
            .iter()
            .zip(&want)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= JPEG_PIXEL_BOUND,
            "JPEG max|diff| {worst} exceeds the measured bound {JPEG_PIXEL_BOUND}"
        );

        // A wrong channel order is what the bound has to separate.
        let plane = height * width;
        let mut swapped = image.pixels.clone();
        swapped.copy_within(0..plane, 2 * plane);
        swapped.copy_within(2 * plane..3 * plane, 0);
        let swapped_worst = swapped
            .iter()
            .zip(&want)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        println!(
            "probe_16x16.jpg: max|diff| {worst} against the bound {JPEG_PIXEL_BOUND}, \
             {} of {} channels differing; BGR order gives {swapped_worst}",
            image
                .pixels
                .iter()
                .zip(&want)
                .filter(|(a, b)| a != b)
                .count(),
            want.len(),
        );
        assert!(
            swapped_worst > 4 * JPEG_PIXEL_BOUND,
            "the bound must separate a swapped channel order"
        );
    }

    #[test]
    fn an_odd_frame_count_repeats_the_last_frame() {
        let config = lfm3vl_config();
        let frames: Vec<Vec<u8>> = (0..3)
            .map(|index| read_fixture(&format!("lfm3vl_video_frame{index}.png")))
            .collect();
        let mut padded = frames.clone();
        padded.push(frames[2].clone());
        let (odd, odd_grid) = process_video_frames(&frames, &config).expect("3 frames");
        let (even, even_grid) = process_video_frames(&padded, &config).expect("4 frames");
        assert_eq!(odd_grid, [2, 16, 16], "3 frames pad to 2 segments of 2");
        assert_eq!(even_grid, odd_grid);
        assert_bit_exact(&odd, &even, "odd frame count padding");
        println!("odd frame count: grid {odd_grid:?}, {} floats", odd.len());
    }

    #[test]
    fn frames_must_resize_to_one_shape() {
        let config = lfm3vl_config();
        let frames = vec![
            read_fixture("lfm3vl_video_frame0.png"),
            read_fixture("lfm3vl_test_100x70.png"),
        ];
        let error = process_video_frames(&frames, &config).expect_err("mixed frame sizes");
        assert!(
            error.contains("all frames must resize to one shape"),
            "{error}"
        );
        assert!(process_video_frames(&[], &config).is_err(), "no frames");
        println!("mixed frame sizes: {error}");
    }

    #[test]
    fn bilinear_pos_embed_48x48_is_exact_merge_block_major_lookup() {
        let side = 48;
        let merge = 2;
        let hidden_size = 4;
        let pos_table: Vec<f32> = (0..side * side * hidden_size)
            .map(|i| (i as f32) * 0.01 - 1.5)
            .collect();
        let grids = [[1, 48, 48]];
        let mut hidden = vec![0.0f32; 48 * 48 * hidden_size];
        apply_bilinear_pos_embed_2d(
            &mut hidden,
            &pos_table,
            hidden_size,
            &grids,
            side,
            merge,
            true,
        )
        .expect("exact 48x48 lookup");

        let mut want = vec![0.0f32; hidden.len()];
        let mut raster = vec![0.0f32; hidden.len()];
        let mut patch = 0usize;
        for block_row in 0..(48 / merge) {
            for block_col in 0..(48 / merge) {
                for in_row in 0..merge {
                    for in_col in 0..merge {
                        let r = block_row * merge + in_row;
                        let c = block_col * merge + in_col;
                        let src = (r * side + c) * hidden_size;
                        want[patch * hidden_size..(patch + 1) * hidden_size]
                            .copy_from_slice(&pos_table[src..src + hidden_size]);
                        patch += 1;
                    }
                }
            }
        }
        raster.copy_from_slice(&pos_table);

        let max_err = max_abs_diff_f64(&hidden, &want);
        assert_eq!(max_err, 0.0, "48x48 identity lookup must be exact");
        let raster_diff = max_abs_diff_f64(&hidden, &raster);
        assert!(
            raster_diff > 0.1,
            "merge-block-major diff vs raster {raster_diff:e} must exceed 0.1"
        );
    }

    #[test]
    fn bilinear_pos_embed_6x8_matches_analytic_and_discriminates_align_corners() {
        let side = 4;
        let merge = 2;
        let hidden_size = 3;
        let grids = [[1, 6, 8]];
        let pos_table: Vec<f32> = (0..side * side * hidden_size)
            .map(|i| {
                let p = i / hidden_size;
                let c = i % hidden_size;
                let r = p / side;
                let col = p % side;
                (r as f32) * 1.7 - (col as f32) * 0.9 + (c as f32) * 0.5 + ((r * col) as f32) * 0.3
            })
            .collect();

        let mut aligned = vec![0.25f32; 6 * 8 * hidden_size];
        let mut unaligned = aligned.clone();
        apply_bilinear_pos_embed_2d(
            &mut aligned,
            &pos_table,
            hidden_size,
            &grids,
            side,
            merge,
            true,
        )
        .expect("aligned 6x8");
        apply_bilinear_pos_embed_2d(
            &mut unaligned,
            &pos_table,
            hidden_size,
            &grids,
            side,
            merge,
            false,
        )
        .expect("unaligned 6x8");

        let mut want = vec![0.25f32; 6 * 8 * hidden_size];
        let mut patch = 0usize;
        for block_row in 0..(6 / merge) {
            for block_col in 0..(8 / merge) {
                for in_row in 0..merge {
                    let row = block_row * merge + in_row;
                    let sy = (row as f64) * 3.0 / 5.0;
                    let y0 = (sy.floor() as usize).min(side - 1);
                    let y1 = (y0 + 1).min(side - 1);
                    let fy = sy - y0 as f64;
                    for in_col in 0..merge {
                        let col = block_col * merge + in_col;
                        let sx = (col as f64) * 3.0 / 7.0;
                        let x0 = (sx.floor() as usize).min(side - 1);
                        let x1 = (x0 + 1).min(side - 1);
                        let fx = sx - x0 as f64;
                        for c in 0..hidden_size {
                            let at = |r: usize, k: usize| {
                                f64::from(pos_table[(r * side + k) * hidden_size + c])
                            };
                            let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
                            let bot = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
                            want[patch * hidden_size + c] += (top * (1.0 - fy) + bot * fy) as f32;
                        }
                        patch += 1;
                    }
                }
            }
        }

        let max_err = max_abs_diff_f64(&aligned, &want);
        assert!(
            max_err < 1e-6,
            "6x8 aligned bilinear err {max_err:e} exceeds 1e-6"
        );
        let align_diff = max_abs_diff_f64(&aligned, &unaligned);
        assert!(
            align_diff > 1e-2,
            "align_corners=true vs false diff {align_diff:e} must exceed 1e-2"
        );
    }

    #[test]
    fn bilinear_pos_embed_video_repeats_across_frames_and_checks_bounds() {
        let side = 4;
        let merge = 2;
        let hidden_size = 2;
        let pos_table: Vec<f32> = (0..side * side * hidden_size)
            .map(|i| (i as f32) * 0.1)
            .collect();
        let grids = [[2, 4, 4]];
        let mut hidden = vec![0.0f32; 2 * 4 * 4 * hidden_size];
        apply_bilinear_pos_embed_2d(
            &mut hidden,
            &pos_table,
            hidden_size,
            &grids,
            side,
            merge,
            true,
        )
        .expect("video pos embed");
        let frame_len = 4 * 4 * hidden_size;
        assert_bit_exact(
            &hidden[..frame_len],
            &hidden[frame_len..],
            "video frame repeat",
        );

        assert!(bilinear_pos_embed_taps(&[[1, 4, 4]], 0, 2, true).is_err());
        assert!(bilinear_pos_embed_taps(&[[1, 4, 4]], 4, 0, true).is_err());
        assert!(bilinear_pos_embed_taps(&[[1, 3, 4]], 4, 2, true).is_err());
        assert!(
            apply_bilinear_pos_embed_2d(&mut hidden, &pos_table, 0, &grids, side, merge, true)
                .is_err()
        );
        assert!(
            apply_bilinear_pos_embed_2d(
                &mut hidden,
                &pos_table[..4],
                hidden_size,
                &grids,
                side,
                merge,
                true
            )
            .is_err()
        );
        assert!(
            apply_bilinear_pos_embed_2d(
                &mut hidden[..4],
                &pos_table,
                hidden_size,
                &grids,
                side,
                merge,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn aspect_ratio_preserving_size_and_compute_resized_dims_cover_all_modes() {
        // Gemma 4 shape parameters: patch_size=16, max_patches=2520, pooling_kernel_size=3 -> side_mult=48.
        let (p, max_p, pool) = (16usize, 2520usize, 3usize);
        let side_mult = p * pool;
        let target_px = max_p * p * p;

        let sq = aspect_ratio_preserving_size(1024, 1024, p, max_p, pool).expect("square");
        assert_eq!(sq, (768, 768));
        assert_eq!(sq.0 % side_mult, 0);
        assert_eq!(sq.1 % side_mult, 0);
        assert!(sq.0 * sq.1 <= target_px);

        let land = aspect_ratio_preserving_size(800, 1600, p, max_p, pool).expect("landscape");
        assert_eq!(land, (528, 1104));
        assert!(land.0 * land.1 <= target_px);

        let port = aspect_ratio_preserving_size(1600, 800, p, max_p, pool).expect("portrait");
        assert_eq!(port, (1104, 528));

        let wide = aspect_ratio_preserving_size(10, 10_000, p, max_p, pool).expect("extreme wide");
        assert_eq!(wide, (48, 13_440));
        assert!(wide.0 * wide.1 <= target_px);

        let tall = aspect_ratio_preserving_size(10_000, 10, p, max_p, pool).expect("extreme tall");
        assert_eq!(tall, (13_440, 48));
        assert!(tall.0 * tall.1 <= target_px);

        assert!(aspect_ratio_preserving_size(0, 100, p, max_p, pool).is_err());
        assert!(aspect_ratio_preserving_size(100, 100, 0, max_p, pool).is_err());
        assert!(aspect_ratio_preserving_size(100, 100, p, 4, pool).is_err());

        let mut config = lfm3vl_config();
        config.patch_size = p;
        assert_eq!(
            compute_resized_dims(256, 256, ResizeMode::SmartResize, &config).expect("smart"),
            (256, 256)
        );
        assert_eq!(
            compute_resized_dims(
                100,
                70,
                ResizeMode::Fixed {
                    height: 896,
                    width: 896,
                },
                &config
            )
            .expect("fixed"),
            (896, 896)
        );
        assert!(
            compute_resized_dims(
                100,
                70,
                ResizeMode::Fixed {
                    height: 0,
                    width: 896,
                },
                &config
            )
            .is_err()
        );
        assert_eq!(
            compute_resized_dims(
                800,
                1600,
                ResizeMode::PatchBudget {
                    max_patches: max_p,
                    pooling_kernel_size: pool,
                },
                &config
            )
            .expect("budget"),
            land
        );
        assert!(compute_resized_dims(0, 100, ResizeMode::SmartResize, &config).is_err());
    }
}
