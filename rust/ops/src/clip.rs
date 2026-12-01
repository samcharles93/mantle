//! Per-head L2 clipping for attention projections.
//!
//! `l2_clip_headwise` scales each contiguous `head_dim` vector down to
//! `threshold` when its L2 norm exceeds it; shorter vectors are unchanged.
//! `scaled_l2_clip_headwise` applies a learned per-element scale first. Both
//! reproduce the reference's `Inkling2L2Clip` and `Inkling2ScaledL2Clip`
//! (`modeling_inkling2.py:134-160`); the arithmetic is generic to any attention
//! stack that clips q, k or relative states before the scores.

/// Per-head L2 clip: `x * min(threshold / (|x| + 1e-6), 1)`.
///
/// Each contiguous `head_dim` chunk is one head's vector. The 1e-6 is the
/// reference's own stabiliser inside the clip, unrelated to a norm epsilon.
pub fn l2_clip_headwise(
    dst: &mut [f32],
    src: &[f32],
    head_dim: usize,
    threshold: f32,
) -> Result<(), String> {
    if head_dim == 0 || src.len() != dst.len() || !src.len().is_multiple_of(head_dim) {
        return Err(format!(
            "ops: l2 clip shape mismatch: {} values into {}, head dim {head_dim}",
            src.len(),
            dst.len()
        ));
    }
    dst.copy_from_slice(src);
    l2_clip_in_place(dst, head_dim, threshold);
    Ok(())
}

fn l2_clip_in_place(values: &mut [f32], head_dim: usize, threshold: f32) {
    for row in values.chunks_exact_mut(head_dim) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let factor = (threshold / (norm + 1e-6)).min(1.0);
        for value in row {
            *value *= factor;
        }
    }
}

/// [`l2_clip_headwise`] after a learned per-element scale.
///
/// `scale` has the same element layout as `src` (`heads * head_dim` values).
pub fn scaled_l2_clip_headwise(
    dst: &mut [f32],
    src: &[f32],
    scale: &[f32],
    head_dim: usize,
    threshold: f32,
) -> Result<(), String> {
    if scale.len() != src.len() || dst.len() != src.len() {
        return Err(format!(
            "ops: scaled l2 clip has {} scale values and {} outputs for {} inputs",
            scale.len(),
            dst.len(),
            src.len()
        ));
    }
    for ((out, value), scale) in dst.iter_mut().zip(src).zip(scale) {
        *out = value * scale;
    }
    if head_dim == 0 || !dst.len().is_multiple_of(head_dim) {
        return Err(format!(
            "ops: l2 clip head dim {head_dim} does not divide {}",
            dst.len()
        ));
    }
    l2_clip_in_place(dst, head_dim, threshold);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_clip_only_shrinks_rows_above_the_threshold() {
        let src = [3.0f32, 4.0, 0.3, 0.4];
        let mut out = [0.0f32; 4];
        l2_clip_headwise(&mut out, &src, 2, 10.0).expect("clip");
        assert_eq!(out, src, "a row below the threshold is unchanged");

        l2_clip_headwise(&mut out, &src, 2, 1.0).expect("clip");
        assert!((out[0] - 0.6).abs() < 1e-6 && (out[1] - 0.8).abs() < 1e-6);
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "the clamped row is the threshold"
        );
        assert_eq!(&out[2..], &src[2..], "the short row stays put");
    }

    #[test]
    fn scaled_l2_clip_applies_the_scale_before_the_clip() {
        let src = [3.0f32, 4.0];
        let scale = [2.0f32, 2.0];
        let mut out = [0.0f32; 2];
        scaled_l2_clip_headwise(&mut out, &src, &scale, 2, 5.0).expect("clip");
        // Scaled to (6, 8), norm 10, factor 0.5.
        assert!((out[0] - 3.0).abs() < 1e-6 && (out[1] - 4.0).abs() < 1e-6);
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!(
            (norm - 5.0).abs() < 1e-6,
            "the scaled clamp hits the threshold"
        );
        assert!(scaled_l2_clip_headwise(&mut out, &src, &[1.0], 2, 5.0).is_err());
        assert!(l2_clip_headwise(&mut out, &src, 3, 5.0).is_err());
    }
}
