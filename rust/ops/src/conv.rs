//! Depthwise causal short convolutions with a residual and scale.
//!
//! Both forms compute `(sum_lag tap(t, channel, lag) * x[t - lag]) + x[t]`,
//! divide by a kernel-dependent scale, and read tokens before the sequence
//! start as zero. They reproduce the reference's `Inkling2ShortConvolution`
//! and `Inkling2DynamicShortConvolution` (`modeling_inkling2.py:340-455`); the
//! arithmetic is generic to any depthwise causal convolution.

/// Shared causal window for both forms.
///
/// `tap(t, channel, lag)` weights the token `lag` steps back. The result is
/// `(conv + x) / scale`.
fn short_conv_window(
    dst: &mut [f32],
    x: &[f32],
    seq: usize,
    channels: usize,
    kernel: usize,
    scale: f32,
    tap: impl Fn(usize, usize, usize) -> f32,
) -> Result<(), String> {
    if seq == 0 || channels == 0 || kernel == 0 || x.len() != seq * channels || dst.len() != x.len()
    {
        return Err(format!(
            "ops: short conv shape mismatch: {} values into {}, seq {seq}, \
             channels {channels}, kernel {kernel}",
            x.len(),
            dst.len()
        ));
    }
    for t in 0..seq {
        let taps = kernel.min(t + 1);
        for channel in 0..channels {
            let mut sum = 0.0f32;
            for lag in 0..taps {
                sum += tap(t, channel, lag) * x[(t - lag) * channels + channel];
            }
            let residual = x[t * channels + channel];
            dst[t * channels + channel] = (sum + residual) / scale;
        }
    }
    Ok(())
}

/// Static depthwise short convolution, `(conv + x) / sqrt(kernel + 1)`.
///
/// `weight` is a `[channels, kernel]` depthwise kernel flattened, in PyTorch's
/// convolution orientation: `weight[c, j]` multiplies the token
/// `kernel - 1 - j` steps back, so the stored tap order is reversed against
/// backward distance. The dynamic form's `static_weight` is the other way
/// round; the two must not be interchanged.
pub fn short_conv_static(
    dst: &mut [f32],
    x: &[f32],
    weight: &[f32],
    seq: usize,
    channels: usize,
    kernel: usize,
) -> Result<(), String> {
    if weight.len() != channels * kernel {
        return Err(format!(
            "ops: static short conv has {} weights for {channels} channels \
             and kernel {kernel}",
            weight.len()
        ));
    }
    let scale = ((kernel + 1) as f32).sqrt();
    short_conv_window(dst, x, seq, channels, kernel, scale, |_, channel, lag| {
        weight[channel * kernel + (kernel - 1 - lag)]
    })
}

/// Shape of one dynamic short convolution.
#[derive(Clone, Copy, Debug)]
pub struct DynamicConvGeometry {
    pub seq: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub kernel: usize,
}

/// Dynamic depthwise short convolution, `(conv + x) / sqrt(2*kernel + 1)`.
///
/// `static_weight` is `[kernel, channels]` with tap index equal to backward
/// distance (`static_weight[0]` weights the current token), unlike the static
/// form's stored convolution orientation. `dynamic` is `[seq, heads * kernel]`,
/// the per-token projection, and its taps are shared by every channel of a
/// head.
pub fn short_conv_dynamic(
    dst: &mut [f32],
    x: &[f32],
    static_weight: &[f32],
    dynamic: &[f32],
    geometry: DynamicConvGeometry,
) -> Result<(), String> {
    let DynamicConvGeometry {
        seq,
        heads,
        head_dim,
        kernel,
    } = geometry;
    let channels = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: dynamic short conv channel count overflows".to_string())?;
    if static_weight.len() != kernel * channels
        || dynamic.len() != seq * heads * kernel
        || x.len() != seq * channels
        || dst.len() != x.len()
    {
        return Err(format!(
            "ops: dynamic short conv shape mismatch: x {}, static {}, \
             dynamic {}, outputs {}",
            x.len(),
            static_weight.len(),
            dynamic.len(),
            dst.len()
        ));
    }
    let scale = ((2 * kernel + 1) as f32).sqrt();
    short_conv_window(dst, x, seq, channels, kernel, scale, |t, channel, lag| {
        let head = channel / head_dim;
        static_weight[lag * channels + channel] + dynamic[(t * heads + head) * kernel + lag]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_short_conv_reverses_the_stored_kernel_and_pads_the_start() {
        // Stored weight [2.0, 3.0]: tap j=0 multiplies the token one step back
        // (3.0), tap j=1 the current token (2.0).
        let x = [1.0f32, 2.0, 3.0];
        let weight = [2.0f32, 3.0];
        let mut out = [0.0f32; 3];
        short_conv_static(&mut out, &x, &weight, 3, 1, 2).expect("static conv");
        let scale = 3.0f32.sqrt();
        let want = [4.0 / scale, 10.0 / scale, 16.0 / scale];
        for (got, want) in out.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{out:?}");
        }
    }

    #[test]
    fn dynamic_short_conv_adds_lag_ordered_static_and_per_token_taps() {
        // static_weight is [kernel, channels] in backward-distance order, the
        // opposite of the static form. The tiny fixture's static_weight is
        // zero, so this crafted case is what pins the orientation.
        let static_weight = [1.0f32, 2.0, 3.0, 4.0];
        let dynamic = [10.0f32, 20.0, 30.0, 40.0];
        let x = [1.0f32, 0.0, 0.0, 1.0];
        let mut out = [0.0f32; 4];
        let geometry = DynamicConvGeometry {
            seq: 2,
            heads: 1,
            head_dim: 2,
            kernel: 2,
        };
        short_conv_dynamic(&mut out, &x, &static_weight, &dynamic, geometry).expect("dynamic conv");
        let scale = 5.0f32.sqrt();
        let want = [12.0 / scale, 0.0, 43.0 / scale, 33.0 / scale];
        for (got, want) in out.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{out:?}");
        }
        assert!(short_conv_dynamic(&mut out, &x, &static_weight, &dynamic[..2], geometry).is_err());
        assert!(short_conv_static(&mut out, &x, &[1.0], 3, 1, 2).is_err());
    }
}
