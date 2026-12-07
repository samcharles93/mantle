//! Depthwise causal short convolutions with a residual and scale.
//!
//! Both forms compute `(sum_lag tap(t, channel, lag) * x[t - lag]) + x[t]`,
//! divide by a kernel-dependent scale, and read tokens before the sequence
//! start as zero. They reproduce the reference's `Inkling2ShortConvolution`
//! and `Inkling2DynamicShortConvolution` (`modeling_inkling2.py:340-455`); the
//! arithmetic is generic to any depthwise causal convolution.

/// One position of a depthwise causal convolution with residual and scale.
///
/// `x` and `dst` are one token's `channels`; `state` is `(kernel - 1) *
/// channels`, oldest first, so `state[(kernel - 1 - lag) * channels + channel]`
/// is the sample `lag` steps back. `tap(channel, lag)` is the weight for lag 0
/// (the current token) through `kernel - 1`. The result is `(conv + x) / scale`.
fn short_conv_step(
    dst: &mut [f32],
    x: &[f32],
    state: &mut [f32],
    channels: usize,
    kernel: usize,
    scale: f32,
    tap: impl Fn(usize, usize) -> f32,
) -> Result<(), String> {
    let history = (kernel - 1)
        .checked_mul(channels)
        .ok_or_else(|| "ops: short conv state size overflows".to_string())?;
    if channels == 0
        || kernel == 0
        || x.len() < channels
        || dst.len() < channels
        || state.len() < history
    {
        return Err(format!(
            "ops: short conv step shape mismatch: x {}, dst {}, state {}, \
             channels {channels}, kernel {kernel}",
            x.len(),
            dst.len(),
            state.len()
        ));
    }
    for channel in 0..channels {
        let mut sum = 0.0f32;
        for lag in 0..kernel {
            let sample = if lag == 0 {
                x[channel]
            } else {
                state[(kernel - 1 - lag) * channels + channel]
            };
            sum += tap(channel, lag) * sample;
        }
        dst[channel] = (sum + x[channel]) / scale;
    }
    if kernel > 1 {
        state.copy_within(channels..history, 0);
        state[history - channels..history].copy_from_slice(&x[..channels]);
    }
    Ok(())
}

/// Shared causal window: one [`short_conv_step`] per position with the padded
/// sequence start. `tap(t, channel, lag)` may depend on the position, which is
/// what the dynamic form's per-token projection needs.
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
    let history = (kernel - 1)
        .checked_mul(channels)
        .ok_or_else(|| "ops: short conv state size overflows".to_string())?;
    let mut state = vec![0.0f32; history];
    for t in 0..seq {
        let range = t * channels..(t + 1) * channels;
        short_conv_step(
            &mut dst[range.clone()],
            &x[range],
            &mut state,
            channels,
            kernel,
            scale,
            |channel, lag| tap(t, channel, lag),
        )?;
    }
    Ok(())
}

/// Number of `f32` elements required for the per-step state buffer of a
/// short convolution with `kernel` taps over `channels`.
pub fn short_conv_state_len(kernel: usize, channels: usize) -> usize {
    kernel.saturating_sub(1) * channels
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

/// One position of the static form, with state carried between calls.
///
/// The state layout is `(kernel - 1) * channels`, oldest first. The stored
/// weight keeps PyTorch's convolution orientation, as in [`short_conv_static`].
pub fn short_conv_static_step(
    dst: &mut [f32],
    x: &[f32],
    weight: &[f32],
    state: &mut [f32],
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
    short_conv_step(dst, x, state, channels, kernel, scale, |channel, lag| {
        weight[channel * kernel + (kernel - 1 - lag)]
    })
}

/// Number of `f32` elements in the state of a causal depthwise convolution
/// with `kernel` taps spaced `dilation` tokens apart over `channels`.
pub fn causal_conv_state_len(kernel: usize, dilation: usize, channels: usize) -> usize {
    kernel.saturating_sub(1) * dilation * channels
}

/// One position of a causal depthwise convolution with dilated taps:
/// `dst[c] = sum_j weight[c, j] * x[t - (kernel - 1 - j) * dilation][c]`.
///
/// `weight` is `[channels, kernel]` in PyTorch's convolution orientation (the
/// last tap weights the current token), as `nn.Conv1d(groups=channels,
/// dilation=d, padding=(kernel - 1) * d)` truncated to the causal outputs. No
/// residual, scale or activation is applied. `state` holds the previous
/// `(kernel - 1) * dilation` inputs, oldest first, and starts at zero.
pub fn causal_conv_step(
    dst: &mut [f32],
    x: &[f32],
    weight: &[f32],
    state: &mut [f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
) -> Result<(), String> {
    let history = kernel
        .checked_sub(1)
        .and_then(|taps| taps.checked_mul(dilation))
        .ok_or_else(|| "ops: causal conv needs at least one tap".to_string())?;
    let state_len = history
        .checked_mul(channels)
        .ok_or_else(|| "ops: causal conv state size overflows".to_string())?;
    if channels == 0
        || dilation == 0
        || weight.len() != channels * kernel
        || x.len() < channels
        || dst.len() < channels
        || state.len() != state_len
    {
        return Err(format!(
            "ops: causal conv step shape mismatch: weight {}, x {}, dst {}, state {}, \
             channels {channels}, kernel {kernel}, dilation {dilation}",
            weight.len(),
            x.len(),
            dst.len(),
            state.len()
        ));
    }
    for channel in 0..channels {
        let taps = &weight[channel * kernel..(channel + 1) * kernel];
        let mut sum = 0.0f32;
        for (j, &tap) in taps.iter().enumerate() {
            let back = (kernel - 1 - j) * dilation;
            let sample = if back == 0 {
                x[channel]
            } else {
                state[(history - back) * channels + channel]
            };
            sum += tap * sample;
        }
        dst[channel] = sum;
    }
    if history > 0 {
        state.copy_within(channels.., 0);
        state[state_len - channels..].copy_from_slice(&x[..channels]);
    }
    Ok(())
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

/// Geometry of one dynamic step: the per-token projection supplies `heads *
/// kernel` taps for the current position.
#[derive(Clone, Copy, Debug)]
pub struct DynamicConvStepGeometry {
    pub heads: usize,
    pub head_dim: usize,
    pub kernel: usize,
}

/// One position of the dynamic form, with state carried between calls.
///
/// `static_weight` is `[kernel, channels]` in backward-distance order, as in
/// [`short_conv_dynamic`]. `dynamic` is the current position's `heads * kernel`
/// projection row. The state layout is `(kernel - 1) * channels`, oldest first.
pub fn short_conv_dynamic_step(
    dst: &mut [f32],
    x: &[f32],
    static_weight: &[f32],
    dynamic: &[f32],
    state: &mut [f32],
    geometry: DynamicConvStepGeometry,
) -> Result<(), String> {
    let DynamicConvStepGeometry {
        heads,
        head_dim,
        kernel,
    } = geometry;
    let channels = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: dynamic short conv channel count overflows".to_string())?;
    if static_weight.len() != kernel * channels || dynamic.len() != heads * kernel {
        return Err(format!(
            "ops: dynamic short conv step shape mismatch: static {}, dynamic {} \
             for {heads} heads and kernel {kernel}",
            static_weight.len(),
            dynamic.len()
        ));
    }
    let scale = ((2 * kernel + 1) as f32).sqrt();
    short_conv_step(dst, x, state, channels, kernel, scale, |channel, lag| {
        let head = channel / head_dim;
        static_weight[lag * channels + channel] + dynamic[head * kernel + lag]
    })
}

/// Geometry of a 3x3 convolution over one `(height, width)` plane with
/// `in_channels` channels. `stride` must be non-zero.
#[derive(Clone, Copy, Debug)]
pub struct Conv2dGeometry {
    pub in_channels: usize,
    pub height: usize,
    pub width: usize,
    pub out_channels: usize,
    /// `groups == in_channels` is depthwise, `groups == 1` is dense. Both must
    /// divide the channel counts, as in PyTorch.
    pub groups: usize,
    /// Input pixels between output pixels; 1 keeps the plane's size.
    pub stride: usize,
}

impl Conv2dGeometry {
    /// `ceil(height / stride)`: pad 1 on each side with a 3-tap window.
    pub fn out_height(&self) -> usize {
        self.height.div_ceil(self.stride)
    }

    /// `ceil(width / stride)`.
    pub fn out_width(&self) -> usize {
        self.width.div_ceil(self.stride)
    }
}

/// 3x3 2D convolution with zero padding 1 over a channel-major plane.
///
/// `x` is `[in_channels][height][width]` with width fastest and `dst` is
/// `[out_channels][out_height][out_width]` in the same layout. `weight` is
/// `[out_channels][in_channels / groups][3][3]` as PyTorch stores it, `bias` is
/// `[out_channels]` or empty for none. Output pixel `(oy, ox)` reads input pixel
/// `(stride*oy - 1 + ky, stride*ox - 1 + kx)`, so at stride 2 the odd rows and
/// columns land on the padding.
pub fn conv2d_3x3(
    dst: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    geometry: Conv2dGeometry,
) -> Result<(), String> {
    let Conv2dGeometry {
        in_channels,
        height,
        width,
        out_channels,
        groups,
        stride,
    } = geometry;
    if in_channels == 0
        || height == 0
        || width == 0
        || out_channels == 0
        || groups == 0
        || stride == 0
        || !in_channels.is_multiple_of(groups)
        || !out_channels.is_multiple_of(groups)
    {
        return Err(format!(
            "ops: 3x3 conv needs positive, group-divisible channels and a \
             positive stride: in {in_channels}, out {out_channels}, groups \
             {groups}, stride {stride}"
        ));
    }
    let out_height = geometry.out_height();
    let out_width = geometry.out_width();
    let per_group = in_channels / groups;
    if x.len() != in_channels * height * width
        || dst.len() != out_channels * out_height * out_width
        || weight.len() != out_channels * per_group * 9
        || (!bias.is_empty() && bias.len() != out_channels)
    {
        return Err(format!(
            "ops: 3x3 conv shape mismatch: x {}, dst {}, weight {}, \
             bias {} for {:?}",
            x.len(),
            dst.len(),
            weight.len(),
            bias.len(),
            geometry
        ));
    }

    let out_group = out_channels / groups;
    for co in 0..out_channels {
        let channel_in = (co / out_group) * per_group;
        let weight_base = co * per_group * 9;
        let base = co * out_height * out_width;
        for oy in 0..out_height {
            for ox in 0..out_width {
                let mut acc = if bias.is_empty() { 0.0 } else { bias[co] };
                for ci in 0..per_group {
                    let c = channel_in + ci;
                    let taps = weight_base + ci * 9;
                    for ky in 0..3 {
                        let iy = stride * oy + ky;
                        if iy == 0 || iy > height {
                            continue;
                        }
                        let iy = iy - 1;
                        for kx in 0..3 {
                            let ix = stride * ox + kx;
                            if ix == 0 || ix > width {
                                continue;
                            }
                            acc +=
                                weight[taps + ky * 3 + kx] * x[(c * height + iy) * width + ix - 1];
                        }
                    }
                }
                dst[base + oy * out_width + ox] = acc;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The convolution written out from its definition over a whole sequence.
    fn dilated_reference(
        x: &[f32],
        weight: &[f32],
        seq: usize,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; seq * channels];
        for t in 0..seq {
            for c in 0..channels {
                let mut sum = 0.0f32;
                for j in 0..kernel {
                    let back = (kernel - 1 - j) * dilation;
                    if back <= t {
                        sum += weight[c * kernel + j] * x[(t - back) * channels + c];
                    }
                }
                out[t * channels + c] = sum;
            }
        }
        out
    }

    #[test]
    fn causal_conv_step_matches_the_dilated_definition() {
        let (seq, channels, kernel, dilation) = (13, 3, 4, 3);
        let x: Vec<f32> = (0..seq * channels)
            .map(|i| ((i * 7 % 11) as f32) - 5.0)
            .collect();
        let weight: Vec<f32> = (0..channels * kernel)
            .map(|i| 0.1 * i as f32 - 0.4)
            .collect();
        let want = dilated_reference(&x, &weight, seq, channels, kernel, dilation);
        let mut state = vec![0.0f32; causal_conv_state_len(kernel, dilation, channels)];
        let mut got = vec![0.0f32; seq * channels];
        for t in 0..seq {
            let range = t * channels..(t + 1) * channels;
            causal_conv_step(
                &mut got[range.clone()],
                &x[range],
                &weight,
                &mut state,
                channels,
                kernel,
                dilation,
            )
            .expect("step");
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-5, "{i}: {g} vs {w}");
        }
        // Dilation 1 reads adjacent tokens instead, so it must not match.
        let undilated = dilated_reference(&x, &weight, seq, channels, kernel, 1);
        let gap = got
            .iter()
            .zip(&undilated)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gap > 0.1, "dilation has to matter here, gap {gap}");
    }

    #[test]
    fn causal_conv_step_refuses_a_wrong_state() {
        let mut state = vec![0.0f32; 5];
        let mut dst = [0.0f32; 2];
        assert!(causal_conv_step(&mut dst, &[1.0, 2.0], &[0.0; 8], &mut state, 2, 4, 3).is_err());
    }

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

    #[test]
    fn step_forms_match_the_sequence_forms() {
        // Static: two channels, kernel 3, four positions.
        let channels = 2usize;
        let kernel = 3usize;
        let seq = 4usize;
        let x: Vec<f32> = (0..seq * channels)
            .map(|index| index as f32 * 0.5 - 1.0)
            .collect();
        let weight: Vec<f32> = (0..channels * kernel)
            .map(|index| 0.25 + index as f32 * 0.1)
            .collect();
        let mut sequence = vec![0.0f32; x.len()];
        short_conv_static(&mut sequence, &x, &weight, seq, channels, kernel).expect("static");
        let mut stepped = vec![0.0f32; x.len()];
        let mut state = vec![0.0f32; (kernel - 1) * channels];
        for t in 0..seq {
            short_conv_static_step(
                &mut stepped[t * channels..(t + 1) * channels],
                &x[t * channels..(t + 1) * channels],
                &weight,
                &mut state,
                channels,
                kernel,
            )
            .expect("static step");
        }
        assert_eq!(sequence, stepped, "static step and sequence differ");

        // Dynamic: two heads of width 2, kernel 2, three positions.
        let heads = 2usize;
        let head_dim = 2usize;
        let channels = heads * head_dim;
        let kernel = 2usize;
        let seq = 3usize;
        let x: Vec<f32> = (0..seq * channels)
            .map(|index| index as f32 * 0.2 + 0.3)
            .collect();
        let static_weight: Vec<f32> = (0..kernel * channels)
            .map(|index| 0.1 * index as f32)
            .collect();
        let dynamic: Vec<f32> = (0..seq * heads * kernel)
            .map(|index| (index as f32).sin())
            .collect();
        let mut sequence = vec![0.0f32; x.len()];
        short_conv_dynamic(
            &mut sequence,
            &x,
            &static_weight,
            &dynamic,
            DynamicConvGeometry {
                seq,
                heads,
                head_dim,
                kernel,
            },
        )
        .expect("dynamic");
        let mut stepped = vec![0.0f32; x.len()];
        let mut state = vec![0.0f32; (kernel - 1) * channels];
        for t in 0..seq {
            let row = &dynamic[t * heads * kernel..(t + 1) * heads * kernel];
            short_conv_dynamic_step(
                &mut stepped[t * channels..(t + 1) * channels],
                &x[t * channels..(t + 1) * channels],
                &static_weight,
                row,
                &mut state,
                DynamicConvStepGeometry {
                    heads,
                    head_dim,
                    kernel,
                },
            )
            .expect("dynamic step");
        }
        assert_eq!(sequence, stepped, "dynamic step and sequence differ");
    }

    #[test]
    fn conv_state_drops_the_oldest_sample() {
        // Kernel 2, one channel: after one step the state holds that token.
        let mut state = [0.0f32; 1];
        let mut out = [0.0f32; 1];
        short_conv_static_step(&mut out, &[2.0], &[1.0, 1.0], &mut state, 1, 2).expect("step one");
        assert_eq!(state, [2.0]);
        // The next step reads it as lag 1: (1.0 * 3.0 + 1.0 * 2.0 + 3.0) / sqrt(3).
        short_conv_static_step(&mut out, &[3.0], &[1.0, 1.0], &mut state, 1, 2).expect("step two");
        assert!((out[0] - 8.0 / 3.0f32.sqrt()).abs() < 1e-6, "{out:?}");
        assert_eq!(state, [3.0]);
    }

    #[test]
    fn conv2d_3x3_pads_by_one_and_steps_by_stride() {
        // Centre tap only, 3x3 input at stride 2: output (oy, ox) reads input
        // (2*oy, 2*ox), so the four output pixels are the input's corners.
        let geometry = Conv2dGeometry {
            in_channels: 1,
            height: 3,
            width: 3,
            out_channels: 1,
            groups: 1,
            stride: 2,
        };
        let mut dst = [0.0f32; 4];
        let x: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        conv2d_3x3(
            &mut dst,
            &x,
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            &[],
            geometry,
        )
        .expect("centre tap");
        assert_eq!(dst, [1.0, 3.0, 7.0, 9.0]);

        // Stride 2 pad 1: a 1x5 input has 3 output columns, the first and last
        // half on padding.
        let geometry = Conv2dGeometry {
            in_channels: 1,
            height: 1,
            width: 5,
            out_channels: 1,
            groups: 1,
            stride: 2,
        };
        assert_eq!((geometry.out_height(), geometry.out_width()), (1, 3));
        let mut dst = [0.0f32; 3];
        let row = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        conv2d_3x3(
            &mut dst,
            &row,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[0.5],
            geometry,
        )
        .expect("row");
        // Only the ky=1 row survives a 1-row input, so the taps are 4, 5, 6 for
        // kx = 0, 1, 2. The first output pixel reads padding through kx = 0 and
        // the last reads past the input through kx = 2.
        let want = [
            0.5 + 5.0 * 1.0 + 6.0 * 2.0,
            0.5 + 4.0 * 2.0 + 5.0 * 3.0 + 6.0 * 4.0,
            0.5 + 4.0 * 4.0 + 5.0 * 5.0,
        ];
        for (got, want) in dst.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{dst:?}");
        }

        // Stride 1 pad 1 keeps the plane's size and still zero-pads the border:
        // the same 3x3 input and a full 1..9 tap set, dense.
        let geometry = Conv2dGeometry {
            in_channels: 1,
            height: 3,
            width: 3,
            out_channels: 1,
            groups: 1,
            stride: 1,
        };
        assert_eq!((geometry.out_height(), geometry.out_width()), (3, 3));
        let mut dst = [0.0f32; 9];
        conv2d_3x3(
            &mut dst,
            &x,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[],
            geometry,
        )
        .expect("stride 1");
        // The top-left output sees input rows 0..2 x columns 0..1, which are
        // taps 5, 6, 8 and 9.
        assert!((dst[0] - 94.0).abs() < 1e-6, "{dst:?}");
        // The centre sees the whole plane against the whole tap set.
        assert!((dst[4] - 285.0).abs() < 1e-6, "{dst:?}");
        assert!((dst[8] - 94.0).abs() < 1e-6, "{dst:?}");

        // Depthwise: two channels, two groups; channel 1's tap reads channel 1.
        let geometry = Conv2dGeometry {
            in_channels: 2,
            height: 1,
            width: 1,
            out_channels: 2,
            groups: 2,
            stride: 2,
        };
        let mut dst = [0.0f32; 2];
        let mut weight = vec![0.0f32; 2 * 9];
        weight[4] = 3.0; // channel 0 centre tap
        weight[9 + 4] = 4.0; // channel 1 centre tap
        conv2d_3x3(&mut dst, &[1.0, 2.0], &weight, &[], geometry).expect("depthwise");
        assert_eq!(dst, [3.0, 8.0]);

        // Ragged inputs are refused rather than read past the end, and a zero
        // stride is refused rather than dividing by it.
        assert!(
            conv2d_3x3(&mut dst, &[1.0], &weight, &[], geometry).is_err(),
            "short input"
        );
        assert!(
            conv2d_3x3(&mut dst, &[1.0, 2.0], &weight, &[1.0], geometry).is_err(),
            "short bias"
        );
        assert!(
            conv2d_3x3(
                &mut dst,
                &[1.0, 2.0],
                &weight,
                &[],
                Conv2dGeometry {
                    stride: 0,
                    ..geometry
                }
            )
            .is_err(),
            "zero stride"
        );
    }
}
