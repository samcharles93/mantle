//! Small numeric helpers shared by the forward stages.

use super::{ForwardConfig, Scratch};

use mantle_ops::activations::fast_softcap;
use mantle_ops::elementwise::add;
use mantle_ops::norm::rms_norm;

pub(crate) fn scale_embeddings(slice: &mut [f32], config: &ForwardConfig, mu_p_scale: f32) {
    let scale = config.embedding_multiplier;
    if scale != 0.0 && scale != 1.0 {
        for v in slice.iter_mut() {
            *v *= scale;
        }
    }
    if mu_p_scale != 1.0 {
        for v in slice.iter_mut() {
            *v *= mu_p_scale;
        }
    }
}

pub(crate) fn finish_logits(config: &ForwardConfig, logits: &mut [f32]) {
    let scale = config.lm_head_multiplier;
    if scale != 0.0 && scale != 1.0 {
        for v in logits.iter_mut() {
            *v *= scale;
        }
    }
    let softcap = config.final_logit_softcap;
    if softcap > 0.0 {
        for v in logits.iter_mut() {
            *v = fast_softcap(*v, softcap);
        }
    }
}

/// Round `f32` to BF16 using round-to-nearest-even on the high 16 bits.
pub(crate) fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    f32::from_bits(bits.wrapping_add(bias) & 0xFFFF_0000)
}

pub(crate) fn round_bf16_in_place(values: &mut [f32]) {
    for value in values.iter_mut() {
        *value = round_bf16(*value);
    }
}

pub(crate) fn residual_scale(config: &ForwardConfig) -> f32 {
    if config.residual_scale == 0.0 {
        1.0
    } else {
        config.residual_scale
    }
}

#[derive(Clone, Copy)]
pub(super) enum ResidualTarget {
    Attn,
    Ffn,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_post_residual(
    scratch: &mut Scratch,
    target: ResidualTarget,
    post_norm: Option<&[f32]>,
    hidden: usize,
    eps: f32,
    scale: f32,
    round_bf16: bool,
    mut trace_out: impl FnMut(&[f32]),
) {
    match (target, post_norm) {
        (ResidualTarget::Attn, Some(weight)) => {
            rms_norm(
                &mut scratch.norm2[..hidden],
                &scratch.attn_proj[..hidden],
                weight,
                eps,
            );
            trace_out(&scratch.norm2[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm2, hidden, scale);
        }
        (ResidualTarget::Attn, None) => {
            trace_out(&scratch.attn_proj[..hidden]);
            add_residual(&mut scratch.x, &scratch.attn_proj, hidden, scale);
        }
        (ResidualTarget::Ffn, Some(weight)) => {
            rms_norm(
                &mut scratch.norm[..hidden],
                &scratch.norm2[..hidden],
                weight,
                eps,
            );
            if round_bf16 {
                round_bf16_in_place(&mut scratch.norm[..hidden]);
            }
            trace_out(&scratch.norm[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm, hidden, scale);
        }
        (ResidualTarget::Ffn, None) => {
            trace_out(&scratch.norm2[..hidden]);
            add_residual(&mut scratch.x, &scratch.norm2, hidden, scale);
        }
    }
    if round_bf16 {
        round_bf16_in_place(&mut scratch.x[..hidden]);
    }
}

/// `x / (1 + exp(-x))` in f64.
pub(super) fn exact_silu_f64(x: f32) -> f32 {
    x / (1.0 + (-(x as f64)).exp()) as f32
}

/// GELU tanh approximation with f32 inner term and f64 `tanh`.
pub(super) fn exact_gelu_tanh_f64(x: f32) -> f32 {
    #[allow(clippy::excessive_precision)]
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_802_865_4;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715_f32 * x * x * x);
    0.5 * x * (1.0 + (inner as f64).tanh() as f32)
}

/// Scale the branch output first when requested, then add to `dst`.
pub(crate) fn add_residual(dst: &mut [f32], src: &[f32], hidden: usize, scale: f32) {
    if scale == 1.0 {
        add(&mut dst[..hidden], &src[..hidden]);
        return;
    }
    for i in 0..hidden {
        dst[i] += src[i] * scale;
    }
}
