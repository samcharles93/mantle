//! Compressed Convolutional Attention (CCA) and affine residual mixing ops.
//!
//! These are the architecture-agnostic building blocks shared by CCA attention
//! projections (`ZayaCCAProjection`), L2 QK normalization with per-KV-head
//! temperatures, and per-sublayer affine residual scaling.

use crate::reduce::dot;

/// `dst[i] = (src[i] + bias[i]) * scale[i]`.
///
/// # Panics
///
/// Panics if any input slice is shorter than `dst`.
pub fn affine_scale_bias(dst: &mut [f32], src: &[f32], scale: &[f32], bias: &[f32]) {
    let n = dst.len();
    assert!(src.len() >= n, "src shorter than dst");
    assert!(scale.len() >= n, "scale shorter than dst");
    assert!(bias.len() >= n, "bias shorter than dst");
    for i in 0..n {
        dst[i] = (src[i] + bias[i]) * scale[i];
    }
}

/// `dst[i] = (hidden[i] + h_bias[i]) * h_scale[i] + (residual[i] + r_bias[i]) * r_scale[i]`.
///
/// # Panics
///
/// Panics if any input slice is shorter than `dst`.
#[allow(clippy::too_many_arguments)]
pub fn affine_residual_mix(
    dst: &mut [f32],
    hidden: &[f32],
    h_scale: &[f32],
    h_bias: &[f32],
    residual: &[f32],
    r_scale: &[f32],
    r_bias: &[f32],
) {
    let n = dst.len();
    assert!(hidden.len() >= n, "hidden shorter than dst");
    assert!(h_scale.len() >= n, "h_scale shorter than dst");
    assert!(h_bias.len() >= n, "h_bias shorter than dst");
    assert!(residual.len() >= n, "residual shorter than dst");
    assert!(r_scale.len() >= n, "r_scale shorter than dst");
    assert!(r_bias.len() >= n, "r_bias shorter than dst");
    for i in 0..n {
        dst[i] = (hidden[i] + h_bias[i]) * h_scale[i] + (residual[i] + r_bias[i]) * r_scale[i];
    }
}

/// L2-normalises each query and key head to `sqrt(head_dim)` (clamping the
/// norm below `eps`) and scales each key head by `k_temp[kv_head]`.
///
/// # Panics
///
/// Panics if the buffer lengths do not match `num_q * head_dim`,
/// `num_kv * head_dim`, and `num_kv`.
pub fn l2_qk_norm(
    q: &mut [f32],
    k: &mut [f32],
    num_q: usize,
    num_kv: usize,
    head_dim: usize,
    k_temp: &[f32],
    eps: f32,
) {
    assert!(
        q.len() >= num_q * head_dim,
        "q shorter than num_q * head_dim"
    );
    assert!(
        k.len() >= num_kv * head_dim,
        "k shorter than num_kv * head_dim"
    );
    assert!(k_temp.len() >= num_kv, "k_temp shorter than num_kv");
    let scale = (head_dim as f32).sqrt();
    for h in 0..num_q {
        let head = &mut q[h * head_dim..(h + 1) * head_dim];
        let norm = dot(head, head).sqrt().max(eps);
        let factor = scale / norm;
        for v in head.iter_mut() {
            *v *= factor;
        }
    }
    for g in 0..num_kv {
        let head = &mut k[g * head_dim..(g + 1) * head_dim];
        let norm = dot(head, head).sqrt().max(eps);
        let factor = (scale / norm) * k_temp[g];
        for v in head.iter_mut() {
            *v *= factor;
        }
    }
}

/// Computes the CCA query and key residual paths before convolution:
///
/// - For each query head `h` in KV group `g`:
///   `q_res[h] = (q_proj[h] + k_proj[g]) * 0.5`
/// - For each KV head `g`:
///   `k_res[g] = mean_{h in group g}(q_res[h])`
///
/// # Panics
///
/// Panics if `num_kv == 0`, `num_q % num_kv != 0`, or any slice is too short.
pub fn cca_qk_residual(
    q_res: &mut [f32],
    k_res: &mut [f32],
    q_proj: &[f32],
    k_proj: &[f32],
    num_q: usize,
    num_kv: usize,
    head_dim: usize,
) {
    assert!(
        num_kv > 0 && num_q.is_multiple_of(num_kv),
        "invalid GQA ratio"
    );
    let group = num_q / num_kv;
    let q_dim = num_q * head_dim;
    let k_dim = num_kv * head_dim;
    assert!(q_res.len() >= q_dim && q_proj.len() >= q_dim);
    assert!(k_res.len() >= k_dim && k_proj.len() >= k_dim);

    let inv_group = 1.0 / group as f32;
    for g in 0..num_kv {
        let k_src = &k_proj[g * head_dim..(g + 1) * head_dim];
        let k_dst = &mut k_res[g * head_dim..(g + 1) * head_dim];
        k_dst.fill(0.0);
        for r in 0..group {
            let h = g * group + r;
            let q_src = &q_proj[h * head_dim..(h + 1) * head_dim];
            let q_dst = &mut q_res[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                let v = (q_src[d] + k_src[d]) * 0.5;
                q_dst[d] = v;
                k_dst[d] += v;
            }
        }
        for v in k_dst.iter_mut() {
            *v *= inv_group;
        }
    }
}

/// Geometry and packed weights for one two-stage causal CCA Q/K convolution.
pub struct CcaConvParams<'a> {
    pub num_heads: usize,
    pub head_dim: usize,
    pub depthwise_kernel: usize,
    pub grouped_kernel: usize,
    /// Depthwise weights, `[channels, depthwise_kernel]` row-major.
    pub dw_weight: &'a [f32],
    /// Depthwise biases, `[channels]`.
    pub dw_bias: &'a [f32],
    /// Grouped weights packed as `[num_heads, grouped_kernel, head_dim_out, head_dim_in]`.
    pub grp_weight: &'a [f32],
    /// Grouped biases, `[channels]`.
    pub grp_bias: &'a [f32],
}

/// Repacks PyTorch `nn.Conv1d` grouped weights from `[channels, head_dim_in, t1]`
/// into `[num_heads, t1, head_dim_out, head_dim_in]` so each `(head, tap, out_d)`
/// inner product is contiguous.
pub fn pack_cca_grouped_weight(
    raw: &[f32],
    num_heads: usize,
    head_dim: usize,
    t1: usize,
) -> Vec<f32> {
    let channels = num_heads * head_dim;
    assert_eq!(raw.len(), channels * head_dim * t1);
    let mut packed = vec![0.0f32; channels * head_dim * t1];
    for h in 0..num_heads {
        for od in 0..head_dim {
            let oc = h * head_dim + od;
            for id in 0..head_dim {
                for k in 0..t1 {
                    let src = (oc * head_dim + id) * t1 + k;
                    let dst = ((h * t1 + k) * head_dim + od) * head_dim + id;
                    packed[dst] = raw[src];
                }
            }
        }
    }
    packed
}

/// Evaluates one step of the two-stage causal CCA Q/K convolution.
///
/// `history` holds the preceding `conv_len = (t0 - 1) + (t1 - 1)` raw
/// `[q_proj, k_proj]` vectors oldest-first (zero-padded before position 0),
/// `current` is the current token's raw `[q_proj, k_proj]` vector, and `mid`
/// is caller scratch of length `t1 * channels`.
pub fn cca_qk_conv_step(
    out: &mut [f32],
    history: &[f32],
    current: &[f32],
    params: &CcaConvParams<'_>,
    mid: &mut [f32],
) {
    let channels = params.num_heads * params.head_dim;
    let t0 = params.depthwise_kernel;
    let t1 = params.grouped_kernel;
    assert!(t0 >= 1 && t1 >= 1, "conv kernel sizes must be positive");
    let conv_len = (t0 - 1) + (t1 - 1);
    assert!(out.len() >= channels);
    assert!(history.len() >= conv_len * channels);
    assert!(current.len() >= channels);
    assert!(mid.len() >= t1 * channels);

    // Stage 1: depthwise causal conv over the `t0 + t1 - 1` window produces
    // `t1` intermediate vectors of width `channels`.
    for s in 0..t1 {
        let mid_row = &mut mid[s * channels..(s + 1) * channels];
        mid_row.copy_from_slice(&params.dw_bias[..channels]);
        for k in 0..t0 {
            let idx = s + k;
            let src = if idx < conv_len {
                &history[idx * channels..(idx + 1) * channels]
            } else {
                &current[..channels]
            };
            for c in 0..channels {
                mid_row[c] += params.dw_weight[c * t0 + k] * src[c];
            }
        }
    }

    // Stage 2: head-grouped causal conv over the `t1` intermediate rows.
    let d = params.head_dim;
    let head_stride = t1 * d * d;
    let tap_stride = d * d;
    for h in 0..params.num_heads {
        let h_off = h * d;
        for od in 0..d {
            let oc = h_off + od;
            let mut sum = params.grp_bias[oc];
            for k in 0..t1 {
                let w_row = &params.grp_weight[h * head_stride + k * tap_stride + od * d
                    ..h * head_stride + k * tap_stride + (od + 1) * d];
                let x_row = &mid[k * channels + h_off..k * channels + h_off + d];
                sum += dot(w_row, x_row);
            }
            out[oc] = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_residual_mix_applies_non_identity_scales_and_biases() {
        let hidden = [1.0, -2.0, 3.0];
        let h_scale = [2.0, 0.5, -1.0];
        let h_bias = [0.25, 1.0, -0.5];
        let residual = [4.0, 5.0, -6.0];
        let r_scale = [0.5, -2.0, 1.5];
        let r_bias = [-1.0, 0.5, 2.0];
        let mut out = [0.0; 3];
        affine_residual_mix(
            &mut out, &hidden, &h_scale, &h_bias, &residual, &r_scale, &r_bias,
        );
        let expected = [
            (1.0 + 0.25) * 2.0 + (4.0 - 1.0) * 0.5,
            (-2.0 + 1.0) * 0.5 + (5.0 + 0.5) * -2.0,
            -(3.0 - 0.5) + (-6.0 + 2.0) * 1.5,
        ];
        for i in 0..3 {
            assert!((out[i] - expected[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn l2_qk_norm_scales_to_sqrt_head_dim_and_applies_key_temp() {
        let mut q = vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let mut k = vec![0.0, 3.0, 4.0, 0.0];
        let temp = [2.5f32];
        l2_qk_norm(&mut q, &mut k, 2, 1, 4, &temp, f32::EPSILON);
        // sqrt(4) = 2.0; head 0 norm = 5 -> scale 0.4; head 1 norm = 2 -> scale 1.0.
        assert!((q[0] - 1.2).abs() < 1e-6);
        assert!((q[1] - 1.6).abs() < 1e-6);
        assert!((q[7] - 2.0).abs() < 1e-6);
        // Key head 0 norm = 5 -> scale (2/5) * 2.5 = 1.0.
        assert!((k[1] - 3.0).abs() < 1e-6);
        assert!((k[2] - 4.0).abs() < 1e-6);

        // Zero vector must clamp at eps without producing NaN.
        let mut qz = vec![0.0; 4];
        let mut kz = vec![0.0; 4];
        l2_qk_norm(&mut qz, &mut kz, 1, 1, 4, &[1.0], f32::EPSILON);
        assert!(qz.iter().all(|v| v.is_finite() && *v == 0.0));
        assert!(kz.iter().all(|v| v.is_finite() && *v == 0.0));
    }

    #[test]
    fn cca_qk_residual_matches_group_average_formula() {
        // 4 Q heads, 2 KV heads (group=2), head_dim=2.
        let q = [1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 5.0, 6.0];
        let k = [10.0, 20.0, -3.0, 2.0];
        let mut qr = [0.0; 8];
        let mut kr = [0.0; 4];
        cca_qk_residual(&mut qr, &mut kr, &q, &k, 4, 2, 2);
        // Group 0: q0_res = (1+10)/2=5.5, (2+20)/2=11; q1_res = (3+10)/2=6.5, (4+20)/2=12.
        // k0_res = mean(q0_res, q1_res) = (6.0, 11.5).
        assert_eq!(qr[0..4], [5.5, 11.0, 6.5, 12.0]);
        assert_eq!(kr[0..2], [6.0, 11.5]);
        // Group 1: q2_res = (-1-3)/2=-2, (0+2)/2=1; q3_res = (5-3)/2=1, (6+2)/2=4.
        // k1_res = (-0.5, 2.5).
        assert_eq!(qr[4..8], [-2.0, 1.0, 1.0, 4.0]);
        assert_eq!(kr[2..4], [-0.5, 2.5]);
    }

    #[test]
    fn cca_qk_conv_step_matches_explicit_two_stage_conv() {
        // 2 heads, head_dim=2 => 4 channels; t0=2, t1=2 => conv_len=2.
        let num_heads = 2;
        let head_dim = 2;
        let channels = num_heads * head_dim;
        let t0 = 2;
        let t1 = 2;

        let history = [
            1.0, -1.0, 0.5, 2.0, // t-2
            0.25, 0.75, -1.5, 0.5, // t-1
        ];
        let current = [2.0, 0.0, 1.0, -0.5]; // t

        let dw_weight = [
            0.5, -0.25, // c0
            1.0, 0.5, // c1
            -0.5, 0.75, // c2
            0.25, 1.5, // c3
        ];
        let dw_bias = [0.1, -0.2, 0.3, -0.4];

        // Raw grouped weight [channels=4, head_dim=2, t1=2]
        let mut raw_grp = vec![0.0f32; channels * head_dim * t1];
        for (i, v) in raw_grp.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13 - 0.5).sin();
        }
        let grp_bias = [0.05, -0.05, 0.15, -0.15];
        let packed = pack_cca_grouped_weight(&raw_grp, num_heads, head_dim, t1);

        let params = CcaConvParams {
            num_heads,
            head_dim,
            depthwise_kernel: t0,
            grouped_kernel: t1,
            dw_weight: &dw_weight,
            dw_bias: &dw_bias,
            grp_weight: &packed,
            grp_bias: &grp_bias,
        };
        let mut out = vec![0.0; channels];
        let mut mid = vec![0.0; t1 * channels];
        cca_qk_conv_step(&mut out, &history, &current, &params, &mut mid);

        // Reference calculation directly from raw [oc, id, k] layout.
        let seq = [&history[0..4], &history[4..8], &current[..]];
        let mut ref_mid = [[0.0f32; 4]; 2];
        for s in 0..2 {
            for c in 0..4 {
                ref_mid[s][c] = dw_bias[c]
                    + dw_weight[c * 2] * seq[s][c]
                    + dw_weight[c * 2 + 1] * seq[s + 1][c];
            }
        }
        for h in 0..num_heads {
            for od in 0..head_dim {
                let oc = h * head_dim + od;
                let mut acc = grp_bias[oc];
                for id in 0..head_dim {
                    for k in 0..t1 {
                        acc +=
                            raw_grp[(oc * head_dim + id) * t1 + k] * ref_mid[k][h * head_dim + id];
                    }
                }
                assert!(
                    (out[oc] - acc).abs() < 1e-6,
                    "channel {oc}: got {}, want {acc}",
                    out[oc]
                );
            }
        }
    }
}
