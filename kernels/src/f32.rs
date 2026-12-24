//! F32 matrix-vector product.
//!
//! Same arithmetic order as the scalar loop: per row, eight lane accumulators each fed by FMA over
//! consecutive groups of eight, the lanes summed left to right, then a scalar
//! multiply-add tail. On AVX2+FMA hosts the lane FMAs run as one `vfmadd` per
//! group; without FMA the plain products are summed in order.

use crate::cpu;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
};

/// `dst[r] = dot(w_row_r, x)` for every row in `dst`.
///
/// # Panics
///
/// Panics when `x` is shorter than `cols`, `stride` is shorter than `cols`, or
/// `w` cannot hold every row.
pub fn matvec(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    assert!(x.len() >= cols, "activation shorter than cols");
    assert!(stride >= cols, "stride shorter than cols");
    let rows = dst.len();
    if rows == 0 {
        return;
    }
    assert!(
        w.len() >= (rows - 1) * stride + cols,
        "weight buffer holds {} elements, need {}",
        w.len(),
        (rows - 1) * stride + cols
    );
    let f = cpu::features();
    #[cfg(target_arch = "x86_64")]
    if f.avx2 && f.fma {
        // SAFETY: AVX2 and FMA were detected at runtime just above.
        unsafe { matvec_avx2(dst, w, stride, cols, x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if f.neon {
        // SAFETY: NEON was detected at runtime just above.
        unsafe { matvec_neon(dst, w, stride, cols, x) };
        return;
    }
    let _ = f;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut sum = 0.0f32;
        for (wv, xv) in row.iter().zip(x) {
            sum += wv * xv;
        }
        *out = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn matvec_avx2(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    let full = cols - cols % 8;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut acc = _mm256_setzero_ps();
        let mut j = 0;
        while j < full {
            // SAFETY: j + 8 <= full <= cols, and both `row` and `x` hold at
            // least `cols` elements, so each unaligned 8-float load is in bounds.
            let (wv, xv) = unsafe {
                (
                    _mm256_loadu_ps(row.as_ptr().add(j)),
                    _mm256_loadu_ps(x.as_ptr().add(j)),
                )
            };
            acc = _mm256_fmadd_ps(wv, xv, acc);
            j += 8;
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is exactly eight floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum = 0.0f32;
        if full > 0 {
            let mut group = lanes[0];
            for lane in &lanes[1..] {
                group += *lane;
            }
            sum += group;
        }
        while j < cols {
            sum += row[j] * x[j];
            j += 1;
        }
        *out = sum;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn matvec_neon(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    let full = cols - cols % 8;
    for (r, out) in dst.iter_mut().enumerate() {
        let row = &w[r * stride..r * stride + cols];
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut j = 0;
        while j < full {
            // SAFETY: j + 8 <= full <= cols, and both `row` and `x` hold at
            // least `cols` elements, so each 4-float load is in bounds.
            unsafe {
                let w0 = vld1q_f32(row.as_ptr().add(j));
                let x0 = vld1q_f32(x.as_ptr().add(j));
                let w1 = vld1q_f32(row.as_ptr().add(j + 4));
                let x1 = vld1q_f32(x.as_ptr().add(j + 4));
                acc0 = vfmaq_f32(acc0, w0, x0);
                acc1 = vfmaq_f32(acc1, w1, x1);
            }
            j += 8;
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` holds eight f32s; each store writes four.
        unsafe {
            vst1q_f32(lanes.as_mut_ptr(), acc0);
            vst1q_f32(lanes.as_mut_ptr().add(4), acc1);
        }
        let mut sum = 0.0f32;
        if full > 0 {
            let mut group = lanes[0];
            for lane in &lanes[1..] {
                group += *lane;
            }
            sum += group;
        }
        while j < cols {
            sum += row[j] * x[j];
            j += 1;
        }
        *out = sum;
    }
}

/// One Gated DeltaNet value head's recurrent step: decays `state` in place,
/// updates it with the delta rule (`state += k outer ((v - S^T k) * beta)`),
/// and writes the scaled query readout `S^T (q * scale)` to `out_head`.
///
/// Processes `state` (`head_key_dim x head_value_dim`, row-major in `k`) in
/// L1-resident unit-stride column strips so Pass 2 hits L1D while preserving
/// exact IEEE-754 non-FMA operation order per element.
#[allow(clippy::too_many_arguments)]
pub fn delta_net_head_step(
    state: &mut [f32],
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    out_head: &mut [f32],
    head_key_dim: usize,
    head_value_dim: usize,
    decay: f32,
    beta: f32,
    scale: f32,
) {
    assert!(
        state.len() >= head_key_dim * head_value_dim,
        "deltanet state shorter than key_dim * value_dim"
    );
    assert!(q_head.len() >= head_key_dim, "q_head shorter than key_dim");
    assert!(k_head.len() >= head_key_dim, "k_head shorter than key_dim");
    assert!(
        v_head.len() >= head_value_dim,
        "v_head shorter than value_dim"
    );
    assert!(
        out_head.len() >= head_value_dim,
        "out_head shorter than value_dim"
    );
    if head_key_dim == 0 || head_value_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 {
        // SAFETY: AVX2 detected and all slice bounds asserted above.
        unsafe {
            delta_net_head_step_avx2(
                state.as_mut_ptr(),
                q_head.as_ptr(),
                k_head.as_ptr(),
                v_head.as_ptr(),
                out_head.as_mut_ptr(),
                head_key_dim,
                head_value_dim,
                decay,
                beta,
                scale,
            );
        }
        return;
    }

    delta_net_head_step_tiled_scalar(
        state,
        q_head,
        k_head,
        v_head,
        out_head,
        head_key_dim,
        head_value_dim,
        decay,
        beta,
        scale,
    );
}

#[allow(clippy::too_many_arguments)]
fn delta_net_head_step_tiled_scalar(
    state: &mut [f32],
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    out_head: &mut [f32],
    d_k: usize,
    d_v: usize,
    decay: f32,
    beta: f32,
    scale: f32,
) {
    const STRIP: usize = 32;
    let mut kv_buf = [0.0f32; STRIP];
    let mut delta_buf = [0.0f32; STRIP];
    let mut out_buf = [0.0f32; STRIP];
    let mut v0 = 0usize;
    while v0 < d_v {
        let len = (d_v - v0).min(STRIP);
        kv_buf[..len].fill(0.0);
        for (k, &kk) in k_head[..d_k].iter().enumerate() {
            let row = &mut state[k * d_v + v0..k * d_v + v0 + len];
            for j in 0..len {
                let s = row[j] * decay;
                row[j] = s;
                kv_buf[j] += s * kk;
            }
        }
        for j in 0..len {
            delta_buf[j] = (v_head[v0 + j] - kv_buf[j]) * beta;
        }
        out_buf[..len].fill(0.0);
        for k in 0..d_k {
            let kk = k_head[k];
            let qs = q_head[k] * scale;
            let row = &mut state[k * d_v + v0..k * d_v + v0 + len];
            for j in 0..len {
                let s = row[j] + kk * delta_buf[j];
                row[j] = s;
                out_buf[j] += s * qs;
            }
        }
        out_head[v0..v0 + len].copy_from_slice(&out_buf[..len]);
        v0 += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn delta_net_head_step_avx2(
    state: *mut f32,
    q_head: *const f32,
    k_head: *const f32,
    v_head: *const f32,
    out_head: *mut f32,
    d_k: usize,
    d_v: usize,
    decay: f32,
    beta: f32,
    scale: f32,
) {
    // SAFETY: caller verified AVX2 and all pointer extents (`d_k`, `d_v`).
    unsafe {
        let v_decay = _mm256_set1_ps(decay);
        let v_beta = _mm256_set1_ps(beta);
        let mut v0 = 0usize;

        // 32-wide strips: 128 * 32 * 4B = 16 KiB, resident in L1D across passes.
        while v0 + 32 <= d_v {
            let mut kv0 = _mm256_setzero_ps();
            let mut kv1 = _mm256_setzero_ps();
            let mut kv2 = _mm256_setzero_ps();
            let mut kv3 = _mm256_setzero_ps();
            for k in 0..d_k {
                let row = state.add(k * d_v + v0);
                let v_kk = _mm256_set1_ps(*k_head.add(k));
                let s0 = _mm256_mul_ps(_mm256_loadu_ps(row), v_decay);
                let s1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), v_decay);
                let s2 = _mm256_mul_ps(_mm256_loadu_ps(row.add(16)), v_decay);
                let s3 = _mm256_mul_ps(_mm256_loadu_ps(row.add(24)), v_decay);
                _mm256_storeu_ps(row, s0);
                _mm256_storeu_ps(row.add(8), s1);
                _mm256_storeu_ps(row.add(16), s2);
                _mm256_storeu_ps(row.add(24), s3);
                kv0 = _mm256_add_ps(kv0, _mm256_mul_ps(s0, v_kk));
                kv1 = _mm256_add_ps(kv1, _mm256_mul_ps(s1, v_kk));
                kv2 = _mm256_add_ps(kv2, _mm256_mul_ps(s2, v_kk));
                kv3 = _mm256_add_ps(kv3, _mm256_mul_ps(s3, v_kk));
            }
            let d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_head.add(v0)), kv0), v_beta);
            let d1 = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_loadu_ps(v_head.add(v0 + 8)), kv1),
                v_beta,
            );
            let d2 = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_loadu_ps(v_head.add(v0 + 16)), kv2),
                v_beta,
            );
            let d3 = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_loadu_ps(v_head.add(v0 + 24)), kv3),
                v_beta,
            );

            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            let mut o2 = _mm256_setzero_ps();
            let mut o3 = _mm256_setzero_ps();
            for k in 0..d_k {
                let row = state.add(k * d_v + v0);
                let v_kk = _mm256_set1_ps(*k_head.add(k));
                let v_qs = _mm256_set1_ps(*q_head.add(k) * scale);
                let s0 = _mm256_add_ps(_mm256_loadu_ps(row), _mm256_mul_ps(v_kk, d0));
                let s1 = _mm256_add_ps(_mm256_loadu_ps(row.add(8)), _mm256_mul_ps(v_kk, d1));
                let s2 = _mm256_add_ps(_mm256_loadu_ps(row.add(16)), _mm256_mul_ps(v_kk, d2));
                let s3 = _mm256_add_ps(_mm256_loadu_ps(row.add(24)), _mm256_mul_ps(v_kk, d3));
                _mm256_storeu_ps(row, s0);
                _mm256_storeu_ps(row.add(8), s1);
                _mm256_storeu_ps(row.add(16), s2);
                _mm256_storeu_ps(row.add(24), s3);
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(s0, v_qs));
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(s1, v_qs));
                o2 = _mm256_add_ps(o2, _mm256_mul_ps(s2, v_qs));
                o3 = _mm256_add_ps(o3, _mm256_mul_ps(s3, v_qs));
            }
            _mm256_storeu_ps(out_head.add(v0), o0);
            _mm256_storeu_ps(out_head.add(v0 + 8), o1);
            _mm256_storeu_ps(out_head.add(v0 + 16), o2);
            _mm256_storeu_ps(out_head.add(v0 + 24), o3);
            v0 += 32;
        }

        while v0 + 8 <= d_v {
            let mut kv = _mm256_setzero_ps();
            for k in 0..d_k {
                let row = state.add(k * d_v + v0);
                let v_kk = _mm256_set1_ps(*k_head.add(k));
                let s = _mm256_mul_ps(_mm256_loadu_ps(row), v_decay);
                _mm256_storeu_ps(row, s);
                kv = _mm256_add_ps(kv, _mm256_mul_ps(s, v_kk));
            }
            let dv = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_head.add(v0)), kv), v_beta);
            let mut ov = _mm256_setzero_ps();
            for k in 0..d_k {
                let row = state.add(k * d_v + v0);
                let v_kk = _mm256_set1_ps(*k_head.add(k));
                let v_qs = _mm256_set1_ps(*q_head.add(k) * scale);
                let s = _mm256_add_ps(_mm256_loadu_ps(row), _mm256_mul_ps(v_kk, dv));
                _mm256_storeu_ps(row, s);
                ov = _mm256_add_ps(ov, _mm256_mul_ps(s, v_qs));
            }
            _mm256_storeu_ps(out_head.add(v0), ov);
            v0 += 8;
        }

        while v0 < d_v {
            let mut kv = 0.0f32;
            for k in 0..d_k {
                let cell = state.add(k * d_v + v0);
                let s = *cell * decay;
                *cell = s;
                kv += s * *k_head.add(k);
            }
            let dv = (*v_head.add(v0) - kv) * beta;
            let mut sum = 0.0f32;
            for k in 0..d_k {
                let cell = state.add(k * d_v + v0);
                let s = *cell + *k_head.add(k) * dv;
                *cell = s;
                sum += s * (*q_head.add(k) * scale);
            }
            *out_head.add(v0) = sum;
            v0 += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The original engine loop, kept as the order reference.
    fn reference(w: &[f32], stride: usize, cols: usize, x: &[f32], rows: usize) -> Vec<f32> {
        let f = cpu::features();
        let fma = (f.avx2 && f.fma) || f.neon;
        (0..rows)
            .map(|r| {
                let row = &w[r * stride..r * stride + cols];
                let mut sum = 0.0f32;
                if fma {
                    let mut acc = [0.0f32; 8];
                    let mut j = 0;
                    while j + 8 <= cols {
                        for k in 0..8 {
                            acc[k] = row[j + k].mul_add(x[j + k], acc[k]);
                        }
                        j += 8;
                    }
                    let mut group = acc[0];
                    for lane in &acc[1..] {
                        group += *lane;
                    }
                    sum += group;
                    while j < cols {
                        sum += row[j] * x[j];
                        j += 1;
                    }
                } else {
                    for (wv, xv) in row.iter().zip(x) {
                        sum += wv * xv;
                    }
                }
                sum
            })
            .collect()
    }

    #[test]
    fn matches_reference_bit_for_bit() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for &(rows, cols, stride) in &[(5, 3, 3), (7, 8, 8), (9, 37, 40), (33, 640, 640)] {
            let w: Vec<f32> = (0..rows * stride).map(|_| next()).collect();
            let x: Vec<f32> = (0..cols).map(|_| next()).collect();
            let mut dst = vec![0.0f32; rows];
            matvec(&mut dst, &w, stride, cols, &x);
            let want = reference(&w, stride, cols, &x, rows);
            let got: Vec<u32> = dst.iter().map(|v| v.to_bits()).collect();
            let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "rows {rows} cols {cols} stride {stride}");
        }
    }

    #[test]
    fn delta_net_head_step_matches_scalar_reference_bit_for_bit() {
        let mut seed = 0x517c_c1b7_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for &(d_k, d_v) in &[(4, 4), (13, 15), (16, 40), (32, 73), (128, 128)] {
            let init_state: Vec<f32> = (0..d_k * d_v).map(|_| next()).collect();
            let q: Vec<f32> = (0..d_k).map(|_| next()).collect();
            let k: Vec<f32> = (0..d_k).map(|_| next()).collect();
            let v: Vec<f32> = (0..d_v).map(|_| next()).collect();
            let decay = 0.873_f32;
            let beta = 0.412_f32;
            let scale = (1.0f64 / (d_k as f64).sqrt()) as f32;

            let mut ref_state = init_state.clone();
            let mut ref_out = vec![0.0f32; d_v];
            for value in ref_state.iter_mut() {
                *value *= decay;
            }
            let mut delta = vec![0.0f32; d_v];
            for vi in 0..d_v {
                let mut kv_mem = 0.0f32;
                for ki in 0..d_k {
                    kv_mem += ref_state[ki * d_v + vi] * k[ki];
                }
                delta[vi] = (v[vi] - kv_mem) * beta;
            }
            for (ki, &kk) in k.iter().enumerate() {
                let base = ki * d_v;
                for vi in 0..d_v {
                    ref_state[base + vi] += kk * delta[vi];
                }
            }
            for vi in 0..d_v {
                let mut sum = 0.0f32;
                for ki in 0..d_k {
                    sum += ref_state[ki * d_v + vi] * (q[ki] * scale);
                }
                ref_out[vi] = sum;
            }

            let mut got_state = init_state;
            let mut got_out = vec![0.0f32; d_v];
            delta_net_head_step(
                &mut got_state,
                &q,
                &k,
                &v,
                &mut got_out,
                d_k,
                d_v,
                decay,
                beta,
                scale,
            );
            let got_s: Vec<u32> = got_state.iter().map(|x| x.to_bits()).collect();
            let ref_s: Vec<u32> = ref_state.iter().map(|x| x.to_bits()).collect();
            let got_o: Vec<u32> = got_out.iter().map(|x| x.to_bits()).collect();
            let ref_o: Vec<u32> = ref_out.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got_s, ref_s, "state mismatch for {d_k}x{d_v}");
            assert_eq!(got_o, ref_o, "out mismatch for {d_k}x{d_v}");
        }
    }
}
