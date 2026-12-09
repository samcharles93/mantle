//! RMSNorm (f32), gated RMSNorm and LayerNorm.
//!
//! The RMSNorm SIMD paths use FMA for the sum of squares and reduce the lanes
//! in index order.
//!
//! LayerNorm has a scalar implementation only.
//!
//! The BF16-to-f32 helper shifts the 16-bit pattern into the top 16 bits of an
//! f32.

use crate::activations::GateActivation;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::cpu;

/// BF16 to f32: the top 16 bits of the f32 pattern.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn scale_from_sum(sum: f32, n: usize, eps: f32) -> f32 {
    let mean = sum / n as f32;
    1.0 / ((mean + eps) as f64).sqrt() as f32
}

/// Root-mean-square normalisation: `dst[i] = src[i] * scale * weight[i]`.
///
/// # Panics
///
/// Panics unless `dst`, `src` and `weight` are all the same length. The SIMD
/// paths write `dst[i]` for every `i` in `src`.
pub fn rms_norm(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(dst.len(), src.len(), "dst and src length mismatch");
    assert_eq!(dst.len(), weight.len(), "dst and weight length mismatch");
    let n = src.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f {
            // SAFETY: avx512f was detected; lengths were checked above.
            unsafe { avx512::rms_norm(dst, src, weight, eps) };
            return;
        }
        if f.avx2 && f.fma {
            // SAFETY: avx2 and fma were detected; lengths were checked above.
            unsafe { avx2::rms_norm(dst, src, weight, eps) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu::features().neon {
            // SAFETY: neon was detected; lengths were checked above.
            unsafe { neon::rms_norm(dst, src, weight, eps) };
            return;
        }
    }
    rms_norm_scalar(dst, src, weight, eps);
}

/// Scalar reference for `rms_norm`.
pub fn rms_norm_scalar(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for v in src {
        sum += v * v;
    }
    let scale = scale_from_sum(sum, n, eps);
    for i in 0..n {
        dst[i] = src[i] * scale * weight[i];
    }
}

/// Unweighted RMSNorm: `dst[i] = src[i] * scale`, with the mean square plus
/// `eps` inside the root.
///
/// The reference's `Inkling2UnweightedRMSNorm` uses this form with the config's
/// `rms_norm_eps` for the value norm and a literal 1e-6 for the block stack.
/// It is not the L2 form (sum of squares with a fixed 1e-6), and the two look
/// interchangeable on short vectors.
pub fn rms0(dst: &mut [f32], src: &[f32], eps: f32) {
    assert_eq!(dst.len(), src.len(), "dst and src length mismatch");
    let n = src.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for v in src {
        sum += v * v;
    }
    let scale = scale_from_sum(sum, n, eps);
    for i in 0..n {
        dst[i] = src[i] * scale;
    }
}

/// In-place form, used after gating. The sum is complete before the first store,
/// so reading and writing the same buffer is safe.
fn rms_norm_in_place(dst: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(dst.len(), weight.len(), "dst and weight length mismatch");
    let n = dst.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu::features();
        if f.avx512f {
            // SAFETY: avx512f was detected; lengths were checked above.
            unsafe { avx512::rms_norm_in_place(dst, weight, eps) };
            return;
        }
        if f.avx2 && f.fma {
            // SAFETY: avx2 and fma were detected; lengths were checked above.
            unsafe { avx2::rms_norm_in_place(dst, weight, eps) };
            return;
        }
    }
    let mut sum = 0.0f32;
    for v in dst.iter() {
        sum += v * v;
    }
    let scale = scale_from_sum(sum, n, eps);
    for i in 0..n {
        dst[i] = dst[i] * scale * weight[i];
    }
}

/// Gated RMSNorm: apply the gate, then RMS-normalise (or normalise first when
/// `norm_before_gate` is true). The gate's activation is the architecture's.
///
/// # Panics
///
/// Panics when `src`, `gate` and `weight` lengths differ, or when `dst` is
/// shorter than `src`.
pub fn rms_norm_gated(
    dst: &mut [f32],
    src: &[f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    norm_before_gate: bool,
    activation: GateActivation,
) {
    assert!(
        src.len() == gate.len() && src.len() == weight.len(),
        "RMSNormGated input sizes do not match"
    );
    assert!(dst.len() >= src.len(), "RMSNormGated dst too small");

    if norm_before_gate {
        rms_norm(&mut dst[..src.len()], src, weight, eps);
        for i in 0..src.len() {
            dst[i] *= activation.apply(gate[i]);
        }
        return;
    }

    for i in 0..src.len() {
        dst[i] = src[i] * activation.apply(gate[i]);
    }
    rms_norm_in_place(&mut dst[..src.len()], weight, eps);
}

/// RMSNorm applied independently to each `group`-wide slice, with one weight
/// over the whole vector: the hyper-connection norm over parallel streams.
///
/// # Panics
///
/// Panics unless `dst`, `src` and `weight` share a length that is a nonzero
/// multiple of `group`.
pub fn rms_norm_grouped(dst: &mut [f32], src: &[f32], weight: &[f32], group: usize, eps: f32) {
    assert!(
        group > 0 && src.len().is_multiple_of(group),
        "grouped RMSNorm: {} values in groups of {group}",
        src.len()
    );
    assert_eq!(dst.len(), src.len(), "dst and src length mismatch");
    assert_eq!(weight.len(), src.len(), "weight and src length mismatch");
    for ((dst, src), weight) in dst
        .chunks_exact_mut(group)
        .zip(src.chunks_exact(group))
        .zip(weight.chunks_exact(group))
    {
        rms_norm(dst, src, weight, eps);
    }
}

/// LayerNorm.
///
/// # Panics
///
/// Panics when `weight` or `dst` is shorter than `src`.
pub fn layer_norm(src: &[f32], dst: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = src.len();
    assert!(dst.len() >= n, "dst shorter than src");
    assert!(weight.len() >= n, "weight shorter than src");
    if n == 0 {
        return;
    }

    let mut mean = 0.0f32;
    for v in src {
        mean += v;
    }
    mean /= n as f32;

    let mut var_acc = 0.0f32;
    for v in src {
        let d = v - mean;
        var_acc += d * d;
    }
    var_acc /= n as f32;

    let scale = 1.0 / ((var_acc + eps) as f64).sqrt() as f32;
    for i in 0..n {
        let b = if bias.len() > i { bias[i] } else { 0.0 };
        dst[i] = (src[i] - mean) * scale * weight[i] + b;
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline]
    fn reduce8(acc: __m256) -> f32 {
        let mut t = [0.0f32; 8];
        // SAFETY: t is eight f32 wide.
        unsafe { _mm256_storeu_ps(t.as_mut_ptr(), acc) };
        t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) {
        let n = src.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: lengths are equal and every load is at `i` with `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(src.as_ptr().add(i));
                acc = _mm256_fmadd_ps(v, v, acc);
                i += 8;
            }
        }
        let mut sum = reduce8(acc);
        // SAFETY: the tail stays below `n`.
        unsafe {
            while i < n {
                let v = *src.get_unchecked(i);
                sum += v * v;
                i += 1;
            }
        }

        let scale = super::scale_from_sum(sum, n, eps);
        let vscale = _mm256_set1_ps(scale);
        i = 0;
        // SAFETY: lengths are equal and every load/store is at `i` with
        // `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let vs = _mm256_loadu_ps(src.as_ptr().add(i));
                let vw = _mm256_loadu_ps(weight.as_ptr().add(i));
                let v = _mm256_mul_ps(_mm256_mul_ps(vs, vscale), vw);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *src.get_unchecked(i) * scale * *weight.get_unchecked(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_in_place(dst: &mut [f32], weight: &[f32], eps: f32) {
        let n = dst.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: every load is at `i` with `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(dst.as_ptr().add(i));
                acc = _mm256_fmadd_ps(v, v, acc);
                i += 8;
            }
        }
        let mut sum = reduce8(acc);
        // SAFETY: the tail stays below `n`.
        unsafe {
            while i < n {
                let v = *dst.get_unchecked(i);
                sum += v * v;
                i += 1;
            }
        }

        let scale = super::scale_from_sum(sum, n, eps);
        let vscale = _mm256_set1_ps(scale);
        i = 0;
        // SAFETY: the value at `i` is read before it is overwritten, and the
        // bounds are the same as the loop above.
        unsafe {
            while i + 8 <= n {
                let vs = _mm256_loadu_ps(dst.as_ptr().add(i));
                let vw = _mm256_loadu_ps(weight.as_ptr().add(i));
                let v = _mm256_mul_ps(_mm256_mul_ps(vs, vscale), vw);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
                i += 8;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *dst.get_unchecked(i) * scale * *weight.get_unchecked(i);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[inline]
    fn reduce16(acc: __m512) -> f32 {
        let mut t = [0.0f32; 16];
        // SAFETY: t is sixteen f32 wide.
        unsafe { _mm512_storeu_ps(t.as_mut_ptr(), acc) };
        t[0] + t[1]
            + t[2]
            + t[3]
            + t[4]
            + t[5]
            + t[6]
            + t[7]
            + t[8]
            + t[9]
            + t[10]
            + t[11]
            + t[12]
            + t[13]
            + t[14]
            + t[15]
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn rms_norm(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) {
        let n = src.len();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        // SAFETY: lengths are equal and every load is at `i` with `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                let v = _mm512_loadu_ps(src.as_ptr().add(i));
                acc = _mm512_fmadd_ps(v, v, acc);
                i += 16;
            }
        }
        let mut sum = reduce16(acc);
        // SAFETY: the tail stays below `n`.
        unsafe {
            while i < n {
                let v = *src.get_unchecked(i);
                sum += v * v;
                i += 1;
            }
        }

        let scale = super::scale_from_sum(sum, n, eps);
        let vscale = _mm512_set1_ps(scale);
        i = 0;
        // SAFETY: lengths are equal and every load/store is at `i` with
        // `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                let vs = _mm512_loadu_ps(src.as_ptr().add(i));
                let vw = _mm512_loadu_ps(weight.as_ptr().add(i));
                let v = _mm512_mul_ps(_mm512_mul_ps(vs, vscale), vw);
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
                i += 16;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *src.get_unchecked(i) * scale * *weight.get_unchecked(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn rms_norm_in_place(dst: &mut [f32], weight: &[f32], eps: f32) {
        let n = dst.len();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        // SAFETY: every load is at `i` with `i + 16 <= n`.
        unsafe {
            while i + 16 <= n {
                let v = _mm512_loadu_ps(dst.as_ptr().add(i));
                acc = _mm512_fmadd_ps(v, v, acc);
                i += 16;
            }
        }
        let mut sum = reduce16(acc);
        // SAFETY: the tail stays below `n`.
        unsafe {
            while i < n {
                let v = *dst.get_unchecked(i);
                sum += v * v;
                i += 1;
            }
        }

        let scale = super::scale_from_sum(sum, n, eps);
        let vscale = _mm512_set1_ps(scale);
        i = 0;
        // SAFETY: the value at `i` is read before it is overwritten, and the
        // bounds are the same as the loop above.
        unsafe {
            while i + 16 <= n {
                let vs = _mm512_loadu_ps(dst.as_ptr().add(i));
                let vw = _mm512_loadu_ps(weight.as_ptr().add(i));
                let v = _mm512_mul_ps(_mm512_mul_ps(vs, vscale), vw);
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), v);
                i += 16;
            }
            while i < n {
                *dst.get_unchecked_mut(i) =
                    *dst.get_unchecked(i) * scale * *weight.get_unchecked(i);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::scale_from_sum;
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn rms_norm(dst: &mut [f32], src: &[f32], weight: &[f32], eps: f32) {
        let n = src.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        // SAFETY: `src`, `dst`, and `weight` have equal length `n`.
        unsafe {
            while i + 8 <= n {
                let x0 = vld1q_f32(src.as_ptr().add(i));
                let x1 = vld1q_f32(src.as_ptr().add(i + 4));
                acc0 = vfmaq_f32(acc0, x0, x0);
                acc1 = vfmaq_f32(acc1, x1, x1);
                i += 8;
            }
        }
        let mut t = [0.0f32; 8];
        // SAFETY: `t` holds eight f32s.
        unsafe {
            vst1q_f32(t.as_mut_ptr(), acc0);
            vst1q_f32(t.as_mut_ptr().add(4), acc1);
        }
        let mut sum = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
        while i < n {
            sum += src[i] * src[i];
            i += 1;
        }
        let scale = scale_from_sum(sum, n, eps);
        let vs = vdupq_n_f32(scale);
        let mut j = 0usize;
        // SAFETY: `dst`, `src`, and `weight` have length `n`.
        unsafe {
            while j + 4 <= n {
                let x = vld1q_f32(src.as_ptr().add(j));
                let w = vld1q_f32(weight.as_ptr().add(j));
                vst1q_f32(dst.as_mut_ptr().add(j), vmulq_f32(vmulq_f32(x, vs), w));
                j += 4;
            }
        }
        while j < n {
            dst[j] = src[j] * scale * weight[j];
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src_values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| match i % 6 {
                0 => 0.0,
                1 => f32::from_bits(1),
                2 => -1.0,
                3 => 1e10,
                4 => (i as f32) * 0.25,
                _ => -(i as f32) * 0.125,
            })
            .collect()
    }

    #[test]
    fn bf16_conversion_is_a_shift() {
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(bf16_to_f32(0x3f80).to_bits(), 0x3f80_0000);
        assert_eq!(bf16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(bf16_to_f32(0x7f7f).to_bits(), 0x7f7f_0000);
    }

    #[test]
    fn dispatch_is_close_to_scalar() {
        for n in [1usize, 7, 8, 9, 17, 40, 512] {
            let src = src_values(n);
            let weight: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.125).collect();
            let mut got = vec![0.0f32; n];
            let mut want = vec![0.0f32; n];
            rms_norm(&mut got, &src, &weight, 1e-6);
            rms_norm_scalar(&mut want, &src, &weight, 1e-6);
            for i in 0..n {
                let tol = 1e-5 * want[i].abs().max(1e-3);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "n={n} i={i} got={} want={}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn zeros_use_eps_only() {
        let src = vec![0.0f32; 40];
        let weight = vec![1.0f32; 40];
        let mut dst = vec![1.0f32; 40];
        rms_norm(&mut dst, &src, &weight, 1e-6);
        assert!(dst.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn gated_paths_match_definition() {
        let n = 40;
        let src = src_values(n);
        let gate: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let weight = vec![1.0f32; n];
        let eps = 1e-5;

        let mut before = vec![0.0f32; n];
        rms_norm_gated(
            &mut before,
            &src,
            &gate,
            &weight,
            eps,
            true,
            GateActivation::Silu,
        );
        let mut base = vec![0.0f32; n];
        rms_norm(&mut base, &src, &weight, eps);
        for i in 0..n {
            let want = base[i] * crate::activations::silu(gate[i]);
            assert_eq!(before[i].to_bits(), want.to_bits(), "before {i}");
        }

        let mut after = vec![0.0f32; n];
        rms_norm_gated(
            &mut after,
            &src,
            &gate,
            &weight,
            eps,
            false,
            GateActivation::Silu,
        );
        let mut gated = vec![0.0f32; n];
        for i in 0..n {
            gated[i] = src[i] * crate::activations::silu(gate[i]);
        }
        let mut want = vec![0.0f32; n];
        rms_norm(&mut want, &gated, &weight, eps);
        for i in 0..n {
            assert_eq!(after[i].to_bits(), want[i].to_bits(), "after {i}");
        }
    }

    #[test]
    fn gated_sigmoid_differs_from_silu() {
        let n = 16;
        let src = src_values(n);
        let gate: Vec<f32> = (0..n).map(|i| (i as f32) * 0.3 - 2.0).collect();
        let weight = vec![1.0f32; n];
        let mut sig = vec![0.0f32; n];
        rms_norm_gated(
            &mut sig,
            &src,
            &gate,
            &weight,
            1e-6,
            true,
            GateActivation::Sigmoid,
        );
        let mut base = vec![0.0f32; n];
        rms_norm(&mut base, &src, &weight, 1e-6);
        let mut gap = 0.0f32;
        for i in 0..n {
            let want = base[i] * crate::activations::exact_sigmoid(gate[i]);
            assert_eq!(sig[i].to_bits(), want.to_bits(), "sigmoid gate {i}");
            gap = gap.max((want - base[i] * crate::activations::silu(gate[i])).abs());
        }
        assert!(gap > 1e-2, "sigmoid and silu gates only {gap} apart");
    }

    #[test]
    fn grouped_norm_normalises_each_group_on_its_own() {
        // Two groups at very different scales: a whole-vector norm would leave
        // the small group near zero, a grouped one gives both unit RMS.
        let src = [1.0f32, -2.0, 3.0, -4.0, 100.0, 200.0, -300.0, 400.0];
        let weight = [1.0f32, 2.0, 0.5, 1.0, 1.0, 1.0, 1.5, 0.25];
        let mut got = [0.0f32; 8];
        rms_norm_grouped(&mut got, &src, &weight, 4, 1e-6);
        let mut want = [0.0f32; 8];
        rms_norm(&mut want[..4], &src[..4], &weight[..4], 1e-6);
        rms_norm(&mut want[4..], &src[4..], &weight[4..], 1e-6);
        assert_eq!(got, want);
        let mut whole = [0.0f32; 8];
        rms_norm(&mut whole, &src, &weight, 1e-6);
        assert!(
            (whole[0] - got[0]).abs() > 0.1,
            "grouping has to matter here"
        );
    }

    #[test]
    fn unweighted_rms_uses_the_mean_square_not_the_sum() {
        let src = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        rms0(&mut out, &src, 0.0);
        let scale = 1.0 / (12.5f32).sqrt();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 4.0 * scale).abs() < 1e-6);
        // The L2 form (sum, fixed 1e-6) would give 1/sqrt(25.000001): 0.2.
        let l2 = 1.0 / (25.0f32 + 1e-6).sqrt();
        assert!((scale - l2).abs() > 0.05);
    }

    #[test]
    fn layer_norm_matches_definition() {
        let src = src_values(40);
        let weight: Vec<f32> = (0..40).map(|i| 0.5 + (i % 3) as f32).collect();
        let bias: Vec<f32> = (0..40).map(|i| (i as f32) * 0.01).collect();
        let mut got = vec![0.0f32; 40];
        layer_norm(&src, &mut got, &weight, &bias, 1e-5);

        let n = src.len();
        let mut mean = 0.0f32;
        for v in &src {
            mean += v;
        }
        mean /= n as f32;
        let mut var_acc = 0.0f32;
        for v in &src {
            let d = v - mean;
            var_acc += d * d;
        }
        var_acc /= n as f32;
        let scale = 1.0 / ((var_acc + 1e-5) as f64).sqrt() as f32;
        for i in 0..n {
            let want = (src[i] - mean) * scale * weight[i] + bias[i];
            assert_eq!(got[i].to_bits(), want.to_bits(), "i={i}");
        }
    }
}
