//! Safe CUDA wrappers for DSpark confidence scoring and fused Markov-bias
//! argmax with optional margin and top-1 softmax probability statistics.

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim, ffi};

/// Maximum thread blocks used by the two-stage multi-block reduction in
/// [`dspark_add_bias_argmax_stats_f32`].
pub const DSPARK_ARGMAX_MAX_BLOCKS: usize = 64;

/// Device partial-reduction scratch for [`dspark_add_bias_argmax_stats_f32`].
pub struct DsparkArgmaxScratch {
    pub partial_v: DeviceBuffer,
    pub partial_i: DeviceBuffer,
    pub partial_second: DeviceBuffer,
    pub partial_sum: DeviceBuffer,
}

impl DsparkArgmaxScratch {
    /// Allocates partial reduction buffers sized for `DSPARK_ARGMAX_MAX_BLOCKS`.
    pub fn new(cuda: &Cuda) -> Result<Self, CudaError> {
        Ok(Self {
            partial_v: cuda.alloc_f32(DSPARK_ARGMAX_MAX_BLOCKS)?,
            partial_i: cuda.alloc_i32(DSPARK_ARGMAX_MAX_BLOCKS)?,
            partial_second: cuda.alloc_f32(DSPARK_ARGMAX_MAX_BLOCKS)?,
            partial_sum: cuda.alloc_f64(DSPARK_ARGMAX_MAX_BLOCKS)?,
        })
    }

    /// Total bytes held on device.
    pub fn byte_len(&self) -> usize {
        self.partial_v.byte_len()
            + self.partial_i.byte_len()
            + self.partial_second.byte_len()
            + self.partial_sum.byte_len()
    }
}

unsafe extern "C" {
    fn mantleCudaDsparkConfidenceLogitF32(
        conf_w: *const f32,
        conf_b: f32,
        normed_h: *const f32,
        markov: *const f32,
        hidden: i32,
        rank: i32,
        out_conf: *mut f32,
        stream: ffi::CudaStream,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDsparkAddBiasArgmaxStatsF32(
        logits: *mut f32,
        bias: *const f32,
        n: i32,
        need_margin: i32,
        need_prob: i32,
        partial_v: *mut f32,
        partial_i: *mut i32,
        partial_second: *mut f32,
        partial_sum: *mut f64,
        out_idx: *mut i32,
        out_margin: *mut f32,
        out_prob: *mut f32,
        stream: ffi::CudaStream,
    ) -> i32;
}

/// Computes `sigmoid(dot(conf_w[..hidden], normed_h[..hidden]) +
/// dot(conf_w[hidden..hidden + rank], markov[..rank]) + conf_b)` and writes
/// the single `f32` probability into `out_conf[0]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_confidence_logit_f32(
    cuda: &Cuda,
    conf_w: &DeviceBuffer,
    conf_b: f32,
    normed_h: &DeviceBuffer,
    markov: &DeviceBuffer,
    hidden: usize,
    rank: usize,
    out_conf: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDsparkConfidenceLogitF32";
    let total = hidden
        .checked_add(rank)
        .ok_or_else(|| CudaError::invalid(OP, "hidden + rank overflows usize"))?;
    conf_w.require_len(total, OP)?;
    normed_h.require_len(hidden, OP)?;
    markov.require_len(rank, OP)?;
    out_conf.require_len(1, OP)?;
    let hidden_c = dim(OP, "hidden", hidden)?;
    let rank_c = i32::try_from(rank).map_err(|_| CudaError::invalid(OP, "rank overflows i32"))?;
    let w_ptr = conf_w.f32_const(OP)?;
    let h_ptr = normed_h.f32_const(OP)?;
    let m_ptr = markov.f32_const(OP)?;
    let out_ptr = out_conf.f32_ptr(OP)?;
    // SAFETY: all device buffers match their validated f32 element lengths and
    // `cuda.stream` is live.
    check(
        unsafe {
            mantleCudaDsparkConfidenceLogitF32(
                w_ptr,
                conf_b,
                h_ptr,
                m_ptr,
                hidden_c,
                rank_c,
                out_ptr,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Fuses `logits[i] += bias[i]` over `i in 0..n` with earliest-index argmax
/// into `out_idx[0]`, optionally writing `top1 - top2` into `out_margin[0]` and
/// the max-shifted softmax probability of `top1` into `out_prob[0]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_add_bias_argmax_stats_f32(
    cuda: &Cuda,
    logits: &mut DeviceBuffer,
    bias: &DeviceBuffer,
    n: usize,
    scratch: Option<&mut DsparkArgmaxScratch>,
    out_idx: &mut DeviceBuffer,
    out_margin: Option<&mut DeviceBuffer>,
    out_prob: Option<&mut DeviceBuffer>,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDsparkAddBiasArgmaxStatsF32";
    logits.require_len(n, OP)?;
    bias.require_len(n, OP)?;
    if out_idx.len < 1 || out_idx.dtype() != DType::I32 {
        return Err(CudaError::invalid(
            OP,
            "out_idx must hold at least 1 i32 element",
        ));
    }
    let need_margin = out_margin.is_some();
    let need_prob = out_prob.is_some();
    let (partial_v, partial_i, partial_second, partial_sum) = match scratch {
        Some(sc) => {
            sc.partial_v.require_len(DSPARK_ARGMAX_MAX_BLOCKS, OP)?;
            if sc.partial_i.len < DSPARK_ARGMAX_MAX_BLOCKS || sc.partial_i.dtype() != DType::I32 {
                return Err(CudaError::invalid(
                    OP,
                    "partial_i must hold DSPARK_ARGMAX_MAX_BLOCKS i32 elements",
                ));
            }
            sc.partial_second
                .require_len(DSPARK_ARGMAX_MAX_BLOCKS, OP)?;
            if sc.partial_sum.len < DSPARK_ARGMAX_MAX_BLOCKS || sc.partial_sum.dtype() != DType::F64
            {
                return Err(CudaError::invalid(
                    OP,
                    "partial_sum must hold DSPARK_ARGMAX_MAX_BLOCKS f64 elements",
                ));
            }
            (
                sc.partial_v.f32_ptr(OP)?,
                sc.partial_i.i32_ptr(OP)?,
                sc.partial_second.f32_ptr(OP)?,
                sc.partial_sum.f64_ptr(OP)?,
            )
        }
        None => (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ),
    };
    let margin_ptr = match out_margin {
        Some(buf) => {
            buf.require_len(1, OP)?;
            buf.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    let prob_ptr = match out_prob {
        Some(buf) => {
            buf.require_len(1, OP)?;
            buf.f32_ptr(OP)?
        }
        None => std::ptr::null_mut(),
    };
    let n_c = dim(OP, "n", n)?;
    let logits_ptr = logits.f32_ptr(OP)?;
    let bias_ptr = bias.f32_const(OP)?;
    let idx_ptr = out_idx.i32_ptr(OP)?;
    // SAFETY: `logits` and `bias` cover `n` f32 elements, `out_idx` holds an
    // i32, optional scratch and stat outputs are validated when non-null, and
    // `cuda.stream` is live.
    check(
        unsafe {
            mantleCudaDsparkAddBiasArgmaxStatsF32(
                logits_ptr,
                bias_ptr,
                n_c,
                i32::from(need_margin),
                i32::from(need_prob),
                partial_v,
                partial_i,
                partial_second,
                partial_sum,
                idx_ptr,
                margin_ptr,
                prob_ptr,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_confidence(w: &[f32], b: f32, h: &[f32], m: &[f32]) -> f64 {
        let mut sum = 0.0f64;
        for (wi, hi) in w[..h.len()].iter().zip(h) {
            sum += f64::from(*wi) * f64::from(*hi);
        }
        for (wi, mi) in w[h.len()..].iter().zip(m) {
            sum += f64::from(*wi) * f64::from(*mi);
        }
        let z = sum + f64::from(b);
        if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            let e = z.exp();
            e / (1.0 + e)
        }
    }

    fn ref_add_bias_argmax_stats(logits: &[f32], bias: &[f32]) -> (Vec<f32>, i32, f32, f32) {
        let out: Vec<f32> = logits.iter().zip(bias).map(|(&l, &b)| l + b).collect();
        let mut best_i = 0usize;
        let mut best_v = f64::from(out[0]);
        let mut second_v = f64::NEG_INFINITY;
        for (i, &val) in out.iter().enumerate().skip(1) {
            let v = f64::from(val);
            if v > best_v {
                second_v = best_v;
                best_v = v;
                best_i = i;
            } else if v > second_v {
                second_v = v;
            }
        }
        let margin = if second_v.is_finite() {
            (best_v - second_v) as f32
        } else {
            0.0
        };
        let sum_exp: f64 = out
            .iter()
            .map(|&v| {
                if f64::from(v) == best_v {
                    1.0
                } else {
                    (f64::from(v) - best_v).exp()
                }
            })
            .sum();
        let prob = if sum_exp > 0.0 {
            (1.0 / sum_exp) as f32
        } else {
            0.0
        };
        (out, best_i as i32, margin, prob)
    }

    #[test]
    fn dspark_confidence_logit_matches_f64_reference() {
        let cuda = Cuda::new().expect("cuda");
        let hidden = 513usize;
        let rank = 129usize;
        let mut out = cuda.alloc_f32(1).expect("alloc out");

        let cases = [
            (
                "zero",
                vec![0.0; hidden + rank],
                0.0,
                vec![1.0; hidden],
                vec![-1.0; rank],
            ),
            (
                "positive",
                vec![0.02; hidden + rank],
                0.5,
                vec![0.1; hidden],
                vec![0.05; rank],
            ),
            (
                "negative",
                vec![-0.02; hidden + rank],
                -0.75,
                vec![0.1; hidden],
                vec![0.05; rank],
            ),
            (
                "extreme_pos",
                vec![1.0; hidden + rank],
                1000.0,
                vec![1.0; hidden],
                vec![1.0; rank],
            ),
            (
                "extreme_neg",
                vec![-1.0; hidden + rank],
                -1000.0,
                vec![1.0; hidden],
                vec![1.0; rank],
            ),
            (
                "mixed_alternating",
                (0..hidden + rank)
                    .map(|i| ((i as f32 * 0.37).sin()) * 0.15)
                    .collect(),
                -0.123,
                (0..hidden)
                    .map(|i| ((i as f32 * 0.71).cos()) * 0.8)
                    .collect(),
                (0..rank).map(|i| ((i as f32 * 0.53).sin()) * 0.9).collect(),
            ),
        ];

        for (label, w, b, h, m) in &cases {
            let w_dev = cuda.alloc_from(w).expect("w");
            let h_dev = cuda.alloc_from(h).expect("h");
            let m_dev = cuda.alloc_from(m).expect("m");
            dspark_confidence_logit_f32(&cuda, &w_dev, *b, &h_dev, &m_dev, hidden, rank, &mut out)
                .expect("launch confidence");
            let mut got = [0.0f32; 1];
            cuda.finish_into(&out, &mut got).expect("download");
            let want = ref_confidence(w, *b, h, m) as f32;
            let err = (got[0] - want).abs();
            assert!(
                got[0].is_finite() && err <= 1e-6,
                "{label}: got {} want {want} (abs err {err})",
                got[0]
            );
        }
    }

    #[test]
    fn dspark_add_bias_argmax_stats_matches_f64_reference() {
        let cuda = Cuda::new().expect("cuda");
        let mut idx_dev = cuda.alloc_i32(1).expect("idx");
        let mut margin_dev = cuda.alloc_f32(1).expect("margin");
        let mut prob_dev = cuda.alloc_f32(1).expect("prob");
        let mut reduce_scratch = DsparkArgmaxScratch::new(&cuda).expect("reduce scratch");

        let cases: &[(&str, Vec<f32>, Vec<f32>)] = &[
            ("single", vec![2.5], vec![-0.5]),
            ("flat", vec![1.0; 1025], vec![0.25; 1025]),
            (
                "tied_cross_warp",
                {
                    let mut v = vec![0.0; 1024];
                    v[37] = 5.0;
                    v[513] = 5.0;
                    v[999] = 4.5;
                    v
                },
                vec![1.0; 1024],
            ),
            (
                "skewed",
                (0..1500)
                    .map(|i| {
                        if i == 1234 {
                            8.0
                        } else if i == 42 {
                            5.25
                        } else {
                            ((i as f32 * 0.13).sin()) * 1.5
                        }
                    })
                    .collect(),
                (0..1500).map(|i| ((i as f32 * 0.29).cos()) * 0.2).collect(),
            ),
            (
                "large_pos",
                {
                    let mut v = vec![10_000.0; 600];
                    v[300] = 10_004.0;
                    v[10] = 10_002.0;
                    v
                },
                vec![500.0; 600],
            ),
            (
                "large_neg",
                {
                    let mut v = vec![-10_000.0; 600];
                    v[255] = -9_995.0;
                    v[599] = -9_997.5;
                    v
                },
                vec![-500.0; 600],
            ),
            (
                "extreme_range",
                vec![-1e30, 1e30, -1e30, 0.0, 1e29],
                vec![0.0; 5],
            ),
            (
                "neg_inf",
                vec![f32::NEG_INFINITY, f32::NEG_INFINITY, 3.0],
                vec![0.0; 3],
            ),
            (
                "multiblock_tied_aligned",
                {
                    let mut v = vec![-1.0; 130_560];
                    v[100] = 9.0;
                    v[100_000] = 9.0;
                    v[65_000] = 8.5;
                    v
                },
                vec![0.25; 130_560],
            ),
            (
                "multiblock_odd_tail",
                {
                    let mut v: Vec<f32> = (0..65_537)
                        .map(|i| ((i as f32 * 0.017).sin()) * 2.0)
                        .collect();
                    v[65_536] = 11.0;
                    v[12_345] = 10.25;
                    v
                },
                vec![0.5; 65_537],
            ),
        ];

        for (label, logits, bias) in cases {
            let (want_logits, want_idx, want_margin, want_prob) =
                ref_add_bias_argmax_stats(logits, bias);

            for (need_margin, need_prob) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut logits_dev = cuda.alloc_from(logits).expect("logits");
                let bias_dev = cuda.alloc_from(bias).expect("bias");
                dspark_add_bias_argmax_stats_f32(
                    &cuda,
                    &mut logits_dev,
                    &bias_dev,
                    logits.len(),
                    Some(&mut reduce_scratch),
                    &mut idx_dev,
                    need_margin.then_some(&mut margin_dev),
                    need_prob.then_some(&mut prob_dev),
                )
                .expect("launch add_bias_argmax_stats");
                cuda.synchronize().expect("sync");

                let mut got_logits = vec![0.0f32; logits.len()];
                logits_dev
                    .download(&cuda, &mut got_logits)
                    .expect("dl logits");
                assert_eq!(got_logits, want_logits, "{label}: logits mismatch");

                let mut got_idx = [0i32; 1];
                idx_dev.download_i32(&cuda, &mut got_idx).expect("dl idx");
                assert_eq!(
                    got_idx[0], want_idx,
                    "{label} (m={need_margin},p={need_prob}): idx mismatch"
                );

                if need_margin {
                    let mut got_margin = [0.0f32; 1];
                    margin_dev.download(&cuda, &mut got_margin).expect("dl m");
                    let err = (got_margin[0] - want_margin).abs();
                    assert!(
                        got_margin[0].is_finite() && err <= 1e-5,
                        "{label}: margin got {} want {want_margin} (err {err})",
                        got_margin[0]
                    );
                }
                if need_prob {
                    let mut got_prob = [0.0f32; 1];
                    prob_dev.download(&cuda, &mut got_prob).expect("dl p");
                    let err = (got_prob[0] - want_prob).abs();
                    assert!(
                        got_prob[0].is_finite() && err <= 1e-6,
                        "{label}: prob got {} want {want_prob} (err {err})",
                        got_prob[0]
                    );
                }
            }
        }
    }
}
