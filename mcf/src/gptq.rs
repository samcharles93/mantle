//! Error-feedback (GPTQ) encoding against a layer's input statistics.
//!
//! Rounding each weight to its nearest code minimises the weight error, but
//! what the model sees is the output error `(W - Q) x` over real inputs `x`.
//! With `H = E[x x^T]`, the error of one output row is `(w - q)^T H (w - q)`,
//! and GPTQ (Frantar et al., 2022) lowers it greedily: columns are quantised
//! left to right, and each column's rounding error is pushed onto the columns
//! still to come, in proportion to how the inputs correlate. Rows never
//! interact, so every row is swept on its own with the same factor.
//!
//! The update uses `U`, the upper Cholesky factor of `H^-1` (`H^-1 = U^T U`):
//! after column `i` is rounded, `w[j] -= (w[i] - q[i]) / U[i][i] * U[i][j]` for
//! every `j > i`. `U` comes from `H` without forming `H^-1`: with `J` the
//! reversal permutation, the lower Cholesky factor `L` of `J H J` gives
//! `H = R R^T` for the upper triangular `R = J L J`, so `U = R^-1 = J L^-1 J`.

use crate::error::{McfError, Result};
use rayon::prelude::*;

/// The default share of the mean diagonal added to `H` before factoring.
/// Calibration often captures fewer rows than `H` has columns, which leaves
/// `H` singular without some damping, and the sweep then fits that sample
/// instead of the model's inputs. On Qwen3.5-0.8B MLPs with 4k calibration
/// tokens, scored by KL on held-out text, 0.3 beat 1 and 3 for tq-64 and
/// was within noise of them for nq4-32. Qwen3-0.6B preferred 0.03 for
/// both, and the published 0.01 trailed it there by up to 13%.
pub const DEFAULT_DAMP: f64 = 0.3;

/// `U`, the upper Cholesky factor of `(H + damp I)^-1`, for one input width,
/// with the diagonal of `H` (each input column's mean square).
#[derive(Debug, Clone)]
pub struct HessianFactor {
    cols: usize,
    /// Row-major `cols x cols` in sweep order; only `j >= i` is read.
    u: Vec<f32>,
    diag: Vec<f32>,
    /// Sweep position to column, when the sweep runs in act-order.
    perm: Option<Vec<usize>>,
}

impl HessianFactor {
    /// Builds the factor from `H`, row-major `cols x cols` and symmetric, of
    /// which only the lower triangle is read. `damp` is the share of the mean
    /// diagonal added before factoring, so it means the same at any row count
    /// and any scaling of `H`.
    ///
    /// With `act_order`, columns are swept in descending order of `H`'s
    /// diagonal, so the columns whose inputs carry the most energy are coded
    /// first and the quiet ones absorb their error. The format stores a scale
    /// per fixed column range and no permutation, so every group's scale is
    /// then fitted on the unswept row instead of when the sweep reaches it.
    pub fn from_hessian(h: &[f32], cols: usize, damp: f64, act_order: bool) -> Result<Self> {
        if cols == 0 || h.len() != cols.saturating_mul(cols) {
            return Err(McfError::InvalidInput("mcf: hessian is not cols x cols"));
        }
        if !(damp >= 0.0 && damp.is_finite()) {
            return Err(McfError::InvalidInput("mcf: damp must be finite and >= 0"));
        }
        let at = |i: usize, j: usize| {
            let (r, c) = if i >= j { (i, j) } else { (j, i) };
            f64::from(h[r * cols + c])
        };
        if (0..cols).any(|i| (0..=i).any(|j| !at(i, j).is_finite())) {
            return Err(McfError::InvalidInput(
                "mcf: hessian has a non-finite entry",
            ));
        }
        let diag: Vec<f32> = (0..cols).map(|i| at(i, i) as f32).collect();
        let mean = diag.iter().map(|&d| f64::from(d)).sum::<f64>() / cols as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err(McfError::InvalidInput("mcf: activations carry no energy"));
        }
        let perm = act_order.then(|| {
            let mut order: Vec<usize> = (0..cols).collect();
            // Ties keep column order, so the permutation is deterministic.
            order.sort_by(|&a, &b| diag[b].total_cmp(&diag[a]).then(a.cmp(&b)));
            order
        });
        let col = |k: usize| perm.as_ref().map_or(k, |p| p[k]);
        let added = damp * mean;

        // A = J P H P^T J, lower triangle, where P puts the sweep order first
        // and J reverses it: A[i][j] = H[col(n-1-i)][col(n-1-j)].
        let mut a = vec![0f64; cols * cols];
        for i in 0..cols {
            let ci = col(cols - 1 - i);
            for j in 0..=i {
                a[i * cols + j] = at(ci, col(cols - 1 - j));
            }
            // A column the calibration never excited gets unit weight, as in
            // the reference, so it neither divides by zero nor steers others.
            let d = &mut a[i * cols + i];
            if *d == 0.0 {
                *d = 1.0;
            }
            *d += added;
        }
        cholesky_lower_in_place(&mut a, cols)?;
        let m = lower_inverse_transposed(&a, cols);
        drop(a);

        // U[i][j] = Linv[n-1-i][n-1-j] = m[n-1-j][n-1-i] (m is Linv^T).
        let mut u = vec![0f32; cols * cols];
        for i in 0..cols {
            for j in i..cols {
                u[i * cols + j] = m[(cols - 1 - j) * cols + (cols - 1 - i)] as f32;
            }
        }
        Ok(Self {
            cols,
            u,
            diag,
            perm,
        })
    }

    /// Input width.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Each input column's mean square over the calibration rows.
    pub fn diag(&self) -> &[f32] {
        &self.diag
    }

    /// Sweeps one row. `fit` chooses group `g`'s scale from its values, and
    /// `round` turns a value into its code and coded value under that scale.
    /// In column order `fit` sees the row as the sweep has updated it on
    /// reaching the group; in act-order it sees the unswept row. `row` is
    /// consumed as working storage; `codes[c]` receives column `c`'s code.
    pub(crate) fn sweep_row<C: Copy>(
        &self,
        row: &mut [f32],
        group: usize,
        mut fit: impl FnMut(usize, &[f32]) -> f32,
        round: impl Fn(f32, f32) -> (C, f32),
        codes: &mut [C],
    ) {
        let cols = self.cols;
        let Some(perm) = &self.perm else {
            let mut scale = 0f32;
            for i in 0..cols {
                if i % group == 0 {
                    let end = (i + group).min(cols);
                    scale = fit(i / group, &row[i..end]);
                }
                let (code, value) = round(row[i], scale);
                codes[i] = code;
                self.feed_back(row, i, value);
            }
            return;
        };
        let scales: Vec<f32> = (0..cols.div_ceil(group))
            .map(|g| fit(g, &row[g * group..((g + 1) * group).min(cols)]))
            .collect();
        let mut work: Vec<f32> = perm.iter().map(|&c| row[c]).collect();
        for (k, &c) in perm.iter().enumerate() {
            let (code, value) = round(work[k], scales[c / group]);
            codes[c] = code;
            self.feed_back(&mut work, k, value);
        }
    }

    /// Spreads sweep position `i`'s rounding error over the positions after it.
    fn feed_back(&self, row: &mut [f32], i: usize, value: f32) {
        let cols = self.cols;
        let urow = &self.u[i * cols..(i + 1) * cols];
        let err = (row[i] - value) / urow[i];
        for (w, &uij) in row[i + 1..].iter_mut().zip(&urow[i + 1..]) {
            *w -= err * uij;
        }
    }
}

/// Rows a [`SecondMoment`] buffers before folding them in with one rank-k
/// update.
pub const SECOND_MOMENT_BATCH: usize = 256;

/// The running mean of `x x^T` over a stream of rows, accumulated in f64:
/// the `H` that [`HessianFactor::from_hessian`] takes, without storing rows.
#[derive(Debug, Clone)]
pub struct SecondMoment {
    cols: usize,
    rows: u64,
    /// Lower triangle of `sum x x^T`, row-major `cols x cols`.
    sum: Vec<f64>,
    /// Rows not yet folded in, `[n * cols]`.
    pending: Vec<f32>,
    last: Vec<f32>,
}

impl SecondMoment {
    pub fn new(cols: usize) -> Self {
        Self {
            cols,
            rows: 0,
            sum: vec![0.0; cols * cols],
            pending: Vec::with_capacity(SECOND_MOMENT_BATCH * cols),
            last: Vec::with_capacity(cols),
        }
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Rows pushed so far.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The latest row pushed.
    pub fn last_row(&self) -> &[f32] {
        &self.last
    }

    /// Adds one row of width [`Self::cols`].
    pub fn push(&mut self, x: &[f32]) {
        self.rows += 1;
        self.last.clear();
        self.last.extend_from_slice(x);
        self.pending.extend_from_slice(x);
        if self.pending.len() >= SECOND_MOMENT_BATCH * self.cols {
            self.flush();
        }
    }

    /// Folds the pending rows in: `sum[i][j] += sum_r x_r[i] x_r[j]`, with the
    /// rows transposed so every product runs over contiguous memory.
    fn flush(&mut self) {
        let (cols, n) = (self.cols, self.pending.len() / self.cols.max(1));
        if n == 0 {
            return;
        }
        let mut t = vec![0f64; cols * n];
        for (r, row) in self.pending.chunks_exact(cols).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                t[c * n + r] = f64::from(v);
            }
        }
        self.sum
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(i, row)| {
                let ti = &t[i * n..(i + 1) * n];
                for (j, slot) in row[..=i].iter_mut().enumerate() {
                    *slot += dot(ti, &t[j * n..(j + 1) * n]);
                }
            });
        self.pending.clear();
    }

    /// `sum x x^T / rows`, full and symmetric, as f32. Dividing by the row
    /// count makes `H`, and so a relative damping, independent of how much
    /// text produced it.
    pub fn mean(mut self) -> Vec<f32> {
        self.flush();
        let (cols, n) = (self.cols, self.rows.max(1) as f64);
        let mut h = vec![0f32; cols * cols];
        for i in 0..cols {
            for j in 0..=i {
                let v = (self.sum[i * cols + j] / n) as f32;
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
        h
    }
}

/// Overwrites the lower triangle of the row-major `a` with its Cholesky
/// factor `L` (`a = L L^T`). Dot-product form: row `i` needs only rows
/// before it, and every inner product runs over contiguous memory.
fn cholesky_lower_in_place(a: &mut [f64], n: usize) -> Result<()> {
    for i in 0..n {
        let (done, rest) = a.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for j in 0..i {
            let row_j = &done[j * n..j * n + j + 1];
            let s = dot(&row_i[..j], &row_j[..j]);
            row_i[j] = (row_i[j] - s) / row_j[j];
        }
        let s = dot(&row_i[..i], &row_i[..i]);
        let d = row_i[i] - s;
        if !(d > 0.0 && d.is_finite()) {
            return Err(McfError::InvalidInput(
                "mcf: input statistics are not positive definite",
            ));
        }
        row_i[i] = d.sqrt();
    }
    Ok(())
}

/// The inverse of the lower triangular `l`, returned transposed (row `j` of
/// the result is column `j` of `L^-1`) so each column is built contiguously.
fn lower_inverse_transposed(l: &[f64], n: usize) -> Vec<f64> {
    let mut m = vec![0f64; n * n];
    for j in 0..n {
        let col = &mut m[j * n..(j + 1) * n];
        col[j] = 1.0 / l[j * n + j];
        for i in j + 1..n {
            let s = dot(&l[i * n + j..i * n + i], &col[j..i]);
            col[i] = -s / l[i * n + i];
        }
    }
    m
}

/// Four independent accumulators, so the loop vectorises and pipelines.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `H = X^T X / rows`, full and symmetric.
    fn hessian(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut h = vec![0f64; cols * cols];
        for row in x.chunks_exact(cols) {
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += f64::from(row[i]) * f64::from(row[j]);
                }
            }
        }
        h.iter().map(|v| (v / rows as f64) as f32).collect()
    }

    fn activations(rows: usize, cols: usize) -> Vec<f32> {
        // Correlated columns: each is a mix of a few shared sources.
        (0..rows * cols)
            .map(|k| {
                let (r, c) = (k / cols, k % cols);
                let s = |t: usize| {
                    (((r * 31 + t * 17) as u64).wrapping_mul(2_654_435_761) % 10_007) as f32
                        / 10_007.0
                        - 0.5
                };
                s(c % 5) + 0.5 * s(c % 3 + 7) + 0.1 * s(c + 11)
            })
            .collect()
    }

    /// `U^T U` must invert the damped `H`, in sweep order: a wrong
    /// reversal, transpose, triangle or permutation anywhere above leaves this
    /// far from the identity.
    #[test]
    fn factor_inverts_the_damped_hessian() {
        let (rows, cols, damp) = (96, 40, 0.05);
        let x = activations(rows, cols);
        let h = hessian(&x, rows, cols);
        for act_order in [false, true] {
            let f = HessianFactor::from_hessian(&h, cols, damp, act_order).unwrap();
            let col = |k: usize| f.perm.as_ref().map_or(k, |p| p[k]);
            if act_order {
                assert!((1..cols).all(|k| f.diag[col(k - 1)] >= f.diag[col(k)]));
            }
            let mean = (0..cols).map(|i| f64::from(h[i * cols + i])).sum::<f64>() / cols as f64;
            let hp = |k: usize, l: usize| {
                f64::from(h[col(k) * cols + col(l)]) + if k == l { damp * mean } else { 0.0 }
            };
            let u = |i: usize, j: usize| {
                if j >= i {
                    f64::from(f.u[i * cols + j])
                } else {
                    0.0
                }
            };
            let mut worst = 0f64;
            for i in 0..cols {
                for j in 0..cols {
                    // (U^T U Hp)[i][j]
                    let mut s = 0f64;
                    for k in 0..cols {
                        let hinv_ik: f64 = (0..cols).map(|t| u(t, i) * u(t, k)).sum();
                        s += hinv_ik * hp(k, j);
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    worst = worst.max((s - want).abs());
                }
            }
            assert!(
                worst < 1e-3,
                "act_order {act_order}: off the identity by {worst}"
            );
        }
    }

    /// Relative output error `|(W - Q) X^T|^2 / |W X^T|^2` over `x`.
    fn output_error(w: &[f32], q: &[f32], x: &[f32], rows: usize, cols: usize) -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for xr in x.chunks_exact(cols) {
            for r in 0..rows {
                let (mut y, mut e) = (0f64, 0f64);
                for c in 0..cols {
                    let xv = f64::from(xr[c]);
                    y += f64::from(w[r * cols + c]) * xv;
                    e += f64::from(w[r * cols + c] - q[r * cols + c]) * xv;
                }
                num += e * e;
                den += y * y;
            }
        }
        num / den
    }

    /// The calibrated encoders must beat the importance-weighted ones on the
    /// output error over the calibration inputs, for both table families and
    /// with a ragged last group, and their payloads must decode.
    #[test]
    fn error_feedback_lowers_the_output_error() {
        use crate::{
            decode_nq_row, decode_tq_row, encode_nq_tensor_calibrated, encode_nq_tensor_weighted,
            encode_tq_tensor_calibrated, encode_tq_tensor_weighted, nq_payload_layout_for,
            tq_payload_layout_for,
        };
        let (rows, cols, samples) = (24, 320, 512);
        let x = activations(samples, cols);
        let w: Vec<f32> = (0..rows * cols)
            .map(|k| {
                let t = ((k as u64).wrapping_mul(2_246_822_519) % 10_007) as f32 / 10_007.0 - 0.5;
                t * t * t * 8.0
            })
            .collect();
        let h = hessian(&x, samples, cols);
        let f = HessianFactor::from_hessian(&h, cols, DEFAULT_DAMP, false).unwrap();
        let ordered = HessianFactor::from_hessian(&h, cols, DEFAULT_DAMP, true).unwrap();
        let mean = f.diag().iter().sum::<f32>() / cols as f32;
        let importance: Vec<f32> = f.diag().iter().map(|d| d / mean).collect();
        let shape = [rows as u64, cols as u64];

        let decode_all = |payload: &[u8], nq: bool, group: u32| -> Vec<f32> {
            let mut out = vec![0f32; rows * cols];
            for r in 0..rows {
                let dst = &mut out[r * cols..(r + 1) * cols];
                if nq {
                    let layout =
                        nq_payload_layout_for(&shape, crate::nq_dtype(group).unwrap()).unwrap();
                    decode_nq_row(payload, &layout, r, cols, dst).unwrap();
                } else {
                    let layout =
                        tq_payload_layout_for(&shape, crate::tq_dtype(group).unwrap()).unwrap();
                    decode_tq_row(payload, &layout, r, cols, dst).unwrap();
                }
            }
            out
        };
        for (nq, group) in [(true, 32u32), (true, 128), (false, 64), (false, 256)] {
            let encode = |factor: Option<&HessianFactor>| {
                let imp = Some(importance.as_slice());
                let out = match (nq, factor) {
                    (true, None) => encode_nq_tensor_weighted(&w, rows, cols, group, imp),
                    (true, Some(f)) => encode_nq_tensor_calibrated(&w, rows, cols, group, imp, f),
                    (false, None) => encode_tq_tensor_weighted(&w, rows, cols, group, imp),
                    (false, Some(f)) => encode_tq_tensor_calibrated(&w, rows, cols, group, imp, f),
                };
                let q = decode_all(&out.unwrap().1, nq, group);
                output_error(&w, &q, &x, rows, cols)
            };
            let (e_plain, e_fed, e_ordered) =
                (encode(None), encode(Some(&f)), encode(Some(&ordered)));
            let name = if nq { "nq4" } else { "tq" };
            println!(
                "{name}-{group}: weighted {e_plain:.5}, calibrated {e_fed:.5}, act-order {e_ordered:.5}"
            );
            assert!(
                e_fed < 0.9 * e_plain,
                "{name}-{group}: {e_fed} vs {e_plain}"
            );
            assert!(
                e_ordered < 0.9 * e_plain,
                "{name}-{group} act-order: {e_ordered} vs {e_plain}"
            );
        }
    }

    #[test]
    fn rejects_shapes_and_silent_inputs() {
        let eye: Vec<f32> = (0..16)
            .map(|k| if k % 5 == 0 { 1.0 } else { 0.0 })
            .collect();
        assert!(HessianFactor::from_hessian(&eye, 4, DEFAULT_DAMP, false).is_ok());
        assert!(HessianFactor::from_hessian(&eye[..12], 4, DEFAULT_DAMP, false).is_err());
        assert!(HessianFactor::from_hessian(&[0.0; 16], 4, DEFAULT_DAMP, false).is_err());
        assert!(HessianFactor::from_hessian(&eye, 4, -0.1, false).is_err());
        let mut bad = eye.clone();
        bad[4] = f32::NAN;
        assert!(HessianFactor::from_hessian(&bad, 4, DEFAULT_DAMP, false).is_err());
    }
}
