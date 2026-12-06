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

/// Share of the mean diagonal added to `H` before factoring. Calibration
/// usually captures fewer rows than `H` has columns, so `H` is singular
/// without it; 1% is the published default.
const DAMP: f64 = 0.01;

/// `U`, the upper Cholesky factor of `(H + damp I)^-1`, for one input width,
/// with the diagonal of `H` (each input column's mean square).
#[derive(Debug, Clone)]
pub struct HessianFactor {
    cols: usize,
    /// Row-major `cols x cols`; only `j >= i` is read.
    u: Vec<f32>,
    diag: Vec<f32>,
}

impl HessianFactor {
    /// Builds the factor from `rows` activation vectors of width `cols`.
    pub fn from_activations(x: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 || x.len() != rows.saturating_mul(cols) {
            return Err(McfError::InvalidInput(
                "mcf: activations are not rows x cols",
            ));
        }
        // H = X^T X / rows, lower triangle, in f64.
        let mut h = vec![0f64; cols * cols];
        let mut xd = vec![0f64; cols];
        for row in x.chunks_exact(cols) {
            for (d, &v) in xd.iter_mut().zip(row) {
                *d = f64::from(v);
            }
            for i in 0..cols {
                let xi = xd[i];
                if xi == 0.0 {
                    continue;
                }
                let hrow = &mut h[i * cols..i * cols + i + 1];
                for (slot, &xj) in hrow.iter_mut().zip(&xd[..=i]) {
                    *slot += xi * xj;
                }
            }
        }
        let n = rows as f64;
        for v in &mut h {
            *v /= n;
        }
        Self::from_hessian_lower(h, cols)
    }

    /// Builds the factor from `H`, of which only the lower triangle
    /// (row-major, `j <= i`) is read.
    fn from_hessian_lower(mut h: Vec<f64>, cols: usize) -> Result<Self> {
        let diag: Vec<f32> = (0..cols).map(|i| h[i * cols + i] as f32).collect();
        let mean = diag.iter().map(|&d| f64::from(d)).sum::<f64>() / cols as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err(McfError::InvalidInput("mcf: activations carry no energy"));
        }
        let damp = DAMP * mean;
        for i in 0..cols {
            let d = &mut h[i * cols + i];
            // A column the calibration never excited gets unit weight, as in
            // the reference, so it neither divides by zero nor steers others.
            if *d == 0.0 {
                *d = 1.0;
            }
            *d += damp;
        }

        // A = J H J, lower triangle: A[i][j] = H[n-1-i][n-1-j]; for j <= i
        // that is H's entry (n-1-j, n-1-i) with n-1-j >= n-1-i, which is in
        // H's lower triangle as row n-1-j, column n-1-i.
        let mut a = vec![0f64; cols * cols];
        for i in 0..cols {
            for j in 0..=i {
                a[i * cols + j] = h[(cols - 1 - j) * cols + (cols - 1 - i)];
            }
        }
        drop(h);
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
        Ok(Self { cols, u, diag })
    }

    /// Input width.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Each input column's mean square over the calibration rows.
    pub fn diag(&self) -> &[f32] {
        &self.diag
    }

    /// Sweeps one row: `fit` chooses a group's scale from the row's current
    /// values when the sweep reaches the group's first column, and `round`
    /// turns a value into its code and coded value under that scale. `row` is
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
        let mut scale = 0f32;
        for i in 0..cols {
            if i % group == 0 {
                let end = (i + group).min(cols);
                scale = fit(i / group, &row[i..end]);
            }
            let (code, value) = round(row[i], scale);
            codes[i] = code;
            let urow = &self.u[i * cols..(i + 1) * cols];
            let err = (row[i] - value) / urow[i];
            for (w, &uij) in row[i + 1..].iter_mut().zip(&urow[i + 1..]) {
                *w -= err * uij;
            }
        }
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

    /// `U^T U` must invert the damped `H`: a wrong reversal, transpose or
    /// triangle anywhere above leaves this far from the identity.
    #[test]
    fn factor_inverts_the_damped_hessian() {
        let (rows, cols) = (96, 40);
        let x = activations(rows, cols);
        let f = HessianFactor::from_activations(&x, rows, cols).unwrap();

        let mut h = vec![0f64; cols * cols];
        for row in x.chunks_exact(cols) {
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += f64::from(row[i]) * f64::from(row[j]) / rows as f64;
                }
            }
        }
        let mean = (0..cols).map(|i| h[i * cols + i]).sum::<f64>() / cols as f64;
        for i in 0..cols {
            h[i * cols + i] += DAMP * mean;
        }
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
                // (U^T U H)[i][j]
                let mut s = 0f64;
                for k in 0..cols {
                    let mut hinv_ik = 0f64;
                    for t in 0..cols {
                        hinv_ik += u(t, i) * u(t, k);
                    }
                    s += hinv_ik * h[k * cols + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                worst = worst.max((s - want).abs());
            }
        }
        assert!(worst < 1e-3, "U^T U H is off the identity by {worst}");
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
        let f = HessianFactor::from_activations(&x, samples, cols).unwrap();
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
            let (plain, fed) = if nq {
                (
                    encode_nq_tensor_weighted(&w, rows, cols, group, Some(&importance))
                        .unwrap()
                        .1,
                    encode_nq_tensor_calibrated(&w, rows, cols, group, Some(&importance), &f)
                        .unwrap()
                        .1,
                )
            } else {
                (
                    encode_tq_tensor_weighted(&w, rows, cols, group, Some(&importance))
                        .unwrap()
                        .1,
                    encode_tq_tensor_calibrated(&w, rows, cols, group, Some(&importance), &f)
                        .unwrap()
                        .1,
                )
            };
            let e_plain = output_error(&w, &decode_all(&plain, nq, group), &x, rows, cols);
            let e_fed = output_error(&w, &decode_all(&fed, nq, group), &x, rows, cols);
            let name = if nq { "nq4" } else { "tq" };
            println!("{name}-{group}: weighted {e_plain:.5}, calibrated {e_fed:.5}");
            assert!(
                e_fed < 0.9 * e_plain,
                "{name}-{group}: {e_fed} vs {e_plain}"
            );
        }
    }

    #[test]
    fn rejects_shapes_and_silent_inputs() {
        assert!(HessianFactor::from_activations(&[1.0; 6], 2, 4).is_err());
        assert!(HessianFactor::from_activations(&[0.0; 8], 2, 4).is_err());
    }
}
