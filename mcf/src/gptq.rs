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
    /// Builds the factor from an owned `H` (`cols x cols`, row-major,
    /// symmetric), dropping `h` before allocating the output factor `U` so peak
    /// memory stays bounded to `max(H + A, A + U)`.
    pub fn from_hessian_owned(
        h: Vec<f32>,
        cols: usize,
        damp: f64,
        act_order: bool,
    ) -> Result<Self> {
        let mut input = prepare_damped_cholesky_input(&h, cols, damp, act_order)?;
        drop(h);
        finish_cholesky_factor(&mut input.a, cols, input.diag, input.perm)
    }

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
        let mut input = prepare_damped_cholesky_input(h, cols, damp, act_order)?;
        finish_cholesky_factor(&mut input.a, cols, input.diag, input.perm)
    }

    /// Builds the factor directly from a [`SecondMoment`], reusing its f64
    /// accumulator buffer in place when `act_order` is false so no separate
    /// `cols x cols` float Hessian is allocated.
    pub fn from_second_moment(
        mut moment: SecondMoment,
        damp: f64,
        act_order: bool,
    ) -> Result<Self> {
        if !(damp >= 0.0 && damp.is_finite()) {
            return Err(McfError::InvalidInput("mcf: damp must be finite and >= 0"));
        }
        moment.flush();
        let cols = moment.cols;
        if cols == 0 || moment.rows == 0 {
            return Err(McfError::InvalidInput("mcf: activations carry no energy"));
        }
        if act_order {
            let h = moment.mean();
            return Self::from_hessian_owned(h, cols, damp, true);
        }
        let inv_n = 1.0 / moment.rows as f64;
        if (0..cols).any(|i| (0..=i).any(|j| !moment.sum[i * cols + j].is_finite())) {
            return Err(McfError::InvalidInput(
                "mcf: hessian has a non-finite entry",
            ));
        }
        let diag: Vec<f32> = (0..cols)
            .map(|i| (moment.sum[i * cols + i] * inv_n) as f32)
            .collect();
        let mean = diag.iter().map(|&d| f64::from(d)).sum::<f64>() / cols as f64;
        if !(mean > 0.0 && mean.is_finite()) {
            return Err(McfError::InvalidInput("mcf: activations carry no energy"));
        }
        let added = damp * mean;
        let mut a = moment.sum;
        // Scale by `1 / rows` and apply the reversal involution
        // `A[i][j] = H[n-1-j][n-1-i]` in place over the lower triangle `i >= j`.
        for i in 0..cols {
            for j in 0..=i {
                let sum_ij = i + j;
                if sum_ij < cols - 1 {
                    let ri = cols - 1 - j;
                    let rj = cols - 1 - i;
                    let v1 = a[i * cols + j] * inv_n;
                    let v2 = a[ri * cols + rj] * inv_n;
                    a[i * cols + j] = v2;
                    a[ri * cols + rj] = v1;
                } else if sum_ij == cols - 1 {
                    a[i * cols + j] *= inv_n;
                }
            }
        }
        for i in 0..cols {
            let d = &mut a[i * cols + i];
            if *d == 0.0 {
                *d = 1.0;
            }
            *d += added;
        }
        finish_cholesky_factor(&mut a, cols, diag, None)
    }

    /// Input width.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Each input column's mean square over the calibration rows.
    pub fn diag(&self) -> &[f32] {
        &self.diag
    }

    /// Row-major `cols x cols` upper Cholesky factor `U` of `(H + damp I)^-1`.
    pub fn u_matrix(&self) -> &[f32] {
        &self.u
    }

    /// Whether the factor reorders columns by decreasing Hessian diagonal.
    pub fn is_act_order(&self) -> bool {
        self.perm.is_some()
    }

    /// Trailing block-GPTQ GEMM update:
    /// `work[r, c1..cols] -= err[r, 0..bw] @ U[c0..c1, c1..cols]`.
    pub(crate) fn gemm_sub_trailing_rows(
        &self,
        work: &mut [f32],
        err: &[f32],
        num_rows: usize,
        c0: usize,
        c1: usize,
    ) {
        gemm_sub_trailing(work, self.cols, err, &self.u, num_rows, c0, c1);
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

    /// Sweeps `num_rows` contiguous rows of width `cols` using blocked GPTQ
    /// (`BC = 128` columns), turning the trailing error propagation into a
    /// cache-friendly GEMM (`W[:, b1:] -= E @ U[b0..b1, b1:]`).
    ///
    /// Mathematically equivalent to calling [`Self::sweep_row`] on each row,
    /// differing only in floating-point summation order. `work` has length
    /// `num_rows * cols` and is consumed as working storage; `codes` has length
    /// `num_rows * code_stride` (`code_stride >= cols`), and `codes[r *
    /// code_stride + c]` receives row `r`, column `c`'s code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sweep_rows_blocked<C: Copy>(
        &self,
        work: &mut [f32],
        num_rows: usize,
        group: usize,
        code_stride: usize,
        mut fit: impl FnMut(usize, usize, &[f32]) -> f32,
        round: impl Fn(f32, f32) -> (C, f32),
        codes: &mut [C],
    ) {
        let cols = self.cols;
        if num_rows == 0 || cols == 0 {
            return;
        }
        debug_assert_eq!(work.len(), num_rows * cols);
        debug_assert!(code_stride >= cols);
        debug_assert!(codes.len() >= num_rows * code_stride);

        // Fall back to single-row sweeps when blocking cannot amortise `U`
        // streaming or when `group` does not divide / get divided by `BC`.
        const BC: usize = 128;
        let aligned_group = group != 0 && (BC.is_multiple_of(group) || group.is_multiple_of(BC));
        if num_rows == 1 || cols <= BC || !aligned_group {
            for r in 0..num_rows {
                let row = &mut work[r * cols..(r + 1) * cols];
                let dst = &mut codes[r * code_stride..r * code_stride + cols];
                self.sweep_row(row, group, |g, slice| fit(r, g, slice), &round, dst);
            }
            return;
        }

        let mut err_block = vec![0f32; num_rows * BC];

        if let Some(perm) = &self.perm {
            let groups = cols.div_ceil(group);
            let mut scales = vec![0f32; num_rows * groups];
            for r in 0..num_rows {
                let row = &work[r * cols..(r + 1) * cols];
                for g in 0..groups {
                    let c0 = g * group;
                    let c1 = (c0 + group).min(cols);
                    scales[r * groups + g] = fit(r, g, &row[c0..c1]);
                }
            }
            // Permute all rows into sweep order.
            let mut pwork = vec![0f32; num_rows * cols];
            for r in 0..num_rows {
                let src = &work[r * cols..(r + 1) * cols];
                let dst = &mut pwork[r * cols..(r + 1) * cols];
                for (k, &c) in perm.iter().enumerate() {
                    dst[k] = src[c];
                }
            }
            let mut b0 = 0usize;
            while b0 < cols {
                let b1 = (b0 + BC).min(cols);
                let bw = b1 - b0;
                for r in 0..num_rows {
                    let wrow = &mut pwork[r * cols..(r + 1) * cols];
                    let erow = &mut err_block[r * bw..(r + 1) * bw];
                    let crow = &mut codes[r * code_stride..r * code_stride + cols];
                    let srow = &scales[r * groups..(r + 1) * groups];
                    for k in b0..b1 {
                        let c = perm[k];
                        let (code, value) = round(wrow[k], srow[c / group]);
                        crow[c] = code;
                        let urow = &self.u[k * cols..(k + 1) * cols];
                        let e = (wrow[k] - value) / urow[k];
                        erow[k - b0] = e;
                        for (w, &uij) in wrow[k + 1..b1].iter_mut().zip(&urow[k + 1..b1]) {
                            *w -= e * uij;
                        }
                    }
                }
                if b1 < cols {
                    gemm_sub_trailing(
                        &mut pwork,
                        cols,
                        &err_block[..num_rows * bw],
                        &self.u,
                        num_rows,
                        b0,
                        b1,
                    );
                }
                b0 = b1;
            }
            return;
        }

        // Column-order blocked sweep.
        let mut cur_scale = vec![0f32; num_rows];
        let mut b0 = 0usize;
        while b0 < cols {
            let b1 = (b0 + BC).min(cols);
            let bw = b1 - b0;
            for r in 0..num_rows {
                let wrow = &mut work[r * cols..(r + 1) * cols];
                let erow = &mut err_block[r * bw..(r + 1) * bw];
                let crow = &mut codes[r * code_stride..r * code_stride + cols];
                for i in b0..b1 {
                    if i.is_multiple_of(group) {
                        let end = (i + group).min(cols);
                        cur_scale[r] = fit(r, i / group, &wrow[i..end]);
                    }
                    let (code, value) = round(wrow[i], cur_scale[r]);
                    crow[i] = code;
                    let urow = &self.u[i * cols..(i + 1) * cols];
                    let e = (wrow[i] - value) / urow[i];
                    erow[i - b0] = e;
                    for (w, &uij) in wrow[i + 1..b1].iter_mut().zip(&urow[i + 1..b1]) {
                        *w -= e * uij;
                    }
                }
            }
            if b1 < cols {
                gemm_sub_trailing(
                    work,
                    cols,
                    &err_block[..num_rows * bw],
                    &self.u,
                    num_rows,
                    b0,
                    b1,
                );
            }
            b0 = b1;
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

    /// Removes previously pushed rows `[n * cols]` from the running sum.
    /// Used when an aliased tensor diverges from its owner after sharing
    /// earlier rows, so the split keeps the exact shared prefix.
    pub fn unpush_batch(&mut self, rows: &[f32]) {
        if rows.is_empty() || self.cols == 0 {
            return;
        }
        debug_assert!(rows.len().is_multiple_of(self.cols));
        self.flush();
        let n = rows.len() / self.cols;
        self.rows = self.rows.saturating_sub(n as u64);
        self.fold_rows(rows, -1.0);
    }

    /// Folds the pending rows in: `sum[i][j] += sum_r x_r[i] x_r[j]`, with the
    /// rows transposed so every product runs over contiguous memory.
    fn flush(&mut self) {
        if self.pending.is_empty() || self.cols == 0 {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        self.fold_rows(&pending, 1.0);
        self.pending = pending;
        self.pending.clear();
    }

    fn fold_rows(&mut self, rows: &[f32], sign: f64) {
        let (cols, n) = (self.cols, rows.len() / self.cols.max(1));
        if n == 0 || cols == 0 {
            return;
        }
        let mut t = vec![0f64; cols * n];
        let mut b = vec![0f64; n * cols];
        let neg_sign = -sign;
        for (r, row) in rows.chunks_exact(cols).enumerate() {
            let b_row = &mut b[r * cols..(r + 1) * cols];
            for (c, &v) in row.iter().enumerate() {
                let vf = f64::from(v);
                t[c * n + r] = vf;
                b_row[c] = neg_sign * vf;
            }
        }
        syrk_sub_lower_f64(&mut self.sum, cols, 0, &t, &b, cols, n);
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
/// factor `L` (`a = L L^T`) using right-looking blocked panels (`NB = 64`)
/// with parallel trailing rank-`k` updates.
fn cholesky_lower_in_place(a: &mut [f64], n: usize) -> Result<()> {
    const NB: usize = 64;
    let mut k0 = 0usize;
    while k0 < n {
        let k1 = (k0 + NB).min(n);
        let kb = k1 - k0;

        // 1. Factor diagonal panel `a[k0..k1, k0..k1]`.
        for i in k0..k1 {
            let (done, rest) = a.split_at_mut(i * n);
            let row_i = &mut rest[..n];
            for j in k0..i {
                let row_j = &done[j * n..j * n + n];
                let s = dot(&row_i[k0..j], &row_j[k0..j]);
                row_i[j] = (row_i[j] - s) / row_j[j];
            }
            let s = dot(&row_i[k0..i], &row_i[k0..i]);
            let d = row_i[i] - s;
            if !(d > 0.0 && d.is_finite()) {
                return Err(McfError::InvalidInput(
                    "mcf: input statistics are not positive definite",
                ));
            }
            row_i[i] = d.sqrt();
        }

        if k1 == n {
            break;
        }

        // Copy diagonal panel `L_11` (`kb x kb`) for parallel panel solves.
        let mut l11 = vec![0f64; kb * kb];
        for i in 0..kb {
            l11[i * kb..i * kb + i + 1]
                .copy_from_slice(&a[(k0 + i) * n + k0..(k0 + i) * n + k0 + i + 1]);
        }

        // 2. Solve sub-diagonal panel `L_21 = A_21 L_11^{-T}` in parallel and
        //    stash a dense copy of `L_21` (`(n - k1) x kb`) for the update.
        let rem = n - k1;
        let mut l21 = vec![0f64; rem * kb];
        a[k1 * n..]
            .par_chunks_mut(n)
            .zip(l21.par_chunks_mut(kb))
            .for_each(|(row_i, p_i)| {
                for j in 0..kb {
                    let s = dot(&p_i[..j], &l11[j * kb..j * kb + j]);
                    let v = (row_i[k0 + j] - s) / l11[j * kb + j];
                    row_i[k0 + j] = v;
                    p_i[j] = v;
                }
            });

        // 3. Trailing symmetric rank-`kb` update: `A_22 -= L_21 L_21^T`, tiled
        //    into L2-resident `kb x 128` column panels with a 4x8 AVX2 FMA
        //    micro-kernel so `L_21` is reused across 64 rows per DRAM pass.
        let mut l21_t = vec![0f64; kb * rem];
        l21_t
            .par_chunks_mut(rem)
            .enumerate()
            .for_each(|(p, row_p)| {
                for (r, dst) in row_p.iter_mut().enumerate() {
                    *dst = l21[r * kb + p];
                }
            });
        syrk_sub_lower_f64(&mut a[k1 * n..], n, k1, &l21, &l21_t, rem, kb);

        k0 = k1;
    }
    Ok(())
}

struct CholeskyInput {
    a: Vec<f64>,
    diag: Vec<f32>,
    perm: Option<Vec<usize>>,
}

fn prepare_damped_cholesky_input(
    h: &[f32],
    cols: usize,
    damp: f64,
    act_order: bool,
) -> Result<CholeskyInput> {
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
    Ok(CholeskyInput { a, diag, perm })
}

fn finish_cholesky_factor(
    a: &mut [f64],
    cols: usize,
    diag: Vec<f32>,
    perm: Option<Vec<usize>>,
) -> Result<HessianFactor> {
    cholesky_lower_in_place(a, cols)?;
    let u = lower_inverse_to_reversed_u(a, cols);
    Ok(HessianFactor {
        cols,
        u,
        diag,
        perm,
    })
}

/// Computes `U[r][c] = L^{-1}[n-1-r][n-1-c]` (`0 <= r <= c < n`) directly into
/// the f32 output buffer in bounded column strips, avoiding a second `n x n`
/// f64 allocation alongside `l`.
///
/// Each 64-column strip is solved with a blocked row-panel GEMM + triangular
/// solve so every row of `l` is streamed once per 64 columns instead of once
/// per column.
fn lower_inverse_to_reversed_u(l: &[f64], n: usize) -> Vec<f32> {
    const STRIP: usize = 64;
    const PANEL: usize = 128;
    let mut u = vec![0f32; n * n];
    if n == 0 {
        return u;
    }
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + STRIP).min(n);
        let w = j1 - j0;
        let active = n - j0;
        // Row-major `x[row - j0, col - j0] = L^{-1}[row, col]` for `j0 <= row < n`.
        let mut x = vec![0f64; active * w];

        // 1. Invert the `w x w` lower-triangular diagonal block `L[j0..j1, j0..j1]`.
        for r in 0..w {
            let lrow = &l[(j0 + r) * n..];
            let (prev_x, cur_rest) = x.split_at_mut(r * w);
            let cur = &mut cur_rest[..w];
            for k in 0..r {
                let lik = lrow[j0 + k];
                axpy_sub_f64(&mut cur[..=k], lik, &prev_x[k * w..k * w + k + 1]);
            }
            let inv = 1.0 / lrow[j0 + r];
            scale_f64(&mut cur[..r], inv);
            cur[r] = inv;
        }

        // 2. Solve trailing row panels `i0..i1` below the diagonal block.
        let mut i0 = j1;
        while i0 < n {
            let i1 = (i0 + PANEL).min(n);
            let hb = i1 - i0;
            let k_len = i0 - j0;
            let (x_above, x_rest) = x.split_at_mut(k_len * w);
            let x_panel = &mut x_rest[..hb * w];

            // 2a. Blocked GEMM: `x_panel = -L[i0..i1, j0..i0] * x_above`.
            x_panel
                .par_chunks_mut(4 * w)
                .enumerate()
                .for_each(|(chunk_idx, out_rows)| {
                    let r_base = chunk_idx * 4;
                    let mr = out_rows.len() / w;
                    trsm_panel_neg_mul_f64(out_rows, l, n, i0 + r_base, mr, j0, k_len, x_above, w);
                });

            // 2b. Solve `L[i0..i1, i0..i1] * x_panel = x_panel` in place.
            for r in 0..hb {
                let lrow = &l[(i0 + r) * n..];
                let (prev_p, cur_rest) = x_panel.split_at_mut(r * w);
                let cur = &mut cur_rest[..w];
                for k in 0..r {
                    let lik = lrow[i0 + k];
                    axpy_sub_f64(cur, lik, &prev_p[k * w..(k + 1) * w]);
                }
                scale_f64(cur, 1.0 / lrow[i0 + r]);
            }
            i0 = i1;
        }

        // 3. Scatter strip into reversed upper-triangular `u` in parallel.
        u[..active * n]
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(r, u_row)| {
                let i_m = n - 1 - r;
                let x_row = &x[(i_m - j0) * w..(i_m - j0 + 1) * w];
                let cols_here = w.min(i_m - j0 + 1);
                for (k, &v) in x_row[..cols_here].iter().enumerate() {
                    u_row[n - 1 - (j0 + k)] = v as f32;
                }
            });
        j0 = j1;
    }
    u
}

/// `dst[j] -= a * src[j]` over `dst.len()`.
#[inline]
fn axpy_sub_f64(dst: &mut [f64], a: f64, src: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 4
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: avx2 + fma detected above; slices checked by caller.
        unsafe { avx2::axpy_sub_f64(dst, a, src) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d -= a * s;
    }
}

/// `dst[j] *= a` over `dst.len()`.
#[inline]
fn scale_f64(dst: &mut [f64], a: f64) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: avx2 detected above.
        unsafe { avx2::scale_f64(dst, a) };
        return;
    }
    for d in dst {
        *d *= a;
    }
}

/// Updates the lower triangle of `C[0..m, c_col_off..c_col_off+m]` in place:
/// `C[ri, c_col_off + rj] -= sum_{p=0..k} A[ri, p] * B[p, rj]` for `0 <= rj <= ri < m`.
fn syrk_sub_lower_f64(
    c: &mut [f64],
    c_stride: usize,
    c_col_off: usize,
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
) {
    const IB: usize = 64;
    const JB: usize = 128;
    if m == 0 || k == 0 {
        return;
    }
    assert!(c.len() >= m * c_stride && c_col_off + m <= c_stride);
    assert!(a.len() >= m * k && b.len() >= k * m);
    c[..m * c_stride]
        .par_chunks_mut(IB * c_stride)
        .enumerate()
        .for_each(|(strip_idx, strip)| {
            let ri0 = strip_idx * IB;
            let rows_here = strip.len() / c_stride;
            let mut jb = 0usize;
            while jb < ri0 + rows_here {
                let w_full = JB.min(m - jb);
                if jb + w_full <= ri0 {
                    let mut r = 0usize;
                    while r < rows_here {
                        let mr = (rows_here - r).min(4);
                        sub_panel_f64(
                            &mut strip[r * c_stride + c_col_off + jb..],
                            c_stride,
                            a,
                            k,
                            ri0 + r,
                            mr,
                            0,
                            k,
                            b,
                            m,
                            jb,
                            w_full,
                        );
                        r += mr;
                    }
                } else {
                    for r in 0..rows_here {
                        let ri = ri0 + r;
                        if ri < jb {
                            continue;
                        }
                        let col_end = (ri + 1).min(jb + w_full);
                        let w = col_end - jb;
                        sub_panel_f64(
                            &mut strip
                                [r * c_stride + c_col_off + jb..r * c_stride + c_col_off + col_end],
                            c_stride,
                            a,
                            k,
                            ri,
                            1,
                            0,
                            k,
                            b,
                            m,
                            jb,
                            w,
                        );
                    }
                }
                jb += JB;
            }
        });
}

/// `out[r, 0..w] -= sum_{k=0..k_len} a[(row0 + r) * a_stride + a_col0 + k] * b[k * b_stride + b_col0..]`
/// for `0 <= r < mr` (`1 <= mr <= 4`), where `out` has row stride `c_stride`.
#[allow(clippy::too_many_arguments)]
fn sub_panel_f64(
    out: &mut [f64],
    c_stride: usize,
    a: &[f64],
    a_stride: usize,
    row0: usize,
    mr: usize,
    a_col0: usize,
    k_len: usize,
    b: &[f64],
    b_stride: usize,
    b_col0: usize,
    w: usize,
) {
    if mr == 0 || k_len == 0 || w == 0 {
        return;
    }
    assert!(mr <= 4);
    assert!(out.len() >= (mr - 1) * c_stride + w);
    assert!((row0 + mr - 1) * a_stride + a_col0 + k_len <= a.len());
    assert!((k_len - 1) * b_stride + b_col0 + w <= b.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2 + fma detected above; bounds asserted above.
        unsafe {
            avx2::sub_panel_f64(
                out, c_stride, a, a_stride, row0, mr, a_col0, k_len, b, b_stride, b_col0, w,
            );
        }
        return;
    }
    for r in 0..mr {
        let arow = &a[(row0 + r) * a_stride + a_col0..(row0 + r) * a_stride + a_col0 + k_len];
        let orow = &mut out[r * c_stride..r * c_stride + w];
        for (k, &ak) in arow.iter().enumerate() {
            let brow = &b[k * b_stride + b_col0..k * b_stride + b_col0 + w];
            for (d, &bv) in orow.iter_mut().zip(brow) {
                *d -= ak * bv;
            }
        }
    }
}

/// `out[r, 0..w] = -sum_{k=0..k_len} l[(row0 + r) * n + j0 + k] * x[k * w..]`
/// for `0 <= r < mr` (where `1 <= mr <= 4`).
#[allow(clippy::too_many_arguments)]
fn trsm_panel_neg_mul_f64(
    out: &mut [f64],
    l: &[f64],
    n: usize,
    row0: usize,
    mr: usize,
    j0: usize,
    k_len: usize,
    x: &[f64],
    w: usize,
) {
    out[..mr * w].fill(0.0);
    sub_panel_f64(out, w, l, n, row0, mr, j0, k_len, x, w, 0, w);
}

/// Trailing blocked GPTQ GEMM update:
/// `work[r, j] -= sum_{k in b0..b1} err[r, k - b0] * u[k, j]`
/// for all `r in 0..num_rows` and `j in b1..cols`.
fn gemm_sub_trailing(
    work: &mut [f32],
    cols: usize,
    err: &[f32],
    u: &[f32],
    num_rows: usize,
    b0: usize,
    b1: usize,
) {
    let bw = b1 - b0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2 + fma detected above; slices checked by caller.
        unsafe {
            avx2::gemm_sub_trailing(work, cols, err, u, num_rows, b0, b1);
        }
        return;
    }
    for r in 0..num_rows {
        let wrow = &mut work[r * cols + b1..(r + 1) * cols];
        let erow = &err[r * bw..(r + 1) * bw];
        for (dk, &e) in erow.iter().enumerate() {
            let urow = &u[(b0 + dk) * cols + b1..(b0 + dk + 1) * cols];
            for (w, &uij) in wrow.iter_mut().zip(urow) {
                *w -= e * uij;
            }
        }
    }
}

/// Four independent accumulators, so the loop vectorises and pipelines.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2 + fma detected above.
        return unsafe { avx2::dot_f64(a, b) };
    }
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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        // SAFETY: caller has AVX2.
        unsafe {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let sum2 = _mm_add_pd(lo, hi);
            let hi64 = _mm_unpackhi_pd(sum2, sum2);
            _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut i = 0usize;
        // SAFETY: all loads stay within `n`.
        unsafe {
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            while i + 8 <= n {
                acc0 =
                    _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
                acc1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ap.add(i + 4)),
                    _mm256_loadu_pd(bp.add(i + 4)),
                    acc1,
                );
                i += 8;
            }
            if i + 4 <= n {
                acc0 =
                    _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
                i += 4;
            }
            let mut s = hsum_pd(_mm256_add_pd(acc0, acc1));
            while i < n {
                s += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_sub_f64(dst: &mut [f64], a: f64, src: &[f64]) {
        let n = dst.len().min(src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let mut i = 0usize;
        // SAFETY: all accesses stay within `n`.
        unsafe {
            let va = _mm256_set1_pd(a);
            while i + 8 <= n {
                let d0 = _mm256_loadu_pd(dp.add(i));
                let d1 = _mm256_loadu_pd(dp.add(i + 4));
                _mm256_storeu_pd(
                    dp.add(i),
                    _mm256_fnmadd_pd(va, _mm256_loadu_pd(sp.add(i)), d0),
                );
                _mm256_storeu_pd(
                    dp.add(i + 4),
                    _mm256_fnmadd_pd(va, _mm256_loadu_pd(sp.add(i + 4)), d1),
                );
                i += 8;
            }
            if i + 4 <= n {
                let d0 = _mm256_loadu_pd(dp.add(i));
                _mm256_storeu_pd(
                    dp.add(i),
                    _mm256_fnmadd_pd(va, _mm256_loadu_pd(sp.add(i)), d0),
                );
                i += 4;
            }
            while i < n {
                *dp.add(i) -= a * *sp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scale_f64(dst: &mut [f64], a: f64) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: all accesses stay within `n`.
        unsafe {
            let va = _mm256_set1_pd(a);
            while i + 8 <= n {
                _mm256_storeu_pd(dp.add(i), _mm256_mul_pd(_mm256_loadu_pd(dp.add(i)), va));
                _mm256_storeu_pd(
                    dp.add(i + 4),
                    _mm256_mul_pd(_mm256_loadu_pd(dp.add(i + 4)), va),
                );
                i += 8;
            }
            if i + 4 <= n {
                _mm256_storeu_pd(dp.add(i), _mm256_mul_pd(_mm256_loadu_pd(dp.add(i)), va));
                i += 4;
            }
            while i < n {
                *dp.add(i) *= a;
                i += 1;
            }
        }
    }

    /// 4-row x 8-col register-blocked AVX2 FMA kernel for `C -= A * B`
    /// with L1-sized `KB = 64` k-tiling so `A` and `B` blocks stay L1-resident.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sub_panel_f64(
        out: &mut [f64],
        c_stride: usize,
        a: &[f64],
        a_stride: usize,
        row0: usize,
        mr: usize,
        a_col0: usize,
        k_len: usize,
        b: &[f64],
        b_stride: usize,
        b_col0: usize,
        w: usize,
    ) {
        const KB: usize = 64;
        let op = out.as_mut_ptr();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: caller asserted `out`, `a`, and `b` bounds for `mr`, `k_len`, and `w`.
        unsafe {
            if mr == 4 {
                let a0 = ap.add(row0 * a_stride + a_col0);
                let a1 = ap.add((row0 + 1) * a_stride + a_col0);
                let a2 = ap.add((row0 + 2) * a_stride + a_col0);
                let a3 = ap.add((row0 + 3) * a_stride + a_col0);
                let (o0, o1, o2, o3) = (
                    op,
                    op.add(c_stride),
                    op.add(2 * c_stride),
                    op.add(3 * c_stride),
                );
                let mut k0 = 0usize;
                while k0 < k_len {
                    let k1 = (k0 + KB).min(k_len);
                    let mut c = 0usize;
                    while c + 8 <= w {
                        let mut c00 = _mm256_loadu_pd(o0.add(c));
                        let mut c01 = _mm256_loadu_pd(o0.add(c + 4));
                        let mut c10 = _mm256_loadu_pd(o1.add(c));
                        let mut c11 = _mm256_loadu_pd(o1.add(c + 4));
                        let mut c20 = _mm256_loadu_pd(o2.add(c));
                        let mut c21 = _mm256_loadu_pd(o2.add(c + 4));
                        let mut c30 = _mm256_loadu_pd(o3.add(c));
                        let mut c31 = _mm256_loadu_pd(o3.add(c + 4));
                        for k in k0..k1 {
                            let br = bp.add(k * b_stride + b_col0 + c);
                            let x0 = _mm256_loadu_pd(br);
                            let x1 = _mm256_loadu_pd(br.add(4));
                            let v0 = _mm256_set1_pd(*a0.add(k));
                            c00 = _mm256_fnmadd_pd(v0, x0, c00);
                            c01 = _mm256_fnmadd_pd(v0, x1, c01);
                            let v1 = _mm256_set1_pd(*a1.add(k));
                            c10 = _mm256_fnmadd_pd(v1, x0, c10);
                            c11 = _mm256_fnmadd_pd(v1, x1, c11);
                            let v2 = _mm256_set1_pd(*a2.add(k));
                            c20 = _mm256_fnmadd_pd(v2, x0, c20);
                            c21 = _mm256_fnmadd_pd(v2, x1, c21);
                            let v3 = _mm256_set1_pd(*a3.add(k));
                            c30 = _mm256_fnmadd_pd(v3, x0, c30);
                            c31 = _mm256_fnmadd_pd(v3, x1, c31);
                        }
                        _mm256_storeu_pd(o0.add(c), c00);
                        _mm256_storeu_pd(o0.add(c + 4), c01);
                        _mm256_storeu_pd(o1.add(c), c10);
                        _mm256_storeu_pd(o1.add(c + 4), c11);
                        _mm256_storeu_pd(o2.add(c), c20);
                        _mm256_storeu_pd(o2.add(c + 4), c21);
                        _mm256_storeu_pd(o3.add(c), c30);
                        _mm256_storeu_pd(o3.add(c + 4), c31);
                        c += 8;
                    }
                    if c + 4 <= w {
                        let mut c00 = _mm256_loadu_pd(o0.add(c));
                        let mut c10 = _mm256_loadu_pd(o1.add(c));
                        let mut c20 = _mm256_loadu_pd(o2.add(c));
                        let mut c30 = _mm256_loadu_pd(o3.add(c));
                        for k in k0..k1 {
                            let x0 = _mm256_loadu_pd(bp.add(k * b_stride + b_col0 + c));
                            c00 = _mm256_fnmadd_pd(_mm256_set1_pd(*a0.add(k)), x0, c00);
                            c10 = _mm256_fnmadd_pd(_mm256_set1_pd(*a1.add(k)), x0, c10);
                            c20 = _mm256_fnmadd_pd(_mm256_set1_pd(*a2.add(k)), x0, c20);
                            c30 = _mm256_fnmadd_pd(_mm256_set1_pd(*a3.add(k)), x0, c30);
                        }
                        _mm256_storeu_pd(o0.add(c), c00);
                        _mm256_storeu_pd(o1.add(c), c10);
                        _mm256_storeu_pd(o2.add(c), c20);
                        _mm256_storeu_pd(o3.add(c), c30);
                        c += 4;
                    }
                    while c < w {
                        let (mut s0, mut s1, mut s2, mut s3) =
                            (*o0.add(c), *o1.add(c), *o2.add(c), *o3.add(c));
                        for k in k0..k1 {
                            let xv = *bp.add(k * b_stride + b_col0 + c);
                            s0 -= *a0.add(k) * xv;
                            s1 -= *a1.add(k) * xv;
                            s2 -= *a2.add(k) * xv;
                            s3 -= *a3.add(k) * xv;
                        }
                        *o0.add(c) = s0;
                        *o1.add(c) = s1;
                        *o2.add(c) = s2;
                        *o3.add(c) = s3;
                        c += 1;
                    }
                    k0 = k1;
                }
            } else {
                let mut k0 = 0usize;
                while k0 < k_len {
                    let k1 = (k0 + KB).min(k_len);
                    for r in 0..mr {
                        let ar = ap.add((row0 + r) * a_stride + a_col0);
                        let orow = op.add(r * c_stride);
                        let mut c = 0usize;
                        while c + 8 <= w {
                            let mut c0 = _mm256_loadu_pd(orow.add(c));
                            let mut c1 = _mm256_loadu_pd(orow.add(c + 4));
                            for k in k0..k1 {
                                let br = bp.add(k * b_stride + b_col0 + c);
                                let v = _mm256_set1_pd(*ar.add(k));
                                c0 = _mm256_fnmadd_pd(v, _mm256_loadu_pd(br), c0);
                                c1 = _mm256_fnmadd_pd(v, _mm256_loadu_pd(br.add(4)), c1);
                            }
                            _mm256_storeu_pd(orow.add(c), c0);
                            _mm256_storeu_pd(orow.add(c + 4), c1);
                            c += 8;
                        }
                        if c + 4 <= w {
                            let mut c0 = _mm256_loadu_pd(orow.add(c));
                            for k in k0..k1 {
                                let v = _mm256_set1_pd(*ar.add(k));
                                c0 = _mm256_fnmadd_pd(
                                    v,
                                    _mm256_loadu_pd(bp.add(k * b_stride + b_col0 + c)),
                                    c0,
                                );
                            }
                            _mm256_storeu_pd(orow.add(c), c0);
                            c += 4;
                        }
                        while c < w {
                            let mut s = *orow.add(c);
                            for k in k0..k1 {
                                s -= *ar.add(k) * *bp.add(k * b_stride + b_col0 + c);
                            }
                            *orow.add(c) = s;
                            c += 1;
                        }
                    }
                    k0 = k1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gemm_sub_trailing(
        work: &mut [f32],
        cols: usize,
        err: &[f32],
        u: &[f32],
        num_rows: usize,
        b0: usize,
        b1: usize,
    ) {
        let bw = b1 - b0;
        let wp = work.as_mut_ptr();
        let ep = err.as_ptr();
        let up = u.as_ptr();
        // Tile 4 rows x 16 trailing columns at a time so each `u` vector is
        // reused across 4 rows in registers.
        // SAFETY: indices stay inside `work[..num_rows*cols]`, `err[..num_rows*bw]`, `u[..cols*cols]`.
        unsafe {
            let mut r = 0usize;
            while r + 4 <= num_rows {
                let (w0, w1, w2, w3) = (
                    wp.add(r * cols),
                    wp.add((r + 1) * cols),
                    wp.add((r + 2) * cols),
                    wp.add((r + 3) * cols),
                );
                let (e0, e1, e2, e3) = (
                    ep.add(r * bw),
                    ep.add((r + 1) * bw),
                    ep.add((r + 2) * bw),
                    ep.add((r + 3) * bw),
                );
                let mut j = b1;
                while j + 16 <= cols {
                    let mut a00 = _mm256_loadu_ps(w0.add(j));
                    let mut a01 = _mm256_loadu_ps(w0.add(j + 8));
                    let mut a10 = _mm256_loadu_ps(w1.add(j));
                    let mut a11 = _mm256_loadu_ps(w1.add(j + 8));
                    let mut a20 = _mm256_loadu_ps(w2.add(j));
                    let mut a21 = _mm256_loadu_ps(w2.add(j + 8));
                    let mut a30 = _mm256_loadu_ps(w3.add(j));
                    let mut a31 = _mm256_loadu_ps(w3.add(j + 8));
                    for dk in 0..bw {
                        let urow = up.add((b0 + dk) * cols + j);
                        let u0 = _mm256_loadu_ps(urow);
                        let u1 = _mm256_loadu_ps(urow.add(8));
                        let b_e0 = _mm256_set1_ps(*e0.add(dk));
                        a00 = _mm256_fnmadd_ps(b_e0, u0, a00);
                        a01 = _mm256_fnmadd_ps(b_e0, u1, a01);
                        let b_e1 = _mm256_set1_ps(*e1.add(dk));
                        a10 = _mm256_fnmadd_ps(b_e1, u0, a10);
                        a11 = _mm256_fnmadd_ps(b_e1, u1, a11);
                        let b_e2 = _mm256_set1_ps(*e2.add(dk));
                        a20 = _mm256_fnmadd_ps(b_e2, u0, a20);
                        a21 = _mm256_fnmadd_ps(b_e2, u1, a21);
                        let b_e3 = _mm256_set1_ps(*e3.add(dk));
                        a30 = _mm256_fnmadd_ps(b_e3, u0, a30);
                        a31 = _mm256_fnmadd_ps(b_e3, u1, a31);
                    }
                    _mm256_storeu_ps(w0.add(j), a00);
                    _mm256_storeu_ps(w0.add(j + 8), a01);
                    _mm256_storeu_ps(w1.add(j), a10);
                    _mm256_storeu_ps(w1.add(j + 8), a11);
                    _mm256_storeu_ps(w2.add(j), a20);
                    _mm256_storeu_ps(w2.add(j + 8), a21);
                    _mm256_storeu_ps(w3.add(j), a30);
                    _mm256_storeu_ps(w3.add(j + 8), a31);
                    j += 16;
                }
                while j < cols {
                    let (mut s0, mut s1, mut s2, mut s3) =
                        (*w0.add(j), *w1.add(j), *w2.add(j), *w3.add(j));
                    for dk in 0..bw {
                        let uv = *up.add((b0 + dk) * cols + j);
                        s0 -= *e0.add(dk) * uv;
                        s1 -= *e1.add(dk) * uv;
                        s2 -= *e2.add(dk) * uv;
                        s3 -= *e3.add(dk) * uv;
                    }
                    *w0.add(j) = s0;
                    *w1.add(j) = s1;
                    *w2.add(j) = s2;
                    *w3.add(j) = s3;
                    j += 1;
                }
                r += 4;
            }
            while r < num_rows {
                let wr = wp.add(r * cols);
                let er = ep.add(r * bw);
                let mut j = b1;
                while j + 8 <= cols {
                    let mut a0 = _mm256_loadu_ps(wr.add(j));
                    for dk in 0..bw {
                        let u0 = _mm256_loadu_ps(up.add((b0 + dk) * cols + j));
                        a0 = _mm256_fnmadd_ps(_mm256_set1_ps(*er.add(dk)), u0, a0);
                    }
                    _mm256_storeu_ps(wr.add(j), a0);
                    j += 8;
                }
                while j < cols {
                    let mut s = *wr.add(j);
                    for dk in 0..bw {
                        s -= *er.add(dk) * *up.add((b0 + dk) * cols + j);
                    }
                    *wr.add(j) = s;
                    j += 1;
                }
                r += 1;
            }
        }
    }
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

    #[test]
    fn blocked_cholesky_and_sweep_match_reference_above_block_size() {
        // Width > NB (64) and > BC (128), plus odd tail not divisible by 16.
        let (rows, cols, samples) = (17, 293, 300);
        let x = activations(samples, cols);
        let mut sm = SecondMoment::new(cols);
        for r in x.chunks_exact(cols) {
            sm.push(r);
        }
        let h_sm = sm.mean();
        let h_ref = hessian(&x, samples, cols);
        let max_h_diff = h_sm
            .iter()
            .zip(&h_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_h_diff < 1e-6,
            "SecondMoment::mean diverged by {max_h_diff}"
        );

        let w: Vec<f32> = (0..rows * cols)
            .map(|k| {
                let t = ((k as u64).wrapping_mul(2_246_822_519) % 10_007) as f32 / 10_007.0 - 0.5;
                t * 3.5
            })
            .collect();

        for act_order in [false, true] {
            let f = HessianFactor::from_hessian(&h_sm, cols, DEFAULT_DAMP, act_order).unwrap();
            // Verify inverse identity on the multi-panel factor (`cols = 293 > 4 * 64`).
            let mut max_id_err = 0f64;
            let col = |k: usize| f.perm.as_ref().map_or(k, |p| p[k]);
            let mean = (0..cols)
                .map(|i| f64::from(h_sm[i * cols + i]))
                .sum::<f64>()
                / cols as f64;
            // Check 16 sampled rows of (U^T U H_damped) against I.
            for i in (0..cols).step_by(19) {
                // First compute row `i` of `H_inv = U^T U`.
                let mut hinv_i = vec![0f64; cols];
                for t in 0..=i {
                    let uti = f64::from(f.u[t * cols + i]);
                    for (k, slot) in hinv_i.iter_mut().enumerate().skip(t) {
                        *slot += uti * f64::from(f.u[t * cols + k]);
                    }
                }
                for j in (0..cols).step_by(19) {
                    let mut s = 0f64;
                    for (k, &hik) in hinv_i.iter().enumerate() {
                        let hk = f64::from(h_sm[col(k) * cols + col(j)])
                            + if k == j { DEFAULT_DAMP * mean } else { 0.0 };
                        s += hik * hk;
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    max_id_err = max_id_err.max((s - want).abs());
                }
            }
            assert!(
                max_id_err < 1e-3,
                "blocked Cholesky act_order={act_order} off identity by {max_id_err}"
            );

            // Compare blocked sweep vs single-row reference sweep.
            let group = 64usize;
            let fit = |slice: &[f32]| -> f32 {
                let amax = slice.iter().map(|v| v.abs()).fold(0f32, f32::max);
                if amax == 0.0 { 0.0 } else { amax / 7.0 }
            };
            let round = |v: f32, s: f32| -> (i8, f32) {
                if s == 0.0 {
                    return (0, 0.0);
                }
                let q = (v / s).round().clamp(-7.0, 7.0) as i8;
                (q, f32::from(q) * s)
            };

            let mut work_ref = w.clone();
            let mut codes_ref = vec![0i8; rows * cols];
            let mut scales_ref = vec![0f32; rows * cols.div_ceil(group)];
            for r in 0..rows {
                let groups = cols.div_ceil(group);
                f.sweep_row(
                    &mut work_ref[r * cols..(r + 1) * cols],
                    group,
                    |g, slice| {
                        let s = fit(slice);
                        scales_ref[r * groups + g] = s;
                        s
                    },
                    round,
                    &mut codes_ref[r * cols..(r + 1) * cols],
                );
            }

            let mut work_blk = w.clone();
            let mut codes_blk = vec![0i8; rows * cols];
            let mut scales_blk = vec![0f32; rows * cols.div_ceil(group)];
            let groups = cols.div_ceil(group);
            f.sweep_rows_blocked(
                &mut work_blk,
                rows,
                group,
                cols,
                |r, g, slice| {
                    let s = fit(slice);
                    scales_blk[r * groups + g] = s;
                    s
                },
                round,
                &mut codes_blk,
            );

            let mut q_ref = vec![0f32; rows * cols];
            let mut q_blk = vec![0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    q_ref[r * cols + c] =
                        f32::from(codes_ref[r * cols + c]) * scales_ref[r * groups + c / group];
                    q_blk[r * cols + c] =
                        f32::from(codes_blk[r * cols + c]) * scales_blk[r * groups + c / group];
                }
            }
            let e_ref = output_error(&w, &q_ref, &x, rows, cols);
            let e_blk = output_error(&w, &q_blk, &x, rows, cols);
            assert!(
                (e_blk - e_ref).abs() < 1e-4,
                "blocked vs ref output error diverged (act_order={act_order}): blk={e_blk:.6} vs ref={e_ref:.6}"
            );
        }
    }

    #[test]
    fn from_second_moment_matches_from_hessian() {
        let (cols, samples) = (192, 260);
        let x = activations(samples, cols);
        let mut sm_ref = SecondMoment::new(cols);
        for row in x.chunks_exact(cols) {
            sm_ref.push(row);
        }
        let h = sm_ref.mean();
        for act_order in [false, true] {
            let mut sm = SecondMoment::new(cols);
            for row in x.chunks_exact(cols) {
                sm.push(row);
            }
            let f_direct = HessianFactor::from_second_moment(sm, DEFAULT_DAMP, act_order).unwrap();
            let f_ref = HessianFactor::from_hessian(&h, cols, DEFAULT_DAMP, act_order).unwrap();
            let f_owned =
                HessianFactor::from_hessian_owned(h.clone(), cols, DEFAULT_DAMP, act_order)
                    .unwrap();
            assert_eq!(f_ref.u, f_owned.u);
            assert_eq!(f_ref.diag, f_owned.diag);
            assert_eq!(f_ref.perm, f_owned.perm);
            assert_eq!(f_direct.diag, f_ref.diag);
            assert_eq!(f_direct.perm, f_ref.perm);
            let max_diff = f_direct
                .u
                .iter()
                .zip(&f_ref.u)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "from_second_moment diverged from from_hessian (act_order={act_order}): max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn blocked_lower_inverse_satisfies_identity_across_ragged_sizes() {
        for n in [1usize, 7, 63, 64, 65, 129, 257] {
            let mut l = vec![0f64; n * n];
            for i in 0..n {
                for j in 0..i {
                    l[i * n + j] = (((i * 31 + j * 17) % 19) as f64 - 9.0) * 0.02;
                }
                l[i * n + i] = 2.0 + (i % 7) as f64 * 0.15;
            }
            let u = lower_inverse_to_reversed_u(&l, n);
            let mut max_err = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let mut sum = 0.0f64;
                    for k in j..=i {
                        let linv_kj = f64::from(u[(n - 1 - k) * n + (n - 1 - j)]);
                        sum += l[i * n + k] * linv_kj;
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    max_err = max_err.max((sum - want).abs());
                }
            }
            assert!(
                max_err < 1e-5,
                "blocked lower_inverse failed L * L^-1 = I for n={n}: max_err={max_err}"
            );
        }
    }
}
