//! Tiled/packed GEMM.
//!
//! [`gemm_par`] is the `GemmPar` entry point; [`gemm_par_wt`] is `GemmParWT`,
//! which computes `C = alpha * A * Wᵀ + beta * C` for the weight layout every
//! projection uses.
//!
//! The per-output floating-point order is preserved. For one output
//! element, every SIMD kernel accumulates `c = fma(b, a, c)` over k in
//! ascending order; the trailing columns of a tile (fewer than eight) use
//! separate multiply and add. The scalar tails are not fused. The
//! register-blocked 6x16 micro-kernel runs over the same outputs as a
//! single-row four-accumulator pass, which changes only which independent
//! outputs share a pass.
//!
//! # Preserved unpacked 32-column offset defect
//!
//! The unpacked 32-column block updates read the B tile's 32-column chunk at
//! `kk*Stride + j` instead of `kk*Stride + j0 + j`. For the second and later
//! column tiles (`j0 > 0`) that reads columns `[0, 32)` instead of
//! `[j0, j0+32)`. The packed kernel does not have this defect. Serial
//! `gemm_par` (`workers <= 1`) takes the unpacked kernel with an empty pack
//! buffer, so its result can differ from the parallel call, which packs and
//! takes the packed path. Both paths are preserved for compatibility.
//!
//! `GemmPar` never sets `GemmConfig::b_transposed`; `GemmParWT` is the
//! transposed entry. `gemm_par` ignores that flag (no runtime caller sets it).

use crate::{cpu, parallel};
use mcf::{DType, bf16_to_f32, fp16_to_f32};
use rayon::prelude::*;

/// Default tile sizes (tuned for 256³).
pub const DEFAULT_TILE_M: usize = 32;
pub const DEFAULT_TILE_N: usize = 32;
pub const DEFAULT_TILE_K: usize = 16;
pub const MAX_TILE_M: usize = 64;
pub const MAX_TILE_N: usize = 64;
pub const MAX_TILE_K: usize = 64;

/// A row-major f32 matrix view (the `Mat` fields the GEMM reads).
#[derive(Clone, Copy, Debug)]
pub struct MatRef<'a> {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub data: &'a [f32],
}

/// A row-major f32 matrix view for the output.
#[derive(Debug)]
pub struct MatMut<'a> {
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub data: &'a mut [f32],
}

/// Runtime-configurable tiling parameters (`TilingConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilingConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
}

impl TilingConfig {
    pub fn to_gemm_config(self) -> GemmConfig {
        GemmConfig {
            tile_m: self.tile_m,
            tile_n: self.tile_n,
            tile_k: self.tile_k,
            use_simd: true,
            use_packed_b: true,
            b_transposed: false,
        }
    }
}

/// Tiling plus execution flags (`GemmConfig`). `use_simd` and `use_packed_b`
/// are carried in the config struct; the kernels dispatch on the host ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub use_simd: bool,
    pub use_packed_b: bool,
    pub b_transposed: bool,
}

fn env_tile(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// `DefaultTilingConfig`: defaults with `MANTLE_TILE_M/N/K` overrides.
pub fn default_tiling_config() -> TilingConfig {
    TilingConfig {
        tile_m: env_tile("MANTLE_TILE_M").unwrap_or(DEFAULT_TILE_M),
        tile_n: env_tile("MANTLE_TILE_N").unwrap_or(DEFAULT_TILE_N),
        tile_k: env_tile("MANTLE_TILE_K").unwrap_or(DEFAULT_TILE_K),
    }
}

/// `DefaultGemmConfig`.
pub fn default_gemm_config() -> GemmConfig {
    default_tiling_config().to_gemm_config()
}

/// `SelectGemmConfig`: raises `tile_k` for wider inner dimensions, then clamps
/// every tile to `[1, maxTile*]`.
pub fn select_gemm_config(_m: usize, k: usize, _n: usize) -> GemmConfig {
    let mut cfg = default_gemm_config();
    cfg.tile_k = if k >= 192 {
        32
    } else if k >= 96 {
        24
    } else {
        cfg.tile_k
    };
    cfg.tile_m = clamp_tile(cfg.tile_m, MAX_TILE_M);
    cfg.tile_n = clamp_tile(cfg.tile_n, MAX_TILE_N);
    cfg.tile_k = clamp_tile(cfg.tile_k, MAX_TILE_K);
    cfg
}

fn clamp_tile(v: usize, max: usize) -> usize {
    v.clamp(1, max)
}

fn check_mat(data: &[f32], rows: usize, cols: usize, stride: usize, what: &str) {
    assert!(stride >= cols, "{what}: stride shorter than cols");
    if rows == 0 || cols == 0 {
        return;
    }
    let needed = (rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(cols))
        .unwrap_or_else(|| panic!("{what}: dimensions overflow"));
    assert!(
        data.len() >= needed,
        "{what}: buffer holds {} elements, need {needed}",
        data.len()
    );
}

fn check_tiles(cfg: &GemmConfig) {
    assert!(
        cfg.tile_m > 0 && cfg.tile_n > 0 && cfg.tile_k > 0,
        "gemm: tile dimensions must be positive"
    );
    assert!(
        cfg.tile_m <= MAX_TILE_M && cfg.tile_n <= MAX_TILE_N && cfg.tile_k <= MAX_TILE_K,
        "gemm: tile exceeds max tile size"
    );
}

/// `GemmPar`: `C = alpha*A*B + beta*C`, blocked and parallel over output rows.
///
/// `workers <= 0` uses the current rayon thread count. Serial calls
/// (`workers <= 1`) take the unpacked kernel, including the
/// 32-column defect described in the module docs.
///
/// # Panics
///
/// Panics with `"gemm: dimension mismatch"` on bad shapes.
/// Additionally panics on tile sizes outside `1..=64` and on short buffers.
pub fn gemm_par(
    cfg: GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    alpha: f32,
    beta: f32,
    workers: isize,
) {
    assert!(
        a.cols == b.rows && c.rows == a.rows && c.cols == b.cols,
        "gemm: dimension mismatch"
    );
    if c.rows == 0 || c.cols == 0 {
        return;
    }
    check_tiles(&cfg);
    check_mat(a.data, a.rows, a.cols, a.stride, "gemm A");
    check_mat(b.data, b.rows, b.cols, b.stride, "gemm B");
    check_mat(c.data, c.rows, c.cols, c.stride, "gemm C");

    let mut workers = if workers <= 0 {
        parallel_workers()
    } else {
        workers as usize
    };
    workers = workers.min(c.rows);
    if workers <= 1 {
        // Serial path uses an empty pack buffer, selecting the unpacked kernel.
        let mut empty: [f32; 0] = [];
        gemm_range_rows(&cfg, c, a, b, alpha, beta, 0, &mut empty);
        return;
    }
    parallel::init();
    workers = workers.min(rayon::current_num_threads().max(1));
    if workers <= 1 {
        let mut empty: [f32; 0] = [];
        gemm_range_rows(&cfg, c, a, b, alpha, beta, 0, &mut empty);
        return;
    }

    let chunk = c.rows.div_ceil(workers);
    let ranges: Vec<(usize, usize)> = (0..c.rows)
        .step_by(chunk)
        .map(|rs| (rs, (rs + chunk).min(c.rows)))
        .collect();
    let cols = c.cols;
    let stride = c.stride;
    let parts: Vec<Vec<f32>> = ranges
        .par_iter()
        .map(|&(rs, re)| {
            let width = re - rs;
            let mut buf = vec![0.0f32; width * cols];
            for (local, row) in (rs..re).enumerate() {
                buf[local * cols..(local + 1) * cols]
                    .copy_from_slice(&c.data[row * stride..row * stride + cols]);
            }
            let mut local_c = MatMut {
                rows: width,
                cols,
                stride: cols,
                data: &mut buf,
            };
            let mut pack_b = vec![0.0f32; MAX_TILE_K * MAX_TILE_N];
            gemm_range_rows(&cfg, &mut local_c, a, b, alpha, beta, rs, &mut pack_b);
            buf
        })
        .collect();
    copy_back(c, &ranges, &parts, cols, stride);
}

fn copy_back(
    c: &mut MatMut<'_>,
    ranges: &[(usize, usize)],
    parts: &[Vec<f32>],
    cols: usize,
    stride: usize,
) {
    for (&(rs, re), buf) in ranges.iter().zip(parts) {
        for (local, row) in (rs..re).enumerate() {
            c.data[row * stride..row * stride + cols]
                .copy_from_slice(&buf[local * cols..(local + 1) * cols]);
        }
    }
}

fn parallel_workers() -> usize {
    parallel::init();
    rayon::current_num_threads().max(1)
}

fn normalize_workers(workers: isize, tiles: usize) -> usize {
    let requested = if workers <= 0 {
        parallel_workers()
    } else {
        workers as usize
    };
    requested.min(tiles).min(parallel_workers()).max(1)
}

/// Writes weight rows `[0, c.rows)`; `row_base` is the corresponding first A
/// row.
#[allow(clippy::too_many_arguments)]
fn gemm_range_rows(
    cfg: &GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    alpha: f32,
    beta: f32,
    row_base: usize,
    pack_b: &mut [f32],
) {
    if alpha == 1.0 && beta == 0.0 {
        gemm_alpha1_beta0(cfg, c, a, b, row_base, pack_b);
        return;
    }

    if beta == 0.0 {
        for i in 0..c.rows {
            c.data[i * c.stride..i * c.stride + c.cols].fill(0.0);
        }
    } else if beta != 1.0 {
        for i in 0..c.rows {
            let row = &mut c.data[i * c.stride..i * c.stride + c.cols];
            for v in row.iter_mut() {
                *v *= beta;
            }
        }
    }

    let tm = cfg.tile_m;
    let tn = cfg.tile_n;
    let tk = cfg.tile_k;
    let n = b.cols;
    let k = a.cols;
    for i0 in (0..c.rows).step_by(tm) {
        let i_max = (i0 + tm).min(c.rows);
        for k0 in (0..k).step_by(tk) {
            let k_max = (k0 + tk).min(k);
            for j0 in (0..n).step_by(tn) {
                let j_max = (j0 + tn).min(n);
                block_update_generic(c, a, b, alpha, row_base, i0, i_max, j0, j_max, k0, k_max);
            }
        }
    }
}

fn gemm_alpha1_beta0(
    cfg: &GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    row_base: usize,
    pack_b: &mut [f32],
) {
    let tm = cfg.tile_m;
    let tn = cfg.tile_n;
    let tk = cfg.tile_k;
    let avx2 = cpu::features().avx2;

    if avx2 && pack_b.len() >= tk * tn {
        // Packed path (parallel workers).
        for i in 0..c.rows {
            c.data[i * c.stride..i * c.stride + c.cols].fill(0.0);
        }
        let n = b.cols;
        let k = a.cols;
        for k0 in (0..k).step_by(tk) {
            let k_max = (k0 + tk).min(k);
            let k_inner = k_max - k0;
            for j0 in (0..n).step_by(tn) {
                let j_max = (j0 + tn).min(n);
                let width = j_max - j0;
                if pack_b.len() < k_inner * width {
                    for i0 in (0..c.rows).step_by(tm) {
                        let i_max = (i0 + tm).min(c.rows);
                        block_update_alpha1(c, a, b, row_base, i0, i_max, j0, j_max, k0, k_max);
                    }
                    continue;
                }
                pack_b_tile(pack_b, b, k0, k_max, j0, j_max);
                for i0 in (0..c.rows).step_by(tm) {
                    let i_max = (i0 + tm).min(c.rows);
                    block_update_alpha1_packed(
                        c, a, pack_b, 0, row_base, i0, i_max, j0, width, k0, k_inner,
                    );
                }
            }
        }
        return;
    }

    // Unpacked path (serial call uses an empty pack buffer).
    for i in 0..c.rows {
        c.data[i * c.stride..i * c.stride + c.cols].fill(0.0);
    }
    let n = b.cols;
    let k = a.cols;
    for i0 in (0..c.rows).step_by(tm) {
        let i_max = (i0 + tm).min(c.rows);
        for k0 in (0..k).step_by(tk) {
            let k_max = (k0 + tk).min(k);
            for j0 in (0..n).step_by(tn) {
                let j_max = (j0 + tn).min(n);
                block_update_alpha1(c, a, b, row_base, i0, i_max, j0, j_max, k0, k_max);
            }
        }
    }
}

/// `packBTile`: `dst[kk*width+jj] = B[k0+kk, j0+jj]`.
fn pack_b_tile(dst: &mut [f32], b: &MatRef<'_>, k0: usize, k_max: usize, j0: usize, j_max: usize) {
    let width = j_max - j0;
    let k_inner = k_max - k0;
    if width == 0 || k_inner == 0 {
        return;
    }
    assert!(
        width <= MAX_TILE_N && k_inner <= MAX_TILE_K,
        "packBTile exceeds max tile size"
    );
    for kk in 0..k_inner {
        let src = (k0 + kk) * b.stride + j0;
        dst[kk * width..(kk + 1) * width].copy_from_slice(&b.data[src..src + width]);
    }
}

#[allow(clippy::too_many_arguments)]
fn block_update_scalar(
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    alpha: f32,
    row_base: usize,
    i0: usize,
    i_max: usize,
    j0: usize,
    j_max: usize,
    k0: usize,
    k_max: usize,
) {
    let width = j_max - j0;
    for i in i0..i_max {
        let a_row = (row_base + i) * a.stride;
        let c_off = i * c.stride + j0;
        for kk in k0..k_max {
            let aik = a.data[a_row + kk] * alpha;
            let b_off = kk * b.stride + j0;
            for j in 0..width {
                c.data[c_off + j] += aik * b.data[b_off + j];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn block_update_generic(
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    alpha: f32,
    row_base: usize,
    i0: usize,
    i_max: usize,
    j0: usize,
    j_max: usize,
    k0: usize,
    k_max: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: avx2 detected; all slices below are bounds-checked
            // before the intrinsic loads.
            unsafe {
                avx2::update_generic(c, a, b, alpha, row_base, i0, i_max, j0, j_max, k0, k_max);
            }
            return;
        }
    }
    block_update_scalar(c, a, b, alpha, row_base, i0, i_max, j0, j_max, k0, k_max);
}

#[allow(clippy::too_many_arguments)]
fn block_update_alpha1(
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    b: &MatRef<'_>,
    row_base: usize,
    i0: usize,
    i_max: usize,
    j0: usize,
    j_max: usize,
    k0: usize,
    k_max: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: avx2 detected; slices bounds-checked before loads.
            unsafe {
                avx2::update_alpha1(c, a, b, row_base, i0, i_max, j0, j_max, k0, k_max);
            }
            return;
        }
    }
    block_update_scalar(c, a, b, 1.0, row_base, i0, i_max, j0, j_max, k0, k_max);
}

#[allow(clippy::too_many_arguments)]
fn block_update_alpha1_packed(
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    pack_b: &[f32],
    c_col_base: usize,
    row_base: usize,
    i0: usize,
    i_max: usize,
    j0: usize,
    width: usize,
    k0: usize,
    k_inner: usize,
) {
    if width == 0 || k_inner == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::features().avx2 {
            // SAFETY: avx2 detected; pack_b holds k_inner*width values and
            // the columns are bounds-checked before loads.
            unsafe {
                avx2::update_alpha1_packed(
                    c, a, pack_b, c_col_base, row_base, i0, i_max, j0, width, k0, k_inner,
                );
            }
            return;
        }
    }
    for i in i0..i_max {
        let a_row = (row_base + i) * a.stride;
        let c_off = i * c.stride + (j0 - c_col_base);
        for j in 0..width {
            for kk in 0..k_inner {
                let aik = a.data[a_row + k0 + kk];
                c.data[c_off + j] += aik * pack_b[kk * width + j];
            }
        }
    }
}

// --- GEMM with a transposed weight operand (GemmParWT) ----------------------

/// Persistent column-tile-packed `f32` weight panels for [`gemm_par_wt`].
///
/// Stores a `[rows, cols]` weight matrix pre-widened and transposed into
/// contiguous `[cols, width]` strips for each `tile_n`-wide column panel:
/// `data[j0 * cols + k * width + jj] == W[j0 + jj, k]` where
/// `width = tile_n.min(rows - j0)`. Because each strip is contiguous along `k`,
/// every `(j0, k0)` tile is a direct subslice for any `tile_k`, bit-identical
/// to `pack_b_tile_wt` without per-call widening or transpose.
#[derive(Clone, Debug)]
pub struct PackedWeightF32 {
    pub rows: usize,
    pub cols: usize,
    pub tile_n: usize,
    pub data: Vec<f32>,
}

impl PackedWeightF32 {
    /// Pack a BF16 `[rows, cols]` row-major weight matrix (row stride `stride`)
    /// into persistent `f32` column panels for `tile_n`.
    pub fn from_bf16(rows: usize, cols: usize, stride: usize, raw: &[u8], tile_n: usize) -> Self {
        assert!(
            tile_n > 0 && tile_n <= MAX_TILE_N,
            "gemm: packed tile_n {tile_n} out of range 1..={MAX_TILE_N}"
        );
        assert!(stride >= cols, "gemm: packed BF16 stride shorter than cols");
        if rows == 0 || cols == 0 {
            return Self {
                rows,
                cols,
                tile_n,
                data: Vec::new(),
            };
        }
        let need_bytes = ((rows - 1) * stride + cols) * 2;
        assert!(
            raw.len() >= need_bytes,
            "gemm: packed BF16 buffer holds {} bytes, need {need_bytes}",
            raw.len()
        );
        let mut data = vec![0.0f32; rows * cols];
        let strip_elems = tile_n * cols;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = cpu::features().avx2;
        data.par_chunks_mut(strip_elems)
            .enumerate()
            .for_each(|(strip_idx, strip)| {
                let j0 = strip_idx * tile_n;
                let width = (rows - j0).min(tile_n);
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: avx2 detected; bounds checked above and inside `pack_b_wt_bf16`.
                    unsafe { avx2::pack_b_wt_bf16(strip, raw, stride, 0, cols, j0, width) };
                    return;
                }
                for jj in 0..width {
                    let row_base = (j0 + jj) * stride;
                    for kk in 0..cols {
                        let off = (row_base + kk) * 2;
                        let u = u16::from_le_bytes([raw[off], raw[off + 1]]);
                        strip[kk * width + jj] = bf16_to_f32(u);
                    }
                }
            });
        Self {
            rows,
            cols,
            tile_n,
            data,
        }
    }

    #[inline]
    fn elem(&self, row: usize, col: usize) -> f32 {
        let j0 = (row / self.tile_n) * self.tile_n;
        let width = (self.rows - j0).min(self.tile_n);
        self.data[j0 * self.cols + col * width + (row - j0)]
    }
}

/// Weight operand for [`gemm_par_wt`]: f32 data, f16/bf16 raw bytes in the
/// standard `[out, in]` layout, or persistent column-tile-packed `f32` panels.
#[derive(Clone, Copy, Debug)]
pub enum WeightRef<'a> {
    F32(MatRef<'a>),
    Raw {
        rows: usize,
        cols: usize,
        stride: usize,
        dtype: DType,
        raw: &'a [u8],
    },
    PackedF32(&'a PackedWeightF32),
}

impl WeightRef<'_> {
    fn rows(&self) -> usize {
        match self {
            Self::F32(m) => m.rows,
            Self::Raw { rows, .. } => *rows,
            Self::PackedF32(p) => p.rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            Self::F32(m) => m.cols,
            Self::Raw { cols, .. } => *cols,
            Self::PackedF32(p) => p.cols,
        }
    }
    fn mat_elem(&self, row: usize, col: usize) -> f32 {
        match self {
            Self::F32(m) => m.data[row * m.stride + col],
            Self::Raw {
                stride, dtype, raw, ..
            } => {
                let off = (row * stride + col) * 2;
                let u = u16::from_le_bytes([raw[off], raw[off + 1]]);
                match *dtype {
                    DType::BF16 => bf16_to_f32(u),
                    DType::F16 => fp16_to_f32(u),
                    _ => panic!("gemm: GemmParWT supports f32/f16/bf16 weights only"),
                }
            }
            Self::PackedF32(p) => p.elem(row, col),
        }
    }
}

fn supported_weight(w: &WeightRef<'_>) -> bool {
    match w {
        WeightRef::F32(_) | WeightRef::PackedF32(_) => true,
        WeightRef::Raw { dtype, .. } => *dtype == DType::F16 || *dtype == DType::BF16,
    }
}

fn validate_gemm_wt(cfg: &GemmConfig, c: &MatMut<'_>, a: &MatRef<'_>, w: &WeightRef<'_>) {
    assert!(
        a.cols == w.cols() && c.rows == a.rows && c.cols == w.rows(),
        "gemm: dimension mismatch (want A[m,k] * W[n,k]^T -> C[m,n])"
    );
    assert!(
        supported_weight(w),
        "gemm: GemmParWT supports f32/f16/bf16 weights only (got quint8 style Raw storage)"
    );
    if c.rows == 0 || c.cols == 0 {
        return;
    }
    check_tiles(cfg);
    check_mat(a.data, a.rows, a.cols, a.stride, "gemm A");
    check_mat(c.data, c.rows, c.cols, c.stride, "gemm C");
    if let WeightRef::F32(m) = w {
        check_mat(m.data, m.rows, m.cols, m.stride, "gemm W");
    }
}

/// `GemmParWT`: `C = alpha*A*Wᵀ + beta*C`, with `A [m,k]`, `W [n,k]`, `C
/// [m,n]`.
///
/// Parallelism is over output columns: each worker packs a weight tile once
/// and applies it to every row block. `alpha == 1` uses the packed AVX2 path
/// (even with one worker); any other alpha, or a host without AVX2, uses the
/// serial per-element fallback.
///
/// # Panics
///
/// Panics on a dimension mismatch or an unsupported weight dtype.
pub fn gemm_par_wt(
    cfg: GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    w: &WeightRef<'_>,
    alpha: f32,
    beta: f32,
    workers: isize,
) {
    validate_gemm_wt(&cfg, c, a, w);
    if c.rows == 0 || c.cols == 0 {
        return;
    }
    let mut cfg = cfg;
    cfg.b_transposed = true;

    let tk = cfg.tile_k;
    let tn = cfg.tile_n;
    if tk == 0 || tn == 0 || !cpu::features().avx2 || alpha != 1.0 {
        gemm_serial_wt(&cfg, c, a, w, alpha, beta);
        return;
    }

    scale_rows_beta(c, 0, c.rows, beta);
    let n = c.cols;
    let n_tiles = n.div_ceil(tn);
    let workers = normalize_workers(workers, n_tiles);
    let per_worker = n_tiles.div_ceil(workers);
    let mut ranges = Vec::new();
    for t in 0..workers {
        let cs = t * per_worker * tn;
        if cs >= n {
            break;
        }
        let ce = (cs + per_worker * tn).min(n);
        ranges.push((cs, ce));
    }
    let stride = c.stride;
    let rows = c.rows;
    let parts: Vec<Vec<f32>> = ranges
        .par_iter()
        .map(|&(cs, ce)| {
            let width = ce - cs;
            let mut buf = vec![0.0f32; rows * width];
            if beta != 0.0 {
                for i in 0..rows {
                    for (jj, slot) in buf[i * width..(i + 1) * width].iter_mut().enumerate() {
                        *slot = c.data[i * stride + cs + jj];
                    }
                }
            }
            let mut local_c = MatMut {
                rows,
                cols: width,
                stride: width,
                data: &mut buf,
            };
            let need_pack =
                !matches!(w, WeightRef::PackedF32(p) if p.tile_n == tn && cs.is_multiple_of(tn));
            let mut pack_b = if need_pack {
                vec![0.0f32; MAX_TILE_K * MAX_TILE_N]
            } else {
                Vec::new()
            };
            gemm_range_cols_wt(&cfg, &mut local_c, a, w, cs, ce, cs, &mut pack_b);
            buf
        })
        .collect();
    for (&(cs, ce), buf) in ranges.iter().zip(&parts) {
        let width = ce - cs;
        for i in 0..rows {
            c.data[i * stride + cs..i * stride + ce]
                .copy_from_slice(&buf[i * width..(i + 1) * width]);
        }
    }
}

/// Serial form of [`gemm_par_wt`]: runs directly on the calling thread without
/// spawning Rayon tasks or allocating an output copy, for callers (like grouped
/// MoE prefill) that already parallelize across experts.
pub fn gemm_wt_serial(
    cfg: GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    w: &WeightRef<'_>,
    alpha: f32,
    beta: f32,
) {
    validate_gemm_wt(&cfg, c, a, w);
    if c.rows == 0 || c.cols == 0 {
        return;
    }
    let mut cfg = cfg;
    cfg.b_transposed = true;
    if cfg.tile_k == 0 || cfg.tile_n == 0 || !cpu::features().avx2 || alpha != 1.0 {
        gemm_serial_wt(&cfg, c, a, w, alpha, beta);
        return;
    }
    scale_rows_beta(c, 0, c.rows, beta);
    let need_pack = !matches!(w, WeightRef::PackedF32(p) if p.tile_n == cfg.tile_n);
    let mut pack_b = if need_pack {
        vec![0.0f32; MAX_TILE_K * MAX_TILE_N]
    } else {
        Vec::new()
    };
    gemm_range_cols_wt(&cfg, c, a, w, 0, c.cols, 0, &mut pack_b);
}

fn scale_rows_beta(c: &mut MatMut<'_>, rs: usize, re: usize, beta: f32) {
    if beta == 1.0 {
        return;
    }
    for i in rs..re {
        let row = &mut c.data[i * c.stride..i * c.stride + c.cols];
        if beta == 0.0 {
            row.fill(0.0);
        } else {
            for v in row.iter_mut() {
                *v *= beta;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_range_cols_wt(
    cfg: &GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    w: &WeightRef<'_>,
    cs: usize,
    ce: usize,
    c_col_base: usize,
    pack_b: &mut [f32],
) {
    let tm = cfg.tile_m;
    let tn = cfg.tile_n;
    let tk = cfg.tile_k;
    let k = a.cols;
    if let WeightRef::PackedF32(packed) = w
        && packed.tile_n == tn
        && cs.is_multiple_of(tn)
    {
        for j0 in (cs..ce).step_by(tn) {
            let j_max = (j0 + tn).min(ce);
            let width = j_max - j0;
            let strip_base = j0 * k;
            for k0 in (0..k).step_by(tk) {
                let k_max = (k0 + tk).min(k);
                let k_inner = k_max - k0;
                let tile = &packed.data[strip_base + k0 * width..strip_base + k_max * width];
                for i0 in (0..c.rows).step_by(tm) {
                    let i_max = (i0 + tm).min(c.rows);
                    block_update_alpha1_packed(
                        c, a, tile, c_col_base, 0, i0, i_max, j0, width, k0, k_inner,
                    );
                }
            }
        }
        return;
    }
    for j0 in (cs..ce).step_by(tn) {
        let j_max = (j0 + tn).min(ce);
        let width = j_max - j0;
        for k0 in (0..k).step_by(tk) {
            let k_max = (k0 + tk).min(k);
            let k_inner = k_max - k0;
            pack_b_tile_wt(pack_b, w, k0, k_max, j0, j_max);
            for i0 in (0..c.rows).step_by(tm) {
                let i_max = (i0 + tm).min(c.rows);
                block_update_alpha1_packed(
                    c, a, pack_b, c_col_base, 0, i0, i_max, j0, width, k0, k_inner,
                );
            }
        }
    }
}

/// `packBTileWT`: `dst[kk*width+jj] = decode(W[j0+jj, k0+kk])`.
fn pack_b_tile_wt(
    dst: &mut [f32],
    w: &WeightRef<'_>,
    k0: usize,
    k_max: usize,
    j0: usize,
    j_max: usize,
) {
    let width = j_max - j0;
    let k_inner = k_max - k0;
    if width == 0 || k_inner == 0 {
        return;
    }
    assert!(
        width <= MAX_TILE_N && k_inner <= MAX_TILE_K,
        "packBTileWT exceeds max tile size"
    );
    #[cfg(target_arch = "x86_64")]
    if cpu::features().avx2 {
        match w {
            WeightRef::F32(m) => {
                // SAFETY: avx2 detected; bounds checked inside `pack_b_wt_f32`.
                unsafe { avx2::pack_b_wt_f32(dst, m, k0, k_inner, j0, width) };
                return;
            }
            WeightRef::Raw {
                stride,
                dtype: DType::BF16,
                raw,
                ..
            } => {
                // SAFETY: avx2 detected; bounds checked inside `pack_b_wt_bf16`.
                unsafe { avx2::pack_b_wt_bf16(dst, raw, *stride, k0, k_inner, j0, width) };
                return;
            }
            _ => {}
        }
    }
    for jj in 0..width {
        for kk in 0..k_inner {
            dst[kk * width + jj] = w.mat_elem(j0 + jj, k0 + kk);
        }
    }
}

fn gemm_serial_wt(
    cfg: &GemmConfig,
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    w: &WeightRef<'_>,
    alpha: f32,
    beta: f32,
) {
    scale_rows_beta(c, 0, c.rows, beta);
    if alpha == 0.0 {
        return;
    }
    let tm = cfg.tile_m;
    let tn = cfg.tile_n;
    let tk = cfg.tile_k;
    let k = a.cols;
    for i0 in (0..c.rows).step_by(tm) {
        let i_max = (i0 + tm).min(c.rows);
        for k0 in (0..k).step_by(tk) {
            let k_max = (k0 + tk).min(k);
            for j0 in (0..c.cols).step_by(tn) {
                let j_max = (j0 + tn).min(c.cols);
                block_update_wt(c, a, w, alpha, i0, i_max, j0, j_max, k0, k_max);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn block_update_wt(
    c: &mut MatMut<'_>,
    a: &MatRef<'_>,
    w: &WeightRef<'_>,
    alpha: f32,
    i0: usize,
    i_max: usize,
    j0: usize,
    j_max: usize,
    k0: usize,
    k_max: usize,
) {
    for i in i0..i_max {
        let a_base = i * a.stride;
        let c_base = i * c.stride;
        for j in j0..j_max {
            let mut sum = 0.0f32;
            for k in k0..k_max {
                sum += a.data[a_base + k] * w.mat_elem(j, k);
            }
            c.data[c_base + j] += alpha * sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{MatMut, MatRef};
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m256 {
        // SAFETY: the caller guarantees eight readable f32 at `p`.
        unsafe { _mm256_loadu_ps(p) }
    }

    #[inline(always)]
    unsafe fn store(p: *mut f32, v: __m256) {
        // SAFETY: the caller guarantees eight writable f32 at `p`.
        unsafe { _mm256_storeu_ps(p, v) };
    }

    /// Transposes eight 8-element f32 vectors (`r[0..8]`) into eight
    /// consecutive rows separated by `stride` elements at `dst`.
    #[inline(always)]
    unsafe fn transpose8x8_store(dst: *mut f32, stride: usize, r: [__m256; 8]) {
        // SAFETY: caller guarantees `8` rows of `8` floats at `dst` with row step `stride`.
        unsafe {
            let t0 = _mm256_unpacklo_ps(r[0], r[1]);
            let t1 = _mm256_unpackhi_ps(r[0], r[1]);
            let t2 = _mm256_unpacklo_ps(r[2], r[3]);
            let t3 = _mm256_unpackhi_ps(r[2], r[3]);
            let t4 = _mm256_unpacklo_ps(r[4], r[5]);
            let t5 = _mm256_unpackhi_ps(r[4], r[5]);
            let t6 = _mm256_unpacklo_ps(r[6], r[7]);
            let t7 = _mm256_unpackhi_ps(r[6], r[7]);

            let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
            let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
            let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

            let out = [
                _mm256_permute2f128_ps::<0x20>(u0, u4),
                _mm256_permute2f128_ps::<0x20>(u1, u5),
                _mm256_permute2f128_ps::<0x20>(u2, u6),
                _mm256_permute2f128_ps::<0x20>(u3, u7),
                _mm256_permute2f128_ps::<0x31>(u0, u4),
                _mm256_permute2f128_ps::<0x31>(u1, u5),
                _mm256_permute2f128_ps::<0x31>(u2, u6),
                _mm256_permute2f128_ps::<0x31>(u3, u7),
            ];
            for (kk, &v) in out.iter().enumerate() {
                store(dst.add(kk * stride), v);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn pack_b_wt_f32(
        dst: &mut [f32],
        w: &super::MatRef<'_>,
        k0: usize,
        k_inner: usize,
        j0: usize,
        width: usize,
    ) {
        let need_w = (j0 + width - 1) * w.stride + k0 + k_inner;
        assert!(w.data.len() >= need_w && dst.len() >= k_inner * width);
        let j8 = width & !7;
        let k8 = k_inner & !7;
        // SAFETY: `need_w` and `dst` lengths checked above.
        unsafe {
            let wp = w.data.as_ptr();
            let dp = dst.as_mut_ptr();
            for jj in (0..j8).step_by(8) {
                for kk in (0..k8).step_by(8) {
                    let mut rows = [_mm256_setzero_ps(); 8];
                    for (r, slot) in rows.iter_mut().enumerate() {
                        *slot = load(wp.add((j0 + jj + r) * w.stride + k0 + kk));
                    }
                    transpose8x8_store(dp.add(kk * width + jj), width, rows);
                }
                for kk in k8..k_inner {
                    for r in 0..8 {
                        *dp.add(kk * width + jj + r) = *wp.add((j0 + jj + r) * w.stride + k0 + kk);
                    }
                }
            }
            for jj in j8..width {
                for kk in 0..k_inner {
                    *dp.add(kk * width + jj) = *wp.add((j0 + jj) * w.stride + k0 + kk);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn pack_b_wt_bf16(
        dst: &mut [f32],
        raw: &[u8],
        stride: usize,
        k0: usize,
        k_inner: usize,
        j0: usize,
        width: usize,
    ) {
        let need_bytes = ((j0 + width - 1) * stride + k0 + k_inner) * 2;
        assert!(raw.len() >= need_bytes && dst.len() >= k_inner * width);
        let j8 = width & !7;
        let k8 = k_inner & !7;
        // SAFETY: `need_bytes` and `dst` lengths checked above.
        unsafe {
            let rp = raw.as_ptr();
            let dp = dst.as_mut_ptr();
            for jj in (0..j8).step_by(8) {
                for kk in (0..k8).step_by(8) {
                    let mut rows = [_mm256_setzero_ps(); 8];
                    for (r, slot) in rows.iter_mut().enumerate() {
                        let p = rp.add(((j0 + jj + r) * stride + k0 + kk) * 2) as *const __m128i;
                        let u = _mm256_cvtepu16_epi32(_mm_loadu_si128(p));
                        *slot = _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
                    }
                    transpose8x8_store(dp.add(kk * width + jj), width, rows);
                }
                for kk in k8..k_inner {
                    for r in 0..8 {
                        let off = ((j0 + jj + r) * stride + k0 + kk) * 2;
                        let bits = u32::from(u16::from_le_bytes([*rp.add(off), *rp.add(off + 1)]));
                        *dp.add(kk * width + jj + r) = f32::from_bits(bits << 16);
                    }
                }
            }
            for jj in j8..width {
                for kk in 0..k_inner {
                    let off = ((j0 + jj) * stride + k0 + kk) * 2;
                    let bits = u32::from(u16::from_le_bytes([*rp.add(off), *rp.add(off + 1)]));
                    *dp.add(kk * width + jj) = f32::from_bits(bits << 16);
                }
            }
        }
    }

    /// Register-blocked `MR x (8*NV)` update: `MR` C rows by `NV` eight-lane
    /// column vectors held in registers across the whole k range, so
    /// `MR * NV` independent FMA chains are in flight (twelve at 6x16, enough
    /// to cover FMA latency on both ports).
    ///
    /// Per output this is: load C, then for each k in ascending order
    /// `c = fma(b[k], a[k] (* alpha), c)` with B as the first operand, then
    /// store.
    ///
    /// # Safety
    ///
    /// avx2 and fma must be available; `c` must address `MR` rows of
    /// `8*NV` writable values at stride `ldc`, `a` `MR` rows of `kc` values at
    /// stride `lda`, and `b` `kc` rows of `8*NV` values at stride `ldb`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro<const MR: usize, const NV: usize, const SCALE: bool>(
        c: *mut f32,
        ldc: usize,
        a: *const f32,
        lda: usize,
        alpha: f32,
        b: *const f32,
        ldb: usize,
        kc: usize,
    ) {
        // SAFETY: the caller's contract covers every offset below.
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); NV]; MR];
            for (r, row) in acc.iter_mut().enumerate() {
                for (v, slot) in row.iter_mut().enumerate() {
                    *slot = load(c.add(r * ldc + 8 * v));
                }
            }
            for kk in 0..kc {
                let mut bv = [_mm256_setzero_ps(); NV];
                for (v, slot) in bv.iter_mut().enumerate() {
                    *slot = load(b.add(kk * ldb + 8 * v));
                }
                for (r, row) in acc.iter_mut().enumerate() {
                    let x = *a.add(r * lda + kk);
                    let av = _mm256_set1_ps(if SCALE { x * alpha } else { x });
                    for (slot, &bvv) in row.iter_mut().zip(&bv) {
                        *slot = _mm256_fmadd_ps(bvv, av, *slot);
                    }
                }
            }
            for (r, row) in acc.iter().enumerate() {
                for (v, &slot) in row.iter().enumerate() {
                    store(c.add(r * ldc + 8 * v), slot);
                }
            }
        }
    }

    /// [`micro`] for a runtime row count `1..=6`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn micro_rows<const NV: usize, const SCALE: bool>(
        mr: usize,
        c: *mut f32,
        ldc: usize,
        a: *const f32,
        lda: usize,
        alpha: f32,
        b: *const f32,
        ldb: usize,
        kc: usize,
    ) {
        // SAFETY: forwarded caller contract for `mr` rows.
        unsafe {
            match mr {
                6 => micro::<6, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
                5 => micro::<5, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
                4 => micro::<4, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
                3 => micro::<3, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
                2 => micro::<2, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
                _ => micro::<1, NV, SCALE>(c, ldc, a, lda, alpha, b, ldb, kc),
            }
        }
    }

    /// Shared body of the three SIMD block updates over a `rows x width` C
    /// block and `kc` values of k:
    ///
    /// - columns below `width / 8 * 8` are fused, one FMA per k;
    /// - when `bug` is set, the first `width / 32 * 32` of those read B from
    ///   `b_bug` (B column 0 instead of `j0`), the preserved defect described
    ///   in the module docs; the rest read from `b`;
    /// - the last `width % 8` columns use a separate multiply and add per k.
    ///
    /// `c`, `a` and `b`/`b_bug` point at the block's first C element, the
    /// first row's `a[k0]` and B row `k0` at the relevant column.
    ///
    /// # Safety
    ///
    /// avx2 and fma must be available and every pointer must cover the block
    /// it addresses (`rows` x `width` of C, `rows` x `kc` of A, `kc` x
    /// `width` of B from `b`, and `kc` x `width / 32 * 32` from `b_bug` when
    /// `bug` is set).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn block<const SCALE: bool>(
        c: *mut f32,
        ldc: usize,
        a: *const f32,
        lda: usize,
        alpha: f32,
        b: *const f32,
        b_bug: *const f32,
        ldb: usize,
        rows: usize,
        width: usize,
        kc: usize,
        bug: bool,
    ) {
        let w32 = if bug { width / 32 * 32 } else { 0 };
        let w8 = width / 8 * 8;
        // SAFETY: the caller's contract covers every block offset below.
        unsafe {
            for r0 in (0..rows).step_by(6) {
                let mr = (rows - r0).min(6);
                let cr = c.add(r0 * ldc);
                let ar = a.add(r0 * lda);
                let mut j = 0;
                while j < w32 {
                    micro_rows::<2, SCALE>(
                        mr,
                        cr.add(j),
                        ldc,
                        ar,
                        lda,
                        alpha,
                        b_bug.add(j),
                        ldb,
                        kc,
                    );
                    j += 16;
                }
                while j + 16 <= w8 {
                    micro_rows::<2, SCALE>(mr, cr.add(j), ldc, ar, lda, alpha, b.add(j), ldb, kc);
                    j += 16;
                }
                if j < w8 {
                    micro_rows::<1, SCALE>(mr, cr.add(j), ldc, ar, lda, alpha, b.add(j), ldb, kc);
                }
            }
            for r in 0..rows {
                for j in w8..width {
                    let cj = c.add(r * ldc + j);
                    for kk in 0..kc {
                        let x = *a.add(r * lda + kk);
                        let aik = if SCALE { x * alpha } else { x };
                        *cj += aik * *b.add(kk * ldb + j);
                    }
                }
            }
        }
    }

    /// Panics unless `data` holds `rows` rows of `width` values starting at
    /// `start`, `stride` apart.
    fn check_block(
        data: &[f32],
        start: usize,
        stride: usize,
        rows: usize,
        width: usize,
        what: &str,
    ) {
        if rows == 0 || width == 0 {
            return;
        }
        let end = (rows - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(start))
            .and_then(|v| v.checked_add(width));
        assert!(
            end.is_some_and(|e| e <= data.len()),
            "gemm: {what} block out of range"
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn update_block<const SCALE: bool>(
        c: &mut MatMut<'_>,
        a: &MatRef<'_>,
        b: &MatRef<'_>,
        alpha: f32,
        row_base: usize,
        i0: usize,
        i_max: usize,
        j0: usize,
        j_max: usize,
        k0: usize,
        k_max: usize,
    ) {
        let (rows, width, kc) = (i_max - i0, j_max - j0, k_max - k0);
        check_block(c.data, i0 * c.stride + j0, c.stride, rows, width, "C");
        check_block(
            a.data,
            (row_base + i0) * a.stride + k0,
            a.stride,
            rows,
            kc,
            "A",
        );
        check_block(b.data, k0 * b.stride + j0, b.stride, kc, width, "B");
        // SAFETY: the three blocks were checked above; the buggy columns
        // `[0, width/32*32)` lie inside `[0, j0 + width)` of the same B rows.
        unsafe {
            block::<SCALE>(
                c.data.as_mut_ptr().add(i0 * c.stride + j0),
                c.stride,
                a.data.as_ptr().add((row_base + i0) * a.stride + k0),
                a.stride,
                alpha,
                b.data.as_ptr().add(k0 * b.stride + j0),
                b.data.as_ptr().add(k0 * b.stride),
                b.stride,
                rows,
                width,
                kc,
                kc > 4,
            )
        }
    }

    /// `blockUpdateGenericSIMD`, including the 32-column `j0` omission.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn update_generic(
        c: &mut MatMut<'_>,
        a: &MatRef<'_>,
        b: &MatRef<'_>,
        alpha: f32,
        row_base: usize,
        i0: usize,
        i_max: usize,
        j0: usize,
        j_max: usize,
        k0: usize,
        k_max: usize,
    ) {
        // SAFETY: as in `update_block`.
        unsafe {
            update_block::<true>(c, a, b, alpha, row_base, i0, i_max, j0, j_max, k0, k_max);
        }
    }

    /// `blockUpdateAlpha1SIMD`, the unpacked serial `alpha == 1, beta == 0`
    /// kernel, including the same 32-column `j0` omission.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn update_alpha1(
        c: &mut MatMut<'_>,
        a: &MatRef<'_>,
        b: &MatRef<'_>,
        row_base: usize,
        i0: usize,
        i_max: usize,
        j0: usize,
        j_max: usize,
        k0: usize,
        k_max: usize,
    ) {
        // SAFETY: as in `update_generic`.
        unsafe {
            update_block::<false>(c, a, b, 1.0, row_base, i0, i_max, j0, j_max, k0, k_max);
        }
    }

    /// `blockUpdateAlpha1SIMDPacked` (no column defect: the pack starts at
    /// `j0`).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn update_alpha1_packed(
        c: &mut MatMut<'_>,
        a: &MatRef<'_>,
        pack_b: &[f32],
        c_col_base: usize,
        row_base: usize,
        i0: usize,
        i_max: usize,
        j0: usize,
        width: usize,
        k0: usize,
        k_inner: usize,
    ) {
        let rows = i_max - i0;
        let c_start = i0 * c.stride + (j0 - c_col_base);
        check_block(c.data, c_start, c.stride, rows, width, "C");
        check_block(
            a.data,
            (row_base + i0) * a.stride + k0,
            a.stride,
            rows,
            k_inner,
            "A",
        );
        check_block(pack_b, 0, width, k_inner, width, "packed B");
        // SAFETY: the three blocks were checked above.
        unsafe {
            block::<false>(
                c.data.as_mut_ptr().add(c_start),
                c.stride,
                a.data.as_ptr().add((row_base + i0) * a.stride + k0),
                a.stride,
                1.0,
                pack_b.as_ptr(),
                pack_b.as_ptr(),
                width,
                rows,
                width,
                k_inner,
                false,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.5)
            .collect()
    }

    /// Scalar per-output semantics for the three SIMD block updates: fused
    /// `b.mul_add(a, c)` per k for columns below `width/8*8`, separate multiply
    /// and add for the rest, and (unpacked kernels with `k_inner > 4`) B read
    /// from column `j` instead of `j0 + j` for the first `width/32*32` columns.
    #[allow(clippy::too_many_arguments)]
    fn reference_block(
        c: &mut [f32],
        ldc: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        alpha: Option<f32>,
        i0: usize,
        i_max: usize,
        j0: usize,
        width: usize,
        k0: usize,
        kc: usize,
        bug: bool,
    ) {
        for i in i0..i_max {
            for j in 0..width {
                let src = if bug && kc > 4 && j < width / 32 * 32 {
                    j
                } else {
                    j0 + j
                };
                let slot = &mut c[i * ldc + j0 + j];
                for kk in k0..k0 + kc {
                    let x = a[i * lda + kk];
                    let aik = alpha.map_or(x, |al| x * al);
                    let bv = b[kk * ldb + src];
                    if j < width / 8 * 8 {
                        *slot = bv.mul_add(aik, *slot);
                    } else {
                        *slot += aik * bv;
                    }
                }
            }
        }
    }

    #[test]
    fn block_updates_match_reference_semantics() {
        if !(cpu::features().avx2 && cpu::features().fma) {
            return;
        }
        let (m, k, n) = (14usize, 24usize, 100usize);
        let a_data = mat(m, k, 0.37);
        let b_data = mat(k, n, -0.53);
        let a = MatRef {
            rows: m,
            cols: k,
            stride: k,
            data: &a_data,
        };
        let b = MatRef {
            rows: k,
            cols: n,
            stride: n,
            data: &b_data,
        };
        let start = mat(m, n, 0.11);
        for (i0, i_max) in [(0usize, 14usize), (3, 10), (5, 6), (0, 7)] {
            for (j0, width) in [
                (0usize, 64usize),
                (32, 64),
                (36, 33),
                (7, 1),
                (40, 8),
                (10, 47),
                (64, 36),
            ] {
                for (k0, kc) in [(0usize, 1usize), (2, 4), (3, 5), (0, 16), (5, 17), (0, 24)] {
                    let bounds = format!("rows {i0}..{i_max} cols {j0}+{width} k {k0}+{kc}");
                    let alpha = 0.75f32;
                    for (scaled, bug) in [(true, true), (false, true), (false, false)] {
                        let mut got = start.clone();
                        let mut want = start.clone();
                        let mut cm = MatMut {
                            rows: m,
                            cols: n,
                            stride: n,
                            data: &mut got,
                        };
                        if !bug {
                            let mut pack = vec![0.0f32; MAX_TILE_K * MAX_TILE_N];
                            pack_b_tile(&mut pack, &b, k0, k0 + kc, j0, j0 + width);
                            block_update_alpha1_packed(
                                &mut cm, &a, &pack, 0, 0, i0, i_max, j0, width, k0, kc,
                            );
                        } else if scaled {
                            block_update_generic(
                                &mut cm,
                                &a,
                                &b,
                                alpha,
                                0,
                                i0,
                                i_max,
                                j0,
                                j0 + width,
                                k0,
                                k0 + kc,
                            );
                        } else {
                            block_update_alpha1(
                                &mut cm,
                                &a,
                                &b,
                                0,
                                i0,
                                i_max,
                                j0,
                                j0 + width,
                                k0,
                                k0 + kc,
                            );
                        }
                        reference_block(
                            &mut want,
                            n,
                            &a_data,
                            k,
                            &b_data,
                            n,
                            scaled.then_some(alpha),
                            i0,
                            i_max,
                            j0,
                            width,
                            k0,
                            kc,
                            bug,
                        );
                        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "{bounds} scaled={scaled} bug={bug} at ({}, {})",
                                idx / n,
                                idx % n
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn select_config_picks_tile_sizes() {
        let cfg = select_gemm_config(256, 256, 256);
        assert_eq!((cfg.tile_m, cfg.tile_n, cfg.tile_k), (32, 32, 32));
        let cfg = select_gemm_config(10, 100, 10);
        assert_eq!(cfg.tile_k, 24);
        let cfg = select_gemm_config(10, 10, 10);
        assert_eq!(cfg.tile_k, 16);
    }

    fn run_par(alpha: f32, beta: f32, m: usize, k: usize, n: usize, workers: isize) -> Vec<f32> {
        let a = mat(m, k, 0.1);
        let b = mat(k, n, 0.7);
        let mut c = mat(m, n, 1.3);
        let av = MatRef {
            rows: m,
            cols: k,
            stride: k,
            data: &a,
        };
        let bv = MatRef {
            rows: k,
            cols: n,
            stride: n,
            data: &b,
        };
        let mut cv = MatMut {
            rows: m,
            cols: n,
            stride: n,
            data: &mut c,
        };
        let cfg = select_gemm_config(m, k, n);
        gemm_par(cfg, &mut cv, &av, &bv, alpha, beta, workers);
        c
    }

    #[test]
    fn parallel_rows_match_serial_rows() {
        // alpha=1, beta=0 makes serial and parallel take different kernels,
        // so restrict this check to shapes where the unpacked 32-column
        // defect cannot fire (n <= tile_n).
        for &(m, k, n) in &[(7usize, 9usize, 8usize), (17, 33, 32)] {
            let serial = run_par(1.0, 0.0, m, k, n, 1);
            let parallel = run_par(1.0, 0.0, m, k, n, 4);
            for (a, b) in serial.iter().zip(&parallel) {
                assert_eq!(a.to_bits(), b.to_bits(), "m={m} k={k} n={n}");
            }
        }
    }

    #[test]
    fn gemm_matches_direct_definition_small() {
        let (m, k, n) = (5usize, 6usize, 7usize);
        let a = mat(m, k, 0.2);
        let b = mat(k, n, 0.9);
        let mut c = vec![0.0f32; m * n];
        let av = MatRef {
            rows: m,
            cols: k,
            stride: k,
            data: &a,
        };
        let bv = MatRef {
            rows: k,
            cols: n,
            stride: n,
            data: &b,
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let mut cfg = select_gemm_config(m, k, n);
        // Force the generic SIMD path so the direct scalar definition is the
        // same accumulation order.
        cfg.tile_m = m;
        cfg.tile_n = n;
        cfg.tile_k = k;
        {
            let mut cv = MatMut {
                rows: m,
                cols: n,
                stride: n,
                data: &mut c,
            };
            gemm_par(cfg, &mut cv, &av, &bv, alpha, beta, 1);
        }
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += a[i * k + kk] * b[kk * n + j];
                }
                want[i * n + j] = sum;
            }
        }
        for (x, y) in c.iter().zip(&want) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn wt_matches_direct_definition() {
        let (m, k, n) = (5usize, 6usize, 7usize);
        let a = mat(m, k, 0.3);
        let w = mat(n, k, 0.8);
        let mut c = vec![0.0f32; m * n];
        let av = MatRef {
            rows: m,
            cols: k,
            stride: k,
            data: &a,
        };
        let wv = WeightRef::F32(MatRef {
            rows: n,
            cols: k,
            stride: k,
            data: &w,
        });
        let alpha = 0.5f32;
        let beta = 0.0f32;
        let cfg = select_gemm_config(m, k, n);
        {
            let mut cv = MatMut {
                rows: m,
                cols: n,
                stride: n,
                data: &mut c,
            };
            gemm_par_wt(cfg, &mut cv, &av, &wv, alpha, beta, 1);
        }
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += a[i * k + kk] * w[j * k + kk];
                }
                want[i * n + j] = alpha * sum;
            }
        }
        for (x, y) in c.iter().zip(&want) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn gemm_wt_serial_matches_gemm_par_wt() {
        let (k, n) = (73usize, 41usize);
        let f16_vals: [u16; 8] = [
            0x3C00, 0xBC00, 0x3800, 0xB800, 0x4000, 0xC000, 0x3E00, 0x3400,
        ];
        let mut w_f32 = mat(n, k, 0.4);
        let mut w_bf16_bytes = Vec::with_capacity(n * k * 2);
        let mut w_f16_bytes = Vec::with_capacity(n * k * 2);
        for (idx, val) in w_f32.iter_mut().enumerate() {
            let b = ((val.to_bits() + 0x7FFF) >> 16) as u16;
            *val = bf16_to_f32(b);
            w_bf16_bytes.extend_from_slice(&b.to_le_bytes());
            w_f16_bytes.extend_from_slice(&f16_vals[idx % f16_vals.len()].to_le_bytes());
        }
        let wrong_a = mat(35, k, 1.9);

        for &m in &[1usize, 3, 17, 35] {
            let a = mat(m, k, 0.25);
            let av = MatRef {
                rows: m,
                cols: k,
                stride: k,
                data: &a,
            };
            let cfg = select_gemm_config(m, k, n);
            for &beta in &[0.0f32, 0.5] {
                for dtype in [DType::F32, DType::BF16, DType::F16] {
                    let wv = match dtype {
                        DType::F32 => WeightRef::F32(MatRef {
                            rows: n,
                            cols: k,
                            stride: k,
                            data: &w_f32,
                        }),
                        DType::BF16 => WeightRef::Raw {
                            rows: n,
                            cols: k,
                            stride: k,
                            dtype,
                            raw: &w_bf16_bytes,
                        },
                        DType::F16 => WeightRef::Raw {
                            rows: n,
                            cols: k,
                            stride: k,
                            dtype,
                            raw: &w_f16_bytes,
                        },
                        _ => unreachable!(),
                    };
                    let mut c_par = mat(m, n, 0.9);
                    let mut c_ser = c_par.clone();
                    let mut c_wrong = c_par.clone();
                    gemm_par_wt(
                        cfg,
                        &mut MatMut {
                            rows: m,
                            cols: n,
                            stride: n,
                            data: &mut c_par,
                        },
                        &av,
                        &wv,
                        1.0,
                        beta,
                        4,
                    );
                    gemm_wt_serial(
                        cfg,
                        &mut MatMut {
                            rows: m,
                            cols: n,
                            stride: n,
                            data: &mut c_ser,
                        },
                        &av,
                        &wv,
                        1.0,
                        beta,
                    );
                    gemm_wt_serial(
                        cfg,
                        &mut MatMut {
                            rows: m,
                            cols: n,
                            stride: n,
                            data: &mut c_wrong,
                        },
                        &MatRef {
                            rows: m,
                            cols: k,
                            stride: k,
                            data: &wrong_a[..m * k],
                        },
                        &wv,
                        1.0,
                        beta,
                    );
                    let max_diff = c_ser
                        .iter()
                        .zip(&c_par)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let wrong_diff = c_wrong
                        .iter()
                        .zip(&c_par)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 1e-6 && wrong_diff > 1.0,
                        "{dtype:?} m={m} beta={beta}: max_diff={max_diff} wrong_diff={wrong_diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_f32_bf16_matches_raw_bf16_bit_for_bit() {
        for &(m, n, k, stride) in &[(32, 64, 96, 96), (64, 77, 211, 224), (17, 31, 45, 48)] {
            let a_data: Vec<f32> = (0..m * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
                .collect();
            let wrong_a: Vec<f32> = a_data
                .iter()
                .enumerate()
                .map(|(i, &v)| if i % 2 == 0 { v + 1.0 } else { v - 1.0 })
                .collect();
            let mut raw = vec![0u8; n * stride * 2];
            for r in 0..n {
                for c in 0..k {
                    let f = (((r * 13 + c * 7) % 41) as f32 - 20.0) * 0.05;
                    let bits = (f.to_bits() >> 16) as u16;
                    let off = (r * stride + c) * 2;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let cfg = select_gemm_config(m, k, n);
            let packed = PackedWeightF32::from_bf16(n, k, stride, &raw, cfg.tile_n);
            let av = MatRef {
                rows: m,
                cols: k,
                stride: k,
                data: &a_data,
            };
            let w_raw = WeightRef::Raw {
                rows: n,
                cols: k,
                stride,
                dtype: DType::BF16,
                raw: &raw,
            };
            let w_packed = WeightRef::PackedF32(&packed);
            for &beta in &[0.0f32, 1.0] {
                let init: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 * 0.25).collect();
                let mut c_raw = init.clone();
                let mut c_packed = init.clone();
                let mut c_ser = init.clone();
                let mut c_wrong = init;
                gemm_par_wt(
                    cfg,
                    &mut MatMut {
                        rows: m,
                        cols: n,
                        stride: n,
                        data: &mut c_raw,
                    },
                    &av,
                    &w_raw,
                    1.0,
                    beta,
                    4,
                );
                gemm_par_wt(
                    cfg,
                    &mut MatMut {
                        rows: m,
                        cols: n,
                        stride: n,
                        data: &mut c_packed,
                    },
                    &av,
                    &w_packed,
                    1.0,
                    beta,
                    4,
                );
                gemm_wt_serial(
                    cfg,
                    &mut MatMut {
                        rows: m,
                        cols: n,
                        stride: n,
                        data: &mut c_ser,
                    },
                    &av,
                    &w_packed,
                    1.0,
                    beta,
                );
                gemm_par_wt(
                    cfg,
                    &mut MatMut {
                        rows: m,
                        cols: n,
                        stride: n,
                        data: &mut c_wrong,
                    },
                    &MatRef {
                        rows: m,
                        cols: k,
                        stride: k,
                        data: &wrong_a,
                    },
                    &w_packed,
                    1.0,
                    beta,
                    4,
                );
                for i in 0..c_raw.len() {
                    assert_eq!(
                        c_packed[i].to_bits(),
                        c_raw[i].to_bits(),
                        "par mismatch at ({m},{n},{k}) beta={beta} idx={i}"
                    );
                    assert_eq!(
                        c_ser[i].to_bits(),
                        c_raw[i].to_bits(),
                        "ser mismatch at ({m},{n},{k}) beta={beta} idx={i}"
                    );
                }
                let wrong_diff = c_wrong
                    .iter()
                    .zip(&c_raw)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(wrong_diff > 1.0, "wrong input must diverge: {wrong_diff}");
            }
        }
    }
}
