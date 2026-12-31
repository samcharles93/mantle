//! Decode-time kernels that fuse short elementwise launch chains.
//!
//! A decode token runs hundreds of kernels that each move a few kilobytes, so
//! the time is launch and tail latency, not bandwidth. Each function here
//! replaces a fixed sequence of the plain kernels with one launch that applies
//! the same arithmetic.

use crate::ffi;
use crate::{Cuda, CudaError, DeviceBuffer, check, dim};

#[repr(C)]
struct DecodeQkPrepStoreArgsC {
    q_in: *const f32,
    k_in: *const f32,
    v_in: *const f32,
    q_out: *mut f32,
    k_cache: *mut std::ffi::c_void,
    k_scales: *mut f32,
    v_cache: *mut std::ffi::c_void,
    v_scales: *mut f32,
    q_bias: *const f32,
    k_bias: *const f32,
    v_bias: *const f32,
    q_w: *const f32,
    k_w: *const f32,
    v_ones: *const f32,
    inv_freq: *const f64,
    pos_ptr: *const i32,
    rope_pos_ptr: *const i32,
    pos: i32,
    cache_pos: i32,
    cache_len: i32,
    kv_stride: i32,
    blocks_per_row: i32,
    rope_scale: f32,
    head_dim: i32,
    half: i32,
    n_heads_q: i32,
    n_heads_k: i32,
    eps: f32,
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDecodeResidualRmsNormRows(
        x: *mut f32,
        branch: *const f32,
        post_w: *const f32,
        norm_w: *const f32,
        out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        n: i32,
        n_rows: i32,
        quant_cols: i32,
        eps: f32,
        post_eps: f32,
        res_scale: f32,
        round_x: i32,
        round_norm: i32,
        stream: ffi::CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDecodeQkPrepRows(
        q_in: *const f32,
        k_in: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        q_bias: *const f32,
        k_bias: *const f32,
        q_w: *const f32,
        k_w: *const f32,
        inv_freq: *const f64,
        start_pos: i32,
        rope_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads_q: i32,
        n_heads_k: i32,
        n_rows: i32,
        eps: f32,
        stream: ffi::CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDecodeQkPrepRowsDev(
        q_in: *const f32,
        k_in: *const f32,
        q_out: *mut f32,
        k_out: *mut f32,
        q_bias: *const f32,
        k_bias: *const f32,
        q_w: *const f32,
        k_w: *const f32,
        inv_freq: *const f64,
        pos_ptr: *const i32,
        rope_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads_q: i32,
        n_heads_k: i32,
        n_rows: i32,
        eps: f32,
        stream: ffi::CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDecodeEmbedGather(
        out: *mut f32,
        data: *const std::ffi::c_void,
        scales: *const std::ffi::c_void,
        sub_scales: *const std::ffi::c_void,
        format: i32,
        row: i32,
        cols: i32,
        stride: i32,
        blocks_per_row: i32,
        multiplier: f32,
        mu_p: f32,
        stream: ffi::CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn mantleCudaDecodeEmbedGatherDev(
        out: *mut f32,
        data: *const std::ffi::c_void,
        scales: *const std::ffi::c_void,
        sub_scales: *const std::ffi::c_void,
        format: i32,
        row_ptr: *const i32,
        cols: i32,
        stride: i32,
        blocks_per_row: i32,
        multiplier: f32,
        mu_p: f32,
        stream: ffi::CudaStream,
    ) -> i32;
    fn mantleCudaDecodeQkPrepStoreKvQ8(
        args: *const DecodeQkPrepStoreArgsC,
        stream: ffi::CudaStream,
    ) -> i32;
    fn mantleCudaDecodeQkPrepStoreKvF16(
        args: *const DecodeQkPrepStoreArgsC,
        stream: ffi::CudaStream,
    ) -> i32;
    fn mantleCudaDecodeActMulQuant(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        n: i32,
        act: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

/// Where a norm leaves the int8 activation blocks the next matvecs read.
pub struct QuantTarget<'a> {
    pub xq: &'a mut DeviceBuffer,
    pub xs: &'a mut DeviceBuffer,
    /// Width the consuming matvec quantizes (its `cols`).
    pub cols: usize,
}

/// Validates an optional [`QuantTarget`] for `rows` rows and returns `(xq, xs, quant_cols)`.
pub(crate) fn quant_target_ptrs_rows(
    op: &'static str,
    quant: Option<QuantTarget<'_>>,
    expected_cols: Option<usize>,
    rows: usize,
) -> Result<(*mut i8, *mut f32, i32), CudaError> {
    match quant {
        Some(target) => {
            if let Some(expected) = expected_cols
                && target.cols != expected
            {
                return Err(CudaError::invalid(
                    op,
                    format!("quant cols {} does not match width {expected}", target.cols),
                ));
            }
            let cols = dim(op, "quant_cols", target.cols)?;
            let blocks = target.cols.div_ceil(32);
            let xq_row = if rows > 1 { target.cols } else { blocks * 32 };
            target.xq.require_len(rows * xq_row, op)?;
            target.xs.require_len(rows * blocks, op)?;
            Ok((target.xq.i8_ptr(op)?, target.xs.f32_ptr(op)?, cols))
        }
        None => Ok((std::ptr::null_mut(), std::ptr::null_mut(), 0)),
    }
}

/// Validates an optional [`QuantTarget`] and returns `(xq, xs, quant_cols)`.
pub(crate) fn quant_target_ptrs(
    op: &'static str,
    quant: Option<QuantTarget<'_>>,
    expected_cols: Option<usize>,
) -> Result<(*mut i8, *mut f32, i32), CudaError> {
    quant_target_ptrs_rows(op, quant, expected_cols, 1)
}

/// `x += scale * postnorm(branch)`, then `out = rmsnorm(x) * norm_weight`, then
/// optionally the int8 blocks of `out`.
pub struct ResidualRmsNorm<'a> {
    pub x: &'a mut DeviceBuffer,
    /// The branch to add into `x`; `None` is a plain norm of `x`.
    pub branch: Option<&'a DeviceBuffer>,
    /// Sandwich norm applied to `branch` before the add.
    pub post_weight: Option<&'a DeviceBuffer>,
    /// Applied to the (post-normed) branch before the add; `1.0` is none.
    pub scale: f32,
    pub norm_weight: &'a DeviceBuffer,
    pub out: &'a mut DeviceBuffer,
    pub quant: Option<QuantTarget<'a>>,
    pub eps: f32,
    pub n: usize,
    /// Round `x` to BF16 after the add.
    pub round_x: bool,
    /// Round `out` to BF16 before it is quantized.
    pub round_norm: bool,
}

impl ResidualRmsNorm<'_> {
    pub fn run(self, cuda: &Cuda) -> Result<(), CudaError> {
        self.run_rows_with_post_eps(cuda, 1, 0.0)
    }

    pub fn run_with_post_eps(self, cuda: &Cuda, post_eps: f32) -> Result<(), CudaError> {
        self.run_rows_with_post_eps(cuda, 1, post_eps)
    }

    /// Runs the fused residual-add + RMSNorm (+ optional activation quantize)
    /// over `rows` contiguous rows of width `self.n`.
    pub fn run_rows(self, cuda: &Cuda, rows: usize) -> Result<(), CudaError> {
        self.run_rows_with_post_eps(cuda, rows, 0.0)
    }

    /// Runs [`Self::run_rows`] using `post_eps` for `post_weight` when positive
    /// (falling back to `self.eps` when `post_eps <= 0.0`).
    pub fn run_rows_with_post_eps(
        self,
        cuda: &Cuda,
        rows: usize,
        post_eps: f32,
    ) -> Result<(), CudaError> {
        const OP: &str = "mantleCudaDecodeResidualRmsNormRows";
        let n = self.n;
        let n_cuda = dim(OP, "n", n)?;
        let rows_cuda = dim(OP, "rows", rows)?;
        let total = rows
            .checked_mul(n)
            .ok_or_else(|| CudaError::invalid(OP, "rows * n overflow"))?;
        self.x.require_len(total, OP)?;
        self.out.require_len(total, OP)?;
        self.norm_weight.require_len(n, OP)?;
        let branch = match self.branch {
            Some(branch) => {
                branch.require_len(total, OP)?;
                branch.f32_const(OP)?
            }
            None => std::ptr::null(),
        };
        let post = match self.post_weight {
            Some(weight) => {
                weight.require_len(n, OP)?;
                weight.f32_const(OP)?
            }
            None => std::ptr::null(),
        };
        let (xq, xs, quant_cols) = quant_target_ptrs_rows(OP, self.quant, None, rows)?;
        // SAFETY: every buffer covers `rows * n` elements (or `n` for weights
        // and the quantized block count for `rows`), optional pointers are null
        // or valid, and the stream is live.
        check(
            unsafe {
                mantleCudaDecodeResidualRmsNormRows(
                    self.x.f32_ptr(OP)?,
                    branch,
                    post,
                    self.norm_weight.f32_const(OP)?,
                    self.out.f32_ptr(OP)?,
                    xq,
                    xs,
                    n_cuda,
                    rows_cuda,
                    quant_cols,
                    self.eps,
                    post_eps,
                    self.scale,
                    i32::from(self.round_x),
                    i32::from(self.round_norm),
                    cuda.stream,
                )
            },
            OP,
        )
    }
}

/// One side (Q or K) of [`QkPrep`].
pub struct QkSide<'a> {
    pub input: &'a DeviceBuffer,
    pub output: &'a mut DeviceBuffer,
    pub bias: Option<&'a DeviceBuffer>,
    pub norm_weight: Option<&'a DeviceBuffer>,
    pub heads: usize,
}

/// Bias, per-head RMSNorm and RoPE of the Q heads and the optional K heads in
/// one launch. The inputs are left intact and the results land in the outputs.
pub struct QkPrep<'a> {
    pub q: QkSide<'a>,
    pub k: Option<QkSide<'a>>,
    pub head_dim: usize,
    /// Rotated element pairs per head; `0` skips RoPE.
    pub rope_half: usize,
    pub inv_freq: &'a DeviceBuffer,
    pub pos: usize,
    pub rope_scale: f32,
    pub eps: f32,
}

impl QkPrep<'_> {
    pub fn run(self, cuda: &Cuda) -> Result<(), CudaError> {
        self.run_inner(cuda, None, 1)
    }

    /// Runs [`QkPrep`] over `rows` consecutive positions starting at `self.pos`.
    pub fn run_rows(self, cuda: &Cuda, rows: usize) -> Result<(), CudaError> {
        self.run_inner(cuda, None, rows)
    }

    /// Runs [`QkPrep`] reading `pos` from `step_meta[1]` on the device so a
    /// captured graph advances position across steps.
    pub fn run_with_dev_pos(self, cuda: &Cuda, step_meta: &DeviceBuffer) -> Result<(), CudaError> {
        self.run_with_dev_pos_at(cuda, step_meta, 1)
    }

    /// Runs [`QkPrep`] over `rows` consecutive positions reading `pos` from `step_meta[1]`.
    pub fn run_rows_with_dev_pos(
        self,
        cuda: &Cuda,
        step_meta: &DeviceBuffer,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.run_inner(cuda, Some((step_meta, 1)), rows)
    }

    /// Runs [`QkPrep`] reading `pos` from `step_meta[pos_slot]` on the device so
    /// a captured graph can use a RoPE position independent of the KV cache slot.
    pub fn run_with_dev_pos_at(
        self,
        cuda: &Cuda,
        step_meta: &DeviceBuffer,
        pos_slot: usize,
    ) -> Result<(), CudaError> {
        self.run_inner(cuda, Some((step_meta, pos_slot)), 1)
    }

    fn run_inner(
        self,
        cuda: &Cuda,
        step_meta: Option<(&DeviceBuffer, usize)>,
        rows: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "mantleCudaDecodeQkPrepRows";
        let head_dim = self.head_dim;
        let head_dim_cuda = dim(OP, "head_dim", head_dim)?;
        let rows_cuda = dim(OP, "rows", rows)?;
        let half = i32::try_from(self.rope_half)
            .map_err(|_| CudaError::invalid(OP, "rope_half does not fit"))?;
        let inv_freq = if self.rope_half > 0 {
            self.inv_freq.require_len(self.rope_half, OP)?;
            self.inv_freq.f64_const(OP)?
        } else {
            std::ptr::null()
        };
        let pos_ptr = match step_meta {
            Some((meta, pos_slot)) => Some(meta.i32_const_at(OP, pos_slot)?),
            None => None,
        };
        let pos = if pos_ptr.is_some() {
            0
        } else {
            i32::try_from(self.pos)
                .map_err(|_| CudaError::invalid(OP, format!("pos {} does not fit", self.pos)))?
        };
        let QkPrep { q, k, .. } = self;
        let q_row = q.heads * head_dim;
        q.input.require_len(rows * q_row, OP)?;
        q.output.require_len(rows * q_row, OP)?;
        let side = |bias: Option<&DeviceBuffer>, total: usize| match bias {
            Some(bias) => bias
                .require_len(total, OP)
                .and_then(|()| bias.f32_const(OP)),
            None => Ok(std::ptr::null()),
        };
        let weight = |weight: Option<&DeviceBuffer>| match weight {
            Some(weight) => weight
                .require_len(head_dim, OP)
                .and_then(|()| weight.f32_const(OP)),
            None => Ok(std::ptr::null()),
        };
        let q_bias = side(q.bias, q_row)?;
        let q_w = weight(q.norm_weight)?;
        let q_in = q.input.f32_const(OP)?;
        let q_out = q.output.f32_ptr(OP)?;
        let n_heads_q = dim(OP, "n_heads_q", q.heads)?;
        let (k_in, k_out, k_bias, k_w, n_heads_k) = match k {
            Some(k) => {
                let k_row = k.heads * head_dim;
                k.input.require_len(rows * k_row, OP)?;
                k.output.require_len(rows * k_row, OP)?;
                (
                    k.input.f32_const(OP)?,
                    k.output.f32_ptr(OP)?,
                    side(k.bias, k_row)?,
                    weight(k.norm_weight)?,
                    dim(OP, "n_heads_k", k.heads)?,
                )
            }
            None => (
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            ),
        };
        // SAFETY: the Q and K buffers cover `rows` head-major rows, the
        // weights cover `head_dim`, the biases their side's width, the
        // frequency table `rope_half`, `pos_ptr` (when present) points into a
        // live `step_meta` buffer, and the stream is live.
        let status = unsafe {
            match pos_ptr {
                Some(ptr) => mantleCudaDecodeQkPrepRowsDev(
                    q_in,
                    k_in,
                    q_out,
                    k_out,
                    q_bias,
                    k_bias,
                    q_w,
                    k_w,
                    inv_freq,
                    ptr,
                    self.rope_scale,
                    head_dim_cuda,
                    half,
                    n_heads_q,
                    n_heads_k,
                    rows_cuda,
                    self.eps,
                    cuda.stream,
                ),
                None => mantleCudaDecodeQkPrepRows(
                    q_in,
                    k_in,
                    q_out,
                    k_out,
                    q_bias,
                    k_bias,
                    q_w,
                    k_w,
                    inv_freq,
                    pos,
                    self.rope_scale,
                    head_dim_cuda,
                    half,
                    n_heads_q,
                    n_heads_k,
                    rows_cuda,
                    self.eps,
                    cuda.stream,
                ),
            }
        };
        check(status, OP)
    }
}

/// Fused Q/K norm+RoPE + V optional bias/norm + Q8 KV cache quantize & store.
#[allow(clippy::too_many_arguments)]
pub fn qk_prep_store_kv_q8(
    cuda: &Cuda,
    q_in: &DeviceBuffer,
    k_in: &DeviceBuffer,
    v_in: &DeviceBuffer,
    q_out: &mut DeviceBuffer,
    k_q_cache: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q_cache: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    q_bias: Option<&DeviceBuffer>,
    k_bias: Option<&DeviceBuffer>,
    v_bias: Option<&DeviceBuffer>,
    q_w: Option<&DeviceBuffer>,
    k_w: Option<&DeviceBuffer>,
    v_ones: Option<&DeviceBuffer>,
    inv_freq: Option<&DeviceBuffer>,
    step_meta: Option<&DeviceBuffer>,
    pos: usize,
    cache_pos: usize,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    rope_scale: f32,
    head_dim: usize,
    rope_half: usize,
    n_heads_q: usize,
    n_heads_k: usize,
    eps: f32,
) -> Result<(), CudaError> {
    qk_prep_store_kv_q8_with_rope_slot(
        cuda,
        q_in,
        k_in,
        v_in,
        q_out,
        k_q_cache,
        k_scales,
        v_q_cache,
        v_scales,
        q_bias,
        k_bias,
        v_bias,
        q_w,
        k_w,
        v_ones,
        inv_freq,
        step_meta,
        None,
        pos,
        cache_pos,
        cache_len,
        kv_stride,
        blocks_per_row,
        rope_scale,
        head_dim,
        rope_half,
        n_heads_q,
        n_heads_k,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn qk_prep_store_kv_inner(
    cuda: &Cuda,
    op: &'static str,
    is_q8: bool,
    q_in: &DeviceBuffer,
    k_in: &DeviceBuffer,
    v_in: &DeviceBuffer,
    q_out: &mut DeviceBuffer,
    k_cache: &mut DeviceBuffer,
    k_scales: Option<&mut DeviceBuffer>,
    v_cache: &mut DeviceBuffer,
    v_scales: Option<&mut DeviceBuffer>,
    q_bias: Option<&DeviceBuffer>,
    k_bias: Option<&DeviceBuffer>,
    v_bias: Option<&DeviceBuffer>,
    q_w: Option<&DeviceBuffer>,
    k_w: Option<&DeviceBuffer>,
    v_ones: Option<&DeviceBuffer>,
    inv_freq: Option<&DeviceBuffer>,
    step_meta: Option<&DeviceBuffer>,
    rope_pos_slot: Option<usize>,
    pos: usize,
    cache_pos: usize,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    rope_scale: f32,
    head_dim: usize,
    rope_half: usize,
    n_heads_q: usize,
    n_heads_k: usize,
    eps: f32,
) -> Result<(), CudaError> {
    if head_dim == 0 || head_dim > 1024 || (is_q8 && !head_dim.is_multiple_of(32)) {
        return Err(CudaError::invalid(
            op,
            if is_q8 {
                "head_dim must be a positive multiple of 32 <= 1024"
            } else {
                "head_dim must be in 1..=1024"
            },
        ));
    }
    let q_total = n_heads_q * head_dim;
    let kv_total = n_heads_k * head_dim;
    if kv_stride < kv_total || (is_q8 && blocks_per_row < kv_total / 32) {
        return Err(CudaError::invalid(op, "kv_stride/blocks_per_row too small"));
    }
    q_in.require_len(q_total, op)?;
    q_out.require_len(q_total, op)?;
    k_in.require_len(kv_total, op)?;
    v_in.require_len(kv_total, op)?;
    k_cache.require_len(cache_len * kv_stride, op)?;
    v_cache.require_len(cache_len * kv_stride, op)?;
    let (k_cache_ptr, v_cache_ptr, k_scales_ptr, v_scales_ptr, bpr_c) = if is_q8 {
        let ks = k_scales.ok_or_else(|| CudaError::invalid(op, "k_scales is required"))?;
        let vs = v_scales.ok_or_else(|| CudaError::invalid(op, "v_scales is required"))?;
        ks.require_len(cache_len * blocks_per_row, op)?;
        vs.require_len(cache_len * blocks_per_row, op)?;
        (
            k_cache.i8_ptr(op)?.cast::<std::ffi::c_void>(),
            v_cache.i8_ptr(op)?.cast::<std::ffi::c_void>(),
            ks.f32_ptr(op)?,
            vs.f32_ptr(op)?,
            dim(op, "blocks_per_row", blocks_per_row)?,
        )
    } else {
        (
            k_cache.u16_ptr(op)?.cast::<std::ffi::c_void>(),
            v_cache.u16_ptr(op)?.cast::<std::ffi::c_void>(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        )
    };
    let opt_buf = |b: Option<&DeviceBuffer>, need: usize| match b {
        Some(buf) => buf.require_len(need, op).and_then(|()| buf.f32_const(op)),
        None => Ok(std::ptr::null()),
    };
    let inv_ptr = if rope_half > 0 {
        let freq = inv_freq.ok_or_else(|| CudaError::invalid(op, "inv_freq is required"))?;
        freq.require_len(rope_half, op)?;
        freq.f64_const(op)?
    } else {
        std::ptr::null()
    };
    let (pos_ptr, rope_pos_ptr, pos_c, cache_pos_c) = match (step_meta, rope_pos_slot) {
        (Some(meta), Some(rope_slot)) => (
            meta.i32_const_at(op, 1)?,
            meta.i32_const_at(op, rope_slot)?,
            0,
            0,
        ),
        (Some(meta), None) => (meta.i32_const_at(op, 1)?, std::ptr::null(), 0, 0),
        (None, Some(_)) => {
            return Err(CudaError::invalid(op, "rope_pos_slot requires step_meta"));
        }
        (None, None) => (
            std::ptr::null(),
            std::ptr::null(),
            crate::count(op, "pos", pos)?,
            crate::count(op, "cache_pos", cache_pos)?,
        ),
    };
    let args = DecodeQkPrepStoreArgsC {
        q_in: q_in.f32_const(op)?,
        k_in: k_in.f32_const(op)?,
        v_in: v_in.f32_const(op)?,
        q_out: q_out.f32_ptr(op)?,
        k_cache: k_cache_ptr,
        k_scales: k_scales_ptr,
        v_cache: v_cache_ptr,
        v_scales: v_scales_ptr,
        q_bias: opt_buf(q_bias, q_total)?,
        k_bias: opt_buf(k_bias, kv_total)?,
        v_bias: opt_buf(v_bias, kv_total)?,
        q_w: opt_buf(q_w, head_dim)?,
        k_w: opt_buf(k_w, head_dim)?,
        v_ones: opt_buf(v_ones, head_dim)?,
        inv_freq: inv_ptr,
        pos_ptr,
        rope_pos_ptr,
        pos: pos_c,
        cache_pos: cache_pos_c,
        cache_len: dim(op, "cache_len", cache_len)?,
        kv_stride: dim(op, "kv_stride", kv_stride)?,
        blocks_per_row: bpr_c,
        rope_scale,
        head_dim: dim(op, "head_dim", head_dim)?,
        half: crate::count(op, "rope_half", rope_half)?,
        n_heads_q: dim(op, "n_heads_q", n_heads_q)?,
        n_heads_k: dim(op, "n_heads_k", n_heads_k)?,
        eps,
    };
    // SAFETY: all pointers inside `args` cover their validated shapes on a live stream.
    let code = unsafe {
        if is_q8 {
            mantleCudaDecodeQkPrepStoreKvQ8(&args, cuda.stream)
        } else {
            mantleCudaDecodeQkPrepStoreKvF16(&args, cuda.stream)
        }
    };
    check(code, op)
}

/// Fused Q/K norm+RoPE + V optional bias/norm + Q8 KV cache quantize & store,
/// optionally reading the RoPE position from `step_meta[rope_pos_slot]` while
/// keeping KV cache slot indexing on `step_meta[1]`.
#[allow(clippy::too_many_arguments)]
pub fn qk_prep_store_kv_q8_with_rope_slot(
    cuda: &Cuda,
    q_in: &DeviceBuffer,
    k_in: &DeviceBuffer,
    v_in: &DeviceBuffer,
    q_out: &mut DeviceBuffer,
    k_q_cache: &mut DeviceBuffer,
    k_scales: &mut DeviceBuffer,
    v_q_cache: &mut DeviceBuffer,
    v_scales: &mut DeviceBuffer,
    q_bias: Option<&DeviceBuffer>,
    k_bias: Option<&DeviceBuffer>,
    v_bias: Option<&DeviceBuffer>,
    q_w: Option<&DeviceBuffer>,
    k_w: Option<&DeviceBuffer>,
    v_ones: Option<&DeviceBuffer>,
    inv_freq: Option<&DeviceBuffer>,
    step_meta: Option<&DeviceBuffer>,
    rope_pos_slot: Option<usize>,
    pos: usize,
    cache_pos: usize,
    cache_len: usize,
    kv_stride: usize,
    blocks_per_row: usize,
    rope_scale: f32,
    head_dim: usize,
    rope_half: usize,
    n_heads_q: usize,
    n_heads_k: usize,
    eps: f32,
) -> Result<(), CudaError> {
    qk_prep_store_kv_inner(
        cuda,
        "mantleCudaDecodeQkPrepStoreKvQ8",
        true,
        q_in,
        k_in,
        v_in,
        q_out,
        k_q_cache,
        Some(k_scales),
        v_q_cache,
        Some(v_scales),
        q_bias,
        k_bias,
        v_bias,
        q_w,
        k_w,
        v_ones,
        inv_freq,
        step_meta,
        rope_pos_slot,
        pos,
        cache_pos,
        cache_len,
        kv_stride,
        blocks_per_row,
        rope_scale,
        head_dim,
        rope_half,
        n_heads_q,
        n_heads_k,
        eps,
    )
}

/// Fused Q/K norm+RoPE + V optional bias/norm + F16 KV cache store.
#[allow(clippy::too_many_arguments)]
pub fn qk_prep_store_kv_f16_with_rope_slot(
    cuda: &Cuda,
    q_in: &DeviceBuffer,
    k_in: &DeviceBuffer,
    v_in: &DeviceBuffer,
    q_out: &mut DeviceBuffer,
    k_f16_cache: &mut DeviceBuffer,
    v_f16_cache: &mut DeviceBuffer,
    q_bias: Option<&DeviceBuffer>,
    k_bias: Option<&DeviceBuffer>,
    v_bias: Option<&DeviceBuffer>,
    q_w: Option<&DeviceBuffer>,
    k_w: Option<&DeviceBuffer>,
    v_ones: Option<&DeviceBuffer>,
    inv_freq: Option<&DeviceBuffer>,
    step_meta: Option<&DeviceBuffer>,
    rope_pos_slot: Option<usize>,
    pos: usize,
    cache_pos: usize,
    cache_len: usize,
    kv_stride: usize,
    rope_scale: f32,
    head_dim: usize,
    rope_half: usize,
    n_heads_q: usize,
    n_heads_k: usize,
    eps: f32,
) -> Result<(), CudaError> {
    qk_prep_store_kv_inner(
        cuda,
        "mantleCudaDecodeQkPrepStoreKvF16",
        false,
        q_in,
        k_in,
        v_in,
        q_out,
        k_f16_cache,
        None,
        v_f16_cache,
        None,
        q_bias,
        k_bias,
        v_bias,
        q_w,
        k_w,
        v_ones,
        inv_freq,
        step_meta,
        rope_pos_slot,
        pos,
        cache_pos,
        cache_len,
        kv_stride,
        0,
        rope_scale,
        head_dim,
        rope_half,
        n_heads_q,
        n_heads_k,
        eps,
    )
}

/// The gated activation of an FFN, `out = act(gate) * up`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedActivation {
    Silu,
    Gelu,
}

/// `out = act(gate) * up` over `n` values, then the int8 blocks of `out`.
pub fn act_mul_quantize(
    cuda: &Cuda,
    activation: GatedActivation,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    quant: QuantTarget<'_>,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDecodeActMulQuant";
    let n_cuda = dim(OP, "n", n)?;
    out.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    up.require_len(n, OP)?;
    quant.xq.require_len(n.div_ceil(32) * 32, OP)?;
    quant.xs.require_len(n.div_ceil(32), OP)?;
    let act = match activation {
        GatedActivation::Silu => 1,
        GatedActivation::Gelu => 2,
    };
    // SAFETY: the activation buffers cover `n` values, the quantized buffers
    // cover its block count, and the stream is live.
    check(
        unsafe {
            mantleCudaDecodeActMulQuant(
                gate.f32_const(OP)?,
                up.f32_const(OP)?,
                out.f32_ptr(OP)?,
                quant.xq.i8_ptr(OP)?,
                quant.xs.f32_ptr(OP)?,
                n_cuda,
                act,
                cuda.stream,
            )
        },
        OP,
    )
}

/// How an embedding table is stored on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingFormat {
    Bf16,
    F32,
    /// int8 codes (32 per block) with one f32 scale per block.
    CachedInt8,
    /// The raw k4 payload: packed nibbles, f16 super scales, u8 sub scales.
    K4,
    /// The raw k6 payload: packed 6-bit codes (24B/block), f16 super scales, u8 sub scales.
    K6,
}

/// A resident embedding table: the buffers in their stored form.
pub struct EmbeddingTable<'a> {
    pub format: EmbeddingFormat,
    pub data: &'a DeviceBuffer,
    /// f32 block scales (cached int8) or f16 super scales (k4).
    pub scales: Option<&'a DeviceBuffer>,
    /// k4 sub scales.
    pub sub_scales: Option<&'a DeviceBuffer>,
    pub rows: usize,
    pub cols: usize,
    /// Elements per row of a dense table.
    pub stride: usize,
    pub blocks_per_row: usize,
}

/// Dequantizes row `token` of `table` into `out[..cols]`, applying each
/// multiplier that is not `1.0` as its own rounding.
pub fn embed_gather(
    cuda: &Cuda,
    table: &EmbeddingTable<'_>,
    token: usize,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), CudaError> {
    embed_gather_inner(cuda, table, Some(token), None, out, multiplier, mu_p)
}

/// Dequantizes the row indexed by `step_meta[0]` from `table` into
/// `out[..cols]`, for whole-token CUDA graph capture.
pub fn embed_gather_dev(
    cuda: &Cuda,
    table: &EmbeddingTable<'_>,
    step_meta: &DeviceBuffer,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), CudaError> {
    embed_gather_inner(cuda, table, None, Some(step_meta), out, multiplier, mu_p)
}

fn embed_gather_inner(
    cuda: &Cuda,
    table: &EmbeddingTable<'_>,
    token: Option<usize>,
    step_meta: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDecodeEmbedGather";
    if let Some(tok) = token
        && tok >= table.rows
    {
        return Err(CudaError::invalid(
            OP,
            format!("token {tok} is outside {} rows", table.rows),
        ));
    }
    out.require_len(table.cols, OP)?;
    let missing = |what: &str| CudaError::invalid(OP, format!("{what} is required"));
    let (data, scales, sub_scales, format): (_, _, _, i32) = match table.format {
        EmbeddingFormat::Bf16 => (
            table.data.u16_const(OP)?.cast(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        ),
        EmbeddingFormat::F32 => (
            table.data.f32_const(OP)?.cast(),
            std::ptr::null(),
            std::ptr::null(),
            1,
        ),
        EmbeddingFormat::CachedInt8 => (
            table.data.i8_const(OP)?.cast(),
            table
                .scales
                .ok_or_else(|| missing("scales"))?
                .f32_const(OP)?
                .cast(),
            std::ptr::null(),
            2,
        ),
        EmbeddingFormat::K4 | EmbeddingFormat::K6 => (
            table.data.u8_const(OP)?.cast(),
            table
                .scales
                .ok_or_else(|| missing("super scales"))?
                .u16_const(OP)?
                .cast(),
            table
                .sub_scales
                .ok_or_else(|| missing("sub scales"))?
                .u8_const(OP)?
                .cast(),
            if table.format == EmbeddingFormat::K6 {
                4
            } else {
                3
            },
        ),
    };
    let cols_c = dim(OP, "cols", table.cols)?;
    let stride_c = dim(OP, "stride", table.stride.max(1))?;
    let bpr_c = dim(OP, "blocks_per_row", table.blocks_per_row.max(1))?;
    let out_ptr = out.f32_ptr(OP)?;
    let status = match step_meta {
        Some(meta) => {
            let row_ptr = meta.i32_const_at(OP, 0)?;
            // SAFETY: `table` buffers and `out` cover their checked shapes,
            // `row_ptr` points into live `step_meta`, and `cuda.stream` is live.
            unsafe {
                mantleCudaDecodeEmbedGatherDev(
                    out_ptr,
                    data,
                    scales,
                    sub_scales,
                    format,
                    row_ptr,
                    cols_c,
                    stride_c,
                    bpr_c,
                    multiplier,
                    mu_p,
                    cuda.stream,
                )
            }
        }
        None => {
            let tok = token.expect("token or step_meta");
            let row_c = dim(OP, "token", tok + 1)? - 1;
            // SAFETY: the table buffers were sized for `rows` rows of this
            // format when the weight was uploaded, `tok < rows`, `out` holds
            // `cols` floats, and the stream is live.
            unsafe {
                mantleCudaDecodeEmbedGather(
                    out_ptr,
                    data,
                    scales,
                    sub_scales,
                    format,
                    row_c,
                    cols_c,
                    stride_c,
                    bpr_c,
                    multiplier,
                    mu_p,
                    cuda.stream,
                )
            }
        }
    };
    check(status, OP)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        add_vectors, apply_rope_inplace, apply_rope_pair, gelu_mul_n, quant_decode_quantize_x,
        rmsnorm, rmsnorm_rows, rmsnorm_rows_pair, round_bf16_n, scale_f32_in_place, silu_mul_n,
    };

    fn device() -> Option<Cuda> {
        match Cuda::new() {
            Ok(cuda) => Some(cuda),
            Err(error) if error.is_unavailable() => {
                mantle_testkit::skip!("skipping fused decode test: {error}");
                None
            }
            Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
        }
    }

    /// Deterministic values in roughly `[-scale, scale]`, with a few large ones
    /// so the quantiser sees blocks with different peaks.
    fn values(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let unit = (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                let spike = if i % 97 == 0 { 8.0 } else { 1.0 };
                unit * scale * spike
            })
            .collect()
    }

    fn upload(cuda: &Cuda, data: &[f32]) -> DeviceBuffer {
        cuda.alloc_from(data).expect("upload")
    }

    fn read(cuda: &Cuda, buffer: &DeviceBuffer) -> Vec<f32> {
        let mut out = vec![0.0; buffer.len()];
        buffer.download(cuda, &mut out).expect("download");
        out
    }

    fn read_i8(cuda: &Cuda, buffer: &DeviceBuffer) -> Vec<i8> {
        let mut out = vec![0; buffer.len()];
        buffer.download_i8(cuda, &mut out).expect("download");
        out
    }

    /// Asserts that pre-quantized `(xq, xs)` match `quant_decode_quantize_x(out)`
    /// bit-for-bit across all padded `blocks * 32` lanes and all block scales.
    pub(crate) fn assert_quant_matches_reference(
        cuda: &Cuda,
        out: &DeviceBuffer,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        cols: usize,
    ) {
        let blocks = cols.div_ceil(32);
        let mut xq_ref = cuda.alloc_i8(blocks * 32).expect("alloc xq_ref");
        let mut xs_ref = cuda.alloc_f32(blocks).expect("alloc xs_ref");
        quant_decode_quantize_x(cuda, &mut xq_ref, &mut xs_ref, out, cols, blocks)
            .expect("quant_decode_quantize_x");
        assert_eq!(
            read_i8(cuda, xq),
            read_i8(cuda, &xq_ref),
            "xq mismatch for cols={cols}"
        );
        let got_scales: Vec<u32> = read(cuda, xs).into_iter().map(f32::to_bits).collect();
        let want_scales: Vec<u32> = read(cuda, &xs_ref).into_iter().map(f32::to_bits).collect();
        assert_eq!(
            got_scales, want_scales,
            "xs scale bits mismatch for cols={cols}"
        );
    }

    /// Largest `|a - b| / (|b| + floor)`.
    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs() / (b.abs() + 1e-3))
            .fold(0.0, f32::max)
    }

    /// Scales within `scale_tol` relative and codes at most `steps` apart.
    /// Zero for both demands the same bytes.
    fn assert_quant_close(
        cuda: &Cuda,
        got: (&DeviceBuffer, &DeviceBuffer),
        want: (&DeviceBuffer, &DeviceBuffer),
        cols: usize,
        scale_tol: f32,
        steps: i32,
    ) {
        let (gq, wq) = (read_i8(cuda, got.0), read_i8(cuda, want.0));
        let blocks = cols.div_ceil(32);
        let (gs, ws) = (read(cuda, got.1), read(cuda, want.1));
        let scale_err = max_rel(&gs[..blocks], &ws[..blocks]);
        assert!(scale_err <= scale_tol, "scales differ by {scale_err}");
        let worst = gq[..cols]
            .iter()
            .zip(&wq[..cols])
            .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
            .max()
            .unwrap_or(0);
        assert!(worst <= steps, "int8 codes differ by {worst}");
    }

    struct Case {
        post: bool,
        scale: f32,
        round_x: bool,
        round_norm: bool,
        quant: bool,
        branch: bool,
    }

    fn check_residual_rmsnorm(cuda: &Cuda, n: usize, case: &Case) {
        let eps = 1e-5;
        let x0 = values(n, 1, 1.5);
        let branch = values(n, 2, 0.7);
        let post_w = values(n, 3, 0.5)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let norm_w = values(n, 4, 0.5)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let cols = n;
        let blocks = cols.div_ceil(32);

        // Unfused sequence, as the decode loop ran it before fusion.
        let mut x_ref = upload(cuda, &x0);
        let mut norm_ref = cuda.alloc_f32(n).unwrap();
        let mut xq_ref = cuda.alloc_i8(blocks * 32).unwrap();
        let mut xs_ref = cuda.alloc_f32(blocks).unwrap();
        let (b_dev, post_dev, norm_dev) = (
            upload(cuda, &branch),
            upload(cuda, &post_w),
            upload(cuda, &norm_w),
        );
        if case.branch {
            let mut b = upload(cuda, &branch);
            if case.post {
                let mut tmp = cuda.alloc_f32(n).unwrap();
                rmsnorm(cuda, &mut tmp, &b_dev, &post_dev, eps).unwrap();
                b = tmp;
            }
            if case.scale != 1.0 {
                scale_f32_in_place(cuda, &mut b, case.scale).unwrap();
            }
            add_vectors(cuda, &mut x_ref, &b).unwrap();
            if case.round_x {
                round_bf16_n(cuda, &mut x_ref, n).unwrap();
            }
        }
        rmsnorm(cuda, &mut norm_ref, &x_ref, &norm_dev, eps).unwrap();
        if case.round_norm {
            round_bf16_n(cuda, &mut norm_ref, n).unwrap();
        }
        if case.quant {
            quant_decode_quantize_x(cuda, &mut xq_ref, &mut xs_ref, &norm_ref, cols, blocks)
                .unwrap();
        }

        // Fused.
        let mut x = upload(cuda, &x0);
        let mut norm = cuda.alloc_f32(n).unwrap();
        let mut xq = cuda.alloc_i8(blocks * 32).unwrap();
        let mut xs = cuda.alloc_f32(blocks).unwrap();
        ResidualRmsNorm {
            x: &mut x,
            branch: case.branch.then_some(&b_dev),
            post_weight: (case.branch && case.post).then_some(&post_dev),
            scale: case.scale,
            norm_weight: &norm_dev,
            out: &mut norm,
            quant: case.quant.then_some(QuantTarget {
                xq: &mut xq,
                xs: &mut xs,
                cols,
            }),
            eps,
            n,
            round_x: case.round_x,
            round_norm: case.round_norm,
        }
        .run(cuda)
        .unwrap();

        let x_err = max_rel(&read(cuda, &x), &read(cuda, &x_ref));
        let n_err = max_rel(&read(cuda, &norm), &read(cuda, &norm_ref));
        // A quantised row without BF16 rounding takes the wide block, which
        // sums in its own order; everything else reduces in the order of the
        // standalone kernel, so the fused result is the unfused one bit for
        // bit. BF16 rounding would turn any other order into a visible step,
        // which is why the rounding cases never go wide.
        let wide = case.quant && !case.round_x && !case.round_norm;
        if !wide {
            assert!(
                x_err == 0.0 && n_err == 0.0,
                "n={n}: x {x_err}, norm {n_err}"
            );
            if case.quant {
                assert_quant_close(cuda, (&xq, &xs), (&xq_ref, &xs_ref), cols, 0.0, 0);
            }
            return;
        }
        // The un-normed residual stands in for a wrong answer, so the bound
        // is shown to separate a reordered sum from a wrong one.
        let wrong = max_rel(&read(cuda, &norm), &read(cuda, &x_ref));
        eprintln!("n={n} wide: x {x_err:.3e}, norm {n_err:.3e}, un-normed {wrong:.3e}");
        // max_rel floors the divisor at 1e-3, so one ulp on an element near
        // zero reads as about 1e-5.
        assert!(
            x_err < 3e-5 && n_err < 3e-5,
            "n={n}: x {x_err}, norm {n_err}"
        );
        assert!(wrong > 1e-2, "n={n}: un-normed residual scored {wrong}");
        // A value at a rounding tie lands either side when its input differs
        // in the last bit.
        assert_quant_close(cuda, (&xq, &xs), (&xq_ref, &xs_ref), cols, 1e-6, 1);
    }

    #[test]
    fn residual_rmsnorm_matches_the_unfused_sequence() {
        let Some(cuda) = device() else { return };
        for n in [96, 320, 2048, 2560, 4096] {
            for (post, scale, round, quant, branch) in [
                (false, 1.0, false, true, true),
                (false, 0.22, false, true, true),
                (true, 0.22, false, true, true),
                (true, 1.0, true, true, true),
                (false, 1.0, false, false, false),
                (false, 1.0, false, true, false),
                (false, 1.0, false, false, true),
            ] {
                check_residual_rmsnorm(
                    &cuda,
                    n,
                    &Case {
                        post,
                        scale,
                        round_x: round,
                        round_norm: round,
                        quant,
                        branch,
                    },
                );
            }
        }
    }

    #[test]
    fn act_mul_quantize_matches_activation_then_quantise() {
        let Some(cuda) = device() else { return };
        for n in [32, 100, 2048, 8192] {
            for (fused_act, gelu) in [
                (GatedActivation::Silu, false),
                (GatedActivation::Gelu, true),
            ] {
                let gate = upload(&cuda, &values(n, 5, 2.0));
                let up = upload(&cuda, &values(n, 6, 2.0));
                let blocks = n.div_ceil(32);
                let mut want = cuda.alloc_f32(n).unwrap();
                if gelu {
                    gelu_mul_n(&cuda, &mut want, &gate, &up, n).unwrap();
                } else {
                    silu_mul_n(&cuda, &mut want, &gate, &up, n).unwrap();
                }
                let mut xq_ref = cuda.alloc_i8(blocks * 32).unwrap();
                let mut xs_ref = cuda.alloc_f32(blocks).unwrap();
                quant_decode_quantize_x(&cuda, &mut xq_ref, &mut xs_ref, &want, n, blocks).unwrap();

                let mut out = cuda.alloc_f32(n).unwrap();
                let mut xq = cuda.alloc_i8(blocks * 32).unwrap();
                let mut xs = cuda.alloc_f32(blocks).unwrap();
                act_mul_quantize(
                    &cuda,
                    fused_act,
                    &mut out,
                    &gate,
                    &up,
                    QuantTarget {
                        xq: &mut xq,
                        xs: &mut xs,
                        cols: n,
                    },
                    n,
                )
                .unwrap();
                // Same expressions as the unfused kernels, so exact.
                assert_eq!(read(&cuda, &out), read(&cuda, &want), "n={n} gelu={gelu}");
                assert_eq!(read_i8(&cuda, &xq)[..n], read_i8(&cuda, &xq_ref)[..n]);
                assert_eq!(read(&cuda, &xs), read(&cuda, &xs_ref));
            }
        }
    }

    struct PrepCase {
        q_norm: bool,
        k_norm: bool,
        bias: bool,
        rope_half: usize,
        with_k: bool,
        rope_scale: f32,
    }

    fn check_qk_prep(cuda: &Cuda, head_dim: usize, case: &PrepCase) {
        let (hq, hk, eps, pos) = (8, 2, 1e-6, 1234);
        let q_in = values(hq * head_dim, 7, 1.0);
        let k_in = values(hk * head_dim, 8, 1.0);
        let q_bias = values(hq * head_dim, 9, 0.3);
        let k_bias = values(hk * head_dim, 10, 0.3);
        let q_w: Vec<f32> = values(head_dim, 11, 0.4).iter().map(|v| v + 1.0).collect();
        let k_w: Vec<f32> = values(head_dim, 12, 0.4).iter().map(|v| v + 1.0).collect();
        let half = case.rope_half;
        let inv_freq: Vec<f64> = (0..half.max(1))
            .map(|i| 10000f64.powf(-(i as f64) / half.max(1) as f64))
            .collect();
        let inv_dev = cuda.alloc_from_f64(&inv_freq).unwrap();
        let (qw_dev, kw_dev) = (upload(cuda, &q_w), upload(cuda, &k_w));
        let (qb_dev, kb_dev) = (upload(cuda, &q_bias), upload(cuda, &k_bias));

        // Unfused: bias in place, norm or copy, then RoPE.
        let (mut q, mut k) = (upload(cuda, &q_in), upload(cuda, &k_in));
        if case.bias {
            crate::add_vectors_n(cuda, &mut q, &qb_dev, hq * head_dim).unwrap();
            if case.with_k {
                crate::add_vectors_n(cuda, &mut k, &kb_dev, hk * head_dim).unwrap();
            }
        }
        let mut q_ref = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_ref = cuda.alloc_f32(hk * head_dim).unwrap();
        match (case.q_norm, case.k_norm && case.with_k) {
            (true, true) => rmsnorm_rows_pair(
                cuda, &mut q_ref, &q, &qw_dev, &mut k_ref, &k, &kw_dev, eps, head_dim, hq, hk,
            )
            .unwrap(),
            (qn, kn) => {
                if qn {
                    rmsnorm_rows(cuda, &mut q_ref, &q, &qw_dev, eps, head_dim, hq).unwrap();
                } else {
                    q.copy_device_range(cuda, &q_ref, 0, &q, 0, hq * head_dim)
                        .unwrap();
                }
                if case.with_k {
                    if kn {
                        rmsnorm_rows(cuda, &mut k_ref, &k, &kw_dev, eps, head_dim, hk).unwrap();
                    } else {
                        k.copy_device_range(cuda, &k_ref, 0, &k, 0, hk * head_dim)
                            .unwrap();
                    }
                }
            }
        }
        if half > 0 {
            if case.with_k {
                apply_rope_pair(
                    cuda,
                    &mut q_ref,
                    &mut k_ref,
                    &inv_dev,
                    pos as i32,
                    case.rope_scale,
                    head_dim,
                    half,
                    hq,
                    hk,
                )
                .unwrap();
            } else {
                apply_rope_inplace(
                    cuda,
                    &mut q_ref,
                    &inv_dev,
                    pos as i32,
                    case.rope_scale,
                    head_dim,
                    half,
                    hq,
                )
                .unwrap();
            }
        }

        // Fused.
        let (q_src, k_src) = (upload(cuda, &q_in), upload(cuda, &k_in));
        let mut q_out = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_out = cuda.alloc_f32(hk * head_dim).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_src,
                output: &mut q_out,
                bias: case.bias.then_some(&qb_dev),
                norm_weight: case.q_norm.then_some(&qw_dev),
                heads: hq,
            },
            k: case.with_k.then_some(QkSide {
                input: &k_src,
                output: &mut k_out,
                bias: case.bias.then_some(&kb_dev),
                norm_weight: case.k_norm.then_some(&kw_dev),
                heads: hk,
            }),
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos,
            rope_scale: case.rope_scale,
            eps,
        }
        .run(cuda)
        .unwrap();

        let q_err = max_rel(&read(cuda, &q_out), &read(cuda, &q_ref));
        assert!(q_err == 0.0, "head_dim {head_dim}: q {q_err}");
        if case.with_k {
            let k_err = max_rel(&read(cuda, &k_out), &read(cuda, &k_ref));
            assert!(k_err == 0.0, "head_dim {head_dim}: k {k_err}");
        }
        // The inputs are left intact, which the decode loop relies on.
        assert_eq!(read(cuda, &q_src), q_in);
    }

    #[test]
    fn qk_prep_matches_bias_norm_rope() {
        let Some(cuda) = device() else { return };
        for head_dim in [64, 128, 256] {
            for (q_norm, k_norm, bias, rope_half, with_k, rope_scale) in [
                (false, false, false, head_dim / 2, true, 1.0),
                (true, true, false, head_dim / 2, true, 1.0),
                (true, true, true, head_dim / 2, true, 1.0),
                (true, false, false, head_dim / 2, true, 1.0),
                (false, true, true, head_dim / 4, true, 1.0),
                (true, false, true, head_dim / 2, false, 1.0),
                (false, false, true, 0, true, 1.0),
                (true, true, false, head_dim / 2, true, 1.3),
            ] {
                check_qk_prep(
                    &cuda,
                    head_dim,
                    &PrepCase {
                        q_norm,
                        k_norm,
                        bias,
                        rope_half,
                        with_k,
                        rope_scale,
                    },
                );
            }
        }
    }

    #[test]
    fn dev_meta_embed_gather_and_qk_prep_match_scalar_bit_for_bit() {
        let Some(cuda) = device() else { return };
        let step_meta = cuda.alloc_i32(2).unwrap();

        // 1. embed_gather_dev vs embed_gather across Bf16/F32/CachedInt8/K4.
        let (rows, cols) = (8usize, 64usize);
        let bpr = cols / 32;
        let bf16_raw: Vec<u16> = values(rows * cols, 31, 1.0)
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        let bf16_buf = cuda.alloc_bf16(bf16_raw.len()).unwrap();
        bf16_buf.upload_u16(&cuda, &bf16_raw).unwrap();
        let f32_buf = upload(&cuda, &values(rows * cols, 32, 1.0));
        let i8_raw: Vec<i8> = (0..(rows * cols))
            .map(|i| ((i as i32 * 13 + 5) % 251 - 125) as i8)
            .collect();
        let i8_buf = cuda.alloc_i8(i8_raw.len()).unwrap();
        i8_buf.upload_i8(&cuda, &i8_raw).unwrap();
        let i8_sc = upload(&cuda, &values(rows * bpr, 33, 0.2));
        let k4_nib: Vec<u8> = (0..(rows * bpr * 16))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let k4_sup: Vec<u16> = vec![0x3C00; rows * bpr.div_ceil(8)];
        let k4_sub: Vec<u8> = (0..(rows * bpr)).map(|i| ((i % 63) + 1) as u8).collect();
        let k4_buf = cuda.alloc_u8(k4_nib.len()).unwrap();
        k4_buf.upload_u8(&cuda, &k4_nib).unwrap();
        let k4_sup_buf = cuda.alloc_f16(k4_sup.len()).unwrap();
        k4_sup_buf.upload_u16(&cuda, &k4_sup).unwrap();
        let k4_sub_buf = cuda.alloc_u8(k4_sub.len()).unwrap();
        k4_sub_buf.upload_u8(&cuda, &k4_sub).unwrap();

        let tables = [
            EmbeddingTable {
                format: EmbeddingFormat::Bf16,
                data: &bf16_buf,
                scales: None,
                sub_scales: None,
                rows,
                cols,
                stride: cols,
                blocks_per_row: bpr,
            },
            EmbeddingTable {
                format: EmbeddingFormat::F32,
                data: &f32_buf,
                scales: None,
                sub_scales: None,
                rows,
                cols,
                stride: cols,
                blocks_per_row: bpr,
            },
            EmbeddingTable {
                format: EmbeddingFormat::CachedInt8,
                data: &i8_buf,
                scales: Some(&i8_sc),
                sub_scales: None,
                rows,
                cols,
                stride: cols,
                blocks_per_row: bpr,
            },
            EmbeddingTable {
                format: EmbeddingFormat::K4,
                data: &k4_buf,
                scales: Some(&k4_sup_buf),
                sub_scales: Some(&k4_sub_buf),
                rows,
                cols,
                stride: cols,
                blocks_per_row: bpr,
            },
        ];

        for (t_idx, table) in tables.iter().enumerate() {
            let mut out_scalar = cuda.alloc_f32(cols).unwrap();
            let mut out_dev = cuda.alloc_f32(cols).unwrap();
            let mut out_wrong = cuda.alloc_f32(cols).unwrap();
            for &tok in &[0usize, 3, 7] {
                embed_gather(&cuda, table, tok, &mut out_scalar, 0.75, 1.25).unwrap();
                step_meta.upload_i32_async(&cuda, &[tok as i32, 0]).unwrap();
                embed_gather_dev(&cuda, table, &step_meta, &mut out_dev, 0.75, 1.25).unwrap();
                let want = read(&cuda, &out_scalar);
                let got = read(&cuda, &out_dev);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "embed_gather_dev bit mismatch table={t_idx} tok={tok}"
                );
                let other = (tok + 1) % rows;
                step_meta
                    .upload_i32_async(&cuda, &[other as i32, 0])
                    .unwrap();
                embed_gather_dev(&cuda, table, &step_meta, &mut out_wrong, 0.75, 1.25).unwrap();
                assert_ne!(read(&cuda, &out_wrong), want);
            }
        }

        // 2. QkPrep::run_with_dev_pos vs QkPrep::run bit-for-bit across positions.
        let (head_dim, hq, hk, half, eps) = (64usize, 4usize, 2usize, 32usize, 1e-6f32);
        let q_src = upload(&cuda, &values(hq * head_dim, 41, 1.0));
        let k_src = upload(&cuda, &values(hk * head_dim, 42, 1.0));
        let q_w = upload(&cuda, &values(head_dim, 43, 0.4));
        let k_w = upload(&cuda, &values(head_dim, 44, 0.4));
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 10000f64.powf(-(i as f64) / half as f64))
            .collect();
        let inv_dev = cuda.alloc_from_f64(&inv_freq).unwrap();
        let mut q_scalar = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_scalar = cuda.alloc_f32(hk * head_dim).unwrap();
        let mut q_dev = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_dev = cuda.alloc_f32(hk * head_dim).unwrap();
        for &pos in &[0usize, 17, 1234] {
            QkPrep {
                q: QkSide {
                    input: &q_src,
                    output: &mut q_scalar,
                    bias: None,
                    norm_weight: Some(&q_w),
                    heads: hq,
                },
                k: Some(QkSide {
                    input: &k_src,
                    output: &mut k_scalar,
                    bias: None,
                    norm_weight: Some(&k_w),
                    heads: hk,
                }),
                head_dim,
                rope_half: half,
                inv_freq: &inv_dev,
                pos,
                rope_scale: 1.0,
                eps,
            }
            .run(&cuda)
            .unwrap();
            step_meta.upload_i32_async(&cuda, &[0, pos as i32]).unwrap();
            QkPrep {
                q: QkSide {
                    input: &q_src,
                    output: &mut q_dev,
                    bias: None,
                    norm_weight: Some(&q_w),
                    heads: hq,
                },
                k: Some(QkSide {
                    input: &k_src,
                    output: &mut k_dev,
                    bias: None,
                    norm_weight: Some(&k_w),
                    heads: hk,
                }),
                head_dim,
                rope_half: half,
                inv_freq: &inv_dev,
                pos: 0,
                rope_scale: 1.0,
                eps,
            }
            .run_with_dev_pos(&cuda, &step_meta)
            .unwrap();
            assert_eq!(
                read(&cuda, &q_dev)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                read(&cuda, &q_scalar)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "QkPrep dev pos q mismatch at pos={pos}"
            );
            assert_eq!(
                read(&cuda, &k_dev)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                read(&cuda, &k_scalar)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "QkPrep dev pos k mismatch at pos={pos}"
            );
        }
        // Wrong pos discrimination against pos=1234.
        let mut q_wrong = cuda.alloc_f32(hq * head_dim).unwrap();
        step_meta.upload_i32_async(&cuda, &[0, 5]).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_src,
                output: &mut q_wrong,
                bias: None,
                norm_weight: Some(&q_w),
                heads: hq,
            },
            k: None,
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos: 0,
            rope_scale: 1.0,
            eps,
        }
        .run_with_dev_pos(&cuda, &step_meta)
        .unwrap();
        assert_ne!(read(&cuda, &q_wrong), read(&cuda, &q_scalar));
    }

    #[test]
    fn batched_residual_rmsnorm_and_qk_prep_match_single_row_bit_for_bit() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows = 7usize;
        let width = 512usize;
        let blocks = width / 32;
        let eps = 1e-5f32;
        let x_init: Vec<f32> = (0..rows * width)
            .map(|i| (((i * 31 + 11) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let branch: Vec<f32> = (0..rows * width)
            .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let post_w: Vec<f32> = (0..width).map(|i| 0.8 + ((i % 17) as f32) * 0.02).collect();
        let norm_w: Vec<f32> = (0..width).map(|i| 0.9 + ((i % 13) as f32) * 0.03).collect();

        let mut d_x_batch = cuda.alloc_from(&x_init).unwrap();
        let d_branch = cuda.alloc_from(&branch).unwrap();
        let d_post = cuda.alloc_from(&post_w).unwrap();
        let d_norm = cuda.alloc_from(&norm_w).unwrap();
        let mut d_out_batch = cuda.alloc_f32(rows * width).unwrap();
        let mut d_xq_batch = cuda.alloc_i8(rows * width).unwrap();
        let mut d_xs_batch = cuda.alloc_f32(rows * blocks).unwrap();
        ResidualRmsNorm {
            x: &mut d_x_batch,
            branch: Some(&d_branch),
            post_weight: Some(&d_post),
            scale: 0.75,
            norm_weight: &d_norm,
            out: &mut d_out_batch,
            quant: Some(QuantTarget {
                xq: &mut d_xq_batch,
                xs: &mut d_xs_batch,
                cols: width,
            }),
            eps,
            n: width,
            round_x: true,
            round_norm: true,
        }
        .run_rows(&cuda, rows)
        .unwrap();

        let got_x = read(&cuda, &d_x_batch);
        let got_out = read(&cuda, &d_out_batch);
        let got_xs = read(&cuda, &d_xs_batch);
        let mut got_xq = vec![0i8; rows * width];
        d_xq_batch.download_i8(&cuda, &mut got_xq).unwrap();

        for r in 0..rows {
            let mut rx = cuda
                .alloc_from(&x_init[r * width..(r + 1) * width])
                .unwrap();
            let rb = cuda
                .alloc_from(&branch[r * width..(r + 1) * width])
                .unwrap();
            let mut rout = cuda.alloc_f32(width).unwrap();
            let mut rxq = cuda.alloc_i8(width).unwrap();
            let mut rxs = cuda.alloc_f32(blocks).unwrap();
            ResidualRmsNorm {
                x: &mut rx,
                branch: Some(&rb),
                post_weight: Some(&d_post),
                scale: 0.75,
                norm_weight: &d_norm,
                out: &mut rout,
                quant: Some(QuantTarget {
                    xq: &mut rxq,
                    xs: &mut rxs,
                    cols: width,
                }),
                eps,
                n: width,
                round_x: true,
                round_norm: true,
            }
            .run(&cuda)
            .unwrap();
            assert_eq!(got_x[r * width..(r + 1) * width], read(&cuda, &rx));
            assert_eq!(got_out[r * width..(r + 1) * width], read(&cuda, &rout));
            assert_eq!(got_xs[r * blocks..(r + 1) * blocks], read(&cuda, &rxs));
            let mut want_xq = vec![0i8; width];
            rxq.download_i8(&cuda, &mut want_xq).unwrap();
            assert_eq!(got_xq[r * width..(r + 1) * width], want_xq);
        }

        // Batched QkPrep against row-by-row QkPrep (both head_dim=128 staged and 512 direct).
        for head_dim in [128usize, 512] {
            let hq = 4usize;
            let hk = 2usize;
            let half = head_dim / 2;
            let start_pos = 17usize;
            let q_in: Vec<f32> = (0..rows * hq * head_dim)
                .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let k_in: Vec<f32> = (0..rows * hk * head_dim)
                .map(|i| (((i * 17 + 7) % 79) as f32 - 39.0) * 0.02)
                .collect();
            let q_bias: Vec<f32> = (0..hq * head_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.01)
                .collect();
            let k_bias: Vec<f32> = (0..hk * head_dim)
                .map(|i| ((i % 15) as f32 - 7.0) * 0.01)
                .collect();
            let q_w: Vec<f32> = (0..head_dim)
                .map(|i| 0.8 + (i % 11) as f32 * 0.03)
                .collect();
            let k_w: Vec<f32> = (0..head_dim)
                .map(|i| 0.7 + (i % 13) as f32 * 0.02)
                .collect();
            let inv_freq: Vec<f64> = (0..half)
                .map(|i| 10000.0f64.powf(-(2.0 * i as f64) / head_dim as f64))
                .collect();

            let d_qin = cuda.alloc_from(&q_in).unwrap();
            let d_kin = cuda.alloc_from(&k_in).unwrap();
            let d_qbias = cuda.alloc_from(&q_bias).unwrap();
            let d_kbias = cuda.alloc_from(&k_bias).unwrap();
            let d_qw = cuda.alloc_from(&q_w).unwrap();
            let d_kw = cuda.alloc_from(&k_w).unwrap();
            let d_inv = cuda.alloc_from_f64(&inv_freq).unwrap();
            let mut d_qout = cuda.alloc_f32(rows * hq * head_dim).unwrap();
            let mut d_kout = cuda.alloc_f32(rows * hk * head_dim).unwrap();
            QkPrep {
                q: QkSide {
                    input: &d_qin,
                    output: &mut d_qout,
                    bias: Some(&d_qbias),
                    norm_weight: Some(&d_qw),
                    heads: hq,
                },
                k: Some(QkSide {
                    input: &d_kin,
                    output: &mut d_kout,
                    bias: Some(&d_kbias),
                    norm_weight: Some(&d_kw),
                    heads: hk,
                }),
                head_dim,
                rope_half: half,
                inv_freq: &d_inv,
                pos: start_pos,
                rope_scale: 1.0,
                eps,
            }
            .run_rows(&cuda, rows)
            .unwrap();
            let got_q = read(&cuda, &d_qout);
            let got_k = read(&cuda, &d_kout);
            let q_stride = hq * head_dim;
            let k_stride = hk * head_dim;
            for r in 0..rows {
                let rq_in = cuda
                    .alloc_from(&q_in[r * q_stride..(r + 1) * q_stride])
                    .unwrap();
                let rk_in = cuda
                    .alloc_from(&k_in[r * k_stride..(r + 1) * k_stride])
                    .unwrap();
                let mut rq_out = cuda.alloc_f32(q_stride).unwrap();
                let mut rk_out = cuda.alloc_f32(k_stride).unwrap();
                QkPrep {
                    q: QkSide {
                        input: &rq_in,
                        output: &mut rq_out,
                        bias: Some(&d_qbias),
                        norm_weight: Some(&d_qw),
                        heads: hq,
                    },
                    k: Some(QkSide {
                        input: &rk_in,
                        output: &mut rk_out,
                        bias: Some(&d_kbias),
                        norm_weight: Some(&d_kw),
                        heads: hk,
                    }),
                    head_dim,
                    rope_half: half,
                    inv_freq: &d_inv,
                    pos: start_pos + r,
                    rope_scale: 1.0,
                    eps,
                }
                .run(&cuda)
                .unwrap();
                assert_eq!(
                    got_q[r * q_stride..(r + 1) * q_stride],
                    read(&cuda, &rq_out)
                );
                assert_eq!(
                    got_k[r * k_stride..(r + 1) * k_stride],
                    read(&cuda, &rk_out)
                );
            }
            assert_ne!(got_q[..q_stride], got_q[q_stride..2 * q_stride]);
        }
    }

    #[test]
    fn separate_rope_pos_slot_rotates_at_rope_pos_and_stores_at_kv_slot() {
        let _guard = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else {
            return;
        };
        let (head_dim, hq, hk, half, eps) = (64usize, 4usize, 2usize, 32usize, 1e-6f32);
        let cache_len = 16usize;
        let kv_stride = hk * head_dim;
        let blocks_per_row = kv_stride / 32;
        let q_in = upload(&cuda, &values(hq * head_dim, 61, 1.0));
        let k_in = upload(&cuda, &values(kv_stride, 62, 1.0));
        let v_in = upload(&cuda, &values(kv_stride, 63, 1.0));
        let q_w = upload(&cuda, &values(head_dim, 64, 0.5));
        let k_w = upload(&cuda, &values(head_dim, 65, 0.5));
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 10000.0f64.powf(-(i as f64) / half as f64))
            .collect();
        let inv_dev = cuda.alloc_from_f64(&inv_freq).unwrap();

        // 1. QkPrep::run_with_dev_pos_at(..., 2) with [0, kv_pos=10, rope_pos=3].
        let step_meta3 = cuda.alloc_i32(3).unwrap();
        step_meta3.upload_i32(&cuda, &[0, 10, 3]).unwrap();
        let mut q_at = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_at = cuda.alloc_f32(kv_stride).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_in,
                output: &mut q_at,
                bias: None,
                norm_weight: Some(&q_w),
                heads: hq,
            },
            k: Some(QkSide {
                input: &k_in,
                output: &mut k_at,
                bias: None,
                norm_weight: Some(&k_w),
                heads: hk,
            }),
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos: 99,
            rope_scale: 1.0,
            eps,
        }
        .run_with_dev_pos_at(&cuda, &step_meta3, 2)
        .unwrap();

        let mut q_ref3 = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_ref3 = cuda.alloc_f32(kv_stride).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_in,
                output: &mut q_ref3,
                bias: None,
                norm_weight: Some(&q_w),
                heads: hq,
            },
            k: Some(QkSide {
                input: &k_in,
                output: &mut k_ref3,
                bias: None,
                norm_weight: Some(&k_w),
                heads: hk,
            }),
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos: 3,
            rope_scale: 1.0,
            eps,
        }
        .run(&cuda)
        .unwrap();

        let mut q_slot1 = cuda.alloc_f32(hq * head_dim).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_in,
                output: &mut q_slot1,
                bias: None,
                norm_weight: Some(&q_w),
                heads: hq,
            },
            k: None,
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos: 0,
            rope_scale: 1.0,
            eps,
        }
        .run_with_dev_pos(&cuda, &step_meta3)
        .unwrap();

        let q_at_h = read(&cuda, &q_at);
        let q_ref3_h = read(&cuda, &q_ref3);
        let q_slot1_h = read(&cuda, &q_slot1);
        assert_eq!(
            q_at_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_ref3_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "QkPrep slot=2 q mismatch vs pos=3"
        );
        assert_eq!(
            read(&cuda, &k_at)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            read(&cuda, &k_ref3)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "QkPrep slot=2 k mismatch vs pos=3"
        );
        let q_disc = q_at_h
            .iter()
            .zip(&q_slot1_h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            q_disc > 0.1,
            "slot=2 failed to differ from slot=1: {q_disc}"
        );

        // 2. qk_prep_store_kv_q8_with_rope_slot with wrap-around kv_pos=26 (slot 10)
        // and rope_pos=3 (slot 3 must remain untouched sentinel).
        let sentinel_q = vec![-77i8; cache_len * kv_stride];
        let sentinel_s = vec![-9.5f32; cache_len * blocks_per_row];
        let alloc_caches = || {
            let kq = cuda.alloc_i8(cache_len * kv_stride).unwrap();
            let ks = cuda.alloc_f32(cache_len * blocks_per_row).unwrap();
            let vq = cuda.alloc_i8(cache_len * kv_stride).unwrap();
            let vs = cuda.alloc_f32(cache_len * blocks_per_row).unwrap();
            kq.upload_i8(&cuda, &sentinel_q).unwrap();
            ks.upload(&cuda, &sentinel_s).unwrap();
            vq.upload_i8(&cuda, &sentinel_q).unwrap();
            vs.upload(&cuda, &sentinel_s).unwrap();
            (kq, ks, vq, vs)
        };

        step_meta3.upload_i32(&cuda, &[0, 26, 3]).unwrap();
        let (mut kq_dev, mut ks_dev, mut vq_dev, mut vs_dev) = alloc_caches();
        let mut q_store_dev = cuda.alloc_f32(hq * head_dim).unwrap();
        qk_prep_store_kv_q8_with_rope_slot(
            &cuda,
            &q_in,
            &k_in,
            &v_in,
            &mut q_store_dev,
            &mut kq_dev,
            &mut ks_dev,
            &mut vq_dev,
            &mut vs_dev,
            None,
            None,
            None,
            Some(&q_w),
            Some(&k_w),
            None,
            Some(&inv_dev),
            Some(&step_meta3),
            Some(2),
            0,
            0,
            cache_len,
            kv_stride,
            blocks_per_row,
            1.0,
            head_dim,
            half,
            hq,
            hk,
            eps,
        )
        .unwrap();

        let (mut kq_ref, mut ks_ref, mut vq_ref, mut vs_ref) = alloc_caches();
        let mut q_store_ref = cuda.alloc_f32(hq * head_dim).unwrap();
        qk_prep_store_kv_q8(
            &cuda,
            &q_in,
            &k_in,
            &v_in,
            &mut q_store_ref,
            &mut kq_ref,
            &mut ks_ref,
            &mut vq_ref,
            &mut vs_ref,
            None,
            None,
            None,
            Some(&q_w),
            Some(&k_w),
            None,
            Some(&inv_dev),
            None,
            3,
            10,
            cache_len,
            kv_stride,
            blocks_per_row,
            1.0,
            head_dim,
            half,
            hq,
            hk,
            eps,
        )
        .unwrap();

        assert_eq!(
            read(&cuda, &q_store_dev)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            read(&cuda, &q_store_ref)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "store q_out mismatch vs scalar (rope_pos=3, cache_pos=10)"
        );
        let kq_h = read_i8(&cuda, &kq_dev);
        let ks_h = read(&cuda, &ks_dev);
        let vq_h = read_i8(&cuda, &vq_dev);
        let vs_h = read(&cuda, &vs_dev);
        assert_eq!(kq_h, read_i8(&cuda, &kq_ref));
        assert_eq!(ks_h, read(&cuda, &ks_ref));
        assert_eq!(vq_h, read_i8(&cuda, &vq_ref));
        assert_eq!(vs_h, read(&cuda, &vs_ref));

        // Slot 3 must stay untouched while slot 10 holds the written row.
        for slot in 0..cache_len {
            let q_slice = &kq_h[slot * kv_stride..(slot + 1) * kv_stride];
            let s_slice = &ks_h[slot * blocks_per_row..(slot + 1) * blocks_per_row];
            let v_slice = &vq_h[slot * kv_stride..(slot + 1) * kv_stride];
            let vs_slice = &vs_h[slot * blocks_per_row..(slot + 1) * blocks_per_row];
            if slot == 10 {
                assert_ne!(q_slice, &sentinel_q[..kv_stride]);
                assert_ne!(v_slice, &sentinel_q[..kv_stride]);
            } else {
                assert_eq!(q_slice, &sentinel_q[..kv_stride], "k slot {slot} modified");
                assert_eq!(s_slice, &sentinel_s[..blocks_per_row]);
                assert_eq!(v_slice, &sentinel_q[..kv_stride], "v slot {slot} modified");
                assert_eq!(vs_slice, &sentinel_s[..blocks_per_row]);
            }
        }

        // Backwards compatibility: 2-element step_meta = [0, 10] with rope_pos_slot=None
        // uses pos=10 for both RoPE and KV slot 10.
        let step_meta2 = cuda.alloc_i32(2).unwrap();
        step_meta2.upload_i32(&cuda, &[0, 10]).unwrap();
        let (mut kq_b, mut ks_b, mut vq_b, mut vs_b) = alloc_caches();
        let mut q_b = cuda.alloc_f32(hq * head_dim).unwrap();
        qk_prep_store_kv_q8(
            &cuda,
            &q_in,
            &k_in,
            &v_in,
            &mut q_b,
            &mut kq_b,
            &mut ks_b,
            &mut vq_b,
            &mut vs_b,
            None,
            None,
            None,
            Some(&q_w),
            Some(&k_w),
            None,
            Some(&inv_dev),
            Some(&step_meta2),
            0,
            0,
            cache_len,
            kv_stride,
            blocks_per_row,
            1.0,
            head_dim,
            half,
            hq,
            hk,
            eps,
        )
        .unwrap();
        let qb_h = read(&cuda, &q_b);
        let store_disc = qb_h
            .iter()
            .zip(read(&cuda, &q_store_dev))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            qb_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_slot1_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            store_disc > 0.1,
            "separate rope_pos failed to differ from 2-slot mode: {store_disc}"
        );

        // Passing rope_pos_slot without step_meta is rejected.
        assert!(
            qk_prep_store_kv_q8_with_rope_slot(
                &cuda,
                &q_in,
                &k_in,
                &v_in,
                &mut q_b,
                &mut kq_b,
                &mut ks_b,
                &mut vq_b,
                &mut vs_b,
                None,
                None,
                None,
                Some(&q_w),
                Some(&k_w),
                None,
                Some(&inv_dev),
                None,
                Some(2),
                0,
                0,
                cache_len,
                kv_stride,
                blocks_per_row,
                1.0,
                head_dim,
                half,
                hq,
                hk,
                eps,
            )
            .is_err()
        );
        eprintln!("separate_rope_pos_slot: q_disc={q_disc:.4} store_disc={store_disc:.4}");
    }

    #[test]
    fn qk_prep_store_kv_f16_matches_unfused() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let head_dim = 256usize;
        let half = 64usize;
        let hq = 8usize;
        let hk = 2usize;
        let cache_len = 16usize;
        let kv_stride = hk * head_dim;
        let eps = 1e-6f32;

        let q_h: Vec<f32> = (0..hq * head_dim)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let k_h: Vec<f32> = (0..kv_stride)
            .map(|i| (((i * 23 + 3) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let v_h: Vec<f32> = (0..kv_stride)
            .map(|i| (((i * 29 + 11) % 79) as f32 - 39.0) * 0.05)
            .collect();
        let qw_h: Vec<f32> = (0..head_dim).map(|i| 0.7 + (i % 9) as f32 * 0.07).collect();
        let kw_h: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i % 7) as f32 * 0.06).collect();
        let inv_h: Vec<f64> = (0..half)
            .map(|i| 10000.0f64.powf(-(2.0 * i as f64) / (2.0 * half as f64)))
            .collect();

        let q_in = cuda.alloc_from(&q_h).unwrap();
        let k_in = cuda.alloc_from(&k_h).unwrap();
        let v_in = cuda.alloc_from(&v_h).unwrap();
        let q_w = cuda.alloc_from(&qw_h).unwrap();
        let k_w = cuda.alloc_from(&kw_h).unwrap();
        let inv_dev = cuda.alloc_f64(half).unwrap();
        inv_dev.upload_f64(&cuda, &inv_h).unwrap();

        let mut q_ref = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut k_ref = cuda.alloc_f32(kv_stride).unwrap();
        QkPrep {
            q: QkSide {
                input: &q_in,
                output: &mut q_ref,
                bias: None,
                norm_weight: Some(&q_w),
                heads: hq,
            },
            k: Some(QkSide {
                input: &k_in,
                output: &mut k_ref,
                bias: None,
                norm_weight: Some(&k_w),
                heads: hk,
            }),
            head_dim,
            rope_half: half,
            inv_freq: &inv_dev,
            pos: 5,
            rope_scale: 1.0,
            eps,
        }
        .run(&cuda)
        .unwrap();

        let mut kf_ref = cuda.alloc_f16(cache_len * kv_stride).unwrap();
        let mut vf_ref = cuda.alloc_f16(cache_len * kv_stride).unwrap();
        crate::store_kv_pairs_f16(
            &cuda,
            &mut kf_ref,
            &mut vf_ref,
            &k_ref,
            &v_in,
            10,
            kv_stride,
        )
        .unwrap();

        let step_meta = cuda.alloc_i32(3).unwrap();
        step_meta.upload_i32(&cuda, &[0, 26, 5]).unwrap();
        let mut q_fus = cuda.alloc_f32(hq * head_dim).unwrap();
        let mut kf_fus = cuda.alloc_f16(cache_len * kv_stride).unwrap();
        let mut vf_fus = cuda.alloc_f16(cache_len * kv_stride).unwrap();
        qk_prep_store_kv_f16_with_rope_slot(
            &cuda,
            &q_in,
            &k_in,
            &v_in,
            &mut q_fus,
            &mut kf_fus,
            &mut vf_fus,
            None,
            None,
            None,
            Some(&q_w),
            Some(&k_w),
            None,
            Some(&inv_dev),
            Some(&step_meta),
            Some(2),
            0,
            0,
            cache_len,
            kv_stride,
            1.0,
            head_dim,
            half,
            hq,
            hk,
            eps,
        )
        .unwrap();

        assert_eq!(
            read(&cuda, &q_fus)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            read(&cuda, &q_ref)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "fused f16 Q output mismatch"
        );
        let mut kr = vec![0u16; cache_len * kv_stride];
        let mut kf = vec![0u16; cache_len * kv_stride];
        let mut vr = vec![0u16; cache_len * kv_stride];
        let mut vf = vec![0u16; cache_len * kv_stride];
        kf_ref.download_u16(&cuda, &mut kr).unwrap();
        kf_fus.download_u16(&cuda, &mut kf).unwrap();
        vf_ref.download_u16(&cuda, &mut vr).unwrap();
        vf_fus.download_u16(&cuda, &mut vf).unwrap();
        let slot = 10 * kv_stride..(10 + 1) * kv_stride;
        assert_eq!(
            &kf[slot.clone()],
            &kr[slot.clone()],
            "fused f16 K slot mismatch"
        );
        assert_eq!(&vf[slot.clone()], &vr[slot], "fused f16 V slot mismatch");
    }
}
