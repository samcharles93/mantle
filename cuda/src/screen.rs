//! Two-stage 2-bit LM head screening for greedy argmax.
//!
//! Packs a 2.5-bit/weight proxy (four levels + one fp16 scale per 32-element
//! group, coalesced across 32-row tiles) once at model load. Each greedy decode
//! step screens the vocabulary via `__dp4a` against the quantized activation,
//! deterministically gathers candidates within the logit margin, and rescores
//! only those rows with the output head's exact weight arithmetic.

use std::ffi::c_void;

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, ffi};

const TILE_ROWS: usize = 32;
const K_PER_TILE: usize = 4;
const MAX_COLS: usize = 16_384;

/// Maximum number of exact candidates returned by screened top-k mode.
pub const LM_HEAD_SCREEN_MAX_CAND: usize = 128;

/// Number of `i32` words in the screened top-k output buffer (`count` plus
/// `LM_HEAD_SCREEN_MAX_CAND` `(id, logit_bits)` pairs).
pub const LM_HEAD_SCREEN_TOPK_WORDS: usize = 1 + 2 * LM_HEAD_SCREEN_MAX_CAND;

/// True when `cols` satisfies the 2-bit screening tile geometry.
pub const fn lm_head_screen_supported_cols(cols: usize) -> bool {
    cols >= 256 && cols.is_multiple_of(256) && cols <= MAX_COLS
}

/// Number of 32-row tiles covering `rows`.
pub const fn lm_head_screen_tiles(rows: usize) -> usize {
    rows.div_ceil(TILE_ROWS)
}

/// Device bytes required for the packed 2-bit proxy weights and fp16 scales.
pub fn lm_head_screen_weight_bytes(rows: usize, cols: usize) -> usize {
    let tiles = lm_head_screen_tiles(rows);
    let nw4 = cols / 64;
    tiles * nw4 * TILE_ROWS * (16 + 4)
}

/// Device bytes required for the per-tile candidate scratch and top-k output buffer.
pub fn lm_head_screen_scratch_bytes(rows: usize) -> usize {
    lm_head_screen_tiles(rows) * K_PER_TILE * 8 + LM_HEAD_SCREEN_TOPK_WORDS * 4
}

/// Total device bytes (`wq + sc + cand + topk_out`) for a screened LM head.
pub fn lm_head_screen_total_bytes(rows: usize, cols: usize) -> usize {
    lm_head_screen_weight_bytes(rows, cols) + lm_head_screen_scratch_bytes(rows)
}

/// Device-resident 2-bit proxy and candidate scratch for one output head.
pub struct LmHeadScreen {
    wq: DeviceBuffer,
    sc: DeviceBuffer,
    cand: DeviceBuffer,
    topk_out: DeviceBuffer,
    rows: usize,
    cols: usize,
}

impl LmHeadScreen {
    fn allocate(
        cuda: &Cuda,
        rows: usize,
        cols: usize,
        op: &'static str,
    ) -> Result<Self, CudaError> {
        if rows == 0 || !lm_head_screen_supported_cols(cols) {
            return Err(CudaError::invalid(
                op,
                format!("unsupported screen shape [{rows} x {cols}]"),
            ));
        }
        let tiles = lm_head_screen_tiles(rows);
        let nw4 = cols / 64;
        let wq_bytes = tiles * nw4 * TILE_ROWS * 16;
        let sc_bytes = tiles * nw4 * TILE_ROWS * 4;
        let cand_bytes = tiles * K_PER_TILE * 8;
        let wq = cuda.alloc_u8(wq_bytes)?;
        let sc = cuda.alloc_u8(sc_bytes)?;
        let cand = cuda.alloc_u8(cand_bytes)?;
        let topk_out = cuda.alloc_i32(LM_HEAD_SCREEN_TOPK_WORDS)?;
        Ok(Self {
            wq,
            sc,
            cand,
            topk_out,
            rows,
            cols,
        })
    }

    /// Number of vocabulary rows covered by this proxy.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Hidden width covered by this proxy.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes read from the proxy weights + scales on each screen pass.
    pub fn weight_bytes(&self) -> usize {
        self.wq.byte_len() + self.sc.byte_len()
    }

    /// Total device bytes held by this proxy (weights, scales, and scratch).
    pub fn total_bytes(&self) -> usize {
        self.weight_bytes() + self.cand.byte_len() + self.topk_out.byte_len()
    }

    /// Downloads the `(token_id, exact_logit)` candidates written by the most
    /// recent `out_id = None` screening launch.
    pub fn download_topk(&self, cuda: &Cuda) -> Result<Vec<(usize, f32)>, CudaError> {
        let mut words = [0i32; LM_HEAD_SCREEN_TOPK_WORDS];
        self.topk_out.download_i32(cuda, &mut words)?;
        let count = (words[0].max(0) as usize).min(LM_HEAD_SCREEN_MAX_CAND);
        let mut out = Vec::with_capacity(count);
        for c in 0..count {
            let id = words[1 + 2 * c];
            let logit = f32::from_bits(words[1 + 2 * c + 1] as u32);
            if id >= 0 {
                out.push((id as usize, logit));
            }
        }
        Ok(out)
    }

    /// Packs a 2-bit proxy from a cached-int8 output matrix.
    pub fn pack_q8(
        cuda: &Cuda,
        q: &DeviceBuffer,
        scales: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "lm_head_screen_pack_q8";
        if blocks_per_row < cols / 32 {
            return Err(CudaError::invalid(
                OP,
                format!("blocks_per_row {blocks_per_row} too small for cols {cols}"),
            ));
        }
        q.require_len(rows * blocks_per_row * 32, OP)?;
        scales.require_len(rows * blocks_per_row, OP)?;
        let q_ptr = q.i8_const(OP)?;
        let scales_ptr = scales.f32_const(OP)?;
        let screen = Self::allocate(cuda, rows, cols, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenPackQ8(
                q_ptr,
                scales_ptr,
                rows as i32,
                blocks_per_row as i32,
                cols as i32,
                screen.wq.u8_ptr(OP)?.cast::<c_void>(),
                screen.sc.u8_ptr(OP)?.cast::<c_void>(),
                cuda.stream,
            )
        };
        check(code, OP)?;
        Ok(screen)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_k(
        cuda: &Cuda,
        op: &'static str,
        block_bytes: usize,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        if blocks_per_row < cols / 32 {
            return Err(CudaError::invalid(
                op,
                format!("blocks_per_row {blocks_per_row} too small for cols {cols}"),
            ));
        }
        let super_blocks = blocks_per_row.div_ceil(8);
        q.require_len(rows * blocks_per_row * block_bytes, op)?;
        super_scales.require_len(rows * super_blocks, op)?;
        sub_scales.require_len(rows * blocks_per_row, op)?;
        if super_scales.dtype() != DType::F16 {
            return Err(CudaError::invalid(
                op,
                format!("expected F16 super_scales, got {:?}", super_scales.dtype()),
            ));
        }
        let q_ptr = q.u8_const(op)?;
        let sup_ptr = super_scales.u16_const(op)?;
        let sub_ptr = sub_scales.u8_const(op)?;
        let screen = Self::allocate(cuda, rows, cols, op)?;
        let launch = if block_bytes == 24 {
            ffi::mantleCudaLmHeadScreenPackK6
        } else {
            ffi::mantleCudaLmHeadScreenPackK4
        };
        let code = unsafe {
            launch(
                q_ptr,
                sup_ptr,
                sub_ptr,
                rows as i32,
                blocks_per_row as i32,
                cols as i32,
                screen.wq.u8_ptr(op)?.cast::<c_void>(),
                screen.sc.u8_ptr(op)?.cast::<c_void>(),
                cuda.stream,
            )
        };
        check(code, op)?;
        Ok(screen)
    }

    /// Packs a 2-bit proxy from a raw K4 output matrix.
    pub fn pack_k4(
        cuda: &Cuda,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        Self::pack_k(
            cuda,
            "lm_head_screen_pack_k4",
            16,
            q,
            super_scales,
            sub_scales,
            rows,
            blocks_per_row,
            cols,
        )
    }

    /// Packs a 2-bit proxy from a raw K6 output matrix.
    pub fn pack_k6(
        cuda: &Cuda,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        Self::pack_k(
            cuda,
            "lm_head_screen_pack_k6",
            24,
            q,
            super_scales,
            sub_scales,
            rows,
            blocks_per_row,
            cols,
        )
    }

    /// Packs a 2-bit proxy from a raw NQ4 level-table output matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_nq4(
        cuda: &Cuda,
        q: &DeviceBuffer,
        scales: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "lm_head_screen_pack_nq4";
        let gshift = group_shift(OP, group)?;
        if blocks_per_row < cols / 32 {
            return Err(CudaError::invalid(
                OP,
                format!("blocks_per_row {blocks_per_row} too small for cols {cols}"),
            ));
        }
        q.require_len(rows * blocks_per_row * 16, OP)?;
        scales.require_len(rows * groups_per_row, OP)?;
        let q_ptr = q.u8_const(OP)?;
        let scales_ptr = scales.u16_const(OP)?;
        let screen = Self::allocate(cuda, rows, cols, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenPackNq4(
                q_ptr,
                scales_ptr,
                rows as i32,
                blocks_per_row as i32,
                groups_per_row as i32,
                gshift,
                cols as i32,
                screen.wq.u8_ptr(OP)?.cast::<c_void>(),
                screen.sc.u8_ptr(OP)?.cast::<c_void>(),
                cuda.stream,
            )
        };
        check(code, OP)?;
        Ok(screen)
    }

    /// Packs a 2-bit proxy from a raw asymmetric 4-bit (`aq4`) output matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_aq4(
        cuda: &Cuda,
        codes: &DeviceBuffer,
        scales: &DeviceBuffer,
        bias: &DeviceBuffer,
        rows: usize,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
        form: mcf::AqForm,
        cols: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "lm_head_screen_pack_aq4";
        if blocks_per_row < cols / 32 || group == 0 || !group.is_multiple_of(32) {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "invalid aq4 shape blocks_per_row={blocks_per_row} group={group} cols={cols}"
                ),
            ));
        }
        codes.require_len(rows * blocks_per_row * 16, OP)?;
        scales.require_len(rows * groups_per_row, OP)?;
        bias.require_len(rows * groups_per_row, OP)?;
        let form_code = match form {
            mcf::AqForm::Offset => 0,
            mcf::AqForm::Min => 1,
        };
        let screen = Self::allocate(cuda, rows, cols, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenPackAq4(
                codes.u8_const(OP)?,
                scales.u16_const(OP)?,
                bias.u16_const(OP)?,
                rows as i32,
                blocks_per_row as i32,
                groups_per_row as i32,
                group as i32,
                form_code,
                cols as i32,
                screen.wq.u8_ptr(OP)?.cast::<c_void>(),
                screen.sc.u8_ptr(OP)?.cast::<c_void>(),
                cuda.stream,
            )
        };
        check(code, OP)?;
        Ok(screen)
    }

    /// Packs a 2-bit proxy from a dense BF16 output matrix.
    pub fn pack_bf16(
        cuda: &Cuda,
        weights: &DeviceBuffer,
        rows: usize,
        stride: usize,
        cols: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "lm_head_screen_pack_bf16";
        if stride < cols {
            return Err(CudaError::invalid(
                OP,
                format!("stride {stride} < cols {cols}"),
            ));
        }
        if weights.dtype() != DType::BF16 {
            return Err(CudaError::invalid(
                OP,
                format!("expected BF16 weights, got {:?}", weights.dtype()),
            ));
        }
        weights.require_len(rows * stride, OP)?;
        let weights_ptr = weights.u16_const(OP)?;
        let screen = Self::allocate(cuda, rows, cols, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenPackBf16(
                weights_ptr,
                rows as i32,
                stride as i32,
                cols as i32,
                screen.wq.u8_ptr(OP)?.cast::<c_void>(),
                screen.sc.u8_ptr(OP)?.cast::<c_void>(),
                cuda.stream,
            )
        };
        check(code, OP)?;
        Ok(screen)
    }

    fn validate_screen_common(
        &self,
        op: &'static str,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        out_buf: Option<&DeviceBuffer>,
    ) -> Result<(*const i8, *const f32, *mut i32, i32), CudaError> {
        xq.require_len(self.cols, op)?;
        xs.require_len(self.cols / 32, op)?;
        if !logit_scale.is_finite() || logit_scale <= 0.0 {
            return Err(CudaError::invalid(
                op,
                format!("logit_scale must be finite and positive, got {logit_scale}"),
            ));
        }
        let (out_ptr, emit_topk) = match out_buf {
            Some(buf) => {
                buf.require_len(1, op)?;
                (buf.i32_ptr(op)?, 0)
            }
            None => (self.topk_out.i32_ptr(op)?, 1),
        };
        Ok((xq.i8_const(op)?, xs.f32_const(op)?, out_ptr, emit_topk))
    }

    /// Screens and rescores a cached-int8 output head. Writes the argmax row id
    /// into `out_id[0]` when `Some(out_id)`, or the exact `(id, logit)`
    /// candidates into the internal top-k buffer when `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_q8(
        &self,
        cuda: &Cuda,
        q: &DeviceBuffer,
        scales: &DeviceBuffer,
        blocks_per_row: usize,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        const OP: &str = "lm_head_screen_top1_q8";
        let (xq_ptr, xs_ptr, out_ptr, emit_topk) =
            self.validate_screen_common(OP, xq, xs, logit_scale, out_id.as_deref())?;
        q.require_len(self.rows * blocks_per_row * 32, OP)?;
        scales.require_len(self.rows * blocks_per_row, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenTop1Q8(
                self.wq.u8_const(OP)?.cast::<c_void>(),
                self.sc.u8_const(OP)?.cast::<c_void>(),
                q.i8_const(OP)?,
                scales.f32_const(OP)?,
                xq_ptr,
                xs_ptr,
                self.rows as i32,
                blocks_per_row as i32,
                self.cols as i32,
                logit_scale,
                softcap,
                emit_topk,
                self.cand.u8_ptr(OP)?.cast::<c_void>(),
                out_ptr,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    #[allow(clippy::too_many_arguments)]
    fn screen_k(
        &self,
        cuda: &Cuda,
        op: &'static str,
        block_bytes: usize,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        blocks_per_row: usize,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        let (xq_ptr, xs_ptr, out_ptr, emit_topk) =
            self.validate_screen_common(op, xq, xs, logit_scale, out_id.as_deref())?;
        let super_blocks = blocks_per_row.div_ceil(8);
        q.require_len(self.rows * blocks_per_row * block_bytes, op)?;
        super_scales.require_len(self.rows * super_blocks, op)?;
        sub_scales.require_len(self.rows * blocks_per_row, op)?;
        if super_scales.dtype() != DType::F16 {
            return Err(CudaError::invalid(
                op,
                format!("expected F16 super_scales, got {:?}", super_scales.dtype()),
            ));
        }
        let launch = if block_bytes == 24 {
            ffi::mantleCudaLmHeadScreenTop1K6
        } else {
            ffi::mantleCudaLmHeadScreenTop1K4
        };
        let code = unsafe {
            launch(
                self.wq.u8_const(op)?.cast::<c_void>(),
                self.sc.u8_const(op)?.cast::<c_void>(),
                q.u8_const(op)?,
                super_scales.u16_const(op)?,
                sub_scales.u8_const(op)?,
                xq_ptr,
                xs_ptr,
                self.rows as i32,
                blocks_per_row as i32,
                self.cols as i32,
                logit_scale,
                softcap,
                emit_topk,
                self.cand.u8_ptr(op)?.cast::<c_void>(),
                out_ptr,
                cuda.stream,
            )
        };
        check(code, op)
    }

    /// Screens and rescores a raw K4 output head (see [`Self::screen_q8`]).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_k4(
        &self,
        cuda: &Cuda,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        blocks_per_row: usize,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        self.screen_k(
            cuda,
            "lm_head_screen_top1_k4",
            16,
            q,
            super_scales,
            sub_scales,
            blocks_per_row,
            xq,
            xs,
            logit_scale,
            softcap,
            out_id,
        )
    }

    /// Screens and rescores a raw K6 output head (see [`Self::screen_q8`]).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_k6(
        &self,
        cuda: &Cuda,
        q: &DeviceBuffer,
        super_scales: &DeviceBuffer,
        sub_scales: &DeviceBuffer,
        blocks_per_row: usize,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        self.screen_k(
            cuda,
            "lm_head_screen_top1_k6",
            24,
            q,
            super_scales,
            sub_scales,
            blocks_per_row,
            xq,
            xs,
            logit_scale,
            softcap,
            out_id,
        )
    }

    /// Screens and rescores a raw NQ4 output head (see [`Self::screen_q8`]).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_nq4(
        &self,
        cuda: &Cuda,
        q: &DeviceBuffer,
        scales: &DeviceBuffer,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        const OP: &str = "lm_head_screen_top1_nq4";
        let (xq_ptr, xs_ptr, out_ptr, emit_topk) =
            self.validate_screen_common(OP, xq, xs, logit_scale, out_id.as_deref())?;
        let gshift = group_shift(OP, group)?;
        q.require_len(self.rows * blocks_per_row * 16, OP)?;
        scales.require_len(self.rows * groups_per_row, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenTop1Nq4(
                self.wq.u8_const(OP)?.cast::<c_void>(),
                self.sc.u8_const(OP)?.cast::<c_void>(),
                q.u8_const(OP)?,
                scales.u16_const(OP)?,
                xq_ptr,
                xs_ptr,
                self.rows as i32,
                blocks_per_row as i32,
                groups_per_row as i32,
                gshift,
                self.cols as i32,
                logit_scale,
                softcap,
                emit_topk,
                self.cand.u8_ptr(OP)?.cast::<c_void>(),
                out_ptr,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Screens and rescores a raw asymmetric 4-bit (`aq4`) output head.
    #[allow(clippy::too_many_arguments)]
    pub fn screen_aq4(
        &self,
        cuda: &Cuda,
        codes: &DeviceBuffer,
        scales: &DeviceBuffer,
        bias: &DeviceBuffer,
        blocks_per_row: usize,
        groups_per_row: usize,
        group: usize,
        form: mcf::AqForm,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        const OP: &str = "lm_head_screen_top1_aq4";
        let (xq_ptr, xs_ptr, out_ptr, emit_topk) =
            self.validate_screen_common(OP, xq, xs, logit_scale, out_id.as_deref())?;
        codes.require_len(self.rows * blocks_per_row * 16, OP)?;
        scales.require_len(self.rows * groups_per_row, OP)?;
        bias.require_len(self.rows * groups_per_row, OP)?;
        let form_code = match form {
            mcf::AqForm::Offset => 0,
            mcf::AqForm::Min => 1,
        };
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenTop1Aq4(
                self.wq.u8_const(OP)?.cast::<c_void>(),
                self.sc.u8_const(OP)?.cast::<c_void>(),
                codes.u8_const(OP)?,
                scales.u16_const(OP)?,
                bias.u16_const(OP)?,
                xq_ptr,
                xs_ptr,
                self.rows as i32,
                blocks_per_row as i32,
                groups_per_row as i32,
                group as i32,
                form_code,
                self.cols as i32,
                logit_scale,
                softcap,
                emit_topk,
                self.cand.u8_ptr(OP)?.cast::<c_void>(),
                out_ptr,
                cuda.stream,
            )
        };
        check(code, OP)
    }

    /// Screens and rescores a dense BF16 output head (see [`Self::screen_q8`]).
    #[allow(clippy::too_many_arguments)]
    pub fn screen_bf16(
        &self,
        cuda: &Cuda,
        weights: &DeviceBuffer,
        stride: usize,
        x: &DeviceBuffer,
        xq: &DeviceBuffer,
        xs: &DeviceBuffer,
        logit_scale: f32,
        softcap: f32,
        out_id: Option<&mut DeviceBuffer>,
    ) -> Result<(), CudaError> {
        const OP: &str = "lm_head_screen_top1_bf16";
        let (xq_ptr, xs_ptr, out_ptr, emit_topk) =
            self.validate_screen_common(OP, xq, xs, logit_scale, out_id.as_deref())?;
        if stride < self.cols {
            return Err(CudaError::invalid(
                OP,
                format!("stride {stride} < cols {}", self.cols),
            ));
        }
        if weights.dtype() != DType::BF16 {
            return Err(CudaError::invalid(
                OP,
                format!("expected BF16 weights, got {:?}", weights.dtype()),
            ));
        }
        weights.require_len(self.rows * stride, OP)?;
        x.require_len(self.cols, OP)?;
        let code = unsafe {
            ffi::mantleCudaLmHeadScreenTop1Bf16(
                self.wq.u8_const(OP)?.cast::<c_void>(),
                self.sc.u8_const(OP)?.cast::<c_void>(),
                weights.u16_const(OP)?,
                x.f32_const(OP)?,
                xq_ptr,
                xs_ptr,
                self.rows as i32,
                stride as i32,
                self.cols as i32,
                logit_scale,
                softcap,
                emit_topk,
                self.cand.u8_ptr(OP)?.cast::<c_void>(),
                out_ptr,
                cuda.stream,
            )
        };
        check(code, OP)
    }
}

fn group_shift(op: &'static str, group: usize) -> Result<i32, CudaError> {
    match group {
        32 => Ok(0),
        64 => Ok(1),
        128 => Ok(2),
        _ => Err(CudaError::invalid(
            op,
            format!("unsupported nq4 scale group {group}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        QuantTableSegment, TableFormat, argmax_into_n, quant_decode_dp4a, quant_decode_k4_dp4a,
        quant_decode_quantize_x, quant_decode_table_dp4a_multi,
    };

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn lcg_f32(state: &mut u64) -> f32 {
        let bits = (lcg_next(state) >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }

    fn alloc_i8_from(cuda: &Cuda, data: &[i8]) -> Result<DeviceBuffer, CudaError> {
        let buf = cuda.alloc_i8(data.len())?;
        buf.upload_i8(cuda, data)?;
        Ok(buf)
    }

    fn alloc_u8_from(cuda: &Cuda, data: &[u8]) -> Result<DeviceBuffer, CudaError> {
        let buf = cuda.alloc_u8(data.len())?;
        buf.upload_u8(cuda, data)?;
        Ok(buf)
    }

    fn alloc_f16_from(cuda: &Cuda, data: &[u16]) -> Result<DeviceBuffer, CudaError> {
        let buf = cuda.alloc_f16(data.len())?;
        buf.upload_u16(cuda, data)?;
        Ok(buf)
    }

    fn alloc_bf16_from(cuda: &Cuda, data: &[u16]) -> Result<DeviceBuffer, CudaError> {
        let buf = cuda.alloc_bf16(data.len())?;
        buf.upload_u16(cuda, data)?;
        Ok(buf)
    }

    fn upload_x_quant(
        cuda: &Cuda,
        x_host: &[f32],
    ) -> Result<(DeviceBuffer, DeviceBuffer, DeviceBuffer), CudaError> {
        let cols = x_host.len();
        let blocks = cols / 32;
        let x_dev = cuda.alloc_from(x_host)?;
        let mut xq = cuda.alloc_i8(cols)?;
        let mut xs = cuda.alloc_f32(blocks)?;
        quant_decode_quantize_x(cuda, &mut xq, &mut xs, &x_dev, cols, blocks)?;
        Ok((x_dev, xq, xs))
    }

    #[test]
    fn screen_q8_matches_dp4a_argmax_and_discriminates() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 4111; // non-multiple of 32 to exercise partial tail tile
        let cols: usize = 512;
        let blocks: usize = cols / 32;
        let mut rng = 0x51a0_0001u64;

        let mut q_host = vec![0i8; rows * cols];
        let mut s_host = vec![0.0f32; rows * blocks];
        for v in &mut q_host {
            *v = ((lcg_next(&mut rng) >> 56) as i8).clamp(-127, 127);
        }
        for s in &mut s_host {
            *s = 0.002 + 0.01 * lcg_f32(&mut rng).abs();
        }

        // Plant an exact duplicate of row 137 at row 3999 to verify lowest-row tie breaking.
        for c in 0..cols {
            q_host[3999 * cols + c] = q_host[137 * cols + c];
        }
        for b in 0..blocks {
            s_host[3999 * blocks + b] = s_host[137 * blocks + b];
        }

        let q_dev = alloc_i8_from(&cuda, &q_host).unwrap();
        let s_dev = cuda.alloc_from(&s_host).unwrap();
        let screen = LmHeadScreen::pack_q8(&cuda, &q_dev, &s_dev, rows, blocks, cols).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        let mut ref_idx = cuda.alloc_i32(1).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();

        for (trial, scale) in [(0u64, 1.0f32), (1, 0.25), (2, 4.0)] {
            let mut x_host = vec![0.0f32; cols];
            let mut trng = 0x9999_0000 + trial * 17;
            for v in &mut x_host {
                *v = lcg_f32(&mut trng);
            }
            let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();
            quant_decode_dp4a(
                &cuda, &q_dev, &s_dev, &xq, &xs, &mut y_ref, rows, blocks, cols,
            )
            .unwrap();
            argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
            screen
                .screen_q8(
                    &cuda,
                    &q_dev,
                    &s_dev,
                    blocks,
                    &xq,
                    &xs,
                    scale,
                    0.0,
                    Some(&mut scr_idx),
                )
                .unwrap();

            let mut ref_id = [0i32; 1];
            let mut scr_id = [0i32; 1];
            ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
            scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
            assert_eq!(
                scr_id[0], ref_id[0],
                "q8 screen mismatch on trial {trial} (scale {scale})"
            );

            // Wrong-input discrimination: negated activation must pick a different token.
            let neg_x: Vec<f32> = x_host.iter().map(|v| -v).collect();
            let (_nx, nxq, nxs) = upload_x_quant(&cuda, &neg_x).unwrap();
            let mut wrong_idx = cuda.alloc_i32(1).unwrap();
            screen
                .screen_q8(
                    &cuda,
                    &q_dev,
                    &s_dev,
                    blocks,
                    &nxq,
                    &nxs,
                    scale,
                    0.0,
                    Some(&mut wrong_idx),
                )
                .unwrap();
            let mut wrong_id = [0i32; 1];
            wrong_idx.download_i32(&cuda, &mut wrong_id).unwrap();
            assert_ne!(
                wrong_id[0], ref_id[0],
                "wrong-input discrimination failed on trial {trial}"
            );
        }

        // Forced tie: align activation with row 137 (duplicated at 3999); row 137 must win.
        let tie_x: Vec<f32> = (0..cols)
            .map(|c| (q_host[137 * cols + c] as f32) * s_host[137 * blocks + c / 32])
            .collect();
        let (_tx, txq, txs) = upload_x_quant(&cuda, &tie_x).unwrap();
        screen
            .screen_q8(
                &cuda,
                &q_dev,
                &s_dev,
                blocks,
                &txq,
                &txs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();
        let mut tie_id = [0i32; 1];
        scr_idx.download_i32(&cuda, &mut tie_id).unwrap();
        assert_eq!(tie_id[0], 137, "lowest row must win exact tie");
    }

    #[test]
    fn screen_q8_radix_select_handles_more_than_128_candidates() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // All 1024 rows are near-identical (within delta=8.0), so >128 candidates qualify
        // and the deterministic 8-pass radix select runs; row 777 has a slight bump.
        let rows: usize = 1024;
        let cols: usize = 256;
        let blocks: usize = cols / 32;
        let mut q_host = vec![20i8; rows * cols];
        let mut s_host = vec![0.01f32; rows * blocks];
        for c in 0..cols {
            q_host[777 * cols + c] = 24;
        }
        for b in 0..blocks {
            s_host[777 * blocks + b] = 0.0105;
        }

        let q_dev = alloc_i8_from(&cuda, &q_host).unwrap();
        let s_dev = cuda.alloc_from(&s_host).unwrap();
        let screen = LmHeadScreen::pack_q8(&cuda, &q_dev, &s_dev, rows, blocks, cols).unwrap();

        let x_host = vec![1.0f32; cols];
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        screen
            .screen_q8(
                &cuda,
                &q_dev,
                &s_dev,
                blocks,
                &xq,
                &xs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();
        let mut got = [0i32; 1];
        scr_idx.download_i32(&cuda, &mut got).unwrap();
        assert_eq!(got[0], 777);
    }

    #[test]
    fn screen_k4_matches_dp4a_argmax() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 2055;
        let cols: usize = 512;
        let blocks: usize = cols / 32;
        let super_blocks = blocks.div_ceil(8);
        let mut rng = 0x4b04_0002u64;

        let mut q_host = vec![0u8; rows * blocks * 16];
        let mut sup_host = vec![0u16; rows * super_blocks];
        let mut sub_host = vec![0u8; rows * blocks];
        for b in &mut q_host {
            *b = (lcg_next(&mut rng) >> 56) as u8;
        }
        for s in &mut sup_host {
            *s = f32_to_f16_bits(0.05 + 0.25 * lcg_f32(&mut rng).abs());
        }
        for sub in &mut sub_host {
            *sub = ((lcg_next(&mut rng) >> 58) as u8).max(1);
        }

        let q_dev = alloc_u8_from(&cuda, &q_host).unwrap();
        let sup_dev = alloc_f16_from(&cuda, &sup_host).unwrap();
        let sub_dev = alloc_u8_from(&cuda, &sub_host).unwrap();
        let screen =
            LmHeadScreen::pack_k4(&cuda, &q_dev, &sup_dev, &sub_dev, rows, blocks, cols).unwrap();

        let mut x_host = vec![0.0f32; cols];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        let mut ref_idx = cuda.alloc_i32(1).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        quant_decode_k4_dp4a(
            &cuda, &q_dev, &sup_dev, &sub_dev, &xq, &xs, &mut y_ref, rows, blocks, cols,
        )
        .unwrap();
        argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
        screen
            .screen_k4(
                &cuda,
                &q_dev,
                &sup_dev,
                &sub_dev,
                blocks,
                &xq,
                &xs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();

        let mut ref_id = [0i32; 1];
        let mut scr_id = [0i32; 1];
        ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
        scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
        assert_eq!(scr_id[0], ref_id[0]);
    }

    #[test]
    fn screen_nq4_matches_table_dp4a_argmax() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 2051;
        let cols: usize = 512;
        let blocks: usize = cols / 32;
        let group: usize = 32;
        let groups_per_row = cols / group;
        let mut rng = 0x0904_0003u64;

        let mut q_host = vec![0u8; rows * blocks * 16];
        let mut s_host = vec![0u16; rows * groups_per_row];
        for b in &mut q_host {
            *b = (lcg_next(&mut rng) >> 56) as u8;
        }
        for s in &mut s_host {
            *s = f32_to_bf16_bits(0.01 + 0.05 * lcg_f32(&mut rng).abs());
        }

        let q_dev = alloc_u8_from(&cuda, &q_host).unwrap();
        let s_dev = alloc_f16_from(&cuda, &s_host).unwrap();
        let screen = LmHeadScreen::pack_nq4(
            &cuda,
            &q_dev,
            &s_dev,
            rows,
            blocks,
            groups_per_row,
            group,
            cols,
        )
        .unwrap();

        let mut x_host = vec![0.0f32; cols];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        let mut ref_idx = cuda.alloc_i32(1).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        let mut segs = [QuantTableSegment {
            q: &q_dev,
            scales: &s_dev,
            y: &mut y_ref,
            rows,
            format: TableFormat::Nq4 { group },
        }];
        quant_decode_table_dp4a_multi(&cuda, &mut segs, &xq, &xs, cols, blocks).unwrap();
        argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
        screen
            .screen_nq4(
                &cuda,
                &q_dev,
                &s_dev,
                blocks,
                groups_per_row,
                group,
                &xq,
                &xs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();

        let mut ref_id = [0i32; 1];
        let mut scr_id = [0i32; 1];
        ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
        scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
        assert_eq!(scr_id[0], ref_id[0]);
    }

    #[test]
    fn screen_bf16_matches_exact_host_argmax() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 2053;
        let cols: usize = 512;
        let mut rng = 0xbf16_0004u64;

        let mut w_host = vec![0u16; rows * cols];
        for w in &mut w_host {
            *w = f32_to_bf16_bits(lcg_f32(&mut rng) * 0.25);
        }
        let mut x_host = vec![0.0f32; cols];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }

        let mut best_row = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                let wf = f32::from_bits((w_host[r * cols + c] as u32) << 16);
                acc += wf * x_host[c];
            }
            if acc > best_val {
                best_val = acc;
                best_row = r;
            }
        }

        let w_dev = alloc_bf16_from(&cuda, &w_host).unwrap();
        let (x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();
        let screen = LmHeadScreen::pack_bf16(&cuda, &w_dev, rows, cols, cols).unwrap();

        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        screen
            .screen_bf16(
                &cuda,
                &w_dev,
                cols,
                &x_dev,
                &xq,
                &xs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();
        let mut scr_id = [0i32; 1];
        scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
        assert_eq!(scr_id[0] as usize, best_row);
    }

    #[test]
    fn screen_q8_softcap_saturation_tie_matches_full_head() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        // Two high-magnitude rows (row 100 < row 900) both exceed the f32
        // saturation point of `30 * tanh(z / 30)` (`z >= 260`), even though
        // row 900 has a strictly larger pre-softcap dot product. Applying
        // softcap in the rescore epilogue must tie-break to the lower row (100),
        // matching full `lm_head` + `logit_softcap` + `argmax`.
        let rows: usize = 1024;
        let cols: usize = 256;
        let blocks: usize = cols / 32;
        let mut q_host = vec![0i8; rows * cols];
        let mut s_host = vec![0.01f32; rows * blocks];
        for c in 0..cols {
            q_host[100 * cols + c] = 100;
            q_host[900 * cols + c] = 120;
        }
        for b in 0..blocks {
            s_host[100 * blocks + b] = 0.015; // dot ~= 256 * 1.5 = 384 -> tanh(12.8) == 1.0f
            s_host[900 * blocks + b] = 0.015; // dot ~= 256 * 1.8 = 460.8 -> tanh(15.36) == 1.0f
        }

        let q_dev = alloc_i8_from(&cuda, &q_host).unwrap();
        let s_dev = cuda.alloc_from(&s_host).unwrap();
        let screen = LmHeadScreen::pack_q8(&cuda, &q_dev, &s_dev, rows, blocks, cols).unwrap();

        let x_host = vec![1.0f32; cols];
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        let mut ref_idx = cuda.alloc_i32(1).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        quant_decode_dp4a(
            &cuda, &q_dev, &s_dev, &xq, &xs, &mut y_ref, rows, blocks, cols,
        )
        .unwrap();
        crate::logit_softcap(&cuda, &mut y_ref, 30.0).unwrap();
        argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
        screen
            .screen_q8(
                &cuda,
                &q_dev,
                &s_dev,
                blocks,
                &xq,
                &xs,
                1.0,
                30.0,
                Some(&mut scr_idx),
            )
            .unwrap();

        let mut ref_id = [0i32; 1];
        let mut scr_id = [0i32; 1];
        ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
        scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
        assert_eq!(ref_id[0], 100);
        assert_eq!(scr_id[0], ref_id[0]);
    }

    #[test]
    fn screen_topk_q8_matches_dp4a_exact_logits() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 4111;
        let cols: usize = 512;
        let blocks: usize = cols / 32;
        let mut rng = 0x51a0_0055u64;

        let mut q_host = vec![0i8; rows * cols];
        let mut s_host = vec![0.0f32; rows * blocks];
        for v in &mut q_host {
            *v = ((lcg_next(&mut rng) >> 56) as i8).clamp(-127, 127);
        }
        for s in &mut s_host {
            *s = 0.002 + 0.01 * lcg_f32(&mut rng).abs();
        }
        let mut x_host = vec![0.0f32; cols];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }

        let q_dev = alloc_i8_from(&cuda, &q_host).unwrap();
        let s_dev = cuda.alloc_from(&s_host).unwrap();
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();
        let screen = LmHeadScreen::pack_q8(&cuda, &q_dev, &s_dev, rows, blocks, cols).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        quant_decode_dp4a(
            &cuda, &q_dev, &s_dev, &xq, &xs, &mut y_ref, rows, blocks, cols,
        )
        .unwrap();
        let mut ref_logits = vec![0.0f32; rows];
        y_ref.download(&cuda, &mut ref_logits).unwrap();

        screen
            .screen_q8(&cuda, &q_dev, &s_dev, blocks, &xq, &xs, 1.0, 0.0, None)
            .unwrap();
        let cands = screen.download_topk(&cuda).unwrap();
        assert!(!cands.is_empty() && cands.len() <= LM_HEAD_SCREEN_MAX_CAND);

        // Every returned candidate must carry the bit-exact dp4a logit.
        for &(id, logit) in &cands {
            assert_eq!(
                logit.to_bits(),
                ref_logits[id].to_bits(),
                "candidate row {id} logit mismatch: got {logit}, want {}",
                ref_logits[id]
            );
        }

        // True top-16 rows must all appear in the returned candidate set.
        let mut ranked: Vec<(usize, f32)> = ref_logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(top_id, _) in &ranked[..16] {
            assert!(
                cands.iter().any(|&(id, _)| id == top_id),
                "true top-16 row {top_id} missing from screened candidates"
            );
        }
    }

    #[test]
    fn screen_k6_matches_full_dp4a_argmax() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 1537;
        let cols: usize = 512;
        let blocks = cols / 32;
        let super_blocks = blocks.div_ceil(8);
        let mut rng = 0x6006_cafeu64;

        let mut q_host = vec![0u8; rows * blocks * 24];
        for b in &mut q_host {
            *b = (lcg_next(&mut rng) >> 24) as u8;
        }
        let mut sup_host = vec![0u16; rows * super_blocks];
        for s in &mut sup_host {
            *s = f32_to_f16_bits(0.02 + 0.08 * lcg_f32(&mut rng).abs());
        }
        let mut sub_host = vec![0u8; rows * blocks];
        for s in &mut sub_host {
            *s = ((lcg_next(&mut rng) % 63) + 1) as u8;
        }
        let mut x_host = vec![0.0f32; cols];
        for v in &mut x_host {
            *v = lcg_f32(&mut rng);
        }

        let q_dev = alloc_u8_from(&cuda, &q_host).unwrap();
        let sup_dev = alloc_f16_from(&cuda, &sup_host).unwrap();
        let sub_dev = alloc_u8_from(&cuda, &sub_host).unwrap();
        let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();

        let screen =
            LmHeadScreen::pack_k6(&cuda, &q_dev, &sup_dev, &sub_dev, rows, blocks, cols).unwrap();

        let mut y_ref = cuda.alloc_f32(rows).unwrap();
        let mut ref_idx = cuda.alloc_i32(1).unwrap();
        let mut scr_idx = cuda.alloc_i32(1).unwrap();
        crate::quant_decode_k6_dp4a(
            &cuda, &q_dev, &sup_dev, &sub_dev, &xq, &xs, &mut y_ref, rows, blocks, cols,
        )
        .unwrap();
        argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
        screen
            .screen_k6(
                &cuda,
                &q_dev,
                &sup_dev,
                &sub_dev,
                blocks,
                &xq,
                &xs,
                1.0,
                0.0,
                Some(&mut scr_idx),
            )
            .unwrap();

        let mut ref_id = [0i32; 1];
        let mut scr_id = [0i32; 1];
        ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
        scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
        assert_eq!(scr_id[0], ref_id[0]);

        screen
            .screen_k6(
                &cuda, &q_dev, &sup_dev, &sub_dev, blocks, &xq, &xs, 1.0, 0.0, None,
            )
            .unwrap();
        let cands = screen.download_topk(&cuda).unwrap();
        assert!(cands.iter().any(|&(id, _)| id == ref_id[0] as usize));
    }

    #[test]
    fn screen_aq4_matches_dp4a_argmax() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let rows: usize = 2051;
        let cols: usize = 512;
        let blocks: usize = cols / 32;

        for (case_idx, (group, form)) in
            [(256usize, mcf::AqForm::Offset), (64usize, mcf::AqForm::Min)]
                .into_iter()
                .enumerate()
        {
            let groups_per_row = cols / group;
            let mut rng = 0xa404_0001u64 ^ ((case_idx as u64) << 16);

            let mut q_host = vec![0u8; rows * blocks * 16];
            let mut s_host = vec![0u16; rows * groups_per_row];
            let mut b_host = vec![0u16; rows * groups_per_row];
            for byte in &mut q_host {
                *byte = (lcg_next(&mut rng) >> 56) as u8;
            }
            for s in &mut s_host {
                *s = f32_to_f16_bits(0.01 + 0.04 * lcg_f32(&mut rng).abs());
            }
            for b in &mut b_host {
                let v = match form {
                    mcf::AqForm::Offset => 7.0 + 2.0 * lcg_f32(&mut rng),
                    mcf::AqForm::Min => -0.3 + 0.2 * lcg_f32(&mut rng),
                };
                *b = f32_to_f16_bits(v);
            }

            let q_dev = alloc_u8_from(&cuda, &q_host).unwrap();
            let s_dev = alloc_f16_from(&cuda, &s_host).unwrap();
            let b_dev = alloc_f16_from(&cuda, &b_host).unwrap();
            let screen = LmHeadScreen::pack_aq4(
                &cuda,
                &q_dev,
                &s_dev,
                &b_dev,
                rows,
                blocks,
                groups_per_row,
                group,
                form,
                cols,
            )
            .unwrap();

            let mut x_host = vec![0.0f32; cols];
            for v in &mut x_host {
                *v = lcg_f32(&mut rng);
            }
            let (_x_dev, xq, xs) = upload_x_quant(&cuda, &x_host).unwrap();

            let mut y_ref = cuda.alloc_f32(rows).unwrap();
            let mut ref_idx = cuda.alloc_i32(1).unwrap();
            let mut scr_idx = cuda.alloc_i32(1).unwrap();
            crate::aq::aq_matvec_batch_raw(
                &cuda, &q_dev, &s_dev, &b_dev, &xq, &xs, &mut y_ref, rows, 1, blocks, cols, group,
                form,
            )
            .unwrap();
            argmax_into_n(&cuda, &y_ref, rows, &mut ref_idx).unwrap();
            screen
                .screen_aq4(
                    &cuda,
                    &q_dev,
                    &s_dev,
                    &b_dev,
                    blocks,
                    groups_per_row,
                    group,
                    form,
                    &xq,
                    &xs,
                    1.0,
                    0.0,
                    Some(&mut scr_idx),
                )
                .unwrap();

            let mut ref_id = [0i32; 1];
            let mut scr_id = [0i32; 1];
            ref_idx.download_i32(&cuda, &mut ref_id).unwrap();
            scr_idx.download_i32(&cuda, &mut scr_id).unwrap();
            assert_eq!(
                scr_id[0], ref_id[0],
                "aq4 screen argmax mismatch for group={group} form={form:?}"
            );

            screen
                .screen_aq4(
                    &cuda,
                    &q_dev,
                    &s_dev,
                    &b_dev,
                    blocks,
                    groups_per_row,
                    group,
                    form,
                    &xq,
                    &xs,
                    1.0,
                    0.0,
                    None,
                )
                .unwrap();
            let cands = screen.download_topk(&cuda).unwrap();
            assert!(
                cands.iter().any(|&(id, _)| id == ref_id[0] as usize),
                "aq4 screen topk missed argmax {} for group={group} form={form:?}",
                ref_id[0]
            );

            // Discrimination: negated activation must select a different argmax.
            let neg_x: Vec<f32> = x_host.iter().map(|v| -v).collect();
            let (_nx, nxq, nxs) = upload_x_quant(&cuda, &neg_x).unwrap();
            let mut neg_idx = cuda.alloc_i32(1).unwrap();
            screen
                .screen_aq4(
                    &cuda,
                    &q_dev,
                    &s_dev,
                    &b_dev,
                    blocks,
                    groups_per_row,
                    group,
                    form,
                    &nxq,
                    &nxs,
                    1.0,
                    0.0,
                    Some(&mut neg_idx),
                )
                .unwrap();
            let mut neg_id = [0i32; 1];
            neg_idx.download_i32(&cuda, &mut neg_id).unwrap();
            assert_ne!(
                neg_id[0], ref_id[0],
                "aq4 screen failed wrong-input discrimination for group={group} form={form:?}"
            );
        }
    }
}
