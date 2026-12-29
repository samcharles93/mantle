//! Safe CUDA wrappers for DSpine2 custom operators: QSA `1+w` helpers,
//! non-mutating GDN readers (`readonly` and compact-WY `inblock_wy`),
//! Token Spine bridge (`qsp_bridge`), and entry/slot-init operators.

#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim, ffi};

unsafe extern "C" {
    fn mantleCudaDspineRmsNormUnitOffsetF32(
        out: *mut f32,
        x: *const f32,
        weight: *const c_void,
        eps: f32,
        add_unit: i32,
        weight_is_bf16: i32,
        n_vecs: i32,
        hd: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineQScaleUnitOffsetF32(
        out: *mut f32,
        q: *const f32,
        q_scale: *const c_void,
        rows: i32,
        head_stride: i32,
        scale_is_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineSplitQGateF32(
        q_out: *mut f32,
        gate_out: *mut f32,
        qg: *const f32,
        rows: i32,
        num_heads: i32,
        hd: i32,
        per_head_interleaved: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineMulSigmoidF32(
        out: *mut f32,
        gate: *const f32,
        n: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineGdnBoundaryConv4F32(
        out: *mut f32,
        bnd_x: *const f32,
        blk_x: *const f32,
        conv_w: *const c_void,
        bnd_valid_mask: i32,
        rows: i32,
        conv_dim: i32,
        l2_norm_heads: i32,
        weight_is_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineGdnReadonlyF32(
        out: *mut f32,
        q: *const f32,
        state: *const f32,
        scale: f32,
        rows: i32,
        q_row_stride: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineGdnInblockWyF32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        a: *const f32,
        b: *const f32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *const f32,
        scale: f32,
        rows: i32,
        q_row_stride: i32,
        k_row_stride: i32,
        v_row_stride: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineGroupRmsNormGatedF32(
        out: *mut f32,
        o: *const f32,
        z: *const f32,
        weight: *const c_void,
        eps: f32,
        rows: i32,
        group_size: i32,
        n_groups: i32,
        use_sigmoid: i32,
        share_weight: i32,
        weight_is_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineBridgeTopMEmbedF32(
        out: *mut f32,
        logits: *const f32,
        emb_core: *const c_void,
        raw_e: *const f32,
        raw_inv_temp: f32,
        n_logit_rows: i32,
        k_core: i32,
        hidden: i32,
        top_m: i32,
        emb_is_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineBridgeAlibiCrossAttnF32(
        out: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        slopes: *const f32,
        scale: f32,
        rows: i32,
        num_heads: i32,
        hd: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineBridgeRmsWritebackF32(
        h: *mut f32,
        u: *const f32,
        write_scale: f32,
        rms_floor: f32,
        rows: i32,
        hidden: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineRmsConcatPairWeightedF32(
        out: *mut f32,
        left: *const f32,
        right: *const f32,
        w_left: *const c_void,
        w_right: *const c_void,
        eps: f32,
        rows: i32,
        hidden: i32,
        left_w_bf16: i32,
        right_w_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineWeightedSumTaps6F32(
        out: *mut f32,
        layer_fusion_weights: *const f32,
        taps6: *const f32,
        num_layers: i32,
        hidden: i32,
        accumulate: i32,
        stream: ffi::CudaStream,
    ) -> i32;

    fn mantleCudaDspineSlotInitAssembleF32(
        out: *mut f32,
        raw_e: *const f32,
        slot_embed: *const c_void,
        silu_up: *const f32,
        eps: f32,
        n_slots: i32,
        hidden: i32,
        slot_embed_is_bf16: i32,
        stream: ffi::CudaStream,
    ) -> i32;
}

const GDN_HEAD_DIM: usize = 128;
const MAX_WY_ROWS: usize = 16;
const MAX_ALIBI_HD: usize = 128;
const MAX_TOPM: usize = 32;

fn mul2(op: &'static str, a: usize, b: usize) -> Result<usize, CudaError> {
    a.checked_mul(b)
        .ok_or_else(|| CudaError::invalid(op, "buffer dimension product overflows usize"))
}

fn mul3(op: &'static str, a: usize, b: usize, c: usize) -> Result<usize, CudaError> {
    mul2(op, a, b).and_then(|ab| mul2(op, ab, c))
}

fn strided_need(
    op: &'static str,
    rows: usize,
    row_stride: usize,
    row_width: usize,
) -> Result<usize, CudaError> {
    if row_stride < row_width {
        return Err(CudaError::invalid(
            op,
            format!("row_stride ({row_stride}) must be >= row_width ({row_width})"),
        ));
    }
    let prefix = mul2(op, rows.saturating_sub(1), row_stride)?;
    prefix
        .checked_add(row_width)
        .ok_or_else(|| CudaError::invalid(op, "strided buffer length overflows usize"))
}

fn weight_ptr_and_bf16(
    op: &'static str,
    buf: &DeviceBuffer,
    needed: usize,
    name: &'static str,
) -> Result<(*const c_void, i32), CudaError> {
    if buf.len() < needed {
        return Err(CudaError::invalid(
            op,
            format!("{name} has {} elements, kernel needs {needed}", buf.len()),
        ));
    }
    match buf.dtype() {
        DType::F32 => Ok((buf.f32_const(op)?.cast(), 0)),
        DType::BF16 => Ok((buf.u16_const(op)?.cast(), 1)),
        other => Err(CudaError::invalid(
            op,
            format!("{name} must be F32 or BF16, got {other:?}"),
        )),
    }
}

fn rms_norm_unit_offset_raw(
    cuda: &Cuda,
    out_ptr: *mut f32,
    x_ptr: *const f32,
    weight: &DeviceBuffer,
    eps: f32,
    add_unit: bool,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineRmsNormUnitOffsetF32";
    let n_vecs = mul2(OP, rows, num_heads)?;
    let n_vecs_c = dim(OP, "n_vecs", n_vecs)?;
    let hd_c = dim(OP, "hd", hd)?;
    let (w_ptr, w_bf16) = weight_ptr_and_bf16(OP, weight, hd, "weight")?;
    // SAFETY: `out_ptr` and `x_ptr` cover `n_vecs * hd` F32 elements (possibly aliased
    // for in-place execution), and `weight` covers `hd` elements of F32/BF16.
    check(
        unsafe {
            mantleCudaDspineRmsNormUnitOffsetF32(
                out_ptr,
                x_ptr,
                w_ptr,
                eps,
                i32::from(add_unit),
                w_bf16,
                n_vecs_c,
                hd_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies per-head RMSNorm to `[rows, num_heads * hd]` with weight `[hd]`
/// (F32 or BF16), optionally adding `1.0` to the weight (`1 + w`).
pub fn rms_norm_unit_offset(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    add_unit: bool,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineRmsNormUnitOffsetF32";
    let total = mul3(OP, rows, num_heads, hd)?;
    out.require_len(total, OP)?;
    x.require_len(total, OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let x_ptr = x.f32_const(OP)?;
    rms_norm_unit_offset_raw(
        cuda, out_ptr, x_ptr, weight, eps, add_unit, rows, num_heads, hd,
    )
}

/// In-place variant of [`rms_norm_unit_offset`].
pub fn rms_norm_unit_offset_in_place(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    add_unit: bool,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineRmsNormUnitOffsetF32";
    let total = mul3(OP, rows, num_heads, hd)?;
    x.require_len(total, OP)?;
    let ptr = x.f32_ptr(OP)?;
    rms_norm_unit_offset_raw(cuda, ptr, ptr, weight, eps, add_unit, rows, num_heads, hd)
}

fn q_scale_unit_offset_raw(
    cuda: &Cuda,
    out_ptr: *mut f32,
    q_ptr: *const f32,
    q_scale: &DeviceBuffer,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineQScaleUnitOffsetF32";
    let head_stride = mul2(OP, num_heads, hd)?;
    let rows_c = dim(OP, "rows", rows)?;
    let stride_c = dim(OP, "head_stride", head_stride)?;
    let (s_ptr, s_bf16) = weight_ptr_and_bf16(OP, q_scale, head_stride, "q_scale")?;
    // SAFETY: `out_ptr` and `q_ptr` cover `rows * head_stride` F32 elements and
    // `q_scale` covers `head_stride` elements of F32/BF16.
    check(
        unsafe {
            mantleCudaDspineQScaleUnitOffsetF32(
                out_ptr,
                q_ptr,
                s_ptr,
                rows_c,
                stride_c,
                s_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `out = q * (1.0 + q_scale)` over `[rows, num_heads, hd]` where
/// `q_scale` is `[num_heads, hd]` (F32 or BF16).
pub fn q_scale_unit_offset(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    q_scale: &DeviceBuffer,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineQScaleUnitOffsetF32";
    let total = mul3(OP, rows, num_heads, hd)?;
    out.require_len(total, OP)?;
    q.require_len(total, OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    q_scale_unit_offset_raw(cuda, out_ptr, q_ptr, q_scale, rows, num_heads, hd)
}

/// In-place variant of [`q_scale_unit_offset`].
pub fn q_scale_unit_offset_in_place(
    cuda: &Cuda,
    q: &mut DeviceBuffer,
    q_scale: &DeviceBuffer,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineQScaleUnitOffsetF32";
    let total = mul3(OP, rows, num_heads, hd)?;
    q.require_len(total, OP)?;
    let ptr = q.f32_ptr(OP)?;
    q_scale_unit_offset_raw(cuda, ptr, ptr, q_scale, rows, num_heads, hd)
}

/// Splits fused `q_proj` output `[rows, num_heads, 2 * hd]` into contiguous
/// `q_out` and `gate_out` (`[rows, num_heads, hd]`), supporting per-head
/// interleaved `[rows, num_heads, 2, hd]` (`per_head_interleaved = true`) and
/// flat-half `[rows, 2, num_heads, hd]` (`per_head_interleaved = false`).
pub fn split_q_gate(
    cuda: &Cuda,
    q_out: &mut DeviceBuffer,
    gate_out: &mut DeviceBuffer,
    qg: &DeviceBuffer,
    rows: usize,
    num_heads: usize,
    hd: usize,
    per_head_interleaved: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineSplitQGateF32";
    let half_elems = mul3(OP, rows, num_heads, hd)?;
    let qg_elems = mul2(OP, half_elems, 2)?;
    q_out.require_len(half_elems, OP)?;
    gate_out.require_len(half_elems, OP)?;
    qg.require_len(qg_elems, OP)?;
    let rows_c = dim(OP, "rows", rows)?;
    let heads_c = dim(OP, "num_heads", num_heads)?;
    let hd_c = dim(OP, "hd", hd)?;
    let q_ptr = q_out.f32_ptr(OP)?;
    let g_ptr = gate_out.f32_ptr(OP)?;
    let qg_ptr = qg.f32_const(OP)?;
    // SAFETY: `q_out` and `gate_out` cover `half_elems`, `qg` covers `2 * half_elems`.
    check(
        unsafe {
            mantleCudaDspineSplitQGateF32(
                q_ptr,
                g_ptr,
                qg_ptr,
                rows_c,
                heads_c,
                hd_c,
                i32::from(per_head_interleaved),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Multiplies `out[..n]` in place by `sigmoid(gate[..n])`.
pub fn mul_sigmoid_f32(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineMulSigmoidF32";
    out.require_len(n, OP)?;
    gate.require_len(n, OP)?;
    let n_c = dim(OP, "n", n)?;
    let out_ptr = out.f32_ptr(OP)?;
    let gate_ptr = gate.f32_const(OP)?;
    // SAFETY: both buffers hold at least `n` F32 elements.
    check(
        unsafe { mantleCudaDspineMulSigmoidF32(out_ptr, gate_ptr, n_c, cuda.stream) },
        OP,
    )
}

/// Causal width-4 depthwise convolution over `[bnd_0, bnd_1, bnd_2, blk_0..blk_{rows-1}]`
/// followed by SiLU and optional per-head L2 normalization (`head_dim = 128`,
/// `eps = 1e-6`) on the first `l2_norm_heads` slices.
///
/// Bit `k` (`0 = oldest .. 2 = newest`) of `bnd_valid_mask` enables boundary row `k`;
/// disabled boundary slots contribute zero without mutating `bnd_x`.
pub fn gdn_boundary_conv4(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    bnd_x: &DeviceBuffer,
    blk_x: &DeviceBuffer,
    conv_w: &DeviceBuffer,
    bnd_valid_mask: u32,
    rows: usize,
    conv_dim: usize,
    l2_norm_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGdnBoundaryConv4F32";
    let norm_channels = mul2(OP, l2_norm_heads, GDN_HEAD_DIM)?;
    if norm_channels > conv_dim {
        return Err(CudaError::invalid(
            OP,
            format!("l2_norm_heads * 128 ({norm_channels}) exceeds conv_dim ({conv_dim})"),
        ));
    }
    let blk_need = mul2(OP, rows, conv_dim)?;
    let bnd_need = mul2(OP, 3, conv_dim)?;
    let w_need = mul2(OP, conv_dim, 4)?;
    out.require_len(blk_need, OP)?;
    blk_x.require_len(blk_need, OP)?;
    bnd_x.require_len(bnd_need, OP)?;
    let (w_ptr, w_bf16) = weight_ptr_and_bf16(OP, conv_w, w_need, "conv_w")?;
    let rows_c = dim(OP, "rows", rows)?;
    let dim_c = dim(OP, "conv_dim", conv_dim)?;
    let l2_c = i32::try_from(l2_norm_heads)
        .map_err(|_| CudaError::invalid(OP, "l2_norm_heads overflows i32"))?;
    let mask_c = (bnd_valid_mask & 0x7) as i32;
    let out_ptr = out.f32_ptr(OP)?;
    let bnd_ptr = bnd_x.f32_const(OP)?;
    let blk_ptr = blk_x.f32_const(OP)?;
    // SAFETY: `out`, `blk_x`, `bnd_x`, and `conv_w` cover their checked shapes.
    check(
        unsafe {
            mantleCudaDspineGdnBoundaryConv4F32(
                out_ptr,
                bnd_ptr,
                blk_ptr,
                w_ptr,
                mask_c,
                rows_c,
                dim_c,
                l2_c,
                w_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Non-mutating GDN `readonly` projection against frozen target state `state`
/// (`[n_value_heads, head_key_dim, head_value_dim]`).
///
/// Computes `out[r, vh, vd] = scale * sum_k q[r, vh / (v_heads / k_heads), k] * state[vh, k, vd]`,
/// where `scale` is `1 / sqrt(head_key_dim)`.
pub fn gdn_readonly(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    state: &DeviceBuffer,
    scale: f32,
    rows: usize,
    q_row_stride: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGdnReadonlyF32";
    if n_key_heads == 0 || !n_value_heads.is_multiple_of(n_key_heads) {
        return Err(CudaError::invalid(
            OP,
            "n_value_heads must be a positive multiple of n_key_heads",
        ));
    }
    let key_dim = mul2(OP, n_key_heads, head_key_dim)?;
    let q_need = strided_need(OP, rows, q_row_stride, key_dim)?;
    let state_need = mul3(OP, n_value_heads, head_key_dim, head_value_dim)?;
    let out_need = mul3(OP, rows, n_value_heads, head_value_dim)?;
    out.require_len(out_need, OP)?;
    q.require_len(q_need, OP)?;
    state.require_len(state_need, OP)?;
    let rows_c = dim(OP, "rows", rows)?;
    let q_stride_c = dim(OP, "q_row_stride", q_row_stride)?;
    let hkd_c = dim(OP, "head_key_dim", head_key_dim)?;
    let hvd_c = dim(OP, "head_value_dim", head_value_dim)?;
    let nvh_c = dim(OP, "n_value_heads", n_value_heads)?;
    let nkh_c = dim(OP, "n_key_heads", n_key_heads)?;
    let out_ptr = out.f32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    let state_ptr = state.f32_const(OP)?;
    // SAFETY: `state` is read-only and all buffers cover their validated shapes.
    check(
        unsafe {
            mantleCudaDspineGdnReadonlyF32(
                out_ptr,
                q_ptr,
                state_ptr,
                scale,
                rows_c,
                q_stride_c,
                hkd_c,
                hvd_c,
                nvh_c,
                nkh_c,
                cuda.stream,
            )
        },
        OP,
    )
}

fn gdn_inblock_wy_raw(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    k_ptr: *const f32,
    v_ptr: *const f32,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    a_log: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    state: &DeviceBuffer,
    scale: f32,
    rows: usize,
    q_row_stride: usize,
    k_row_stride: usize,
    v_row_stride: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGdnInblockWyF32";
    if rows == 0 || rows > MAX_WY_ROWS {
        return Err(CudaError::invalid(
            OP,
            format!("rows must be in 1..={MAX_WY_ROWS}, got {rows}"),
        ));
    }
    if head_key_dim == 0 || head_key_dim > GDN_HEAD_DIM {
        return Err(CudaError::invalid(
            OP,
            format!("head_key_dim must be in 1..={GDN_HEAD_DIM}, got {head_key_dim}"),
        ));
    }
    if n_key_heads == 0 || !n_value_heads.is_multiple_of(n_key_heads) {
        return Err(CudaError::invalid(
            OP,
            "n_value_heads must be a positive multiple of n_key_heads",
        ));
    }
    let key_dim = mul2(OP, n_key_heads, head_key_dim)?;
    let value_dim = mul2(OP, n_value_heads, head_value_dim)?;
    let q_need = strided_need(OP, rows, q_row_stride, key_dim)?;
    let ab_need = mul2(OP, rows, n_value_heads)?;
    let state_need = mul3(OP, n_value_heads, head_key_dim, head_value_dim)?;
    let out_need = mul2(OP, rows, value_dim)?;
    out.require_len(out_need, OP)?;
    q.require_len(q_need, OP)?;
    a.require_len(ab_need, OP)?;
    b.require_len(ab_need, OP)?;
    a_log.require_len(n_value_heads, OP)?;
    dt_bias.require_len(n_value_heads, OP)?;
    state.require_len(state_need, OP)?;

    let rows_c = dim(OP, "rows", rows)?;
    let qs_c = dim(OP, "q_row_stride", q_row_stride)?;
    let ks_c = dim(OP, "k_row_stride", k_row_stride)?;
    let vs_c = dim(OP, "v_row_stride", v_row_stride)?;
    let hkd_c = dim(OP, "head_key_dim", head_key_dim)?;
    let hvd_c = dim(OP, "head_value_dim", head_value_dim)?;
    let nvh_c = dim(OP, "n_value_heads", n_value_heads)?;
    let nkh_c = dim(OP, "n_key_heads", n_key_heads)?;

    let out_ptr = out.f32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    let a_ptr = a.f32_const(OP)?;
    let b_ptr = b.f32_const(OP)?;
    let alog_ptr = a_log.f32_const(OP)?;
    let dt_ptr = dt_bias.f32_const(OP)?;
    let state_ptr = state.f32_const(OP)?;

    // SAFETY: `state` is read-only and callers verified `k_ptr` and `v_ptr` cover
    // their strided row extents alongside the checked F32 buffers above.
    check(
        unsafe {
            mantleCudaDspineGdnInblockWyF32(
                out_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                a_ptr,
                b_ptr,
                alog_ptr,
                dt_ptr,
                state_ptr,
                scale,
                rows_c,
                qs_c,
                ks_c,
                vs_c,
                hkd_c,
                hvd_c,
                nvh_c,
                nkh_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Non-mutating compact-WY GDN continuation for `rows <= 16` against read-only
/// initial state `state` (`[n_value_heads, head_key_dim, head_value_dim]`).
///
/// Expects L2-normalized `q` and `k` (GQA-mapped via `n_value_heads / n_key_heads`).
pub fn gdn_inblock_wy(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    a_log: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    state: &DeviceBuffer,
    scale: f32,
    rows: usize,
    q_row_stride: usize,
    k_row_stride: usize,
    v_row_stride: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGdnInblockWyF32";
    let key_dim = mul2(OP, n_key_heads, head_key_dim)?;
    let value_dim = mul2(OP, n_value_heads, head_value_dim)?;
    let k_need = strided_need(OP, rows, k_row_stride, key_dim)?;
    let v_need = strided_need(OP, rows, v_row_stride, value_dim)?;
    k.require_len(k_need, OP)?;
    v.require_len(v_need, OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    gdn_inblock_wy_raw(
        cuda,
        out,
        q,
        k_ptr,
        v_ptr,
        a,
        b,
        a_log,
        dt_bias,
        state,
        scale,
        rows,
        q_row_stride,
        k_row_stride,
        v_row_stride,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
    )
}

/// Packed-KV variant of [`gdn_inblock_wy`] reading `[K | V]` directly from the
/// row-contiguous `kv_conv` buffer (`[rows, key_dim + value_dim]`) without copies.
pub fn gdn_inblock_wy_packed_kv(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    kv_conv: &DeviceBuffer,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    a_log: &DeviceBuffer,
    dt_bias: &DeviceBuffer,
    state: &DeviceBuffer,
    scale: f32,
    rows: usize,
    q_row_stride: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    n_value_heads: usize,
    n_key_heads: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGdnInblockWyF32";
    let key_dim = mul2(OP, n_key_heads, head_key_dim)?;
    let value_dim = mul2(OP, n_value_heads, head_value_dim)?;
    let kv_stride = key_dim
        .checked_add(value_dim)
        .ok_or_else(|| CudaError::invalid(OP, "key_dim + value_dim overflows usize"))?;
    let kv_need = mul2(OP, rows, kv_stride)?;
    kv_conv.require_len(kv_need, OP)?;
    let k_ptr = kv_conv.f32_const(OP)?;
    // SAFETY: `rows >= 1` and `kv_conv` covers `rows * (key_dim + value_dim)` floats.
    let v_ptr = unsafe { k_ptr.add(key_dim) };
    gdn_inblock_wy_raw(
        cuda,
        out,
        q,
        k_ptr,
        v_ptr,
        a,
        b,
        a_log,
        dt_bias,
        state,
        scale,
        rows,
        q_row_stride,
        kv_stride,
        kv_stride,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
    )
}

fn dspine_group_rmsnorm_gated_raw(
    cuda: &Cuda,
    out_ptr: *mut f32,
    o_ptr: *const f32,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    rows: usize,
    group_size: usize,
    n_groups: usize,
    use_sigmoid: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGroupRmsNormGatedF32";
    let value_dim = mul2(OP, n_groups, group_size)?;
    let total = mul2(OP, rows, value_dim)?;
    z.require_len(total, OP)?;
    let share_weight = if weight.len() >= value_dim {
        false
    } else if weight.len() >= group_size {
        true
    } else {
        return Err(CudaError::invalid(
            OP,
            format!(
                "weight has {} elements, need {group_size} (shared) or {value_dim} (per-group)",
                weight.len()
            ),
        ));
    };
    let w_need = if share_weight { group_size } else { value_dim };
    let (w_ptr, w_bf16) = weight_ptr_and_bf16(OP, weight, w_need, "weight")?;
    let rows_c = dim(OP, "rows", rows)?;
    let gs_c = dim(OP, "group_size", group_size)?;
    let ng_c = dim(OP, "n_groups", n_groups)?;
    let z_ptr = z.f32_const(OP)?;
    // SAFETY: `out_ptr`, `o_ptr`, `z`, and `weight` cover their validated shapes.
    check(
        unsafe {
            mantleCudaDspineGroupRmsNormGatedF32(
                out_ptr,
                o_ptr,
                z_ptr,
                w_ptr,
                eps,
                rows_c,
                gs_c,
                ng_c,
                i32::from(use_sigmoid),
                i32::from(share_weight),
                w_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Group RMSNorm with configurable gate: `rms(o, w) * sigmoid(z)` when
/// `use_sigmoid` is true, or `rms(o, w) * silu(z)` when false.
///
/// Accepts either shared `[group_size]` or per-group `[n_groups * group_size]`
/// F32/BF16 weights.
pub fn dspine_group_rmsnorm_gated(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    o: &DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    rows: usize,
    group_size: usize,
    n_groups: usize,
    use_sigmoid: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGroupRmsNormGatedF32";
    let total = mul3(OP, rows, n_groups, group_size)?;
    out.require_len(total, OP)?;
    o.require_len(total, OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let o_ptr = o.f32_const(OP)?;
    dspine_group_rmsnorm_gated_raw(
        cuda,
        out_ptr,
        o_ptr,
        z,
        weight,
        eps,
        rows,
        group_size,
        n_groups,
        use_sigmoid,
    )
}

/// In-place variant of [`dspine_group_rmsnorm_gated`] updating `o` in place.
pub fn dspine_group_rmsnorm_gated_in_place(
    cuda: &Cuda,
    o: &mut DeviceBuffer,
    z: &DeviceBuffer,
    weight: &DeviceBuffer,
    eps: f32,
    rows: usize,
    group_size: usize,
    n_groups: usize,
    use_sigmoid: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineGroupRmsNormGatedF32";
    let total = mul3(OP, rows, n_groups, group_size)?;
    o.require_len(total, OP)?;
    let ptr = o.f32_ptr(OP)?;
    dspine_group_rmsnorm_gated_raw(
        cuda,
        ptr,
        ptr,
        z,
        weight,
        eps,
        rows,
        group_size,
        n_groups,
        use_sigmoid,
    )
}

/// Token Spine top-M (`M <= 32`) softmax expectation over `emb_core` `[k_core, hidden]`
/// (F32 or BF16), writing rows `1..=n_logit_rows` of `out` and keeping row `0` = `raw_e`.
pub fn bridge_topm_embed(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    logits: &DeviceBuffer,
    emb_core: &DeviceBuffer,
    raw_e: Option<&DeviceBuffer>,
    raw_inv_temp: f32,
    n_logit_rows: usize,
    k_core: usize,
    hidden: usize,
    top_m: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineBridgeTopMEmbedF32";
    if top_m == 0 || top_m > MAX_TOPM {
        return Err(CudaError::invalid(
            OP,
            format!("top_m must be in 1..={MAX_TOPM}, got {top_m}"),
        ));
    }
    let out_rows = n_logit_rows
        .checked_add(1)
        .ok_or_else(|| CudaError::invalid(OP, "n_logit_rows + 1 overflows"))?;
    let out_need = mul2(OP, out_rows, hidden)?;
    let logits_need = mul2(OP, n_logit_rows, k_core)?;
    let emb_need = mul2(OP, k_core, hidden)?;
    out.require_len(out_need, OP)?;
    logits.require_len(logits_need, OP)?;
    let (emb_ptr, emb_bf16) = weight_ptr_and_bf16(OP, emb_core, emb_need, "emb_core")?;
    let raw_e_ptr = match raw_e {
        Some(buf) => {
            buf.require_len(hidden, OP)?;
            buf.f32_const(OP)?
        }
        None => std::ptr::null(),
    };
    let rows_c = dim(OP, "n_logit_rows", n_logit_rows)?;
    let k_c = dim(OP, "k_core", k_core)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let m_c = dim(OP, "top_m", top_m)?;
    let out_ptr = out.f32_ptr(OP)?;
    let logits_ptr = logits.f32_const(OP)?;
    // SAFETY: all device buffers cover their validated shapes.
    check(
        unsafe {
            mantleCudaDspineBridgeTopMEmbedF32(
                out_ptr,
                logits_ptr,
                emb_ptr,
                raw_e_ptr,
                raw_inv_temp,
                rows_c,
                k_c,
                h_c,
                m_c,
                emb_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Causal ALiBi cross-attention for Token Spine (`rows <= 16`, `hd <= 128`),
/// accepting caller-supplied `[num_heads]` ALiBi `slopes` on device.
pub fn bridge_alibi_cross_attn(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    q: &DeviceBuffer,
    k: &DeviceBuffer,
    v: &DeviceBuffer,
    slopes: &DeviceBuffer,
    scale: f32,
    rows: usize,
    num_heads: usize,
    hd: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineBridgeAlibiCrossAttnF32";
    if rows == 0 || rows > MAX_WY_ROWS {
        return Err(CudaError::invalid(
            OP,
            format!("rows must be in 1..={MAX_WY_ROWS}, got {rows}"),
        ));
    }
    if hd == 0 || hd > MAX_ALIBI_HD {
        return Err(CudaError::invalid(
            OP,
            format!("hd must be in 1..={MAX_ALIBI_HD}, got {hd}"),
        ));
    }
    let total = mul3(OP, rows, num_heads, hd)?;
    out.require_len(total, OP)?;
    q.require_len(total, OP)?;
    k.require_len(total, OP)?;
    v.require_len(total, OP)?;
    slopes.require_len(num_heads, OP)?;
    let rows_c = dim(OP, "rows", rows)?;
    let heads_c = dim(OP, "num_heads", num_heads)?;
    let hd_c = dim(OP, "hd", hd)?;
    let out_ptr = out.f32_ptr(OP)?;
    let q_ptr = q.f32_const(OP)?;
    let k_ptr = k.f32_const(OP)?;
    let v_ptr = v.f32_const(OP)?;
    let slopes_ptr = slopes.f32_const(OP)?;
    // SAFETY: `out`, `q`, `k`, `v`, and `slopes` cover their checked F32 shapes.
    check(
        unsafe {
            mantleCudaDspineBridgeAlibiCrossAttnF32(
                out_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                slopes_ptr,
                scale,
                rows_c,
                heads_c,
                hd_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Token Spine RMS-scaled writeback:
/// `h[r, c] += max(sqrt(mean(h[r]^2)), rms_floor) * write_scale * u[r, c]`.
pub fn bridge_rms_writeback(
    cuda: &Cuda,
    h: &mut DeviceBuffer,
    u: &DeviceBuffer,
    write_scale: f32,
    rms_floor: f32,
    rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineBridgeRmsWritebackF32";
    let total = mul2(OP, rows, hidden)?;
    h.require_len(total, OP)?;
    u.require_len(total, OP)?;
    let rows_c = dim(OP, "rows", rows)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let h_ptr = h.f32_ptr(OP)?;
    let u_ptr = u.f32_const(OP)?;
    // SAFETY: `h` and `u` cover `rows * hidden` F32 elements.
    check(
        unsafe {
            mantleCudaDspineBridgeRmsWritebackF32(
                h_ptr,
                u_ptr,
                write_scale,
                rms_floor,
                rows_c,
                h_c,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Computes `out[r, 0..H] = rms(left[r], w_left, eps)` and
/// `out[r, H..2*H] = rms(right[r], w_right, eps)` (`w_left`/`w_right` in F32 or BF16).
pub fn rms_concat_pair_weighted_f32(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    left: &DeviceBuffer,
    right: &DeviceBuffer,
    w_left: &DeviceBuffer,
    w_right: &DeviceBuffer,
    eps: f32,
    rows: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineRmsConcatPairWeightedF32";
    let in_need = mul2(OP, rows, hidden)?;
    let out_need = mul2(OP, in_need, 2)?;
    out.require_len(out_need, OP)?;
    left.require_len(in_need, OP)?;
    right.require_len(in_need, OP)?;
    let (wl_ptr, wl_bf16) = weight_ptr_and_bf16(OP, w_left, hidden, "w_left")?;
    let (wr_ptr, wr_bf16) = weight_ptr_and_bf16(OP, w_right, hidden, "w_right")?;
    let rows_c = dim(OP, "rows", rows)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let out_ptr = out.f32_ptr(OP)?;
    let l_ptr = left.f32_const(OP)?;
    let r_ptr = right.f32_const(OP)?;
    // SAFETY: `out`, `left`, `right`, `w_left`, and `w_right` cover their validated shapes.
    check(
        unsafe {
            mantleCudaDspineRmsConcatPairWeightedF32(
                out_ptr,
                l_ptr,
                r_ptr,
                wl_ptr,
                wr_ptr,
                eps,
                rows_c,
                h_c,
                wl_bf16,
                wr_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Applies per-layer softmax over `[num_layers, 6]` `layer_fusion_weights` to
/// `[6, hidden]` `taps6`, writing or accumulating into `[num_layers, hidden]` `out`.
pub fn weighted_sum_taps6_f32(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    layer_fusion_weights: &DeviceBuffer,
    taps6: &DeviceBuffer,
    num_layers: usize,
    hidden: usize,
    accumulate: bool,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineWeightedSumTaps6F32";
    let w_need = mul2(OP, num_layers, 6)?;
    let taps_need = mul2(OP, 6, hidden)?;
    let out_need = mul2(OP, num_layers, hidden)?;
    out.require_len(out_need, OP)?;
    layer_fusion_weights.require_len(w_need, OP)?;
    taps6.require_len(taps_need, OP)?;
    let nl_c = dim(OP, "num_layers", num_layers)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let out_ptr = out.f32_ptr(OP)?;
    let w_ptr = layer_fusion_weights.f32_const(OP)?;
    let taps_ptr = taps6.f32_const(OP)?;
    // SAFETY: `out`, `layer_fusion_weights`, and `taps6` cover their checked F32 shapes.
    check(
        unsafe {
            mantleCudaDspineWeightedSumTaps6F32(
                out_ptr,
                w_ptr,
                taps_ptr,
                nl_c,
                h_c,
                i32::from(accumulate),
                cuda.stream,
            )
        },
        OP,
    )
}

/// Assembles `out[j] = sqrt(max(mean(raw_e^2), eps)) * (slot_embed[j] + silu_up[j])`
/// for `j in 0..n_slots` (`slot_embed` in F32 or BF16).
pub fn slot_init_assemble_f32(
    cuda: &Cuda,
    out: &mut DeviceBuffer,
    raw_e: &DeviceBuffer,
    slot_embed: &DeviceBuffer,
    silu_up: &DeviceBuffer,
    eps: f32,
    n_slots: usize,
    hidden: usize,
) -> Result<(), CudaError> {
    const OP: &str = "mantleCudaDspineSlotInitAssembleF32";
    let total = mul2(OP, n_slots, hidden)?;
    out.require_len(total, OP)?;
    raw_e.require_len(hidden, OP)?;
    silu_up.require_len(total, OP)?;
    let (emb_ptr, emb_bf16) = weight_ptr_and_bf16(OP, slot_embed, total, "slot_embed")?;
    let slots_c = dim(OP, "n_slots", n_slots)?;
    let h_c = dim(OP, "hidden", hidden)?;
    let out_ptr = out.f32_ptr(OP)?;
    let raw_ptr = raw_e.f32_const(OP)?;
    let up_ptr = silu_up.f32_const(OP)?;
    // SAFETY: `out`, `raw_e`, `slot_embed`, and `silu_up` cover their validated shapes.
    check(
        unsafe {
            mantleCudaDspineSlotInitAssembleF32(
                out_ptr,
                raw_ptr,
                emb_ptr,
                up_ptr,
                eps,
                slots_c,
                h_c,
                emb_bf16,
                cuda.stream,
            )
        },
        OP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_ops::activations::{exact_sigmoid, exact_softplus};

    fn f32_to_bf16_round(v: f32) -> u16 {
        let bits = v.to_bits();
        let round_bias = 0x7FFFu32 + ((bits >> 16) & 1);
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    }

    fn bf16_to_f32(raw: u16) -> f32 {
        f32::from_bits(u32::from(raw) << 16)
    }

    fn upload_bf16_from_f32(cuda: &Cuda, vals: &[f32]) -> (DeviceBuffer, Vec<f32>) {
        let raw: Vec<u16> = vals.iter().copied().map(f32_to_bf16_round).collect();
        let rounded: Vec<f32> = raw.iter().copied().map(bf16_to_f32).collect();
        let buf = cuda.alloc_bf16(raw.len()).expect("alloc bf16");
        buf.upload_u16(cuda, &raw).expect("upload bf16");
        (buf, rounded)
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut max_idx = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{label}: non-finite gpu output at {i}: {g}");
            let d = (g - w).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff} > tol={tol} at idx {max_idx} (got={}, want={})",
            got[max_idx],
            want[max_idx]
        );
    }

    fn cpu_silu(x: f32) -> f32 {
        x * exact_sigmoid(x)
    }

    fn cpu_rmsnorm(row: &[f32], weight: &[f32], eps: f32, add_unit: bool) -> Vec<f32> {
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (row.len() as f32);
        let inv = (mean_sq + eps).sqrt().recip();
        row.iter()
            .zip(weight)
            .map(|(&v, &w)| v * inv * if add_unit { 1.0 + w } else { w })
            .collect()
    }

    #[test]
    fn qsa_unit_offset_norms_scale_and_split_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let rows = 7usize;
        let num_heads = 4usize;
        let hd = 64usize;
        let total = rows * num_heads * hd;
        let eps = 1e-6f32;

        let x_host: Vec<f32> = (0..total)
            .map(|i| (((i * 29 + 7) % 113) as f32 - 56.0) * 0.03)
            .collect();
        let w_host: Vec<f32> = (0..hd)
            .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let scale_host: Vec<f32> = (0..num_heads * hd)
            .map(|i| (((i * 11 + 5) % 47) as f32 - 23.0) * 0.05)
            .collect();

        let d_x = cuda.alloc_from(&x_host).expect("alloc x");
        let (d_w_bf16, w_bf16_f32) = upload_bf16_from_f32(&cuda, &w_host);
        let d_w_f32 = cuda.alloc_from(&w_host).expect("alloc w f32");
        let mut d_out = cuda.alloc_f32(total).expect("alloc out");

        for (add_unit, use_bf16) in [(true, true), (false, false), (true, false)] {
            let d_w = if use_bf16 { &d_w_bf16 } else { &d_w_f32 };
            let w_ref = if use_bf16 { &w_bf16_f32 } else { &w_host };
            rms_norm_unit_offset(
                &cuda, &mut d_out, &d_x, d_w, eps, add_unit, rows, num_heads, hd,
            )
            .expect("rms_norm_unit_offset");
            let mut got = vec![0.0f32; total];
            d_out.download(&cuda, &mut got).expect("download");
            let mut want = Vec::with_capacity(total);
            for v in 0..rows * num_heads {
                want.extend(cpu_rmsnorm(
                    &x_host[v * hd..(v + 1) * hd],
                    w_ref,
                    eps,
                    add_unit,
                ));
            }
            assert_close(&got, &want, 1e-5, "rms_norm_unit_offset");
        }

        // In-place rms_norm_unit_offset + q_scale_unit_offset (BF16).
        let mut d_q = cuda.alloc_from(&x_host).expect("alloc q");
        rms_norm_unit_offset_in_place(&cuda, &mut d_q, &d_w_bf16, eps, true, rows, num_heads, hd)
            .expect("in-place rms_norm");
        let (d_qs_bf16, qs_bf16_f32) = upload_bf16_from_f32(&cuda, &scale_host);
        q_scale_unit_offset_in_place(&cuda, &mut d_q, &d_qs_bf16, rows, num_heads, hd)
            .expect("q_scale_unit_offset_in_place");
        let mut got_qs = vec![0.0f32; total];
        d_q.download(&cuda, &mut got_qs).expect("download q_scale");
        let mut want_qs = Vec::with_capacity(total);
        for r in 0..rows {
            for h in 0..num_heads {
                let off = (r * num_heads + h) * hd;
                let normed = cpu_rmsnorm(&x_host[off..off + hd], &w_bf16_f32, eps, true);
                for (d, val) in normed.into_iter().enumerate() {
                    want_qs.push(val * (1.0 + qs_bf16_f32[h * hd + d]));
                }
            }
        }
        assert_close(&got_qs, &want_qs, 1e-5, "q_scale_unit_offset_in_place");

        // Split Q/gate (both interleaved and flat-half) + mul_sigmoid_f32.
        let qg_host: Vec<f32> = (0..2 * total)
            .map(|i| (((i * 23 + 1) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let d_qg = cuda.alloc_from(&qg_host).expect("alloc qg");
        let mut d_q_split = cuda.alloc_f32(total).expect("alloc q_split");
        let mut d_gate = cuda.alloc_f32(total).expect("alloc gate");
        for interleaved in [true, false] {
            split_q_gate(
                &cuda,
                &mut d_q_split,
                &mut d_gate,
                &d_qg,
                rows,
                num_heads,
                hd,
                interleaved,
            )
            .expect("split_q_gate");
            let mut got_q = vec![0.0f32; total];
            let mut got_g = vec![0.0f32; total];
            d_q_split.download(&cuda, &mut got_q).expect("dl q");
            d_gate.download(&cuda, &mut got_g).expect("dl gate");

            let mut want_q = vec![0.0f32; total];
            let mut want_g = vec![0.0f32; total];
            for r in 0..rows {
                for h in 0..num_heads {
                    for d in 0..hd {
                        let dst = (r * num_heads + h) * hd + d;
                        let (qs, gs) = if interleaved {
                            let base = (r * num_heads + h) * (2 * hd) + d;
                            (qg_host[base], qg_host[base + hd])
                        } else {
                            let hs = num_heads * hd;
                            let base = r * 2 * hs + h * hd + d;
                            (qg_host[base], qg_host[base + hs])
                        };
                        want_q[dst] = qs;
                        want_g[dst] = gs;
                    }
                }
            }
            assert_close(&got_q, &want_q, 1e-6, "split_q_gate q");
            assert_close(&got_g, &want_g, 1e-6, "split_q_gate gate");

            mul_sigmoid_f32(&cuda, &mut d_q_split, &d_gate, total).expect("mul_sigmoid_f32");
            let mut got_mul = vec![0.0f32; total];
            d_q_split.download(&cuda, &mut got_mul).expect("dl mul");
            let want_mul: Vec<f32> = want_q
                .iter()
                .zip(&want_g)
                .map(|(&qv, &gv)| qv * exact_sigmoid(gv))
                .collect();
            assert_close(&got_mul, &want_mul, 1e-5, "mul_sigmoid_f32");
        }
    }

    #[test]
    fn gdn_boundary_conv4_matches_cpu_and_preserves_inputs() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let rows = 7usize;
        let l2_heads = 2usize;
        let total_heads = 4usize;
        let conv_dim = total_heads * GDN_HEAD_DIM;

        let bnd_host: Vec<f32> = (0..3 * conv_dim)
            .map(|i| (((i * 31 + 11) % 79) as f32 - 39.0) * 0.03)
            .collect();
        let blk_host: Vec<f32> = (0..rows * conv_dim)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let cw_host: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (((i * 13 + 3) % 67) as f32 - 33.0) * 0.04)
            .collect();

        let d_bnd = cuda.alloc_from(&bnd_host).expect("alloc bnd");
        let d_blk = cuda.alloc_from(&blk_host).expect("alloc blk");
        let (d_cw_bf16, cw_bf16_f32) = upload_bf16_from_f32(&cuda, &cw_host);
        let d_cw_f32 = cuda.alloc_from(&cw_host).expect("alloc cw f32");
        let mut d_out = cuda.alloc_f32(rows * conv_dim).expect("alloc out");

        for (mask, l2_n, use_bf16) in [
            (0b111u32, l2_heads, false),
            (0b101u32, l2_heads, true),
            (0u32, 0usize, false),
        ] {
            let d_cw = if use_bf16 { &d_cw_bf16 } else { &d_cw_f32 };
            let cw_ref = if use_bf16 { &cw_bf16_f32 } else { &cw_host };
            gdn_boundary_conv4(
                &cuda, &mut d_out, &d_bnd, &d_blk, d_cw, mask, rows, conv_dim, l2_n,
            )
            .expect("gdn_boundary_conv4");
            let mut got = vec![0.0f32; rows * conv_dim];
            d_out.download(&cuda, &mut got).expect("dl conv4");

            let mut want = vec![0.0f32; rows * conv_dim];
            for t in 0..rows {
                for c in 0..conv_dim {
                    let mut sum = 0.0f32;
                    for tap in 0..4isize {
                        let s = (t as isize) - 3 + tap;
                        let sample = if s < 0 {
                            let slot = (3 + s) as usize;
                            if ((mask >> slot) & 1) != 0 {
                                bnd_host[slot * conv_dim + c]
                            } else {
                                0.0
                            }
                        } else {
                            blk_host[(s as usize) * conv_dim + c]
                        };
                        sum += cw_ref[c * 4 + (tap as usize)] * sample;
                    }
                    want[t * conv_dim + c] = cpu_silu(sum);
                }
                for h in 0..l2_n {
                    let slice = &mut want
                        [t * conv_dim + h * GDN_HEAD_DIM..t * conv_dim + (h + 1) * GDN_HEAD_DIM];
                    let sq = slice.iter().map(|&v| v * v).sum::<f32>();
                    let inv = (sq + 1e-6f32).sqrt().recip();
                    for v in slice.iter_mut() {
                        *v *= inv;
                    }
                }
            }
            assert_close(&got, &want, 1e-5, "gdn_boundary_conv4");
        }

        let mut bnd_after = vec![0.0f32; bnd_host.len()];
        let mut blk_after = vec![0.0f32; blk_host.len()];
        d_bnd.download(&cuda, &mut bnd_after).expect("dl bnd");
        d_blk.download(&cuda, &mut blk_after).expect("dl blk");
        assert_eq!(bnd_after, bnd_host, "bnd_x must remain read-only");
        assert_eq!(blk_after, blk_host, "blk_x must remain read-only");
    }

    fn cpu_l2_norm_heads(buf: &mut [f32], rows: usize, n_heads: usize, hd: usize) {
        for r in 0..rows {
            for h in 0..n_heads {
                let s = &mut buf[(r * n_heads + h) * hd..(r * n_heads + h + 1) * hd];
                let inv = (s.iter().map(|&v| v * v).sum::<f32>() + 1e-6f32)
                    .sqrt()
                    .recip();
                for v in s.iter_mut() {
                    *v *= inv;
                }
            }
        }
    }

    #[test]
    fn gdn_readonly_and_inblock_wy_match_cpu_and_preserve_state() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let n_k_heads = 2usize;
        let n_v_heads = 6usize;
        let k_dim = 128usize;
        let v_dim = 128usize;
        let scale = (k_dim as f32).sqrt().recip();

        let init_state: Vec<f32> = (0..n_v_heads * k_dim * v_dim)
            .map(|i| (((i * 17 + 9) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let d_state = cuda.alloc_from(&init_state).expect("alloc state");

        for &rows in &[1usize, 7usize, 16usize] {
            let mut q_host: Vec<f32> = (0..rows * n_k_heads * k_dim)
                .map(|i| (((i * 41 + 3) % 73) as f32 - 36.0) * 0.05)
                .collect();
            let mut k_host: Vec<f32> = (0..rows * n_k_heads * k_dim)
                .map(|i| (((i * 23 + 13) % 83) as f32 - 41.0) * 0.05)
                .collect();
            cpu_l2_norm_heads(&mut q_host, rows, n_k_heads, k_dim);
            cpu_l2_norm_heads(&mut k_host, rows, n_k_heads, k_dim);

            let v_host: Vec<f32> = (0..rows * n_v_heads * v_dim)
                .map(|i| (((i * 29 + 7) % 91) as f32 - 45.0) * 0.04)
                .collect();
            let a_host: Vec<f32> = (0..rows * n_v_heads)
                .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.35)
                .collect();
            let b_host: Vec<f32> = (0..rows * n_v_heads)
                .map(|i| (((i * 19 + 3) % 23) as f32 - 11.0) * 0.25)
                .collect();
            let a_log_host: Vec<f32> = (0..n_v_heads).map(|h| -1.4 + 0.25 * (h as f32)).collect();
            let dt_bias_host: Vec<f32> = (0..n_v_heads)
                .map(|h| match h % 3 {
                    0 => -24.0,
                    1 => 0.5,
                    _ => 24.0,
                })
                .collect();

            let d_q = cuda.alloc_from(&q_host).expect("alloc q");
            let d_k = cuda.alloc_from(&k_host).expect("alloc k");
            let d_v = cuda.alloc_from(&v_host).expect("alloc v");
            let d_a = cuda.alloc_from(&a_host).expect("alloc a");
            let d_b = cuda.alloc_from(&b_host).expect("alloc b");
            let d_alog = cuda.alloc_from(&a_log_host).expect("alloc a_log");
            let d_dt = cuda.alloc_from(&dt_bias_host).expect("alloc dt_bias");
            let mut d_out = cuda.alloc_f32(rows * n_v_heads * v_dim).expect("alloc out");

            // 1. Non-mutating readonly.
            gdn_readonly(
                &cuda,
                &mut d_out,
                &d_q,
                &d_state,
                scale,
                rows,
                n_k_heads * k_dim,
                k_dim,
                v_dim,
                n_v_heads,
                n_k_heads,
            )
            .expect("gdn_readonly");
            let mut got_ro = vec![0.0f32; rows * n_v_heads * v_dim];
            d_out.download(&cuda, &mut got_ro).expect("dl readonly");
            let group_size = n_v_heads / n_k_heads;
            let mut want_ro = vec![0.0f32; rows * n_v_heads * v_dim];
            for r in 0..rows {
                for hv in 0..n_v_heads {
                    let hk = hv / group_size;
                    for vd in 0..v_dim {
                        let mut sum = 0.0f32;
                        for kk in 0..k_dim {
                            sum += q_host[(r * n_k_heads + hk) * k_dim + kk]
                                * init_state[(hv * k_dim + kk) * v_dim + vd];
                        }
                        want_ro[(r * n_v_heads + hv) * v_dim + vd] = sum * scale;
                    }
                }
            }
            assert_close(&got_ro, &want_ro, 1e-5, "gdn_readonly");

            // 2. Non-mutating inblock_wy vs sequential CPU recurrence.
            gdn_inblock_wy(
                &cuda,
                &mut d_out,
                &d_q,
                &d_k,
                &d_v,
                &d_a,
                &d_b,
                &d_alog,
                &d_dt,
                &d_state,
                scale,
                rows,
                n_k_heads * k_dim,
                n_k_heads * k_dim,
                n_v_heads * v_dim,
                k_dim,
                v_dim,
                n_v_heads,
                n_k_heads,
            )
            .expect("gdn_inblock_wy");
            let mut got_wy = vec![0.0f32; rows * n_v_heads * v_dim];
            d_out.download(&cuda, &mut got_wy).expect("dl wy");

            let mut cpu_state = init_state.clone();
            let mut want_wy = vec![0.0f32; rows * n_v_heads * v_dim];
            for r in 0..rows {
                for hv in 0..n_v_heads {
                    let hk = hv / group_size;
                    let s_h = &mut cpu_state[hv * k_dim * v_dim..(hv + 1) * k_dim * v_dim];
                    let g = -a_log_host[hv].exp()
                        * exact_softplus(a_host[r * n_v_heads + hv] + dt_bias_host[hv]);
                    let dec = g.exp();
                    let bet = exact_sigmoid(b_host[r * n_v_heads + hv]);
                    for val in s_h.iter_mut() {
                        *val *= dec;
                    }
                    let k_r =
                        &k_host[(r * n_k_heads + hk) * k_dim..(r * n_k_heads + hk + 1) * k_dim];
                    let v_r =
                        &v_host[(r * n_v_heads + hv) * v_dim..(r * n_v_heads + hv + 1) * v_dim];
                    let q_r =
                        &q_host[(r * n_k_heads + hk) * k_dim..(r * n_k_heads + hk + 1) * k_dim];
                    let mut delta = vec![0.0f32; v_dim];
                    for vd in 0..v_dim {
                        let mut pred = 0.0f32;
                        for kk in 0..k_dim {
                            pred += s_h[kk * v_dim + vd] * k_r[kk];
                        }
                        delta[vd] = bet * (v_r[vd] - pred);
                    }
                    for kk in 0..k_dim {
                        for vd in 0..v_dim {
                            s_h[kk * v_dim + vd] += k_r[kk] * delta[vd];
                        }
                    }
                    for vd in 0..v_dim {
                        let mut sum = 0.0f32;
                        for kk in 0..k_dim {
                            sum += s_h[kk * v_dim + vd] * q_r[kk];
                        }
                        want_wy[(r * n_v_heads + hv) * v_dim + vd] = sum * scale;
                    }
                }
            }
            assert_close(
                &got_wy,
                &want_wy,
                2e-5,
                &format!("gdn_inblock_wy rows={rows}"),
            );

            // 3. Packed KV layout check for rows = 7.
            if rows == 7 {
                let key_dim = n_k_heads * k_dim;
                let val_dim = n_v_heads * v_dim;
                let mut kv_packed = Vec::with_capacity(rows * (key_dim + val_dim));
                for r in 0..rows {
                    kv_packed.extend_from_slice(&k_host[r * key_dim..(r + 1) * key_dim]);
                    kv_packed.extend_from_slice(&v_host[r * val_dim..(r + 1) * val_dim]);
                }
                let d_kv = cuda.alloc_from(&kv_packed).expect("alloc kv_packed");
                gdn_inblock_wy_packed_kv(
                    &cuda, &mut d_out, &d_q, &d_kv, &d_a, &d_b, &d_alog, &d_dt, &d_state, scale,
                    rows, key_dim, k_dim, v_dim, n_v_heads, n_k_heads,
                )
                .expect("gdn_inblock_wy_packed_kv");
                let mut got_packed = vec![0.0f32; rows * val_dim];
                d_out.download(&cuda, &mut got_packed).expect("dl packed");
                assert_close(&got_packed, &want_wy, 2e-5, "gdn_inblock_wy_packed_kv");
            }
        }

        // Bit-exact non-mutation check on S_{a-1}.
        let mut state_after = vec![0.0f32; init_state.len()];
        d_state.download(&cuda, &mut state_after).expect("dl state");
        for (idx, (&before, &after)) in init_state.iter().zip(&state_after).enumerate() {
            assert_eq!(
                before.to_bits(),
                after.to_bits(),
                "S_{{a-1}} mutated at element {idx}: before={before} after={after}"
            );
        }
    }

    #[test]
    fn dspine_group_rmsnorm_gated_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let rows = 7usize;
        let n_groups = 8usize;
        let group_size = 128usize;
        let total = rows * n_groups * group_size;
        let eps = 1e-6f32;

        let o_host: Vec<f32> = (0..total)
            .map(|i| (((i * 37 + 5) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let z_host: Vec<f32> = (0..total)
            .map(|i| (((i * 19 + 7) % 71) as f32 - 35.0) * 0.05)
            .collect();
        let w_shared_host: Vec<f32> = (0..group_size)
            .map(|i| 0.5 + ((i % 29) as f32) * 0.04)
            .collect();
        let w_full_host: Vec<f32> = (0..n_groups * group_size)
            .map(|i| 0.4 + ((i % 31) as f32) * 0.03)
            .collect();

        let d_o = cuda.alloc_from(&o_host).expect("alloc o");
        let d_z = cuda.alloc_from(&z_host).expect("alloc z");
        let (d_ws_bf16, ws_bf16_f32) = upload_bf16_from_f32(&cuda, &w_shared_host);
        let d_wf_f32 = cuda.alloc_from(&w_full_host).expect("alloc wf");
        let mut d_out = cuda.alloc_f32(total).expect("alloc out");

        for (use_sigmoid, shared) in [(true, true), (false, true), (true, false), (false, false)] {
            let d_w = if shared { &d_ws_bf16 } else { &d_wf_f32 };
            let w_ref = if shared { &ws_bf16_f32 } else { &w_full_host };
            dspine_group_rmsnorm_gated(
                &cuda,
                &mut d_out,
                &d_o,
                &d_z,
                d_w,
                eps,
                rows,
                group_size,
                n_groups,
                use_sigmoid,
            )
            .expect("dspine_group_rmsnorm_gated");
            let mut got = vec![0.0f32; total];
            d_out.download(&cuda, &mut got).expect("dl");

            let mut want = vec![0.0f32; total];
            for r in 0..rows {
                for g in 0..n_groups {
                    let base = (r * n_groups + g) * group_size;
                    let w_slice = if shared {
                        w_ref.as_slice()
                    } else {
                        &w_ref[g * group_size..(g + 1) * group_size]
                    };
                    let normed = cpu_rmsnorm(&o_host[base..base + group_size], w_slice, eps, false);
                    for i in 0..group_size {
                        let zv = z_host[base + i];
                        let gate = if use_sigmoid {
                            exact_sigmoid(zv)
                        } else {
                            cpu_silu(zv)
                        };
                        want[base + i] = normed[i] * gate;
                    }
                }
            }
            assert_close(&got, &want, 1e-5, "dspine_group_rmsnorm_gated");
        }
    }

    #[test]
    fn bridge_topm_alibi_and_rms_writeback_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        // 1. bridge_topm_embed (K_core = 600 > 256 and K_core = 8 < top_m).
        let n_logit_rows = 6usize;
        let hidden = 256usize;
        let top_m = 16usize;
        let raw_inv_temp = -0.35f32;
        let raw_e: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
        let d_raw_e = cuda.alloc_from(&raw_e).expect("alloc raw_e");

        for &(k_core, use_bf16) in &[(600usize, true), (600usize, false), (8usize, true)] {
            let mut logits_host: Vec<f32> = (0..n_logit_rows * k_core)
                .map(|i| (((i * 37 + 17) % 503) as f32 - 251.0) * 0.03)
                .collect();
            // Inject equal-logit ties on row 0 to test deterministic lowest-index tie breaking.
            if k_core >= 32 {
                logits_host[5] = 12.5;
                logits_host[17] = 12.5;
                logits_host[31] = 12.5;
            }
            let emb_host: Vec<f32> = (0..k_core * hidden)
                .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let d_logits = cuda.alloc_from(&logits_host).expect("alloc logits");
            let (d_emb_bf16, emb_bf16_f32) = upload_bf16_from_f32(&cuda, &emb_host);
            let d_emb_f32 = cuda.alloc_from(&emb_host).expect("alloc emb f32");
            let d_emb = if use_bf16 { &d_emb_bf16 } else { &d_emb_f32 };
            let emb_ref = if use_bf16 { &emb_bf16_f32 } else { &emb_host };
            let mut d_out = cuda
                .alloc_f32((n_logit_rows + 1) * hidden)
                .expect("alloc bridge out");

            bridge_topm_embed(
                &cuda,
                &mut d_out,
                &d_logits,
                d_emb,
                Some(&d_raw_e),
                raw_inv_temp,
                n_logit_rows,
                k_core,
                hidden,
                top_m,
            )
            .expect("bridge_topm_embed");
            let mut got = vec![0.0f32; (n_logit_rows + 1) * hidden];
            d_out.download(&cuda, &mut got).expect("dl bridge");
            assert_close(&got[..hidden], &raw_e, 1e-6, "bridge_topm row 0 raw_e");

            let beta = 0.5 + 11.5 * exact_sigmoid(raw_inv_temp);
            let m_eff = top_m.min(k_core);
            for r in 0..n_logit_rows {
                let row_l = &logits_host[r * k_core..(r + 1) * k_core];
                let mut pairs: Vec<(f32, usize)> = row_l
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(i, v)| (v, i))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let top = &pairs[..m_eff];
                let max_s = top
                    .iter()
                    .map(|&(v, _)| v * beta)
                    .fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = top.iter().map(|&(v, _)| (v * beta - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                let mut want_row = vec![0.0f32; hidden];
                for (&(_, idx), &ew) in top.iter().zip(&exps) {
                    let p = ew / sum_e;
                    for c in 0..hidden {
                        want_row[c] += p * emb_ref[idx * hidden + c];
                    }
                }
                assert_close(
                    &got[(r + 1) * hidden..(r + 2) * hidden],
                    &want_row,
                    1e-5,
                    "bridge_topm row",
                );
            }
        }

        // 2. bridge_alibi_cross_attn (8 heads, hd = 64, B = 7).
        let rows = 7usize;
        let num_heads = 8usize;
        let hd = 64usize;
        let spine_dim = num_heads * hd;
        let scale = (hd as f32).sqrt().recip();
        let slopes: Vec<f32> = (0..num_heads)
            .map(|i| -0.25 * 2.0f32.powf((i as f32) / 7.0))
            .collect();
        let q_h: Vec<f32> = (0..rows * spine_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.4)
            .collect();
        let k_h: Vec<f32> = (0..rows * spine_dim)
            .map(|i| ((i as f32) * 0.23).cos() * 0.4)
            .collect();
        let v_h: Vec<f32> = (0..rows * spine_dim)
            .map(|i| (((i * 11 + 3) % 59) as f32 - 29.0) * 0.03)
            .collect();

        let d_q = cuda.alloc_from(&q_h).expect("alloc q");
        let d_k = cuda.alloc_from(&k_h).expect("alloc k");
        let d_v = cuda.alloc_from(&v_h).expect("alloc v");
        let d_slopes = cuda.alloc_from(&slopes).expect("alloc slopes");
        let mut d_attn_out = cuda.alloc_f32(rows * spine_dim).expect("alloc attn out");

        bridge_alibi_cross_attn(
            &cuda,
            &mut d_attn_out,
            &d_q,
            &d_k,
            &d_v,
            &d_slopes,
            scale,
            rows,
            num_heads,
            hd,
        )
        .expect("bridge_alibi_cross_attn");
        let mut got_attn = vec![0.0f32; rows * spine_dim];
        d_attn_out.download(&cuda, &mut got_attn).expect("dl attn");

        let mut want_attn = vec![0.0f32; rows * spine_dim];
        for i in 0..rows {
            for h in 0..num_heads {
                let mut scores = Vec::with_capacity(i + 1);
                for j in 0..=i {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot +=
                            q_h[(i * num_heads + h) * hd + d] * k_h[(j * num_heads + h) * hd + d];
                    }
                    scores.push(dot * scale + slopes[h] * ((i - j) as f32));
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sm: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, &ew) in exps.iter().enumerate() {
                        acc += (ew / sm) * v_h[(j * num_heads + h) * hd + d];
                    }
                    want_attn[(i * num_heads + h) * hd + d] = acc;
                }
            }
        }
        assert_close(&got_attn, &want_attn, 1e-5, "bridge_alibi_cross_attn");

        // 3. bridge_rms_writeback (including zero-row rms floor 1e-30).
        let wb_rows = 3usize;
        let wb_h = 128usize;
        let mut h_host = vec![0.0f32; wb_rows * wb_h];
        for (i, val) in h_host.iter_mut().enumerate().take(2 * wb_h) {
            *val = (((i * 13 + 7) % 41) as f32 - 20.0) * 0.05;
        }
        let u_host: Vec<f32> = (0..wb_rows * wb_h)
            .map(|i| (((i * 29 + 1) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let write_scale = 0.35f32;
        let rms_floor = 1e-30f32;
        let mut d_h = cuda.alloc_from(&h_host).expect("alloc h");
        let d_u = cuda.alloc_from(&u_host).expect("alloc u");
        bridge_rms_writeback(&cuda, &mut d_h, &d_u, write_scale, rms_floor, wb_rows, wb_h)
            .expect("bridge_rms_writeback");
        let mut got_wb = vec![0.0f32; wb_rows * wb_h];
        d_h.download(&cuda, &mut got_wb).expect("dl wb");
        let mut want_wb = h_host.clone();
        for r in 0..wb_rows {
            let mean_sq = h_host[r * wb_h..(r + 1) * wb_h]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                / (wb_h as f32);
            let rms = mean_sq.sqrt().max(rms_floor);
            for c in 0..wb_h {
                want_wb[r * wb_h + c] += rms * write_scale * u_host[r * wb_h + c];
            }
        }
        assert_close(&got_wb, &want_wb, 1e-5, "bridge_rms_writeback");
    }

    #[test]
    fn entry_and_slot_init_helpers_match_cpu() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _guard = mantle_testkit::gpu_lock();

        let rows = 3usize;
        let hidden = 192usize;
        let eps = 1e-6f32;

        // 1. rms_concat_pair_weighted_f32 (left BF16 weight, right F32 weight).
        let left: Vec<f32> = (0..rows * hidden)
            .map(|i| (((i * 23 + 3) % 71) as f32 - 35.0) * 0.04)
            .collect();
        let right: Vec<f32> = (0..rows * hidden)
            .map(|i| (((i * 31 + 5) % 83) as f32 - 41.0) * 0.04)
            .collect();
        let wl_host: Vec<f32> = (0..hidden)
            .map(|i| 0.5 + ((i % 19) as f32) * 0.05)
            .collect();
        let wr_host: Vec<f32> = (0..hidden)
            .map(|i| 1.2 - ((i % 23) as f32) * 0.03)
            .collect();

        let d_left = cuda.alloc_from(&left).expect("alloc left");
        let d_right = cuda.alloc_from(&right).expect("alloc right");
        let (d_wl, wl_bf16_f32) = upload_bf16_from_f32(&cuda, &wl_host);
        let d_wr = cuda.alloc_from(&wr_host).expect("alloc wr");
        let mut d_pair = cuda.alloc_f32(rows * 2 * hidden).expect("alloc pair");

        rms_concat_pair_weighted_f32(
            &cuda,
            &mut d_pair,
            &d_left,
            &d_right,
            &d_wl,
            &d_wr,
            eps,
            rows,
            hidden,
        )
        .expect("rms_concat_pair_weighted_f32");
        let mut got_pair = vec![0.0f32; rows * 2 * hidden];
        d_pair.download(&cuda, &mut got_pair).expect("dl pair");
        let mut want_pair = Vec::with_capacity(rows * 2 * hidden);
        for r in 0..rows {
            want_pair.extend(cpu_rmsnorm(
                &left[r * hidden..(r + 1) * hidden],
                &wl_bf16_f32,
                eps,
                false,
            ));
            want_pair.extend(cpu_rmsnorm(
                &right[r * hidden..(r + 1) * hidden],
                &wr_host,
                eps,
                false,
            ));
        }
        assert_close(&got_pair, &want_pair, 1e-5, "rms_concat_pair_weighted_f32");

        // 2. weighted_sum_taps6_f32 (overwrite + accumulate).
        let num_layers = 5usize;
        let fusion_w: Vec<f32> = (0..num_layers * 6)
            .map(|i| (((i * 17 + 2) % 29) as f32 - 14.0) * 0.2)
            .collect();
        let taps6: Vec<f32> = (0..6 * hidden)
            .map(|i| (((i * 13 + 7) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let init_out: Vec<f32> = (0..num_layers * hidden)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();

        let d_fw = cuda.alloc_from(&fusion_w).expect("alloc fw");
        let d_taps = cuda.alloc_from(&taps6).expect("alloc taps6");
        let mut d_ws_out = cuda.alloc_from(&init_out).expect("alloc ws_out");

        let mut want_taps = vec![0.0f32; num_layers * hidden];
        for l in 0..num_layers {
            let lw = &fusion_w[l * 6..(l + 1) * 6];
            let mx = lw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = lw.iter().map(|&v| (v - mx).exp()).collect();
            let sm: f32 = exps.iter().sum();
            for c in 0..hidden {
                let mut acc = 0.0f32;
                for (k, &ew) in exps.iter().enumerate() {
                    acc += (ew / sm) * taps6[k * hidden + c];
                }
                want_taps[l * hidden + c] = acc;
            }
        }

        weighted_sum_taps6_f32(
            &cuda,
            &mut d_ws_out,
            &d_fw,
            &d_taps,
            num_layers,
            hidden,
            true,
        )
        .expect("weighted_sum_taps6_f32 accumulate");
        let mut got_acc = vec![0.0f32; num_layers * hidden];
        d_ws_out.download(&cuda, &mut got_acc).expect("dl acc");
        let want_acc: Vec<f32> = init_out
            .iter()
            .zip(&want_taps)
            .map(|(&a, &b)| a + b)
            .collect();
        assert_close(&got_acc, &want_acc, 1e-5, "weighted_sum_taps6_f32 acc");

        weighted_sum_taps6_f32(
            &cuda,
            &mut d_ws_out,
            &d_fw,
            &d_taps,
            num_layers,
            hidden,
            false,
        )
        .expect("weighted_sum_taps6_f32 overwrite");
        let mut got_ov = vec![0.0f32; num_layers * hidden];
        d_ws_out.download(&cuda, &mut got_ov).expect("dl ov");
        assert_close(&got_ov, &want_taps, 1e-5, "weighted_sum_taps6_f32 ov");

        // 3. slot_init_assemble_f32 (normal raw_e and zero raw_e floor).
        let n_slots = 6usize;
        let slot_emb_host: Vec<f32> = (0..n_slots * hidden)
            .map(|i| (((i * 29 + 3) % 79) as f32 - 39.0) * 0.03)
            .collect();
        let silu_up_host: Vec<f32> = (0..n_slots * hidden)
            .map(|i| (((i * 37 + 11) % 89) as f32 - 44.0) * 0.025)
            .collect();
        let (d_slot_emb_bf16, slot_emb_bf16_f32) = upload_bf16_from_f32(&cuda, &slot_emb_host);
        let d_silu_up = cuda.alloc_from(&silu_up_host).expect("alloc silu_up");
        let mut d_slot_out = cuda.alloc_f32(n_slots * hidden).expect("alloc slot_out");

        for raw_e_host in [
            (0..hidden)
                .map(|i| (((i * 17 + 1) % 43) as f32 - 21.0) * 0.04)
                .collect::<Vec<f32>>(),
            vec![0.0f32; hidden],
        ] {
            let d_raw_e = cuda.alloc_from(&raw_e_host).expect("alloc raw_e");
            slot_init_assemble_f32(
                &cuda,
                &mut d_slot_out,
                &d_raw_e,
                &d_slot_emb_bf16,
                &d_silu_up,
                eps,
                n_slots,
                hidden,
            )
            .expect("slot_init_assemble_f32");
            let mut got_slot = vec![0.0f32; n_slots * hidden];
            d_slot_out.download(&cuda, &mut got_slot).expect("dl slot");
            let mean_sq = raw_e_host.iter().map(|&v| v * v).sum::<f32>() / (hidden as f32);
            let anc_rms = mean_sq.max(eps).sqrt();
            let want_slot: Vec<f32> = slot_emb_bf16_f32
                .iter()
                .zip(&silu_up_host)
                .map(|(&se, &su)| anc_rms * (se + su))
                .collect();
            assert_close(&got_slot, &want_slot, 1e-5, "slot_init_assemble_f32");
        }
    }
}
