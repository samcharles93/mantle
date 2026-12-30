//! Per-token MoE expert batching and activation.

use super::{mxfp4_matvec_rows, mxfp8_matvec_rows, nvfp4_matvec_rows};
use crate::forward::{
    ForwardError, activated, decodes_in_matvec, decodes_in_stacked_matvec, matvec,
    prepare_quant_vec, prepare_quant_vec_rht64, raw_decoded_weights, shape_error,
};

use mantle_kernels::gemm::layout::quant_layout;
use mantle_kernels::parallel;
use mantle_kernels::quant::{BLOCK, DecodedWeights, fill_nq4_planes, nq4_planes_bytes};
use mantle_ops::routing::select_routed_experts;

use crate::model::{Mat, NativeExpertMat};
use crate::profile::{self};
use crate::runtime::{MoEActivation, MoELayer, StackedRows, Weight};

#[derive(Default)]
pub(crate) struct MoeBatchScratch {
    gate_up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    down_q16: Vec<i16>,
    down_scales: Vec<f32>,
    planes: Vec<u8>,
}

thread_local! {
    #[allow(clippy::missing_const_for_thread_local)]
    pub(crate) static MOE_BATCH_SCRATCH: std::cell::RefCell<MoeBatchScratch> =
        std::cell::RefCell::new(MoeBatchScratch::default());
}

/// Runs the block's router selection over one row of logits, filling `indices`
/// and `weights`.
pub(crate) fn select_moe_experts(
    block: &MoELayer,
    logits: &mut [f32],
    indices: &mut [usize],
    weights: &mut [f32],
) -> Result<(), ForwardError> {
    select_routed_experts(
        logits,
        &block.expert_bias.values,
        block.top_k,
        block.route_scale,
        block.norm_eps,
        block.router_score,
        indices,
        weights,
    )
    .map_err(|message| shape_error("moe router", &message))
}

pub(crate) fn route_moe_token(
    block: &MoELayer,
    x: &[f32],
    logits: &mut [f32],
    indices: &mut [usize],
    weights: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    matvec(logits, &block.router, x, quant_q16, quant_scales)?;
    select_moe_experts(block, logits, indices, weights)
}

pub(crate) fn check_native_moe_shapes(
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    width: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let gu_rows = 2 * width;
    if gate_up.layout.rows != gu_rows || gate_up.layout.cols != hidden {
        return Err(shape_error(
            "moe gate/up",
            format!(
                "expected [{gu_rows}, {hidden}], got [{}, {}]",
                gate_up.layout.rows, gate_up.layout.cols
            ),
        ));
    }
    if down.layout.rows != hidden || down.layout.cols != width {
        return Err(shape_error(
            "moe down",
            format!(
                "expected [{hidden}, {width}], got [{}, {}]",
                down.layout.rows, down.layout.cols
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stacked_native_batch(
    out: &mut [f32],
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    rows: StackedRows,
    activation: MoEActivation,
) -> Result<(), ForwardError> {
    let k = active.len();
    if k == 0 {
        return Ok(());
    }
    let gu_rows = 2 * width;
    check_native_moe_shapes(gate_up, down, width, hidden)?;
    let gu_fmt = gate_up.layout.format;
    let dn_fmt = down.layout.format;
    let gu_packed = gate_up.layout.packed_cols();
    let gu_scales = gate_up.layout.scale_cols();
    let dn_packed = down.layout.packed_cols();
    let dn_scales = down.layout.scale_cols();

    let mut gu_slices: [(&[u8], &[u8], f32); mantle_ops::MAX_TOP_K] =
        [(&[], &[], 0.0); mantle_ops::MAX_TOP_K];
    let mut dn_slices: [(&[u8], &[u8], f32); mantle_ops::MAX_TOP_K] =
        [(&[], &[], 0.0); mantle_ops::MAX_TOP_K];
    for (slot, &(expert, _)) in active.iter().enumerate() {
        gu_slices[slot] = gate_up.expert_slices(expert).ok_or_else(|| {
            shape_error(
                "moe gate/up",
                format!("expert {expert} out of range ({})", gate_up.layout.experts),
            )
        })?;
        dn_slices[slot] = down.expert_slices(expert).ok_or_else(|| {
            shape_error(
                "moe down",
                format!("expert {expert} out of range ({})", down.layout.experts),
            )
        })?;
    }
    let gu_slices = &gu_slices[..k];
    let dn_slices = &dn_slices[..k];
    let total_macs = k
        .saturating_mul(gu_rows)
        .saturating_mul(hidden)
        .saturating_add(k.saturating_mul(hidden).saturating_mul(width));

    MOE_BATCH_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.gate_up.len() < k * gu_rows {
            buf.gate_up.resize(k * gu_rows, 0.0);
        }
        if buf.act.len() < k * width {
            buf.act.resize(k * width, 0.0);
        }
        if buf.expert_out.len() < k * hidden {
            buf.expert_out.resize(k * hidden, 0.0);
        }
        let MoeBatchScratch {
            gate_up: gu_buf,
            act: act_buf,
            expert_out: out_buf,
            ..
        } = &mut *buf;

        let gu_ptr = parallel::DisjointPtr(gu_buf.as_mut_ptr());
        let act_ptr = parallel::DisjointPtr(act_buf.as_mut_ptr());
        let out_ptr = parallel::DisjointPtr(out_buf.as_mut_ptr());

        {
            let _fused = profile::host_moe::scope(profile::host_moe::Phase::FusedDispatch);
            parallel::moe_fused_schedule(
                k,
                gu_rows,
                hidden,
                total_macs,
                |s, r0, len| {
                    let (codes, scales, factor) = gu_slices[s];
                    let c_sub = &codes[r0 * gu_packed..(r0 + len) * gu_packed];
                    let s_sub = &scales[r0 * gu_scales..(r0 + len) * gu_scales];
                    // SAFETY: `(s, r0..r0+len)` is uniquely claimed by this worker.
                    let dst = unsafe { gu_ptr.slice_mut(s * gu_rows + r0, len) };
                    match gu_fmt {
                        mcf::ExpertFormat::NvFp4 => {
                            nvfp4_matvec_rows(dst, c_sub, s_sub, factor, hidden, x);
                        }
                        mcf::ExpertFormat::MxFp8 => {
                            mxfp8_matvec_rows(dst, c_sub, s_sub, hidden, x);
                        }
                        mcf::ExpertFormat::MxFp4 => {
                            mxfp4_matvec_rows(dst, c_sub, s_sub, hidden, x);
                        }
                    }
                },
                |s| {
                    // SAFETY: all `gate_up` chunks for slot `s` completed before this call.
                    unsafe {
                        let gu_s = gu_ptr.slice_ref(s * gu_rows, gu_rows);
                        let act_s = act_ptr.slice_mut(s * width, width);
                        activate_single_slot(act_s, gu_s, width, rows, activation);
                    }
                },
                |s, r0, len| {
                    let (codes, scales, factor) = dn_slices[s];
                    let c_sub = &codes[r0 * dn_packed..(r0 + len) * dn_packed];
                    let s_sub = &scales[r0 * dn_scales..(r0 + len) * dn_scales];
                    // SAFETY: `finish_slot(s)` populated `act_s` before publish.
                    unsafe {
                        let act_s = act_ptr.slice_ref(s * width, width);
                        let dst = out_ptr.slice_mut(s * hidden + r0, len);
                        match dn_fmt {
                            mcf::ExpertFormat::NvFp4 => {
                                nvfp4_matvec_rows(dst, c_sub, s_sub, factor, width, act_s);
                            }
                            mcf::ExpertFormat::MxFp8 => {
                                mxfp8_matvec_rows(dst, c_sub, s_sub, width, act_s);
                            }
                            mcf::ExpertFormat::MxFp4 => {
                                mxfp4_matvec_rows(dst, c_sub, s_sub, width, act_s);
                            }
                        }
                    }
                },
            );
        }

        {
            let _red = profile::host_moe::scope(profile::host_moe::Phase::Reduce);
            accumulate_weighted_slots(out, &out_buf[..k * hidden], active, hidden);
        }
        Ok(())
    })
}

pub(crate) fn accumulate_weighted_slots(
    out: &mut [f32],
    expert_out: &[f32],
    active: &[(usize, f32)],
    hidden: usize,
) {
    for (slot, &(_, weight)) in active.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        let slot_out = &expert_out[slot * hidden..(slot + 1) * hidden];
        for (value, &ev) in out.iter_mut().zip(slot_out) {
            *value += weight * ev;
        }
    }
}

pub(crate) fn prepare_stacked_quant<'a>(
    mat: &'a Mat,
    rows_per_expert: usize,
    x_len: usize,
    active: &[(usize, f32)],
    name: &str,
) -> Result<(DecodedWeights<'a>, usize, usize), ForwardError> {
    let cols = mat.cols;
    for &(expert, _) in active {
        (expert + 1)
            .checked_mul(rows_per_expert)
            .filter(|&end| end <= mat.rows)
            .ok_or_else(|| shape_error(name, format!("expert {expert} is past the stack")))?;
    }
    if x_len < cols || !decodes_in_stacked_matvec(mat.dtype) {
        return Err(shape_error(
            name,
            format!("{} stack over {x_len} activations", mat.dtype),
        ));
    }
    let layout = quant_layout(mat.rows, cols, mat.dtype, mat.raw().len())
        .map_err(|message| shape_error(name, message))?;
    let bpr = layout.blocks_per_row;
    if bpr == 0 || bpr * BLOCK != cols {
        return Err(shape_error(
            name,
            format!("{bpr} blocks per row do not cover {cols} columns"),
        ));
    }
    let decoded = raw_decoded_weights(name, mat)?;
    Ok((decoded, bpr, cols))
}

/// Runs a token's routed experts in one fused dispatch when every active one is
/// a `Separate` expert whose three matrices decode in place (`nq4`, `tq`,
/// `k6`) with one shape and dtype, returning `false` (touching nothing)
/// otherwise.
///
/// Each expert on its own costs three pool dispatches and three activation
/// quantisations, and at 16 experts per token those wake-ups, not the weight
/// reads, set the host's decode time. A capture session needs every matvec
/// recorded on its own, so it keeps the per-expert loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_separate_quant_batch(
    out: &mut [f32],
    expert_list: &[crate::runtime::MoEExpert],
    indices: &[usize],
    weights: &[f32],
    x: &[f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    if crate::taps::is_active() {
        return Ok(false);
    }
    let mut active: [(usize, f32); mantle_ops::MAX_TOP_K] = [(0, 0.0); mantle_ops::MAX_TOP_K];
    let mut k = 0usize;
    for (&expert, &weight) in indices.iter().zip(weights) {
        if weight == 0.0 || expert >= expert_list.len() {
            continue;
        }
        if k == active.len() {
            return Ok(false);
        }
        active[k] = (expert, weight);
        k += 1;
    }
    if k < 2 {
        return Ok(false);
    }
    let active = &active[..k];
    let first = &expert_list[active[0].0];
    let (width, hidden) = (first.up.rows(), x.len());
    let dtype = first.up.mat().dtype;
    let raw = |w: &Weight, rows: usize, cols: usize| {
        matches!(w, Weight::QuantRaw { mat, .. } if mat.dtype == dtype)
            && decodes_in_matvec(dtype)
            && w.rows() == rows
            && w.cols() == cols
    };
    if out.len() != hidden
        || !active.iter().all(|&(e, _)| {
            let expert = &expert_list[e];
            raw(&expert.gate, width, hidden)
                && raw(&expert.up, width, hidden)
                && raw(&expert.down, hidden, width)
        })
    {
        return Ok(false);
    }
    let bpr = |w: &Weight| {
        quant_layout(w.rows(), w.cols(), dtype, w.mat().raw().len())
            .map(|layout| layout.blocks_per_row)
            .map_err(|message| shape_error(w.name(), message))
    };
    let (gu_bpr, dn_bpr) = (bpr(&first.gate)?, bpr(&first.down)?);
    if gu_bpr * BLOCK != hidden || dn_bpr * BLOCK != width {
        return Ok(false);
    }
    let mut slots = Vec::with_capacity(k);
    for &(e, _) in active {
        let expert = &expert_list[e];
        slots.push(parallel::FusedMoeSlotWeights {
            gate_up: raw_decoded_weights(expert.gate.name(), expert.gate.mat())?,
            up: Some(raw_decoded_weights(expert.up.name(), expert.up.mat())?),
            down: raw_decoded_weights(expert.down.name(), expert.down.mat())?,
        });
    }
    let geometry = FusedGeometry {
        gu_bpr,
        gu_cols: hidden,
        dn_bpr,
        dn_cols: width,
        width,
        hidden,
        rows: StackedRows::Halves,
    };
    moe_fused_quant_slots(
        out,
        &slots,
        active,
        x,
        &geometry,
        activation,
        quant_q16,
        quant_scales,
    )?;
    Ok(true)
}

/// Evaluates `active.len()` stacked quantized experts (`nq4-*`, `tq-*`, `k6`)
/// in a single pipelined parallel dispatch (`gate_up` -> per-expert activation
/// and `down` input quantisation -> `down`) followed by deterministic
/// slot-order accumulation into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stacked_quant_batch(
    out: &mut [f32],
    gate_up: &Mat,
    down: &Mat,
    active: &[(usize, f32)],
    x: &[f32],
    width: usize,
    hidden: usize,
    rows: StackedRows,
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let k = active.len();
    if k == 0 {
        return Ok(());
    }
    if k > mantle_ops::MAX_TOP_K {
        return Err(shape_error(
            "moe block",
            format!("active expert count {k} exceeds {}", mantle_ops::MAX_TOP_K),
        ));
    }
    let prep_timer = profile::host_moe::scope(profile::host_moe::Phase::GateUpPrep);
    let gu_rows = 2 * width;
    let (gu_decoded, gu_bpr, gu_cols) =
        prepare_stacked_quant(gate_up, gu_rows, x.len(), active, "moe gate/up")?;
    let (dn_decoded, dn_bpr, dn_cols) =
        prepare_stacked_quant(down, hidden, width, active, "moe down")?;
    let mut slots = [parallel::FusedMoeSlotWeights {
        gate_up: gu_decoded,
        up: None,
        down: dn_decoded,
    }; mantle_ops::MAX_TOP_K];
    for (slot, &(expert, _)) in active.iter().enumerate() {
        slots[slot] = parallel::FusedMoeSlotWeights {
            gate_up: gu_decoded.slice_rows(expert * gu_rows, gu_bpr),
            up: None,
            down: dn_decoded.slice_rows(expert * hidden, dn_bpr),
        };
    }
    drop(prep_timer);
    let geometry = FusedGeometry {
        gu_bpr,
        gu_cols,
        dn_bpr,
        dn_cols,
        width,
        hidden,
        rows,
    };
    moe_fused_quant_slots(
        out,
        &slots[..k],
        active,
        x,
        &geometry,
        activation,
        quant_q16,
        quant_scales,
    )
}

/// Shapes shared by every slot of one fused routed-expert dispatch.
pub(crate) struct FusedGeometry {
    gu_bpr: usize,
    gu_cols: usize,
    dn_bpr: usize,
    dn_cols: usize,
    width: usize,
    hidden: usize,
    rows: StackedRows,
}

/// Runs prepared expert slots through [`parallel::moe_fused_decoded_batch`]
/// and accumulates them into `out` in slot order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_fused_quant_slots(
    out: &mut [f32],
    slots: &[parallel::FusedMoeSlotWeights<'_>],
    active: &[(usize, f32)],
    x: &[f32],
    geometry: &FusedGeometry,
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let FusedGeometry {
        gu_bpr,
        gu_cols,
        dn_bpr,
        dn_cols,
        width,
        hidden,
        rows,
    } = *geometry;
    let k = slots.len();
    let gu_rows = 2 * width;
    let gu_qx = if slots[0].gate_up.wants_rht64() {
        prepare_quant_vec_rht64("moe gate/up", gu_cols, gu_bpr, x, quant_q16, quant_scales)?
    } else {
        prepare_quant_vec("moe gate/up", gu_cols, gu_bpr, x, quant_q16, quant_scales)?
    };
    let dn_n16 = dn_bpr * BLOCK;
    let gu_plane_bytes = if slots[0].gate_up.wants_planes() {
        nq4_planes_bytes(gu_bpr)
    } else {
        0
    };
    let dn_plane_bytes = if slots[0].down.wants_planes() {
        nq4_planes_bytes(dn_bpr)
    } else {
        0
    };
    // `gu_planes` and per-expert `dn_planes` overlap in time inside the fused
    // dispatch, so each gets its own disjoint region in `planes_buf`.
    let need_planes = gu_plane_bytes + k * dn_plane_bytes;

    MOE_BATCH_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.gate_up.len() < k * gu_rows {
            buf.gate_up.resize(k * gu_rows, 0.0);
        }
        if buf.act.len() < k * width {
            buf.act.resize(k * width, 0.0);
        }
        if buf.expert_out.len() < k * hidden {
            buf.expert_out.resize(k * hidden, 0.0);
        }
        if buf.down_q16.len() < k * dn_n16 {
            buf.down_q16.resize(k * dn_n16, 0);
        }
        if buf.down_scales.len() < k * dn_bpr {
            buf.down_scales.resize(k * dn_bpr, 0.0);
        }
        if buf.planes.len() < need_planes {
            buf.planes.resize(need_planes, 0);
        }
        let MoeBatchScratch {
            gate_up: gu_buf,
            act: act_buf,
            expert_out: out_buf,
            down_q16,
            down_scales,
            planes: planes_buf,
            ..
        } = &mut *buf;

        let (gu_planes_buf, dn_planes_buf) = planes_buf[..need_planes].split_at_mut(gu_plane_bytes);
        let gu_planes = if gu_plane_bytes > 0 {
            fill_nq4_planes(gu_planes_buf, &gu_qx, gu_bpr)
        } else {
            None
        };
        let spec = parallel::FusedMoeSpec {
            gu_rows,
            gu_bpr,
            gu_cols,
            gu_qx,
            gu_planes,
            width,
            dn_rows: hidden,
            dn_bpr,
            dn_cols,
            dn_plane_bytes,
        };
        {
            let _fused = profile::host_moe::scope(profile::host_moe::Phase::FusedDispatch);
            parallel::moe_fused_decoded_batch(
                &spec,
                slots,
                parallel::FusedMoeBuffers {
                    gate_up: &mut gu_buf[..k * gu_rows],
                    act: &mut act_buf[..k * width],
                    down_q16: &mut down_q16[..k * dn_n16],
                    down_scales: &mut down_scales[..k * dn_bpr],
                    dn_planes: dn_planes_buf,
                    expert_out: &mut out_buf[..k * hidden],
                },
                |act_s, gu_s| activate_single_slot(act_s, gu_s, width, rows, activation),
            );
        }

        {
            let _red = profile::host_moe::scope(profile::host_moe::Phase::Reduce);
            accumulate_weighted_slots(out, &out_buf[..k * hidden], active, hidden);
        }
        Ok(())
    })
}

/// Applies the routed activation to one slot's `act.len()` units, reading each
/// unit's gate and up from `gate_up` ordered by `rows`.
#[inline]
pub(crate) fn activate_gate_up_units(
    act: &mut [f32],
    gate_up: &[f32],
    width: usize,
    rows: StackedRows,
    activation: MoEActivation,
) {
    for (unit, value) in act.iter_mut().enumerate() {
        let (gate, up) = rows.gate_up_index(unit, width);
        *value = activated(gate_up[gate], gate_up[up], activation);
    }
}

#[inline]
pub(crate) fn activate_single_slot(
    act: &mut [f32],
    gu: &[f32],
    width: usize,
    rows: StackedRows,
    activation: MoEActivation,
) {
    activate_gate_up_units(act, gu, width, rows, activation);
}
