//! Chunked and grouped MoE sequence evaluation.

use super::{
    MoeScratch, check_native_moe_shapes, moe_block, moe_scratch_widths, native_expert_matmat_rows,
};
use crate::forward::{ForwardError, activated, quant_blocks_of, shape_error};

use mantle_kernels::gemm::quant::{
    Nq4ActBatch, QuantMat, can_batch_quant, can_nq4_prequant, matmat_nq4_prequant,
    matmat_quant_rows_serial,
};
use mantle_kernels::parallel;
use mantle_ops::routing::select_routed_experts;
use mcf::DType;
use rayon::prelude::*;

use crate::model::{Mat, NativeExpertMat};
use crate::runtime::{MoEActivation, MoEExperts, MoELayer, MoEShared, StackedMat, StackedRows};

/// The quantised-activation scratch the block's dense weights need, as
/// `(q16 length, scale count)`.
pub(crate) fn moe_quant_scratch(block: &MoELayer) -> Result<(usize, usize), ForwardError> {
    let mut blocks = quant_blocks_of(&block.router)?;
    if let Some(shared) = &block.shared {
        for weight in [&shared.up, &shared.gate, &shared.down]
            .into_iter()
            .chain(shared.output_gate.as_ref())
        {
            blocks = blocks.max(quant_blocks_of(weight)?);
        }
    }
    match &block.experts {
        MoEExperts::Stacked(stacked) => {
            for mat in [&stacked.gate_up, &stacked.down] {
                if let StackedMat::Quant(quant) = mat {
                    blocks = blocks.max(quant.cols.div_ceil(32));
                }
            }
        }
        MoEExperts::Separate(experts) => {
            for expert in experts {
                for weight in [&expert.up, &expert.gate, &expert.down] {
                    blocks = blocks.max(quant_blocks_of(weight)?);
                }
            }
        }
    }
    Ok((blocks * 32, blocks))
}

/// Runs a routed block over `seq` rows of `xs`, which is `seq * hidden`
/// row-major.
///
/// Router and selection stay per token, while routed experts execute once per
/// distinct active expert across all tokens in the chunk (per-expert parallel
/// over `MoEExperts::Separate`, stacked `BF16`/`F16`/`F32`, stacked quantized
/// `nq*`/`q*`, and stacked native `NVFP4`/`MXFP8`). When an activation capture
/// session is open (`taps::is_active()`), or for mixed/non-batchable stacked
/// expert layouts, falls back to the per-token [`moe_block`] loop so off-route
/// rows are preserved verbatim.
pub fn moe_block_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
) -> Result<(), ForwardError> {
    if hidden == 0 || xs.is_empty() || !xs.len().is_multiple_of(hidden) || out.len() != xs.len() {
        return Err(shape_error(
            "moe block sequence",
            "input and output must be whole hidden rows",
        ));
    }
    let seq = xs.len() / hidden;
    let experts = block.experts.len();
    let top_k = block.top_k;
    let limit = top_k.min(experts);
    let (quant_q16_len, quant_scales_len) = moe_quant_scratch(block)?;
    let mut quant_q16 = vec![0i16; quant_q16_len];
    let mut quant_scales = vec![0.0f32; quant_scales_len];

    let grouped = moe_grouped_kind(block);

    let Some(grouped) = grouped else {
        let (intermediate, gate_up_len) = moe_scratch_widths(block);
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; limit.max(1)];
        let mut weights = vec![0.0f32; limit.max(1)];
        let mut expert_out = vec![0.0f32; hidden];
        let mut gate_up_buf = vec![0.0f32; gate_up_len.max(1)];
        let mut act = vec![0.0f32; intermediate.max(1)];
        let mut up = vec![0.0f32; intermediate.max(1)];
        let mut gate = vec![0.0f32; intermediate.max(1)];
        let mut row_out = vec![0.0f32; hidden];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut row_out,
            gate_up: &mut gate_up_buf,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        for position in 0..seq {
            let range = position * hidden..(position + 1) * hidden;
            moe_block(
                block,
                hidden,
                &xs[range.clone()],
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )?;
            out[range].copy_from_slice(&scratch.out[..hidden]);
        }
        return Ok(());
    };

    let selections = prepare_moe_seq(block, hidden, xs, out, &mut quant_q16, &mut quant_scales)?;
    run_moe_grouped(grouped, block, out, xs, hidden, &selections)
}

pub(crate) fn prepare_moe_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<Vec<(usize, usize, f32)>, ForwardError> {
    if let Some(shared) = &block.shared {
        run_moe_shared_seq(
            shared,
            hidden,
            xs,
            out,
            block.activation,
            quant_q16,
            quant_scales,
        )?;
    } else {
        out.fill(0.0);
    }
    route_moe_seq(
        block,
        hidden,
        xs,
        block.top_k.min(block.experts.len()),
        quant_q16,
        quant_scales,
    )
}

/// Runs stacked calibration with backend projections over expert-grouped rows.
/// Each projection receives (expert, token, route weight) and contiguous input/output slabs.
pub fn capture_stacked_moe(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    gate_up: impl FnOnce(&[(usize, usize, f32)], &[f32], &mut [f32]) -> Result<(), String>,
    down: impl FnOnce(&[(usize, usize, f32)], &[f32], &mut [f32]) -> Result<(), String>,
) -> Result<(), ForwardError> {
    use crate::taps;
    let MoEExperts::Stacked(stack) = &block.experts else {
        return Err(shape_error("capture", "expected stacked experts"));
    };
    let width = stack.intermediate;
    if hidden == 0
        || width == 0
        || xs.is_empty()
        || !xs.len().is_multiple_of(hidden)
        || out.len() != xs.len()
    {
        return Err(shape_error(
            "capture",
            "invalid stacked projection dimensions",
        ));
    }
    let (q, s) = moe_quant_scratch(block)?;
    let mut slots = prepare_moe_seq(block, hidden, xs, out, &mut vec![0; q], &mut vec![0.0; s])?;
    let routed = slots.len();
    // Only experts missed by the whole batch need off-route inputs. Their
    // outputs never enter the down projection or the residual.
    for expert in 0..stack.experts {
        if slots[..routed]
            .binary_search_by_key(&expert, |s| s.0)
            .is_ok()
        {
            continue;
        }
        let need = taps::stacked_off_route_remaining(&stack.gate_up_name, expert)
            .max(taps::stacked_off_route_remaining(&stack.down_name, expert));
        slots.extend((0..need.min(xs.len() / hidden)).map(|pos| (expert, pos, 0.0)));
    }
    if slots.is_empty() {
        return Ok(());
    }
    let slab_len = |cols: usize| {
        slots
            .len()
            .checked_mul(cols)
            .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| shape_error("capture", "expert slab size overflow"))
    };
    let mut inputs = Vec::with_capacity(slab_len(hidden)?);
    gather_expert_rows(&mut inputs, xs, &slots, hidden);
    let mut gu = vec![0.0; slab_len(width.saturating_mul(2))?];
    gate_up(&slots, &inputs, &mut gu).map_err(|e| shape_error(&stack.gate_up_name, e))?;
    let mut act = vec![0.0; slots.len() * width];
    activate_stacked_gate_up(
        &mut act,
        &gu,
        stack.rows,
        width,
        slots.len(),
        block.activation,
    );
    for (i, &(expert, _, _)) in slots.iter().enumerate() {
        let _tier = (i >= routed).then(taps::OffRoute::begin);
        taps::record_stacked(
            &stack.gate_up_name,
            expert,
            &inputs[i * hidden..(i + 1) * hidden],
        );
        taps::record_stacked(&stack.down_name, expert, &act[i * width..(i + 1) * width]);
    }
    if routed > 0 {
        inputs.truncate(routed * hidden);
        down(&slots[..routed], &act[..routed * width], &mut inputs)
            .map_err(|e| shape_error(&stack.down_name, e))?;
        accumulate_expert_slab(out, &slots[..routed], &inputs, hidden);
    }
    Ok(())
}

/// Adds the routed experts' contributions for `selections` to `out`, which
/// holds `xs.len() / hidden` rows, without routing: each selection is
/// `(expert, row, weight)`, sorted by expert and then row. The shared expert
/// is not run.
///
/// This is the half of [`moe_block_seq`] after the router, for a caller that
/// routed elsewhere and evaluates only some experts here. Returns `Ok(false)`,
/// leaving `out` untouched, when the layer's expert layout has no grouped
/// kernel; such a caller must evaluate those experts another way.
pub fn moe_routed_rows(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    selections: &[(usize, usize, f32)],
) -> Result<bool, ForwardError> {
    if hidden == 0 || !xs.len().is_multiple_of(hidden) || out.len() != xs.len() {
        return Err(shape_error(
            "moe routed rows",
            "input and output must be whole hidden rows",
        ));
    }
    let rows = xs.len() / hidden;
    let experts = block.experts.len();
    if let Some(&(expert, row, _)) = selections
        .iter()
        .find(|&&(expert, row, _)| expert >= experts || row >= rows)
    {
        return Err(shape_error(
            "moe routed rows",
            format!(
                "selection (expert {expert}, row {row}) outside {experts} experts and {rows} rows"
            ),
        ));
    }
    if !selections.is_sorted_by_key(|&(expert, row, _)| (expert, row)) {
        return Err(shape_error(
            "moe routed rows",
            "selections must be sorted by expert, then row",
        ));
    }
    let Some(grouped) = moe_grouped_kind(block) else {
        return Ok(false);
    };
    run_moe_grouped(grouped, block, out, xs, hidden, selections)?;
    Ok(true)
}

/// Whether [`moe_routed_rows`] can evaluate `block`'s experts right now: the
/// layout has a grouped kernel and no activation capture is open.
pub fn moe_routed_rows_supported(block: &MoELayer) -> bool {
    moe_grouped_kind(block).is_some()
}

pub(crate) enum GroupedKind<'a> {
    Separate(&'a [crate::runtime::MoEExpert]),
    DenseStacked(&'a crate::runtime::StackedExperts, &'a Mat, &'a Mat),
    QuantStacked(&'a crate::runtime::StackedExperts, &'a Mat, &'a Mat),
    NativeStacked(
        &'a crate::runtime::StackedExperts,
        &'a NativeExpertMat,
        &'a NativeExpertMat,
    ),
}

/// The grouped kernel family for `block`'s experts, or `None` when an
/// activation capture is open or the stacked layout mixes dtypes the batched
/// kernels cannot take, in which case the per-token path must run.
pub(crate) fn moe_grouped_kind(block: &MoELayer) -> Option<GroupedKind<'_>> {
    if crate::taps::is_active() {
        None
    } else {
        match &block.experts {
            MoEExperts::Separate(expert_list) => Some(GroupedKind::Separate(expert_list)),
            MoEExperts::Stacked(stacked) => match (&stacked.gate_up, &stacked.down) {
                (StackedMat::Native(gate_up), StackedMat::Native(down)) => {
                    Some(GroupedKind::NativeStacked(stacked.as_ref(), gate_up, down))
                }
                (StackedMat::Dense(gate_up), StackedMat::Dense(down))
                    if matches!(gate_up.dtype, DType::F32 | DType::F16 | DType::BF16)
                        && matches!(down.dtype, DType::F32 | DType::F16 | DType::BF16) =>
                {
                    Some(GroupedKind::DenseStacked(stacked.as_ref(), gate_up, down))
                }
                (StackedMat::Quant(gate_up), StackedMat::Quant(down))
                    if can_batch_quant(&mat_quant_mat(gate_up))
                        && can_batch_quant(&mat_quant_mat(down)) =>
                {
                    Some(GroupedKind::QuantStacked(stacked.as_ref(), gate_up, down))
                }
                _ => None,
            },
        }
    }
}

pub(crate) fn run_moe_grouped(
    grouped: GroupedKind<'_>,
    block: &MoELayer,
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let experts = block.experts.len();
    match grouped {
        GroupedKind::Separate(expert_list) => {
            run_moe_separate_grouped(out, xs, hidden, expert_list, block.activation, selections)
        }
        GroupedKind::DenseStacked(stacked, gate_up, down) => run_moe_dense_stacked_grouped(
            out,
            xs,
            hidden,
            experts,
            stacked,
            gate_up,
            down,
            block.activation,
            selections,
        ),
        GroupedKind::QuantStacked(stacked, gate_up_mat, down_mat) => run_moe_quant_grouped(
            out,
            xs,
            hidden,
            experts,
            stacked,
            gate_up_mat,
            down_mat,
            mat_quant_mat(gate_up_mat),
            mat_quant_mat(down_mat),
            block.activation,
            selections,
        ),
        GroupedKind::NativeStacked(stacked, gate_up, down) => run_moe_native_grouped(
            out,
            xs,
            hidden,
            stacked,
            gate_up,
            down,
            selections,
            block.activation,
        ),
    }
}

pub(crate) fn mat_quant_mat(mat: &Mat) -> QuantMat<'_> {
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: None,
    }
}

pub(crate) fn run_moe_shared_seq(
    shared: &MoEShared,
    hidden: usize,
    xs: &[f32],
    out: &mut [f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let seq = xs.len() / hidden;
    let sw = shared.intermediate;
    let mut up = vec![0.0f32; seq * sw];
    let mut gate = vec![0.0f32; seq * sw];
    let mut act = vec![0.0f32; seq * sw];
    crate::prefill::project_batch(&mut up, &shared.up, xs, seq, quant_q16, quant_scales)?;
    crate::prefill::project_batch(&mut gate, &shared.gate, xs, seq, quant_q16, quant_scales)?;
    for ((dst, &g), &u) in act.iter_mut().zip(&gate).zip(&up) {
        *dst = activated(g, u, activation);
    }
    crate::prefill::project_batch(out, &shared.down, &act, seq, quant_q16, quant_scales)?;
    if let Some(output_gate) = &shared.output_gate {
        let mut gate_logits = vec![0.0f32; seq * output_gate.rows()];
        crate::prefill::project_batch(
            &mut gate_logits,
            output_gate,
            xs,
            seq,
            quant_q16,
            quant_scales,
        )?;
        let rows = output_gate.rows();
        if rows == 0 {
            return Err(shape_error(output_gate.name(), "empty shared expert gate"));
        }
        for (pos, chunk) in out.chunks_exact_mut(hidden).enumerate() {
            let scale = mantle_ops::exact_sigmoid(gate_logits[pos * rows]);
            for value in chunk {
                *value *= scale;
            }
        }
    }
    Ok(())
}

pub(crate) fn route_moe_seq(
    block: &MoELayer,
    hidden: usize,
    xs: &[f32],
    limit: usize,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<Vec<(usize, usize, f32)>, ForwardError> {
    let seq = xs.len() / hidden;
    let experts = block.experts.len();
    let mut all_logits = vec![0.0f32; seq * experts];
    crate::prefill::project_batch(
        &mut all_logits,
        &block.router,
        xs,
        seq,
        quant_q16,
        quant_scales,
    )?;
    let mut indices = vec![0usize; limit.max(1)];
    let mut weights = vec![0.0f32; limit.max(1)];
    let mut selections: Vec<(usize, usize, f32)> = Vec::with_capacity(seq * limit);
    for (position, row_logits) in all_logits.chunks_exact_mut(experts).enumerate() {
        select_routed_experts(
            row_logits,
            &block.expert_bias.values,
            block.top_k,
            block.route_scale,
            block.norm_eps,
            block.router_score,
            &mut indices[..limit],
            &mut weights[..limit],
        )
        .map_err(|message| shape_error("moe router", &message))?;
        for slot in 0..limit {
            let (expert, weight) = (indices[slot], weights[slot]);
            if weight != 0.0 && expert < experts {
                selections.push((expert, position, weight));
            }
        }
    }
    // Visiting order, so the output does not depend on the router's tie order.
    selections.sort_unstable_by_key(|&(expert, position, _)| (expert, position));
    Ok(selections)
}

pub(crate) fn check_stacked_mat_shapes(
    gate_up: &Mat,
    down: &Mat,
    experts: usize,
    width: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let gu_rows = 2 * width;
    if gate_up.cols != hidden || gate_up.rows < experts * gu_rows {
        return Err(shape_error(
            "moe gate/up",
            format!(
                "expected at least [{}, {hidden}], got [{}, {}]",
                experts * gu_rows,
                gate_up.rows,
                gate_up.cols
            ),
        ));
    }
    if down.cols != width || down.rows < experts * hidden {
        return Err(shape_error(
            "moe down",
            format!(
                "expected at least [{}, {width}], got [{}, {}]",
                experts * hidden,
                down.rows,
                down.cols
            ),
        ));
    }
    Ok(())
}

pub(crate) fn gather_expert_rows(
    dst: &mut Vec<f32>,
    xs: &[f32],
    group: &[(usize, usize, f32)],
    hidden: usize,
) {
    let need = group.len() * hidden;
    if dst.len() < need {
        dst.resize(need, 0.0);
    }
    for (slot, &(_, position, _)) in group.iter().enumerate() {
        dst[slot * hidden..(slot + 1) * hidden]
            .copy_from_slice(&xs[position * hidden..(position + 1) * hidden]);
    }
}

pub(crate) fn activate_stacked_gate_up(
    act: &mut [f32],
    gate_up: &[f32],
    rows_order: StackedRows,
    width: usize,
    slots: usize,
    activation: MoEActivation,
) {
    let gu_rows = 2 * width;
    for slot in 0..slots {
        let gu_row = &gate_up[slot * gu_rows..(slot + 1) * gu_rows];
        let act_row = &mut act[slot * width..(slot + 1) * width];
        for (unit, value) in act_row.iter_mut().enumerate() {
            let (g, u) = rows_order.gate_up_index(unit, width);
            *value = activated(gu_row[g], gu_row[u], activation);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_quant_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    experts: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up_mat: &Mat,
    down_mat: &Mat,
    gu_qm: QuantMat<'_>,
    dn_qm: QuantMat<'_>,
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_stacked_mat_shapes(gate_up_mat, down_mat, experts, width, hidden)?;

    if selections.is_empty() {
        return Ok(());
    }
    struct QuantGroupScratch {
        x: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
        gu_act: Nq4ActBatch,
        dn_act: Nq4ActBatch,
    }
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local)]
        static DOWN_SLAB: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        static XS_ACT_BATCH: std::cell::RefCell<Nq4ActBatch> =
            const { std::cell::RefCell::new(Nq4ActBatch::new()) };
        #[allow(clippy::missing_const_for_thread_local)]
        static QUANT_GROUP_SCRATCH: std::cell::RefCell<QuantGroupScratch> =
            const { std::cell::RefCell::new(QuantGroupScratch {
                x: Vec::new(),
                gate_up: Vec::new(),
                act: Vec::new(),
                gu_act: Nq4ActBatch::new(),
                dn_act: Nq4ActBatch::new(),
            }) };
    }
    let seq = xs.len() / hidden;
    let gu_prequant = can_nq4_prequant(&gu_qm);
    let dn_prequant = can_nq4_prequant(&dn_qm);
    let need_slab = selections.len() * hidden;
    DOWN_SLAB.with(|slab_cell| {
        let mut down_slab_vec = slab_cell.borrow_mut();
        if down_slab_vec.len() < need_slab {
            down_slab_vec.resize(need_slab, 0.0);
        }
        let down_slab = &mut down_slab_vec[..need_slab];
        let mut work = partition_expert_work(selections, down_slab, hidden);
        // Sort ascending so `pop()` hands the largest-batch experts to fast cores first (LPT).
        work.sort_unstable_by_key(|&(_, group, _)| group.len());
        let total_experts = work.len();

        parallel::init();
        let workers = rayon::current_num_threads().max(1).min(total_experts);
        let queue = std::sync::Mutex::new(work);
        XS_ACT_BATCH.with(|xs_cell| {
            let mut xs_batch = xs_cell.borrow_mut();
            if gu_prequant {
                xs_batch.quantize_rows(xs, seq, hidden, seq >= 4);
            }
            let xs_ref = &*xs_batch;
            (0..workers).into_par_iter().for_each(|_| {
                QUANT_GROUP_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let buf = &mut *guard;
                    loop {
                        let item = queue.lock().expect("expert queue poisoned").pop();
                        let Some((expert, group, dst)) = item else {
                            break;
                        };
                        let rows = group.len();
                        if buf.gate_up.len() < rows * gu_rows {
                            buf.gate_up.resize(rows * gu_rows, 0.0);
                        }
                        if buf.act.len() < rows * width {
                            buf.act.resize(rows * width, 0.0);
                        }
                        if gu_prequant {
                            buf.gu_act.gather_from_selections(xs_ref, group);
                            let ok = matmat_nq4_prequant(
                                &mut buf.gate_up[..rows * gu_rows],
                                &gu_qm,
                                expert * gu_rows,
                                gu_rows,
                                &buf.gu_act,
                            );
                            debug_assert!(ok);
                        } else {
                            gather_expert_rows(&mut buf.x, xs, group, hidden);
                            matmat_quant_rows_serial(
                                &mut buf.gate_up[..rows * gu_rows],
                                &gu_qm,
                                expert * gu_rows,
                                gu_rows,
                                &buf.x[..rows * hidden],
                                rows,
                            );
                        }
                        activate_stacked_gate_up(
                            &mut buf.act[..rows * width],
                            &buf.gate_up[..rows * gu_rows],
                            stacked.rows,
                            width,
                            rows,
                            activation,
                        );
                        if dn_prequant {
                            buf.dn_act
                                .quantize_rows(&buf.act[..rows * width], rows, width, false);
                            let ok = matmat_nq4_prequant(
                                dst,
                                &dn_qm,
                                expert * hidden,
                                hidden,
                                &buf.dn_act,
                            );
                            debug_assert!(ok);
                        } else {
                            matmat_quant_rows_serial(
                                dst,
                                &dn_qm,
                                expert * hidden,
                                hidden,
                                &buf.act[..rows * width],
                                rows,
                            );
                        }
                    }
                });
            });
        });

        accumulate_expert_slab(out, selections, down_slab, hidden);
    });
    Ok(())
}

pub(crate) fn accumulate_expert_slab(
    out: &mut [f32],
    selections: &[(usize, usize, f32)],
    down_slab: &[f32],
    hidden: usize,
) {
    for (&(_, position, weight), src) in selections.iter().zip(down_slab.chunks_exact(hidden)) {
        let base = position * hidden;
        for (dst, &val) in out[base..base + hidden].iter_mut().zip(src) {
            *dst += weight * val;
        }
    }
}

pub(crate) type ExpertWorkGroup<'a> = (usize, &'a [(usize, usize, f32)], &'a mut [f32]);

pub(crate) fn partition_expert_work<'a>(
    selections: &'a [(usize, usize, f32)],
    down_slab: &'a mut [f32],
    hidden: usize,
) -> Vec<ExpertWorkGroup<'a>> {
    let mut work = Vec::new();
    let mut rem = down_slab;
    let mut start = 0usize;
    while start < selections.len() {
        let expert = selections[start].0;
        let mut end = start + 1;
        while end < selections.len() && selections[end].0 == expert {
            end += 1;
        }
        let (head, tail) = rem.split_at_mut((end - start) * hidden);
        work.push((expert, &selections[start..end], head));
        rem = tail;
        start = end;
    }
    work
}

pub(crate) fn run_moe_separate_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    expert_list: &[crate::runtime::MoEExpert],
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    if selections.is_empty() {
        return Ok(());
    }
    let mut quant_blocks = hidden.div_ceil(32).max(1);
    for expert in expert_list {
        for weight in [&expert.up, &expert.gate, &expert.down] {
            quant_blocks = quant_blocks.max(quant_blocks_of(weight)?);
        }
    }
    struct SeparateScratch {
        x: Vec<f32>,
        up: Vec<f32>,
        gate: Vec<f32>,
        act: Vec<f32>,
        quant_q16: Vec<i16>,
        quant_scales: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || SeparateScratch {
            x: Vec::new(),
            up: Vec::new(),
            gate: Vec::new(),
            act: Vec::new(),
            quant_q16: vec![0i16; quant_blocks * 32],
            quant_scales: vec![0.0f32; quant_blocks],
        },
        |buf, (expert_id, group, dst)| {
            let expert = expert_list.get(expert_id).ok_or_else(|| {
                shape_error(
                    "moe expert",
                    format!("expert {expert_id} out of range ({})", expert_list.len()),
                )
            })?;
            let width = expert.up.rows();
            if expert.up.cols() != hidden
                || expert.gate.rows() != width
                || expert.gate.cols() != hidden
                || expert.down.rows() != hidden
                || expert.down.cols() != width
            {
                return Err(shape_error(
                    expert.up.name(),
                    format!(
                        "expert {expert_id} shape mismatch against hidden={hidden} width={width}"
                    ),
                ));
            }
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.up.len() < rows * width {
                buf.up.resize(rows * width, 0.0);
            }
            if buf.gate.len() < rows * width {
                buf.gate.resize(rows * width, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            crate::prefill::project_weight_rows_serial(
                &mut buf.up[..rows * width],
                &expert.up,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )?;
            crate::prefill::project_weight_rows_serial(
                &mut buf.gate[..rows * width],
                &expert.gate,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )?;
            for ((dst_a, &g), &u) in buf.act[..rows * width]
                .iter_mut()
                .zip(&buf.gate[..rows * width])
                .zip(&buf.up[..rows * width])
            {
                *dst_a = activated(g, u, activation);
            }
            crate::prefill::project_weight_rows_serial(
                dst,
                &expert.down,
                &buf.act[..rows * width],
                rows,
                &mut buf.quant_q16,
                &mut buf.quant_scales,
            )
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_dense_stacked_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    experts: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up: &Mat,
    down: &Mat,
    activation: MoEActivation,
    selections: &[(usize, usize, f32)],
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_stacked_mat_shapes(gate_up, down, experts, width, hidden)?;
    if selections.is_empty() {
        return Ok(());
    }
    struct DenseGroupScratch {
        x: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || DenseGroupScratch {
            x: Vec::new(),
            gate_up: Vec::new(),
            act: Vec::new(),
        },
        |buf, (expert, group, dst)| {
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.gate_up.len() < rows * gu_rows {
                buf.gate_up.resize(rows * gu_rows, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            crate::prefill::project_dense_mat_rows_serial(
                "moe gate/up",
                &mut buf.gate_up[..rows * gu_rows],
                gate_up,
                expert * gu_rows,
                gu_rows,
                &buf.x[..rows * hidden],
                rows,
            )?;
            activate_stacked_gate_up(
                &mut buf.act[..rows * width],
                &buf.gate_up[..rows * gu_rows],
                stacked.rows,
                width,
                rows,
                activation,
            );
            crate::prefill::project_dense_mat_rows_serial(
                "moe down",
                dst,
                down,
                expert * hidden,
                hidden,
                &buf.act[..rows * width],
                rows,
            )
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_native_grouped(
    out: &mut [f32],
    xs: &[f32],
    hidden: usize,
    stacked: &crate::runtime::StackedExperts,
    gate_up: &NativeExpertMat,
    down: &NativeExpertMat,
    selections: &[(usize, usize, f32)],
    activation: MoEActivation,
) -> Result<(), ForwardError> {
    let width = stacked.intermediate;
    let gu_rows = 2 * width;
    check_native_moe_shapes(gate_up, down, width, hidden)?;
    if selections.is_empty() {
        return Ok(());
    }
    struct NativeGroupScratch {
        x: Vec<f32>,
        x_even: Vec<f32>,
        x_odd: Vec<f32>,
        gate_up: Vec<f32>,
        act: Vec<f32>,
        decoded: Vec<f32>,
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    let work = partition_expert_work(selections, &mut down_slab, hidden);

    parallel::init();
    work.into_par_iter().try_for_each_init(
        || NativeGroupScratch {
            x: Vec::new(),
            x_even: Vec::new(),
            x_odd: Vec::new(),
            gate_up: Vec::new(),
            act: Vec::new(),
            decoded: vec![0.0f32; hidden.max(width)],
        },
        |buf, (expert, group, dst)| {
            let (gu_codes, gu_scales, gu_factor) =
                gate_up.expert_slices(expert).ok_or_else(|| {
                    shape_error(
                        "moe gate/up",
                        format!("expert {expert} out of range ({})", gate_up.layout.experts),
                    )
                })?;
            let (dn_codes, dn_scales, dn_factor) = down.expert_slices(expert).ok_or_else(|| {
                shape_error(
                    "moe down",
                    format!("expert {expert} out of range ({})", down.layout.experts),
                )
            })?;
            let rows = group.len();
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.gate_up.len() < rows * gu_rows {
                buf.gate_up.resize(rows * gu_rows, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
            }
            let max_half = (rows * hidden.max(width)) / 2 + 16;
            if buf.x_even.len() < max_half {
                buf.x_even.resize(max_half, 0.0);
                buf.x_odd.resize(max_half, 0.0);
            }
            native_expert_matmat_rows(
                gate_up.layout.format,
                &mut buf.gate_up[..rows * gu_rows],
                gu_codes,
                gu_scales,
                gu_factor,
                gu_rows,
                hidden,
                &buf.x[..rows * hidden],
                rows,
                &mut buf.x_even,
                &mut buf.x_odd,
                &mut buf.decoded,
            );
            activate_stacked_gate_up(
                &mut buf.act[..rows * width],
                &buf.gate_up[..rows * gu_rows],
                stacked.rows,
                width,
                rows,
                activation,
            );
            native_expert_matmat_rows(
                down.layout.format,
                dst,
                dn_codes,
                dn_scales,
                dn_factor,
                hidden,
                width,
                &buf.act[..rows * width],
                rows,
                &mut buf.x_even,
                &mut buf.x_odd,
                &mut buf.decoded,
            );
            Ok(())
        },
    )?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}
