//! Chunked and grouped MoE sequence evaluation.

use super::{
    MoeScratch, activate_gate_up_units, check_native_moe_shapes, moe_block, moe_scratch_widths,
    native_expert_matmat_rows, select_moe_experts,
};
use crate::forward::{ForwardError, activated, quant_blocks_of, shape_error};

use mantle_kernels::gemm::quant::{
    Nq4ActBatch, QuantMat, can_batch_quant, can_nq4_prequant, matmat_nq4_prequant,
    matmat_nq4_prequant_raw, matmat_quant_rows_serial,
};
use mantle_kernels::parallel;
use mcf::DType;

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
        select_moe_experts(
            block,
            row_logits,
            &mut indices[..limit],
            &mut weights[..limit],
        )?;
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
        activate_gate_up_units(
            &mut act[slot * width..(slot + 1) * width],
            &gate_up[slot * gu_rows..(slot + 1) * gu_rows],
            width,
            rows_order,
            activation,
        );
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
    struct FusedGroupScratch {
        gu_slab: Vec<f32>,
        act_slab: Vec<f32>,
        gu_acts: Vec<Nq4ActBatch>,
        dn_acts: Vec<Nq4ActBatch>,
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
        #[allow(clippy::missing_const_for_thread_local)]
        static FUSED_GROUP_SCRATCH: std::cell::RefCell<FusedGroupScratch> =
            const { std::cell::RefCell::new(FusedGroupScratch {
                gu_slab: Vec::new(),
                act_slab: Vec::new(),
                gu_acts: Vec::new(),
                dn_acts: Vec::new(),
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
        let work = partition_expert_work(selections, hidden);
        let total_experts = work.len();
        let workers = parallel::moe_pool_threads(total_experts);
        let slab_ptr = parallel::DisjointPtr(down_slab.as_mut_ptr());
        // Fine-grained row tiling eliminates big.LITTLE tail stragglers when
        // fewer than ~4 experts per core are active (e.g. speculative verify
        // batches of 2..8 tokens). Larger prefill batches already have enough
        // whole-expert parallelism and keep better per-expert L1 locality.
        let use_fused = gu_prequant
            && dn_prequant
            && workers > 1
            && total_experts <= parallel::MAX_FUSED_MOE_SLOTS
            && total_experts < workers * 4;
        XS_ACT_BATCH.with(|xs_cell| {
            let mut xs_batch = xs_cell.borrow_mut();
            if gu_prequant {
                xs_batch.quantize_rows(xs, seq, hidden, seq >= 16);
            }
            let xs_ref = &*xs_batch;
            if use_fused {
                FUSED_GROUP_SCRATCH.with(|fcell| {
                    let mut fg = fcell.borrow_mut();
                    let need_gu = selections.len() * gu_rows;
                    if fg.gu_slab.len() < need_gu {
                        fg.gu_slab.resize(need_gu, 0.0);
                    }
                    let need_act = selections.len() * width;
                    if fg.act_slab.len() < need_act {
                        fg.act_slab.resize(need_act, 0.0);
                    }
                    if fg.gu_acts.len() < total_experts {
                        fg.gu_acts.resize_with(total_experts, Nq4ActBatch::new);
                    }
                    if fg.dn_acts.len() < total_experts {
                        fg.dn_acts.resize_with(total_experts, Nq4ActBatch::new);
                    }
                    let dn_blocks = width / 32;
                    for s in 0..total_experts {
                        let (_, _, group) = work[total_experts - 1 - s];
                        fg.gu_acts[s].gather_from_selections(xs_ref, group);
                        let rows = group.len();
                        let dn = &mut fg.dn_acts[s];
                        if dn.q8_pair.len() < rows * width {
                            dn.q8_pair.resize(rows * width, 0);
                        }
                        if dn.scales.len() < rows * dn_blocks {
                            dn.scales.resize(rows * dn_blocks, 0.0);
                        }
                        if dn.bias_128.len() < rows * dn_blocks {
                            dn.bias_128.resize(rows * dn_blocks, 0);
                        }
                    }
                    let gu_ptr = parallel::DisjointPtr(fg.gu_slab.as_mut_ptr());
                    let act_ptr = parallel::DisjointPtr(fg.act_slab.as_mut_ptr());
                    let dn_acts_ptr = parallel::DisjointPtr(fg.dn_acts.as_mut_ptr());
                    let gu_acts = &fg.gu_acts[..total_experts];
                    let total_macs = selections
                        .len()
                        .saturating_mul(gu_rows)
                        .saturating_mul(hidden)
                        .saturating_add(
                            selections
                                .len()
                                .saturating_mul(hidden)
                                .saturating_mul(width),
                        );
                    let _fused = crate::profile::host_moe::scope(
                        crate::profile::host_moe::Phase::FusedDispatch,
                    );
                    parallel::moe_fused_schedule(
                        total_experts,
                        gu_rows,
                        hidden,
                        total_macs,
                        |s, r0, len| {
                            let (expert, offset, _) = work[total_experts - 1 - s];
                            let sel_off = offset / hidden;
                            // SAFETY: `(s, r0..r0+len)` is uniquely assigned by
                            // `moe_fused_schedule`, writing disjoint column bands
                            // across `rows` rows of stride `gu_rows`.
                            let ok = unsafe {
                                matmat_nq4_prequant_raw(
                                    gu_ptr.ptr_add(sel_off * gu_rows + r0),
                                    gu_rows,
                                    &gu_qm,
                                    expert * gu_rows + r0,
                                    len,
                                    &gu_acts[s],
                                )
                            };
                            debug_assert!(ok);
                        },
                        |s| {
                            let (_, offset, group) = work[total_experts - 1 - s];
                            let sel_off = offset / hidden;
                            let rows = group.len();
                            // SAFETY: every `gate_up` chunk of slot `s` completed
                            // before `finish_slot(s)` runs, and no worker reads
                            // `dn_acts[s]` until `moe_fused_schedule` publishes `s`
                            // with Release ordering.
                            unsafe {
                                let gu_s = gu_ptr.slice_ref(sel_off * gu_rows, rows * gu_rows);
                                let act_s = act_ptr.slice_mut(sel_off * width, rows * width);
                                activate_stacked_gate_up(
                                    act_s,
                                    gu_s,
                                    stacked.rows,
                                    width,
                                    rows,
                                    activation,
                                );
                                let dn_act = &mut *dn_acts_ptr.ptr_add(s);
                                dn_act.quantize_rows(act_s, rows, width, false);
                            }
                        },
                        |s, r0, len| {
                            let (expert, offset, _) = work[total_experts - 1 - s];
                            // SAFETY: `finish_slot(s)` published `dn_acts[s]` with
                            // Release/Acquire before any `run_dn(s, ..)` executes,
                            // and `(s, r0..r0+len)` writes disjoint column bands
                            // across `rows` rows of stride `hidden` in `down_slab`.
                            let ok = unsafe {
                                let dn_act = &*dn_acts_ptr.ptr_add(s);
                                matmat_nq4_prequant_raw(
                                    slab_ptr.ptr_add(offset + r0),
                                    hidden,
                                    &dn_qm,
                                    expert * hidden + r0,
                                    len,
                                    dn_act,
                                )
                            };
                            debug_assert!(ok);
                        },
                    );
                });
            } else {
                parallel::moe_pool_for_each(workers, total_experts, |idx| {
                    // Reverse-index ascending-sorted `work` so largest batches run first (LPT).
                    let (expert, offset, group) = work[total_experts - 1 - idx];
                    // SAFETY: `partition_expert_work` assigns disjoint
                    // `[offset..offset + group.len() * hidden]` slices of `down_slab`
                    // to distinct `idx` items, and `moe_pool_for_each` visits each once.
                    let dst = unsafe { slab_ptr.slice_mut(offset, group.len() * hidden) };
                    QUANT_GROUP_SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let buf = &mut *guard;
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
                    });
                });
            }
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

pub(crate) type ExpertWorkGroup<'a> = (usize, usize, &'a [(usize, usize, f32)]);

/// Groups contiguous same-expert `selections` into `(expert, slab_offset, group)`
/// sorted ascending by `group.len()` so reverse indexing schedules largest batches first (LPT).
pub(crate) fn partition_expert_work<'a>(
    selections: &'a [(usize, usize, f32)],
    hidden: usize,
) -> Vec<ExpertWorkGroup<'a>> {
    let mut work = Vec::new();
    let mut start = 0usize;
    while start < selections.len() {
        let expert = selections[start].0;
        let mut end = start + 1;
        while end < selections.len() && selections[end].0 == expert {
            end += 1;
        }
        work.push((expert, start * hidden, &selections[start..end]));
        start = end;
    }
    work.sort_unstable_by_key(|&(_, _, group)| group.len());
    work
}

fn run_grouped_lpt<E, F>(
    selections: &[(usize, usize, f32)],
    down_slab: &mut [f32],
    hidden: usize,
    run_group: F,
) -> Result<(), E>
where
    E: Send,
    F: Fn(usize, &[(usize, usize, f32)], &mut [f32]) -> Result<(), E> + Sync,
{
    let work = partition_expert_work(selections, hidden);
    let total_experts = work.len();
    let workers = parallel::moe_pool_threads(total_experts);
    let slab_ptr = parallel::DisjointPtr(down_slab.as_mut_ptr());
    parallel::moe_pool_try_for_each(workers, total_experts, |idx| {
        let (expert, offset, group) = work[total_experts - 1 - idx];
        // SAFETY: `partition_expert_work` assigns disjoint
        // `[offset..offset + group.len() * hidden]` slices of `down_slab`
        // to distinct `idx` items, and `moe_pool_try_for_each` visits each once.
        let dst = unsafe { slab_ptr.slice_mut(offset, group.len() * hidden) };
        run_group(expert, group, dst)
    })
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
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local)]
        static SEPARATE_SCRATCH: std::cell::RefCell<SeparateScratch> =
            const { std::cell::RefCell::new(SeparateScratch {
                x: Vec::new(),
                up: Vec::new(),
                gate: Vec::new(),
                act: Vec::new(),
                quant_q16: Vec::new(),
                quant_scales: Vec::new(),
            }) };
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    run_grouped_lpt(
        selections,
        &mut down_slab,
        hidden,
        |expert_id, group, dst| {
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
            SEPARATE_SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let buf = &mut *guard;
                if buf.quant_q16.len() < quant_blocks * 32 {
                    buf.quant_q16.resize(quant_blocks * 32, 0);
                }
                if buf.quant_scales.len() < quant_blocks {
                    buf.quant_scales.resize(quant_blocks, 0.0);
                }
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
            })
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
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local)]
        static DENSE_GROUP_SCRATCH: std::cell::RefCell<DenseGroupScratch> =
            const { std::cell::RefCell::new(DenseGroupScratch {
                x: Vec::new(),
                gate_up: Vec::new(),
                act: Vec::new(),
            }) };
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    run_grouped_lpt(selections, &mut down_slab, hidden, |expert, group, dst| {
        let rows = group.len();
        DENSE_GROUP_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let buf = &mut *guard;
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
        })
    })?;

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
        gate_up: Vec<f32>,
        act: Vec<f32>,
        decoded: Vec<f32>,
    }
    thread_local! {
        #[allow(clippy::missing_const_for_thread_local)]
        static NATIVE_GROUP_SCRATCH: std::cell::RefCell<NativeGroupScratch> =
            const { std::cell::RefCell::new(NativeGroupScratch {
                x: Vec::new(),
                gate_up: Vec::new(),
                act: Vec::new(),
                decoded: Vec::new(),
            }) };
    }
    let mut down_slab = vec![0.0f32; selections.len() * hidden];
    run_grouped_lpt(selections, &mut down_slab, hidden, |expert, group, dst| {
        let (gu_codes, gu_scales, gu_factor) = gate_up.expert_slices(expert).ok_or_else(|| {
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
        NATIVE_GROUP_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let buf = &mut *guard;
            if buf.decoded.len() < hidden.max(width) {
                buf.decoded.resize(hidden.max(width), 0.0);
            }
            gather_expert_rows(&mut buf.x, xs, group, hidden);
            if buf.gate_up.len() < rows * gu_rows {
                buf.gate_up.resize(rows * gu_rows, 0.0);
            }
            if buf.act.len() < rows * width {
                buf.act.resize(rows * width, 0.0);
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
                &mut buf.decoded,
            );
            Ok(())
        })
    })?;

    accumulate_expert_slab(out, selections, &down_slab, hidden);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{LoadedVec, MoEExpert, StackedExperts, Weight};

    fn dummy_router(experts: usize, hidden: usize) -> Weight {
        Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned_raw(experts, hidden, DType::F32, vec![0u8; experts * hidden * 4])
                .expect("router"),
        }
    }

    fn build_selections(seq: usize, experts: usize, top_k: usize) -> Vec<(usize, usize, f32)> {
        let mut sels = Vec::with_capacity(seq * top_k);
        for row in 0..seq {
            for k in 0..top_k {
                let expert = (row * 3 + k * 2 + (row / 2)) % experts;
                let weight = 0.25 + 0.1 * ((k + 1) as f32) + 0.01 * (row as f32);
                sels.push((expert, row, weight));
            }
        }
        sels.sort_unstable_by_key(|&(expert, row, _)| (expert, row));
        // Deduplicate any repeated (expert, row) pair for clean routing fixtures.
        sels.dedup_by_key(|item| (item.0, item.1));
        sels
    }

    fn verify_b1_to_16_matches_serial_single_expert(block: &MoELayer, hidden: usize) {
        let experts = block.experts.len();
        let top_k = block.top_k;
        for b in 1..=16 {
            let xs: Vec<f32> = (0..b * hidden)
                .map(|i| ((i as f32) * 0.11 - 0.5).sin() * 0.7)
                .collect();
            let selections = build_selections(b, experts, top_k);
            let mut got = vec![0.0f32; b * hidden];
            assert!(
                moe_routed_rows(block, hidden, &xs, &mut got, &selections).expect("grouped run")
            );

            // Evaluate one expert group at a time serially in `selections` order.
            let mut want = vec![0.0f32; b * hidden];
            let mut start = 0usize;
            while start < selections.len() {
                let expert = selections[start].0;
                let mut end = start + 1;
                while end < selections.len() && selections[end].0 == expert {
                    end += 1;
                }
                assert!(
                    moe_routed_rows(block, hidden, &xs, &mut want, &selections[start..end])
                        .expect("serial single-expert run")
                );
                start = end;
            }

            let max_abs = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(max_abs > 1e-4, "b={b}: trivial zero output");
            for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "b={b} idx={idx}: got={g} want={w}"
                );
            }
        }
    }

    #[test]
    fn moe_routed_rows_quant_stacked_b1_to_16_matches_serial() {
        let experts = 8usize;
        let hidden = 64usize;
        let width = 32usize;
        let top_k = 3usize;

        let gu_vals: Vec<f32> = (0..experts * 2 * width * hidden)
            .map(|i| (((i * 29 + 7) % 199) as f32 / 99.0 - 1.0) * 0.35)
            .collect();
        let dn_vals: Vec<f32> = (0..experts * hidden * width)
            .map(|i| (((i * 17 + 3) % 197) as f32 / 98.0 - 1.0) * 0.35)
            .collect();
        let (gu_dtype, gu_raw) =
            mcf::encode_nq_tensor(&gu_vals, experts * 2 * width, hidden, 32).expect("encode gu");
        let (dn_dtype, dn_raw) =
            mcf::encode_nq_tensor(&dn_vals, experts * hidden, width, 32).expect("encode dn");

        let block = MoELayer {
            router: dummy_router(experts, hidden),
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up_name: "gate_up".to_string(),
                down_name: "down".to_string(),
                gate_up: StackedMat::Quant(
                    Mat::from_owned_raw(experts * 2 * width, hidden, gu_dtype, gu_raw)
                        .expect("gu mat"),
                ),
                down: StackedMat::Quant(
                    Mat::from_owned_raw(experts * hidden, width, dn_dtype, dn_raw).expect("dn mat"),
                ),
                experts,
                intermediate: width,
                rows: StackedRows::Interleaved,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        verify_b1_to_16_matches_serial_single_expert(&block, hidden);
    }

    #[test]
    fn moe_routed_rows_separate_and_dense_b1_to_16_matches_serial() {
        let experts = 6usize;
        let hidden = 32usize;
        let width = 16usize;
        let top_k = 3usize;

        let f32_weight = |name: &str, rows: usize, cols: usize, seed: usize| {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            for i in 0..rows * cols {
                let v = (((i * (seed + 5) + seed * 11) % 97) as f32 - 48.0) * 0.03;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned_raw(rows, cols, DType::F32, raw).expect("f32"),
            }
        };

        let separate_block = MoELayer {
            router: dummy_router(experts, hidden),
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Separate(
                (0..experts)
                    .map(|e| MoEExpert {
                        up: f32_weight(&format!("up_{e}"), width, hidden, 10 + e * 3),
                        gate: f32_weight(&format!("gate_{e}"), width, hidden, 11 + e * 3),
                        down: f32_weight(&format!("down_{e}"), hidden, width, 12 + e * 3),
                    })
                    .collect(),
            ),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        verify_b1_to_16_matches_serial_single_expert(&separate_block, hidden);

        let f32_mat = |rows: usize, cols: usize, seed: usize| {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            for i in 0..rows * cols {
                let v = (((i * (seed + 7) + seed * 13) % 101) as f32 - 50.0) * 0.025;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Mat::from_owned_raw(rows, cols, DType::F32, raw).expect("f32 mat")
        };
        let dense_block = MoELayer {
            router: dummy_router(experts, hidden),
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up_name: "gate_up".to_string(),
                down_name: "down".to_string(),
                gate_up: StackedMat::Dense(f32_mat(experts * 2 * width, hidden, 1)),
                down: StackedMat::Dense(f32_mat(experts * hidden, width, 2)),
                experts,
                intermediate: width,
                rows: StackedRows::Halves,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        verify_b1_to_16_matches_serial_single_expert(&dense_block, hidden);
    }

    #[test]
    fn run_moe_quant_grouped_fused_nq4_matches_serial_bit_for_bit() {
        let hidden = 128usize;
        let width = 64usize;
        let experts = 32usize;
        let top_k = 4usize;

        let make_nq4_mat = |rows: usize, cols: usize, seed: usize| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * (seed + 5) + seed * 17) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let (dtype, raw) = mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("encode nq4");
            Mat::from_owned_raw(rows, cols, dtype, raw).expect("nq4 mat")
        };

        let block = MoELayer {
            router: dummy_router(experts, hidden),
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: DType::F32,
                values: vec![0.0; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up_name: "gate_up".to_string(),
                down_name: "down".to_string(),
                gate_up: StackedMat::Quant(make_nq4_mat(experts * 2 * width, hidden, 3)),
                down: StackedMat::Quant(make_nq4_mat(experts * hidden, width, 7)),
                experts,
                intermediate: width,
                rows: StackedRows::Halves,
            })),
            activation: MoEActivation::Silu,
            router_score: mantle_ops::routing::RouterScore::Softmax,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };
        verify_b1_to_16_matches_serial_single_expert(&block, hidden);
    }
}
