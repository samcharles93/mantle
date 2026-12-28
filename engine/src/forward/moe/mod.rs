//! Routed mixture-of-experts FFN host paths.

use crate::forward::{
    ForwardError, Scratch, activated, ffn_project, matvec, shape_error, stacked_matvec,
};

use crate::profile::{self};
use crate::runtime::{Instance, MoEExperts, MoELayer, MoEShared, StackedMat, TraceSink};

/// Caller-owned buffers for one routed block.
pub struct MoeScratch<'a> {
    pub logits: &'a mut [f32],
    pub indices: &'a mut [usize],
    pub weights: &'a mut [f32],
    pub out: &'a mut [f32],
    pub gate_up: &'a mut [f32],
    pub act: &'a mut [f32],
    pub expert_out: &'a mut [f32],
    pub up: &'a mut [f32],
    pub gate: &'a mut [f32],
}

/// Scales the shared expert's output by `sigmoid(output_gate · x)` when the
/// block has that gate; the exact sigmoid, as the float32 reference.
pub(crate) fn gate_shared_output(
    out: &mut [f32],
    shared: &MoEShared,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let Some(gate) = &shared.output_gate else {
        return Ok(());
    };
    let mut logit = [0.0f32];
    matvec(&mut logit, gate, x, quant_q16, quant_scales)?;
    let scale = mantle_ops::exact_sigmoid(logit[0]);
    for value in out {
        *value *= scale;
    }
    Ok(())
}

/// The widest expert (and shared-expert) activation a block needs, and the
/// gate/up width the stacked layout writes.
pub fn moe_scratch_widths(block: &MoELayer) -> (usize, usize) {
    let shared = block
        .shared
        .as_ref()
        .map_or(0, |shared| shared.intermediate);
    match &block.experts {
        MoEExperts::Separate(experts) => {
            let intermediate = experts
                .iter()
                .map(|expert| expert.up.rows())
                .max()
                .unwrap_or(0);
            (intermediate.max(shared), 0)
        }
        MoEExperts::Stacked(stacked) => {
            (stacked.intermediate.max(shared), 2 * stacked.intermediate)
        }
    }
}

/// Runs one routed block for a single token.
///
/// The caller owns the buffers: `logits` is `[experts]`, `indices` and
/// `weights` are `[top_k]`, and `out` is `[hidden]`. The router matvec stays
/// in the engine; [`select_routed_experts`] owns the selection.
pub fn moe_block(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
) -> Result<(), ForwardError> {
    moe_block_inner(block, hidden, x, quant_q16, quant_scales, scratch, false)
}

/// Runs one routed block when `scratch.indices[..top_k]` and
/// `scratch.weights[..top_k]` have already been populated (for example by an
/// on-device router). `scratch.logits` is unused.
pub fn moe_block_prerouted(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
) -> Result<(), ForwardError> {
    moe_block_inner(block, hidden, x, quant_q16, quant_scales, scratch, true)
}

pub(crate) fn moe_block_inner(
    block: &MoELayer,
    hidden: usize,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    scratch: &mut MoeScratch<'_>,
    prerouted: bool,
) -> Result<(), ForwardError> {
    let experts = block.experts.len();
    let top_k = block.top_k;
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    if experts == 0
        || hidden == 0
        || x.len() < hidden
        || (!prerouted && scratch.logits.len() < experts)
        || scratch.indices.len() < top_k
        || scratch.weights.len() < top_k
        || scratch.out.len() < hidden
        || scratch.act.len() < intermediate
        || scratch.expert_out.len() < hidden
        || scratch.up.len() < intermediate
        || scratch.gate.len() < intermediate
        || (gate_up_len > 0 && scratch.gate_up.len() < gate_up_len)
    {
        return Err(shape_error(
            "moe block",
            "scratch shorter than the block's shape",
        ));
    }
    let out = &mut scratch.out[..hidden];
    {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::OutZero);
        out.fill(0.0);
    }

    if let Some(shared) = &block.shared {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::CpuShared);
        let width = shared.intermediate;
        ffn_project(
            &mut scratch.expert_out[..hidden],
            &shared.up,
            &shared.gate,
            &shared.down,
            x,
            &mut scratch.up[..width],
            &mut scratch.gate[..width],
            &mut scratch.act[..width],
            block.activation,
            quant_q16,
            quant_scales,
        )?;
        gate_shared_output(
            &mut scratch.expert_out[..hidden],
            shared,
            x,
            quant_q16,
            quant_scales,
        )?;
        out.copy_from_slice(&scratch.expert_out[..hidden]);
    }

    if !prerouted {
        let _t = profile::host_moe::scope(profile::host_moe::Phase::Router);
        route_moe_token(
            block,
            &x[..hidden],
            &mut scratch.logits[..experts],
            &mut scratch.indices[..top_k],
            &mut scratch.weights[..top_k],
            quant_q16,
            quant_scales,
        )?;
    }

    match &block.experts {
        MoEExperts::Separate(expert_list) => {
            let limit = top_k.min(experts);
            if moe_separate_quant_batch(
                out,
                expert_list,
                &scratch.indices[..limit],
                &scratch.weights[..limit],
                &x[..hidden],
                block.activation,
                quant_q16,
                quant_scales,
            )? {
                return Ok(());
            }
            for slot in 0..limit {
                let expert_id = scratch.indices[slot];
                let weight = scratch.weights[slot];
                if weight == 0.0 || expert_id >= experts {
                    continue;
                }
                let expert = &expert_list[expert_id];
                let width = expert.up.rows();
                ffn_project(
                    &mut scratch.expert_out[..hidden],
                    &expert.up,
                    &expert.gate,
                    &expert.down,
                    x,
                    &mut scratch.up[..width],
                    &mut scratch.gate[..width],
                    &mut scratch.act[..width],
                    block.activation,
                    quant_q16,
                    quant_scales,
                )?;
                for (value, expert_value) in out.iter_mut().zip(&scratch.expert_out[..hidden]) {
                    *value += weight * expert_value;
                }
            }
            // A probe scores every expert, but the router can pass one over for
            // the whole sample text. Every expert in the layer reads this same
            // input, so an expert still missing rows runs here with its output
            // discarded and its matvec inputs kept as off-route rows. Outside a
            // capture `wants_off_route` is false and nothing runs.
            for expert in expert_list {
                if !(crate::taps::wants_off_route(expert.up.name())
                    || crate::taps::wants_off_route(expert.gate.name())
                    || crate::taps::wants_off_route(expert.down.name()))
                {
                    continue;
                }
                let _tier = crate::taps::OffRoute::begin();
                let width = expert.up.rows();
                ffn_project(
                    &mut scratch.expert_out[..hidden],
                    &expert.up,
                    &expert.gate,
                    &expert.down,
                    x,
                    &mut scratch.up[..width],
                    &mut scratch.gate[..width],
                    &mut scratch.act[..width],
                    block.activation,
                    quant_q16,
                    quant_scales,
                )?;
            }
        }
        MoEExperts::Stacked(stacked) => {
            let width = stacked.intermediate;
            let mut active: [(usize, f32); mantle_ops::MAX_TOP_K] =
                [(0, 0.0); mantle_ops::MAX_TOP_K];
            let mut active_len = 0usize;
            let limit = top_k.min(experts);
            let track_stacked = crate::taps::is_stacked_wanted(&stacked.gate_up_name)
                || crate::taps::is_stacked_wanted(&stacked.down_name);
            let batchable = !crate::taps::is_active()
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Native(_), StackedMat::Native(_))
                        | (StackedMat::Quant(_), StackedMat::Quant(_))
                );
            if limit <= active.len() && batchable {
                for slot in 0..limit {
                    let expert_id = scratch.indices[slot];
                    let weight = scratch.weights[slot];
                    if weight != 0.0 && expert_id < experts {
                        active[active_len] = (expert_id, weight);
                        active_len += 1;
                    }
                }
            }

            if active_len >= 2 {
                match (&stacked.gate_up, &stacked.down) {
                    (StackedMat::Native(gu_native), StackedMat::Native(dn_native)) => {
                        moe_stacked_native_batch(
                            out,
                            gu_native,
                            dn_native,
                            &active[..active_len],
                            &x[..hidden],
                            width,
                            hidden,
                            stacked.rows,
                            block.activation,
                        )?;
                        return Ok(());
                    }
                    (StackedMat::Quant(gu_quant), StackedMat::Quant(dn_quant)) => {
                        moe_stacked_quant_batch(
                            out,
                            gu_quant,
                            dn_quant,
                            &active[..active_len],
                            &x[..hidden],
                            width,
                            hidden,
                            stacked.rows,
                            block.activation,
                            quant_q16,
                            quant_scales,
                        )?;
                        return Ok(());
                    }
                    _ => {}
                }
            }

            let mut visited = if track_stacked {
                vec![false; experts]
            } else {
                Vec::new()
            };
            for slot in 0..limit {
                let expert_id = scratch.indices[slot];
                let weight = scratch.weights[slot];
                if weight == 0.0 || expert_id >= experts {
                    continue;
                }
                if track_stacked {
                    visited[expert_id] = true;
                }
                crate::taps::record_stacked(&stacked.gate_up_name, expert_id, &x[..hidden]);
                stacked_matvec(
                    &mut scratch.gate_up[..2 * width],
                    &stacked.gate_up,
                    expert_id,
                    &x[..hidden],
                    "moe gate/up",
                    quant_q16,
                    quant_scales,
                )?;
                for unit in 0..width {
                    let (g, u) = stacked.rows.gate_up_index(unit, width);
                    scratch.act[unit] =
                        activated(scratch.gate_up[g], scratch.gate_up[u], block.activation);
                }
                crate::taps::record_stacked(&stacked.down_name, expert_id, &scratch.act[..width]);
                stacked_matvec(
                    &mut scratch.expert_out[..hidden],
                    &stacked.down,
                    expert_id,
                    &scratch.act[..width],
                    "moe down",
                    quant_q16,
                    quant_scales,
                )?;
                for (value, expert_value) in out.iter_mut().zip(&scratch.expert_out[..hidden]) {
                    *value += weight * expert_value;
                }
            }
            if track_stacked {
                for (expert, seen) in visited.iter().enumerate() {
                    if *seen {
                        continue;
                    }
                    let wants_gu =
                        crate::taps::wants_stacked_off_route(&stacked.gate_up_name, expert);
                    let wants_dn = crate::taps::wants_stacked_off_route(&stacked.down_name, expert);
                    if !(wants_gu || wants_dn) {
                        continue;
                    }
                    let _tier = crate::taps::OffRoute::begin();
                    crate::taps::record_stacked(&stacked.gate_up_name, expert, &x[..hidden]);
                    if wants_dn {
                        stacked_matvec(
                            &mut scratch.gate_up[..2 * width],
                            &stacked.gate_up,
                            expert,
                            &x[..hidden],
                            "moe gate/up",
                            quant_q16,
                            quant_scales,
                        )?;
                        for unit in 0..width {
                            let (g, u) = stacked.rows.gate_up_index(unit, width);
                            scratch.act[unit] =
                                activated(scratch.gate_up[g], scratch.gate_up[u], block.activation);
                        }
                        crate::taps::record_stacked(
                            &stacked.down_name,
                            expert,
                            &scratch.act[..width],
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// MoE block: the shared expert, when present, plus the top-k routed experts.
pub(crate) fn moe<T: TraceSink + ?Sized>(
    instance: &Instance,
    scratch: &mut Scratch,
    index: usize,
    trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let block = layer
        .moe
        .as_ref()
        .ok_or_else(|| shape_error(&format!("layer {index} moe"), "missing MoE block"))?;
    let hidden = instance.config.embedding_length;
    let Scratch {
        norm,
        norm2,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    if hidden > norm.len() || hidden > norm2.len() {
        return Err(shape_error(
            &format!("layer {index} moe"),
            "scratch shorter than hidden",
        ));
    }
    let (intermediate, gate_up_len) = moe_scratch_widths(block);
    let experts = block.experts.len().max(1);
    let top_k = block.top_k.max(1);
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut gate_up = vec![0.0f32; gate_up_len.max(1)];
    let mut act = vec![0.0f32; intermediate.max(1)];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; intermediate.max(1)];
    let mut gate = vec![0.0f32; intermediate.max(1)];
    let mut moe_scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut norm2[..hidden],
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    moe_block(
        block,
        hidden,
        &norm[..hidden],
        quant_q16,
        quant_scales,
        &mut moe_scratch,
    )?;
    if let Some(trace) = trace {
        trace.router_selection(index, &indices, &weights);
    }
    Ok(())
}

mod latent;
mod native;
mod native_kernels;
mod seq;
mod token_batch;
mod zaya;

pub use self::latent::*;
pub(crate) use self::native::*;
pub(crate) use self::native_kernels::*;
pub use self::seq::*;
pub(crate) use self::token_batch::*;
pub(crate) use self::zaya::*;
