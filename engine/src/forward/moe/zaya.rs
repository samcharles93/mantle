//! ZAYA CCA and MoE layer stages.

use crate::forward::{ForwardError, Scratch, ZayaScratch, matvec, shape_error, stacked_matvec};

use mantle_ops::activations::{exact_silu, gelu_exact};
use mantle_ops::cca::{CcaConvParams, cca_qk_conv_step, cca_qk_residual, l2_qk_norm};
use mantle_ops::elementwise::add;
use mantle_ops::norm::rms_norm;
use mantle_ops::routing::select_top1_biased_softmax_with_skip;

use crate::runtime::{CcaLayer, Instance, Weight, ZayaMoeLayer};

/// Computes CCA Q, K, and V for one token without mutating `cca`'s stored
/// history, writing raw `[q_proj, k_proj]` into `zaya.qk_raw` and the current
/// token's `v_proj_delayed` into `zaya.v_delayed` so the caller can advance or
/// discard state explicitly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zaya_cca_project_into(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    wq: &Weight,
    wk: &Weight,
    cca: &CcaLayer,
    x: &[f32],
    n_head: usize,
    kv_heads: usize,
    head_dim: usize,
    qk_history: &[f32],
    delayed_v_prev: &[f32],
    zaya: &mut ZayaScratch,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let q_dim = n_head * head_dim;
    let kv_stride = kv_heads * head_dim;
    let qk_dim = q_dim + kv_stride;
    let half_v = cca.delayed_v_dim;

    matvec(&mut q[..q_dim], wq, x, quant_q16, quant_scales)?;
    matvec(&mut k[..kv_stride], wk, x, quant_q16, quant_scales)?;
    matvec(
        &mut v[..half_v],
        &cca.v_proj_current,
        x,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut zaya.v_delayed[..half_v],
        &cca.v_proj_delayed,
        x,
        quant_q16,
        quant_scales,
    )?;

    zaya.qk_raw[..q_dim].copy_from_slice(&q[..q_dim]);
    zaya.qk_raw[q_dim..qk_dim].copy_from_slice(&k[..kv_stride]);

    cca_qk_residual(
        &mut zaya.q_res[..q_dim],
        &mut zaya.k_res[..kv_stride],
        &q[..q_dim],
        &k[..kv_stride],
        n_head,
        kv_heads,
        head_dim,
    );

    let conv_params = CcaConvParams {
        num_heads: n_head + kv_heads,
        head_dim,
        depthwise_kernel: cca.cca_time0,
        grouped_kernel: cca.cca_time1,
        dw_weight: &cca.conv_qk_depthwise_weight,
        dw_bias: &cca.conv_qk_depthwise_bias.values,
        grp_weight: &cca.conv_qk_grouped_weight,
        grp_bias: &cca.conv_qk_grouped_bias.values,
    };
    cca_qk_conv_step(
        &mut zaya.qk_conv[..qk_dim],
        qk_history,
        &zaya.qk_raw[..qk_dim],
        &conv_params,
        &mut zaya.conv_mid[..cca.cca_time1 * qk_dim],
    );

    for i in 0..q_dim {
        q[i] = zaya.qk_conv[i] + zaya.q_res[i];
    }
    for i in 0..kv_stride {
        k[i] = zaya.qk_conv[q_dim + i] + zaya.k_res[i];
    }
    v[half_v..kv_stride].copy_from_slice(&delayed_v_prev[..half_v]);

    l2_qk_norm(
        &mut q[..q_dim],
        &mut k[..kv_stride],
        n_head,
        kv_heads,
        head_dim,
        &cca.qk_norm_temp.values,
        f32::EPSILON,
    );
    Ok(())
}

/// Evaluates one ZAYA cross-layer EDA router + top-1 skip-expert MoE block on
/// `x`, updating `prev_router_state` in place for the next layer and writing
/// the block output to `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zaya_moe_step(
    out: &mut [f32],
    block: &ZayaMoeLayer,
    x: &[f32],
    eps: f32,
    prev_router_state: &mut [f32],
    router_tmp1: &mut [f32],
    router_tmp2: &mut [f32],
    router_logits: &mut [f32],
    expert_gate_up: &mut [f32],
    ffn_act: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let hidden = x.len();
    let r = &block.router;
    let rh = r.router_hidden;
    let num_experts = block.experts.experts;
    let classes = num_experts + 1;

    matvec(
        &mut router_tmp1[..rh],
        &r.down_proj,
        x,
        quant_q16,
        quant_scales,
    )?;
    add(&mut router_tmp1[..rh], &r.down_bias.values);
    if let Some(scale) = &r.states_scale {
        for i in 0..rh {
            router_tmp1[i] += prev_router_state[i] * scale.values[i];
        }
    }
    prev_router_state[..rh].copy_from_slice(&router_tmp1[..rh]);

    rms_norm(
        &mut router_tmp2[..rh],
        &router_tmp1[..rh],
        &r.mlp_norm.values,
        eps,
    );
    matvec(
        &mut router_tmp1[..rh],
        &r.fc1,
        &router_tmp2[..rh],
        quant_q16,
        quant_scales,
    )?;
    for i in 0..rh {
        router_tmp1[i] = gelu_exact(router_tmp1[i] + r.fc1_bias.values[i]);
    }
    matvec(
        &mut router_tmp2[..rh],
        &r.fc2,
        &router_tmp1[..rh],
        quant_q16,
        quant_scales,
    )?;
    for i in 0..rh {
        router_tmp2[i] = gelu_exact(router_tmp2[i] + r.fc2_bias.values[i]);
    }
    matvec(
        &mut router_logits[..classes],
        &r.out_proj,
        &router_tmp2[..rh],
        quant_q16,
        quant_scales,
    )?;

    let (selected, weight) = select_top1_biased_softmax_with_skip(
        &router_logits[..classes],
        &r.balancing_biases.values,
        num_experts,
    )
    .map_err(|msg| shape_error(r.out_proj.name(), msg))?;

    let width = block.experts.intermediate;
    let selected_expert = selected;
    if let Some(expert_id) = selected_expert {
        crate::taps::record_stacked(&block.experts.gate_up_name, expert_id, x);
        stacked_matvec(
            &mut expert_gate_up[..2 * width],
            &block.experts.gate_up,
            expert_id,
            x,
            "zaya moe gate/up",
            quant_q16,
            quant_scales,
        )?;
        for (unit, dst) in ffn_act.iter_mut().enumerate().take(width) {
            let (g, u) = block.experts.rows.gate_up_index(unit, width);
            *dst = exact_silu(expert_gate_up[g]) * expert_gate_up[u];
        }
        crate::taps::record_stacked(&block.experts.down_name, expert_id, &ffn_act[..width]);
        stacked_matvec(
            &mut out[..hidden],
            &block.experts.down,
            expert_id,
            &ffn_act[..width],
            "zaya moe down",
            quant_q16,
            quant_scales,
        )?;
        for value in &mut out[..hidden] {
            *value *= weight;
        }
    } else {
        out[..hidden].fill(0.0);
    }
    let track_stacked = crate::taps::is_stacked_wanted(&block.experts.gate_up_name)
        || crate::taps::is_stacked_wanted(&block.experts.down_name);
    if track_stacked {
        for expert in 0..num_experts {
            if selected_expert == Some(expert) {
                continue;
            }
            let wants_gu =
                crate::taps::wants_stacked_off_route(&block.experts.gate_up_name, expert);
            let wants_dn = crate::taps::wants_stacked_off_route(&block.experts.down_name, expert);
            if !(wants_gu || wants_dn) {
                continue;
            }
            let _tier = crate::taps::OffRoute::begin();
            crate::taps::record_stacked(&block.experts.gate_up_name, expert, x);
            if wants_dn {
                stacked_matvec(
                    &mut expert_gate_up[..2 * width],
                    &block.experts.gate_up,
                    expert,
                    x,
                    "zaya moe gate/up",
                    quant_q16,
                    quant_scales,
                )?;
                for (unit, dst) in ffn_act.iter_mut().enumerate().take(width) {
                    let (g, u) = block.experts.rows.gate_up_index(unit, width);
                    *dst = exact_silu(expert_gate_up[g]) * expert_gate_up[u];
                }
                crate::taps::record_stacked(&block.experts.down_name, expert, &ffn_act[..width]);
            }
        }
    }
    Ok(())
}

pub(crate) fn zaya_moe_layer(
    instance: &Instance,
    scratch: &mut Scratch,
    index: usize,
    eps: f32,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let Some(block) = &instance.layers[index].zaya_moe else {
        return Err(shape_error(
            &format!("layer {index} zaya_moe"),
            "missing ZAYA MoE block",
        ));
    };
    let Scratch {
        norm,
        norm2,
        ffn_act,
        quant_q16,
        quant_scales,
        zaya,
        ..
    } = scratch;
    zaya_moe_step(
        &mut norm2[..hidden],
        block,
        &norm[..hidden],
        eps,
        &mut zaya.router_state,
        &mut zaya.router_tmp1,
        &mut zaya.router_tmp2,
        &mut zaya.router_logits,
        &mut zaya.expert_gate_up,
        ffn_act,
        quant_q16,
        quant_scales,
    )
}
