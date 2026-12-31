//! Short-conv and DeltaNet recurrent blocks.

use super::*;
use crate::{
    group_rmsnorm_gated, mamba_depthwise_conv, mamba_dt_softplus_clamp, mamba_scale_proj_rows,
    mamba_ssm_scan, silu_f32_in_place_n,
};

/// The short-conv block: `out_proj(c * conv(b * xg))`, with the conv state
/// carried on the layer. The kernel order matches `engine::forward::short_conv`.
pub(super) fn run_shortconv(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    conv: &mut DeviceShortConv,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &conv.in_proj,
        &mut scratch.sc_proj,
        &scratch.norm,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )?;
    let embd = conv.embd;
    let klen = conv.klen;
    let out_ready = (mode == Int8Decode::Fast
        && embd.is_multiple_of(32)
        && quantised_width(&conv.out_proj) == Some(embd))
    .then_some(embd);
    if let Some(cols) = out_ready {
        shortconv_depthwise_quant(
            cuda,
            &scratch.sc_proj,
            &conv.kernel,
            &mut conv.state,
            None,
            Some(QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            embd,
            klen,
            conv.exact,
        )?;
    } else if conv.exact {
        shortconv_depthwise_exact(
            cuda,
            &scratch.sc_proj,
            &conv.kernel,
            &mut conv.state,
            &mut scratch.sc_conv,
            embd,
            klen,
        )?;
    } else {
        shortconv_depthwise(
            cuda,
            &scratch.sc_proj,
            &conv.kernel,
            &mut conv.state,
            &mut scratch.sc_conv,
            embd,
            klen,
        )?;
    }
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &conv.out_proj,
        &mut scratch.proj,
        &scratch.sc_conv,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        out_ready,
    )?;
    Ok(())
}

/// Gated DeltaNet linear-attention block for one token step, mirroring
/// `engine::forward::delta_net`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_delta_net_graphed(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    dn: &mut DeviceDeltaNet,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let Some(graphs) = graphs else {
        return run_delta_net(cuda, blas, scratch, dn, eps, mode, ready);
    };
    let delta = scratch
        .delta
        .as_ref()
        .ok_or_else(|| unsupported("missing DeltaNet scratch buffers"))?;
    let key = DeltaNetGraphKey {
        recurrent_state: dn.recurrent_state.address(),
        conv_state: dn.conv_state.address(),
        norm: scratch.norm.address(),
        proj: scratch.proj.address(),
        x_quant: scratch.x_quant.address(),
        x_scale: scratch.x_scale.address(),
        bf16_act: scratch.bf16_act.address(),
        qkv: delta.qkv.address(),
        a: delta.a.address(),
        b: delta.b.address(),
        z: delta.z.address(),
        conv: delta.conv.address(),
        out: delta.out.address(),
        v: delta.v.address(),
        mode,
        ready,
    };
    graphs.run_delta_net(cuda, key, |cuda| {
        run_delta_net(cuda, blas, scratch, dn, eps, mode, ready)
    })
}

pub(super) fn run_delta_net(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    dn: &mut DeviceDeltaNet,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let Scratch {
        norm,
        proj,
        bf16_act,
        x_quant,
        x_scale,
        delta,
        ..
    } = scratch;
    let delta = delta
        .as_mut()
        .ok_or_else(|| unsupported("missing DeltaNet scratch buffers"))?;

    let mut qkv_z_ready = ready;
    if !try_dp4a_group(
        cuda,
        mode,
        &mut [
            (&dn.qkv_proj, &mut delta.qkv),
            (&dn.a_proj, &mut delta.a),
            (&dn.b_proj, &mut delta.b),
            (&dn.z_proj, &mut delta.z),
        ],
        norm,
        x_quant,
        x_scale,
        qkv_z_ready,
    )? {
        if try_dp4a_group(
            cuda,
            mode,
            &mut [(&dn.qkv_proj, &mut delta.qkv), (&dn.z_proj, &mut delta.z)],
            norm,
            x_quant,
            x_scale,
            qkv_z_ready,
        )? {
            project_deltanet_ab_decode(
                cuda,
                blas,
                mode,
                &dn.a_proj,
                &mut delta.a,
                &dn.b_proj,
                &mut delta.b,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                None,
            )?;
        } else {
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.qkv_proj,
                &mut delta.qkv,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            if mode == Int8Decode::Fast && quantised_width(&dn.qkv_proj) == Some(dn.qkv_proj.cols) {
                qkv_z_ready = Some(dn.qkv_proj.cols);
            }
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.z_proj,
                &mut delta.z,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            project_deltanet_ab_decode(
                cuda,
                blas,
                mode,
                &dn.a_proj,
                &mut delta.a,
                &dn.b_proj,
                &mut delta.b,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
        }
    }

    deltanet_conv_silu_batch(
        cuda,
        &delta.qkv,
        &dn.conv_kernel,
        &mut dn.conv_state,
        &mut delta.conv,
        1,
        dn.conv_dim,
        dn.conv_klen,
    )?;

    let scale = (1.0f64 / (dn.head_key_dim as f64).sqrt()) as f32;
    let group_size = if dn.num_key_heads > 0 && dn.num_value_heads > dn.num_key_heads {
        dn.num_value_heads / dn.num_key_heads
    } else {
        1
    };
    let out_cols_match =
        mode == Int8Decode::Fast && dn.num_value_heads * dn.head_value_dim == dn.out_proj.cols;
    let out_rht64 = (out_cols_match && dn.head_key_dim == 128 && dn.head_value_dim == 128)
        .then(|| dn.out_proj.raw_table())
        .flatten()
        .filter(|(_, _, bpr, format)| {
            format.wants_rht64() && *bpr == dn.out_proj.cols.div_ceil(32)
        });
    let o_ready = (out_cols_match
        && (dn.num_value_heads == 1 || dn.head_value_dim.is_multiple_of(32))
        && (quantised_width(&dn.out_proj) == Some(dn.out_proj.cols) || out_rht64.is_some()))
    .then_some(dn.out_proj.cols);

    let sigmoid_gate = dn.output_gate == GateActivation::Sigmoid;
    if dn.head_key_dim == 128 && dn.head_value_dim == 128 {
        // One launch for the recurrence, the per-head gated norm and the
        // `out_proj` activation quantise (including block-64 RHT for tc2/tc3),
        // instead of a 512-CTA recurrence that rereads Q and K per column tile
        // followed by a separate norm.
        deltanet_step_gated_quant(
            cuda,
            &mut dn.recurrent_state,
            &delta.conv,
            &dn.a_log,
            &delta.a,
            &delta.b,
            &dn.dt_bias,
            &delta.z,
            &dn.norm,
            o_ready.is_none().then_some(&mut delta.v),
            o_ready.map(|cols| QuantTarget {
                xq: x_quant,
                xs: x_scale,
                cols,
            }),
            scale,
            eps,
            dn.head_key_dim,
            dn.head_value_dim,
            dn.num_value_heads,
            dn.num_key_heads,
            group_size,
            true,
            sigmoid_gate,
            out_rht64.is_some(),
        )?;
    } else {
        deltanet_prefill_batch(
            cuda,
            &mut dn.recurrent_state,
            &delta.conv,
            &dn.a_log,
            &delta.a,
            &delta.b,
            &dn.dt_bias,
            &mut delta.out,
            scale,
            1,
            dn.head_key_dim,
            dn.head_value_dim,
            dn.num_value_heads,
            dn.num_key_heads,
            group_size,
        )?;

        // Skip writing `delta.v` when `out_proj` consumes the pre-quantized int8 blocks directly.
        rmsnorm_gated_heads_quant_opt(
            cuda,
            o_ready.is_none().then_some(&mut delta.v),
            &delta.out,
            &delta.z,
            &dn.norm,
            eps,
            dn.head_value_dim,
            dn.num_value_heads,
            true,
            sigmoid_gate,
            o_ready.map(|cols| QuantTarget {
                xq: x_quant,
                xs: x_scale,
                cols,
            }),
        )?;
    }

    if let Some((q, scales, bpr, format)) = out_rht64 {
        quant_decode_table_dp4a_multi(
            cuda,
            &mut [QuantTableSegment {
                q,
                scales,
                format,
                y: proj,
                rows: dn.out_proj.rows,
            }],
            x_quant,
            x_scale,
            dn.out_proj.cols,
            bpr,
        )?;
    } else {
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &dn.out_proj,
            proj,
            &delta.v,
            bf16_act,
            x_quant,
            x_scale,
            o_ready,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project_deltanet_ab_decode(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    a_proj: &Resident,
    a_out: &mut DeviceBuffer,
    b_proj: &Resident,
    b_out: &mut DeviceBuffer,
    norm: &DeviceBuffer,
    bf16_act: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    if let (Some((wa, ra, ca)), Some((wb, rb, cb))) = (a_proj.bf16_matrix(), b_proj.bf16_matrix())
        && ca == cb
    {
        small_bf16_matvec2_f32(cuda, wa, a_out, ra, wb, b_out, rb, norm, ca)?;
    } else if let (Some((wa, ra, ca)), Some((wb, rb, cb))) =
        (a_proj.f32_matrix(), b_proj.f32_matrix())
        && ca == cb
    {
        small_f32_matvec2_f32(cuda, wa, a_out, ra, wb, b_out, rb, norm, ca)?;
    } else if !try_dp4a_group(
        cuda,
        mode,
        &mut [(a_proj, a_out), (b_proj, b_out)],
        norm,
        x_quant,
        x_scale,
        ready,
    )? {
        matvec_selected_ready(
            cuda, blas, mode, a_proj, a_out, norm, bf16_act, x_quant, x_scale, ready,
        )?;
        matvec_selected_ready(
            cuda, blas, mode, b_proj, b_out, norm, bf16_act, x_quant, x_scale, ready,
        )?;
    }
    Ok(())
}

/// Whether the depthwise stage must use the host's non-contracting arithmetic.
/// The fast path requires both projections to be quantized; a dense projection
/// falls back to non-contracting host-equivalent arithmetic.
pub(super) fn shortconv_is_exact(conv: &mantle_engine::runtime::ShortConvLayer) -> bool {
    let quantized = |weight: &Weight| {
        matches!(
            weight,
            Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. }
        )
    };
    !(quantized(&conv.in_proj) && quantized(&conv.out_proj))
}

/// Falcon-H1 / Granite-MoE-Hybrid Mamba selective state-space block for one
/// token step, mirroring `engine::forward::recurrent::mamba`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_mamba(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    m: &mut DeviceMamba,
    cfg: MambaRuntimeConfig,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let Scratch {
        norm,
        mamba,
        bf16_act,
        x_quant,
        x_scale,
        ..
    } = scratch;
    let ms = mamba
        .as_mut()
        .ok_or_else(|| unsupported("missing Mamba scratch buffers"))?;

    let hidden = m.in_proj.cols;
    let inner = m.inner;
    let conv_channels = m.conv_channels;
    let head_count = m.head_count;
    let groups_dstate = m.groups * m.d_state;

    let (input_buf, in_ready): (&DeviceBuffer, Option<usize>) = if cfg.has_ssm_in_scale() {
        super::looped::copy_d2d(cuda, &ms.input, 0, norm, 0, hidden)?;
        scale_f32_in_place_n(cuda, &mut ms.input, cfg.ssm_in_scale, hidden)?;
        (&ms.input, None)
    } else {
        (norm, ready)
    };

    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &m.in_proj,
        &mut ms.proj,
        input_buf,
        bf16_act,
        x_quant,
        x_scale,
        in_ready,
    )?;

    mamba_scale_proj_rows(
        cuda,
        &mut ms.proj,
        1,
        m.d_in_proj,
        inner,
        groups_dstate,
        m.controls.projection,
    )?;

    // `[z (inner) | conv_in (conv_channels) | dt (head_count)]`.
    let conv_in = ms.proj.view(inner, conv_channels)?;
    mamba_depthwise_conv(
        cuda,
        &conv_in,
        &m.conv_kernel,
        m.conv_bias.as_ref(),
        &mut m.conv_state,
        &mut ms.conv_out,
        conv_channels,
        m.conv_klen,
    )?;
    silu_f32_in_place_n(cuda, &mut ms.conv_out, conv_channels)?;

    let mut dt_view = ms.proj.view(inner + conv_channels, head_count)?;
    // Both hybrids have an unbounded inference time step (`softplus(dt + dt_bias)`).
    mamba_dt_softplus_clamp(cuda, &mut dt_view, &m.dt_bias, 0.0, f32::INFINITY, 0.0)?;

    let x_view = ms.conv_out.view(0, inner)?;
    let b_view = ms.conv_out.view(inner, groups_dstate)?;
    let c_view = ms.conv_out.view(inner + groups_dstate, groups_dstate)?;
    mamba_ssm_scan(
        cuda,
        &x_view,
        &dt_view,
        &b_view,
        &c_view,
        &m.a_log,
        &m.d,
        &mut m.ssm_state,
        &mut ms.y,
        head_count,
        m.head_dim,
        m.d_state,
        m.group_size,
    )?;

    let z_view = ms.proj.view(0, inner)?;
    if cfg.rms_norm
        && let Some(weight) = &m.norm
    {
        let group_size = inner / m.controls.norm_groups;
        group_rmsnorm_gated(
            cuda,
            Some(&mut ms.y_gated),
            &ms.y,
            &z_view,
            weight,
            eps,
            group_size,
            m.controls.norm_groups,
            1,
            cfg.norm_before_gate,
            None,
        )?;
    } else {
        silu_mul_n(cuda, &mut ms.y_gated, &z_view, &ms.y, inner)?;
    }

    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &m.out_proj,
        &mut ms.out,
        &ms.y_gated,
        bf16_act,
        x_quant,
        x_scale,
        None,
    )?;
    if cfg.has_ssm_out_scale() {
        scale_f32_in_place_n(cuda, &mut ms.out, cfg.ssm_out_scale, hidden)?;
    }
    Ok(())
}
