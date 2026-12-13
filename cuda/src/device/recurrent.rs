//! Short-conv and DeltaNet recurrent blocks.

use super::*;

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
    if conv.exact {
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
    matvec_selected(
        cuda,
        blas,
        mode,
        &conv.out_proj,
        &mut scratch.proj,
        &scratch.sc_conv,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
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
            if let (Some((wa, ra, ca)), Some((wb, rb, cb))) =
                (dn.a_proj.bf16_matrix(), dn.b_proj.bf16_matrix())
                && ca == cb
            {
                small_bf16_matvec2_f32(cuda, wa, &mut delta.a, ra, wb, &mut delta.b, rb, norm, ca)?;
            } else {
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &dn.a_proj,
                    &mut delta.a,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                )?;
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &dn.b_proj,
                    &mut delta.b,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                )?;
            }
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
                &dn.a_proj,
                &mut delta.a,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.b_proj,
                &mut delta.b,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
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
    let o_ready = (mode == Int8Decode::Fast
        && (dn.num_value_heads == 1 || dn.head_value_dim.is_multiple_of(32))
        && dn.num_value_heads * dn.head_value_dim == dn.out_proj.cols
        && quantised_width(&dn.out_proj) == Some(dn.out_proj.cols))
    .then_some(dn.out_proj.cols);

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

    // Write the normed, gated output into `delta.v` (dead after
    // `deltanet_recurrent`) so `out` and `y` remain distinct for `__restrict__`.
    rmsnorm_gated_heads_quant(
        cuda,
        &mut delta.v,
        &delta.out,
        &delta.z,
        &dn.norm,
        eps,
        dn.head_value_dim,
        dn.num_value_heads,
        true,
        dn.output_gate == GateActivation::Sigmoid,
        o_ready.map(|cols| QuantTarget {
            xq: x_quant,
            xs: x_scale,
            cols,
        }),
    )?;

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
