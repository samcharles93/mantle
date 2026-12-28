//! Short-conv, DeltaNet and Mamba recurrent layer stages.

use super::{
    ForwardError, Scratch, matvec, matvec_group, shape_error, weights_share_group_backend,
};

use mantle_kernels::parallel;
use mantle_ops::activations::{exact_silu, exact_softplus, sigmoid, silu, softplus};
use mantle_ops::fastmath::{fast_exp, silu_vec};
use mantle_ops::norm::rms_norm;
use rayon::prelude::*;

use crate::runtime::{ConvKernel, DeltaNetLayer, GateActivation, Instance, Weight};

/// One token of a layer's recurrent short-conv block, with the weights and
/// recurrent state passed through to [`short_conv_token`].
pub(super) fn short_conv(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let layer = &mut instance.layers[index];
    let Some(conv) = layer.short_conv.as_mut() else {
        return Err(shape_error(
            &format!("layer {index}"),
            "recurrent layer has no short-conv weights",
        ));
    };
    let Scratch {
        norm,
        sc_proj,
        sc_bx,
        sc_conv,
        attn_proj,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    short_conv_token(
        &mut attn_proj[..hidden],
        &norm[..hidden],
        &conv.in_proj,
        &conv.out_proj,
        &conv.kernel,
        &mut conv.state,
        ShortConvScratch {
            proj: &mut sc_proj[..3 * hidden],
            gated: &mut sc_bx[..hidden],
            conv: &mut sc_conv[..hidden],
            quant_q16,
            quant_scales,
        },
    )
}

// ---------------------------------------------------------------------------
// FFN block
// ---------------------------------------------------------------------------

/// Qwen3.5 gated linear-attention (DeltaNet) block for one token step.
///
/// The recurrent state and the conv state live on the layer, so `reset` must
/// zero them for a new sequence.
pub(super) fn delta_net(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let label = format!("layer {index} delta");

    let dl = instance.layers[index]
        .delta_net
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing delta weights"))?;
    let value_heads = dl.num_value_heads;
    let value_dim = dl.value_dim;
    let conv_dim = 2 * dl.key_dim + value_dim;

    let Scratch {
        norm,
        delta_qkv,
        delta_conv,
        delta_a,
        delta_b,
        delta_z,
        delta_out,
        delta_head,
        attn_proj,
        quant_q16,
        quant_scales,
        ..
    } = scratch;

    if hidden > norm.len()
        || hidden > attn_proj.len()
        || conv_dim > delta_qkv.len()
        || value_heads > delta_a.len()
        || value_heads > delta_b.len()
        || value_dim > delta_z.len()
        || value_dim > delta_out.len()
    {
        return Err(shape_error(
            &label,
            "delta scratch shorter than the layer widths",
        ));
    }

    project_deltanet_inputs(
        &mut delta_qkv[..conv_dim],
        &mut delta_a[..value_heads],
        &mut delta_b[..value_heads],
        &mut delta_z[..value_dim],
        &dl.qkv_proj,
        &dl.a_proj,
        &dl.b_proj,
        &dl.z_proj,
        &norm[..hidden],
        quant_q16,
        quant_scales,
    )?;
    delta_net_mix(
        dl,
        eps,
        DeltaRow {
            qkv: &delta_qkv[..conv_dim],
            a: &delta_a[..value_heads],
            b: &delta_b[..value_heads],
            z: &delta_z[..value_dim],
        },
        delta_conv,
        delta_head,
        &mut delta_out[..value_dim],
    )
    .map_err(|message| shape_error(&label, message))?;

    // The out projection consumes the whole value vector.
    matvec(
        &mut attn_proj[..hidden],
        &dl.out_proj,
        &delta_out[..value_dim],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

/// One token's Gated DeltaNet input projections: `qkv` is the flat
/// `[Q_all | K_all | V_all]` row, `a` and `b` one value per value head, `z`
/// the output gate.
pub(crate) struct DeltaRow<'a> {
    pub(crate) qkv: &'a [f32],
    pub(crate) a: &'a [f32],
    pub(crate) b: &'a [f32],
    pub(crate) z: &'a [f32],
}

/// Head geometry and the derived per-head constants shared by the token and
/// batched DeltaNet mix paths.
#[derive(Clone, Copy)]
struct DeltaNetShape {
    value_heads: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    state_per_head: usize,
    group: usize,
    scale: f32,
}

impl DeltaNetShape {
    fn from_layer(dl: &DeltaNetLayer) -> Result<Self, &'static str> {
        let key_heads = dl.num_key_heads;
        let value_heads = dl.num_value_heads;
        let head_key_dim = dl.head_key_dim;
        let head_value_dim = dl.head_value_dim;
        let key_dim = dl.key_dim;
        let value_dim = dl.value_dim;
        if head_key_dim == 0 || head_value_dim == 0 || key_heads == 0 || value_heads == 0 {
            return Err("zero delta head dimension");
        }
        Ok(Self {
            value_heads,
            head_key_dim,
            head_value_dim,
            key_dim,
            value_dim,
            conv_dim: 2 * key_dim + value_dim,
            state_per_head: head_key_dim * head_value_dim,
            group: if value_heads > key_heads {
                value_heads / key_heads
            } else {
                1
            },
            scale: (1.0f64 / (head_key_dim as f64).sqrt()) as f32,
        })
    }

    /// The key head shared by value head `hv`.
    fn key_head(self, hv: usize) -> usize {
        if self.group > 1 { hv / self.group } else { hv }
    }
}

/// Shared DeltaNet conv, SiLU and per-key-head L2 norm prelude. Both the token
/// and batched paths call it so their activated `qkv` rows are bit-identical.
fn delta_net_conv_prelude(
    conv: &mut [f32],
    qkv_row: &[f32],
    kernel: &ConvKernel,
    conv_state: &mut [f32],
    key_dim: usize,
    head_key_dim: usize,
) {
    depthwise_conv(conv, qkv_row, kernel, None, conv_state);
    for value in conv.iter_mut() {
        *value = silu(*value);
    }
    // Normalised once per key head, before the value heads that share it: the
    // epsilon makes the normalisation not quite idempotent, so a second pass
    // moves a short key.
    for head in conv[..2 * key_dim].chunks_exact_mut(head_key_dim) {
        l2_norm_in_place(head);
    }
}

/// Scratch space for one head's RMSNorm source, kept on the stack when the
/// value width fits so the per-token path does not allocate.
const HEAD_TMP_STACK_LEN: usize = 256;

fn head_tmp<'a>(
    stack: &'a mut [f32; HEAD_TMP_STACK_LEN],
    heap: &'a mut Vec<f32>,
    head_value_dim: usize,
) -> &'a mut [f32] {
    if head_value_dim <= stack.len() {
        &mut stack[..head_value_dim]
    } else {
        heap.resize(head_value_dim, 0.0);
        &mut heap[..]
    }
}

/// One value head's delta-rule step, read-out and gated norm. Shared so the
/// token loop and the per-head batch loop evaluate identical arithmetic.
struct DeltaHeadUpdate<'a> {
    state: &'a mut [f32],
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    z: &'a [f32],
    out: &'a mut [f32],
    tmp: &'a mut [f32],
    a_value: f32,
    b_value: f32,
    a_exp: f32,
    dt_bias: f32,
    head_key_dim: usize,
    head_value_dim: usize,
    norm: &'a [f32],
    eps: f32,
    output_gate: GateActivation,
    scale: f32,
}

fn delta_net_head_update(update: DeltaHeadUpdate<'_>) {
    let DeltaHeadUpdate {
        state,
        q,
        k,
        v,
        z,
        out,
        tmp,
        a_value,
        b_value,
        a_exp,
        dt_bias,
        head_key_dim,
        head_value_dim,
        norm,
        eps,
        output_gate,
        scale,
    } = update;
    let g = -a_exp * softplus(a_value + dt_bias);
    let beta = sigmoid(b_value);
    let decay = fast_exp(g);
    mantle_kernels::f32::delta_net_head_step(
        state,
        q,
        k,
        v,
        out,
        head_key_dim,
        head_value_dim,
        decay,
        beta,
        scale,
    );
    norm_and_gate_head(out, tmp, z, norm, eps, output_gate);
}

/// One token's Gated DeltaNet mix after its input projections: the causal
/// conv and SiLU, then each value head's decayed delta-rule update, read-out,
/// norm and gate into `out`, advancing the layer's conv and recurrent state.
/// The token and batched paths both run it, so a batch matches the token path
/// wherever their projections agree. `conv` needs the `[Q|K|V]` width and
/// `head` the value head width.
pub(crate) fn delta_net_mix(
    dl: &mut DeltaNetLayer,
    eps: f32,
    row: DeltaRow<'_>,
    conv: &mut [f32],
    head: &mut [f32],
    out: &mut [f32],
) -> Result<(), &'static str> {
    let shape = DeltaNetShape::from_layer(dl)?;
    let DeltaNetShape {
        value_heads,
        head_key_dim,
        head_value_dim,
        key_dim,
        value_dim,
        conv_dim,
        state_per_head,
        scale,
        ..
    } = shape;
    if row.qkv.len() < conv_dim
        || row.a.len() < value_heads
        || row.b.len() < value_heads
        || row.z.len() < value_dim
        || conv.len() < conv_dim
        || head.len() < head_value_dim
        || out.len() < value_dim
        || dl.recurrent_state.len() < value_heads * state_per_head
    {
        return Err("delta scratch shorter than the layer widths");
    }

    let conv = &mut conv[..conv_dim];
    delta_net_conv_prelude(
        conv,
        &row.qkv[..conv_dim],
        &dl.conv,
        &mut dl.conv_state,
        key_dim,
        head_key_dim,
    );

    // Flat contiguous split `[Q_all | K_all | V_all]`.
    let (qk, v_all) = conv.split_at_mut(2 * key_dim);
    let (q_all, k_all) = qk.split_at(key_dim);

    let a_log = &dl.a_log.values;
    let dt_bias = &dl.dt_bias.values;
    let norm_values = &dl.norm.values;
    let output_gate = dl.output_gate;
    let run_head = |hv: usize, state: &mut [f32], out_head: &mut [f32], tmp: &mut [f32]| {
        let hk = shape.key_head(hv);
        let q_head = &q_all[hk * head_key_dim..(hk + 1) * head_key_dim];
        let k_head = &k_all[hk * head_key_dim..(hk + 1) * head_key_dim];
        let v_head = &v_all[hv * head_value_dim..(hv + 1) * head_value_dim];
        let z_head = &row.z[hv * head_value_dim..(hv + 1) * head_value_dim];
        delta_net_head_update(DeltaHeadUpdate {
            state,
            q: q_head,
            k: k_head,
            v: v_head,
            z: z_head,
            out: out_head,
            tmp,
            a_value: row.a[hv],
            b_value: row.b[hv],
            a_exp: fast_exp(a_log[hv]),
            dt_bias: dt_bias[hv],
            head_key_dim,
            head_value_dim,
            norm: norm_values,
            eps,
            output_gate,
            scale,
        });
    };

    if value_heads >= 4 && state_per_head >= 1024 {
        parallel::init();
        dl.recurrent_state[..value_heads * state_per_head]
            .par_chunks_exact_mut(state_per_head)
            .zip(out[..value_dim].par_chunks_exact_mut(head_value_dim))
            .enumerate()
            .for_each(|(hv, (state, out_head))| {
                let mut stack_tmp = [0.0f32; HEAD_TMP_STACK_LEN];
                let mut heap_tmp = Vec::new();
                let tmp = head_tmp(&mut stack_tmp, &mut heap_tmp, head_value_dim);
                run_head(hv, state, out_head, tmp);
            });
    } else {
        for hv in 0..value_heads {
            let out_start = hv * head_value_dim;
            let state_start = hv * state_per_head;
            run_head(
                hv,
                &mut dl.recurrent_state[state_start..state_start + state_per_head],
                &mut out[out_start..out_start + head_value_dim],
                &mut head[..head_value_dim],
            );
        }
    }
    Ok(())
}

/// Batched prefill variant of [`delta_net_mix`]: runs causal conv + SiLU + L2
/// norm across tokens in place on `qkv`, then iterates heads in parallel with
/// tokens inside each head so every head's `head_key_dim x head_value_dim`
/// recurrent state stays hot in L2 across the whole batch. Bit-identical to
/// calling [`delta_net_mix`] for each token `0..n`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_net_mix_prefill_batch(
    dl: &mut DeltaNetLayer,
    eps: f32,
    qkv: &mut [f32],
    a: &[f32],
    b: &[f32],
    z: &[f32],
    conv_tmp: &mut [f32],
    out: &mut [f32],
    n: usize,
) -> Result<(), &'static str> {
    let shape = DeltaNetShape::from_layer(dl)?;
    let DeltaNetShape {
        value_heads,
        head_key_dim,
        head_value_dim,
        key_dim,
        value_dim,
        conv_dim,
        state_per_head,
        scale,
        ..
    } = shape;
    if qkv.len() < n * conv_dim
        || a.len() < n * value_heads
        || b.len() < n * value_heads
        || z.len() < n * value_dim
        || conv_tmp.len() < conv_dim
        || out.len() < n * value_dim
        || dl.recurrent_state.len() < value_heads * state_per_head
    {
        return Err("delta scratch shorter than the layer widths");
    }

    // Sequential conv + SiLU + per-key-head L2 norm over rows, storing the
    // normalized `[Q | K | V]` back into `qkv` in place.
    let conv_buf = &mut conv_tmp[..conv_dim];
    for r in 0..n {
        let row_qkv = &mut qkv[r * conv_dim..(r + 1) * conv_dim];
        delta_net_conv_prelude(
            conv_buf,
            row_qkv,
            &dl.conv,
            &mut dl.conv_state,
            key_dim,
            head_key_dim,
        );
        row_qkv.copy_from_slice(conv_buf);
    }

    let a_log = &dl.a_log.values;
    let dt_bias = &dl.dt_bias.values;
    let norm_values = &dl.norm.values;
    let output_gate = dl.output_gate;
    let qkv_ro: &[f32] = &qkv[..n * conv_dim];

    // Parallel over value heads, sequential over tokens inside each head so
    // each head's 64 KiB state stays L2-resident across all `n` tokens.
    parallel::init();
    let per_head_stride = n * head_value_dim;
    let mut head_major = vec![0.0f32; value_heads * per_head_stride];
    dl.recurrent_state[..value_heads * state_per_head]
        .par_chunks_exact_mut(state_per_head)
        .zip(head_major.par_chunks_exact_mut(per_head_stride))
        .enumerate()
        .for_each(|(hv, (state, hv_out))| {
            let hk = shape.key_head(hv);
            let mut stack_tmp = [0.0f32; HEAD_TMP_STACK_LEN];
            let mut heap_tmp = Vec::new();
            let tmp = head_tmp(&mut stack_tmp, &mut heap_tmp, head_value_dim);
            let a_exp = fast_exp(a_log[hv]);
            let dt = dt_bias[hv];
            for r in 0..n {
                let qkv_r = &qkv_ro[r * conv_dim..(r + 1) * conv_dim];
                let q_head = &qkv_r[hk * head_key_dim..(hk + 1) * head_key_dim];
                let k_head = &qkv_r[key_dim + hk * head_key_dim..key_dim + (hk + 1) * head_key_dim];
                let v_head = &qkv_r
                    [2 * key_dim + hv * head_value_dim..2 * key_dim + (hv + 1) * head_value_dim];
                let z_head = &z[r * value_dim + hv * head_value_dim
                    ..r * value_dim + (hv + 1) * head_value_dim];
                let out_head = &mut hv_out[r * head_value_dim..(r + 1) * head_value_dim];
                delta_net_head_update(DeltaHeadUpdate {
                    state: &mut *state,
                    q: q_head,
                    k: k_head,
                    v: v_head,
                    z: z_head,
                    out: out_head,
                    tmp: &mut *tmp,
                    a_value: a[r * value_heads + hv],
                    b_value: b[r * value_heads + hv],
                    a_exp,
                    dt_bias: dt,
                    head_key_dim,
                    head_value_dim,
                    norm: norm_values,
                    eps,
                    output_gate,
                    scale,
                });
            }
        });

    for r in 0..n {
        let row_out = &mut out[r * value_dim..(r + 1) * value_dim];
        for hv in 0..value_heads {
            let src = &head_major[hv * per_head_stride + r * head_value_dim
                ..hv * per_head_stride + (r + 1) * head_value_dim];
            row_out[hv * head_value_dim..(hv + 1) * head_value_dim].copy_from_slice(src);
        }
    }
    Ok(())
}

/// Gated RMSNorm for the `mamba_rms_norm` variant. Reads `dst` through `tmp`
/// because the norm's reduction runs before the scale is applied.
pub(super) fn rms_norm_gated(
    dst: &mut [f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    norm_before_gate: bool,
    tmp: &mut [f32],
) {
    let n = dst.len().min(gate.len()).min(tmp.len());
    if norm_before_gate {
        tmp[..n].copy_from_slice(&dst[..n]);
        rms_norm(&mut dst[..n], &tmp[..n], weight, eps);
        for i in 0..n {
            dst[i] *= exact_silu(gate[i]);
        }
    } else {
        for i in 0..n {
            tmp[i] = dst[i] * exact_silu(gate[i]);
        }
        rms_norm(&mut dst[..n], &tmp[..n], weight, eps);
    }
}

/// One DeltaNet value head's output: RMS-normalised (through `tmp`, so source
/// and destination do not alias), then multiplied by the gate on `z`
/// (`norm_before_gate = true`).
pub(super) fn norm_and_gate_head(
    out: &mut [f32],
    tmp: &mut [f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    gate: GateActivation,
) {
    tmp.copy_from_slice(out);
    rms_norm(out, tmp, norm, eps);
    for (value, &z) in out.iter_mut().zip(z) {
        *value *= gate.apply(z);
    }
}

/// Mamba-2 block for one token step.
///
/// Input projection, depthwise conv with state, SiLU, the SSM scan, the gate multiply (or gated
/// RMS norm), and the output projection. The scan's per-head, per-channel order
/// and its state layout are load-bearing for bit parity.
pub(super) fn mamba(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let ssm_in = instance.config.ssm_in_multiplier;
    let ssm_out = instance.config.ssm_out_multiplier;
    let rms_norm_enabled = instance.config.mamba_rms_norm;
    let norm_before_gate = instance.config.mamba_norm_before_gate;
    let label = format!("layer {index} mamba");

    let layer = &mut instance.layers[index];
    let ml = layer
        .mamba
        .as_mut()
        .ok_or_else(|| shape_error(&label, "missing Mamba weights"))?;
    let inner = ml.inner;
    let head_count = ml.head_count;
    let head_dim = ml.head_dim;
    let d_state = ml.d_state;
    let groups = ml.groups;
    let group_size = ml.group_size;
    let conv_channels = ml.conv_channels;
    let groups_dstate = groups
        .checked_mul(d_state)
        .ok_or_else(|| shape_error(&label, "group state size overflow"))?;
    let d_in_proj = inner
        .checked_mul(2)
        .and_then(|v| v.checked_add(2 * groups_dstate))
        .and_then(|v| v.checked_add(head_count))
        .ok_or_else(|| shape_error(&label, "in-projection size overflow"))?;

    // Split the immutable weights from the mutable recurrent state so one layer
    // can be read and advanced in the same scope.
    let in_proj = &ml.in_proj;
    let out_proj = &ml.out_proj;
    let conv = &ml.conv;
    let a_log = ml.a_log.values.as_slice();
    let d_vec = ml.d.values.as_slice();
    let dt_bias = ml.dt_bias.values.as_slice();
    let norm_values = ml.norm.as_ref().map(|norm| norm.values.as_slice());
    let conv_bias = ml.conv_bias.as_ref().map(|bias| bias.values.as_slice());
    let conv_state = &mut ml.conv_state;
    let ssm_state = &mut ml.ssm_state;

    let Scratch {
        norm,
        mamba_in,
        mamba_proj,
        mamba_conv,
        mamba_z,
        mamba_x,
        mamba_b,
        mamba_c,
        mamba_dt,
        mamba_y,
        mamba_out,
        quant_q16,
        quant_scales,
        ..
    } = scratch;

    if hidden > norm.len()
        || hidden > mamba_in.len()
        || hidden > mamba_out.len()
        || d_in_proj > mamba_proj.len()
        || conv_channels > mamba_conv.len()
        || conv_channels > mamba_x.len()
        || inner > mamba_x.len()
        || inner > mamba_z.len()
        || inner > mamba_y.len()
        || groups_dstate > mamba_b.len()
        || groups_dstate > mamba_c.len()
        || head_count > mamba_dt.len()
    {
        return Err(shape_error(
            &label,
            "scratch buffers are shorter than the block widths",
        ));
    }
    let want_conv_state = (conv.cols.saturating_sub(1))
        .checked_mul(conv_channels)
        .ok_or_else(|| shape_error(&label, "conv state size overflow"))?;
    if conv_state.len() < want_conv_state {
        return Err(shape_error(
            &label,
            format!(
                "conv state has {} values, want {want_conv_state}",
                conv_state.len()
            ),
        ));
    }
    let want_ssm_state = head_count
        .checked_mul(head_dim)
        .and_then(|n| n.checked_mul(d_state))
        .ok_or_else(|| shape_error(&label, "ssm state size overflow"))?;
    if ssm_state.len() < want_ssm_state {
        return Err(shape_error(
            &label,
            format!(
                "ssm state has {} values, want {want_ssm_state}",
                ssm_state.len()
            ),
        ));
    }

    let scale_in = ssm_in != 0.0 && ssm_in != 1.0;
    let input: &[f32] = if scale_in {
        for i in 0..hidden {
            mamba_in[i] = norm[i] * ssm_in;
        }
        &mamba_in[..hidden]
    } else {
        &norm[..hidden]
    };
    matvec(
        &mut mamba_proj[..d_in_proj],
        in_proj,
        input,
        quant_q16,
        quant_scales,
    )?;

    // MuP scales the raw projections, not the activated convolution result.
    let mut start = 0;
    for (width, scale) in [inner, inner, groups_dstate, groups_dstate, head_count]
        .into_iter()
        .zip(ml.controls.projection)
    {
        if scale != 1.0 {
            for value in &mut mamba_proj[start..start + width] {
                *value *= scale;
            }
        }
        start += width;
    }
    // `[z | conv_input | dt]`.
    mamba_z[..inner].copy_from_slice(&mamba_proj[..inner]);
    mamba_x[..conv_channels].copy_from_slice(&mamba_proj[inner..inner + conv_channels]);
    mamba_dt[..head_count]
        .copy_from_slice(&mamba_proj[inner + conv_channels..inner + conv_channels + head_count]);

    depthwise_conv(
        &mut mamba_conv[..conv_channels],
        &mamba_x[..conv_channels],
        conv,
        conv_bias,
        conv_state,
    );
    // SiLU over the conv output, vectorised in whole eight-lane chunks with a
    // scalar tail.
    silu_vec(&mut mamba_x[..conv_channels], &mamba_conv[..conv_channels]);

    // `[x | B | C]` from the activated conv output.
    mamba_b[..groups_dstate].copy_from_slice(&mamba_x[inner..inner + groups_dstate]);
    mamba_c[..groups_dstate]
        .copy_from_slice(&mamba_x[inner + groups_dstate..inner + 2 * groups_dstate]);

    for h in 0..head_count {
        // Both hybrids have an unbounded inference time step. The min/max
        // used to initialize dt_bias are not runtime clipping limits.
        mamba_dt[h] = exact_softplus(mamba_dt[h] + dt_bias[h]);
    }

    // `mambaScan`: the state layout is `(head * head_dim + channel) * d_state`.
    let x_inner = &mamba_x[..inner];
    for h in 0..head_count {
        let group = h / group_size;
        let a = -a_log[h].exp();
        let dt_h = mamba_dt[h];
        let d_a = (a * dt_h).exp();
        let b_group = &mamba_b[group * d_state..(group + 1) * d_state];
        let c_group = &mamba_c[group * d_state..(group + 1) * d_state];
        for p in 0..head_dim {
            let xhp = x_inner[h * head_dim + p];
            let state_base = (h * head_dim + p) * d_state;
            let mut sum = 0.0f32;
            for n in 0..d_state {
                let idx = state_base + n;
                // Evaluate `state * dA + dt * B[n] * x` without fusing the FMA.
                ssm_state[idx] = ssm_state[idx] * d_a + dt_h * b_group[n] * xhp;
                sum += c_group[n] * ssm_state[idx];
            }
            mamba_y[h * head_dim + p] = sum + d_vec[h] * xhp;
        }
    }

    if rms_norm_enabled && let Some(weight) = norm_values {
        let width = inner / ml.controls.norm_groups;
        for start in (0..inner).step_by(width) {
            let range = start..start + width;
            rms_norm_gated(
                &mut mamba_y[range.clone()],
                &mamba_z[range.clone()],
                &weight[range],
                eps,
                norm_before_gate,
                &mut mamba_x[..width],
            );
        }
    } else {
        // `y[i] *= silu(z[i])`, vectorised in 8-lane chunks.
        silu_vec(&mut mamba_x[..inner], &mamba_z[..inner]);
        for i in 0..inner {
            mamba_y[i] *= mamba_x[i];
        }
    }

    matvec(
        &mut mamba_out[..hidden],
        out_proj,
        &mamba_y[..inner],
        quant_q16,
        quant_scales,
    )?;
    if ssm_out != 0.0 && ssm_out != 1.0 {
        for value in &mut mamba_out[..hidden] {
            *value *= ssm_out;
        }
    }
    Ok(())
}

/// Shared depthwise convolution for Mamba, DeltaNet, and Dory 2.0 GDP.
pub(crate) fn depthwise_conv(
    out: &mut [f32],
    input: &[f32],
    kernel: &crate::runtime::ConvKernel,
    bias: Option<&[f32]>,
    state: &mut [f32],
) {
    let kernel_len = kernel.cols;
    let channels = kernel.rows;
    if kernel_len == 0 || channels == 0 || out.len() < channels || input.len() < channels {
        return;
    }
    for channel in 0..channels {
        let row = kernel.row(channel);
        let mut sum = bias
            .filter(|b| b.len() == channels)
            .map_or(0.0, |b| b[channel]);
        for k in 0..kernel_len - 1 {
            sum += row[k] * state[k * channels + channel];
        }
        sum += row[kernel_len - 1] * input[channel];
        out[channel] = sum;
    }
    if kernel_len > 1 {
        if kernel_len == 2 {
            state[..channels].copy_from_slice(&input[..channels]);
        } else {
            state.copy_within(channels..(kernel_len - 1) * channels, 0);
            state[(kernel_len - 2) * channels..(kernel_len - 1) * channels]
                .copy_from_slice(&input[..channels]);
        }
    }
}

/// In-place L2 normalisation for DeltaNet.
pub(super) fn l2_norm_in_place(x: &mut [f32]) {
    let mut sum = 0.0f32;
    for value in x.iter() {
        sum += value * value;
    }
    let scale = (1.0f64 / ((sum + 1e-6) as f64).sqrt()) as f32;
    for value in x.iter_mut() {
        *value *= scale;
    }
}

/// The working buffers one [`short_conv_token`] call writes into.
pub(crate) struct ShortConvScratch<'a> {
    /// The in-projection row, `[3 * channels]`.
    pub(crate) proj: &'a mut [f32],
    /// The gated convolution input, `[channels]`.
    pub(crate) gated: &'a mut [f32],
    /// The convolution output, reused as the out-projection input, `[channels]`.
    pub(crate) conv: &'a mut [f32],
    pub(crate) quant_q16: &'a mut [i16],
    pub(crate) quant_scales: &'a mut [f32],
}

/// One position of an LFM2/LFM3 short-conv block: the in-projection of an
/// already normed input, the gated causal depthwise convolution, the gate the
/// third chunk supplies, and the out-projection.
///
/// `state` is the recurrent gated-convolution input, `(kernel - 1) * channels`
/// oldest first, and it must be zero at the start of a sequence. A caller with
/// the whole sequence runs every token through it in order from a zeroed state,
/// which is the same arithmetic as holding the gated inputs.
///
/// The operation order is load-bearing: in-projection, `b * xg`, the
/// convolution accumulating taps in stored order with separate multiply and
/// add, the state shift-append, `c * conv`, then the out-projection.
pub(crate) fn short_conv_token(
    dst: &mut [f32],
    x: &[f32],
    in_proj: &Weight,
    out_proj: &Weight,
    kernel: &ConvKernel,
    state: &mut [f32],
    buffers: ShortConvScratch<'_>,
) -> Result<(), ForwardError> {
    let channels = kernel.rows;
    let kernel_len = kernel.cols;
    if kernel_len == 0 || channels == 0 {
        return Err(shape_error(
            &kernel.name,
            format!("short-conv kernel is [{channels}, {kernel_len}]"),
        ));
    }
    let state_len = (kernel_len - 1) * channels;
    if x.len() < channels || dst.len() < channels {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv input {} and output {} need {channels} channels",
                x.len(),
                dst.len()
            ),
        ));
    }
    if state.len() < state_len {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv state has {} values, want {state_len}",
                state.len()
            ),
        ));
    }
    let ShortConvScratch {
        proj,
        gated,
        conv,
        quant_q16,
        quant_scales,
    } = buffers;
    if proj.len() < 3 * channels || gated.len() < channels || conv.len() < channels {
        return Err(shape_error(
            &kernel.name,
            format!(
                "short-conv buffers hold {} / {} / {} values, want {} / {channels} / {channels}",
                proj.len(),
                gated.len(),
                conv.len(),
                3 * channels
            ),
        ));
    }
    let gated = &mut gated[..channels];
    let conv = &mut conv[..channels];
    let proj = &mut proj[..3 * channels];

    matvec(proj, in_proj, x, quant_q16, quant_scales)?;
    // The in-projection is [b | c | xg], each `channels` wide.
    for channel in 0..channels {
        gated[channel] = proj[channel] * proj[2 * channels + channel];
    }
    depthwise_conv(conv, gated, kernel, None, state);
    for channel in 0..channels {
        conv[channel] *= proj[channels + channel];
    }
    matvec(dst, out_proj, conv, quant_q16, quant_scales)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project_deltanet_inputs(
    delta_qkv: &mut [f32],
    delta_a: &mut [f32],
    delta_b: &mut [f32],
    delta_z: &mut [f32],
    qkv_proj: &Weight,
    a_proj: &Weight,
    b_proj: &Weight,
    z_proj: &Weight,
    x: &[f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    if weights_share_group_backend(&[qkv_proj, a_proj, b_proj, z_proj]).is_some() {
        matvec_group(
            [delta_qkv, delta_a, delta_b, delta_z],
            [qkv_proj, a_proj, b_proj, z_proj],
            x,
            quant_q16,
            quant_scales,
        )
    } else {
        matvec_group(
            [delta_qkv, delta_z],
            [qkv_proj, z_proj],
            x,
            quant_q16,
            quant_scales,
        )?;
        matvec_group(
            [delta_a, delta_b],
            [a_proj, b_proj],
            x,
            quant_q16,
            quant_scales,
        )
    }
}
