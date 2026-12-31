//! NemoChonk / Mistral 5 (`mistral_large5`) CPU forward path.
//!
//! Executes the wide-residual multi-stream decoder with:
//! - Gated DeltaProduct (`M`) linear-attention blocks (reusing `gdp_step`),
//! - NoPE DSA sparse-MQA full-attention blocks (`*`) with `"F"` full, `"S"`
//!   shared, or `"D"` disabled per-token indexers,
//! - Dense clamped squared-ReLU FFNs (`-`),
//! - Latent shortcut MoE blocks (`E`) with parallel pre-mixer wide-residual
//!   shortcut reads, latent bottleneck experts, optional latent RMSNorm,
//!   score/logit-space router bias, and optional dense shared expert,
//! - Mixer-only blocks with no FFN (`FfnKind::None`).

use mantle_ops::activations::exact_sigmoid;
use mantle_ops::norm::rms_norm;

use super::{
    ForwardError, GdpDims, Scratch, check_mat, check_vec, gdp_step, matvec, quant_blocks_of,
    run_attention, shape_error, stacked_matvec, stacked_quant_blocks,
};
use crate::kv::AttnCache;
use crate::runtime::{
    DsaIndexer, DsaIndexerMode, Instance, LatentMoeExperts, LatentShortcutMoeLayer, Layer,
    Mistral5Config, Mistral5Ffn, Mistral5Layer, TraceSink, WideResidualConn,
};

/// Widest Mistral 5 scratch dimensions across all decoder blocks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mistral5Dims {
    pub(crate) streams: usize,
    pub(crate) max_latent: usize,
    pub(crate) max_experts: usize,
    pub(crate) max_top_k: usize,
    pub(crate) max_expert_hidden: usize,
    pub(crate) max_dsa_heads: usize,
    pub(crate) max_dsa_dim: usize,
}

/// Reusable scratch buffers for Mistral 5 CPU execution (empty for other models).
#[derive(Default)]
pub(crate) struct Mistral5Scratch {
    /// Wide residual streams, `[S * hidden]`.
    pub(crate) streams: Vec<f32>,
    /// Pre-mixer wide residual snapshot for shortcut MoE, `[S * hidden]`.
    pub(crate) pre_mixer_streams: Vec<f32>,
    /// Intermediate wide-residual read vector, `[hidden]`.
    pub(crate) read_buf: Vec<f32>,
    /// Shortcut MoE pre-normed input, `[hidden]`.
    pub(crate) shortcut_norm: Vec<f32>,
    /// Latent down-projection `[latent]`, expert sum `[latent]`, and single expert output `[latent]`.
    pub(crate) latent_in: Vec<f32>,
    pub(crate) latent_acc: Vec<f32>,
    pub(crate) latent_expert: Vec<f32>,
    /// Expert hidden activation `[max_expert_hidden]`.
    pub(crate) expert_act: Vec<f32>,
    /// Router logits `[max_experts]`, selected indices `[max_top_k]`, weights `[max_top_k]`.
    pub(crate) router_logits: Vec<f32>,
    pub(crate) router_indices: Vec<usize>,
    pub(crate) router_weights: Vec<f32>,
    /// Routed + shared FFN output accumulator, `[hidden]`.
    pub(crate) ffn_out: Vec<f32>,
    /// DSA indexer scratch buffers.
    pub(crate) dsa_q_norm: Vec<f32>,
    pub(crate) dsa_q: Vec<f32>,
    pub(crate) dsa_k_raw: Vec<f32>,
    pub(crate) dsa_k: Vec<f32>,
    pub(crate) dsa_weights: Vec<f32>,
    /// Scratch selected KV cache for `"S"` shared DSA layers.
    pub(crate) shared_selected: Option<AttnCache>,
}

impl Mistral5Scratch {
    pub(crate) fn new(d: &Mistral5Dims, hidden: usize) -> Self {
        if d.streams == 0 {
            return Self::default();
        }
        let width = d.streams * hidden;
        Self {
            streams: vec![0.0; width],
            pre_mixer_streams: vec![0.0; width],
            read_buf: vec![0.0; hidden],
            shortcut_norm: vec![0.0; hidden],
            latent_in: vec![0.0; d.max_latent],
            latent_acc: vec![0.0; d.max_latent],
            latent_expert: vec![0.0; d.max_latent],
            expert_act: vec![0.0; d.max_expert_hidden],
            router_logits: vec![0.0; d.max_experts],
            router_indices: vec![0; d.max_top_k],
            router_weights: vec![0.0; d.max_top_k],
            ffn_out: vec![0.0; hidden],
            dsa_q_norm: vec![0.0; if d.max_dsa_heads > 0 { hidden } else { 0 }],
            dsa_q: vec![0.0; d.max_dsa_heads * d.max_dsa_dim],
            dsa_k_raw: vec![0.0; d.max_dsa_dim],
            dsa_k: vec![0.0; d.max_dsa_dim],
            dsa_weights: vec![0.0; d.max_dsa_heads],
            shared_selected: None,
        }
    }
}

pub(crate) fn is_mistral5_instance(instance: &Instance) -> bool {
    instance.config.mistral5.is_some()
}

/// Applies clamped squared-ReLU `max(0, s * tanh(x / s))^2` (or `max(0, x)^2`
/// when `s <= 0`) over a buffer in place.
///
/// Skips `tanh` for non-positive inputs (exact zero) and saturates to
/// `s * s` once `x >= 10 * s`, where `tanh(x / s)` is 1.0 in f32 to 0 ULP.
/// `inv_scale` is hoisted out of the loop to avoid a per-element division.
pub fn clamped_relu2_in_place(xs: &mut [f32], clamp_scale: f32) {
    if clamp_scale > 0.0 {
        let inv_scale = 1.0 / clamp_scale;
        let sat = clamp_scale * clamp_scale;
        let cutoff = 10.0 * clamp_scale;
        for v in xs.iter_mut() {
            let x = *v;
            *v = if x <= 0.0 {
                0.0
            } else if x >= cutoff {
                sat
            } else {
                let t = (x * inv_scale).tanh() * clamp_scale;
                t * t
            };
        }
    } else {
        for v in xs.iter_mut() {
            let t = if *v > 0.0 { *v } else { 0.0 };
            *v = t * t;
        }
    }
}

/// Standard LayerNorm `(x - mean) / sqrt(var + eps) * weight + bias`.
pub(crate) fn layer_norm(out: &mut [f32], x: &[f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(bias.len(), n);
    let inv_n = 1.0f32 / (n as f32);
    let mean = x.iter().copied().sum::<f32>() * inv_n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0f32 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

/// Wide-residual read: `out[d] = sum_s sigmoid(read_logit[s]) * streams[s * hidden + d]`.
pub(crate) fn wide_read(out: &mut [f32], streams: &[f32], read_logit: &[f32], hidden: usize) {
    out.fill(0.0);
    for (s, &logit) in read_logit.iter().enumerate() {
        let alpha = exact_sigmoid(logit);
        let src = &streams[s * hidden..(s + 1) * hidden];
        for (dst, &val) in out.iter_mut().zip(src) {
            *dst += alpha * val;
        }
    }
}

/// Wide-residual write:
/// `gamma_s = 1 - max_forget * sigmoid(-retention_logit[s])`,
/// `w_s = 2 * sigmoid(write_logit[s])`,
/// `streams[s] = gamma_s * streams[s] + w_s * update`.
pub(crate) fn wide_write(
    streams: &mut [f32],
    update: &[f32],
    conn: &WideResidualConn,
    max_forget: f32,
    hidden: usize,
) {
    for s in 0..conn.write_logit.values.len() {
        let w = 2.0 * exact_sigmoid(conn.write_logit.values[s]);
        let gamma = 1.0 - max_forget * exact_sigmoid(-conn.retention_logit.values[s]);
        let dst = &mut streams[s * hidden..(s + 1) * hidden];
        for (val, &u) in dst.iter_mut().zip(update) {
            *val = gamma * *val + w * u;
        }
    }
}

/// Validates a Mistral 5 instance and populates dimensions for scratch sizing.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_mistral5(
    instance: &Instance,
    hidden: usize,
    quant_blocks: &mut usize,
    max_ffn: &mut usize,
    max_head_dim: &mut usize,
    gdp_dims: &mut GdpDims,
) -> Result<Mistral5Dims, ForwardError> {
    let m5_cfg = instance
        .config
        .mistral5
        .as_ref()
        .ok_or_else(|| shape_error("mistral5", "missing mistral5 config"))?;
    let globals = instance
        .mistral5
        .as_deref()
        .ok_or_else(|| shape_error("mistral5", "missing mistral5 global weights"))?;
    let streams = m5_cfg.num_residual_streams;
    if streams == 0 {
        return Err(shape_error(
            "mistral5",
            "num_residual_streams must be positive",
        ));
    }
    if !m5_cfg.wide_residual_max_forget.is_finite()
        || !m5_cfg.activ_tanh_clamp_scale.is_finite()
        || !m5_cfg.dsa_norm_eps.is_finite()
    {
        return Err(shape_error(
            "mistral5",
            "non-finite mistral5 configuration parameter",
        ));
    }
    check_vec(
        &globals.wide_residual_readout,
        streams,
        "wide_residual_readout",
    )?;
    if instance.head_input.norm().is_none() {
        return Err(shape_error(
            "mistral5",
            "mistral5 requires a single output RMSNorm",
        ));
    }

    let mut dims = Mistral5Dims {
        streams,
        ..Mistral5Dims::default()
    };
    let mut stacked_quant_max = 0usize;
    let mut track = |w: &crate::runtime::Weight| -> Result<(), ForwardError> {
        *quant_blocks = (*quant_blocks).max(quant_blocks_of(w)?);
        Ok(())
    };

    for (index, layer) in instance.layers.iter().enumerate() {
        let label = |what: &str| format!("layer {index} {what}");
        let m5 = layer
            .mistral5
            .as_deref()
            .ok_or_else(|| shape_error(&label("mistral5"), "missing mistral5 layer"))?;
        let (attn_norm, _) = layer
            .single_norms()
            .ok_or_else(|| shape_error(&label("mistral5"), "missing attention_norm"))?;
        check_vec(attn_norm, hidden, &label("attention_norm"))?;
        check_wide_conn(&m5.attn_conn, streams, &label("attention_connection"))?;

        if let Some(gdp) = &layer.gdp {
            let h_k = gdp.num_key_heads;
            let h_v = gdp.num_value_heads;
            let d_k = gdp.head_key_dim;
            let d_v = gdp.head_value_dim;
            let m = gdp.num_householder;
            if h_k == 0 || h_v == 0 || d_k == 0 || d_v == 0 || m == 0 || h_k != h_v {
                return Err(shape_error(
                    &label("gdp"),
                    "invalid mistral5 GDP head shape",
                ));
            }
            let q_dim = gdp.q_dim();
            let k_dim = gdp.k_dim();
            let v_dim = gdp.v_dim();
            let v_proj_dim = gdp.v_proj_dim();
            let b_dim = gdp.b_dim();
            let conv_dim = gdp.conv_dim();
            check_mat(&gdp.q_proj, q_dim, hidden, &label("gdp wq"))?;
            check_mat(&gdp.k_proj, k_dim, hidden, &label("gdp wk"))?;
            check_mat(&gdp.v_proj, v_proj_dim, hidden, &label("gdp wv"))?;
            check_mat(&gdp.z_proj, v_dim, hidden, &label("gdp wo_gate"))?;
            check_mat(&gdp.a_proj, h_v, hidden, &label("gdp w_decay"))?;
            check_mat(&gdp.b_proj, b_dim, hidden, &label("gdp w_beta"))?;
            check_mat(&gdp.out_proj, hidden, v_dim, &label("gdp wo"))?;
            if gdp.conv.rows != conv_dim || gdp.conv.cols == 0 {
                return Err(shape_error(
                    &gdp.conv.name,
                    "mistral5 GDP conv1d shape mismatch",
                ));
            }
            check_vec(&gdp.norm, v_dim, &label("gdp o_norm"))?;
            check_vec(&gdp.a_log, h_v, &label("gdp A_log"))?;
            check_vec(&gdp.dt_bias, h_v, &label("gdp dt_bias"))?;
            if gdp.conv_state.len() != gdp.conv.cols.saturating_sub(1) * conv_dim {
                return Err(shape_error(&label("gdp"), "conv state length mismatch"));
            }
            if gdp.recurrent_state.len() != h_v * d_k * d_v {
                return Err(shape_error(
                    &label("gdp"),
                    "recurrent state length mismatch",
                ));
            }
            for w in [
                &gdp.q_proj,
                &gdp.k_proj,
                &gdp.v_proj,
                &gdp.z_proj,
                &gdp.a_proj,
                &gdp.b_proj,
                &gdp.out_proj,
            ] {
                track(w)?;
            }
            gdp_dims.conv_dim = gdp_dims.conv_dim.max(conv_dim);
            gdp_dims.v_dim = gdp_dims.v_dim.max(v_dim);
            gdp_dims.v_heads = gdp_dims.v_heads.max(h_v);
            gdp_dims.b_dim = gdp_dims.b_dim.max(b_dim);
        } else {
            let head_dim = layer.head_dim;
            let heads = if layer.head_count > 0 {
                layer.head_count
            } else {
                instance.head_count
            };
            let kv_heads = layer.head_kv;
            if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) {
                return Err(shape_error(
                    &label("attention"),
                    "invalid mistral5 full_attention head geometry",
                ));
            }
            *max_head_dim = (*max_head_dim).max(head_dim);
            let q_dim = heads * head_dim;
            let kv_stride = kv_heads * head_dim;
            let wq = layer
                .wq
                .as_ref()
                .ok_or_else(|| shape_error(&label("wq"), "missing wq"))?;
            let wk = layer
                .wk
                .as_ref()
                .ok_or_else(|| shape_error(&label("wk"), "missing wk"))?;
            let wv = layer
                .wv
                .as_ref()
                .ok_or_else(|| shape_error(&label("wv"), "missing wv"))?;
            let wo = layer
                .wo
                .as_ref()
                .ok_or_else(|| shape_error(&label("wo"), "missing wo"))?;
            check_mat(wq, q_dim, hidden, &label("wq"))?;
            check_mat(wk, kv_stride, hidden, &label("wk"))?;
            check_mat(wv, kv_stride, hidden, &label("wv"))?;
            check_mat(wo, hidden, q_dim, &label("wo"))?;
            for w in [wq, wk, wv, wo] {
                track(w)?;
            }
            if layer.attn_cache.kv_stride() != kv_stride
                || layer.attn_cache.cache_len() < instance.max_context
            {
                return Err(shape_error(
                    &label("attn_cache"),
                    "mistral5 full_attention KV cache too small",
                ));
            }
            match &m5.dsa_indexer {
                DsaIndexerMode::None => {}
                DsaIndexerMode::Full(idx) => {
                    if idx.heads == 0 || idx.head_dim == 0 || idx.topk == 0 {
                        return Err(shape_error(&label("dsa"), "zero DSA indexer dimension"));
                    }
                    check_mat(
                        &idx.wq_b,
                        idx.heads * idx.head_dim,
                        hidden,
                        &label("dsa wq_b"),
                    )?;
                    check_mat(&idx.wk, idx.head_dim, hidden, &label("dsa wk"))?;
                    check_mat(
                        &idx.weights_proj,
                        idx.heads,
                        hidden,
                        &label("dsa weights_proj"),
                    )?;
                    check_vec(&idx.q_norm, hidden, &label("dsa q_input_norm"))?;
                    check_vec(&idx.q_norm_bias, hidden, &label("dsa q_input_norm.bias"))?;
                    check_vec(&idx.k_norm, idx.head_dim, &label("dsa k_norm"))?;
                    check_vec(&idx.k_norm_bias, idx.head_dim, &label("dsa k_norm.bias"))?;
                    if idx.key_cache.len() < instance.max_context * idx.head_dim {
                        return Err(shape_error(
                            &label("dsa"),
                            "DSA key_cache shorter than context",
                        ));
                    }
                    for w in [&idx.wq_b, &idx.wk, &idx.weights_proj] {
                        track(w)?;
                    }
                    dims.max_dsa_heads = dims.max_dsa_heads.max(idx.heads);
                    dims.max_dsa_dim = dims.max_dsa_dim.max(idx.head_dim);
                }
                DsaIndexerMode::Shared { source_block } => {
                    let valid = *source_block < index
                        && instance.layers[*source_block]
                            .mistral5
                            .as_deref()
                            .is_some_and(|src| matches!(src.dsa_indexer, DsaIndexerMode::Full(_)));
                    if !valid {
                        return Err(shape_error(
                            &label("dsa"),
                            format!(
                                "shared DSA source_block {source_block} is not an earlier full indexer"
                            ),
                        ));
                    }
                }
            }
        }

        match &m5.ffn {
            Mistral5Ffn::None => {}
            Mistral5Ffn::Dense {
                ffn_conn,
                ffn_norm,
                w1,
                w2,
            } => {
                check_wide_conn(ffn_conn, streams, &label("ffn_connection"))?;
                check_vec(ffn_norm, hidden, &label("ffn_norm"))?;
                let inter = w1.rows();
                if inter == 0 {
                    return Err(shape_error(w1.name(), "zero dense FFN width"));
                }
                check_mat(w1, inter, hidden, &label("ffn w1"))?;
                check_mat(w2, hidden, inter, &label("ffn w2"))?;
                *max_ffn = (*max_ffn).max(inter);
                track(w1)?;
                track(w2)?;
            }
            Mistral5Ffn::Moe {
                ffn_conn,
                ffn_norm,
                moe,
            } => {
                check_wide_conn(ffn_conn, streams, &label("ffn_connection"))?;
                check_vec(
                    &moe.shortcut_read_logit,
                    streams,
                    &label("shortcut_moe_reader"),
                )?;
                check_vec(
                    &moe.shortcut_pre_norm,
                    hidden,
                    &label("shortcut_moe_pre_norm"),
                )?;
                let latent = moe.down_proj.rows();
                let num_experts = moe.experts.len();
                if latent == 0 || num_experts == 0 || moe.top_k == 0 || moe.top_k > num_experts {
                    return Err(shape_error(
                        &label("moe"),
                        "invalid mistral5 latent shortcut MoE geometry",
                    ));
                }
                check_mat(
                    &moe.down_proj,
                    latent,
                    hidden,
                    &label("routed_expert_down_proj"),
                )?;
                check_mat(
                    &moe.up_proj,
                    hidden,
                    latent,
                    &label("routed_expert_up_proj"),
                )?;
                check_mat(&moe.router, num_experts, hidden, &label("moe gate"))?;
                if let Some(ln) = &moe.latent_norm {
                    check_vec(ln, latent, &label("routed_expert_norm"))?;
                }
                if let Some(rb) = &moe.router_biases {
                    check_vec(rb, num_experts, &label("router_biases"))?;
                }
                track(&moe.down_proj)?;
                track(&moe.up_proj)?;
                track(&moe.router)?;
                let mut max_e_hidden = 0usize;
                match &moe.experts {
                    LatentMoeExperts::Separate(experts) => {
                        for (e, expert) in experts.iter().enumerate() {
                            let eh = expert.w1.rows();
                            if eh == 0 {
                                return Err(shape_error(
                                    expert.w1.name(),
                                    "zero expert hidden dim",
                                ));
                            }
                            check_mat(
                                &expert.w1,
                                eh,
                                latent,
                                &format!("layer {index} expert {e} w1"),
                            )?;
                            check_mat(
                                &expert.w2,
                                latent,
                                eh,
                                &format!("layer {index} expert {e} w2"),
                            )?;
                            track(&expert.w1)?;
                            track(&expert.w2)?;
                            max_e_hidden = max_e_hidden.max(eh);
                        }
                    }
                    LatentMoeExperts::Stacked(stacked) => {
                        if stacked.experts != num_experts
                            || stacked.expert_hidden == 0
                            || stacked.latent != latent
                        {
                            return Err(shape_error(
                                &stacked.w1_name,
                                "stacked latent expert dimensions mismatch",
                            ));
                        }
                        if stacked.w1.rows() != stacked.experts * stacked.expert_hidden
                            || stacked.w1.cols() != latent
                        {
                            return Err(shape_error(
                                &stacked.w1_name,
                                format!(
                                    "shape [{} {}], want [{} {latent}]",
                                    stacked.w1.rows(),
                                    stacked.w1.cols(),
                                    stacked.experts * stacked.expert_hidden
                                ),
                            ));
                        }
                        if stacked.w2.rows() != stacked.experts * latent
                            || stacked.w2.cols() != stacked.expert_hidden
                        {
                            return Err(shape_error(
                                &stacked.w2_name,
                                format!(
                                    "shape [{} {}], want [{} {}]",
                                    stacked.w2.rows(),
                                    stacked.w2.cols(),
                                    stacked.experts * latent,
                                    stacked.expert_hidden
                                ),
                            ));
                        }
                        stacked_quant_max = stacked_quant_max
                            .max(stacked_quant_blocks(&stacked.w1)?)
                            .max(stacked_quant_blocks(&stacked.w2)?);
                        max_e_hidden = stacked.expert_hidden;
                    }
                }
                if let Some(shared) = &moe.shared {
                    let sn = ffn_norm.as_ref().ok_or_else(|| {
                        shape_error(&label("ffn_norm"), "shared expert requires ffn_norm")
                    })?;
                    check_vec(sn, hidden, &label("ffn_norm"))?;
                    let sh = shared.w1.rows();
                    if sh == 0 {
                        return Err(shape_error(shared.w1.name(), "zero shared expert width"));
                    }
                    check_mat(&shared.w1, sh, hidden, &label("shared w1"))?;
                    check_mat(&shared.w2, hidden, sh, &label("shared w2"))?;
                    *max_ffn = (*max_ffn).max(sh);
                    track(&shared.w1)?;
                    track(&shared.w2)?;
                }
                dims.max_latent = dims.max_latent.max(latent);
                dims.max_experts = dims.max_experts.max(num_experts);
                dims.max_top_k = dims.max_top_k.max(moe.top_k);
                dims.max_expert_hidden = dims.max_expert_hidden.max(max_e_hidden);
            }
        }
    }

    *quant_blocks = (*quant_blocks).max(stacked_quant_max);
    Ok(dims)
}

fn check_wide_conn(
    conn: &WideResidualConn,
    streams: usize,
    label: &str,
) -> Result<(), ForwardError> {
    check_vec(&conn.read_logit, streams, &format!("{label}.read_logit"))?;
    check_vec(&conn.write_logit, streams, &format!("{label}.write_logit"))?;
    check_vec(
        &conn.retention_logit,
        streams,
        &format!("{label}.retention_logit"),
    )?;
    Ok(())
}

/// Runs all Mistral 5 decoder layers and final wide-residual readout for one
/// token, leaving the final pre-`output_norm` hidden vector in `scratch.x[..hidden]`.
pub(super) fn run_mistral5_layers<T: TraceSink + ?Sized>(
    instance: &mut Instance,
    scratch: &mut Scratch,
    pos: usize,
    mut trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let eps = instance.rms_epsilon;
    let m5_cfg = instance
        .config
        .mistral5
        .as_ref()
        .ok_or_else(|| shape_error("mistral5", "missing mistral5 config"))?
        .clone();
    let streams_n = m5_cfg.num_residual_streams;
    let width = streams_n * hidden;

    // Initialize wide residual streams from the token embedding (`wide_embedding = false`).
    for s in 0..streams_n {
        scratch.mistral5.streams[s * hidden..(s + 1) * hidden]
            .copy_from_slice(&scratch.x[..hidden]);
    }

    let num_layers = instance.layers.len();
    for index in 0..num_layers {
        run_mistral5_layer(
            instance,
            scratch,
            &m5_cfg,
            index,
            pos,
            hidden,
            eps,
            trace.as_deref_mut(),
        )?;
        if let Some(trace) = trace.as_deref_mut() {
            trace.hidden_state(index as i32, &scratch.mistral5.streams[..width]);
        }
    }

    let readout = &instance
        .mistral5
        .as_deref()
        .ok_or_else(|| shape_error("mistral5", "missing mistral5 global weights"))?
        .wide_residual_readout
        .values;
    wide_read(
        &mut scratch.x[..hidden],
        &scratch.mistral5.streams[..width],
        readout,
        hidden,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_mistral5_layer<T: TraceSink + ?Sized>(
    instance: &mut Instance,
    scratch: &mut Scratch,
    m5_cfg: &Mistral5Config,
    index: usize,
    pos: usize,
    hidden: usize,
    eps: f32,
    mut trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let streams_n = m5_cfg.num_residual_streams;
    let width = streams_n * hidden;
    let clamp_scale = m5_cfg.activ_tanh_clamp_scale;
    let max_forget = m5_cfg.wide_residual_max_forget;

    // Save pre-mixer streams when this block has a shortcut MoE with `shortcut_moe_pos1 = true`.
    let need_shortcut_snapshot = m5_cfg.moe_shortcut_pos1
        && matches!(
            instance.layers[index].mistral5.as_deref().map(|m| &m.ffn),
            Some(Mistral5Ffn::Moe { .. })
        );
    if need_shortcut_snapshot {
        scratch.mistral5.pre_mixer_streams[..width]
            .copy_from_slice(&scratch.mistral5.streams[..width]);
    }

    // 1. Read wide residual -> pre-attention RMSNorm.
    {
        let layer = &instance.layers[index];
        let m5 = mistral5_layer(layer, index)?;
        let (attn_norm, _) = layer
            .single_norms()
            .ok_or_else(|| shape_error(&format!("layer {index}"), "missing attention_norm"))?;
        wide_read(
            &mut scratch.mistral5.read_buf[..hidden],
            &scratch.mistral5.streams[..width],
            &m5.attn_conn.read_logit.values,
            hidden,
        );
        rms_norm(
            &mut scratch.norm[..hidden],
            &scratch.mistral5.read_buf[..hidden],
            &attn_norm.values,
            eps,
        );
    }

    // 2. Mixer sublayer (GDP linear attention or DSA sparse-MQA full attention).
    if instance.layers[index].gdp.is_some() {
        let gdp = instance.layers[index]
            .gdp
            .as_deref_mut()
            .expect("checked is_some");
        let mut conv_state = std::mem::take(&mut gdp.conv_state);
        let mut recurrent_state = std::mem::take(&mut gdp.recurrent_state);
        let res = gdp_step(
            gdp,
            &scratch.norm[..hidden],
            &mut scratch.attn_proj[..hidden],
            &mut conv_state,
            &mut recurrent_state,
            eps,
            &mut scratch.gdp,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        );
        gdp.conv_state = conv_state;
        gdp.recurrent_state = recurrent_state;
        res?;
    } else {
        run_dsa_full_attention(instance, scratch, index, pos, hidden)?;
    }

    if let Some(trace) = trace.as_deref_mut() {
        trace.attention_output(index, &scratch.attn_proj[..hidden]);
    }

    // 3. Write mixer output back to wide residual streams.
    {
        let m5 = mistral5_layer(&instance.layers[index], index)?;
        wide_write(
            &mut scratch.mistral5.streams[..width],
            &scratch.attn_proj[..hidden],
            &m5.attn_conn,
            max_forget,
            hidden,
        );
    }

    // 4. Optional FFN sublayer (None, Dense clamped-ReLU2, or Latent Shortcut MoE).
    let m5 = mistral5_layer(&instance.layers[index], index)?;
    match &m5.ffn {
        Mistral5Ffn::None => Ok(()),
        Mistral5Ffn::Dense {
            ffn_conn,
            ffn_norm,
            w1,
            w2,
        } => {
            wide_read(
                &mut scratch.mistral5.read_buf[..hidden],
                &scratch.mistral5.streams[..width],
                &ffn_conn.read_logit.values,
                hidden,
            );
            rms_norm(
                &mut scratch.norm[..hidden],
                &scratch.mistral5.read_buf[..hidden],
                &ffn_norm.values,
                eps,
            );
            let inter = w1.rows();
            matvec(
                &mut scratch.ffn_up[..inter],
                w1,
                &scratch.norm[..hidden],
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            clamped_relu2_in_place(&mut scratch.ffn_up[..inter], clamp_scale);
            matvec(
                &mut scratch.norm2[..hidden],
                w2,
                &scratch.ffn_up[..inter],
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &scratch.norm2[..hidden]);
            }
            wide_write(
                &mut scratch.mistral5.streams[..width],
                &scratch.norm2[..hidden],
                ffn_conn,
                max_forget,
                hidden,
            );
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &scratch.mistral5.streams[..width]);
            }
            Ok(())
        }
        Mistral5Ffn::Moe {
            ffn_conn,
            ffn_norm,
            moe,
        } => {
            run_latent_shortcut_moe(
                moe,
                ffn_conn,
                ffn_norm.as_ref(),
                scratch,
                m5_cfg,
                hidden,
                eps,
                clamp_scale,
            )?;
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &scratch.mistral5.ffn_out[..hidden]);
            }
            wide_write(
                &mut scratch.mistral5.streams[..width],
                &scratch.mistral5.ffn_out[..hidden],
                ffn_conn,
                max_forget,
                hidden,
            );
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &scratch.mistral5.streams[..width]);
            }
            Ok(())
        }
    }
}

fn mistral5_layer(layer: &Layer, index: usize) -> Result<&Mistral5Layer, ForwardError> {
    layer
        .mistral5
        .as_deref()
        .ok_or_else(|| shape_error(&format!("layer {index}"), "missing mistral5 layer"))
}

fn run_dsa_full_attention(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
    pos: usize,
    hidden: usize,
) -> Result<(), ForwardError> {
    let heads = if instance.layers[index].head_count > 0 {
        instance.layers[index].head_count
    } else {
        instance.head_count
    };
    let kv_heads = instance.layers[index].head_kv;
    let head_dim = instance.layers[index].head_dim;
    let q_dim = heads * head_dim;
    let kv_stride = kv_heads * head_dim;
    let scale = instance.layers[index].attn_scale;

    // Project Q, K, V from `scratch.norm[..hidden]` (NoPE).
    {
        let layer = &instance.layers[index];
        let wq = layer.wq.as_ref().expect("validated");
        let wk = layer.wk.as_ref().expect("validated");
        let wv = layer.wv.as_ref().expect("validated");
        matvec(
            &mut scratch.q[..q_dim],
            wq,
            &scratch.norm[..hidden],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        matvec(
            &mut scratch.k[..kv_stride],
            wk,
            &scratch.norm[..hidden],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        matvec(
            &mut scratch.v[..kv_stride],
            wv,
            &scratch.norm[..hidden],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
    }

    // Store (K, V) at `pos`.
    {
        let cache = &mut instance.layers[index].attn_cache;
        cache.ensure_pos(pos);
        cache.store(pos, &scratch.k[..kv_stride], &scratch.v[..kv_stride]);
    }

    // Compute or reuse DSA sparse selection when `pos + 1 > topk`.
    enum SelectionSource {
        Dense,
        OwnSelected(usize),
        SharedSelected(usize),
    }

    let shared_source = match &instance.layers[index]
        .mistral5
        .as_deref()
        .expect("validated")
        .dsa_indexer
    {
        DsaIndexerMode::Shared { source_block } => Some(*source_block),
        _ => None,
    };

    let sel_source = if let Some(source_block) = shared_source {
        let src_sel = match &instance.layers[source_block]
            .mistral5
            .as_deref()
            .expect("validated")
            .dsa_indexer
        {
            DsaIndexerMode::Full(idx) => idx.selection.clone(),
            _ => Vec::new(),
        };
        if src_sel.is_empty() {
            SelectionSource::Dense
        } else {
            let cache = &instance.layers[index].attn_cache;
            let need = src_sel.len();
            let fits = scratch.mistral5.shared_selected.as_ref().is_some_and(|s| {
                s.dtype() == cache.dtype()
                    && s.kv_stride() == cache.kv_stride()
                    && s.cache_len() >= need
            });
            if !fits {
                scratch.mistral5.shared_selected =
                    Some(AttnCache::new(cache.dtype(), cache.kv_stride(), need));
            }
            let selected = scratch
                .mistral5
                .shared_selected
                .as_mut()
                .expect("just initialized");
            cache
                .gather(&src_sel, selected)
                .map_err(|msg| shape_error("dsa shared gather", msg))?;
            SelectionSource::SharedSelected(need)
        }
    } else if matches!(
        instance.layers[index]
            .mistral5
            .as_deref()
            .expect("validated")
            .dsa_indexer,
        DsaIndexerMode::Full(_)
    ) {
        let layer = &mut instance.layers[index];
        let m5 = layer.mistral5.as_deref_mut().expect("validated");
        let DsaIndexerMode::Full(idx) = &mut m5.dsa_indexer else {
            unreachable!();
        };
        let is_sparse = run_dsa_indexer_step(
            idx,
            &layer.attn_cache,
            &scratch.norm[..hidden],
            pos,
            &mut scratch.mistral5.dsa_q_norm,
            &mut scratch.mistral5.dsa_q,
            &mut scratch.mistral5.dsa_k_raw,
            &mut scratch.mistral5.dsa_k,
            &mut scratch.mistral5.dsa_weights,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        if is_sparse {
            SelectionSource::OwnSelected(idx.selection.len())
        } else {
            SelectionSource::Dense
        }
    } else {
        SelectionSource::Dense
    };

    // Attend over either the compact gathered top-k cache or the dense `[0..=pos]` cache.
    match sel_source {
        SelectionSource::Dense => {
            let cache = &instance.layers[index].attn_cache;
            run_attention(
                cache,
                &scratch.q[..q_dim],
                &mut scratch.attn_out[..q_dim],
                &mut scratch.scores,
                pos,
                0,
                head_dim,
                heads,
                kv_heads,
                scale,
                0.0,
                None,
            )?;
        }
        SelectionSource::OwnSelected(rows) => {
            let m5 = instance.layers[index]
                .mistral5
                .as_deref()
                .expect("validated");
            let DsaIndexerMode::Full(idx) = &m5.dsa_indexer else {
                unreachable!();
            };
            let selected = idx.selected.as_ref().expect("populated by indexer");
            run_attention(
                selected,
                &scratch.q[..q_dim],
                &mut scratch.attn_out[..q_dim],
                &mut scratch.scores,
                rows - 1,
                0,
                head_dim,
                heads,
                kv_heads,
                scale,
                0.0,
                None,
            )?;
        }
        SelectionSource::SharedSelected(rows) => {
            let selected = scratch
                .mistral5
                .shared_selected
                .as_ref()
                .expect("populated above");
            run_attention(
                selected,
                &scratch.q[..q_dim],
                &mut scratch.attn_out[..q_dim],
                &mut scratch.scores,
                rows - 1,
                0,
                head_dim,
                heads,
                kv_heads,
                scale,
                0.0,
                None,
            )?;
        }
    }

    // Output projection `wo`.
    let wo = instance.layers[index].wo.as_ref().expect("validated");
    matvec(
        &mut scratch.attn_proj[..hidden],
        wo,
        &scratch.attn_out[..q_dim],
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_indexer_step(
    idx: &mut DsaIndexer,
    cache: &AttnCache,
    x: &[f32],
    pos: usize,
    q_norm_buf: &mut [f32],
    q_buf: &mut [f32],
    k_raw_buf: &mut [f32],
    k_buf: &mut [f32],
    w_buf: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    let hidden = x.len();
    let heads = idx.heads;
    let dim = idx.head_dim;

    // 1. Key path: `k_idx = LayerNorm(wk(x), k_norm.w, k_norm.b, norm_eps)` -> store at `pos`.
    matvec(&mut k_raw_buf[..dim], &idx.wk, x, quant_q16, quant_scales)?;
    layer_norm(
        &mut k_buf[..dim],
        &k_raw_buf[..dim],
        &idx.k_norm.values,
        &idx.k_norm_bias.values,
        idx.norm_eps,
    );
    idx.key_cache[pos * dim..(pos + 1) * dim].copy_from_slice(&k_buf[..dim]);

    // 2. While `pos + 1 <= topk`, every causal position fits -> dense attention.
    idx.selection.clear();
    let seq_len = pos + 1;
    if seq_len <= idx.topk {
        return Ok(false);
    }

    // 3. Query & head weights path.
    layer_norm(
        &mut q_norm_buf[..hidden],
        x,
        &idx.q_norm.values,
        &idx.q_norm_bias.values,
        idx.norm_eps,
    );
    matvec(
        &mut q_buf[..heads * dim],
        &idx.wq_b,
        &q_norm_buf[..hidden],
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut w_buf[..heads],
        &idx.weights_proj,
        x,
        quant_q16,
        quant_scales,
    )?;

    // 4. Score every causal position `0..=pos`: `score[j] = sum_h w[h] * max(0, q[h] . k[j])`.
    let scale = 1.0f32 / ((heads as f32).sqrt() * (dim as f32).sqrt());
    let mut scored: Vec<(f32, usize)> = (0..seq_len)
        .map(|j| {
            let key = &idx.key_cache[j * dim..(j + 1) * dim];
            let mut sum = 0.0f32;
            for h in 0..heads {
                let qh = &q_buf[h * dim..(h + 1) * dim];
                let dot: f32 = qh.iter().zip(key).map(|(&a, &b)| a * b).sum();
                sum += w_buf[h] * dot.max(0.0);
            }
            (sum * scale, j)
        })
        .collect();
    // Deterministic descending score, tie-break by earlier position.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    idx.selection
        .extend(scored[..idx.topk].iter().map(|&(_, pos_j)| pos_j));
    idx.selection.sort_unstable();

    let fits = idx.selected.as_ref().is_some_and(|s| {
        s.dtype() == cache.dtype()
            && s.kv_stride() == cache.kv_stride()
            && s.cache_len() >= idx.topk
    });
    if !fits {
        idx.selected = Some(AttnCache::new(cache.dtype(), cache.kv_stride(), idx.topk));
    }
    let selected = idx.selected.as_mut().expect("just initialized");
    cache
        .gather(&idx.selection, selected)
        .map_err(|msg| shape_error("dsa gather", msg))?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn run_latent_shortcut_moe(
    moe: &LatentShortcutMoeLayer,
    ffn_conn: &WideResidualConn,
    ffn_norm: Option<&crate::runtime::LoadedVec>,
    scratch: &mut Scratch,
    m5_cfg: &Mistral5Config,
    hidden: usize,
    eps: f32,
    clamp_scale: f32,
) -> Result<(), ForwardError> {
    let streams_n = m5_cfg.num_residual_streams;
    let width = streams_n * hidden;
    let latent = moe.down_proj.rows();
    let num_experts = moe.experts.len();
    let top_k = moe.top_k;

    // 1. Shortcut read from pre-mixer streams (or post-mixer when `shortcut_moe_pos1 == false`).
    {
        let src_streams = if m5_cfg.moe_shortcut_pos1 {
            &scratch.mistral5.pre_mixer_streams[..width]
        } else {
            &scratch.mistral5.streams[..width]
        };
        wide_read(
            &mut scratch.mistral5.read_buf[..hidden],
            src_streams,
            &moe.shortcut_read_logit.values,
            hidden,
        );
        rms_norm(
            &mut scratch.mistral5.shortcut_norm[..hidden],
            &scratch.mistral5.read_buf[..hidden],
            &moe.shortcut_pre_norm.values,
            eps,
        );
    }

    // 2. Router: sigmoid scores, optional bias in score or logit space, top-k, renorm * routed_scale.
    matvec(
        &mut scratch.mistral5.router_logits[..num_experts],
        &moe.router,
        &scratch.mistral5.shortcut_norm[..hidden],
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    route_mistral5_experts(
        &scratch.mistral5.router_logits[..num_experts],
        moe.router_biases.as_ref().map(|b| b.values.as_slice()),
        moe.router_bias_in_logit_space,
        top_k,
        moe.routed_scale,
        &mut scratch.mistral5.router_indices[..top_k],
        &mut scratch.mistral5.router_weights[..top_k],
    );

    // 3. Down-project into latent space, evaluate active experts, optional latent RMSNorm, up-project.
    matvec(
        &mut scratch.mistral5.latent_in[..latent],
        &moe.down_proj,
        &scratch.mistral5.shortcut_norm[..hidden],
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    run_mistral5_experts_inner(
        &moe.experts,
        &scratch.mistral5.router_indices[..top_k],
        &scratch.mistral5.router_weights[..top_k],
        &scratch.mistral5.latent_in[..latent],
        &mut scratch.mistral5.latent_acc[..latent],
        &mut scratch.mistral5.expert_act,
        &mut scratch.mistral5.latent_expert[..latent],
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
        clamp_scale,
        crate::taps::is_active(),
    )?;
    if let LatentMoeExperts::Stacked(stacked) = &moe.experts
        && (crate::taps::is_stacked_wanted(&stacked.w1_name)
            || crate::taps::is_stacked_wanted(&stacked.w2_name))
    {
        let eh = stacked.expert_hidden;
        let routed = &scratch.mistral5.router_indices[..top_k];
        for expert in 0..num_experts {
            if routed.contains(&expert) {
                continue;
            }
            let wants_w1 = crate::taps::wants_stacked_off_route(&stacked.w1_name, expert);
            let wants_w2 = crate::taps::wants_stacked_off_route(&stacked.w2_name, expert);
            if !(wants_w1 || wants_w2) {
                continue;
            }
            let _tier = crate::taps::OffRoute::begin();
            crate::taps::record_stacked(
                &stacked.w1_name,
                expert,
                &scratch.mistral5.latent_in[..latent],
            );
            if wants_w2 {
                stacked_matvec(
                    &mut scratch.mistral5.expert_act[..eh],
                    &stacked.w1,
                    expert,
                    &scratch.mistral5.latent_in[..latent],
                    &stacked.w1_name,
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )?;
                clamped_relu2_in_place(&mut scratch.mistral5.expert_act[..eh], clamp_scale);
                crate::taps::record_stacked(
                    &stacked.w2_name,
                    expert,
                    &scratch.mistral5.expert_act[..eh],
                );
            }
        }
    }
    if let Some(ln) = &moe.latent_norm {
        rms_norm(
            &mut scratch.mistral5.latent_in[..latent],
            &scratch.mistral5.latent_acc[..latent],
            &ln.values,
            eps,
        );
        matvec(
            &mut scratch.mistral5.ffn_out[..hidden],
            &moe.up_proj,
            &scratch.mistral5.latent_in[..latent],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
    } else {
        matvec(
            &mut scratch.mistral5.ffn_out[..hidden],
            &moe.up_proj,
            &scratch.mistral5.latent_acc[..latent],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
    }

    // 4. Optional shared expert reading the post-mixer wide residual streams.
    if let Some(shared) = &moe.shared {
        let ffn_norm = ffn_norm.expect("validated");
        wide_read(
            &mut scratch.mistral5.read_buf[..hidden],
            &scratch.mistral5.streams[..width],
            &ffn_conn.read_logit.values,
            hidden,
        );
        rms_norm(
            &mut scratch.norm[..hidden],
            &scratch.mistral5.read_buf[..hidden],
            &ffn_norm.values,
            eps,
        );
        let sh = shared.w1.rows();
        matvec(
            &mut scratch.ffn_up[..sh],
            &shared.w1,
            &scratch.norm[..hidden],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        clamped_relu2_in_place(&mut scratch.ffn_up[..sh], clamp_scale);
        matvec(
            &mut scratch.norm2[..hidden],
            &shared.w2,
            &scratch.ffn_up[..sh],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        for (dst, &s) in scratch.mistral5.ffn_out[..hidden]
            .iter_mut()
            .zip(&scratch.norm2[..hidden])
        {
            *dst += s;
        }
    }

    Ok(())
}

/// Deterministic top-k sigmoid router with optional score- or logit-space bias.
pub(crate) fn route_mistral5_experts(
    logits: &[f32],
    biases: Option<&[f32]>,
    bias_in_logit_space: bool,
    top_k: usize,
    routed_scale: f32,
    out_indices: &mut [usize],
    out_weights: &mut [f32],
) {
    let n = logits.len();
    let mut ranked: Vec<(f32, usize, f32)> = (0..n)
        .map(|e| {
            let logit = logits[e];
            let score = exact_sigmoid(logit);
            let bias = biases.map_or(0.0, |b| b[e]);
            let routing = if bias_in_logit_space {
                exact_sigmoid(logit + bias)
            } else {
                score + bias
            };
            (routing, e, score)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut denom = 0.0f32;
    for slot in 0..top_k {
        let (_, idx, score) = ranked[slot];
        out_indices[slot] = idx;
        out_weights[slot] = score;
        denom += score;
    }
    let scale = if denom > 0.0 {
        routed_scale / denom
    } else {
        0.0
    };
    for w in &mut out_weights[..top_k] {
        *w *= scale;
    }
}

/// Evaluates routed Mistral 5 latent-space experts on the host and accumulates
/// `sum_slot weights[slot] * w2(clamped_relu2(w1(latent_in)))` into `latent_acc`.
#[allow(clippy::too_many_arguments)]
pub fn run_mistral5_host_experts(
    experts: &LatentMoeExperts,
    indices: &[usize],
    weights: &[f32],
    latent_in: &[f32],
    latent_acc: &mut [f32],
    expert_act: &mut [f32],
    latent_expert: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    clamp_scale: f32,
) -> Result<(), ForwardError> {
    run_mistral5_experts_inner(
        experts,
        indices,
        weights,
        latent_in,
        latent_acc,
        expert_act,
        latent_expert,
        quant_q16,
        quant_scales,
        clamp_scale,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mistral5_experts_inner(
    experts: &LatentMoeExperts,
    indices: &[usize],
    weights: &[f32],
    latent_in: &[f32],
    latent_acc: &mut [f32],
    expert_act: &mut [f32],
    latent_expert: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    clamp_scale: f32,
    record_taps: bool,
) -> Result<(), ForwardError> {
    let num_experts = experts.len();
    let latent = latent_acc.len();
    latent_acc.fill(0.0);
    for (&expert_id, &weight) in indices.iter().zip(weights) {
        if weight == 0.0 || expert_id >= num_experts {
            continue;
        }
        match experts {
            LatentMoeExperts::Separate(list) => {
                let expert = &list[expert_id];
                let eh = expert.w1.rows();
                matvec(
                    &mut expert_act[..eh],
                    &expert.w1,
                    &latent_in[..latent],
                    quant_q16,
                    quant_scales,
                )?;
                clamped_relu2_in_place(&mut expert_act[..eh], clamp_scale);
                matvec(
                    &mut latent_expert[..latent],
                    &expert.w2,
                    &expert_act[..eh],
                    quant_q16,
                    quant_scales,
                )?;
            }
            LatentMoeExperts::Stacked(stacked) => {
                let eh = stacked.expert_hidden;
                if record_taps {
                    crate::taps::record_stacked(&stacked.w1_name, expert_id, &latent_in[..latent]);
                }
                stacked_matvec(
                    &mut expert_act[..eh],
                    &stacked.w1,
                    expert_id,
                    &latent_in[..latent],
                    &stacked.w1_name,
                    quant_q16,
                    quant_scales,
                )?;
                clamped_relu2_in_place(&mut expert_act[..eh], clamp_scale);
                if record_taps {
                    crate::taps::record_stacked(&stacked.w2_name, expert_id, &expert_act[..eh]);
                }
                stacked_matvec(
                    &mut latent_expert[..latent],
                    &stacked.w2,
                    expert_id,
                    &expert_act[..eh],
                    &stacked.w2_name,
                    quant_q16,
                    quant_scales,
                )?;
            }
        }
        for (acc, &v) in latent_acc.iter_mut().zip(&latent_expert[..latent]) {
            *acc += weight * v;
        }
    }
    Ok(())
}

/// Evaluates a host-resident Mistral 5 dense clamped-ReLU2 FFN (`w1 -> relu2 -> w2`)
/// for a single token. Used by CUDA host-offloaded dense FFN layers.
#[allow(clippy::too_many_arguments)]
pub fn run_mistral5_host_dense_ffn(
    w1: &crate::runtime::Weight,
    w2: &crate::runtime::Weight,
    input: &[f32],
    out: &mut [f32],
    act: &mut [f32],
    clamp_scale: f32,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let inter = w1.rows();
    let hidden = w1.cols();
    matvec(
        &mut act[..inter],
        w1,
        &input[..hidden],
        quant_q16,
        quant_scales,
    )?;
    clamped_relu2_in_place(&mut act[..inter], clamp_scale);
    matvec(
        &mut out[..hidden],
        w2,
        &act[..inter],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

/// Evaluates a host-resident Mistral 5 MoE shared expert (RMSNorm + `w1 -> relu2 -> w2`)
/// and accumulates into `out`. Used by CUDA host-offloaded shared experts.
#[allow(clippy::too_many_arguments)]
pub fn run_mistral5_host_shared_ffn(
    ffn_norm: &[f32],
    w1: &crate::runtime::Weight,
    w2: &crate::runtime::Weight,
    input: &[f32],
    out: &mut [f32],
    act: &mut [f32],
    norm_tmp: &mut [f32],
    rms_eps: f32,
    clamp_scale: f32,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let width = w1.rows();
    let hidden = ffn_norm.len();
    rms_norm(&mut norm_tmp[..hidden], &input[..hidden], ffn_norm, rms_eps);
    matvec(
        &mut act[..width],
        w1,
        &norm_tmp[..hidden],
        quant_q16,
        quant_scales,
    )?;
    clamped_relu2_in_place(&mut act[..width], clamp_scale);
    matvec(
        &mut norm_tmp[..hidden],
        w2,
        &act[..width],
        quant_q16,
        quant_scales,
    )?;
    for (dst, &v) in out[..hidden].iter_mut().zip(&norm_tmp[..hidden]) {
        *dst += v;
    }
    Ok(())
}
