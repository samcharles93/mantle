//! NemoChonk / Mistral 5 (`mistral_large5`) execution on a CUDA device.
//!
//! Executes Mistral 5's wide-residual multi-stream decoder with:
//! - Gated DeltaProduct (`M`) linear-attention blocks (reusing `deltanet_conv_silu_batch`,
//!   `gdp_recurrent_clamped`, and `group_rmsnorm_gated`),
//! - NoPE DSA sparse-MQA full-attention blocks (`*`) with `"F"` full, `"S"` shared, or
//!   `"D"` disabled per-token indexers across F16, Q8, and FP4 KV caches,
//! - Dense clamped squared-ReLU FFNs (`-`),
//! - Latent shortcut MoE blocks (`E`) with parallel pre-mixer wide-residual reads,
//!   latent bottleneck experts, optional latent RMSNorm, and optional shared expert,
//! - Mixer-only blocks with no FFN (`Mistral5Ffn::None`).

use mantle_engine::runtime::{
    DsaIndexerMode, GdpChannelOrder, Instance, LatentMoeExperts, LatentShortcutMoeLayer, Layer,
    Mistral5Config, Mistral5Ffn, Mistral5Globals, Mistral5Layer, StackedMat, WideResidualConn,
};

use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch, QuantReuse};
use super::{
    ColdExpertStageSlot, ColdStageAction, DeviceError, DeviceKv, DeviceKvStorage, DeviceKvType,
    DeviceModel, DeviceSequenceState, DeviceSpecacheOptions, Dims, HeadOutput, Int8Decode,
    LmHeadScreen, MoePlacement, Resident, Scratch, WeightCache, WeightSeen, account_weight,
    allocate_kv_storage, attend_kv_storage, check_weight_shape, ensure_prefill_headroom,
    granule_round, host_embedding_row, lm_head_quantised_width_for_screen, matvec_selected_ready,
    push_kv_park_slices, quantised_width, require_device_embedding, require_device_weight,
    run_lm_head, shape, try_dp4a_group, unsupported, upload_conv_kernel, upload_values,
    upload_weight, weight_seen_footprint,
};
use crate::moe::{
    NativeExpertWeights, TableColdLatentStage, TableExpertMatrix, TableLatentStreamScratch,
    routed_table_latent_batch_streamed, table_mat_regions,
};
use crate::profile::{Cost, Op, Stage, StageGuard, span};
use crate::{
    AttentionSplits, Blas, Cuda, DeviceBuffer, PrefillBias, QuantTarget, TableFormat,
    add_vectors_n, attention_prefill_f16, attention_prefill_f16_supported, attention_prefill_fp4,
    attention_prefill_q8, clamped_relu2_in_place, concat_3_rows, decode_chunks, decode_head_warps,
    deltanet_conv_silu_batch, dsa_score_select, gather_kv_f16, gather_kv_fp4, gather_kv_q8,
    gdp_recurrent_clamped, group_rmsnorm_gated, group_rmsnorm_gated_in_place, hadamard_heads,
    layernorm_rows, mistral5_route_topk, repeat_streams, repeat_streams_rows, rmsnorm,
    rmsnorm_rows, scale_f32_in_place, store_kv_f16_rows, store_kv_fp4_rows, store_kv_pairs_f16,
    store_kv_pairs_f16_dev, store_kv_pairs_fp4, store_kv_pairs_fp4_dev,
    store_kv_pairs_q8_row_broadcast, store_kv_pairs_q8_row_broadcast_dev, store_kv_q8_rows,
    weighted_accum_f32, wide_residual_read, wide_residual_write,
};

const MISTRAL5_PREFILL_CHUNK: usize = 256;

/// True when `instance` runs the Mistral 5 (`mistral_large5`) decoder path.
pub(super) fn is_mistral5_model(instance: &Instance) -> bool {
    instance.config.mistral5.is_some()
}

fn mistral5_cfg(instance: &Instance) -> Result<&Mistral5Config, DeviceError> {
    instance
        .config
        .mistral5
        .as_ref()
        .ok_or_else(|| unsupported("mistral5: missing mistral5 runtime config"))
}

fn mistral5_globals(instance: &Instance) -> Result<&Mistral5Globals, DeviceError> {
    instance
        .mistral5
        .as_deref()
        .ok_or_else(|| unsupported("mistral5: missing mistral5 global weights"))
}

fn mistral5_layer(layer: &Layer, index: usize) -> Result<&Mistral5Layer, DeviceError> {
    layer
        .mistral5
        .as_deref()
        .ok_or_else(|| unsupported(format!("mistral5 layer {index}: missing mistral5 block")))
}

/// Whether a Mistral 5 latent-MoE block's routed experts can run natively on CUDA.
pub(super) fn supports_device_latent_experts(moe: &LatentShortcutMoeLayer) -> bool {
    match &moe.experts {
        LatentMoeExperts::Separate(list) => list.iter().all(|ex| {
            require_device_weight(&ex.w1, "").is_ok() && require_device_weight(&ex.w2, "").is_ok()
        }),
        LatentMoeExperts::Stacked(s) => match (&s.w1, &s.w2) {
            (StackedMat::Native(_), StackedMat::Native(_)) => true,
            (StackedMat::Quant(w1), StackedMat::Quant(w2)) => {
                table_mat_regions(w1).is_ok() && table_mat_regions(w2).is_ok()
            }
            _ => false,
        },
    }
}

/// Planned device VRAM footprint of a Mistral 5 layer's routed experts.
pub(super) fn planned_mistral5_experts_footprint(
    moe: &LatentShortcutMoeLayer,
    custom_budget: bool,
) -> Result<usize, DeviceError> {
    let maybe_round = |b: usize| if custom_budget { b } else { granule_round(b) };
    match &moe.experts {
        LatentMoeExperts::Separate(list) => {
            let mut seen = WeightSeen::new();
            let mut total = 0usize;
            for ex in list {
                account_weight(&ex.w1, &mut seen, &mut total)?;
                account_weight(&ex.w2, &mut seen, &mut total)?;
            }
            Ok(if custom_budget {
                total
            } else {
                weight_seen_footprint(&seen, total)
            })
        }
        LatentMoeExperts::Stacked(s) => match (&s.w1, &s.w2) {
            (StackedMat::Native(w1), StackedMat::Native(w2)) => {
                let mut total = 0usize;
                for nat in [w1, w2] {
                    total = total
                        .saturating_add(maybe_round(nat.layout.codes_len as usize))
                        .saturating_add(maybe_round(nat.layout.scales_len as usize));
                    if nat.layout.factors_off.is_some() {
                        total = total.saturating_add(maybe_round(nat.layout.factors_len as usize));
                    }
                }
                Ok(total)
            }
            (StackedMat::Quant(w1), StackedMat::Quant(w2)) => {
                let desc_bytes = s
                    .experts
                    .checked_mul(std::mem::size_of::<crate::ffi::QuantTableExpertDesc>())
                    .ok_or_else(|| shape("mistral5 experts", "overflow"))?;
                let mut total = 0usize;
                for mat in [w1, w2] {
                    let reg = table_mat_regions(mat)?;
                    total = total
                        .saturating_add(maybe_round(reg.data.len()))
                        .saturating_add(maybe_round(reg.scales.len()))
                        .saturating_add(maybe_round(desc_bytes));
                }
                Ok(total)
            }
            _ => Err(unsupported(
                "mistral5: stacked dense latent experts cannot be placed on CUDA device",
            )),
        },
    }
}

fn planned_mistral5_shared_bytes(
    w1: &mantle_engine::runtime::Weight,
    w2: &mantle_engine::runtime::Weight,
    hidden: usize,
    custom_budget: bool,
) -> Result<usize, DeviceError> {
    let mut seen = WeightSeen::new();
    let mut total = 0usize;
    account_weight(w1, &mut seen, &mut total)?;
    account_weight(w2, &mut seen, &mut total)?;
    let weight_bytes = if custom_budget {
        total
    } else {
        weight_seen_footprint(&seen, total)
    };
    let norm_bytes = hidden
        .checked_mul(4)
        .ok_or_else(|| shape("mistral5 shared", "overflow"))?;
    weight_bytes
        .checked_add(norm_bytes)
        .ok_or_else(|| shape("mistral5 shared", "overflow"))
}

/// Exact weight bytes and granule-rounded VRAM footprint for a Mistral 5 dense FFN layer.
pub(super) fn mistral5_dense_ffn_weight_bytes_and_footprint(
    layer: &Layer,
    index: usize,
) -> Result<(usize, usize), DeviceError> {
    let m5 = mistral5_layer(layer, index)?;
    match &m5.ffn {
        Mistral5Ffn::Dense { w1, w2, .. } => {
            let mut seen = WeightSeen::new();
            let mut total = 0usize;
            account_weight(w1, &mut seen, &mut total)?;
            account_weight(w2, &mut seen, &mut total)?;
            Ok((total, weight_seen_footprint(&seen, total)))
        }
        _ => Ok((0, 0)),
    }
}

/// Plans per-layer MoE routed-expert and shared-expert residency for Mistral 5 models.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_mistral5_moe_residency(
    instance: &Instance,
    placement: MoePlacement,
    kv_type: DeviceKvType,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<super::placement::LayerResidency, DeviceError> {
    let n = instance.layers.len();
    let hidden = instance.config.embedding_length;
    let is_moe = |index: usize| {
        mistral5_layer(&instance.layers[index], index)
            .is_ok_and(|m5| matches!(m5.ffn, Mistral5Ffn::Moe { .. }))
    };
    let has_shared = |index: usize| {
        mistral5_layer(&instance.layers[index], index)
            .is_ok_and(|m5| matches!(&m5.ffn, Mistral5Ffn::Moe { moe, .. } if moe.shared.is_some()))
    };
    match placement {
        MoePlacement::DeviceOnly => {
            let moe_on_device = (0..n).map(is_moe).collect();
            let shared_on_device = (0..n).map(has_shared).collect();
            Ok((moe_on_device, shared_on_device, vec![false; n], vec![0; n]))
        }
        MoePlacement::HostOnly | MoePlacement::Auto => {
            let mut moe_on_device = vec![false; n];
            let mut shared_on_device = vec![false; n];
            let base_matrices = if custom_budget {
                super::budget::planned_weight_bytes_with(
                    instance,
                    false,
                    &moe_on_device,
                    &shared_on_device,
                )?
            } else {
                super::budget::planned_weight_footprint_with(
                    instance,
                    false,
                    &moe_on_device,
                    &shared_on_device,
                )?
            };
            let (base_aux, _) =
                super::budget::planned_aux_bytes(instance, &moe_on_device, &shared_on_device, 1)?;
            let kv_reserve = super::placement::moe_kv_reserve(
                instance,
                kv_type,
                1,
                None,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let mut running = base_matrices
                .saturating_add(base_aux)
                .saturating_add(scratch_bytes)
                .saturating_add(kv_reserve);
            for (index, layer) in instance.layers.iter().enumerate() {
                let m5 = mistral5_layer(layer, index)?;
                let Mistral5Ffn::Moe { moe, .. } = &m5.ffn else {
                    continue;
                };
                let Some(sh) = &moe.shared else {
                    continue;
                };
                if require_device_weight(&sh.w1, "").is_err()
                    || require_device_weight(&sh.w2, "").is_err()
                {
                    continue;
                }
                let sh_fp = planned_mistral5_shared_bytes(&sh.w1, &sh.w2, hidden, custom_budget)?;
                if running.saturating_add(sh_fp) <= budget {
                    shared_on_device[index] = true;
                    running = running.saturating_add(sh_fp);
                }
            }
            if placement == MoePlacement::Auto {
                for (index, layer) in instance.layers.iter().enumerate() {
                    let m5 = mistral5_layer(layer, index)?;
                    let Mistral5Ffn::Moe { moe, .. } = &m5.ffn else {
                        continue;
                    };
                    if !supports_device_latent_experts(moe) {
                        continue;
                    }
                    let extra_shared = if let Some(sh) = &moe.shared
                        && !shared_on_device[index]
                    {
                        if require_device_weight(&sh.w1, "").is_err()
                            || require_device_weight(&sh.w2, "").is_err()
                        {
                            continue;
                        }
                        planned_mistral5_shared_bytes(&sh.w1, &sh.w2, hidden, custom_budget)?
                    } else {
                        0
                    };
                    let fp = planned_mistral5_experts_footprint(moe, custom_budget)?;
                    let needed = fp.saturating_add(extra_shared);
                    if running.saturating_add(needed) <= budget {
                        moe_on_device[index] = true;
                        if moe.shared.is_some() {
                            shared_on_device[index] = true;
                        }
                        running = running.saturating_add(needed);
                    }
                }
            }
            Ok((moe_on_device, shared_on_device, vec![false; n], vec![0; n]))
        }
    }
}

/// Validates a Mistral 5 instance before any device allocations.
pub(super) fn validate_mistral5(
    instance: &Instance,
    kv_type: DeviceKvType,
    placement: MoePlacement,
    specache: Option<&DeviceSpecacheOptions>,
) -> Result<(), DeviceError> {
    if specache.is_some() {
        return Err(unsupported(
            "SpeCache does not support mistral_large5 models",
        ));
    }
    let cfg = mistral5_cfg(instance)?;
    let globals = mistral5_globals(instance)?;
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    if hidden == 0 || vocab == 0 || instance.max_context == 0 || instance.layers.is_empty() {
        return Err(unsupported(
            "mistral5: model dimensions, layers, and context length must be positive",
        ));
    }
    let streams = cfg.num_residual_streams;
    if streams == 0 || globals.wide_residual_readout.len() != streams {
        return Err(shape(
            "wide_residual_readout",
            "mistral5 wide residual readout length mismatch",
        ));
    }
    if instance.head_input.norm().is_none_or(|n| n.len() != hidden) {
        return Err(shape("output_norm", "mistral5 output norm width mismatch"));
    }
    require_device_embedding(&instance.embeddings)?;
    if instance.embeddings.cols() != hidden || instance.embeddings.rows() < vocab {
        return Err(shape(
            instance.embeddings.name(),
            "mistral5 embedding shape mismatch",
        ));
    }
    require_device_weight(&instance.output, "output projection")?;
    check_weight_shape(&instance.output, hidden, vocab, "output projection")?;

    for (index, layer) in instance.layers.iter().enumerate() {
        let what = |detail: &str| unsupported(format!("mistral5 layer {index}: {detail}"));
        let m5 = mistral5_layer(layer, index)?;
        let Some((attn_norm, _)) = layer.single_norms() else {
            return Err(what("missing attention_norm"));
        };
        if attn_norm.len() != hidden {
            return Err(what("attention_norm width mismatch"));
        }
        check_wide_conn(&m5.attn_conn, streams, &what)?;
        if let Some(gdp) = layer.gdp.as_deref() {
            super::latent_loop::validate_gdp(gdp, hidden, index, true, &what)?;
        } else {
            let heads = if layer.head_count > 0 {
                layer.head_count
            } else {
                instance.head_count
            };
            let kv_heads = layer.head_kv;
            let head_dim = layer.head_dim;
            if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) {
                return Err(what("invalid full_attention head geometry"));
            }
            let q_dim = heads * head_dim;
            let kv_stride = kv_heads * head_dim;
            if kv_type == DeviceKvType::Q8
                && (!head_dim.is_multiple_of(32) || !kv_stride.is_multiple_of(32))
            {
                return Err(what(
                    "Q8 KV cache requires head_dim and kv_stride to be multiples of 32",
                ));
            }
            if kv_type == DeviceKvType::Fp4 && !matches!(head_dim, 32 | 64 | 128 | 256 | 512) {
                return Err(what(
                    "FP4 KV cache requires head_dim in {32, 64, 128, 256, 512}",
                ));
            }
            let wq = layer.wq.as_ref().ok_or_else(|| what("missing wq"))?;
            let wk = layer.wk.as_ref().ok_or_else(|| what("missing wk"))?;
            let wv = layer.wv.as_ref().ok_or_else(|| what("missing wv"))?;
            let wo = layer.wo.as_ref().ok_or_else(|| what("missing wo"))?;
            check_weight_shape(wq, hidden, q_dim, "wq")?;
            check_weight_shape(wk, hidden, kv_stride, "wk")?;
            check_weight_shape(wv, hidden, kv_stride, "wv")?;
            check_weight_shape(wo, q_dim, hidden, "wo")?;
            for (w, n) in [(wq, "wq"), (wk, "wk"), (wv, "wv"), (wo, "wo")] {
                require_device_weight(w, &format!("layer {index} {n}"))?;
            }
            if let DsaIndexerMode::Full(idx) = &m5.dsa_indexer {
                if idx.heads == 0 || idx.head_dim == 0 || idx.topk == 0 {
                    return Err(what("invalid DSA indexer dimensions"));
                }
                check_weight_shape(&idx.wq_b, hidden, idx.heads * idx.head_dim, "dsa.wq_b")?;
                check_weight_shape(&idx.wk, hidden, idx.head_dim, "dsa.wk")?;
                check_weight_shape(&idx.weights_proj, hidden, idx.heads, "dsa.weights_proj")?;
                require_device_weight(&idx.wq_b, &format!("layer {index} dsa.wq_b"))?;
                require_device_weight(&idx.wk, &format!("layer {index} dsa.wk"))?;
                require_device_weight(
                    &idx.weights_proj,
                    &format!("layer {index} dsa.weights_proj"),
                )?;
                if idx.q_norm.len() != hidden
                    || idx.q_norm_bias.len() != hidden
                    || idx.k_norm.len() != idx.head_dim
                    || idx.k_norm_bias.len() != idx.head_dim
                {
                    return Err(what("DSA norm vector length mismatch"));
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
                check_wide_conn(ffn_conn, streams, &what)?;
                if ffn_norm.len() != hidden {
                    return Err(what("ffn_norm width mismatch"));
                }
                let inter = w1.rows();
                if inter == 0 {
                    return Err(what("dense ffn width is zero"));
                }
                check_weight_shape(w1, hidden, inter, "ffn.w1")?;
                check_weight_shape(w2, inter, hidden, "ffn.w2")?;
                if placement == MoePlacement::DeviceOnly {
                    require_device_weight(w1, &format!("layer {index} ffn.w1"))?;
                    require_device_weight(w2, &format!("layer {index} ffn.w2"))?;
                }
            }
            Mistral5Ffn::Moe {
                ffn_conn,
                ffn_norm,
                moe,
            } => {
                check_wide_conn(ffn_conn, streams, &what)?;
                if moe.shortcut_read_logit.len() != streams || moe.shortcut_pre_norm.len() != hidden
                {
                    return Err(what("shortcut MoE vector length mismatch"));
                }
                let latent = moe.down_proj.rows();
                let num_experts = moe.experts.len();
                if latent == 0 || num_experts == 0 || moe.top_k == 0 || moe.top_k > 32 {
                    return Err(what("invalid latent shortcut MoE geometry"));
                }
                check_weight_shape(&moe.down_proj, hidden, latent, "moe.down_proj")?;
                check_weight_shape(&moe.up_proj, latent, hidden, "moe.up_proj")?;
                check_weight_shape(&moe.router, hidden, num_experts, "moe.router")?;
                require_device_weight(&moe.down_proj, &format!("layer {index} moe.down_proj"))?;
                require_device_weight(&moe.up_proj, &format!("layer {index} moe.up_proj"))?;
                require_device_weight(&moe.router, &format!("layer {index} moe.router"))?;
                if let Some(ln) = &moe.latent_norm
                    && ln.len() != latent
                {
                    return Err(what("moe latent_norm length mismatch"));
                }
                if let Some(rb) = &moe.router_biases
                    && rb.len() != num_experts
                {
                    return Err(what("moe router_biases length mismatch"));
                }
                match &moe.experts {
                    LatentMoeExperts::Separate(list) => {
                        for (e, ex) in list.iter().enumerate() {
                            let eh = ex.w1.rows();
                            check_weight_shape(&ex.w1, latent, eh, "moe.expert.w1")?;
                            check_weight_shape(&ex.w2, eh, latent, "moe.expert.w2")?;
                            if placement == MoePlacement::DeviceOnly {
                                require_device_weight(
                                    &ex.w1,
                                    &format!("layer {index} expert {e} w1"),
                                )?;
                                require_device_weight(
                                    &ex.w2,
                                    &format!("layer {index} expert {e} w2"),
                                )?;
                            }
                        }
                    }
                    LatentMoeExperts::Stacked(s) => {
                        if s.expert_hidden == 0
                            || s.latent != latent
                            || s.w1.rows() != s.experts * s.expert_hidden
                            || s.w1.cols() != latent
                            || s.w2.rows() != s.experts * latent
                            || s.w2.cols() != s.expert_hidden
                        {
                            return Err(what("invalid stacked latent MoE expert shape"));
                        }
                        if placement == MoePlacement::DeviceOnly
                            && !supports_device_latent_experts(moe)
                        {
                            return Err(what(
                                "stacked latent experts require native NVFP4/MXFP4/MXFP8 or level-table quant for DeviceOnly placement",
                            ));
                        }
                    }
                }
                if let Some(sh) = &moe.shared {
                    let sn = ffn_norm
                        .as_ref()
                        .ok_or_else(|| what("missing shared ffn_norm"))?;
                    if sn.len() != hidden {
                        return Err(what("shared ffn_norm width mismatch"));
                    }
                    let sh_w = sh.w1.rows();
                    check_weight_shape(&sh.w1, hidden, sh_w, "moe.shared.w1")?;
                    check_weight_shape(&sh.w2, sh_w, hidden, "moe.shared.w2")?;
                    if placement == MoePlacement::DeviceOnly {
                        require_device_weight(&sh.w1, &format!("layer {index} shared.w1"))?;
                        require_device_weight(&sh.w2, &format!("layer {index} shared.w2"))?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_wide_conn(
    conn: &WideResidualConn,
    streams: usize,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    if conn.read_logit.len() != streams
        || conn.write_logit.len() != streams
        || conn.retention_logit.len() != streams
    {
        return Err(what("wide residual connection logit length mismatch"));
    }
    Ok(())
}

pub(super) fn dims_of_mistral5(instance: &Instance) -> Result<Dims, DeviceError> {
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let mut n_head = instance.head_count.max(1);
    let mut max_ffn = 1usize;
    let mut max_q_dim = 1usize;
    let mut max_kv_stride = 1usize;
    let mut max_aux_in = hidden;
    for (index, layer) in instance.layers.iter().enumerate() {
        let m5 = mistral5_layer(layer, index)?;
        if let Some(gdp) = layer.gdp.as_deref() {
            max_aux_in = max_aux_in.max(gdp.v_dim());
        } else {
            let heads = if layer.head_count > 0 {
                layer.head_count
            } else {
                instance.head_count
            };
            n_head = n_head.max(heads);
            max_q_dim = max_q_dim.max(heads * layer.head_dim);
            max_kv_stride = max_kv_stride.max(layer.head_kv * layer.head_dim);
        }
        match &m5.ffn {
            Mistral5Ffn::None => {}
            Mistral5Ffn::Dense { w1, .. } => {
                max_ffn = max_ffn.max(w1.rows());
            }
            Mistral5Ffn::Moe { moe, .. } => {
                max_aux_in = max_aux_in.max(moe.down_proj.rows());
                match &moe.experts {
                    LatentMoeExperts::Separate(list) => {
                        for ex in list {
                            max_ffn = max_ffn.max(ex.w1.rows());
                        }
                    }
                    LatentMoeExperts::Stacked(s) => {
                        max_ffn = max_ffn.max(s.expert_hidden);
                    }
                }
                if let Some(sh) = &moe.shared {
                    max_ffn = max_ffn.max(sh.w1.rows());
                }
            }
        }
    }
    Ok(Dims {
        hidden,
        vocab,
        max_ffn,
        head_count: n_head,
        max_q_dim,
        max_fused_q_dim: 0,
        max_kv_stride,
        max_delta_key_dim: 0,
        max_delta_value_dim: 0,
        max_delta_conv_dim: 0,
        max_delta_value_heads: 0,
        max_mamba_proj: 0,
        max_mamba_inner: 0,
        max_mamba_conv_channels: 0,
        max_mamba_heads: 0,
        ple_hidden: 0,
        ple_layer_count: 0,
        max_gate_concat: max_aux_in,
        has_v_norm: false,
        streams: 0,
        max_stream_rank: 0,
        max_ngram_embed: 0,
        max_qsa_heads: 0,
        max_qsa_head_dim: 0,
        max_qsa_keep: 0,
        max_qsa_selected_len: 0,
        max_qsa_blocks: 0,
        max_context: instance.max_context,
    })
}

pub(super) fn account_mistral5_weights(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    dense_ffn_on_device: Option<&[bool]>,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    for (index, layer) in instance.layers.iter().enumerate() {
        let m5 = mistral5_layer(layer, index)?;
        if let Some(gdp) = layer.gdp.as_deref() {
            for w in [
                &gdp.q_proj,
                &gdp.k_proj,
                &gdp.v_proj,
                &gdp.a_proj,
                &gdp.b_proj,
                &gdp.z_proj,
                &gdp.out_proj,
            ] {
                account_weight(w, seen, total)?;
            }
        } else {
            for w in [
                layer.wq.as_ref().expect("validated"),
                layer.wk.as_ref().expect("validated"),
                layer.wv.as_ref().expect("validated"),
                layer.wo.as_ref().expect("validated"),
            ] {
                account_weight(w, seen, total)?;
            }
            if let DsaIndexerMode::Full(idx) = &m5.dsa_indexer {
                account_weight(&idx.wq_b, seen, total)?;
                account_weight(&idx.wk, seen, total)?;
                account_weight(&idx.weights_proj, seen, total)?;
            }
        }
        match &m5.ffn {
            Mistral5Ffn::None => {}
            Mistral5Ffn::Dense { w1, w2, .. } => {
                if dense_ffn_on_device.is_none_or(|mask| mask[index]) {
                    account_weight(w1, seen, total)?;
                    account_weight(w2, seen, total)?;
                }
            }
            Mistral5Ffn::Moe { moe, .. } => {
                account_weight(&moe.down_proj, seen, total)?;
                account_weight(&moe.up_proj, seen, total)?;
                account_weight(&moe.router, seen, total)?;
                if moe_on_device[index]
                    && let LatentMoeExperts::Separate(list) = &moe.experts
                {
                    for ex in list {
                        account_weight(&ex.w1, seen, total)?;
                        account_weight(&ex.w2, seen, total)?;
                    }
                }
                if (moe_on_device[index] || shared_on_device[index])
                    && let Some(sh) = &moe.shared
                {
                    account_weight(&sh.w1, seen, total)?;
                    account_weight(&sh.w2, seen, total)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn planned_mistral5_aux_bytes(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
) -> Result<(usize, usize), DeviceError> {
    let cfg = mistral5_cfg(instance)?;
    let streams = cfg.num_residual_streams;
    let hidden = instance.config.embedding_length;
    let mut bytes = 0usize;
    let mut count = 0usize;
    let add_f32 = |bytes: &mut usize, count: &mut usize, elems: usize| -> Result<(), DeviceError> {
        let add = elems
            .checked_mul(4)
            .ok_or_else(|| shape("mistral5 aux", "overflow"))?;
        *bytes = bytes
            .checked_add(add)
            .ok_or_else(|| shape("mistral5 aux", "overflow"))?;
        *count += 1;
        Ok(())
    };
    add_f32(&mut bytes, &mut count, streams)?; // wide_residual_readout
    for (index, layer) in instance.layers.iter().enumerate() {
        let m5 = mistral5_layer(layer, index)?;
        add_f32(&mut bytes, &mut count, hidden)?; // attn_norm
        add_f32(&mut bytes, &mut count, streams)?; // attn read_logit
        add_f32(&mut bytes, &mut count, streams)?; // attn write_logit
        add_f32(&mut bytes, &mut count, streams)?; // attn retention_logit
        if let Some(gdp) = layer.gdp.as_deref() {
            add_f32(&mut bytes, &mut count, gdp.conv.rows * gdp.conv.cols)?;
            add_f32(&mut bytes, &mut count, gdp.norm.len())?;
            add_f32(&mut bytes, &mut count, gdp.a_log.len())?;
            add_f32(&mut bytes, &mut count, gdp.dt_bias.len())?;
            let conv_state = gdp.conv.cols.saturating_sub(1) * gdp.conv_dim();
            let ssm_state = gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim;
            add_f32(&mut bytes, &mut count, conv_state.max(1))?;
            add_f32(&mut bytes, &mut count, ssm_state)?;
        } else if let DsaIndexerMode::Full(idx) = &m5.dsa_indexer {
            add_f32(&mut bytes, &mut count, hidden)?; // q_norm
            add_f32(&mut bytes, &mut count, hidden)?; // q_norm_bias
            add_f32(&mut bytes, &mut count, idx.head_dim)?; // k_norm
            add_f32(&mut bytes, &mut count, idx.head_dim)?; // k_norm_bias
        }
        match &m5.ffn {
            Mistral5Ffn::None => {}
            Mistral5Ffn::Dense { .. } => {
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, hidden)?; // ffn_norm
            }
            Mistral5Ffn::Moe { moe, .. } => {
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, streams)?;
                add_f32(&mut bytes, &mut count, streams)?; // shortcut_read_logit
                add_f32(&mut bytes, &mut count, hidden)?; // shortcut_pre_norm
                if let Some(ln) = &moe.latent_norm {
                    add_f32(&mut bytes, &mut count, ln.len())?;
                }
                if let Some(rb) = &moe.router_biases {
                    add_f32(&mut bytes, &mut count, rb.len())?;
                }
                if moe.shared.is_some() && (moe_on_device[index] || shared_on_device[index]) {
                    add_f32(&mut bytes, &mut count, hidden)?; // shared ffn_norm
                }
                if moe_on_device[index]
                    && let LatentMoeExperts::Stacked(s) = &moe.experts
                {
                    match (&s.w1, &s.w2) {
                        (StackedMat::Native(w1), StackedMat::Native(w2)) => {
                            for nat in [w1, w2] {
                                let pb = NativeExpertWeights::planned_bytes(&nat.layout);
                                bytes = bytes
                                    .checked_add(pb)
                                    .ok_or_else(|| shape("mistral5 aux", "overflow"))?;
                                count += 2 + usize::from(nat.layout.factors_off.is_some());
                            }
                        }
                        (StackedMat::Quant(w1), StackedMat::Quant(w2)) => {
                            let (b1, c1) = TableExpertMatrix::planned_stacked_bytes(
                                w1,
                                s.experts,
                                s.expert_hidden,
                            )?;
                            let (b2, c2) =
                                TableExpertMatrix::planned_stacked_bytes(w2, s.experts, s.latent)?;
                            bytes = bytes
                                .checked_add(b1)
                                .and_then(|v| v.checked_add(b2))
                                .ok_or_else(|| shape("mistral5 aux", "overflow"))?;
                            count += c1 + c2;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok((bytes, count))
}

pub(super) fn planned_mistral5_kv_rounded(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("mistral5 kv", "allocation size overflows usize");
    let round = |bytes: usize| -> Result<usize, DeviceError> {
        if granule <= 1 || bytes == 0 {
            return Ok(bytes);
        }
        bytes
            .checked_add(granule - 1)
            .map(|v| (v / granule) * granule)
            .ok_or_else(overflow)
    };
    let kv_pair_bytes = |rows: usize, stride: usize| -> Result<usize, DeviceError> {
        let elems = rows.checked_mul(stride).ok_or_else(overflow)?;
        match kv_type {
            DeviceKvType::F16 => round(elems.checked_mul(2).ok_or_else(overflow)?)?
                .checked_mul(2)
                .ok_or_else(overflow),
            DeviceKvType::Q8 => {
                let bpr = stride / 32;
                let data = round(elems)?;
                let scales = round(rows.checked_mul(bpr * 4).ok_or_else(overflow)?)?;
                data.checked_add(scales)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)
            }
            DeviceKvType::Fp4 => {
                let data = round(rows.checked_mul(stride / 2).ok_or_else(overflow)?)?;
                let scales = round(rows.checked_mul(stride / 16).ok_or_else(overflow)?)?;
                data.checked_add(scales)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)
            }
        }
    };
    let mut total = 0usize;
    let mut max_dsa_topk = 0usize;
    let mut max_kv_stride = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.gdp.is_some() {
            continue;
        }
        let kv_stride = layer.head_kv * layer.head_dim;
        max_kv_stride = max_kv_stride.max(kv_stride);
        let pair_bytes = kv_pair_bytes(context, kv_stride)?;
        total = total.checked_add(pair_bytes).ok_or_else(overflow)?;
        let m5 = mistral5_layer(layer, index)?;
        if let DsaIndexerMode::Full(idx) = &m5.dsa_indexer {
            max_dsa_topk = max_dsa_topk.max(idx.topk);
            let key_bytes = round(context.checked_mul(idx.head_dim * 4).ok_or_else(overflow)?)?;
            let sel_bytes = round(idx.topk.checked_mul(4).ok_or_else(overflow)?)?;
            let pk_bytes = round(context.checked_mul(8).ok_or_else(overflow)?)?;
            total = total
                .checked_add(key_bytes)
                .and_then(|v| v.checked_add(sel_bytes))
                .and_then(|v| v.checked_add(pk_bytes))
                .ok_or_else(overflow)?;
        }
    }
    if max_dsa_topk > 0 && max_kv_stride > 0 {
        total = total
            .checked_add(kv_pair_bytes(max_dsa_topk, max_kv_stride)?)
            .ok_or_else(overflow)?;
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// Device structs
// ---------------------------------------------------------------------------

struct DeviceWideConn {
    read_logit: DeviceBuffer,
    write_logit: DeviceBuffer,
    retention_logit: DeviceBuffer,
}

impl DeviceWideConn {
    fn upload(cuda: &Cuda, conn: &WideResidualConn) -> Result<Self, DeviceError> {
        Ok(Self {
            read_logit: upload_values(cuda, &conn.read_logit)?,
            write_logit: upload_values(cuda, &conn.write_logit)?,
            retention_logit: upload_values(cuda, &conn.retention_logit)?,
        })
    }

    fn aux_byte_len(&self) -> usize {
        self.read_logit.byte_len() + self.write_logit.byte_len() + self.retention_logit.byte_len()
    }
}

struct DeviceMistral5Gdp {
    q_proj: Resident,
    k_proj: Resident,
    v_proj: Resident,
    a_proj: Resident,
    b_proj: Resident,
    z_proj: Resident,
    out_proj: Resident,
    conv_kernel: DeviceBuffer,
    norm: DeviceBuffer,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
    num_key_heads: usize,
    num_value_heads: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    num_householder: usize,
    conv_klen: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    v_proj_dim: usize,
    conv_dim: usize,
    l2_eps: f32,
    decay_lower_bound: Option<f32>,
    channel_order: GdpChannelOrder,
    head_major: bool,
    norm_before_gate: bool,
    conv_state: DeviceBuffer,
    ssm_state: DeviceBuffer,
}

impl DeviceMistral5Gdp {
    fn aux_byte_len(&self) -> usize {
        self.conv_kernel.byte_len()
            + self.norm.byte_len()
            + self.a_log.byte_len()
            + self.dt_bias.byte_len()
            + self.conv_state.byte_len()
            + self.ssm_state.byte_len()
    }

    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        scale_f32_in_place(cuda, &mut self.conv_state, 0.0)?;
        scale_f32_in_place(cuda, &mut self.ssm_state, 0.0)?;
        Ok(())
    }
}

struct DeviceDsaIndexerStatic {
    wq_b: Resident,
    wk: Resident,
    q_norm: DeviceBuffer,
    q_norm_bias: DeviceBuffer,
    k_norm: DeviceBuffer,
    k_norm_bias: DeviceBuffer,
    weights_proj: Resident,
    heads: usize,
    head_dim: usize,
    topk: usize,
    norm_eps: f32,
}

impl DeviceDsaIndexerStatic {
    fn aux_byte_len(&self) -> usize {
        self.q_norm.byte_len()
            + self.q_norm_bias.byte_len()
            + self.k_norm.byte_len()
            + self.k_norm_bias.byte_len()
    }
}

struct DeviceDsaIndexer {
    wq_b: Resident,
    wk: Resident,
    q_norm: DeviceBuffer,
    q_norm_bias: DeviceBuffer,
    k_norm: DeviceBuffer,
    k_norm_bias: DeviceBuffer,
    weights_proj: Resident,
    heads: usize,
    head_dim: usize,
    topk: usize,
    norm_eps: f32,
    key_cache: DeviceBuffer,
    selected_indices: DeviceBuffer,
    packed_keys: DeviceBuffer,
    last_sparse_count: usize,
}

enum DeviceDsaModeStatic {
    None,
    Full(Box<DeviceDsaIndexerStatic>),
    Shared { source_block: usize },
}

enum DeviceDsaMode {
    None,
    Full(Box<DeviceDsaIndexer>),
    Shared { source_block: usize },
}

struct DeviceFullAttnStatic {
    wq: Resident,
    wk: Resident,
    wv: Resident,
    wo: Resident,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_stride: usize,
    scale: f32,
    dsa: DeviceDsaModeStatic,
}

struct DeviceFullAttn {
    wq: Resident,
    wk: Resident,
    wv: Resident,
    wo: Resident,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_stride: usize,
    scale: f32,
    kv: DeviceKv,
    dsa: DeviceDsaMode,
}

enum DeviceMixerStatic {
    Gdp(Box<DeviceMistral5Gdp>),
    FullAttn(Box<DeviceFullAttnStatic>),
}

enum DeviceMixer {
    Gdp(Box<DeviceMistral5Gdp>),
    FullAttn(Box<DeviceFullAttn>),
}

struct DeviceLatentExpert {
    w1: Resident,
    w2: Resident,
    expert_hidden: usize,
}

enum DeviceLatentExperts {
    Separate(Vec<DeviceLatentExpert>),
    DeviceNative {
        w1: NativeExpertWeights,
        w2: NativeExpertWeights,
        expert_hidden: usize,
    },
    DeviceTable {
        w1: TableExpertMatrix,
        w2: TableExpertMatrix,
        expert_hidden: usize,
    },
    Host {
        experts: LatentMoeExperts,
        expert_hidden: usize,
    },
}

impl DeviceLatentExperts {
    fn aux_byte_len(&self) -> usize {
        match self {
            Self::Separate(_) | Self::Host { .. } => 0,
            Self::DeviceNative { w1, w2, .. } => w1.byte_len() + w2.byte_len(),
            Self::DeviceTable { w1, w2, .. } => w1.byte_len() + w2.byte_len(),
        }
    }

    fn is_host(&self) -> bool {
        matches!(self, Self::Host { .. })
    }

    fn host_weight_bytes(&self) -> usize {
        match self {
            Self::Host { experts, .. } => match experts {
                LatentMoeExperts::Separate(list) => list
                    .iter()
                    .map(|e| e.w1.raw().len() + e.w2.raw().len())
                    .sum(),
                LatentMoeExperts::Stacked(s) => s.w1.raw().len() + s.w2.raw().len(),
            },
            _ => 0,
        }
    }

    fn max_expert_hidden(&self) -> usize {
        match self {
            Self::Separate(list) => list.iter().map(|e| e.expert_hidden).max().unwrap_or(1),
            Self::DeviceNative { expert_hidden, .. }
            | Self::DeviceTable { expert_hidden, .. }
            | Self::Host { expert_hidden, .. } => *expert_hidden,
        }
    }
}

struct Mistral5HostScratch {
    indices_usize: Vec<usize>,
    lat_in: Vec<f32>,
    lat_acc: Vec<f32>,
    expert_act: Vec<f32>,
    latent_expert: Vec<f32>,
    dense_in: Vec<f32>,
    dense_out: Vec<f32>,
    dense_act: Vec<f32>,
    shared_norm_tmp: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
    batch_in: Vec<f32>,
    batch_out: Vec<f32>,
    batch_idx: Vec<i32>,
    batch_w: Vec<f32>,
}

impl Mistral5HostScratch {
    fn alloc(s: &ScratchSizes) -> Self {
        let blocks = s
            .hidden
            .max(s.max_ffn)
            .max(s.max_latent)
            .max(s.max_expert_hidden)
            .max(1)
            .div_ceil(32);
        Self {
            indices_usize: vec![0; s.max_top_k],
            lat_in: vec![0.0; s.max_latent],
            lat_acc: vec![0.0; s.max_latent],
            expert_act: vec![0.0; s.max_expert_hidden],
            latent_expert: vec![0.0; s.max_latent],
            dense_in: vec![0.0; s.hidden],
            dense_out: vec![0.0; s.hidden],
            dense_act: vec![0.0; s.max_ffn],
            shared_norm_tmp: vec![0.0; s.hidden],
            quant_q16: vec![0; blocks * 32],
            quant_scales: vec![0.0; blocks],
            batch_in: Vec::new(),
            batch_out: Vec::new(),
            batch_idx: Vec::new(),
            batch_w: Vec::new(),
        }
    }
}

enum DeviceLatentShared {
    Device(DeviceBuffer, Resident, Resident, usize),
    Host(super::mistral5_host::Mistral5HostSharedFfn),
}

impl DeviceLatentShared {
    fn aux_byte_len(&self) -> usize {
        match self {
            Self::Device(n, ..) => n.byte_len(),
            Self::Host(_) => 0,
        }
    }

    fn host_weight_bytes(&self) -> usize {
        match self {
            Self::Device(..) => 0,
            Self::Host(h) => h.host_weight_bytes(),
        }
    }
}

struct DeviceLatentMoe {
    shortcut_read_logit: DeviceBuffer,
    shortcut_pre_norm: DeviceBuffer,
    down_proj: Resident,
    latent_norm: Option<DeviceBuffer>,
    up_proj: Resident,
    router: Resident,
    router_biases: Option<DeviceBuffer>,
    top_k: usize,
    routed_scale: f32,
    bias_in_logit_space: bool,
    latent_dim: usize,
    num_experts: usize,
    experts: DeviceLatentExperts,
    shared: Option<DeviceLatentShared>,
}

impl DeviceLatentMoe {
    fn aux_byte_len(&self) -> usize {
        self.shortcut_read_logit.byte_len()
            + self.shortcut_pre_norm.byte_len()
            + self.latent_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self
                .router_biases
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.experts.aux_byte_len()
            + self
                .shared
                .as_ref()
                .map_or(0, DeviceLatentShared::aux_byte_len)
    }
}

#[allow(clippy::large_enum_variant)]
enum DeviceMistral5Ffn {
    None,
    Dense {
        ffn_conn: DeviceWideConn,
        ffn_norm: DeviceBuffer,
        w1: Resident,
        w2: Resident,
        inter: usize,
    },
    HostDense {
        ffn_conn: DeviceWideConn,
        ffn_norm: DeviceBuffer,
        host: super::mistral5_host::Mistral5HostDenseFfn,
    },
    Moe {
        ffn_conn: DeviceWideConn,
        moe: Box<DeviceLatentMoe>,
    },
}

impl DeviceMistral5Ffn {
    fn aux_byte_len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Dense {
                ffn_conn, ffn_norm, ..
            }
            | Self::HostDense {
                ffn_conn, ffn_norm, ..
            } => ffn_conn.aux_byte_len() + ffn_norm.byte_len(),
            Self::Moe { ffn_conn, moe } => ffn_conn.aux_byte_len() + moe.aux_byte_len(),
        }
    }
}

struct DeviceMistral5LayerStatic {
    attn_norm: DeviceBuffer,
    attn_conn: DeviceWideConn,
    mixer: DeviceMixerStatic,
    ffn: DeviceMistral5Ffn,
}

struct DeviceMistral5Layer {
    attn_norm: DeviceBuffer,
    attn_conn: DeviceWideConn,
    mixer: DeviceMixer,
    ffn: DeviceMistral5Ffn,
}

/// Single-token device scratch for Mistral 5.
pub(super) struct Mistral5DeviceScratch {
    streams: DeviceBuffer,
    pre_mixer_streams: DeviceBuffer,
    read_buf: DeviceBuffer,
    norm_buf: DeviceBuffer,
    mixer_out: DeviceBuffer,
    ffn_out: DeviceBuffer,
    ffn_act: DeviceBuffer,
    // GDP scratch
    gdp_q: DeviceBuffer,
    gdp_k: DeviceBuffer,
    gdp_v: DeviceBuffer,
    gdp_z: DeviceBuffer,
    gdp_a: DeviceBuffer,
    gdp_b: DeviceBuffer,
    gdp_mixed: DeviceBuffer,
    gdp_conv: DeviceBuffer,
    gdp_out: DeviceBuffer,
    // DSA scratch
    dsa_q_norm: DeviceBuffer,
    dsa_q: DeviceBuffer,
    dsa_k_raw: DeviceBuffer,
    dsa_k: DeviceBuffer,
    dsa_weights: DeviceBuffer,
    // MoE scratch
    moe_norm: DeviceBuffer,
    moe_router_logits: DeviceBuffer,
    moe_indices: DeviceBuffer,
    moe_weights: DeviceBuffer,
    moe_latent_in: DeviceBuffer,
    moe_latent_acc: DeviceBuffer,
    moe_latent_ex: DeviceBuffer,
    moe_expert_act: DeviceBuffer,
    cold_stage: ColdExpertStageSlot,
    cold_latent_stage: Option<TableColdLatentStage>,
}

#[derive(Clone, Copy)]
struct ScratchSizes {
    streams_width: usize,
    hidden: usize,
    max_ffn: usize,
    max_gdp_q: usize,
    max_gdp_k: usize,
    max_gdp_v_proj: usize,
    max_gdp_v: usize,
    max_gdp_heads: usize,
    max_gdp_b: usize,
    max_gdp_conv: usize,
    max_dsa_q: usize,
    max_dsa_dim: usize,
    max_dsa_heads: usize,
    max_latent: usize,
    max_experts: usize,
    max_top_k: usize,
    max_expert_hidden: usize,
}

impl ScratchSizes {
    fn from_instance(instance: &Instance) -> Result<Self, DeviceError> {
        let cfg = mistral5_cfg(instance)?;
        let hidden = instance.config.embedding_length;
        let mut s = Self {
            streams_width: cfg.num_residual_streams * hidden,
            hidden,
            max_ffn: 1,
            max_gdp_q: 1,
            max_gdp_k: 1,
            max_gdp_v_proj: 1,
            max_gdp_v: 1,
            max_gdp_heads: 1,
            max_gdp_b: 1,
            max_gdp_conv: 1,
            max_dsa_q: 1,
            max_dsa_dim: 1,
            max_dsa_heads: 1,
            max_latent: 1,
            max_experts: 1,
            max_top_k: 1,
            max_expert_hidden: 1,
        };
        for (index, layer) in instance.layers.iter().enumerate() {
            let m5 = mistral5_layer(layer, index)?;
            if let Some(gdp) = layer.gdp.as_deref() {
                s.max_gdp_q = s.max_gdp_q.max(gdp.q_dim());
                s.max_gdp_k = s.max_gdp_k.max(gdp.k_dim());
                s.max_gdp_v_proj = s.max_gdp_v_proj.max(gdp.v_proj_dim());
                s.max_gdp_v = s.max_gdp_v.max(gdp.v_dim());
                s.max_gdp_heads = s.max_gdp_heads.max(gdp.num_value_heads);
                s.max_gdp_b = s.max_gdp_b.max(gdp.b_dim());
                s.max_gdp_conv = s.max_gdp_conv.max(gdp.conv_dim());
            } else if let DsaIndexerMode::Full(idx) = &m5.dsa_indexer {
                s.max_dsa_q = s.max_dsa_q.max(idx.heads * idx.head_dim);
                s.max_dsa_dim = s.max_dsa_dim.max(idx.head_dim);
                s.max_dsa_heads = s.max_dsa_heads.max(idx.heads);
            }
            match &m5.ffn {
                Mistral5Ffn::None => {}
                Mistral5Ffn::Dense { w1, .. } => {
                    s.max_ffn = s.max_ffn.max(w1.rows());
                }
                Mistral5Ffn::Moe { moe, .. } => {
                    s.max_latent = s.max_latent.max(moe.down_proj.rows());
                    s.max_experts = s.max_experts.max(moe.experts.len());
                    s.max_top_k = s.max_top_k.max(moe.top_k);
                    match &moe.experts {
                        LatentMoeExperts::Separate(list) => {
                            for ex in list {
                                s.max_expert_hidden = s.max_expert_hidden.max(ex.w1.rows());
                            }
                        }
                        LatentMoeExperts::Stacked(st) => {
                            s.max_expert_hidden = s.max_expert_hidden.max(st.expert_hidden);
                        }
                    }
                    if let Some(sh) = &moe.shared {
                        s.max_ffn = s.max_ffn.max(sh.w1.rows());
                    }
                }
            }
        }
        Ok(s)
    }
}

impl Mistral5DeviceScratch {
    pub(super) fn planned_bytes(instance: &Instance) -> usize {
        let Ok(s) = ScratchSizes::from_instance(instance) else {
            return 0;
        };
        let f32_elems = 2 * s.streams_width
            + 5 * s.hidden
            + s.max_ffn
            + s.max_gdp_q
            + s.max_gdp_k
            + s.max_gdp_v_proj
            + 2 * s.max_gdp_v
            + s.max_gdp_heads
            + s.max_gdp_b
            + 2 * s.max_gdp_conv
            + s.max_dsa_q
            + 2 * s.max_dsa_dim
            + s.max_dsa_heads
            + s.hidden
            + s.max_experts
            + s.max_top_k
            + 3 * s.max_latent
            + s.max_expert_hidden;
        let i32_elems = s.max_top_k;
        (f32_elems + i32_elems) * 4
    }

    fn alloc(cuda: &Cuda, instance: &Instance) -> Result<Self, DeviceError> {
        let s = ScratchSizes::from_instance(instance)?;
        Ok(Self {
            streams: cuda.alloc_f32(s.streams_width)?,
            pre_mixer_streams: cuda.alloc_f32(s.streams_width)?,
            read_buf: cuda.alloc_f32(s.hidden)?,
            norm_buf: cuda.alloc_f32(s.hidden)?,
            mixer_out: cuda.alloc_f32(s.hidden)?,
            ffn_out: cuda.alloc_f32(s.hidden)?,
            ffn_act: cuda.alloc_f32(s.max_ffn)?,
            gdp_q: cuda.alloc_f32(s.max_gdp_q)?,
            gdp_k: cuda.alloc_f32(s.max_gdp_k)?,
            gdp_v: cuda.alloc_f32(s.max_gdp_v_proj)?,
            gdp_z: cuda.alloc_f32(s.max_gdp_v)?,
            gdp_a: cuda.alloc_f32(s.max_gdp_heads)?,
            gdp_b: cuda.alloc_f32(s.max_gdp_b)?,
            gdp_mixed: cuda.alloc_f32(s.max_gdp_conv)?,
            gdp_conv: cuda.alloc_f32(s.max_gdp_conv)?,
            gdp_out: cuda.alloc_f32(s.max_gdp_v)?,
            dsa_q_norm: cuda.alloc_f32(s.hidden)?,
            dsa_q: cuda.alloc_f32(s.max_dsa_q)?,
            dsa_k_raw: cuda.alloc_f32(s.max_dsa_dim)?,
            dsa_k: cuda.alloc_f32(s.max_dsa_dim)?,
            dsa_weights: cuda.alloc_f32(s.max_dsa_heads)?,
            moe_norm: cuda.alloc_f32(s.hidden)?,
            moe_router_logits: cuda.alloc_f32(s.max_experts)?,
            moe_indices: cuda.alloc_i32(s.max_top_k)?,
            moe_weights: cuda.alloc_f32(s.max_top_k)?,
            moe_latent_in: cuda.alloc_f32(s.max_latent)?,
            moe_latent_acc: cuda.alloc_f32(s.max_latent)?,
            moe_latent_ex: cuda.alloc_f32(s.max_latent)?,
            moe_expert_act: cuda.alloc_f32(s.max_expert_hidden)?,
            cold_stage: ColdExpertStageSlot::from_env(),
            cold_latent_stage: None,
        })
    }

    fn byte_len(&self) -> usize {
        self.streams.byte_len()
            + self.pre_mixer_streams.byte_len()
            + self.read_buf.byte_len()
            + self.norm_buf.byte_len()
            + self.mixer_out.byte_len()
            + self.ffn_out.byte_len()
            + self.ffn_act.byte_len()
            + self.gdp_q.byte_len()
            + self.gdp_k.byte_len()
            + self.gdp_v.byte_len()
            + self.gdp_z.byte_len()
            + self.gdp_a.byte_len()
            + self.gdp_b.byte_len()
            + self.gdp_mixed.byte_len()
            + self.gdp_conv.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q_norm.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_k_raw.byte_len()
            + self.dsa_k.byte_len()
            + self.dsa_weights.byte_len()
            + self.moe_norm.byte_len()
            + self.moe_router_logits.byte_len()
            + self.moe_indices.byte_len()
            + self.moe_weights.byte_len()
            + self.moe_latent_in.byte_len()
            + self.moe_latent_acc.byte_len()
            + self.moe_latent_ex.byte_len()
            + self.moe_expert_act.byte_len()
    }
}

/// Context-independent static Mistral 5 state allocated before KV sizing.
pub(super) struct Mistral5Static {
    cfg: Mistral5Config,
    hidden: usize,
    wide_residual_readout: DeviceBuffer,
    layers: Vec<DeviceMistral5LayerStatic>,
    scratch: Mistral5DeviceScratch,
    host_scratch: Mistral5HostScratch,
}

impl Mistral5Static {
    pub(super) fn build(
        cuda: &Cuda,
        instance: &Instance,
        moe_on_device: &[bool],
        shared_on_device: &[bool],
        dense_ffn_on_device: &[bool],
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let cfg = mistral5_cfg(instance)?.clone();
        let globals = mistral5_globals(instance)?;
        let hidden = instance.config.embedding_length;
        let wide_residual_readout = upload_values(cuda, &globals.wide_residual_readout)?;
        let mut layers = Vec::with_capacity(instance.layers.len());
        for (index, layer) in instance.layers.iter().enumerate() {
            let m5 = mistral5_layer(layer, index)?;
            let (attn_norm_v, _) = layer
                .single_norms()
                .ok_or_else(|| shape("mistral5", "missing attention_norm"))?;
            let attn_norm = upload_values(cuda, attn_norm_v)?;
            let attn_conn = DeviceWideConn::upload(cuda, &m5.attn_conn)?;
            let mixer = if let Some(gdp) = layer.gdp.as_deref() {
                let conv_dim = gdp.conv_dim();
                let conv_klen = gdp.conv.cols;
                let conv_state = cuda.alloc_f32((conv_klen.saturating_sub(1) * conv_dim).max(1))?;
                let ssm_state =
                    cuda.alloc_f32(gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim)?;
                let mut dev_gdp = DeviceMistral5Gdp {
                    q_proj: upload_weight(cuda, &gdp.q_proj, cache)?,
                    k_proj: upload_weight(cuda, &gdp.k_proj, cache)?,
                    v_proj: upload_weight(cuda, &gdp.v_proj, cache)?,
                    a_proj: upload_weight(cuda, &gdp.a_proj, cache)?,
                    b_proj: upload_weight(cuda, &gdp.b_proj, cache)?,
                    z_proj: upload_weight(cuda, &gdp.z_proj, cache)?,
                    out_proj: upload_weight(cuda, &gdp.out_proj, cache)?,
                    conv_kernel: upload_conv_kernel(cuda, &gdp.conv)?,
                    norm: upload_values(cuda, &gdp.norm)?,
                    a_log: upload_values(cuda, &gdp.a_log)?,
                    dt_bias: upload_values(cuda, &gdp.dt_bias)?,
                    num_key_heads: gdp.num_key_heads,
                    num_value_heads: gdp.num_value_heads,
                    head_key_dim: gdp.head_key_dim,
                    head_value_dim: gdp.head_value_dim,
                    num_householder: gdp.num_householder,
                    conv_klen,
                    q_dim: gdp.q_dim(),
                    k_dim: gdp.k_dim(),
                    v_dim: gdp.v_dim(),
                    v_proj_dim: gdp.v_proj_dim(),
                    conv_dim,
                    l2_eps: gdp.l2_eps,
                    decay_lower_bound: gdp.decay_lower_bound,
                    channel_order: gdp.channel_order,
                    head_major: gdp.head_major,
                    norm_before_gate: gdp.norm_before_gate,
                    conv_state,
                    ssm_state,
                };
                dev_gdp.reset(cuda)?;
                DeviceMixerStatic::Gdp(Box::new(dev_gdp))
            } else {
                let heads = if layer.head_count > 0 {
                    layer.head_count
                } else {
                    instance.head_count
                };
                let kv_heads = layer.head_kv;
                let head_dim = layer.head_dim;
                let dsa = match &m5.dsa_indexer {
                    DsaIndexerMode::None => DeviceDsaModeStatic::None,
                    DsaIndexerMode::Shared { source_block } => DeviceDsaModeStatic::Shared {
                        source_block: *source_block,
                    },
                    DsaIndexerMode::Full(idx) => {
                        DeviceDsaModeStatic::Full(Box::new(DeviceDsaIndexerStatic {
                            wq_b: upload_weight(cuda, &idx.wq_b, cache)?,
                            wk: upload_weight(cuda, &idx.wk, cache)?,
                            q_norm: upload_values(cuda, &idx.q_norm)?,
                            q_norm_bias: upload_values(cuda, &idx.q_norm_bias)?,
                            k_norm: upload_values(cuda, &idx.k_norm)?,
                            k_norm_bias: upload_values(cuda, &idx.k_norm_bias)?,
                            weights_proj: upload_weight(cuda, &idx.weights_proj, cache)?,
                            heads: idx.heads,
                            head_dim: idx.head_dim,
                            topk: idx.topk,
                            norm_eps: idx.norm_eps,
                        }))
                    }
                };
                DeviceMixerStatic::FullAttn(Box::new(DeviceFullAttnStatic {
                    wq: upload_weight(cuda, layer.wq.as_ref().expect("validated"), cache)?,
                    wk: upload_weight(cuda, layer.wk.as_ref().expect("validated"), cache)?,
                    wv: upload_weight(cuda, layer.wv.as_ref().expect("validated"), cache)?,
                    wo: upload_weight(cuda, layer.wo.as_ref().expect("validated"), cache)?,
                    heads,
                    kv_heads,
                    head_dim,
                    q_dim: heads * head_dim,
                    kv_stride: kv_heads * head_dim,
                    scale: layer.attn_scale,
                    dsa,
                }))
            };
            let ffn = match &m5.ffn {
                Mistral5Ffn::None => DeviceMistral5Ffn::None,
                Mistral5Ffn::Dense {
                    ffn_conn,
                    ffn_norm,
                    w1,
                    w2,
                } => {
                    if dense_ffn_on_device[index] {
                        DeviceMistral5Ffn::Dense {
                            ffn_conn: DeviceWideConn::upload(cuda, ffn_conn)?,
                            ffn_norm: upload_values(cuda, ffn_norm)?,
                            w1: upload_weight(cuda, w1, cache)?,
                            w2: upload_weight(cuda, w2, cache)?,
                            inter: w1.rows(),
                        }
                    } else {
                        DeviceMistral5Ffn::HostDense {
                            ffn_conn: DeviceWideConn::upload(cuda, ffn_conn)?,
                            ffn_norm: upload_values(cuda, ffn_norm)?,
                            host: super::mistral5_host::Mistral5HostDenseFfn::new(
                                w1.clone(),
                                w2.clone(),
                            ),
                        }
                    }
                }
                Mistral5Ffn::Moe {
                    ffn_conn,
                    ffn_norm,
                    moe,
                } => {
                    let experts = if !moe_on_device[index] {
                        let expert_hidden = match &moe.experts {
                            LatentMoeExperts::Separate(list) => list[0].w1.rows(),
                            LatentMoeExperts::Stacked(s) => s.expert_hidden,
                        };
                        DeviceLatentExperts::Host {
                            experts: moe.experts.clone(),
                            expert_hidden,
                        }
                    } else {
                        match &moe.experts {
                            LatentMoeExperts::Separate(list) => {
                                let mut devs = Vec::with_capacity(list.len());
                                for ex in list {
                                    devs.push(DeviceLatentExpert {
                                        w1: upload_weight(cuda, &ex.w1, cache)?,
                                        w2: upload_weight(cuda, &ex.w2, cache)?,
                                        expert_hidden: ex.w1.rows(),
                                    });
                                }
                                DeviceLatentExperts::Separate(devs)
                            }
                            LatentMoeExperts::Stacked(s) => match (&s.w1, &s.w2) {
                                (StackedMat::Native(w1), StackedMat::Native(w2)) => {
                                    DeviceLatentExperts::DeviceNative {
                                        w1: NativeExpertWeights::from_payload(
                                            cuda,
                                            w1.layout.format,
                                            [s.experts, s.expert_hidden, s.latent],
                                            w1.raw(),
                                        )?,
                                        w2: NativeExpertWeights::from_payload(
                                            cuda,
                                            w2.layout.format,
                                            [s.experts, s.latent, s.expert_hidden],
                                            w2.raw(),
                                        )?,
                                        expert_hidden: s.expert_hidden,
                                    }
                                }
                                (StackedMat::Quant(w1), StackedMat::Quant(w2)) => {
                                    DeviceLatentExperts::DeviceTable {
                                        w1: TableExpertMatrix::from_stacked(
                                            cuda,
                                            w1,
                                            s.experts,
                                            s.expert_hidden,
                                        )?,
                                        w2: TableExpertMatrix::from_stacked(
                                            cuda, w2, s.experts, s.latent,
                                        )?,
                                        expert_hidden: s.expert_hidden,
                                    }
                                }
                                _ => {
                                    return Err(unsupported(
                                        "mistral5: stacked dense latent experts cannot be placed on CUDA device",
                                    ));
                                }
                            },
                        }
                    };
                    let shared = match (&moe.shared, ffn_norm) {
                        (Some(sh), Some(norm)) => {
                            if moe_on_device[index] || shared_on_device[index] {
                                Some(DeviceLatentShared::Device(
                                    upload_values(cuda, norm)?,
                                    upload_weight(cuda, &sh.w1, cache)?,
                                    upload_weight(cuda, &sh.w2, cache)?,
                                    sh.w1.rows(),
                                ))
                            } else {
                                Some(DeviceLatentShared::Host(
                                    super::mistral5_host::Mistral5HostSharedFfn::new(
                                        norm.values.clone(),
                                        sh.w1.clone(),
                                        sh.w2.clone(),
                                    ),
                                ))
                            }
                        }
                        _ => None,
                    };
                    DeviceMistral5Ffn::Moe {
                        ffn_conn: DeviceWideConn::upload(cuda, ffn_conn)?,
                        moe: Box::new(DeviceLatentMoe {
                            shortcut_read_logit: upload_values(cuda, &moe.shortcut_read_logit)?,
                            shortcut_pre_norm: upload_values(cuda, &moe.shortcut_pre_norm)?,
                            down_proj: upload_weight(cuda, &moe.down_proj, cache)?,
                            latent_norm: moe
                                .latent_norm
                                .as_ref()
                                .map(|n| upload_values(cuda, n))
                                .transpose()?,
                            up_proj: upload_weight(cuda, &moe.up_proj, cache)?,
                            router: upload_weight(cuda, &moe.router, cache)?,
                            router_biases: moe
                                .router_biases
                                .as_ref()
                                .map(|b| upload_values(cuda, b))
                                .transpose()?,
                            top_k: moe.top_k,
                            routed_scale: moe.routed_scale,
                            bias_in_logit_space: moe.router_bias_in_logit_space,
                            latent_dim: moe.down_proj.rows(),
                            num_experts: moe.experts.len(),
                            experts,
                            shared,
                        }),
                    }
                }
            };
            layers.push(DeviceMistral5LayerStatic {
                attn_norm,
                attn_conn,
                mixer,
                ffn,
            });
        }
        let scratch_sizes = ScratchSizes::from_instance(instance)?;
        let scratch = Mistral5DeviceScratch::alloc(cuda, instance)?;
        let host_scratch = Mistral5HostScratch::alloc(&scratch_sizes);
        Ok(Self {
            cfg,
            hidden,
            wide_residual_readout,
            layers,
            scratch,
            host_scratch,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        let mut total = self.wide_residual_readout.byte_len();
        for l in &self.layers {
            total += l.attn_norm.byte_len() + l.attn_conn.aux_byte_len() + l.ffn.aux_byte_len();
            match &l.mixer {
                DeviceMixerStatic::Gdp(gdp) => total += gdp.aux_byte_len(),
                DeviceMixerStatic::FullAttn(attn) => {
                    if let DeviceDsaModeStatic::Full(idx) = &attn.dsa {
                        total += idx.aux_byte_len();
                    }
                }
            }
        }
        total
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        self.scratch.byte_len()
    }

    pub(super) fn with_kv(
        self,
        cuda: &Cuda,
        context: usize,
        kv_type: DeviceKvType,
    ) -> Result<DeviceMistral5, DeviceError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut max_dsa_topk = 0usize;
        let mut max_kv_stride = 0usize;
        for l in self.layers {
            let mixer = match l.mixer {
                DeviceMixerStatic::Gdp(gdp) => DeviceMixer::Gdp(gdp),
                DeviceMixerStatic::FullAttn(attn) => {
                    max_kv_stride = max_kv_stride.max(attn.kv_stride);
                    let storage = allocate_kv_storage(cuda, kv_type, context, attn.kv_stride)?;
                    let kv = DeviceKv {
                        storage,
                        kv_stride: attn.kv_stride,
                        cache_len: context,
                        ring: false,
                        qsa_tail: None,
                        qsa_blocks: None,
                    };
                    let dsa = match attn.dsa {
                        DeviceDsaModeStatic::None => DeviceDsaMode::None,
                        DeviceDsaModeStatic::Shared { source_block } => {
                            DeviceDsaMode::Shared { source_block }
                        }
                        DeviceDsaModeStatic::Full(idx) => {
                            max_dsa_topk = max_dsa_topk.max(idx.topk);
                            let mut key_cache = cuda.alloc_f32(context * idx.head_dim)?;
                            scale_f32_in_place(cuda, &mut key_cache, 0.0)?;
                            let selected_indices = cuda.alloc_i32(idx.topk)?;
                            let packed_keys = cuda.alloc_u64(context)?;
                            DeviceDsaMode::Full(Box::new(DeviceDsaIndexer {
                                wq_b: idx.wq_b,
                                wk: idx.wk,
                                q_norm: idx.q_norm,
                                q_norm_bias: idx.q_norm_bias,
                                k_norm: idx.k_norm,
                                k_norm_bias: idx.k_norm_bias,
                                weights_proj: idx.weights_proj,
                                heads: idx.heads,
                                head_dim: idx.head_dim,
                                topk: idx.topk,
                                norm_eps: idx.norm_eps,
                                key_cache,
                                selected_indices,
                                packed_keys,
                                last_sparse_count: 0,
                            }))
                        }
                    };
                    DeviceMixer::FullAttn(Box::new(DeviceFullAttn {
                        wq: attn.wq,
                        wk: attn.wk,
                        wv: attn.wv,
                        wo: attn.wo,
                        heads: attn.heads,
                        kv_heads: attn.kv_heads,
                        head_dim: attn.head_dim,
                        q_dim: attn.q_dim,
                        kv_stride: attn.kv_stride,
                        scale: attn.scale,
                        kv,
                        dsa,
                    }))
                }
            };
            layers.push(DeviceMistral5Layer {
                attn_norm: l.attn_norm,
                attn_conn: l.attn_conn,
                mixer,
                ffn: l.ffn,
            });
        }
        let dsa_gathered_kv = if max_dsa_topk > 0 && max_kv_stride > 0 {
            Some(allocate_kv_storage(
                cuda,
                kv_type,
                max_dsa_topk,
                max_kv_stride,
            )?)
        } else {
            None
        };
        Ok(DeviceMistral5 {
            cfg: self.cfg,
            hidden: self.hidden,
            context,
            wide_residual_readout: self.wide_residual_readout,
            layers,
            scratch: self.scratch,
            host_scratch: self.host_scratch,
            dsa_gathered_kv,
        })
    }
}

/// Complete live Mistral 5 device state owned by `DeviceModel`.
pub(super) struct DeviceMistral5 {
    cfg: Mistral5Config,
    hidden: usize,
    context: usize,
    wide_residual_readout: DeviceBuffer,
    layers: Vec<DeviceMistral5Layer>,
    scratch: Mistral5DeviceScratch,
    host_scratch: Mistral5HostScratch,
    dsa_gathered_kv: Option<DeviceKvStorage>,
}

impl DeviceMistral5 {
    pub(super) fn kv_byte_len(&self) -> usize {
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                DeviceMixer::Gdp(_) => 0,
                DeviceMixer::FullAttn(attn) => {
                    let dsa_bytes = match &attn.dsa {
                        DeviceDsaMode::Full(idx) => {
                            idx.key_cache.byte_len()
                                + idx.selected_indices.byte_len()
                                + idx.packed_keys.byte_len()
                        }
                        DeviceDsaMode::None | DeviceDsaMode::Shared { .. } => 0,
                    };
                    attn.kv.byte_len() + dsa_bytes
                }
            })
            .sum();
        layer_bytes
            + self
                .dsa_gathered_kv
                .as_ref()
                .map_or(0, super::kv_cache::kv_storage_byte_len)
    }
}

/// Per-sequence Mistral 5 KV, DSA key cache, and GDP recurrent state.
pub(super) struct DeviceMistral5SeqState {
    context: usize,
    layers: Vec<DeviceMistral5LayerSeqState>,
}

enum DeviceMistral5LayerSeqState {
    Gdp {
        conv_state: DeviceBuffer,
        ssm_state: DeviceBuffer,
    },
    FullAttn {
        kv: DeviceKv,
        dsa_key_cache: Option<DeviceBuffer>,
    },
}

/// Host snapshot of Mistral 5 GDP recurrent states for checkpoint/rewind.
pub(super) struct Mistral5Checkpoint {
    gdp_states: Vec<(usize, Vec<u8>, Vec<u8>)>,
}

impl DeviceMistral5SeqState {
    pub(super) fn has_recurrent(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l, DeviceMistral5LayerSeqState::Gdp { .. }))
    }

    pub(super) fn reset_recurrent(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            match layer {
                DeviceMistral5LayerSeqState::Gdp {
                    conv_state,
                    ssm_state,
                } => {
                    scale_f32_in_place(cuda, conv_state, 0.0)?;
                    scale_f32_in_place(cuda, ssm_state, 0.0)?;
                }
                DeviceMistral5LayerSeqState::FullAttn {
                    dsa_key_cache: Some(kc),
                    ..
                } => {
                    scale_f32_in_place(cuda, kc, 0.0)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn walk_park_layout(
        &self,
        pos: usize,
        push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        for layer in &self.layers {
            match layer {
                DeviceMistral5LayerSeqState::Gdp {
                    conv_state,
                    ssm_state,
                } => {
                    push(conv_state, conv_state.byte_len())?;
                    push(ssm_state, ssm_state.byte_len())?;
                }
                DeviceMistral5LayerSeqState::FullAttn { kv, dsa_key_cache } => {
                    push_kv_park_slices(kv, pos, push)?;
                    if let Some(kc) = dsa_key_cache {
                        let used = (pos * (kc.len() / self.context.max(1))) * 4;
                        if used > 0 {
                            push(kc, used)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        if pos > self.context {
            return Err(DeviceError::ContextExceeded {
                pos,
                max: self.context,
            });
        }
        Ok(())
    }
}

impl DeviceMistral5 {
    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn ffn_residency_stats(&self) -> (usize, usize, usize, usize, usize) {
        let mut device_dense = 0usize;
        let mut host_dense = 0usize;
        let mut device_moe = 0usize;
        let mut host_moe = 0usize;
        let mut host_bytes = 0usize;
        for l in &self.layers {
            match &l.ffn {
                DeviceMistral5Ffn::Dense { .. } => device_dense += 1,
                DeviceMistral5Ffn::HostDense { host, .. } => {
                    host_dense += 1;
                    host_bytes += host.host_weight_bytes();
                }
                DeviceMistral5Ffn::Moe { moe, .. } => {
                    let shared_host_bytes = moe
                        .shared
                        .as_ref()
                        .map_or(0, DeviceLatentShared::host_weight_bytes);
                    host_bytes += shared_host_bytes;
                    if moe.experts.is_host() {
                        host_moe += 1;
                        host_bytes += moe.experts.host_weight_bytes();
                    } else {
                        device_moe += 1;
                    }
                }
                DeviceMistral5Ffn::None => {}
            }
        }
        (device_dense, host_dense, device_moe, host_moe, host_bytes)
    }

    pub(super) fn has_moe(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.ffn, DeviceMistral5Ffn::Moe { .. }))
    }

    pub(super) fn has_host_ffn(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.ffn, DeviceMistral5Ffn::HostDense { .. }))
    }

    pub(super) fn any_dsa_sparse(&self, pos: usize) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                &l.mixer,
                DeviceMixer::FullAttn(a)
                    if matches!(&a.dsa, DeviceDsaMode::Full(idx) if pos + 1 > idx.topk)
            )
        })
    }

    pub(super) fn can_graph_token(&self, pos: usize) -> bool {
        !self.has_moe() && !self.has_host_ffn() && !self.any_dsa_sparse(pos)
    }

    pub(super) fn attention_chunk_counts(&self, pos: usize, sm_count: usize) -> Vec<u8> {
        let mut counts = Vec::new();
        for layer in &self.layers {
            if let DeviceMixer::FullAttn(attn) = &layer.mixer {
                let seq_len = pos + 1;
                let chunks = decode_chunks(
                    seq_len,
                    decode_head_warps(attn.heads, attn.kv_heads, attn.head_dim),
                    sm_count,
                );
                counts.push(chunks.min(u8::MAX as usize) as u8);
            }
        }
        counts
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            match &mut layer.mixer {
                DeviceMixer::Gdp(gdp) => gdp.reset(cuda)?,
                DeviceMixer::FullAttn(attn) => {
                    if let DeviceDsaMode::Full(idx) = &mut attn.dsa {
                        scale_f32_in_place(cuda, &mut idx.key_cache, 0.0)?;
                        idx.last_sparse_count = 0;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn checkpoint_async(&self, cuda: &Cuda) -> Result<Mistral5Checkpoint, DeviceError> {
        let mut gdp_states = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if let DeviceMixer::Gdp(gdp) = &layer.mixer {
                let mut conv = vec![0u8; gdp.conv_state.byte_len()];
                let mut ssm = vec![0u8; gdp.ssm_state.byte_len()];
                gdp.conv_state.download_bytes_async(cuda, &mut conv)?;
                gdp.ssm_state.download_bytes_async(cuda, &mut ssm)?;
                gdp_states.push((index, conv, ssm));
            }
        }
        Ok(Mistral5Checkpoint { gdp_states })
    }

    pub(super) fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        saved: &Mistral5Checkpoint,
    ) -> Result<(), DeviceError> {
        for (index, conv, ssm) in &saved.gdp_states {
            if let DeviceMixer::Gdp(gdp) = &mut self.layers[*index].mixer {
                gdp.conv_state.upload_bytes(cuda, conv)?;
                gdp.ssm_state.upload_bytes(cuda, ssm)?;
            }
        }
        Ok(())
    }

    pub(super) fn new_sequence_state(
        &self,
        cuda: &Cuda,
        kv_type: DeviceKvType,
    ) -> Result<DeviceMistral5SeqState, DeviceError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.mixer {
                DeviceMixer::Gdp(gdp) => {
                    let mut conv_state = cuda.alloc_f32(gdp.conv_state.len())?;
                    let mut ssm_state = cuda.alloc_f32(gdp.ssm_state.len())?;
                    scale_f32_in_place(cuda, &mut conv_state, 0.0)?;
                    scale_f32_in_place(cuda, &mut ssm_state, 0.0)?;
                    layers.push(DeviceMistral5LayerSeqState::Gdp {
                        conv_state,
                        ssm_state,
                    });
                }
                DeviceMixer::FullAttn(attn) => {
                    let storage = allocate_kv_storage(cuda, kv_type, self.context, attn.kv_stride)?;
                    let kv = DeviceKv {
                        storage,
                        kv_stride: attn.kv_stride,
                        cache_len: self.context,
                        ring: false,
                        qsa_tail: None,
                        qsa_blocks: None,
                    };
                    let dsa_key_cache = match &attn.dsa {
                        DeviceDsaMode::Full(idx) => {
                            let mut kc = cuda.alloc_f32(self.context * idx.head_dim)?;
                            scale_f32_in_place(cuda, &mut kc, 0.0)?;
                            Some(kc)
                        }
                        _ => None,
                    };
                    layers.push(DeviceMistral5LayerSeqState::FullAttn { kv, dsa_key_cache });
                }
            }
        }
        Ok(DeviceMistral5SeqState {
            context: self.context,
            layers,
        })
    }

    pub(super) fn validate_sequence_state(
        &self,
        op: &str,
        seq: &DeviceMistral5SeqState,
    ) -> Result<(), DeviceError> {
        if seq.layers.len() != self.layers.len() || seq.context != self.context {
            return Err(shape(op, "mistral5 sequence state shape mismatch"));
        }
        Ok(())
    }

    pub(super) fn check_live_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        if pos > self.context {
            return Err(DeviceError::ContextExceeded {
                pos,
                max: self.context,
            });
        }
        Ok(())
    }

    pub(super) fn walk_live_park_layout(
        &self,
        pos: usize,
        push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        for layer in &self.layers {
            match &layer.mixer {
                DeviceMixer::Gdp(gdp) => {
                    push(&gdp.conv_state, gdp.conv_state.byte_len())?;
                    push(&gdp.ssm_state, gdp.ssm_state.byte_len())?;
                }
                DeviceMixer::FullAttn(attn) => {
                    push_kv_park_slices(&attn.kv, pos, push)?;
                    if let DeviceDsaMode::Full(idx) = &attn.dsa {
                        let used = (pos * (idx.key_cache.len() / self.context.max(1))) * 4;
                        if used > 0 {
                            push(&idx.key_cache, used)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn swap_sequence_state(&mut self, seq: &mut DeviceMistral5SeqState) {
        for (layer, slot) in self.layers.iter_mut().zip(seq.layers.iter_mut()) {
            match (&mut layer.mixer, slot) {
                (
                    DeviceMixer::Gdp(gdp),
                    DeviceMistral5LayerSeqState::Gdp {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    std::mem::swap(&mut gdp.conv_state, conv_state);
                    std::mem::swap(&mut gdp.ssm_state, ssm_state);
                }
                (
                    DeviceMixer::FullAttn(attn),
                    DeviceMistral5LayerSeqState::FullAttn { kv, dsa_key_cache },
                ) => {
                    std::mem::swap(&mut attn.kv, kv);
                    if let (DeviceDsaMode::Full(idx), Some(seq_kc)) = (&mut attn.dsa, dsa_key_cache)
                    {
                        std::mem::swap(&mut idx.key_cache, seq_kc);
                    }
                }
                _ => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-token decode execution (graphable when dense/non-sparse)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn run_mistral5_core_layers(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    output: &Resident,
    screen: Option<(&LmHeadScreen, bool)>,
    output_norm: &DeviceBuffer,
    m5: &mut DeviceMistral5,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    int8_decode: Int8Decode,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    head_output: HeadOutput,
) -> Result<bool, DeviceError> {
    let hidden = m5.hidden;
    let n_streams = m5.cfg.num_residual_streams;
    let stream_width = n_streams * hidden;

    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic((hidden + stream_width) * 4),
            "m5_repeat_streams"
        );
        repeat_streams(cuda, &mut m5.scratch.streams, &scratch.x, hidden, n_streams)?;
    }

    let num_layers = m5.layers.len();
    for index in 0..num_layers {
        run_mistral5_layer_decode(
            cuda,
            blas,
            m5,
            index,
            pos,
            dev_meta,
            rms_epsilon,
            int8_decode,
            scratch,
        )?;
    }

    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic((stream_width + hidden) * 4),
            "m5_wide_readout"
        );
        wide_residual_read(
            cuda,
            &mut scratch.x,
            &m5.scratch.streams,
            &m5.wide_residual_readout,
            1,
            n_streams,
            hidden,
        )?;
    }

    match head_output {
        HeadOutput::None => Ok(false),
        HeadOutput::FullLogits | HeadOutput::Argmax | HeadOutput::ScreenedTopK => {
            let _ = lm_head_quantised_width_for_screen(output, int8_decode, screen);
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(hidden * 12),
                    "m5_output_norm"
                );
                rmsnorm(
                    cuda,
                    &mut scratch.norm,
                    &scratch.x,
                    output_norm,
                    rms_epsilon,
                )?;
            }
            run_lm_head(
                cuda,
                blas,
                int8_decode,
                output,
                screen,
                scratch,
                None,
                lm_head_multiplier,
                final_logit_softcap,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mistral5_layer_decode(
    cuda: &Cuda,
    blas: &Blas,
    m5: &mut DeviceMistral5,
    index: usize,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    eps: f32,
    mode: Int8Decode,
    scratch: &mut Scratch,
) -> Result<(), DeviceError> {
    let hidden = m5.hidden;
    let n_streams = m5.cfg.num_residual_streams;
    let max_forget = m5.cfg.wide_residual_max_forget;
    let clamp_scale = m5.cfg.activ_tanh_clamp_scale;
    let shortcut_pos1 = m5.cfg.moe_shortcut_pos1;

    let need_snapshot =
        shortcut_pos1 && matches!(m5.layers[index].ffn, DeviceMistral5Ffn::Moe { .. });
    if need_snapshot {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic(n_streams * hidden * 8),
            "L{index} m5_snapshot"
        );
        copy_d2d(
            cuda,
            &m5.scratch.pre_mixer_streams,
            0,
            &m5.scratch.streams,
            0,
            n_streams * hidden,
        )?;
    }

    // 1. Wide read + pre-attention RMSNorm
    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic((n_streams + 1) * hidden * 4),
            "L{index} m5_attn_read"
        );
        wide_residual_read(
            cuda,
            &mut m5.scratch.read_buf,
            &m5.scratch.streams,
            &m5.layers[index].attn_conn.read_logit,
            1,
            n_streams,
            hidden,
        )?;
    }
    {
        let _span = span!(
            cuda,
            Op::RmsNorm,
            Cost::traffic(hidden * 12),
            "L{index} m5_attn_norm"
        );
        rmsnorm(
            cuda,
            &mut m5.scratch.norm_buf,
            &m5.scratch.read_buf,
            &m5.layers[index].attn_norm,
            eps,
        )?;
    }

    // 2. Mixer
    match &mut m5.layers[index].mixer {
        DeviceMixer::Gdp(gdp) => {
            run_gdp_decode(cuda, blas, gdp, eps, mode, scratch, &mut m5.scratch)?;
        }
        DeviceMixer::FullAttn(_) => {
            run_full_attn_decode(cuda, blas, m5, index, pos, dev_meta, mode, scratch)?;
        }
    }

    // 3. Wide write back
    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic((2 * n_streams + 1) * hidden * 4),
            "L{index} m5_attn_write"
        );
        wide_residual_write(
            cuda,
            &mut m5.scratch.streams,
            &m5.scratch.mixer_out,
            &m5.layers[index].attn_conn.write_logit,
            &m5.layers[index].attn_conn.retention_logit,
            max_forget,
            1,
            n_streams,
            hidden,
        )?;
    }

    // 4. Optional FFN
    let DeviceMistral5 {
        layers,
        scratch: m5s,
        host_scratch: m5h,
        ..
    } = m5;
    match &layers[index].ffn {
        DeviceMistral5Ffn::None => Ok(()),
        DeviceMistral5Ffn::Dense {
            ffn_conn,
            ffn_norm,
            w1,
            w2,
            inter,
        } => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_read"
                );
                wide_residual_read(
                    cuda,
                    &mut m5s.read_buf,
                    &m5s.streams,
                    &ffn_conn.read_logit,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(hidden * 12),
                    "L{index} m5_ffn_norm"
                );
                rmsnorm(cuda, &mut m5s.norm_buf, &m5s.read_buf, ffn_norm, eps)?;
            }
            {
                let _span = span!(cuda, Op::GateUp, Cost::traffic(0), "L{index} m5_dense_w1");
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    w1,
                    &mut m5s.ffn_act,
                    &m5s.norm_buf,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::Activation,
                    Cost::traffic(*inter * 8),
                    "L{index} m5_dense_act"
                );
                clamped_relu2_in_place(cuda, &mut m5s.ffn_act, *inter, clamp_scale)?;
            }
            {
                let _span = span!(cuda, Op::Down, Cost::traffic(0), "L{index} m5_dense_w2");
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    w2,
                    &mut m5s.ffn_out,
                    &m5s.ffn_act,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write"
                );
                wide_residual_write(
                    cuda,
                    &mut m5s.streams,
                    &m5s.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
        DeviceMistral5Ffn::HostDense {
            ffn_conn,
            ffn_norm,
            host,
        } => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_read"
                );
                wide_residual_read(
                    cuda,
                    &mut m5s.read_buf,
                    &m5s.streams,
                    &ffn_conn.read_logit,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(hidden * 12),
                    "L{index} m5_ffn_norm"
                );
                rmsnorm(cuda, &mut m5s.norm_buf, &m5s.read_buf, ffn_norm, eps)?;
            }
            {
                let _span = span!(cuda, Op::GateUp, Cost::traffic(0), "L{index} m5_host_dense");
                m5s.norm_buf
                    .download_f32_prefix(cuda, &mut m5h.dense_in[..hidden])?;
                host.run_single(
                    &m5h.dense_in[..hidden],
                    &mut m5h.dense_out[..hidden],
                    &mut m5h.dense_act[..host.inter],
                    clamp_scale,
                    &mut m5h.quant_q16,
                    &mut m5h.quant_scales,
                )?;
                m5s.ffn_out
                    .upload_f32_at(cuda, 0, &m5h.dense_out[..hidden])?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write"
                );
                wide_residual_write(
                    cuda,
                    &mut m5s.streams,
                    &m5s.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
        DeviceMistral5Ffn::Moe { ffn_conn, moe } => {
            run_latent_moe_decode(
                cuda,
                blas,
                moe,
                ffn_conn,
                m5s,
                m5h,
                scratch,
                n_streams,
                hidden,
                eps,
                clamp_scale,
                shortcut_pos1,
                mode,
            )?;
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write"
                );
                wide_residual_write(
                    cuda,
                    &mut m5s.streams,
                    &m5s.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_decode(
    cuda: &Cuda,
    blas: &Blas,
    gdp: &mut DeviceMistral5Gdp,
    eps: f32,
    mode: Int8Decode,
    scratch: &mut Scratch,
    m5s: &mut Mistral5DeviceScratch,
) -> Result<(), DeviceError> {
    let mut ready = None;
    {
        let _span = span!(cuda, Op::RecurrentProj, Cost::traffic(0), "m5_gdp_proj");
        for (weight, out) in [
            (&gdp.z_proj, &mut m5s.gdp_z),
            (&gdp.q_proj, &mut m5s.gdp_q),
            (&gdp.k_proj, &mut m5s.gdp_k),
            (&gdp.v_proj, &mut m5s.gdp_v),
            (&gdp.a_proj, &mut m5s.gdp_a),
            (&gdp.b_proj, &mut m5s.gdp_b),
        ] {
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                weight,
                out,
                &m5s.norm_buf,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                ready,
            )?;
            if mode == Int8Decode::Fast && quantised_width(weight) == Some(weight.cols) {
                ready = Some(weight.cols);
            }
        }
    }

    let out_ready = {
        let _span = span!(cuda, Op::Recurrent, Cost::traffic(0), "m5_gdp_recurrent");
        match gdp.channel_order {
            GdpChannelOrder::Qkv => concat_3_rows(
                cuda,
                &mut m5s.gdp_mixed,
                &m5s.gdp_q,
                &m5s.gdp_k,
                &m5s.gdp_v,
                1,
                gdp.q_dim,
                gdp.k_dim,
                gdp.v_proj_dim,
            )?,
            GdpChannelOrder::Vkq => concat_3_rows(
                cuda,
                &mut m5s.gdp_mixed,
                &m5s.gdp_v,
                &m5s.gdp_k,
                &m5s.gdp_q,
                1,
                gdp.v_proj_dim,
                gdp.k_dim,
                gdp.q_dim,
            )?,
        }

        deltanet_conv_silu_batch(
            cuda,
            &m5s.gdp_mixed,
            &gdp.conv_kernel,
            &mut gdp.conv_state,
            &mut m5s.gdp_conv,
            1,
            gdp.conv_dim,
            gdp.conv_klen,
        )?;

        let scale = (1.0f64 / (gdp.head_key_dim as f64).sqrt()) as f32;
        gdp_recurrent_clamped(
            cuda,
            &mut gdp.ssm_state,
            &m5s.gdp_conv,
            &gdp.a_log,
            &m5s.gdp_a,
            &m5s.gdp_b,
            &gdp.dt_bias,
            &mut m5s.gdp_out,
            scale,
            gdp.l2_eps,
            gdp.decay_lower_bound,
            1,
            gdp.head_key_dim,
            gdp.head_value_dim,
            gdp.num_value_heads,
            gdp.num_key_heads,
            gdp.num_householder,
            gdp.channel_order == GdpChannelOrder::Qkv,
            gdp.head_major,
        )?;

        let group_size = gdp.v_dim / gdp.num_key_heads;
        let out_ready = (mode == Int8Decode::Fast
            && group_size.is_multiple_of(32)
            && quantised_width(&gdp.out_proj) == Some(gdp.v_dim))
        .then_some(gdp.v_dim);
        if let Some(cols) = out_ready {
            group_rmsnorm_gated(
                cuda,
                None,
                &m5s.gdp_out,
                &m5s.gdp_z,
                &gdp.norm,
                eps,
                group_size,
                gdp.num_key_heads,
                1,
                gdp.norm_before_gate,
                Some(QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
            )?;
        } else {
            group_rmsnorm_gated_in_place(
                cuda,
                &mut m5s.gdp_out,
                &m5s.gdp_z,
                &gdp.norm,
                eps,
                group_size,
                gdp.num_key_heads,
                1,
                gdp.norm_before_gate,
            )?;
        }
        out_ready
    };

    {
        let _span = span!(cuda, Op::RecurrentProj, Cost::traffic(0), "m5_gdp_out_proj");
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &gdp.out_proj,
            &mut m5s.mixer_out,
            &m5s.gdp_out,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            out_ready,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gather_kv_storage(
    cuda: &Cuda,
    dst: &mut DeviceKvStorage,
    src: &DeviceKvStorage,
    src_cache_len: usize,
    indices: &DeviceBuffer,
    index_offset: usize,
    count: usize,
    kv_stride: usize,
) -> Result<(), DeviceError> {
    match (dst, src) {
        (DeviceKvStorage::F16 { k: dk, v: dv }, DeviceKvStorage::F16 { k: sk, v: sv }) => {
            let idx_view = indices.view(index_offset, count)?;
            gather_kv_f16(
                cuda,
                dk,
                dv,
                sk,
                sv,
                &idx_view,
                count,
                kv_stride,
                src_cache_len,
            )?;
            Ok(())
        }
        (
            DeviceKvStorage::Q8 {
                k: dk,
                k_scales: dks,
                v: dv,
                v_scales: dvs,
                blocks_per_row,
            },
            DeviceKvStorage::Q8 {
                k: sk,
                k_scales: sks,
                v: sv,
                v_scales: svs,
                ..
            },
        ) => {
            let idx_view = indices.view(index_offset, count)?;
            gather_kv_q8(
                cuda,
                dk,
                dks,
                dv,
                dvs,
                sk,
                sks,
                sv,
                svs,
                &idx_view,
                count,
                kv_stride,
                *blocks_per_row,
                src_cache_len,
            )?;
            Ok(())
        }
        (
            DeviceKvStorage::Fp4 {
                k: dk,
                k_scales: dks,
                v: dv,
                v_scales: dvs,
                ..
            },
            DeviceKvStorage::Fp4 {
                k: sk,
                k_scales: sks,
                v: sv,
                v_scales: svs,
                ..
            },
        ) => {
            gather_kv_fp4(
                cuda,
                dk,
                dks,
                dv,
                dvs,
                sk,
                sks,
                sv,
                svs,
                indices,
                index_offset,
                count,
                kv_stride,
            )?;
            Ok(())
        }
        _ => Err(shape("dsa gather", "mismatched KV storage dtypes")),
    }
}

#[allow(clippy::too_many_arguments)]
fn store_kv_single(
    cuda: &Cuda,
    kv: &mut DeviceKv,
    q: &mut DeviceBuffer,
    k_in: &DeviceBuffer,
    v_in: &DeviceBuffer,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
) -> Result<(), DeviceError> {
    match &mut kv.storage {
        DeviceKvStorage::F16 { k, v } => {
            if let Some(meta) = dev_meta {
                store_kv_pairs_f16_dev(cuda, k, v, k_in, v_in, meta, kv.cache_len, kv_stride)?;
            } else {
                store_kv_pairs_f16(cuda, k, v, k_in, v_in, pos, kv_stride)?;
            }
        }
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => {
            if let Some(meta) = dev_meta {
                store_kv_pairs_q8_row_broadcast_dev(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_in,
                    v_in,
                    meta,
                    kv.cache_len,
                    kv_stride,
                    *blocks_per_row,
                )?;
            } else {
                store_kv_pairs_q8_row_broadcast(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_in,
                    v_in,
                    pos,
                    kv_stride,
                    *blocks_per_row,
                )?;
            }
        }
        DeviceKvStorage::Fp4 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        } => {
            if let Some(meta) = dev_meta {
                store_kv_pairs_fp4_dev(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_in,
                    v_in,
                    Some((q, heads)),
                    meta,
                    kv.cache_len,
                    kv_heads,
                    head_dim,
                    kv_stride,
                )?;
            } else {
                store_kv_pairs_fp4(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_in,
                    v_in,
                    Some((q, heads)),
                    pos,
                    kv_heads,
                    head_dim,
                    kv_stride,
                )?;
            }
        }
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported("SpeCache is not supported for mistral_large5"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_full_attn_decode(
    cuda: &Cuda,
    blas: &Blas,
    m5: &mut DeviceMistral5,
    index: usize,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    mode: Int8Decode,
    scratch: &mut Scratch,
) -> Result<(), DeviceError> {
    let hidden = m5.hidden;
    let m5s = &mut m5.scratch;

    // 1. Project Q, K, V and store into KV cache.
    let (heads, kv_heads, head_dim, q_dim, kv_stride, scale, is_fp4, shared_src) = {
        let DeviceMixer::FullAttn(attn) = &mut m5.layers[index].mixer else {
            unreachable!();
        };
        {
            let _span = span!(cuda, Op::QkvProj, Cost::traffic(0), "L{index} m5_qkv");
            if !try_dp4a_group(
                cuda,
                mode,
                &mut [
                    (&attn.wq, &mut scratch.q),
                    (&attn.wk, &mut scratch.k),
                    (&attn.wv, &mut scratch.v),
                ],
                &m5s.norm_buf,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                None,
            )? {
                let mut ready = None;
                for (weight, out) in [
                    (&attn.wq, &mut scratch.q),
                    (&attn.wk, &mut scratch.k),
                    (&attn.wv, &mut scratch.v),
                ] {
                    matvec_selected_ready(
                        cuda,
                        blas,
                        mode,
                        weight,
                        out,
                        &m5s.norm_buf,
                        &mut scratch.bf16_act,
                        &mut scratch.x_quant,
                        &mut scratch.x_scale,
                        ready,
                    )?;
                    if mode == Int8Decode::Fast && quantised_width(weight) == Some(weight.cols) {
                        ready = Some(weight.cols);
                    }
                }
            }
        }
        let is_fp4 = matches!(attn.kv.storage, DeviceKvStorage::Fp4 { .. });
        {
            let _span = span!(
                cuda,
                Op::Attention,
                Cost::traffic(0),
                "L{index} m5_kv_store"
            );
            store_kv_single(
                cuda,
                &mut attn.kv,
                &mut scratch.q,
                &scratch.k,
                &scratch.v,
                pos,
                dev_meta,
                attn.heads,
                attn.kv_heads,
                attn.head_dim,
                attn.kv_stride,
            )?;
        }
        let shared_src = match &attn.dsa {
            DeviceDsaMode::Shared { source_block } => Some(*source_block),
            _ => None,
        };
        (
            attn.heads,
            attn.kv_heads,
            attn.head_dim,
            attn.q_dim,
            attn.kv_stride,
            attn.scale,
            is_fp4,
            shared_src,
        )
    };

    // 2. DSA indexer update & sparse selection if applicable.
    let sparse_topk: Option<usize> = {
        let _span = span!(cuda, Op::Attention, Cost::traffic(0), "L{index} m5_dsa");
        if let Some(src_block) = shared_src {
            let count = match &m5.layers[src_block].mixer {
                DeviceMixer::FullAttn(src) => match &src.dsa {
                    DeviceDsaMode::Full(idx) => idx.last_sparse_count,
                    _ => 0,
                },
                _ => 0,
            };
            if count > 0 {
                let (before, after) = m5.layers.split_at_mut(index);
                let src_indices = match &before[src_block].mixer {
                    DeviceMixer::FullAttn(src) => match &src.dsa {
                        DeviceDsaMode::Full(idx) => &idx.selected_indices,
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                let DeviceMixer::FullAttn(attn) = &after[0].mixer else {
                    unreachable!();
                };
                let dst_kv = m5
                    .dsa_gathered_kv
                    .as_mut()
                    .ok_or_else(|| shape("dsa", "missing gathered KV buffer"))?;
                gather_kv_storage(
                    cuda,
                    dst_kv,
                    &attn.kv.storage,
                    attn.kv.cache_len,
                    src_indices,
                    0,
                    count,
                    kv_stride,
                )?;
                Some(count)
            } else {
                None
            }
        } else {
            let DeviceMixer::FullAttn(attn) = &mut m5.layers[index].mixer else {
                unreachable!();
            };
            if let DeviceDsaMode::Full(idx) = &mut attn.dsa {
                // Key path: `k_idx = LayerNorm(wk(x), k_norm)` -> store at `key_cache[pos]`.
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    &idx.wk,
                    &mut m5s.dsa_k_raw,
                    &m5s.norm_buf,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
                layernorm_rows(
                    cuda,
                    &mut m5s.dsa_k,
                    &m5s.dsa_k_raw,
                    &idx.k_norm,
                    &idx.k_norm_bias,
                    1,
                    idx.head_dim,
                    idx.norm_eps,
                )?;
                copy_d2d(
                    cuda,
                    &idx.key_cache,
                    pos * idx.head_dim,
                    &m5s.dsa_k,
                    0,
                    idx.head_dim,
                )?;

                if pos + 1 > idx.topk {
                    layernorm_rows(
                        cuda,
                        &mut m5s.dsa_q_norm,
                        &m5s.norm_buf,
                        &idx.q_norm,
                        &idx.q_norm_bias,
                        1,
                        hidden,
                        idx.norm_eps,
                    )?;
                    matvec_selected_ready(
                        cuda,
                        blas,
                        mode,
                        &idx.wq_b,
                        &mut m5s.dsa_q,
                        &m5s.dsa_q_norm,
                        &mut scratch.bf16_act,
                        &mut scratch.x_quant,
                        &mut scratch.x_scale,
                        None,
                    )?;
                    matvec_selected_ready(
                        cuda,
                        blas,
                        mode,
                        &idx.weights_proj,
                        &mut m5s.dsa_weights,
                        &m5s.norm_buf,
                        &mut scratch.bf16_act,
                        &mut scratch.x_quant,
                        &mut scratch.x_scale,
                        None,
                    )?;
                    dsa_score_select(
                        cuda,
                        &mut idx.packed_keys,
                        &mut idx.selected_indices,
                        &m5s.dsa_q,
                        &idx.key_cache,
                        &m5s.dsa_weights,
                        1,
                        pos,
                        idx.heads,
                        idx.head_dim,
                        idx.topk,
                    )?;
                    idx.last_sparse_count = idx.topk;
                    let dst_kv = m5
                        .dsa_gathered_kv
                        .as_mut()
                        .ok_or_else(|| shape("dsa", "missing gathered KV buffer"))?;
                    gather_kv_storage(
                        cuda,
                        dst_kv,
                        &attn.kv.storage,
                        attn.kv.cache_len,
                        &idx.selected_indices,
                        0,
                        idx.topk,
                        kv_stride,
                    )?;
                    Some(idx.topk)
                } else {
                    idx.last_sparse_count = 0;
                    None
                }
            } else {
                None
            }
        }
    };

    // 3. Attention over gathered top-k KV (sparse) or full KV (dense).
    {
        let _span = span!(cuda, Op::Attention, Cost::traffic(0), "L{index} m5_attn");
        if let Some(topk_len) = sparse_topk {
            let storage = m5.dsa_gathered_kv.as_ref().expect("gathered");
            attend_kv_storage(
                cuda,
                &scratch.q,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                storage,
                topk_len - 1,
                0,
                None,
                kv_stride,
                head_dim,
                heads,
                kv_heads,
                topk_len,
                false,
                scale,
                0.0,
            )?;
        } else {
            let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
                unreachable!();
            };
            let dev_step = dev_meta.map(|meta| {
                let chunks = decode_chunks(
                    pos + 1,
                    decode_head_warps(heads, kv_heads, head_dim),
                    cuda.sm_count(),
                );
                (meta, 0usize, chunks)
            });
            attend_kv_storage(
                cuda,
                &scratch.q,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                &attn.kv.storage,
                pos,
                0,
                dev_step,
                kv_stride,
                head_dim,
                heads,
                kv_heads,
                attn.kv.cache_len,
                false,
                scale,
                0.0,
            )?;
        }

        if is_fp4 {
            hadamard_heads(cuda, &mut scratch.attn_out, heads, head_dim, false)?;
        }
    }

    // 4. Output projection `wo`.
    let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
        unreachable!();
    };
    let _ = q_dim;
    {
        let _span = span!(cuda, Op::OProj, Cost::traffic(0), "L{index} m5_o_proj");
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &attn.wo,
            &mut m5.scratch.mixer_out,
            &scratch.attn_out,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            None,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_host_latent_experts_cpu(
    cuda: &Cuda,
    experts: &LatentMoeExperts,
    host_idx: &[i32],
    host_w: &[f32],
    top_k: usize,
    latent_dim: usize,
    clamp_scale: f32,
    lat_in: &DeviceBuffer,
    lat_acc: &mut DeviceBuffer,
    m5h: &mut Mistral5HostScratch,
) -> Result<(), DeviceError> {
    let _span = span!(cuda, Op::MoeHostSplit, Cost::traffic(0), "m5_host_experts");
    lat_in.download_f32_prefix(cuda, &mut m5h.lat_in[..latent_dim])?;
    for slot_i in 0..top_k {
        m5h.indices_usize[slot_i] = usize::try_from(host_idx[slot_i]).unwrap_or(usize::MAX);
    }
    mantle_engine::forward::run_mistral5_host_experts(
        experts,
        &m5h.indices_usize[..top_k],
        &host_w[..top_k],
        &m5h.lat_in[..latent_dim],
        &mut m5h.lat_acc[..latent_dim],
        &mut m5h.expert_act,
        &mut m5h.latent_expert[..latent_dim],
        &mut m5h.quant_q16,
        &mut m5h.quant_scales,
        clamp_scale,
    )
    .map_err(|e| unsupported(format!("mistral5 host experts: {e}")))?;
    lat_acc.upload_f32_at(cuda, 0, &m5h.lat_acc[..latent_dim])?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_latent_experts_token(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    experts: &DeviceLatentExperts,
    host_idx: &[i32],
    host_w: &[f32],
    num_experts: usize,
    top_k: usize,
    latent_dim: usize,
    clamp_scale: f32,
    lat_in: &DeviceBuffer,
    lat_acc: &mut DeviceBuffer,
    lat_ex: &mut DeviceBuffer,
    expert_act: &mut DeviceBuffer,
    scratch: &mut Scratch,
    m5h: &mut Mistral5HostScratch,
    cold: Option<(&mut ColdExpertStageSlot, &mut Option<TableColdLatentStage>)>,
) -> Result<(), DeviceError> {
    if let DeviceLatentExperts::Host { experts, .. } = experts {
        if let LatentMoeExperts::Stacked(s) = experts
            && let (StackedMat::Quant(w1), StackedMat::Quant(w2)) = (&s.w1, &s.w2)
            && TableFormat::for_dtype(w1.dtype).is_some()
            && TableFormat::for_dtype(w2.dtype).is_some()
            && let Some((slot, stage_slot)) = cold
        {
            let action = slot.next_action();
            if matches!(action, ColdStageAction::Gpu | ColdStageAction::GpuProbe) {
                let mut cold_ids = Vec::with_capacity(top_k);
                let mut cold_ws = Vec::with_capacity(top_k);
                for k in 0..top_k {
                    let Ok(e) = usize::try_from(host_idx[k]) else {
                        continue;
                    };
                    let w = host_w[k];
                    if w != 0.0 && e < num_experts {
                        cold_ids.push(e);
                        cold_ws.push(w);
                    }
                }
                let need_new = stage_slot.as_ref().is_none_or(|st| {
                    !st.matches_stacked(w1, w2, s.experts, s.expert_hidden, s.latent, top_k)
                });
                let ready = if need_new {
                    match TableColdLatentStage::new_stacked(
                        cuda,
                        w1,
                        w2,
                        s.experts,
                        s.expert_hidden,
                        s.latent,
                        top_k,
                    ) {
                        Ok(st) => {
                            *stage_slot = Some(st);
                            true
                        }
                        Err(_) => {
                            slot.record_gpu_failed();
                            false
                        }
                    }
                } else {
                    true
                };
                if ready && let Some(st) = stage_slot.as_mut() {
                    let _span = span!(cuda, Op::MoeStream, Cost::traffic(0), "m5_cold_latent");
                    let outcome = if action == ColdStageAction::GpuProbe {
                        cuda.synchronize()?;
                        let t0 = std::time::Instant::now();
                        let res = st.run_cold_latent(
                            cuda,
                            w1,
                            w2,
                            &cold_ids,
                            &cold_ws,
                            lat_in,
                            lat_acc,
                            lat_ex,
                            expert_act,
                            clamp_scale,
                        );
                        cuda.synchronize()?;
                        res.map(|()| u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX))
                    } else {
                        st.run_cold_latent(
                            cuda,
                            w1,
                            w2,
                            &cold_ids,
                            &cold_ws,
                            lat_in,
                            lat_acc,
                            lat_ex,
                            expert_act,
                            clamp_scale,
                        )
                        .map(|()| 0)
                    };
                    match outcome {
                        Ok(elapsed_ns) => {
                            slot.record_gpu(elapsed_ns);
                            return Ok(());
                        }
                        Err(_) => slot.record_gpu_failed(),
                    }
                }
            } else {
                let probe_t0 = (action == ColdStageAction::CpuProbe).then(std::time::Instant::now);
                run_host_latent_experts_cpu(
                    cuda,
                    experts,
                    host_idx,
                    host_w,
                    top_k,
                    latent_dim,
                    clamp_scale,
                    lat_in,
                    lat_acc,
                    m5h,
                )?;
                let elapsed_ns = probe_t0
                    .map(|t0| u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX))
                    .unwrap_or(0);
                slot.record_cpu(elapsed_ns);
                return Ok(());
            }
        }
        return run_host_latent_experts_cpu(
            cuda,
            experts,
            host_idx,
            host_w,
            top_k,
            latent_dim,
            clamp_scale,
            lat_in,
            lat_acc,
            m5h,
        );
    }

    let _span = span!(cuda, Op::RoutedFfn, Cost::traffic(0), "m5_routed_experts");
    scale_f32_in_place(cuda, lat_acc, 0.0)?;
    for slot in 0..top_k {
        let Ok(e) = usize::try_from(host_idx[slot]) else {
            continue;
        };
        let w = host_w[slot];
        if w == 0.0 || e >= num_experts {
            continue;
        }
        let eh = match experts {
            DeviceLatentExperts::Separate(list) => {
                let ex = &list[e];
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    &ex.w1,
                    expert_act,
                    lat_in,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
                clamped_relu2_in_place(cuda, expert_act, ex.expert_hidden, clamp_scale)?;
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    &ex.w2,
                    lat_ex,
                    expert_act,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
                ex.expert_hidden
            }
            DeviceLatentExperts::DeviceNative {
                w1,
                w2,
                expert_hidden,
            } => {
                w1.matvec(cuda, e, lat_in, expert_act)?;
                clamped_relu2_in_place(cuda, expert_act, *expert_hidden, clamp_scale)?;
                w2.matvec(cuda, e, expert_act, lat_ex)?;
                *expert_hidden
            }
            DeviceLatentExperts::DeviceTable {
                w1,
                w2,
                expert_hidden,
            } => {
                w1.matvec(cuda, e, lat_in, expert_act)?;
                clamped_relu2_in_place(cuda, expert_act, *expert_hidden, clamp_scale)?;
                w2.matvec(cuda, e, expert_act, lat_ex)?;
                *expert_hidden
            }
            DeviceLatentExperts::Host { .. } => unreachable!(),
        };
        let _ = eh;
        weighted_accum_f32(cuda, lat_acc, lat_ex, w, latent_dim)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_latent_moe_decode(
    cuda: &Cuda,
    blas: &Blas,
    moe: &DeviceLatentMoe,
    ffn_conn: &DeviceWideConn,
    m5s: &mut Mistral5DeviceScratch,
    m5h: &mut Mistral5HostScratch,
    scratch: &mut Scratch,
    n_streams: usize,
    hidden: usize,
    eps: f32,
    clamp_scale: f32,
    shortcut_pos1: bool,
    mode: Int8Decode,
) -> Result<(), DeviceError> {
    let src_streams = if shortcut_pos1 {
        &m5s.pre_mixer_streams
    } else {
        &m5s.streams
    };
    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic((n_streams + 1) * hidden * 4),
            "m5_moe_read"
        );
        wide_residual_read(
            cuda,
            &mut m5s.read_buf,
            src_streams,
            &moe.shortcut_read_logit,
            1,
            n_streams,
            hidden,
        )?;
    }
    {
        let _span = span!(cuda, Op::RmsNorm, Cost::traffic(hidden * 12), "m5_moe_norm");
        rmsnorm(
            cuda,
            &mut m5s.moe_norm,
            &m5s.read_buf,
            &moe.shortcut_pre_norm,
            eps,
        )?;
    }

    // Router + latent down-projection share the same `moe_norm` input.
    {
        let _span = span!(cuda, Op::MoeRoute, Cost::traffic(0), "m5_moe_router");
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &moe.router,
            &mut m5s.moe_router_logits,
            &m5s.moe_norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            None,
        )?;
    }
    {
        let _span = span!(cuda, Op::GateUp, Cost::traffic(0), "m5_moe_down_proj");
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &moe.down_proj,
            &mut m5s.moe_latent_in,
            &m5s.moe_norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            None,
        )?;
    }

    let mut host_idx = [0i32; 32];
    let mut host_w = [0.0f32; 32];
    {
        let _span = span!(cuda, Op::MoeRoute, Cost::traffic(0), "m5_moe_topk");
        mistral5_route_topk(
            cuda,
            &mut m5s.moe_indices,
            &mut m5s.moe_weights,
            &m5s.moe_router_logits,
            moe.router_biases.as_ref(),
            1,
            moe.num_experts,
            moe.top_k,
            moe.routed_scale,
            moe.bias_in_logit_space,
        )?;
        m5s.moe_indices
            .download_i32_prefix(cuda, &mut host_idx[..moe.top_k])?;
        m5s.moe_weights
            .download_f32_prefix(cuda, &mut host_w[..moe.top_k])?;
    }

    eval_latent_experts_token(
        cuda,
        blas,
        mode,
        &moe.experts,
        &host_idx[..moe.top_k],
        &host_w[..moe.top_k],
        moe.num_experts,
        moe.top_k,
        moe.latent_dim,
        clamp_scale,
        &m5s.moe_latent_in,
        &mut m5s.moe_latent_acc,
        &mut m5s.moe_latent_ex,
        &mut m5s.moe_expert_act,
        scratch,
        m5h,
        Some((&mut m5s.cold_stage, &mut m5s.cold_latent_stage)),
    )?;

    if let Some(ln) = &moe.latent_norm {
        {
            let _span = span!(
                cuda,
                Op::RmsNorm,
                Cost::traffic(moe.latent_dim * 12),
                "m5_moe_latent_norm"
            );
            rmsnorm(cuda, &mut m5s.moe_latent_in, &m5s.moe_latent_acc, ln, eps)?;
        }
        {
            let _span = span!(cuda, Op::Down, Cost::traffic(0), "m5_moe_up_proj");
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &moe.up_proj,
                &mut m5s.ffn_out,
                &m5s.moe_latent_in,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                None,
            )?;
        }
    } else {
        let _span = span!(cuda, Op::Down, Cost::traffic(0), "m5_moe_up_proj");
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &moe.up_proj,
            &mut m5s.ffn_out,
            &m5s.moe_latent_acc,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            None,
        )?;
    }

    match &moe.shared {
        Some(DeviceLatentShared::Device(sh_norm, sh_w1, sh_w2, sh_w)) => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((n_streams + 1) * hidden * 4),
                    "m5_shared_read"
                );
                wide_residual_read(
                    cuda,
                    &mut m5s.read_buf,
                    &m5s.streams,
                    &ffn_conn.read_logit,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(hidden * 12),
                    "m5_shared_norm"
                );
                rmsnorm(cuda, &mut m5s.norm_buf, &m5s.read_buf, sh_norm, eps)?;
            }
            {
                let _span = span!(cuda, Op::GateUp, Cost::traffic(0), "m5_shared_w1");
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    sh_w1,
                    &mut m5s.ffn_act,
                    &m5s.norm_buf,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::Activation,
                    Cost::traffic(*sh_w * 8),
                    "m5_shared_act"
                );
                clamped_relu2_in_place(cuda, &mut m5s.ffn_act, *sh_w, clamp_scale)?;
            }
            {
                let _span = span!(cuda, Op::Down, Cost::traffic(0), "m5_shared_w2");
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    sh_w2,
                    &mut m5s.mixer_out,
                    &m5s.ffn_act,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::Residual,
                    Cost::traffic(hidden * 12),
                    "m5_shared_add"
                );
                add_vectors_n(cuda, &mut m5s.ffn_out, &m5s.mixer_out, hidden)?;
            }
        }
        Some(DeviceLatentShared::Host(host)) => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic((n_streams + 1) * hidden * 4),
                    "m5_shared_read"
                );
                wide_residual_read(
                    cuda,
                    &mut m5s.read_buf,
                    &m5s.streams,
                    &ffn_conn.read_logit,
                    1,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(cuda, Op::GateUp, Cost::traffic(0), "m5_host_shared");
                m5s.read_buf
                    .download_f32_prefix(cuda, &mut m5h.dense_in[..hidden])?;
                m5s.ffn_out
                    .download_f32_prefix(cuda, &mut m5h.dense_out[..hidden])?;
                host.run_single_add(
                    &m5h.dense_in[..hidden],
                    &mut m5h.dense_out[..hidden],
                    &mut m5h.dense_act[..host.width],
                    &mut m5h.shared_norm_tmp[..hidden],
                    eps,
                    clamp_scale,
                    &mut m5h.quant_q16,
                    &mut m5h.quant_scales,
                )?;
                m5s.ffn_out
                    .upload_f32_at(cuda, 0, &m5h.dense_out[..hidden])?;
            }
        }
        None => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Batched Prefill & Continuous Batching (GEMM projections)
// ---------------------------------------------------------------------------

struct Mistral5BatchScratch {
    max_rows: usize,
    gemm: GemmScratch,
    x: DeviceBuffer,
    streams: DeviceBuffer,
    pre_mixer_streams: DeviceBuffer,
    read_buf: DeviceBuffer,
    norm_buf: DeviceBuffer,
    mixer_out: DeviceBuffer,
    ffn_out: DeviceBuffer,
    ffn_act: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn_out: DeviceBuffer,
    attn_splits: AttentionSplits,
    gdp_q: DeviceBuffer,
    gdp_k: DeviceBuffer,
    gdp_v: DeviceBuffer,
    gdp_z: DeviceBuffer,
    gdp_a: DeviceBuffer,
    gdp_b: DeviceBuffer,
    gdp_mixed: DeviceBuffer,
    gdp_conv: DeviceBuffer,
    gdp_out: DeviceBuffer,
    dsa_q_norm: DeviceBuffer,
    dsa_q: DeviceBuffer,
    dsa_k_raw: DeviceBuffer,
    dsa_k: DeviceBuffer,
    dsa_weights: DeviceBuffer,
    dsa_packed_keys: DeviceBuffer,
    dsa_indices: DeviceBuffer,
    moe_norm: DeviceBuffer,
    moe_router_logits: DeviceBuffer,
    moe_indices: DeviceBuffer,
    moe_weights: DeviceBuffer,
    moe_latent_in: DeviceBuffer,
    moe_latent_acc: DeviceBuffer,
    moe_latent_ex: DeviceBuffer,
    moe_expert_act: DeviceBuffer,
    latent_stream: TableLatentStreamScratch,
}

impl Mistral5BatchScratch {
    fn alloc(
        cuda: &Cuda,
        m5: &DeviceMistral5,
        dims: &Dims,
        max_rows: usize,
    ) -> Result<Self, DeviceError> {
        let hidden = m5.hidden;
        let streams_w = m5.cfg.num_residual_streams * hidden;
        let mut max_ffn = 1usize;
        let mut max_gdp_q = 1usize;
        let mut max_gdp_k = 1usize;
        let mut max_gdp_v_proj = 1usize;
        let mut max_gdp_v = 1usize;
        let mut max_gdp_heads = 1usize;
        let mut max_gdp_b = 1usize;
        let mut max_gdp_conv = 1usize;
        let mut max_dsa_q = 1usize;
        let mut max_dsa_dim = 1usize;
        let mut max_dsa_heads = 1usize;
        let mut max_dsa_topk = 1usize;
        let mut max_latent = 1usize;
        let mut max_experts = 1usize;
        let mut max_top_k = 1usize;
        let mut max_expert_hidden = 1usize;
        let mut max_in = hidden.max(dims.max_q_dim).max(dims.max_ffn);

        for l in &m5.layers {
            match &l.mixer {
                DeviceMixer::Gdp(gdp) => {
                    max_gdp_q = max_gdp_q.max(gdp.q_dim);
                    max_gdp_k = max_gdp_k.max(gdp.k_dim);
                    max_gdp_v_proj = max_gdp_v_proj.max(gdp.v_proj_dim);
                    max_gdp_v = max_gdp_v.max(gdp.v_dim);
                    max_gdp_heads = max_gdp_heads.max(gdp.num_value_heads);
                    max_gdp_b = max_gdp_b.max(gdp.b_dim());
                    max_gdp_conv = max_gdp_conv.max(gdp.conv_dim);
                    max_in = max_in.max(gdp.v_dim);
                }
                DeviceMixer::FullAttn(attn) => {
                    if let DeviceDsaMode::Full(idx) = &attn.dsa {
                        max_dsa_q = max_dsa_q.max(idx.heads * idx.head_dim);
                        max_dsa_dim = max_dsa_dim.max(idx.head_dim);
                        max_dsa_heads = max_dsa_heads.max(idx.heads);
                        max_dsa_topk = max_dsa_topk.max(idx.topk);
                    }
                }
            }
            match &l.ffn {
                DeviceMistral5Ffn::None => {}
                DeviceMistral5Ffn::Dense { inter, .. } => {
                    max_ffn = max_ffn.max(*inter);
                    max_in = max_in.max(*inter);
                }
                DeviceMistral5Ffn::HostDense { .. } => {}
                DeviceMistral5Ffn::Moe { moe, .. } => {
                    max_latent = max_latent.max(moe.latent_dim);
                    max_experts = max_experts.max(moe.num_experts);
                    max_top_k = max_top_k.max(moe.top_k);
                    max_in = max_in.max(moe.latent_dim);
                    let eh = moe.experts.max_expert_hidden();
                    max_expert_hidden = max_expert_hidden.max(eh);
                    max_in = max_in.max(eh);
                    if let Some(DeviceLatentShared::Device(_, _, _, sh_w)) = &moe.shared {
                        max_ffn = max_ffn.max(*sh_w);
                        max_in = max_in.max(*sh_w);
                    }
                }
            }
        }
        let blocks = max_in.div_ceil(32);
        let mut bf16_lens = vec![
            max_rows * hidden,
            max_rows * dims.max_q_dim.max(1),
            max_rows * max_gdp_v,
            max_rows * max_ffn,
            max_rows * max_latent,
            max_rows * max_expert_hidden,
        ];
        bf16_lens.sort_unstable();
        bf16_lens.dedup();
        let bf16 = bf16_lens
            .into_iter()
            .map(|len| cuda.alloc_bf16(len))
            .collect::<Result<Vec<_>, _>>()?;
        let gemm = GemmScratch {
            bf16,
            xq: cuda.alloc_i8(max_rows * blocks * 32)?,
            xsc: cuda.alloc_f32(max_rows * blocks)?,
            xq2: cuda.alloc_i8(max_rows * blocks * 32)?,
            xsc2: cuda.alloc_f32(max_rows * blocks)?,
            reuse: QuantReuse::default(),
        };
        let attn_splits =
            AttentionSplits::new(cuda, dims.max_q_dim.max(1), dims.head_count.max(1))?;
        Ok(Self {
            max_rows,
            gemm,
            x: cuda.alloc_f32(max_rows * hidden)?,
            streams: cuda.alloc_f32(max_rows * streams_w)?,
            pre_mixer_streams: cuda.alloc_f32(max_rows * streams_w)?,
            read_buf: cuda.alloc_f32(max_rows * hidden)?,
            norm_buf: cuda.alloc_f32(max_rows * hidden)?,
            mixer_out: cuda.alloc_f32(max_rows * hidden)?,
            ffn_out: cuda.alloc_f32(max_rows * hidden)?,
            ffn_act: cuda.alloc_f32(max_rows * max_ffn)?,
            q: cuda.alloc_f32(max_rows * dims.max_q_dim.max(1))?,
            k: cuda.alloc_f32(max_rows * dims.max_kv_stride.max(1))?,
            v: cuda.alloc_f32(max_rows * dims.max_kv_stride.max(1))?,
            attn_out: cuda.alloc_f32(max_rows * dims.max_q_dim.max(1))?,
            attn_splits,
            gdp_q: cuda.alloc_f32(max_rows * max_gdp_q)?,
            gdp_k: cuda.alloc_f32(max_rows * max_gdp_k)?,
            gdp_v: cuda.alloc_f32(max_rows * max_gdp_v_proj)?,
            gdp_z: cuda.alloc_f32(max_rows * max_gdp_v)?,
            gdp_a: cuda.alloc_f32(max_rows * max_gdp_heads)?,
            gdp_b: cuda.alloc_f32(max_rows * max_gdp_b)?,
            gdp_mixed: cuda.alloc_f32(max_rows * max_gdp_conv)?,
            gdp_conv: cuda.alloc_f32(max_rows * max_gdp_conv)?,
            gdp_out: cuda.alloc_f32(max_rows * max_gdp_v)?,
            dsa_q_norm: cuda.alloc_f32(max_rows * hidden)?,
            dsa_q: cuda.alloc_f32(max_rows * max_dsa_q)?,
            dsa_k_raw: cuda.alloc_f32(max_rows * max_dsa_dim)?,
            dsa_k: cuda.alloc_f32(max_rows * max_dsa_dim)?,
            dsa_weights: cuda.alloc_f32(max_rows * max_dsa_heads)?,
            dsa_packed_keys: cuda.alloc_u64(max_rows * m5.context.max(1))?,
            dsa_indices: cuda.alloc_i32(max_rows * max_dsa_topk)?,
            moe_norm: cuda.alloc_f32(max_rows * hidden)?,
            moe_router_logits: cuda.alloc_f32(max_rows * max_experts)?,
            moe_indices: cuda.alloc_i32(max_rows * max_top_k)?,
            moe_weights: cuda.alloc_f32(max_rows * max_top_k)?,
            moe_latent_in: cuda.alloc_f32(max_rows * max_latent)?,
            moe_latent_acc: cuda.alloc_f32(max_rows * max_latent)?,
            moe_latent_ex: cuda.alloc_f32(max_latent)?,
            moe_expert_act: cuda.alloc_f32(max_expert_hidden)?,
            latent_stream: TableLatentStreamScratch::default(),
        })
    }
}

impl DeviceMistral5Gdp {
    fn b_dim(&self) -> usize {
        self.num_value_heads * self.num_householder
    }
}

enum Mistral5BatchTarget<'a, 'b> {
    Prefill {
        start_pos: usize,
    },
    Decode {
        seqs: &'a mut [&'b mut DeviceSequenceState],
    },
}

impl DeviceModel {
    pub(super) fn run_mistral5_core(
        &mut self,
        head_output: HeadOutput,
    ) -> Result<bool, DeviceError> {
        let output_norm = self
            .head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "mistral5 requires a single output norm"))?;
        let m5 = self
            .mistral5
            .as_deref_mut()
            .ok_or_else(|| unsupported("missing mistral5 device state"))?;
        let screen = match head_output {
            HeadOutput::FullLogits | HeadOutput::None => None,
            HeadOutput::Argmax => self.lm_head_screen.as_ref().map(|s| (s, false)),
            HeadOutput::ScreenedTopK => self.lm_head_screen.as_ref().map(|s| (s, true)),
        };
        let screened = run_mistral5_core_layers(
            &self.cuda,
            &self.blas,
            &mut self.scratch,
            &self.output,
            screen,
            output_norm,
            m5,
            self.rms_epsilon,
            self.lm_head_multiplier,
            self.final_logit_softcap,
            self.int8_decode,
            self.pos,
            None,
            head_output,
        )?;
        self.pos += 1;
        Ok(screened)
    }

    pub(super) fn prefill_mistral5(&mut self, tokens: &[u32]) -> Result<Vec<f32>, DeviceError> {
        let Some(m5_ref) = self.mistral5.as_deref() else {
            return Err(unsupported("missing mistral5 device state"));
        };
        if tokens.len() <= 1 {
            return self.prefill_mistral5_serial(tokens, "single-token prefill");
        }
        let max_chunk = tokens.len().min(MISTRAL5_PREFILL_CHUNK);
        let mut batch = match Mistral5BatchScratch::alloc(&self.cuda, m5_ref, &self.dims, max_chunk)
        {
            Ok(b) => b,
            Err(err) => {
                return self.prefill_mistral5_serial(
                    tokens,
                    &format!("mistral5 batch scratch allocation failed: {err}"),
                );
            }
        };
        if let Err(err) = ensure_prefill_headroom(&self.cuda) {
            return self.prefill_mistral5_serial(tokens, &format!("prefill headroom: {err}"));
        }

        let mut logits = Vec::new();
        let total_chunks = tokens.len().div_ceil(batch.max_rows);
        for (chunk_idx, chunk) in tokens.chunks(batch.max_rows).enumerate() {
            let is_last = chunk_idx + 1 == total_chunks;
            logits = self.prefill_mistral5_chunk(chunk, &mut batch, is_last)?;
        }
        self.prefill_stats = super::prefill::PrefillStats {
            batched: true,
            chunks: total_chunks,
            chunk_rows: batch.max_rows,
            prompt_tokens: tokens.len(),
            fallback_reason: None,
        };
        Ok(logits)
    }

    fn prefill_mistral5_serial(
        &mut self,
        tokens: &[u32],
        reason: &str,
    ) -> Result<Vec<f32>, DeviceError> {
        let mut logits = Vec::new();
        for (idx, &tok) in tokens.iter().enumerate() {
            if idx + 1 == tokens.len() {
                logits = self.forward_token(tok)?;
            } else {
                self.forward_token_state_only(tok)?;
            }
        }
        self.prefill_stats = super::prefill::PrefillStats {
            batched: false,
            chunks: 0,
            chunk_rows: 0,
            prompt_tokens: tokens.len(),
            fallback_reason: Some(reason.to_string()),
        };
        Ok(logits)
    }

    fn upload_mistral5_tokens(
        &mut self,
        tokens: &[u32],
        dst: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let scale = super::branch_scale(self.embedding_multiplier) * self.mu_p_scale;
        let mut host_rows = vec![0.0f32; n * hidden];
        for (row, &tok) in tokens.iter().enumerate() {
            host_embedding_row(&self.embedding, tok, &mut self.host_token_row)?;
            let dst_row = &mut host_rows[row * hidden..(row + 1) * hidden];
            if scale == 1.0 {
                dst_row.copy_from_slice(&self.host_token_row[..hidden]);
            } else {
                for (d, &s) in dst_row.iter_mut().zip(&self.host_token_row[..hidden]) {
                    *d = s * scale;
                }
            }
        }
        dst.upload_f32_at(&self.cuda, 0, &host_rows)?;
        Ok(())
    }

    fn prefill_mistral5_chunk(
        &mut self,
        tokens: &[u32],
        batch: &mut Mistral5BatchScratch,
        want_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        let start_pos = self.pos;
        let hidden = self.dims.hidden;
        self.upload_mistral5_tokens(tokens, &mut batch.x)?;
        self.run_mistral5_layers_batch(batch, Mistral5BatchTarget::Prefill { start_pos }, n)?;
        self.pos += n;
        if !want_logits {
            return Ok(Vec::new());
        }
        copy_d2d(
            &self.cuda,
            &self.scratch.x,
            0,
            &batch.x,
            (n - 1) * hidden,
            hidden,
        )?;
        let output_norm = self
            .head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "mistral5 requires a single output norm"))?;
        rmsnorm(
            &self.cuda,
            &mut self.scratch.norm,
            &self.scratch.x,
            output_norm,
            self.rms_epsilon,
        )?;
        run_lm_head(
            &self.cuda,
            &self.blas,
            self.int8_decode,
            &self.output,
            None,
            &mut self.scratch,
            None,
            self.lm_head_multiplier,
            self.final_logit_softcap,
        )?;
        let mut logits = vec![0.0f32; self.output_vocab_len()];
        self.scratch
            .logits
            .download_f32_prefix(&self.cuda, &mut logits)?;
        Ok(logits)
    }

    pub(super) fn step_batch_mistral5(
        &mut self,
        seqs: &mut [&mut DeviceSequenceState],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let Some(m5_ref) = self.mistral5.as_deref() else {
            return Err(unsupported("missing mistral5 device state"));
        };
        let mut batch = Mistral5BatchScratch::alloc(&self.cuda, m5_ref, &self.dims, n)?;
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, n);
        self.upload_mistral5_tokens(tokens, &mut batch.x)?;
        self.run_mistral5_layers_batch(&mut batch, Mistral5BatchTarget::Decode { seqs }, n)?;

        let output_norm = self
            .head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "mistral5 requires a single output norm"))?;
        let vocab_len = self.output_vocab_len();
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            copy_d2d(
                &self.cuda,
                &self.scratch.x,
                0,
                &batch.x,
                row * hidden,
                hidden,
            )?;
            rmsnorm(
                &self.cuda,
                &mut self.scratch.norm,
                &self.scratch.x,
                output_norm,
                self.rms_epsilon,
            )?;
            run_lm_head(
                &self.cuda,
                &self.blas,
                self.int8_decode,
                &self.output,
                None,
                &mut self.scratch,
                None,
                self.lm_head_multiplier,
                self.final_logit_softcap,
            )?;
            let mut row_logits = vec![0.0f32; vocab_len];
            self.scratch
                .logits
                .download_f32_prefix(&self.cuda, &mut row_logits)?;
            out.push(row_logits);
        }
        Ok(out)
    }

    fn run_mistral5_layers_batch(
        &mut self,
        batch: &mut Mistral5BatchScratch,
        mut target: Mistral5BatchTarget<'_, '_>,
        n: usize,
    ) -> Result<(), DeviceError> {
        let m5 = self
            .mistral5
            .as_deref_mut()
            .ok_or_else(|| unsupported("missing mistral5 device state"))?;
        let hidden = m5.hidden;
        let n_streams = m5.cfg.num_residual_streams;
        let eps = self.rms_epsilon;
        let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);

        {
            let _span = span!(
                &self.cuda,
                Op::StreamMix,
                Cost::traffic(n * (hidden + n_streams * hidden) * 4),
                "m5_repeat_streams_batch"
            );
            repeat_streams_rows(
                &self.cuda,
                &mut batch.streams,
                &batch.x,
                hidden,
                n_streams,
                n,
            )?;
        }

        let num_layers = m5.layers.len();
        for index in 0..num_layers {
            run_mistral5_layer_batch(
                &self.cuda,
                &self.blas,
                &gemm,
                m5,
                index,
                batch,
                &mut target,
                n,
                eps,
                self.int8_decode,
                &mut self.scratch,
            )?;
        }

        {
            let _span = span!(
                &self.cuda,
                Op::StreamMix,
                Cost::traffic(n * (n_streams * hidden + hidden) * 4),
                "m5_wide_readout_batch"
            );
            wide_residual_read(
                &self.cuda,
                &mut batch.x,
                &batch.streams,
                &m5.wide_residual_readout,
                n,
                n_streams,
                hidden,
            )?;
        }
        if let Mistral5BatchTarget::Decode { seqs } = &mut target {
            for seq in seqs.iter_mut() {
                seq.pos += 1;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mistral5_layer_batch(
    cuda: &Cuda,
    blas: &Blas,
    gemm: &Gemm<'_>,
    m5: &mut DeviceMistral5,
    index: usize,
    batch: &mut Mistral5BatchScratch,
    target: &mut Mistral5BatchTarget<'_, '_>,
    n: usize,
    eps: f32,
    mode: Int8Decode,
    scratch: &mut Scratch,
) -> Result<(), DeviceError> {
    let hidden = m5.hidden;
    let n_streams = m5.cfg.num_residual_streams;
    let max_forget = m5.cfg.wide_residual_max_forget;
    let clamp_scale = m5.cfg.activ_tanh_clamp_scale;
    let shortcut_pos1 = m5.cfg.moe_shortcut_pos1;

    let need_snapshot =
        shortcut_pos1 && matches!(m5.layers[index].ffn, DeviceMistral5Ffn::Moe { .. });
    if need_snapshot {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic(n * n_streams * hidden * 8),
            "L{index} m5_snapshot_batch"
        );
        copy_d2d(
            cuda,
            &batch.pre_mixer_streams,
            0,
            &batch.streams,
            0,
            n * n_streams * hidden,
        )?;
    }

    // 1. Wide read + pre-attention RMSNorm
    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic(n * (n_streams + 1) * hidden * 4),
            "L{index} m5_attn_read_batch"
        );
        wide_residual_read(
            cuda,
            &mut batch.read_buf,
            &batch.streams,
            &m5.layers[index].attn_conn.read_logit,
            n,
            n_streams,
            hidden,
        )?;
    }
    {
        let _span = span!(
            cuda,
            Op::RmsNorm,
            Cost::traffic(n * hidden * 12),
            "L{index} m5_attn_norm_batch"
        );
        rmsnorm_rows(
            cuda,
            &mut batch.norm_buf,
            &batch.read_buf,
            &m5.layers[index].attn_norm,
            eps,
            hidden,
            n,
        )?;
    }

    // 2. Mixer
    match &mut m5.layers[index].mixer {
        DeviceMixer::Gdp(gdp) => {
            gemm.project(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.z_proj,
                &batch.norm_buf,
                &mut batch.gdp_z,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.q_proj,
                &batch.norm_buf,
                &mut batch.gdp_q,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.k_proj,
                &batch.norm_buf,
                &mut batch.gdp_k,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.v_proj,
                &batch.norm_buf,
                &mut batch.gdp_v,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.a_proj,
                &batch.norm_buf,
                &mut batch.gdp_a,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.b_proj,
                &batch.norm_buf,
                &mut batch.gdp_b,
                n,
            )?;

            {
                let _span = span!(
                    cuda,
                    Op::Recurrent,
                    Cost::traffic(0),
                    "L{index} m5_gdp_recurrent_batch"
                );
                match gdp.channel_order {
                    GdpChannelOrder::Qkv => concat_3_rows(
                        cuda,
                        &mut batch.gdp_mixed,
                        &batch.gdp_q,
                        &batch.gdp_k,
                        &batch.gdp_v,
                        n,
                        gdp.q_dim,
                        gdp.k_dim,
                        gdp.v_proj_dim,
                    )?,
                    GdpChannelOrder::Vkq => concat_3_rows(
                        cuda,
                        &mut batch.gdp_mixed,
                        &batch.gdp_v,
                        &batch.gdp_k,
                        &batch.gdp_q,
                        n,
                        gdp.v_proj_dim,
                        gdp.k_dim,
                        gdp.q_dim,
                    )?,
                }

                let scale = (1.0f64 / (gdp.head_key_dim as f64).sqrt()) as f32;
                let qkv_order = gdp.channel_order == GdpChannelOrder::Qkv;
                match target {
                    Mistral5BatchTarget::Prefill { .. } => {
                        deltanet_conv_silu_batch(
                            cuda,
                            &batch.gdp_mixed,
                            &gdp.conv_kernel,
                            &mut gdp.conv_state,
                            &mut batch.gdp_conv,
                            n,
                            gdp.conv_dim,
                            gdp.conv_klen,
                        )?;
                        gdp_recurrent_clamped(
                            cuda,
                            &mut gdp.ssm_state,
                            &batch.gdp_conv,
                            &gdp.a_log,
                            &batch.gdp_a,
                            &batch.gdp_b,
                            &gdp.dt_bias,
                            &mut batch.gdp_out,
                            scale,
                            gdp.l2_eps,
                            gdp.decay_lower_bound,
                            n,
                            gdp.head_key_dim,
                            gdp.head_value_dim,
                            gdp.num_value_heads,
                            gdp.num_key_heads,
                            gdp.num_householder,
                            qkv_order,
                            gdp.head_major,
                        )?;
                    }
                    Mistral5BatchTarget::Decode { seqs } => {
                        let b_dim = gdp.b_dim();
                        for (row, seq) in seqs.iter_mut().enumerate() {
                            let seq_m5 = seq
                                .mistral5
                                .as_mut()
                                .ok_or_else(|| shape("step_batch", "missing mistral5 seq state"))?;
                            let DeviceMistral5LayerSeqState::Gdp {
                                conv_state,
                                ssm_state,
                            } = &mut seq_m5.layers[index]
                            else {
                                return Err(shape("step_batch", "expected mistral5 GDP seq state"));
                            };
                            let mixed_row =
                                batch.gdp_mixed.view(row * gdp.conv_dim, gdp.conv_dim)?;
                            let mut conv_row =
                                batch.gdp_conv.view(row * gdp.conv_dim, gdp.conv_dim)?;
                            let a_row = batch
                                .gdp_a
                                .view(row * gdp.num_value_heads, gdp.num_value_heads)?;
                            let b_row = batch.gdp_b.view(row * b_dim, b_dim)?;
                            let mut out_row = batch.gdp_out.view(row * gdp.v_dim, gdp.v_dim)?;
                            deltanet_conv_silu_batch(
                                cuda,
                                &mixed_row,
                                &gdp.conv_kernel,
                                conv_state,
                                &mut conv_row,
                                1,
                                gdp.conv_dim,
                                gdp.conv_klen,
                            )?;
                            gdp_recurrent_clamped(
                                cuda,
                                ssm_state,
                                &conv_row,
                                &gdp.a_log,
                                &a_row,
                                &b_row,
                                &gdp.dt_bias,
                                &mut out_row,
                                scale,
                                gdp.l2_eps,
                                gdp.decay_lower_bound,
                                1,
                                gdp.head_key_dim,
                                gdp.head_value_dim,
                                gdp.num_value_heads,
                                gdp.num_key_heads,
                                gdp.num_householder,
                                qkv_order,
                                gdp.head_major,
                            )?;
                        }
                    }
                }

                let group_size = gdp.v_dim / gdp.num_key_heads;
                group_rmsnorm_gated_in_place(
                    cuda,
                    &mut batch.gdp_out,
                    &batch.gdp_z,
                    &gdp.norm,
                    eps,
                    group_size,
                    gdp.num_key_heads,
                    n,
                    gdp.norm_before_gate,
                )?;
            }
            gemm.project(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.out_proj,
                &batch.gdp_out,
                &mut batch.mixer_out,
                n,
            )?;
        }
        DeviceMixer::FullAttn(_) => {
            run_full_attn_batch(cuda, gemm, m5, index, batch, target, n)?;
        }
    }

    // 3. Wide write back
    {
        let _span = span!(
            cuda,
            Op::StreamMix,
            Cost::traffic(n * (2 * n_streams + 1) * hidden * 4),
            "L{index} m5_attn_write_batch"
        );
        wide_residual_write(
            cuda,
            &mut batch.streams,
            &batch.mixer_out,
            &m5.layers[index].attn_conn.write_logit,
            &m5.layers[index].attn_conn.retention_logit,
            max_forget,
            n,
            n_streams,
            hidden,
        )?;
    }

    // 4. Optional FFN
    let DeviceMistral5 {
        layers,
        host_scratch: m5h,
        ..
    } = m5;
    match &layers[index].ffn {
        DeviceMistral5Ffn::None => Ok(()),
        DeviceMistral5Ffn::Dense {
            ffn_conn,
            ffn_norm,
            w1,
            w2,
            inter,
        } => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_read_batch"
                );
                wide_residual_read(
                    cuda,
                    &mut batch.read_buf,
                    &batch.streams,
                    &ffn_conn.read_logit,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(n * hidden * 12),
                    "L{index} m5_ffn_norm_batch"
                );
                rmsnorm_rows(
                    cuda,
                    &mut batch.norm_buf,
                    &batch.read_buf,
                    ffn_norm,
                    eps,
                    hidden,
                    n,
                )?;
            }
            gemm.project(
                Op::GateUp,
                &mut batch.gemm,
                w1,
                &batch.norm_buf,
                &mut batch.ffn_act,
                n,
            )?;
            {
                let _span = span!(
                    cuda,
                    Op::Activation,
                    Cost::traffic(n * *inter * 8),
                    "L{index} m5_dense_act_batch"
                );
                clamped_relu2_in_place(cuda, &mut batch.ffn_act, n * *inter, clamp_scale)?;
            }
            gemm.project(
                Op::Down,
                &mut batch.gemm,
                w2,
                &batch.ffn_act,
                &mut batch.ffn_out,
                n,
            )?;
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write_batch"
                );
                wide_residual_write(
                    cuda,
                    &mut batch.streams,
                    &batch.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
        DeviceMistral5Ffn::HostDense {
            ffn_conn,
            ffn_norm,
            host,
        } => {
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_read_batch"
                );
                wide_residual_read(
                    cuda,
                    &mut batch.read_buf,
                    &batch.streams,
                    &ffn_conn.read_logit,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(n * hidden * 12),
                    "L{index} m5_ffn_norm_batch"
                );
                rmsnorm_rows(
                    cuda,
                    &mut batch.norm_buf,
                    &batch.read_buf,
                    ffn_norm,
                    eps,
                    hidden,
                    n,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::GateUp,
                    Cost::traffic(0),
                    "L{index} m5_host_dense_batch"
                );
                let elems = n * hidden;
                if m5h.batch_in.len() < elems {
                    m5h.batch_in.resize(elems, 0.0);
                }
                if m5h.batch_out.len() < elems {
                    m5h.batch_out.resize(elems, 0.0);
                }
                let inputs = &mut m5h.batch_in[..elems];
                let out = &mut m5h.batch_out[..elems];
                batch.norm_buf.download_f32_prefix(cuda, inputs)?;
                host.run_batch(inputs, n, hidden, out, clamp_scale)?;
                batch.ffn_out.upload_f32_at(cuda, 0, out)?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write_batch"
                );
                wide_residual_write(
                    cuda,
                    &mut batch.streams,
                    &batch.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
        DeviceMistral5Ffn::Moe { ffn_conn, moe } => {
            let src_streams = if shortcut_pos1 {
                &batch.pre_mixer_streams
            } else {
                &batch.streams
            };
            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (n_streams + 1) * hidden * 4),
                    "L{index} m5_moe_read_batch"
                );
                wide_residual_read(
                    cuda,
                    &mut batch.read_buf,
                    src_streams,
                    &moe.shortcut_read_logit,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            {
                let _span = span!(
                    cuda,
                    Op::RmsNorm,
                    Cost::traffic(n * hidden * 12),
                    "L{index} m5_moe_norm_batch"
                );
                rmsnorm_rows(
                    cuda,
                    &mut batch.moe_norm,
                    &batch.read_buf,
                    &moe.shortcut_pre_norm,
                    eps,
                    hidden,
                    n,
                )?;
            }
            gemm.project(
                Op::MoeRoute,
                &mut batch.gemm,
                &moe.router,
                &batch.moe_norm,
                &mut batch.moe_router_logits,
                n,
            )?;
            gemm.project_again(
                Op::GateUp,
                &mut batch.gemm,
                &moe.down_proj,
                &batch.moe_norm,
                &mut batch.moe_latent_in,
                n,
            )?;
            let route_len = n * moe.top_k;
            if m5h.batch_idx.len() < route_len {
                m5h.batch_idx.resize(route_len, 0);
            }
            if m5h.batch_w.len() < route_len {
                m5h.batch_w.resize(route_len, 0.0);
            }
            {
                let _span = span!(
                    cuda,
                    Op::MoeRoute,
                    Cost::traffic(0),
                    "L{index} m5_moe_topk_batch"
                );
                mistral5_route_topk(
                    cuda,
                    &mut batch.moe_indices,
                    &mut batch.moe_weights,
                    &batch.moe_router_logits,
                    moe.router_biases.as_ref(),
                    n,
                    moe.num_experts,
                    moe.top_k,
                    moe.routed_scale,
                    moe.bias_in_logit_space,
                )?;
                batch
                    .moe_indices
                    .download_i32_prefix(cuda, &mut m5h.batch_idx[..route_len])?;
                batch
                    .moe_weights
                    .download_f32_prefix(cuda, &mut m5h.batch_w[..route_len])?;
            }

            let batch_idx = std::mem::take(&mut m5h.batch_idx);
            let batch_w = std::mem::take(&mut m5h.batch_w);
            let res = (|| -> Result<(), DeviceError> {
                if n > 1
                    && let DeviceLatentExperts::Host { experts, .. } = &moe.experts
                {
                    if let LatentMoeExperts::Stacked(s) = experts
                        && let (StackedMat::Quant(w1), StackedMat::Quant(w2)) = (&s.w1, &s.w2)
                        && TableFormat::for_dtype(w1.dtype).is_some()
                        && TableFormat::for_dtype(w2.dtype).is_some()
                    {
                        let _span = span!(
                            cuda,
                            Op::MoeStream,
                            Cost::traffic(0),
                            "L{index} m5_moe_latent_stream"
                        );
                        if routed_table_latent_batch_streamed(
                            cuda,
                            w1,
                            w2,
                            s.experts,
                            s.expert_hidden,
                            s.latent,
                            moe.top_k,
                            n,
                            &batch_idx[..n * moe.top_k],
                            &batch_w[..n * moe.top_k],
                            &batch.moe_latent_in,
                            &mut batch.moe_latent_acc,
                            clamp_scale,
                            &mut batch.latent_stream,
                        )
                        .is_ok()
                        {
                            return Ok(());
                        }
                    }
                    let _span = span!(
                        cuda,
                        Op::MoeHostSplit,
                        Cost::traffic(0),
                        "L{index} m5_moe_host_batch"
                    );
                    let elems = n * moe.latent_dim;
                    if m5h.batch_in.len() < elems {
                        m5h.batch_in.resize(elems, 0.0);
                    }
                    if m5h.batch_out.len() < elems {
                        m5h.batch_out.resize(elems, 0.0);
                    }
                    batch
                        .moe_latent_in
                        .download_f32_prefix(cuda, &mut m5h.batch_in[..elems])?;
                    let route_len = n * moe.top_k;
                    let idx_usize: Vec<usize> = batch_idx[..route_len]
                        .iter()
                        .map(|&id| usize::try_from(id).unwrap_or(usize::MAX))
                        .collect();
                    mantle_engine::prefill::mistral5_host_experts_batch(
                        experts,
                        &idx_usize,
                        &batch_w[..route_len],
                        n,
                        moe.top_k,
                        &m5h.batch_in[..elems],
                        &mut m5h.batch_out[..elems],
                        moe.latent_dim,
                        clamp_scale,
                    )
                    .map_err(|e| unsupported(format!("mistral5 host experts batch: {e}")))?;
                    batch
                        .moe_latent_acc
                        .upload_f32_at(cuda, 0, &m5h.batch_out[..elems])?;
                    return Ok(());
                }
                for row in 0..n {
                    let lat_in = batch
                        .moe_latent_in
                        .view(row * moe.latent_dim, moe.latent_dim)?;
                    let mut lat_acc = batch
                        .moe_latent_acc
                        .view(row * moe.latent_dim, moe.latent_dim)?;
                    let row_idx = &batch_idx[row * moe.top_k..(row + 1) * moe.top_k];
                    let row_w = &batch_w[row * moe.top_k..(row + 1) * moe.top_k];
                    eval_latent_experts_token(
                        cuda,
                        blas,
                        mode,
                        &moe.experts,
                        row_idx,
                        row_w,
                        moe.num_experts,
                        moe.top_k,
                        moe.latent_dim,
                        clamp_scale,
                        &lat_in,
                        &mut lat_acc,
                        &mut batch.moe_latent_ex,
                        &mut batch.moe_expert_act,
                        scratch,
                        m5h,
                        None,
                    )?;
                }
                Ok(())
            })();
            m5h.batch_idx = batch_idx;
            m5h.batch_w = batch_w;
            res?;

            if let Some(ln) = &moe.latent_norm {
                {
                    let _span = span!(
                        cuda,
                        Op::RmsNorm,
                        Cost::traffic(n * moe.latent_dim * 12),
                        "L{index} m5_moe_latent_norm_batch"
                    );
                    rmsnorm_rows(
                        cuda,
                        &mut batch.moe_latent_in,
                        &batch.moe_latent_acc,
                        ln,
                        eps,
                        moe.latent_dim,
                        n,
                    )?;
                }
                gemm.project(
                    Op::Down,
                    &mut batch.gemm,
                    &moe.up_proj,
                    &batch.moe_latent_in,
                    &mut batch.ffn_out,
                    n,
                )?;
            } else {
                gemm.project(
                    Op::Down,
                    &mut batch.gemm,
                    &moe.up_proj,
                    &batch.moe_latent_acc,
                    &mut batch.ffn_out,
                    n,
                )?;
            }

            match &moe.shared {
                Some(DeviceLatentShared::Device(sh_norm, sh_w1, sh_w2, sh_w)) => {
                    {
                        let _span = span!(
                            cuda,
                            Op::StreamMix,
                            Cost::traffic(n * (n_streams + 1) * hidden * 4),
                            "L{index} m5_shared_read_batch"
                        );
                        wide_residual_read(
                            cuda,
                            &mut batch.read_buf,
                            &batch.streams,
                            &ffn_conn.read_logit,
                            n,
                            n_streams,
                            hidden,
                        )?;
                    }
                    {
                        let _span = span!(
                            cuda,
                            Op::RmsNorm,
                            Cost::traffic(n * hidden * 12),
                            "L{index} m5_shared_norm_batch"
                        );
                        rmsnorm_rows(
                            cuda,
                            &mut batch.norm_buf,
                            &batch.read_buf,
                            sh_norm,
                            eps,
                            hidden,
                            n,
                        )?;
                    }
                    gemm.project(
                        Op::GateUp,
                        &mut batch.gemm,
                        sh_w1,
                        &batch.norm_buf,
                        &mut batch.ffn_act,
                        n,
                    )?;
                    {
                        let _span = span!(
                            cuda,
                            Op::Activation,
                            Cost::traffic(n * *sh_w * 8),
                            "L{index} m5_shared_act_batch"
                        );
                        clamped_relu2_in_place(cuda, &mut batch.ffn_act, n * *sh_w, clamp_scale)?;
                    }
                    gemm.project(
                        Op::Down,
                        &mut batch.gemm,
                        sh_w2,
                        &batch.ffn_act,
                        &mut batch.mixer_out,
                        n,
                    )?;
                    {
                        let _span = span!(
                            cuda,
                            Op::Residual,
                            Cost::traffic(n * hidden * 12),
                            "L{index} m5_shared_add_batch"
                        );
                        add_vectors_n(cuda, &mut batch.ffn_out, &batch.mixer_out, n * hidden)?;
                    }
                }
                Some(DeviceLatentShared::Host(host)) => {
                    {
                        let _span = span!(
                            cuda,
                            Op::StreamMix,
                            Cost::traffic(n * (n_streams + 1) * hidden * 4),
                            "L{index} m5_shared_read_batch"
                        );
                        wide_residual_read(
                            cuda,
                            &mut batch.read_buf,
                            &batch.streams,
                            &ffn_conn.read_logit,
                            n,
                            n_streams,
                            hidden,
                        )?;
                    }
                    {
                        let _span = span!(
                            cuda,
                            Op::GateUp,
                            Cost::traffic(0),
                            "L{index} m5_host_shared_batch"
                        );
                        let elems = n * hidden;
                        if m5h.batch_in.len() < elems {
                            m5h.batch_in.resize(elems, 0.0);
                        }
                        if m5h.batch_out.len() < elems {
                            m5h.batch_out.resize(elems, 0.0);
                        }
                        let inputs = &mut m5h.batch_in[..elems];
                        let out = &mut m5h.batch_out[..elems];
                        batch.read_buf.download_f32_prefix(cuda, inputs)?;
                        batch.ffn_out.download_f32_prefix(cuda, out)?;
                        host.run_batch_add(inputs, n, hidden, out, eps, clamp_scale)?;
                        batch.ffn_out.upload_f32_at(cuda, 0, out)?;
                    }
                }
                None => {}
            }

            {
                let _span = span!(
                    cuda,
                    Op::StreamMix,
                    Cost::traffic(n * (2 * n_streams + 1) * hidden * 4),
                    "L{index} m5_ffn_write_batch"
                );
                wide_residual_write(
                    cuda,
                    &mut batch.streams,
                    &batch.ffn_out,
                    &ffn_conn.write_logit,
                    &ffn_conn.retention_logit,
                    max_forget,
                    n,
                    n_streams,
                    hidden,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_full_attn_batch(
    cuda: &Cuda,
    gemm: &Gemm<'_>,
    m5: &mut DeviceMistral5,
    index: usize,
    batch: &mut Mistral5BatchScratch,
    target: &mut Mistral5BatchTarget<'_, '_>,
    n: usize,
) -> Result<(), DeviceError> {
    let hidden = m5.hidden;
    let (heads, kv_heads, head_dim, q_dim, kv_stride, scale, shared_src) = {
        let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
            unreachable!();
        };
        gemm.project(
            Op::QkvProj,
            &mut batch.gemm,
            &attn.wq,
            &batch.norm_buf,
            &mut batch.q,
            n,
        )?;
        gemm.project_again(
            Op::QkvProj,
            &mut batch.gemm,
            &attn.wk,
            &batch.norm_buf,
            &mut batch.k,
            n,
        )?;
        gemm.project_again(
            Op::QkvProj,
            &mut batch.gemm,
            &attn.wv,
            &batch.norm_buf,
            &mut batch.v,
            n,
        )?;
        let shared_src = match &attn.dsa {
            DeviceDsaMode::Shared { source_block } => Some(*source_block),
            _ => None,
        };
        (
            attn.heads,
            attn.kv_heads,
            attn.head_dim,
            attn.q_dim,
            attn.kv_stride,
            attn.scale,
            shared_src,
        )
    };

    match target {
        Mistral5BatchTarget::Prefill { start_pos } => {
            let _attn_span = span!(
                cuda,
                Op::Attention,
                Cost::traffic(0),
                "L{index} m5_attn_prefill"
            );
            let start_pos = *start_pos;
            let end_pos = start_pos + n;

            // Store K/V rows into layer KV cache.
            let is_fp4 = {
                let DeviceMixer::FullAttn(attn) = &mut m5.layers[index].mixer else {
                    unreachable!();
                };
                match &mut attn.kv.storage {
                    DeviceKvStorage::F16 { k, v } => {
                        store_kv_f16_rows(
                            cuda,
                            k,
                            v,
                            &batch.k,
                            &batch.v,
                            start_pos,
                            0,
                            n,
                            kv_stride,
                            attn.kv.cache_len,
                        )?;
                        false
                    }
                    DeviceKvStorage::Q8 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        blocks_per_row,
                    } => {
                        store_kv_q8_rows(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &batch.k,
                            &batch.v,
                            start_pos,
                            0,
                            n,
                            kv_stride,
                            *blocks_per_row,
                            attn.kv.cache_len,
                        )?;
                        false
                    }
                    DeviceKvStorage::Fp4 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        ..
                    } => {
                        hadamard_heads(cuda, &mut batch.q, n * heads, head_dim, true)?;
                        store_kv_fp4_rows(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &batch.k,
                            &batch.v,
                            start_pos,
                            0,
                            n,
                            kv_heads,
                            head_dim,
                            kv_stride,
                            attn.kv.cache_len,
                        )?;
                        true
                    }
                    DeviceKvStorage::Specache(_) => {
                        return Err(unsupported("SpeCache is not supported for mistral_large5"));
                    }
                }
            };

            // Update DSA indexer keys for `"F"` and determine if any row in this chunk needs sparse selection.
            let dsa_topk_active: Option<usize> = if let Some(src_block) = shared_src {
                match &m5.layers[src_block].mixer {
                    DeviceMixer::FullAttn(src) => match &src.dsa {
                        DeviceDsaMode::Full(idx) if end_pos > idx.topk => Some(idx.topk),
                        _ => None,
                    },
                    _ => None,
                }
            } else {
                let DeviceMixer::FullAttn(attn) = &mut m5.layers[index].mixer else {
                    unreachable!();
                };
                if let DeviceDsaMode::Full(idx) = &mut attn.dsa {
                    gemm.project(
                        Op::QkvProj,
                        &mut batch.gemm,
                        &idx.wk,
                        &batch.norm_buf,
                        &mut batch.dsa_k_raw,
                        n,
                    )?;
                    layernorm_rows(
                        cuda,
                        &mut batch.dsa_k,
                        &batch.dsa_k_raw,
                        &idx.k_norm,
                        &idx.k_norm_bias,
                        n,
                        idx.head_dim,
                        idx.norm_eps,
                    )?;
                    copy_d2d(
                        cuda,
                        &idx.key_cache,
                        start_pos * idx.head_dim,
                        &batch.dsa_k,
                        0,
                        n * idx.head_dim,
                    )?;
                    if end_pos > idx.topk {
                        layernorm_rows(
                            cuda,
                            &mut batch.dsa_q_norm,
                            &batch.norm_buf,
                            &idx.q_norm,
                            &idx.q_norm_bias,
                            n,
                            hidden,
                            idx.norm_eps,
                        )?;
                        gemm.project(
                            Op::QkvProj,
                            &mut batch.gemm,
                            &idx.wq_b,
                            &batch.dsa_q_norm,
                            &mut batch.dsa_q,
                            n,
                        )?;
                        gemm.project(
                            Op::QkvProj,
                            &mut batch.gemm,
                            &idx.weights_proj,
                            &batch.norm_buf,
                            &mut batch.dsa_weights,
                            n,
                        )?;
                        dsa_score_select(
                            cuda,
                            &mut batch.dsa_packed_keys,
                            &mut batch.dsa_indices,
                            &batch.dsa_q,
                            &idx.key_cache,
                            &batch.dsa_weights,
                            n,
                            start_pos,
                            idx.heads,
                            idx.head_dim,
                            idx.topk,
                        )?;
                        // Save the last row's selection on the indexer so a subsequent shared block can use it.
                        copy_d2d(
                            cuda,
                            &idx.selected_indices,
                            0,
                            &batch.dsa_indices,
                            (n - 1) * idx.topk,
                            idx.topk,
                        )?;
                        idx.last_sparse_count = idx.topk;
                        Some(idx.topk)
                    } else {
                        idx.last_sparse_count = 0;
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(topk) = dsa_topk_active {
                let dst_kv = m5
                    .dsa_gathered_kv
                    .as_mut()
                    .ok_or_else(|| shape("dsa", "missing gathered KV buffer"))?;
                let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
                    unreachable!();
                };
                for row in 0..n {
                    let pos = start_pos + row;
                    let q_row = batch.q.view(row * q_dim, q_dim)?;
                    let mut out_row = batch.attn_out.view(row * q_dim, q_dim)?;
                    if pos + 1 > topk {
                        gather_kv_storage(
                            cuda,
                            dst_kv,
                            &attn.kv.storage,
                            attn.kv.cache_len,
                            &batch.dsa_indices,
                            row * topk,
                            topk,
                            kv_stride,
                        )?;
                        attend_kv_storage(
                            cuda,
                            &q_row,
                            &mut out_row,
                            &mut batch.attn_splits,
                            dst_kv,
                            topk - 1,
                            0,
                            None,
                            kv_stride,
                            head_dim,
                            heads,
                            kv_heads,
                            topk,
                            false,
                            scale,
                            0.0,
                        )?;
                    } else {
                        attend_kv_storage(
                            cuda,
                            &q_row,
                            &mut out_row,
                            &mut batch.attn_splits,
                            &attn.kv.storage,
                            pos,
                            0,
                            None,
                            kv_stride,
                            head_dim,
                            heads,
                            kv_heads,
                            attn.kv.cache_len,
                            false,
                            scale,
                            0.0,
                        )?;
                    }
                }
            } else {
                let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
                    unreachable!();
                };
                let tiled = end_pos <= attn.kv.cache_len
                    && attention_prefill_f16_supported(cuda, head_dim, heads, kv_heads)?;
                let mut ran_tiled = false;
                if tiled {
                    match &attn.kv.storage {
                        DeviceKvStorage::F16 { k, v } => {
                            attention_prefill_f16(
                                cuda,
                                &batch.q,
                                Some(&batch.k),
                                Some(&batch.v),
                                k,
                                v,
                                &mut batch.attn_out,
                                n,
                                start_pos,
                                kv_stride,
                                head_dim,
                                heads,
                                kv_heads,
                                attn.kv.cache_len,
                                scale,
                                0.0,
                                0,
                                PrefillBias::default(),
                            )?;
                            ran_tiled = true;
                        }
                        DeviceKvStorage::Q8 {
                            k,
                            k_scales,
                            v,
                            v_scales,
                            blocks_per_row,
                        } => {
                            attention_prefill_q8(
                                cuda,
                                &batch.q,
                                k,
                                v,
                                k_scales,
                                v_scales,
                                &mut batch.attn_out,
                                n,
                                start_pos,
                                kv_stride,
                                head_dim,
                                heads,
                                kv_heads,
                                attn.kv.cache_len,
                                *blocks_per_row,
                                scale,
                                0.0,
                                0,
                                PrefillBias::default(),
                            )?;
                            ran_tiled = true;
                        }
                        DeviceKvStorage::Fp4 {
                            k,
                            k_scales,
                            v,
                            v_scales,
                            ..
                        } => {
                            attention_prefill_fp4(
                                cuda,
                                &batch.q,
                                k,
                                v,
                                k_scales,
                                v_scales,
                                &mut batch.attn_out,
                                n,
                                start_pos,
                                kv_stride,
                                head_dim,
                                heads,
                                kv_heads,
                                attn.kv.cache_len,
                                scale,
                                0.0,
                                0,
                                PrefillBias::default(),
                            )?;
                            ran_tiled = true;
                        }
                        DeviceKvStorage::Specache(_) => {}
                    }
                }
                if !ran_tiled {
                    for row in 0..n {
                        let q_row = batch.q.view(row * q_dim, q_dim)?;
                        let mut out_row = batch.attn_out.view(row * q_dim, q_dim)?;
                        attend_kv_storage(
                            cuda,
                            &q_row,
                            &mut out_row,
                            &mut batch.attn_splits,
                            &attn.kv.storage,
                            start_pos + row,
                            0,
                            None,
                            kv_stride,
                            head_dim,
                            heads,
                            kv_heads,
                            attn.kv.cache_len,
                            false,
                            scale,
                            0.0,
                        )?;
                    }
                }
            }

            if is_fp4 {
                hadamard_heads(cuda, &mut batch.attn_out, n * heads, head_dim, false)?;
            }
        }
        Mistral5BatchTarget::Decode { seqs } => {
            let _attn_span = span!(
                cuda,
                Op::Attention,
                Cost::traffic(0),
                "L{index} m5_attn_batch_decode"
            );
            // Project batched DSA indexer inputs if this layer is `"F"`.
            let dsa_meta = {
                let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
                    unreachable!();
                };
                if let DeviceDsaMode::Full(idx) = &attn.dsa {
                    gemm.project(
                        Op::QkvProj,
                        &mut batch.gemm,
                        &idx.wk,
                        &batch.norm_buf,
                        &mut batch.dsa_k_raw,
                        n,
                    )?;
                    layernorm_rows(
                        cuda,
                        &mut batch.dsa_k,
                        &batch.dsa_k_raw,
                        &idx.k_norm,
                        &idx.k_norm_bias,
                        n,
                        idx.head_dim,
                        idx.norm_eps,
                    )?;
                    let any_sparse = seqs.iter().any(|s| s.pos + 1 > idx.topk);
                    if any_sparse {
                        layernorm_rows(
                            cuda,
                            &mut batch.dsa_q_norm,
                            &batch.norm_buf,
                            &idx.q_norm,
                            &idx.q_norm_bias,
                            n,
                            hidden,
                            idx.norm_eps,
                        )?;
                        gemm.project(
                            Op::QkvProj,
                            &mut batch.gemm,
                            &idx.wq_b,
                            &batch.dsa_q_norm,
                            &mut batch.dsa_q,
                            n,
                        )?;
                        gemm.project(
                            Op::QkvProj,
                            &mut batch.gemm,
                            &idx.weights_proj,
                            &batch.norm_buf,
                            &mut batch.dsa_weights,
                            n,
                        )?;
                    }
                    Some((idx.heads, idx.head_dim, idx.topk))
                } else {
                    None
                }
            };
            let shared_topk = shared_src.and_then(|src_block| match &m5.layers[src_block].mixer {
                DeviceMixer::FullAttn(src) => match &src.dsa {
                    DeviceDsaMode::Full(idx) => Some(idx.topk),
                    _ => None,
                },
                _ => None,
            });

            for (row, seq) in seqs.iter_mut().enumerate() {
                let pos = seq.pos;
                let mut q_row = batch.q.view(row * q_dim, q_dim)?;
                let k_row = batch.k.view(row * kv_stride, kv_stride)?;
                let v_row = batch.v.view(row * kv_stride, kv_stride)?;
                let mut out_row = batch.attn_out.view(row * q_dim, q_dim)?;

                let seq_m5 = seq
                    .mistral5
                    .as_mut()
                    .ok_or_else(|| shape("step_batch", "missing mistral5 seq state"))?;
                let DeviceMistral5LayerSeqState::FullAttn { kv, dsa_key_cache } =
                    &mut seq_m5.layers[index]
                else {
                    return Err(shape("step_batch", "expected mistral5 FullAttn seq state"));
                };
                let is_fp4 = matches!(kv.storage, DeviceKvStorage::Fp4 { .. });
                store_kv_single(
                    cuda, kv, &mut q_row, &k_row, &v_row, pos, None, heads, kv_heads, head_dim,
                    kv_stride,
                )?;

                let mut sparse_topk: Option<usize> = None;
                if let Some((idx_heads, idx_dim, topk)) = dsa_meta {
                    let kc = dsa_key_cache
                        .as_mut()
                        .ok_or_else(|| shape("step_batch", "missing DSA key cache"))?;
                    copy_d2d(
                        cuda,
                        kc,
                        pos * idx_dim,
                        &batch.dsa_k,
                        row * idx_dim,
                        idx_dim,
                    )?;
                    if pos + 1 > topk {
                        let q_idx = batch
                            .dsa_q
                            .view(row * idx_heads * idx_dim, idx_heads * idx_dim)?;
                        let w_idx = batch.dsa_weights.view(row * idx_heads, idx_heads)?;
                        let mut pk = batch.dsa_packed_keys.view(0, pos + 1)?;
                        let mut sel_row = batch.dsa_indices.view(row * topk, topk)?;
                        dsa_score_select(
                            cuda,
                            &mut pk,
                            &mut sel_row,
                            &q_idx,
                            kc,
                            &w_idx,
                            1,
                            pos,
                            idx_heads,
                            idx_dim,
                            topk,
                        )?;
                        sparse_topk = Some(topk);
                    }
                } else if let Some(topk) = shared_topk
                    && pos + 1 > topk
                {
                    sparse_topk = Some(topk);
                }

                if let Some(topk) = sparse_topk {
                    let dst_kv = m5
                        .dsa_gathered_kv
                        .as_mut()
                        .ok_or_else(|| shape("dsa", "missing gathered KV buffer"))?;
                    gather_kv_storage(
                        cuda,
                        dst_kv,
                        &kv.storage,
                        kv.cache_len,
                        &batch.dsa_indices,
                        row * topk,
                        topk,
                        kv_stride,
                    )?;
                    attend_kv_storage(
                        cuda,
                        &q_row,
                        &mut out_row,
                        &mut batch.attn_splits,
                        dst_kv,
                        topk - 1,
                        0,
                        None,
                        kv_stride,
                        head_dim,
                        heads,
                        kv_heads,
                        topk,
                        false,
                        scale,
                        0.0,
                    )?;
                } else {
                    attend_kv_storage(
                        cuda,
                        &q_row,
                        &mut out_row,
                        &mut batch.attn_splits,
                        &kv.storage,
                        pos,
                        0,
                        None,
                        kv_stride,
                        head_dim,
                        heads,
                        kv_heads,
                        kv.cache_len,
                        false,
                        scale,
                        0.0,
                    )?;
                }
                if is_fp4 {
                    hadamard_heads(cuda, &mut out_row, heads, head_dim, false)?;
                }
            }
        }
    }

    let DeviceMixer::FullAttn(attn) = &m5.layers[index].mixer else {
        unreachable!();
    };
    gemm.project(
        Op::OProj,
        &mut batch.gemm,
        &attn.wo,
        &batch.attn_out,
        &mut batch.mixer_out,
        n,
    )?;
    Ok(())
}
