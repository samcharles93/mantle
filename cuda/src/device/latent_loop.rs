//! Generic latent-looped decoder execution on a CUDA device.
//!
//! Executes any single-sublayer architecture (`linear_attention` Gated
//! DeltaProduct with configurable Householder rank `M`, `channel_order`,
//! `norm_before_gate`, and `l2_eps`; `full_attention` with optional RoPE via
//! `layer.no_rope`; or two-matrix ReLU² `mlp`) running an
//! `input -> recurrent^k -> output` schedule with scalar `(progress, budget)`
//! conditioning, loop seam modulation/gating, and per-layer FiLM + low-rank
//! adapter conditioning. All conditioning vectors depend only on
//! `(weights, passes)` and are precomputed on the host at load.

use std::cell::RefCell;

use mantle_engine::profile::Phase;
use mantle_engine::runtime::{
    GdpChannelOrder, GdpLayer, Instance, LatentLoopConfig, LatentLoopWeights, Layer, LinearBias,
    LoopConditioning, LoopKvMode, Weight,
};
use mantle_kernels::gemm::bf16::{Bf16Mat, matmat_bf16};
use mantle_kernels::gemm::quant::matmat_quant;
use mcf::DType as ModelDType;

use super::cost;
use super::graphs::{GdpGraphKey, GraphCache};
use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch, PrefillStats, QuantReuse, weight_wants_rht64};
use super::{
    DeviceError, DeviceKv, DeviceKvStorage, DeviceKvType, DeviceModel, DeviceSequenceState,
    DeviceSpecacheOptions, Dims, HeadOutput, Int8Decode, LmHeadScreen, PhaseScope, Resident,
    ResidentLayout, Scratch, WeightCache, WeightSeen, account_weight, allocate_kv_storage,
    attend_kv_storage, branch_scale, check_weight_shape, copy_dense_row, ensure_prefill_headroom,
    host_embedding_row, lm_head_quantised_width_for_screen, matvec_selected, matvec_selected_ready,
    push_kv_park_slices, quant_view, quantised_width, require_device_embedding,
    require_device_weight, run_lm_head, shape, try_dp4a_group, unsupported, upload_conv_kernel,
    upload_values, upload_weight, weight_seen_footprint,
};
use crate::profile::{Cost, Op, Stage, StageGuard, span};
use crate::{
    AttentionBiasInputs, AttentionSplits, Blas, Cuda, CudaError, DeviceBuffer, PinnedBuffer,
    PrefillBias, QuantTarget, ResidualRmsNorm, StreamEvent, adapter_up_add_quant_q8_dp4a,
    add_vectors_n, add2, apply_rope_pair, apply_rope_rows, apply_rope_rows_dev,
    attention_batch_fp4_biased, attention_batch_mixed_biased, attention_prefill_f16,
    attention_prefill_f16_supported, attention_prefill_fp4, attention_prefill_q8, concat_3_rows,
    decode_chunks, decode_head_warps, deltanet_conv_silu_batch, gated_residual,
    gated_residual_rmsnorm_film_quant, gdp_recurrent, group_rmsnorm_gated,
    group_rmsnorm_gated_in_place, hadamard_heads, logit_softcap_n, loop_state_update_exit,
    mul_broadcast, relu2_in_place, relu2_quant, rmsnorm, rmsnorm_film, rmsnorm_film_quant,
    rmsnorm_rows, scale_f32_in_place, scale_f32_in_place_n, small_bf16_matmul2_f32,
    small_bf16_matvec2_f32, store_kv_f16_rows, store_kv_fp4_rows, store_kv_pairs_f16,
    store_kv_pairs_f16_dev, store_kv_pairs_fp4, store_kv_pairs_fp4_dev,
    store_kv_pairs_q8_row_broadcast, store_kv_pairs_q8_row_broadcast_dev, store_kv_q8_rows,
};

/// Maximum rows per chunked batched prefill pass for a latent-looped model.
const LATENT_LOOP_PREFILL_CHUNK: usize = 256;

/// Token counts for which fused `small_bf16_matmul2_f32` beats two cuBLAS BF16
/// GEMMs plus an `f32 -> bf16` activation conversion for GDP `a_proj` +
/// `b_proj`. Measured on sm_86 (RTX 3050): the fused kernel loses at n = 1 and
/// from n = 16 up for wide gates (384 rows: 38 us vs 21 us), so the fused path
/// stops at 8 tokens there.
const SMALL_AB_MATMUL_MIN_ROWS: usize = 2;
const SMALL_AB_MATMUL_MAX_ROWS: usize = 8;

/// Narrow gates (`a_proj.rows + b_proj.rows`) keep the crossover up to 16
/// tokens, where cuBLAS is still dominated by per-launch overhead.
const SMALL_AB_MATMUL_NARROW_ROWS: usize = 64;
const SMALL_AB_MATMUL_NARROW_MAX_ROWS: usize = 16;

/// Sinusoidal frequency base for scalar `(progress, budget)` loop conditioning.
const LOOP_CONDITIONER_BASE: f32 = 100.0;

/// True when `instance` runs the generic latent-looped decoder path.
pub(super) fn is_latent_loop_model(instance: &Instance) -> bool {
    instance.config.latent_loop.is_some()
}

/// Resolves the number of recurrent loop passes for a latent-looped model.
pub(super) fn resolve_latent_loop_passes(
    instance: &Instance,
    requested: Option<usize>,
) -> Result<usize, DeviceError> {
    let cfg = latent_loop_cfg(instance)?;
    let max_loops = cfg.max_loops.max(1);
    let passes = requested.unwrap_or_else(|| cfg.default_loops.max(1));
    if passes == 0 || passes > max_loops {
        return Err(unsupported(format!(
            "latent_loop: loop_passes {passes} outside 1..={max_loops}"
        )));
    }
    Ok(passes)
}

fn latent_loop_cfg(instance: &Instance) -> Result<&LatentLoopConfig, DeviceError> {
    instance
        .config
        .latent_loop
        .as_ref()
        .ok_or_else(|| unsupported("latent_loop: missing latent-loop runtime config"))
}

fn latent_loop_weights(instance: &Instance) -> Result<&LatentLoopWeights, DeviceError> {
    instance
        .latent_loop
        .as_deref()
        .ok_or_else(|| unsupported("latent_loop: missing latent-loop global weights"))
}

fn layer_is_recurrent_stage(cfg: &LatentLoopConfig, index: usize) -> bool {
    index >= cfg.n_input_layers && index < cfg.n_input_layers + cfg.n_recurrent_layers
}

pub(super) fn layer_visit_count(cfg: &LatentLoopConfig, index: usize, passes: usize) -> usize {
    if layer_is_recurrent_stage(cfg, index) {
        passes
    } else {
        1
    }
}

fn full_attn_kv_slots(cfg: &LatentLoopConfig, index: usize, passes: usize) -> usize {
    if layer_is_recurrent_stage(cfg, index) && cfg.kv_mode == LoopKvMode::PerLoop {
        passes
    } else {
        1
    }
}

fn layer_uses_rope(instance: &Instance, layer: &Layer) -> bool {
    !layer.no_rope && !layer.rope(instance).0.is_empty()
}

/// Validates a latent-looped instance before any device allocations.
pub(super) fn validate_latent_loop(
    instance: &Instance,
    kv_type: DeviceKvType,
    loop_passes: usize,
    specache: Option<&DeviceSpecacheOptions>,
) -> Result<(), DeviceError> {
    if specache.is_some() {
        return Err(unsupported(
            "SpeCache does not support latent-looped models",
        ));
    }
    let cfg = latent_loop_cfg(instance)?;
    let globals = latent_loop_weights(instance)?;
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    if hidden == 0 || vocab == 0 || instance.max_context == 0 {
        return Err(unsupported(
            "latent_loop: model dimensions and context length must be positive",
        ));
    }
    if !instance.rms_epsilon.is_finite()
        || !instance.mu_p_scale.is_finite()
        || !instance.config.embedding_multiplier.is_finite()
        || !instance.config.lm_head_multiplier.is_finite()
        || !instance.config.final_logit_softcap.is_finite()
    {
        return Err(unsupported(
            "latent_loop: non-finite model scaling parameter",
        ));
    }
    if loop_passes == 0 || loop_passes > cfg.max_loops {
        return Err(unsupported(format!(
            "latent_loop: loop_passes {loop_passes} outside 1..={}",
            cfg.max_loops
        )));
    }
    if cfg.cond_hidden_size == 0 || !cfg.cond_hidden_size.is_multiple_of(2) {
        return Err(unsupported(
            "latent_loop: cond_hidden_size must be positive and even",
        ));
    }
    let split_sum = cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers;
    if split_sum != instance.layers.len() || instance.layers.is_empty() {
        return Err(unsupported(
            "latent_loop: stage split disagrees with layer count",
        ));
    }
    if instance.head_input.norm().is_none_or(|n| n.len() != hidden) {
        return Err(shape(
            "output_norm",
            "latent_loop output norm width mismatch",
        ));
    }
    require_device_embedding(&instance.embeddings)?;
    if instance.embeddings.cols() != hidden || instance.embeddings.rows() < vocab {
        return Err(shape(
            instance.embeddings.name(),
            "latent_loop embedding shape mismatch",
        ));
    }
    require_device_weight(&instance.output, "output projection")?;
    check_weight_shape(&instance.output, hidden, vocab, "output projection")?;

    let dc = cfg.cond_hidden_size;
    check_linear_bias(&globals.conditioner.mlp_0, 2 * dc, dc, "cond_mlp_0")?;
    check_linear_bias(&globals.conditioner.mlp_2, dc, dc, "cond_mlp_2")?;
    if globals.seam.entry_norm.len() != hidden
        || globals.state_update.base_alpha_raw.len() != hidden
    {
        return Err(shape(
            "latent_loop",
            "seam or state_update vector width mismatch",
        ));
    }
    check_linear_bias(&globals.seam.entry_gamma, dc, hidden, "seam_entry_gamma")?;
    check_linear_bias(&globals.seam.entry_beta, dc, hidden, "seam_entry_beta")?;
    check_linear_bias(&globals.seam.exit_gate, dc, hidden, "seam_exit_gate")?;
    if let Some(mix) = &globals.seam.input_mix {
        check_linear_bias(mix, dc, hidden, "seam_input_mix")?;
    }
    check_linear_bias(&globals.state_update.proj, hidden, hidden, "state_proj")?;
    require_device_weight(&globals.state_update.proj.weight, "latent_loop state_proj")?;

    for (index, layer) in instance.layers.iter().enumerate() {
        let what = |detail: &str| unsupported(format!("latent_loop layer {index}: {detail}"));
        if !layer.single_sublayer {
            return Err(what(
                "latent-looped device path requires single-sublayer blocks",
            ));
        }
        let Some((norm, _)) = layer.single_norms() else {
            return Err(what("missing single-stream norm"));
        };
        if norm.len() != hidden {
            return Err(what("layer norm width differs from hidden size"));
        }
        if index >= cfg.n_input_layers {
            let lc = layer
                .loop_conditioning
                .as_ref()
                .ok_or_else(|| what("missing loop_conditioning weights"))?;
            check_linear_bias(&lc.gamma_head, dc, hidden, "gamma_head")?;
            check_linear_bias(&lc.beta_head, dc, hidden, "beta_head")?;
            check_linear_bias(&lc.gate_head, dc, hidden, "gate_head")?;
            if lc.rank > 0 {
                check_linear_bias(&lc.adapter_gate, dc, lc.rank, "adapter_gate")?;
                check_weight_shape(&lc.down_proj, hidden, lc.rank, "lc.down_proj")?;
                check_weight_shape(&lc.up_proj, lc.rank, hidden, "lc.up_proj")?;
                require_device_weight(&lc.down_proj, &format!("layer {index} lc.down_proj"))?;
                require_device_weight(&lc.up_proj, &format!("layer {index} lc.up_proj"))?;
            }
        }
        match layer.attn_type.as_str() {
            "linear_attention" => {
                let gdp = layer
                    .gdp
                    .as_ref()
                    .ok_or_else(|| what("missing GDP weights"))?;
                validate_gdp(gdp, hidden, index, false, &what)?;
            }
            "full_attention" => {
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
                if layer_uses_rope(instance, layer) {
                    let (inv_freq, _) = layer.rope(instance);
                    if !head_dim.is_multiple_of(2) || inv_freq.len() * 2 > head_dim {
                        return Err(what("RoPE table does not fit head_dim"));
                    }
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
                let wq = layer.wq.as_ref().ok_or_else(|| what("missing q_proj"))?;
                let wk = layer.wk.as_ref().ok_or_else(|| what("missing k_proj"))?;
                let wv = layer.wv.as_ref().ok_or_else(|| what("missing v_proj"))?;
                let wo = layer.wo.as_ref().ok_or_else(|| what("missing o_proj"))?;
                check_weight_shape(wq, hidden, q_dim, "q_proj")?;
                check_weight_shape(wk, hidden, kv_stride, "k_proj")?;
                check_weight_shape(wv, hidden, kv_stride, "v_proj")?;
                check_weight_shape(wo, q_dim, hidden, "o_proj")?;
                for (w, n) in [
                    (wq, "q_proj"),
                    (wk, "k_proj"),
                    (wv, "v_proj"),
                    (wo, "o_proj"),
                ] {
                    require_device_weight(w, &format!("layer {index} {n}"))?;
                }
            }
            "mlp" => {
                let up = layer
                    .ffn_up
                    .as_ref()
                    .ok_or_else(|| what("missing mlp up_proj"))?;
                let down = layer
                    .ffn_down
                    .as_ref()
                    .ok_or_else(|| what("missing mlp down_proj"))?;
                let width = up.rows();
                if width == 0 {
                    return Err(what("mlp width is zero"));
                }
                check_weight_shape(up, hidden, width, "mlp.up_proj")?;
                check_weight_shape(down, width, hidden, "mlp.down_proj")?;
                require_device_weight(up, &format!("layer {index} mlp.up_proj"))?;
                require_device_weight(down, &format!("layer {index} mlp.down_proj"))?;
            }
            other => return Err(what(&format!("unsupported layer_type {other:?}"))),
        }
    }
    Ok(())
}

fn check_linear_bias(
    lb: &LinearBias,
    cols: usize,
    rows: usize,
    name: &str,
) -> Result<(), DeviceError> {
    check_weight_shape(&lb.weight, cols, rows, name)?;
    if lb.bias.len() != rows {
        return Err(shape(
            &lb.bias.name,
            format!("{name} bias length {} != {rows}", lb.bias.len()),
        ));
    }
    Ok(())
}

pub(super) fn validate_gdp(
    gdp: &GdpLayer,
    hidden: usize,
    index: usize,
    require_equal_heads: bool,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    let invalid_geom = gdp.num_key_heads == 0
        || gdp.num_value_heads == 0
        || gdp.head_key_dim == 0
        || gdp.head_value_dim == 0
        || gdp.num_householder == 0
        || if require_equal_heads {
            gdp.num_key_heads != gdp.num_value_heads
        } else {
            !gdp.num_value_heads.is_multiple_of(gdp.num_key_heads)
                || !gdp.l2_eps.is_finite()
                || gdp.l2_eps < 0.0
        };
    if invalid_geom {
        let msg = if require_equal_heads {
            "invalid mistral5 GDP head dimensions"
        } else {
            "invalid GDP head, householder, or l2_eps geometry"
        };
        return Err(what(msg));
    }
    let conv_dim = gdp.conv_dim();
    if gdp.conv.cols == 0
        || gdp.conv.rows != conv_dim
        || gdp.conv.data.len() != conv_dim * gdp.conv.cols
    {
        return Err(what("GDP conv1d kernel shape mismatch"));
    }
    if gdp.norm.len() != gdp.v_dim()
        || gdp.a_log.len() != gdp.num_value_heads
        || gdp.dt_bias.len() != gdp.num_value_heads
    {
        return Err(what("GDP vector length mismatch"));
    }
    for (w, cols, rows, name) in [
        (&gdp.q_proj, hidden, gdp.q_dim(), "gdp.q_proj"),
        (&gdp.k_proj, hidden, gdp.k_dim(), "gdp.k_proj"),
        (&gdp.v_proj, hidden, gdp.v_proj_dim(), "gdp.v_proj"),
        (&gdp.a_proj, hidden, gdp.num_value_heads, "gdp.a_proj"),
        (&gdp.b_proj, hidden, gdp.b_dim(), "gdp.b_proj"),
        (&gdp.z_proj, hidden, gdp.v_dim(), "gdp.z_proj"),
        (&gdp.out_proj, gdp.v_dim(), hidden, "gdp.out_proj"),
    ] {
        check_weight_shape(w, cols, rows, name)?;
        require_device_weight(w, &format!("layer {index} {name}"))?;
    }
    Ok(())
}

/// Computes `Dims` for a latent-looped model so shared `Scratch` covers all
/// projection input widths (`hidden`, `max_q_dim`, `max_v_dim`, `max_ffn`, `adapter_rank`).
pub(super) fn dims_of_latent_loop(instance: &Instance) -> Result<Dims, DeviceError> {
    let cfg = latent_loop_cfg(instance)?;
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let mut n_head = instance.head_count.max(1);
    let mut max_ffn = 1usize;
    let mut max_q_dim = 1usize;
    let mut max_kv_stride = 1usize;
    let mut max_v_dim = 0usize;
    for layer in &instance.layers {
        match layer.attn_type.as_str() {
            "full_attention" => {
                let heads = if layer.head_count > 0 {
                    layer.head_count
                } else {
                    instance.head_count
                };
                n_head = n_head.max(heads);
                max_q_dim = max_q_dim.max(heads * layer.head_dim);
                max_kv_stride = max_kv_stride.max(layer.head_kv * layer.head_dim);
            }
            "linear_attention" => {
                if let Some(gdp) = layer.gdp.as_deref() {
                    max_v_dim = max_v_dim.max(gdp.v_dim());
                }
            }
            "mlp" => {
                if let Some(up) = &layer.ffn_up {
                    max_ffn = max_ffn.max(up.rows());
                }
            }
            _ => {}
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
        // Keep shared `Scratch::delta` unallocated (latent-loop allocates its
        // own GDP scratch), while sizing `x_quant`/`bf16_act` via `max_gate_concat`.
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
        max_gate_concat: max_v_dim.max(cfg.adapter_rank),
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

/// Accounts all device-resident 2D matrices for a latent-looped model
/// (excluding `output` and optional `embeddings`, which the caller accounts).
pub(super) fn account_latent_loop_weights(
    instance: &Instance,
    dense_mlp_on_device: Option<&[bool]>,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    let globals = latent_loop_weights(instance)?;
    account_weight(&globals.state_update.proj.weight, seen, total)?;
    for (index, layer) in instance.layers.iter().enumerate() {
        if let Some(lc) = layer.loop_conditioning.as_deref()
            && lc.rank > 0
        {
            account_weight(&lc.down_proj, seen, total)?;
            account_weight(&lc.up_proj, seen, total)?;
        }
        match layer.attn_type.as_str() {
            "linear_attention" => {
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
                }
            }
            "full_attention" => {
                for w in [&layer.wq, &layer.wk, &layer.wv, &layer.wo]
                    .into_iter()
                    .flatten()
                {
                    account_weight(w, seen, total)?;
                }
            }
            "mlp" if dense_mlp_on_device.is_none_or(|mask| mask[index]) => {
                if let Some(up) = &layer.ffn_up {
                    account_weight(up, seen, total)?;
                }
                if let Some(down) = &layer.ffn_down {
                    account_weight(down, seen, total)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Exact device bytes and buffer count for all latent-loop auxiliary buffers
/// (norms, precomputed conditioning/seam vectors, optional RoPE tables, GDP
/// conv/SSM weights and per-visit states).
pub(super) fn planned_latent_loop_aux_bytes(
    instance: &Instance,
    passes: usize,
) -> Result<(usize, usize), DeviceError> {
    let cfg = latent_loop_cfg(instance)?;
    let hidden = instance.config.embedding_length;
    let mut bytes = 0usize;
    let mut count = 0usize;
    let mut add = |elems: usize, elem_bytes: usize| -> Result<(), DeviceError> {
        bytes = bytes
            .checked_add(
                elems
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| shape("latent_loop aux", "overflow"))?,
            )
            .ok_or_else(|| shape("latent_loop aux", "overflow"))?;
        count += 1;
        Ok(())
    };
    add(hidden, 4)?; // seam_entry_norm
    add(hidden, 4)?; // state_proj_bias
    add(hidden, 4)?; // base_alpha_sp
    for t in 0..passes {
        add(hidden, 4)?; // exit_gate[t]
        if t > 0 {
            add(hidden, 4)?; // entry_scale[t]
            add(hidden, 4)?; // entry_shift[t]
            if cfg.input_mixing {
                add(hidden, 4)?; // input_mix[t]
            }
        }
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        add(hidden, 4)?; // layer norm
        if index >= cfg.n_input_layers {
            let slots = layer_visit_count(cfg, index, passes);
            let rank = layer.loop_conditioning.as_deref().map_or(0, |lc| lc.rank);
            for _ in 0..slots {
                add(hidden, 4)?; // scale
                add(hidden, 4)?; // shift
                add(hidden, 4)?; // gate
                if rank > 0 {
                    add(rank, 4)?; // adapter_gate
                }
            }
        }
        if layer.attn_type == "full_attention" && layer_uses_rope(instance, layer) {
            let (inv_freq, _) = layer.rope(instance);
            add(inv_freq.len(), 8)?;
        }
        if let Some(gdp) = layer.gdp.as_deref() {
            let conv_dim = gdp.conv_dim();
            let klen = gdp.conv.cols;
            let visits = layer_visit_count(cfg, index, passes);
            add(conv_dim * klen, 4)?; // conv_kernel
            add(gdp.v_dim(), 4)?; // norm
            add(gdp.num_value_heads, 4)?; // a_log
            add(gdp.num_value_heads, 4)?; // dt_bias
            let conv_state_len = (klen.saturating_sub(1) * conv_dim).max(1);
            let ssm_len = gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim;
            for _ in 0..visits {
                add(conv_state_len, 4)?;
                add(ssm_len, 4)?;
            }
        }
    }
    Ok((bytes, count))
}

/// Planned KV cache bytes for all latent-loop `full_attention` layers,
/// accounting for `PerLoop` vs `LastLoop` slot counts and optional granule rounding.
pub(super) fn planned_latent_loop_kv_rounded(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    passes: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let cfg = latent_loop_cfg(instance)?;
    let overflow = || shape("latent_loop kv", "allocation size overflows usize");
    let mut total = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.attn_type != "full_attention" {
            continue;
        }
        let stride = layer.head_kv * layer.head_dim;
        if stride == 0 {
            continue;
        }
        let elems = context.checked_mul(stride).ok_or_else(overflow)?;
        let buffers: [usize; 2] = match kv_type {
            DeviceKvType::F16 => [elems.checked_mul(2).ok_or_else(overflow)?, 0],
            DeviceKvType::Q8 => {
                if !stride.is_multiple_of(32) {
                    return Err(unsupported(format!(
                        "Q8 KV cache requires kv_stride ({stride}) to be a multiple of 32"
                    )));
                }
                let scales = context
                    .checked_mul(stride / 32)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?;
                [elems, scales]
            }
            DeviceKvType::Fp4 => {
                if !stride.is_multiple_of(16) {
                    return Err(unsupported(format!(
                        "FP4 KV cache requires kv_stride ({stride}) to be a multiple of 16"
                    )));
                }
                let packed = context.checked_mul(stride / 2).ok_or_else(overflow)?;
                let scales = context.checked_mul(stride / 16).ok_or_else(overflow)?;
                [packed, scales]
            }
        };
        let per_side = buffers
            .iter()
            .filter(|&&b| b > 0)
            .try_fold(0usize, |sum, &b| {
                let rounded = if b >= granule {
                    b.div_ceil(granule).checked_mul(granule)?
                } else {
                    b
                };
                sum.checked_add(rounded)
            })
            .ok_or_else(overflow)?;
        let per_slot = per_side.checked_mul(2).ok_or_else(overflow)?;
        let slots = full_attn_kv_slots(cfg, index, passes);
        total = per_slot
            .checked_mul(slots)
            .and_then(|v| total.checked_add(v))
            .ok_or_else(overflow)?;
    }
    Ok(total)
}

struct LatentLoopScratchSizes {
    hidden: usize,
    adapter_rank: usize,
    max_gdp_q: usize,
    max_gdp_k: usize,
    max_gdp_v_proj: usize,
    max_gdp_conv: usize,
    max_gdp_v: usize,
    max_gdp_v_heads: usize,
    max_gdp_b: usize,
    max_mlp: usize,
}

/// Per-token device scratch for latent-loop decode.
pub(super) struct LatentLoopDeviceScratch {
    input_h: DeviceBuffer,
    state: DeviceBuffer,
    loop_input: DeviceBuffer,
    y: DeviceBuffer,
    mixer_out: DeviceBuffer,
    adapter_mid: DeviceBuffer,
    adapter_out: DeviceBuffer,
    state_proj_out: DeviceBuffer,
    gdp_q: DeviceBuffer,
    gdp_k: DeviceBuffer,
    gdp_v: DeviceBuffer,
    gdp_mixed: DeviceBuffer,
    gdp_conv: DeviceBuffer,
    gdp_z: DeviceBuffer,
    gdp_a: DeviceBuffer,
    gdp_b: DeviceBuffer,
    gdp_out: DeviceBuffer,
    mlp_up: DeviceBuffer,
}

impl LatentLoopDeviceScratch {
    fn sizes(instance: &Instance) -> LatentLoopScratchSizes {
        let hidden = instance.config.embedding_length;
        let adapter_rank = instance
            .config
            .latent_loop
            .as_ref()
            .map_or(1, |c| c.adapter_rank.max(1));
        let mut max_gdp_q = 1usize;
        let mut max_gdp_k = 1usize;
        let mut max_gdp_v_proj = 1usize;
        let mut max_gdp_conv = 1usize;
        let mut max_gdp_v = 1usize;
        let mut max_gdp_v_heads = 1usize;
        let mut max_gdp_b = 1usize;
        let mut max_mlp = 1usize;
        for layer in &instance.layers {
            if let Some(gdp) = layer.gdp.as_deref() {
                max_gdp_q = max_gdp_q.max(gdp.q_dim());
                max_gdp_k = max_gdp_k.max(gdp.k_dim());
                max_gdp_v_proj = max_gdp_v_proj.max(gdp.v_proj_dim());
                max_gdp_conv = max_gdp_conv.max(gdp.conv_dim());
                max_gdp_v = max_gdp_v.max(gdp.v_dim());
                max_gdp_v_heads = max_gdp_v_heads.max(gdp.num_value_heads);
                max_gdp_b = max_gdp_b.max(gdp.b_dim());
            }
            if layer.attn_type == "mlp"
                && let Some(up) = &layer.ffn_up
            {
                max_mlp = max_mlp.max(up.rows());
            }
        }
        LatentLoopScratchSizes {
            hidden,
            adapter_rank,
            max_gdp_q,
            max_gdp_k,
            max_gdp_v_proj,
            max_gdp_conv,
            max_gdp_v,
            max_gdp_v_heads,
            max_gdp_b,
            max_mlp,
        }
    }

    pub(super) fn planned_bytes(instance: &Instance) -> usize {
        let s = Self::sizes(instance);
        let elems = s.hidden * 7
            + s.adapter_rank
            + s.max_gdp_q
            + s.max_gdp_k
            + s.max_gdp_v_proj
            + s.max_gdp_conv * 2
            + s.max_gdp_v * 2
            + s.max_gdp_v_heads
            + s.max_gdp_b
            + s.max_mlp;
        elems * 4
    }

    fn new(cuda: &Cuda, instance: &Instance) -> Result<Self, DeviceError> {
        let s = Self::sizes(instance);
        Ok(Self {
            input_h: cuda.alloc_f32(s.hidden)?,
            state: cuda.alloc_f32(s.hidden)?,
            loop_input: cuda.alloc_f32(s.hidden)?,
            y: cuda.alloc_f32(s.hidden)?,
            mixer_out: cuda.alloc_f32(s.hidden)?,
            adapter_mid: cuda.alloc_f32(s.adapter_rank)?,
            adapter_out: cuda.alloc_f32(s.hidden)?,
            state_proj_out: cuda.alloc_f32(s.hidden)?,
            gdp_q: cuda.alloc_f32(s.max_gdp_q)?,
            gdp_k: cuda.alloc_f32(s.max_gdp_k)?,
            gdp_v: cuda.alloc_f32(s.max_gdp_v_proj)?,
            gdp_mixed: cuda.alloc_f32(s.max_gdp_conv)?,
            gdp_conv: cuda.alloc_f32(s.max_gdp_conv)?,
            gdp_z: cuda.alloc_f32(s.max_gdp_v)?,
            gdp_a: cuda.alloc_f32(s.max_gdp_v_heads)?,
            gdp_b: cuda.alloc_f32(s.max_gdp_b)?,
            gdp_out: cuda.alloc_f32(s.max_gdp_v)?,
            mlp_up: cuda.alloc_f32(s.max_mlp)?,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.input_h.byte_len()
            + self.state.byte_len()
            + self.loop_input.byte_len()
            + self.y.byte_len()
            + self.mixer_out.byte_len()
            + self.adapter_mid.byte_len()
            + self.adapter_out.byte_len()
            + self.state_proj_out.byte_len()
            + self.gdp_q.byte_len()
            + self.gdp_k.byte_len()
            + self.gdp_v.byte_len()
            + self.gdp_mixed.byte_len()
            + self.gdp_conv.byte_len()
            + self.gdp_z.byte_len()
            + self.gdp_a.byte_len()
            + self.gdp_b.byte_len()
            + self.gdp_out.byte_len()
            + self.mlp_up.byte_len()
    }
}

struct DeviceSeamSlot {
    entry_scale: Option<DeviceBuffer>,
    entry_shift: Option<DeviceBuffer>,
    input_mix: Option<DeviceBuffer>,
    exit_gate: DeviceBuffer,
}

impl DeviceSeamSlot {
    fn aux_byte_len(&self) -> usize {
        self.entry_scale.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.entry_shift.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.input_mix.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.exit_gate.byte_len()
    }
}

struct DeviceCondSlot {
    scale: DeviceBuffer,
    shift: DeviceBuffer,
    gate: DeviceBuffer,
    adapter_gate: Option<DeviceBuffer>,
}

impl DeviceCondSlot {
    fn aux_byte_len(&self) -> usize {
        self.scale.byte_len()
            + self.shift.byte_len()
            + self.gate.byte_len()
            + self.adapter_gate.as_ref().map_or(0, DeviceBuffer::byte_len)
    }
}

struct DeviceLayerCond {
    down_proj: Option<Resident>,
    up_proj: Option<Resident>,
    rank: usize,
    slots: Vec<DeviceCondSlot>,
}

impl DeviceLayerCond {
    fn aux_byte_len(&self) -> usize {
        self.slots.iter().map(DeviceCondSlot::aux_byte_len).sum()
    }
}

pub(super) struct DeviceGdpVisit {
    conv_state: DeviceBuffer,
    ssm_state: DeviceBuffer,
}

struct DeviceGdpLayer {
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
    visits: Vec<DeviceGdpVisit>,
    num_key_heads: usize,
    num_value_heads: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    num_householder: usize,
    channel_order: GdpChannelOrder,
    norm_before_gate: bool,
    l2_eps: f32,
    conv_klen: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    v_proj_dim: usize,
    b_dim: usize,
    conv_dim: usize,
}

impl DeviceGdpLayer {
    fn aux_byte_len(&self) -> usize {
        self.conv_kernel.byte_len()
            + self.norm.byte_len()
            + self.a_log.byte_len()
            + self.dt_bias.byte_len()
            + self
                .visits
                .iter()
                .map(|v| v.conv_state.byte_len() + v.ssm_state.byte_len())
                .sum::<usize>()
    }
}

struct DeviceLatentFullAttn {
    wq: Resident,
    wk: Resident,
    wv: Resident,
    wo: Resident,
    rope_inv_freq: Option<DeviceBuffer>,
    rope_half: usize,
    rope_scale: f32,
    head_count: usize,
    kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_stride: usize,
    scale: f32,
    kv_slots: Vec<DeviceKv>,
}

impl DeviceLatentFullAttn {
    fn aux_byte_len(&self) -> usize {
        self.rope_inv_freq
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
    }
}

struct HostRelu2MlpBufs {
    pinned_in: PinnedBuffer,
    pinned_out: PinnedBuffer,
    d2h_event: StreamEvent,
    h2d_event: StreamEvent,
    h2d_pending: bool,
    host_in: Vec<f32>,
    host_out: Vec<f32>,
    mid: Vec<f32>,
}

impl Drop for HostRelu2MlpBufs {
    fn drop(&mut self) {
        if self.h2d_pending {
            let _ = self.h2d_event.synchronize();
            self.h2d_pending = false;
        }
    }
}

/// Evaluates `dst[n, rows] = x[n, cols] * w^T` on the host for any supported
/// dense or quantized `Weight`.
fn host_weight_matmat(
    dst: &mut [f32],
    weight: &Weight,
    x: &[f32],
    n: usize,
) -> Result<(), DeviceError> {
    let rows = weight.rows();
    let cols = weight.cols();
    if dst.len() < n * rows || x.len() < n * cols {
        return Err(shape(weight.name(), "host matmat buffer length mismatch"));
    }
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => match mat.dtype {
            ModelDType::BF16 => {
                let bmat = Bf16Mat {
                    rows: mat.rows,
                    cols: mat.cols,
                    stride: mat.stride,
                    raw: mat.raw(),
                };
                matmat_bf16(&mut dst[..n * rows], &bmat, &x[..n * cols], n);
                Ok(())
            }
            ModelDType::F32 => {
                let mut row_buf = vec![0.0f32; cols];
                for r in 0..rows {
                    copy_dense_row(mat, r, &mut row_buf)?;
                    for t in 0..n {
                        let xr = &x[t * cols..(t + 1) * cols];
                        let mut acc = 0.0f32;
                        for (a, b) in row_buf.iter().zip(xr.iter()) {
                            acc += a * b;
                        }
                        dst[t * rows + r] = acc;
                    }
                }
                Ok(())
            }
            other => Err(unsupported(format!(
                "{}: host dense matmat unsupported for {other}",
                weight.name()
            ))),
        },
        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. } => {
            let qm = quant_view(weight)?;
            matmat_quant(&mut dst[..n * rows], &qm, &x[..n * cols], n);
            Ok(())
        }
    }
}

/// Host-offloaded two-matrix ReLU² MLP when full VRAM residency does not fit.
struct HostRelu2Mlp {
    up: Weight,
    down: Weight,
    hidden: usize,
    width: usize,
    bufs: RefCell<HostRelu2MlpBufs>,
}

impl HostRelu2Mlp {
    fn new(cuda: &Cuda, up: Weight, down: Weight, hidden: usize) -> Result<Self, DeviceError> {
        let width = up.rows();
        Ok(Self {
            up,
            down,
            hidden,
            width,
            bufs: RefCell::new(HostRelu2MlpBufs {
                pinned_in: cuda.alloc_pinned_f32(hidden)?,
                pinned_out: cuda.alloc_pinned_f32(hidden)?,
                d2h_event: StreamEvent::new(cuda)?,
                h2d_event: StreamEvent::new(cuda)?,
                h2d_pending: false,
                host_in: Vec::new(),
                host_out: Vec::new(),
                mid: vec![0.0; width],
            }),
        })
    }

    fn weight_bytes(&self) -> usize {
        self.up.raw().len().saturating_add(self.down.raw().len())
    }

    fn eval_rows(
        up: &Weight,
        down: &Weight,
        input: &[f32],
        output: &mut [f32],
        mid: &mut [f32],
        n: usize,
    ) -> Result<(), DeviceError> {
        host_weight_matmat(mid, up, input, n)?;
        for v in mid.iter_mut() {
            *v = if *v > 0.0 { *v * *v } else { 0.0 };
        }
        host_weight_matmat(output, down, mid, n)
    }

    fn run_single(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let mut bufs = self.bufs.borrow_mut();
        let HostRelu2MlpBufs {
            pinned_in,
            pinned_out,
            d2h_event,
            h2d_event,
            h2d_pending,
            mid,
            ..
        } = &mut *bufs;
        x_dev.download_f32_into_pinned(cuda, pinned_in, hidden)?;
        d2h_event.record(cuda)?;
        d2h_event.synchronize()?;
        if *h2d_pending {
            h2d_event.synchronize()?;
            *h2d_pending = false;
        }
        Self::eval_rows(
            &self.up,
            &self.down,
            &pinned_in.as_slice()[..hidden],
            &mut pinned_out.as_mut_slice()[..hidden],
            &mut mid[..self.width],
            1,
        )?;
        y_dev.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
        h2d_event.record(cuda)?;
        *h2d_pending = true;
        Ok(())
    }

    fn run_batch(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            return self.run_single(cuda, x_dev, y_dev);
        }
        let elems = n * self.hidden;
        let mid_elems = n * self.width;
        let mut bufs = self.bufs.borrow_mut();
        if bufs.host_in.len() < elems {
            bufs.host_in.resize(elems, 0.0);
        }
        if bufs.host_out.len() < elems {
            bufs.host_out.resize(elems, 0.0);
        }
        if bufs.mid.len() < mid_elems {
            bufs.mid.resize(mid_elems, 0.0);
        }
        let HostRelu2MlpBufs {
            host_in,
            host_out,
            mid,
            ..
        } = &mut *bufs;
        x_dev.download_f32_prefix(cuda, &mut host_in[..elems])?;
        Self::eval_rows(
            &self.up,
            &self.down,
            &host_in[..elems],
            &mut host_out[..elems],
            &mut mid[..mid_elems],
            n,
        )?;
        y_dev.upload_f32_at(cuda, 0, &host_out[..elems])?;
        Ok(())
    }
}

enum DeviceLatentLoopMixer {
    Gdp(Box<DeviceGdpLayer>),
    FullAttn(Box<DeviceLatentFullAttn>),
    Mlp { up: Resident, down: Resident },
    HostMlp(Box<HostRelu2Mlp>),
}

struct DeviceLatentLoopLayer {
    norm: DeviceBuffer,
    cond: Option<DeviceLayerCond>,
    mixer: DeviceLatentLoopMixer,
}

impl DeviceLatentLoopLayer {
    fn aux_byte_len(&self) -> usize {
        self.norm.byte_len()
            + self.cond.as_ref().map_or(0, DeviceLayerCond::aux_byte_len)
            + match &self.mixer {
                DeviceLatentLoopMixer::Gdp(gdp) => gdp.aux_byte_len(),
                DeviceLatentLoopMixer::FullAttn(attn) => attn.aux_byte_len(),
                DeviceLatentLoopMixer::Mlp { .. } | DeviceLatentLoopMixer::HostMlp(_) => 0,
            }
    }
}

pub(super) struct LatentLoopCheckpoint {
    gdp: Vec<(usize, usize, Vec<u8>, Vec<u8>)>,
}

/// Static (context-independent) latent-loop device state uploaded before KV sizing.
pub(super) struct LatentLoopStatic {
    cfg: LatentLoopConfig,
    passes: usize,
    hidden: usize,
    seam_entry_norm: DeviceBuffer,
    state_proj: Resident,
    state_proj_bias: DeviceBuffer,
    base_alpha_sp: DeviceBuffer,
    seams: Vec<DeviceSeamSlot>,
    layers: Vec<DeviceLatentLoopLayer>,
    scratch: LatentLoopDeviceScratch,
}

/// Per-layer mutable state owned by one [`DeviceSequenceState`] for a
/// latent-looped decoder.
pub(super) enum DeviceLatentLoopLayerState {
    Gdp(Vec<DeviceGdpVisit>),
    FullAttn(Vec<DeviceKv>),
    Stateless,
}

/// Complete per-sequence mutable state for a latent-looped decoder.
pub(super) struct DeviceLatentLoopSeqState {
    pub(super) layers: Vec<DeviceLatentLoopLayerState>,
}

impl DeviceLatentLoopSeqState {
    pub(super) fn has_recurrent(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l, DeviceLatentLoopLayerState::Gdp(_)))
    }

    pub(super) fn reset_recurrent(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            if let DeviceLatentLoopLayerState::Gdp(visits) = layer {
                for visit in visits {
                    scale_f32_in_place(cuda, &mut visit.conv_state, 0.0)?;
                    scale_f32_in_place(cuda, &mut visit.ssm_state, 0.0)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        for layer in &self.layers {
            if let DeviceLatentLoopLayerState::FullAttn(slots) = layer {
                for kv in slots {
                    if !kv.ring && pos > kv.cache_len {
                        return Err(DeviceError::ContextExceeded {
                            pos: pos - 1,
                            max: kv.cache_len,
                        });
                    }
                }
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
                DeviceLatentLoopLayerState::Gdp(visits) => {
                    for visit in visits {
                        push(&visit.conv_state, visit.conv_state.byte_len())?;
                        push(&visit.ssm_state, visit.ssm_state.byte_len())?;
                    }
                }
                DeviceLatentLoopLayerState::FullAttn(slots) => {
                    for kv in slots {
                        push_kv_park_slices(kv, pos, push)?;
                    }
                }
                DeviceLatentLoopLayerState::Stateless => {}
            }
        }
        Ok(())
    }
}

struct LatentLoopDecodeCache {
    cap: usize,
    batch: LatentLoopBatch,
    logits: DeviceBuffer,
}

/// Complete device-resident latent-loop state (including per-visit KV caches).
pub(super) struct DeviceLatentLoop {
    cfg: LatentLoopConfig,
    passes: usize,
    hidden: usize,
    seam_entry_norm: DeviceBuffer,
    state_proj: Resident,
    state_proj_bias: DeviceBuffer,
    base_alpha_sp: DeviceBuffer,
    seams: Vec<DeviceSeamSlot>,
    layers: Vec<DeviceLatentLoopLayer>,
    scratch: LatentLoopDeviceScratch,
    decode_batch: Option<Box<LatentLoopDecodeCache>>,
}

fn eval_linear_bias_host(lb: &LinearBias, x: &[f32]) -> Result<Vec<f32>, DeviceError> {
    let mut out = vec![0.0f32; lb.bias.len()];
    host_weight_matmat(&mut out, &lb.weight, x, 1)?;
    for (o, &b) in out.iter_mut().zip(&lb.bias.values) {
        *o += b;
    }
    Ok(out)
}

fn write_sinusoidal(value: f32, out: &mut [f32]) {
    let half = out.len() / 2;
    let ln_base = LOOP_CONDITIONER_BASE.ln();
    for j in 0..half {
        let freq = (-ln_base * (j as f32) / (half as f32)).exp();
        let arg = value * freq * LOOP_CONDITIONER_BASE;
        out[j] = arg.cos();
        out[half + j] = arg.sin();
    }
}

fn compute_conditioning_vecs(
    globals: &LatentLoopWeights,
    cfg: &LatentLoopConfig,
    passes: usize,
) -> Result<Vec<Vec<f32>>, DeviceError> {
    let dc = cfg.cond_hidden_size;
    let budget = (passes.min(cfg.max_loops) as f32) / (cfg.max_loops as f32);
    let mut cond_in = vec![0.0f32; 2 * dc];
    let mut c_loops = Vec::with_capacity(passes);
    for t in 0..passes {
        let progress = ((t + 1) as f32) / (passes as f32);
        write_sinusoidal(progress, &mut cond_in[..dc]);
        write_sinusoidal(budget, &mut cond_in[dc..2 * dc]);
        let mut mid = eval_linear_bias_host(&globals.conditioner.mlp_0, &cond_in)?;
        for v in &mut mid {
            *v = *v / (1.0 + (-*v).exp());
        }
        let c = eval_linear_bias_host(&globals.conditioner.mlp_2, &mid)?;
        c_loops.push(c);
    }
    Ok(c_loops)
}

impl LatentLoopStatic {
    pub(super) fn build(
        cuda: &Cuda,
        instance: &Instance,
        passes: usize,
        dense_mlp_on_device: &[bool],
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let cfg = latent_loop_cfg(instance)?.clone();
        let globals = latent_loop_weights(instance)?;
        let hidden = instance.config.embedding_length;
        let c_loops = compute_conditioning_vecs(globals, &cfg, passes)?;

        let seam_entry_norm = upload_values(cuda, &globals.seam.entry_norm)?;
        let state_proj = upload_weight(cuda, &globals.state_update.proj.weight, cache)?;
        let state_proj_bias = upload_values(cuda, &globals.state_update.proj.bias)?;
        let base_alpha_host: Vec<f32> = globals
            .state_update
            .base_alpha_raw
            .values
            .iter()
            .map(|&v| if v > 20.0 { v } else { v.exp().ln_1p() })
            .collect();
        let base_alpha_sp = cuda.alloc_from(&base_alpha_host)?;

        let mut seams = Vec::with_capacity(passes);
        for (t, c) in c_loops.iter().enumerate() {
            let (entry_scale, entry_shift, input_mix) = if t > 0 {
                let mut sc = eval_linear_bias_host(&globals.seam.entry_gamma, c)?;
                for v in &mut sc {
                    *v += 1.0;
                }
                let sh = eval_linear_bias_host(&globals.seam.entry_beta, c)?;
                let mx = match &globals.seam.input_mix {
                    Some(mix_lb) => Some(cuda.alloc_from(&eval_linear_bias_host(mix_lb, c)?)?),
                    None => None,
                };
                (Some(cuda.alloc_from(&sc)?), Some(cuda.alloc_from(&sh)?), mx)
            } else {
                (None, None, None)
            };
            let mut eg = eval_linear_bias_host(&globals.seam.exit_gate, c)?;
            if t == 0 {
                for v in &mut eg {
                    *v += 1.0;
                }
            }
            seams.push(DeviceSeamSlot {
                entry_scale,
                entry_shift,
                input_mix,
                exit_gate: cuda.alloc_from(&eg)?,
            });
        }

        let mut layers = Vec::with_capacity(instance.layers.len());
        for (index, layer) in instance.layers.iter().enumerate() {
            let (norm_vec, _) = layer
                .single_norms()
                .ok_or_else(|| shape("latent_loop", "missing layer norm"))?;
            let norm = upload_values(cuda, norm_vec)?;
            let cond = if index >= cfg.n_input_layers {
                let lc = layer
                    .loop_conditioning
                    .as_deref()
                    .ok_or_else(|| shape("latent_loop", "missing loop_conditioning"))?;
                let is_rec = layer_is_recurrent_stage(&cfg, index);
                let c_slice: &[Vec<f32>] = if is_rec {
                    &c_loops
                } else {
                    &c_loops[passes - 1..passes]
                };
                Some(upload_layer_cond(cuda, lc, c_slice, cache)?)
            } else {
                None
            };
            let visits = layer_visit_count(&cfg, index, passes);
            let mixer = match layer.attn_type.as_str() {
                "linear_attention" => {
                    let gdp = layer
                        .gdp
                        .as_deref()
                        .ok_or_else(|| shape("latent_loop", "missing GDP layer"))?;
                    DeviceLatentLoopMixer::Gdp(Box::new(upload_gdp(cuda, gdp, visits, cache)?))
                }
                "full_attention" => {
                    let heads = if layer.head_count > 0 {
                        layer.head_count
                    } else {
                        instance.head_count
                    };
                    let head_dim = layer.head_dim;
                    let kv_heads = layer.head_kv;
                    let scale = if layer.attn_scale == 0.0 {
                        (1.0 / (head_dim as f64).sqrt()) as f32
                    } else {
                        layer.attn_scale
                    };
                    let (inv_freq, rope_scale) = layer.rope(instance);
                    let rope_inv_freq = if !layer.no_rope && !inv_freq.is_empty() {
                        Some(cuda.alloc_from_f64(inv_freq)?)
                    } else {
                        None
                    };
                    let rope_half = if rope_inv_freq.is_some() {
                        inv_freq.len()
                    } else {
                        0
                    };
                    DeviceLatentLoopMixer::FullAttn(Box::new(DeviceLatentFullAttn {
                        wq: upload_weight(cuda, layer.wq.as_ref().expect("validated"), cache)?,
                        wk: upload_weight(cuda, layer.wk.as_ref().expect("validated"), cache)?,
                        wv: upload_weight(cuda, layer.wv.as_ref().expect("validated"), cache)?,
                        wo: upload_weight(cuda, layer.wo.as_ref().expect("validated"), cache)?,
                        rope_inv_freq,
                        rope_half,
                        rope_scale,
                        head_count: heads,
                        kv_heads,
                        head_dim,
                        q_dim: heads * head_dim,
                        kv_stride: kv_heads * head_dim,
                        scale,
                        kv_slots: Vec::new(),
                    }))
                }
                "mlp" => {
                    let up = layer.ffn_up.as_ref().expect("validated");
                    let down = layer.ffn_down.as_ref().expect("validated");
                    if dense_mlp_on_device[index] {
                        DeviceLatentLoopMixer::Mlp {
                            up: upload_weight(cuda, up, cache)?,
                            down: upload_weight(cuda, down, cache)?,
                        }
                    } else {
                        DeviceLatentLoopMixer::HostMlp(Box::new(HostRelu2Mlp::new(
                            cuda,
                            up.clone(),
                            down.clone(),
                            hidden,
                        )?))
                    }
                }
                other => return Err(unsupported(format!("latent_loop layer_type {other:?}"))),
            };
            layers.push(DeviceLatentLoopLayer { norm, cond, mixer });
        }

        let scratch = LatentLoopDeviceScratch::new(cuda, instance)?;
        Ok(Self {
            cfg,
            passes,
            hidden,
            seam_entry_norm,
            state_proj,
            state_proj_bias,
            base_alpha_sp,
            seams,
            layers,
            scratch,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.seam_entry_norm.byte_len()
            + self.state_proj_bias.byte_len()
            + self.base_alpha_sp.byte_len()
            + self
                .seams
                .iter()
                .map(DeviceSeamSlot::aux_byte_len)
                .sum::<usize>()
            + self
                .layers
                .iter()
                .map(DeviceLatentLoopLayer::aux_byte_len)
                .sum::<usize>()
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        self.scratch.byte_len()
    }

    pub(super) fn with_kv(
        mut self,
        cuda: &Cuda,
        context: usize,
        kv_type: DeviceKvType,
    ) -> Result<DeviceLatentLoop, DeviceError> {
        for (index, layer) in self.layers.iter_mut().enumerate() {
            if let DeviceLatentLoopMixer::FullAttn(attn) = &mut layer.mixer {
                let slots = full_attn_kv_slots(&self.cfg, index, self.passes);
                let mut kv_slots = Vec::with_capacity(slots);
                for _ in 0..slots {
                    let storage = allocate_kv_storage(cuda, kv_type, context, attn.kv_stride)?;
                    kv_slots.push(DeviceKv {
                        storage,
                        kv_stride: attn.kv_stride,
                        cache_len: context,
                        ring: false,
                        qsa_tail: None,
                        qsa_blocks: None,
                    });
                }
                attn.kv_slots = kv_slots;
            }
        }
        Ok(DeviceLatentLoop {
            cfg: self.cfg,
            passes: self.passes,
            hidden: self.hidden,
            seam_entry_norm: self.seam_entry_norm,
            state_proj: self.state_proj,
            state_proj_bias: self.state_proj_bias,
            base_alpha_sp: self.base_alpha_sp,
            seams: self.seams,
            layers: self.layers,
            scratch: self.scratch,
            decode_batch: None,
        })
    }
}

fn upload_layer_cond(
    cuda: &Cuda,
    lc: &LoopConditioning,
    c_slice: &[Vec<f32>],
    cache: &mut WeightCache,
) -> Result<DeviceLayerCond, DeviceError> {
    let (down_proj, up_proj) = if lc.rank > 0 {
        (
            Some(upload_weight(cuda, &lc.down_proj, cache)?),
            Some(upload_weight(cuda, &lc.up_proj, cache)?),
        )
    } else {
        (None, None)
    };
    let mut slots = Vec::with_capacity(c_slice.len());
    for c in c_slice {
        let mut sc = eval_linear_bias_host(&lc.gamma_head, c)?;
        for v in &mut sc {
            *v += 1.0;
        }
        let sh = eval_linear_bias_host(&lc.beta_head, c)?;
        let mut gt = eval_linear_bias_host(&lc.gate_head, c)?;
        for v in &mut gt {
            *v += 1.0;
        }
        let adapter_gate = if lc.rank > 0 {
            let ag = eval_linear_bias_host(&lc.adapter_gate, c)?;
            Some(cuda.alloc_from(&ag)?)
        } else {
            None
        };
        slots.push(DeviceCondSlot {
            scale: cuda.alloc_from(&sc)?,
            shift: cuda.alloc_from(&sh)?,
            gate: cuda.alloc_from(&gt)?,
            adapter_gate,
        });
    }
    Ok(DeviceLayerCond {
        down_proj,
        up_proj,
        rank: lc.rank,
        slots,
    })
}

fn upload_gdp(
    cuda: &Cuda,
    gdp: &GdpLayer,
    visits: usize,
    cache: &mut WeightCache,
) -> Result<DeviceGdpLayer, DeviceError> {
    let conv_dim = gdp.conv_dim();
    let conv_klen = gdp.conv.cols;
    let conv_state_len = (conv_klen.saturating_sub(1) * conv_dim).max(1);
    let ssm_len = gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim;
    let mut visit_states = Vec::with_capacity(visits);
    for _ in 0..visits {
        visit_states.push(DeviceGdpVisit {
            conv_state: cuda.alloc_from(&vec![0.0f32; conv_state_len])?,
            ssm_state: cuda.alloc_from(&vec![0.0f32; ssm_len])?,
        });
    }
    Ok(DeviceGdpLayer {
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
        visits: visit_states,
        num_key_heads: gdp.num_key_heads,
        num_value_heads: gdp.num_value_heads,
        head_key_dim: gdp.head_key_dim,
        head_value_dim: gdp.head_value_dim,
        num_householder: gdp.num_householder,
        channel_order: gdp.channel_order,
        norm_before_gate: gdp.norm_before_gate,
        l2_eps: gdp.l2_eps,
        conv_klen,
        q_dim: gdp.q_dim(),
        k_dim: gdp.k_dim(),
        v_dim: gdp.v_dim(),
        v_proj_dim: gdp.v_proj_dim(),
        b_dim: gdp.b_dim(),
        conv_dim,
    })
}

impl DeviceLatentLoop {
    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn has_host_mlp(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.mixer, DeviceLatentLoopMixer::HostMlp(_)))
    }

    pub(super) fn mlp_residency_stats(&self) -> (usize, usize, usize) {
        let mut dev = 0usize;
        let mut host = 0usize;
        let mut host_bytes = 0usize;
        for layer in &self.layers {
            match &layer.mixer {
                DeviceLatentLoopMixer::Mlp { .. } => dev += 1,
                DeviceLatentLoopMixer::HostMlp(h) => {
                    host += 1;
                    host_bytes += h.weight_bytes();
                }
                _ => {}
            }
        }
        (dev, host, host_bytes)
    }

    pub(super) fn kv_byte_len(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                DeviceLatentLoopMixer::FullAttn(attn) => {
                    attn.kv_slots.iter().map(DeviceKv::byte_len).sum()
                }
                _ => 0,
            })
            .sum()
    }

    pub(super) fn attention_chunk_counts(&self, pos: usize, sm_count: usize) -> Vec<u8> {
        let positions = pos + 1;
        let mut counts = Vec::new();
        for layer in &self.layers {
            if let DeviceLatentLoopMixer::FullAttn(attn) = &layer.mixer {
                let warps = decode_head_warps(attn.head_count, attn.kv_heads, attn.head_dim);
                let chunks = decode_chunks(positions, warps, sm_count);
                counts.push(chunks.min(u8::MAX as usize) as u8);
            }
        }
        counts
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            if let DeviceLatentLoopMixer::Gdp(gdp) = &mut layer.mixer {
                for visit in &mut gdp.visits {
                    scale_f32_in_place(cuda, &mut visit.conv_state, 0.0)?;
                    scale_f32_in_place(cuda, &mut visit.ssm_state, 0.0)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn new_sequence_state(
        &self,
        cuda: &Cuda,
        kv_type: DeviceKvType,
    ) -> Result<DeviceLatentLoopSeqState, DeviceError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let state = match &layer.mixer {
                DeviceLatentLoopMixer::Gdp(gdp) => {
                    let mut visits = Vec::with_capacity(gdp.visits.len());
                    for src in &gdp.visits {
                        let mut conv_state = cuda.alloc_f32(src.conv_state.len())?;
                        scale_f32_in_place(cuda, &mut conv_state, 0.0)?;
                        let mut ssm_state = cuda.alloc_f32(src.ssm_state.len())?;
                        scale_f32_in_place(cuda, &mut ssm_state, 0.0)?;
                        visits.push(DeviceGdpVisit {
                            conv_state,
                            ssm_state,
                        });
                    }
                    DeviceLatentLoopLayerState::Gdp(visits)
                }
                DeviceLatentLoopMixer::FullAttn(attn) => {
                    let mut slots = Vec::with_capacity(attn.kv_slots.len());
                    for src in &attn.kv_slots {
                        slots.push(DeviceKv {
                            storage: allocate_kv_storage(
                                cuda,
                                kv_type,
                                src.cache_len,
                                src.kv_stride,
                            )?,
                            kv_stride: src.kv_stride,
                            cache_len: src.cache_len,
                            ring: src.ring,
                            qsa_tail: None,
                            qsa_blocks: None,
                        });
                    }
                    DeviceLatentLoopLayerState::FullAttn(slots)
                }
                DeviceLatentLoopMixer::Mlp { .. } | DeviceLatentLoopMixer::HostMlp(_) => {
                    DeviceLatentLoopLayerState::Stateless
                }
            };
            layers.push(state);
        }
        Ok(DeviceLatentLoopSeqState { layers })
    }

    pub(super) fn validate_sequence_state(
        &self,
        op: &str,
        state: &DeviceLatentLoopSeqState,
    ) -> Result<(), DeviceError> {
        if state.layers.len() != self.layers.len() {
            return Err(shape(
                op,
                format!(
                    "expected {} latent-loop layer states, got {}",
                    self.layers.len(),
                    state.layers.len()
                ),
            ));
        }
        for (i, (layer, seq_layer)) in self.layers.iter().zip(&state.layers).enumerate() {
            match (&layer.mixer, seq_layer) {
                (DeviceLatentLoopMixer::Gdp(gdp), DeviceLatentLoopLayerState::Gdp(visits)) => {
                    if visits.len() != gdp.visits.len() {
                        return Err(shape(
                            op,
                            format!("layer {i}: latent-loop GDP visit count mismatch"),
                        ));
                    }
                    for (want, got) in gdp.visits.iter().zip(visits.iter()) {
                        if got.conv_state.len() != want.conv_state.len()
                            || got.ssm_state.len() != want.ssm_state.len()
                        {
                            return Err(shape(
                                op,
                                format!("layer {i}: latent-loop GDP state buffer size mismatch"),
                            ));
                        }
                    }
                }
                (
                    DeviceLatentLoopMixer::FullAttn(attn),
                    DeviceLatentLoopLayerState::FullAttn(slots),
                ) => {
                    if slots.len() != attn.kv_slots.len() {
                        return Err(shape(
                            op,
                            format!("layer {i}: latent-loop KV slot count mismatch"),
                        ));
                    }
                    for (want, got) in attn.kv_slots.iter().zip(slots.iter()) {
                        if got.kv_stride != want.kv_stride || got.cache_len != want.cache_len {
                            return Err(shape(
                                op,
                                format!("layer {i}: latent-loop KV slot shape mismatch"),
                            ));
                        }
                    }
                }
                (
                    DeviceLatentLoopMixer::Mlp { .. } | DeviceLatentLoopMixer::HostMlp(_),
                    DeviceLatentLoopLayerState::Stateless,
                ) => {}
                _ => {
                    return Err(shape(
                        op,
                        format!("layer {i}: latent-loop sequence state kind mismatch"),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_live_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        for layer in &self.layers {
            if let DeviceLatentLoopMixer::FullAttn(attn) = &layer.mixer {
                for kv in &attn.kv_slots {
                    if !kv.ring && pos > kv.cache_len {
                        return Err(DeviceError::ContextExceeded {
                            pos: pos - 1,
                            max: kv.cache_len,
                        });
                    }
                }
            }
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
                DeviceLatentLoopMixer::Gdp(gdp) => {
                    for visit in &gdp.visits {
                        push(&visit.conv_state, visit.conv_state.byte_len())?;
                        push(&visit.ssm_state, visit.ssm_state.byte_len())?;
                    }
                }
                DeviceLatentLoopMixer::FullAttn(attn) => {
                    for kv in &attn.kv_slots {
                        push_kv_park_slices(kv, pos, push)?;
                    }
                }
                DeviceLatentLoopMixer::Mlp { .. } | DeviceLatentLoopMixer::HostMlp(_) => {}
            }
        }
        Ok(())
    }

    pub(super) fn swap_sequence_state(&mut self, state: &mut DeviceLatentLoopSeqState) {
        for (layer, seq_layer) in self.layers.iter_mut().zip(state.layers.iter_mut()) {
            match (&mut layer.mixer, seq_layer) {
                (DeviceLatentLoopMixer::Gdp(gdp), DeviceLatentLoopLayerState::Gdp(visits)) => {
                    std::mem::swap(&mut gdp.visits, visits);
                }
                (
                    DeviceLatentLoopMixer::FullAttn(attn),
                    DeviceLatentLoopLayerState::FullAttn(slots),
                ) => {
                    std::mem::swap(&mut attn.kv_slots, slots);
                }
                _ => {}
            }
        }
    }

    pub(super) fn checkpoint_async(
        &self,
        cuda: &Cuda,
    ) -> Result<LatentLoopCheckpoint, DeviceError> {
        let mut gdp = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let DeviceLatentLoopMixer::Gdp(g) = &layer.mixer {
                for (slot_idx, visit) in g.visits.iter().enumerate() {
                    gdp.push((
                        layer_idx,
                        slot_idx,
                        visit.conv_state.snapshot_bytes_async(cuda)?,
                        visit.ssm_state.snapshot_bytes_async(cuda)?,
                    ));
                }
            }
        }
        Ok(LatentLoopCheckpoint { gdp })
    }

    pub(super) fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        saved: &LatentLoopCheckpoint,
    ) -> Result<(), DeviceError> {
        for (layer_idx, slot_idx, conv_bytes, ssm_bytes) in &saved.gdp {
            if let Some(layer) = self.layers.get_mut(*layer_idx)
                && let DeviceLatentLoopMixer::Gdp(g) = &mut layer.mixer
                && let Some(visit) = g.visits.get_mut(*slot_idx)
            {
                visit.conv_state.upload_bytes_at(cuda, 0, conv_bytes)?;
                visit.ssm_state.upload_bytes_at(cuda, 0, ssm_bytes)?;
            }
        }
        Ok(())
    }
}

/// Runs one latent-looped single-token forward step from `scratch.x` through
/// the output head (works both directly and inside CUDA graph capture).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_latent_loop_core_layers(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    output: &Resident,
    screen: Option<(&LmHeadScreen, bool)>,
    output_norm: &DeviceBuffer,
    ll: &mut DeviceLatentLoop,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    mode: Int8Decode,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
) -> Result<bool, DeviceError> {
    // Whole-token graph capture reaches this entry point, so per-GDP graphs
    // stay off here: a nested capture attempt would fail and disable replay.
    run_latent_loop_core_layers_inner(
        cuda,
        blas,
        scratch,
        output,
        screen,
        output_norm,
        ll,
        rms_epsilon,
        lm_head_multiplier,
        final_logit_softcap,
        mode,
        pos,
        dev_meta,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_latent_loop_core_layers_inner(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    output: &Resident,
    screen: Option<(&LmHeadScreen, bool)>,
    output_norm: &DeviceBuffer,
    ll: &mut DeviceLatentLoop,
    rms_epsilon: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    mode: Int8Decode,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
) -> Result<bool, DeviceError> {
    let _token = PhaseScope::new(cuda, Phase::Token);
    let hidden = ll.hidden;
    let n_in = ll.cfg.n_input_layers;
    let rec_end = n_in + ll.cfg.n_recurrent_layers;
    let passes = ll.passes;
    let kv_mode = ll.cfg.kv_mode;

    run_latent_loop_layer_range(
        cuda,
        blas,
        &mut ll.layers,
        0..n_in,
        0,
        None,
        pos,
        dev_meta,
        hidden,
        rms_epsilon,
        mode,
        scratch,
        &mut ll.scratch,
        graphs.as_deref_mut(),
    )?;

    copy_d2d(cuda, &ll.scratch.input_h, 0, &scratch.x, 0, hidden)?;
    copy_d2d(cuda, &ll.scratch.state, 0, &scratch.x, 0, hidden)?;

    for t in 0..passes {
        add2(
            cuda,
            &mut ll.scratch.loop_input,
            &ll.scratch.state,
            &ll.scratch.input_h,
            hidden,
        )?;
        if t == 0 {
            copy_d2d(cuda, &scratch.x, 0, &ll.scratch.loop_input, 0, hidden)?;
        } else {
            let seam = &ll.seams[t];
            let film = match (&seam.entry_scale, &seam.entry_shift) {
                (Some(sc), Some(sh)) => Some((sc, sh)),
                _ => None,
            };
            let mix = seam.input_mix.as_ref().map(|m| (m, &ll.scratch.input_h));
            rmsnorm_film(
                cuda,
                &mut scratch.x,
                &ll.scratch.loop_input,
                &ll.seam_entry_norm,
                film,
                mix,
                rms_epsilon,
                1,
                hidden,
            )?;
        }

        run_latent_loop_layer_range(
            cuda,
            blas,
            &mut ll.layers,
            n_in..rec_end,
            t,
            Some(kv_mode),
            pos,
            dev_meta,
            hidden,
            rms_epsilon,
            mode,
            scratch,
            &mut ll.scratch,
            graphs.as_deref_mut(),
        )?;

        matvec_selected(
            cuda,
            blas,
            mode,
            &ll.state_proj,
            &mut ll.scratch.state_proj_out,
            &ll.scratch.loop_input,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        loop_state_update_exit(
            cuda,
            &mut ll.scratch.state,
            &scratch.x,
            &ll.scratch.state_proj_out,
            &ll.state_proj_bias,
            &ll.base_alpha_sp,
            &ll.seams[t].exit_gate,
            1,
            hidden,
        )?;
    }

    copy_d2d(cuda, &scratch.x, 0, &ll.scratch.state, 0, hidden)?;

    let total_layers = ll.layers.len();
    run_latent_loop_layer_range(
        cuda,
        blas,
        &mut ll.layers,
        rec_end..total_layers,
        0,
        None,
        pos,
        dev_meta,
        hidden,
        rms_epsilon,
        mode,
        scratch,
        &mut ll.scratch,
        graphs,
    )?;

    let _p = PhaseScope::new(cuda, Phase::OutputNorm);
    let head_ready = lm_head_quantised_width_for_screen(output, mode, screen);
    let section = span!(
        cuda,
        Op::RmsNorm,
        cost::norm(hidden, head_ready),
        "output_norm [1x{hidden}]"
    );
    ResidualRmsNorm {
        x: &mut scratch.x,
        branch: None,
        post_weight: None,
        scale: 1.0,
        norm_weight: output_norm,
        out: &mut scratch.norm,
        quant: head_ready.map(|cols| QuantTarget {
            xq: &mut scratch.x_quant,
            xs: &mut scratch.x_scale,
            cols,
        }),
        eps: rms_epsilon,
        n: hidden,
        round_x: false,
        round_norm: false,
    }
    .run(cuda)?;
    drop(section);
    drop(_p);
    run_lm_head(
        cuda,
        blas,
        mode,
        output,
        screen,
        scratch,
        head_ready,
        lm_head_multiplier,
        final_logit_softcap,
    )
}

fn mixer_wants_quant_input(mixer: &DeviceLatentLoopMixer, mode: Int8Decode, hidden: usize) -> bool {
    if mode != Int8Decode::Fast || !hidden.is_multiple_of(32) {
        return false;
    }
    match mixer {
        DeviceLatentLoopMixer::Gdp(gdp) => {
            quantised_width(&gdp.z_proj) == Some(hidden)
                || quantised_width(&gdp.v_proj) == Some(hidden)
                || quantised_width(&gdp.k_proj) == Some(hidden)
                || quantised_width(&gdp.q_proj) == Some(hidden)
        }
        DeviceLatentLoopMixer::FullAttn(attn) => {
            quantised_width(&attn.wq) == Some(hidden)
                || quantised_width(&attn.wk) == Some(hidden)
                || quantised_width(&attn.wv) == Some(hidden)
        }
        DeviceLatentLoopMixer::Mlp { up, .. } => quantised_width(up) == Some(hidden),
        DeviceLatentLoopMixer::HostMlp(_) => false,
    }
}

#[derive(Clone, Copy)]
enum PendingResidual {
    None,
    Ungated,
    Gated {
        layer_index: usize,
        cond_slot: usize,
    },
}

/// Runs a contiguous range of latent-loop layers, deferring each layer's
/// residual add (except the last) so the next layer fuses it into its
/// RMSNorm/FiLM/quant kernel.
#[allow(clippy::too_many_arguments)]
fn run_latent_loop_layer_range(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLatentLoopLayer],
    range: std::ops::Range<usize>,
    cond_slot: usize,
    kv_mode: Option<LoopKvMode>,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    hidden: usize,
    eps: f32,
    mode: Int8Decode,
    scratch: &mut Scratch,
    lls: &mut LatentLoopDeviceScratch,
    mut graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let end = range.end;
    let mut pending = PendingResidual::None;
    for layer_index in range {
        let defer_residual = layer_index + 1 < end;
        let (before, rest) = layers.split_at_mut(layer_index);
        let layer = &mut rest[0];
        let pending_gate = match pending {
            PendingResidual::None => None,
            PendingResidual::Ungated => Some(None),
            PendingResidual::Gated {
                layer_index: prev_idx,
                cond_slot: prev_slot,
            } => {
                let gate = before[prev_idx]
                    .cond
                    .as_ref()
                    .map(|c| &c.slots[prev_slot].gate);
                Some(gate)
            }
        };
        let visit_slot = match (&layer.mixer, kv_mode) {
            (DeviceLatentLoopMixer::FullAttn(_), Some(LoopKvMode::LastLoop)) => 0,
            (_, Some(_)) => cond_slot,
            (_, None) => 0,
        };
        run_latent_loop_layer_decode(
            cuda,
            blas,
            layer,
            layer_index,
            cond_slot,
            visit_slot,
            pos,
            dev_meta,
            hidden,
            eps,
            mode,
            pending_gate,
            defer_residual,
            scratch,
            lls,
            graphs.as_deref_mut(),
        )?;
        pending = if defer_residual {
            if layer.cond.is_some() {
                PendingResidual::Gated {
                    layer_index,
                    cond_slot,
                }
            } else {
                PendingResidual::Ungated
            }
        } else {
            PendingResidual::None
        };
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_latent_loop_layer_decode(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLatentLoopLayer,
    layer_index: usize,
    cond_slot: usize,
    visit_slot: usize,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    hidden: usize,
    eps: f32,
    mode: Int8Decode,
    pending_gate: Option<Option<&DeviceBuffer>>,
    defer_residual: bool,
    scratch: &mut Scratch,
    lls: &mut LatentLoopDeviceScratch,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let mixer_quant = mixer_wants_quant_input(&layer.mixer, mode, hidden);
    let mut y_ready: Option<usize> = None;

    if let Some(cond) = &layer.cond {
        let slot = &cond.slots[cond_slot];
        let has_adapter = cond.rank > 0
            && cond.down_proj.is_some()
            && cond.up_proj.is_some()
            && slot.adapter_gate.is_some();
        let norm_ready = if has_adapter {
            cond.down_proj
                .as_ref()
                .filter(|down| {
                    mode == Int8Decode::Fast
                        && hidden.is_multiple_of(32)
                        && quantised_width(down) == Some(hidden)
                })
                .map(|_| hidden)
        } else {
            mixer_quant.then_some(hidden)
        };
        let quant = norm_ready.map(|cols| QuantTarget {
            xq: &mut scratch.x_quant,
            xs: &mut scratch.x_scale,
            cols,
        });
        if let Some(gate) = pending_gate {
            let section = span!(
                cuda,
                Op::ResidualNorm,
                cost::norm(hidden, norm_ready),
                "res_rmsnorm_film [1x{hidden}]"
            );
            gated_residual_rmsnorm_film_quant(
                cuda,
                &mut lls.y,
                &mut scratch.x,
                Some((&lls.mixer_out, gate)),
                &layer.norm,
                Some((&slot.scale, &slot.shift)),
                None,
                quant,
                eps,
                1,
                hidden,
            )?;
            drop(section);
        } else {
            let section = span!(
                cuda,
                Op::RmsNorm,
                cost::norm(hidden, norm_ready),
                "rmsnorm_film [1x{hidden}]"
            );
            rmsnorm_film_quant(
                cuda,
                &mut lls.y,
                &scratch.x,
                &layer.norm,
                Some((&slot.scale, &slot.shift)),
                None,
                quant,
                eps,
                1,
                hidden,
            )?;
            drop(section);
        }

        if cond.rank > 0
            && let (Some(down), Some(up), Some(ag)) =
                (&cond.down_proj, &cond.up_proj, &slot.adapter_gate)
        {
            let _mg = span!(
                cuda,
                Op::MessageGate,
                Cost::traffic(0),
                "loop_adapter [rank={}]",
                cond.rank
            );
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                down,
                &mut lls.adapter_mid,
                &lls.y,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                norm_ready,
            )?;
            if mode == Int8Decode::Fast
                && cond.rank <= 256
                && cond.rank.is_multiple_of(32)
                && let Some((w_q, w_s, _)) = up.cached_int8()
            {
                let out_q = mixer_quant.then_some(hidden);
                adapter_up_add_quant_q8_dp4a(
                    cuda,
                    &mut lls.y,
                    &lls.adapter_mid,
                    ag,
                    w_q,
                    w_s,
                    out_q.map(|cols| QuantTarget {
                        xq: &mut scratch.x_quant,
                        xs: &mut scratch.x_scale,
                        cols,
                    }),
                    hidden,
                    cond.rank,
                )?;
                y_ready = out_q;
            } else {
                mul_broadcast(cuda, &mut lls.adapter_mid, ag, 1, cond.rank)?;
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    up,
                    &mut lls.adapter_out,
                    &lls.adapter_mid,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                )?;
                add_vectors_n(cuda, &mut lls.y, &lls.adapter_out, hidden)?;
            }
        } else {
            y_ready = norm_ready;
        }
    } else {
        let norm_ready = mixer_quant.then_some(hidden);
        if let Some(gate) = pending_gate {
            let section = span!(
                cuda,
                Op::ResidualNorm,
                cost::norm(hidden, norm_ready),
                "res_rmsnorm [1x{hidden}]"
            );
            gated_residual_rmsnorm_film_quant(
                cuda,
                &mut lls.y,
                &mut scratch.x,
                Some((&lls.mixer_out, gate)),
                &layer.norm,
                None,
                None,
                norm_ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
                eps,
                1,
                hidden,
            )?;
            drop(section);
        } else {
            let section = span!(
                cuda,
                Op::RmsNorm,
                cost::norm(hidden, norm_ready),
                "rmsnorm [1x{hidden}]"
            );
            ResidualRmsNorm {
                x: &mut scratch.x,
                branch: None,
                post_weight: None,
                scale: 1.0,
                norm_weight: &layer.norm,
                out: &mut lls.y,
                quant: norm_ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
                eps,
                n: hidden,
                round_x: false,
                round_norm: false,
            }
            .run(cuda)?;
            drop(section);
        }
        y_ready = norm_ready;
    }

    match &mut layer.mixer {
        DeviceLatentLoopMixer::Gdp(gdp) => {
            if cuda.profile_handle().is_none()
                && !mantle_engine::profile::enabled()
                && let Some(graphs) = graphs
            {
                // Every buffer `run_gdp_decode` touches is either static for
                // the model's lifetime (weights, `scratch`, `lls`) or named in
                // the key (per-visit recurrent state, `y`, `mixer_out`), so
                // the captured graph replays while the addresses stay put.
                let visit = &gdp.visits[visit_slot];
                let key = GdpGraphKey {
                    layer_index,
                    visit_slot,
                    state: visit.ssm_state.address(),
                    conv_state: visit.conv_state.address(),
                    y: lls.y.address(),
                    y_ready,
                    out: lls.mixer_out.address(),
                    mode,
                };
                graphs.run_gdp(cuda, key, |cuda| {
                    run_gdp_decode(
                        cuda, blas, gdp, visit_slot, eps, mode, y_ready, scratch, lls,
                    )
                })?;
            } else {
                run_gdp_decode(
                    cuda, blas, gdp, visit_slot, eps, mode, y_ready, scratch, lls,
                )?;
            }
        }
        DeviceLatentLoopMixer::FullAttn(attn) => {
            run_full_attn_decode(
                cuda, blas, attn, visit_slot, pos, dev_meta, mode, y_ready, scratch, lls,
            )?;
        }
        DeviceLatentLoopMixer::Mlp { up, down } => {
            let _up = span!(
                cuda,
                Op::GateUp,
                Cost::traffic(0),
                "mlp_up [{}x{hidden}]",
                up.rows
            );
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                up,
                &mut lls.mlp_up,
                &lls.y,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                y_ready,
            )?;
            drop(_up);
            let width = up.rows;
            let down_ready = (mode == Int8Decode::Fast
                && width.is_multiple_of(32)
                && quantised_width(down) == Some(width))
            .then_some(width);
            let _act = span!(
                cuda,
                if down_ready.is_some() {
                    Op::ActivationQuant
                } else {
                    Op::Activation
                },
                Cost::traffic(0),
                "relu2 [{width}]"
            );
            if let Some(cols) = down_ready {
                relu2_quant(
                    cuda,
                    None,
                    &lls.mlp_up,
                    width,
                    Some(QuantTarget {
                        xq: &mut scratch.x_quant,
                        xs: &mut scratch.x_scale,
                        cols,
                    }),
                )?;
            } else {
                relu2_in_place(cuda, &mut lls.mlp_up, width)?;
            }
            drop(_act);
            let _dn = span!(
                cuda,
                Op::Down,
                Cost::traffic(0),
                "mlp_down [{hidden}x{width}]"
            );
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                down,
                &mut lls.mixer_out,
                &lls.mlp_up,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                down_ready,
            )?;
        }
        DeviceLatentLoopMixer::HostMlp(host) => {
            host.run_single(cuda, &lls.y, &mut lls.mixer_out)?;
        }
    }

    if !defer_residual {
        let _res = span!(cuda, Op::Residual, Cost::traffic(0), "residual [{hidden}]");
        if let Some(cond) = &layer.cond {
            let gate = &cond.slots[cond_slot].gate;
            gated_residual(cuda, &mut scratch.x, &lls.mixer_out, gate, 1, hidden)?;
        } else {
            add_vectors_n(cuda, &mut scratch.x, &lls.mixer_out, hidden)?;
        }
    }
    Ok(())
}

fn concat_gdp_channels(
    cuda: &Cuda,
    gdp: &DeviceGdpLayer,
    mixed: &mut DeviceBuffer,
    v: &DeviceBuffer,
    k: &DeviceBuffer,
    q: &DeviceBuffer,
    n_rows: usize,
) -> Result<(), CudaError> {
    match gdp.channel_order {
        GdpChannelOrder::Vkq => concat_3_rows(
            cuda,
            mixed,
            v,
            k,
            q,
            n_rows,
            gdp.v_proj_dim,
            gdp.k_dim,
            gdp.q_dim,
        ),
        GdpChannelOrder::Qkv => concat_3_rows(
            cuda,
            mixed,
            q,
            k,
            v,
            n_rows,
            gdp.q_dim,
            gdp.k_dim,
            gdp.v_proj_dim,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_decode(
    cuda: &Cuda,
    blas: &Blas,
    gdp: &mut DeviceGdpLayer,
    visit_slot: usize,
    eps: f32,
    mode: Int8Decode,
    y_ready: Option<usize>,
    scratch: &mut Scratch,
    lls: &mut LatentLoopDeviceScratch,
) -> Result<(), DeviceError> {
    let proj_span = span!(cuda, Op::RecurrentProj, Cost::traffic(0), "gdp_in_proj");
    let mut ready = y_ready;
    // Group the four main projections (`z, v, k, q`) into one or two fused DP4A
    // launches by layout tag (e.g. `[z, v, k]` Nq4 + `q` Q8 on early layers, or
    // `[z, v]` Nq4 + `[k, q]` Q8 on looped layers) so a single quantized `y`
    // feeds all four without redundant quantize launches.
    if !try_dp4a_group(
        cuda,
        mode,
        &mut [
            (&gdp.z_proj, &mut lls.gdp_z),
            (&gdp.v_proj, &mut lls.gdp_v),
            (&gdp.k_proj, &mut lls.gdp_k),
            (&gdp.q_proj, &mut lls.gdp_q),
        ],
        &lls.y,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )? {
        let mut zvkq = [
            (&gdp.z_proj, &mut lls.gdp_z),
            (&gdp.v_proj, &mut lls.gdp_v),
            (&gdp.k_proj, &mut lls.gdp_k),
            (&gdp.q_proj, &mut lls.gdp_q),
        ];
        // Partition matching layout tags into contiguous runs so interleaved
        // layouts (e.g. [Nq4, Q8, Nq4, Q8]) still fuse into one DP4A launch
        // per tag.
        let mut i = 0usize;
        while i < zvkq.len() {
            let tag = zvkq[i].0.layout.tag();
            let mut j = i + 1;
            let mut scan = j;
            while scan < zvkq.len() {
                if zvkq[scan].0.layout.tag() == tag {
                    if scan != j {
                        zvkq.swap(j, scan);
                    }
                    j += 1;
                }
                scan += 1;
            }
            if j - i >= 2
                && try_dp4a_group(
                    cuda,
                    mode,
                    &mut zvkq[i..j],
                    &lls.y,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    ready,
                )?
            {
                if quantised_width(zvkq[i].0) == Some(zvkq[i].0.cols) {
                    ready = Some(zvkq[i].0.cols);
                }
            } else {
                for (weight, out) in &mut zvkq[i..j] {
                    matvec_selected_ready(
                        cuda,
                        blas,
                        mode,
                        weight,
                        out,
                        &lls.y,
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
            i = j;
        }
    }

    // Fuse `(a_proj, b_proj)` directly from f32 `lls.y` when both are BF16,
    // bypassing f32->bf16 staging and cuBLAS split-K overhead.
    if gdp.a_proj.layout == ResidentLayout::DenseBf16
        && gdp.b_proj.layout == ResidentLayout::DenseBf16
        && gdp.a_proj.cols == gdp.b_proj.cols
        && gdp.a_proj.stride == gdp.a_proj.cols
        && gdp.b_proj.stride == gdp.b_proj.cols
    {
        small_bf16_matvec2_f32(
            cuda,
            &gdp.a_proj.buffers.primary,
            &mut lls.gdp_a,
            gdp.a_proj.rows,
            &gdp.b_proj.buffers.primary,
            &mut lls.gdp_b,
            gdp.b_proj.rows,
            &lls.y,
            gdp.a_proj.cols,
        )?;
    } else if !try_dp4a_group(
        cuda,
        mode,
        &mut [(&gdp.a_proj, &mut lls.gdp_a), (&gdp.b_proj, &mut lls.gdp_b)],
        &lls.y,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )? {
        for (weight, out) in [(&gdp.a_proj, &mut lls.gdp_a), (&gdp.b_proj, &mut lls.gdp_b)] {
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                weight,
                out,
                &lls.y,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                ready,
            )?;
        }
    }
    drop(proj_span);

    let conv_span = span!(cuda, Op::Recurrent, Cost::traffic(0), "gdp_conv_state");
    concat_gdp_channels(
        cuda,
        gdp,
        &mut lls.gdp_mixed,
        &lls.gdp_v,
        &lls.gdp_k,
        &lls.gdp_q,
        1,
    )?;

    let visit = &mut gdp.visits[visit_slot];
    deltanet_conv_silu_batch(
        cuda,
        &lls.gdp_mixed,
        &gdp.conv_kernel,
        &mut visit.conv_state,
        &mut lls.gdp_conv,
        1,
        gdp.conv_dim,
        gdp.conv_klen,
    )?;

    let scale = (1.0f64 / (gdp.head_key_dim as f64).sqrt()) as f32;
    let qkv_order = gdp.channel_order == GdpChannelOrder::Qkv;
    gdp_recurrent(
        cuda,
        &mut visit.ssm_state,
        &lls.gdp_conv,
        &gdp.a_log,
        &lls.gdp_a,
        &lls.gdp_b,
        &gdp.dt_bias,
        &mut lls.gdp_out,
        scale,
        gdp.l2_eps,
        1,
        gdp.head_key_dim,
        gdp.head_value_dim,
        gdp.num_value_heads,
        gdp.num_key_heads,
        gdp.num_householder,
        qkv_order,
    )?;
    drop(conv_span);

    let norm_span = span!(cuda, Op::RmsNorm, Cost::traffic(0), "gdp_norm_gate");
    let group_size = gdp.v_dim / gdp.num_key_heads;
    let out_ready = (mode == Int8Decode::Fast
        && group_size.is_multiple_of(32)
        && quantised_width(&gdp.out_proj) == Some(gdp.v_dim))
    .then_some(gdp.v_dim);
    if let Some(cols) = out_ready {
        group_rmsnorm_gated(
            cuda,
            None,
            &lls.gdp_out,
            &lls.gdp_z,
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
            &mut lls.gdp_out,
            &lls.gdp_z,
            &gdp.norm,
            eps,
            group_size,
            gdp.num_key_heads,
            1,
            gdp.norm_before_gate,
        )?;
    }
    drop(norm_span);

    let _out = span!(cuda, Op::OProj, Cost::traffic(0), "gdp_out_proj");
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &gdp.out_proj,
        &mut lls.mixer_out,
        &lls.gdp_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        out_ready,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_full_attn_decode(
    cuda: &Cuda,
    blas: &Blas,
    attn: &mut DeviceLatentFullAttn,
    kv_slot: usize,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    mode: Int8Decode,
    y_ready: Option<usize>,
    scratch: &mut Scratch,
    lls: &mut LatentLoopDeviceScratch,
) -> Result<(), DeviceError> {
    let qkv_span = span!(cuda, Op::QkvProj, Cost::traffic(0), "attn_qkv");
    if !try_dp4a_group(
        cuda,
        mode,
        &mut [
            (&attn.wq, &mut scratch.q),
            (&attn.wk, &mut scratch.k),
            (&attn.wv, &mut scratch.v),
        ],
        &lls.y,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        y_ready,
    )? {
        let mut ready = y_ready;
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
                &lls.y,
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
    drop(qkv_span);

    if let Some(inv_freq) = &attn.rope_inv_freq {
        if let Some(meta) = dev_meta {
            apply_rope_rows_dev(
                cuda,
                &mut scratch.q,
                inv_freq,
                meta,
                2,
                attn.rope_scale,
                attn.head_dim,
                attn.rope_half,
                attn.head_count,
                1,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut scratch.k,
                inv_freq,
                meta,
                2,
                attn.rope_scale,
                attn.head_dim,
                attn.rope_half,
                attn.kv_heads,
                1,
            )?;
        } else {
            let pos_i32 = i32::try_from(pos)
                .map_err(|_| shape("rope_pos", format!("pos {pos} exceeds i32")))?;
            apply_rope_pair(
                cuda,
                &mut scratch.q,
                &mut scratch.k,
                inv_freq,
                pos_i32,
                attn.rope_scale,
                attn.head_dim,
                attn.rope_half,
                attn.head_count,
                attn.kv_heads,
            )?;
        }
    }

    let cache = &mut attn.kv_slots[kv_slot];
    let is_fp4 = matches!(cache.storage, DeviceKvStorage::Fp4 { .. });
    match &mut cache.storage {
        DeviceKvStorage::F16 { k, v } => {
            if let Some(meta) = dev_meta {
                store_kv_pairs_f16_dev(
                    cuda,
                    k,
                    v,
                    &scratch.k,
                    &scratch.v,
                    meta,
                    cache.cache_len,
                    attn.kv_stride,
                )?;
            } else {
                store_kv_pairs_f16(cuda, k, v, &scratch.k, &scratch.v, pos, attn.kv_stride)?;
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
                    &scratch.k,
                    &scratch.v,
                    meta,
                    cache.cache_len,
                    attn.kv_stride,
                    *blocks_per_row,
                )?;
            } else {
                store_kv_pairs_q8_row_broadcast(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    &scratch.k,
                    &scratch.v,
                    pos,
                    attn.kv_stride,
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
                    &scratch.k,
                    &scratch.v,
                    Some((&mut scratch.q, attn.head_count)),
                    meta,
                    cache.cache_len,
                    attn.kv_heads,
                    attn.head_dim,
                    attn.kv_stride,
                )?;
            } else {
                store_kv_pairs_fp4(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    &scratch.k,
                    &scratch.v,
                    Some((&mut scratch.q, attn.head_count)),
                    pos,
                    attn.kv_heads,
                    attn.head_dim,
                    attn.kv_stride,
                )?;
            }
        }
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported(
                "latent-looped decoder does not support SpeCache",
            ));
        }
    }

    let dev_step = dev_meta.map(|meta| {
        let warps = decode_head_warps(attn.head_count, attn.kv_heads, attn.head_dim);
        let chunks = decode_chunks(pos + 1, warps, cuda.sm_count());
        (meta, 0usize, chunks)
    });
    attend_kv_storage(
        cuda,
        &scratch.q,
        &mut scratch.attn_out,
        &mut scratch.attn_splits,
        &cache.storage,
        pos,
        0,
        dev_step,
        attn.kv_stride,
        attn.head_dim,
        attn.head_count,
        attn.kv_heads,
        cache.cache_len,
        false,
        attn.scale,
        0.0,
    )?;
    if is_fp4 {
        hadamard_heads(
            cuda,
            &mut scratch.attn_out,
            attn.head_count,
            attn.head_dim,
            false,
        )?;
    }

    let _out = span!(cuda, Op::OProj, Cost::traffic(0), "attn_o_proj");
    matvec_selected(
        cuda,
        blas,
        mode,
        &attn.wo,
        &mut lls.mixer_out,
        &scratch.attn_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Batched prefill (per_loop mode) and DeviceModel entry points
// ---------------------------------------------------------------------------

struct LatentLoopBatch {
    cap: usize,
    tiled: bool,
    x: DeviceBuffer,
    input_h: DeviceBuffer,
    state: DeviceBuffer,
    loop_input: DeviceBuffer,
    y: DeviceBuffer,
    mixer_out: DeviceBuffer,
    adapter_mid: DeviceBuffer,
    adapter_out: DeviceBuffer,
    state_proj_out: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn_out: DeviceBuffer,
    gdp_q: DeviceBuffer,
    gdp_k: DeviceBuffer,
    gdp_v: DeviceBuffer,
    gdp_mixed: DeviceBuffer,
    gdp_conv: DeviceBuffer,
    gdp_z: DeviceBuffer,
    gdp_a: DeviceBuffer,
    gdp_b: DeviceBuffer,
    gdp_out: DeviceBuffer,
    mlp_up: DeviceBuffer,
    gemm: GemmScratch,
}

impl LatentLoopBatch {
    fn new(
        cuda: &Cuda,
        model: &DeviceModel,
        ll: &DeviceLatentLoop,
        cap: usize,
    ) -> Result<Self, CudaError> {
        if model.inject_batch_alloc_failure {
            cuda.alloc_u8(usize::MAX / 2)?;
        }
        let hidden = ll.hidden;
        let adapter_rank = ll.cfg.adapter_rank.max(1);
        let mut max_q = 1usize;
        let mut max_kv = 1usize;
        let mut max_gdp_q = 1usize;
        let mut max_gdp_k = 1usize;
        let mut max_gdp_v_proj = 1usize;
        let mut max_gdp_conv = 1usize;
        let mut max_gdp_v = 1usize;
        let mut max_gdp_v_heads = 1usize;
        let mut max_gdp_b = 1usize;
        let mut max_mlp = 1usize;
        for layer in &ll.layers {
            match &layer.mixer {
                DeviceLatentLoopMixer::FullAttn(attn) => {
                    max_q = max_q.max(attn.q_dim);
                    max_kv = max_kv.max(attn.kv_stride);
                }
                DeviceLatentLoopMixer::Gdp(gdp) => {
                    max_gdp_q = max_gdp_q.max(gdp.q_dim);
                    max_gdp_k = max_gdp_k.max(gdp.k_dim);
                    max_gdp_v_proj = max_gdp_v_proj.max(gdp.v_proj_dim);
                    max_gdp_conv = max_gdp_conv.max(gdp.conv_dim);
                    max_gdp_v = max_gdp_v.max(gdp.v_dim);
                    max_gdp_v_heads = max_gdp_v_heads.max(gdp.num_value_heads);
                    max_gdp_b = max_gdp_b.max(gdp.b_dim);
                }
                DeviceLatentLoopMixer::Mlp { up, .. } => {
                    max_mlp = max_mlp.max(up.rows);
                }
                DeviceLatentLoopMixer::HostMlp(_) => {}
            }
        }
        let widest = hidden
            .max(max_q)
            .max(max_gdp_v)
            .max(max_mlp)
            .max(adapter_rank);
        let blocks = widest.div_ceil(32);
        let mut bf16_lens = vec![
            cap * hidden,
            cap * max_q,
            cap * max_gdp_v,
            cap * max_mlp,
            cap * adapter_rank,
        ];
        bf16_lens.sort_unstable();
        bf16_lens.dedup();
        let bf16 = bf16_lens
            .into_iter()
            .map(|len| cuda.alloc_bf16(len))
            .collect::<Result<Vec<_>, _>>()?;
        let gemm = GemmScratch {
            bf16,
            xq: cuda.alloc_i8(cap * blocks * 32)?,
            xsc: cuda.alloc_f32(cap * blocks)?,
            xq2: cuda.alloc_i8(cap * blocks * 32)?,
            xsc2: cuda.alloc_f32(cap * blocks)?,
            reuse: QuantReuse::default(),
        };
        let batch = Self {
            cap,
            tiled: !model.untiled_prefill_attention,
            x: cuda.alloc_f32(cap * hidden)?,
            input_h: cuda.alloc_f32(cap * hidden)?,
            state: cuda.alloc_f32(cap * hidden)?,
            loop_input: cuda.alloc_f32(cap * hidden)?,
            y: cuda.alloc_f32(cap * hidden)?,
            mixer_out: cuda.alloc_f32(cap * hidden)?,
            adapter_mid: cuda.alloc_f32(cap * adapter_rank)?,
            adapter_out: cuda.alloc_f32(cap * hidden)?,
            state_proj_out: cuda.alloc_f32(cap * hidden)?,
            q: cuda.alloc_f32(cap * max_q)?,
            k: cuda.alloc_f32(cap * max_kv)?,
            v: cuda.alloc_f32(cap * max_kv)?,
            attn_out: cuda.alloc_f32(cap * max_q)?,
            gdp_q: cuda.alloc_f32(cap * max_gdp_q)?,
            gdp_k: cuda.alloc_f32(cap * max_gdp_k)?,
            gdp_v: cuda.alloc_f32(cap * max_gdp_v_proj)?,
            gdp_mixed: cuda.alloc_f32(cap * max_gdp_conv)?,
            gdp_conv: cuda.alloc_f32(cap * max_gdp_conv)?,
            gdp_z: cuda.alloc_f32(cap * max_gdp_v)?,
            gdp_a: cuda.alloc_f32(cap * max_gdp_v_heads)?,
            gdp_b: cuda.alloc_f32(cap * max_gdp_b)?,
            gdp_out: cuda.alloc_f32(cap * max_gdp_v)?,
            mlp_up: cuda.alloc_f32(cap * max_mlp)?,
            gemm,
        };
        ensure_prefill_headroom(cuda)?;
        Ok(batch)
    }
}

impl DeviceModel {
    pub(super) fn run_latent_loop_core(
        &mut self,
        head_output: HeadOutput,
    ) -> Result<bool, DeviceError> {
        let output_norm = self
            .head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "latent_loop requires a single output norm"))?;
        let ll = self
            .latent_loop
            .as_deref_mut()
            .ok_or_else(|| unsupported("missing latent-loop device state"))?;
        let screen = match head_output {
            HeadOutput::FullLogits | HeadOutput::None => None,
            HeadOutput::Argmax => self.lm_head_screen.as_ref().map(|s| (s, false)),
            HeadOutput::ScreenedTopK => self.lm_head_screen.as_ref().map(|s| (s, true)),
        };
        let screened = run_latent_loop_core_layers_inner(
            &self.cuda,
            &self.blas,
            &mut self.scratch,
            &self.output,
            screen,
            output_norm,
            ll,
            self.rms_epsilon,
            self.lm_head_multiplier,
            self.final_logit_softcap,
            self.int8_decode,
            self.pos,
            None,
            Some(&mut self.graphs),
        )?;
        self.pos += 1;
        Ok(screened)
    }

    pub(super) fn prefill_latent_loop(&mut self, tokens: &[u32]) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        let Some(ll_ref) = self.latent_loop.as_deref() else {
            return Err(unsupported("missing latent-loop device state"));
        };
        if n < 2 {
            return self.prefill_latent_loop_serial(
                tokens,
                "fewer than two tokens: batched prefill needs at least two rows".into(),
            );
        }
        if ll_ref.passes > 1 && ll_ref.cfg.kv_mode == LoopKvMode::LastLoop {
            return self.prefill_latent_loop_serial(
                tokens,
                "last_loop recurrent KV mode uses token-by-token prefill for exact parity".into(),
            );
        }
        let max_cap = match self.prefill_batch_rows_cap {
            0 => n.min(LATENT_LOOP_PREFILL_CHUNK),
            limit => n.min(limit),
        };
        let mut cap = max_cap.max(2);
        let mut batch = loop {
            match LatentLoopBatch::new(&self.cuda, self, ll_ref, cap) {
                Ok(b) => break b,
                Err(_) if cap > 2 => cap = (cap / 2).max(2),
                Err(error) => {
                    return self.prefill_latent_loop_serial(
                        tokens,
                        format!("latent_loop batch scratch for {n} rows did not allocate: {error}"),
                    );
                }
            }
        };
        let chunk_rows = batch.cap;
        let total_chunks = n.div_ceil(chunk_rows);
        let mut logits = Vec::new();
        for (chunk_idx, chunk) in tokens.chunks(chunk_rows).enumerate() {
            let is_last = chunk_idx + 1 == total_chunks;
            logits = self.prefill_latent_loop_chunk(chunk, &mut batch, is_last)?;
        }
        self.prefill_stats = PrefillStats {
            batched: true,
            prompt_tokens: n,
            chunks: total_chunks,
            chunk_rows,
            fallback_reason: None,
        };
        Ok(logits)
    }

    fn prefill_latent_loop_serial(
        &mut self,
        tokens: &[u32],
        reason: String,
    ) -> Result<Vec<f32>, DeviceError> {
        let mut logits = Vec::new();
        for &tok in tokens {
            logits = self.forward_token(tok)?;
        }
        self.prefill_stats = PrefillStats {
            batched: false,
            prompt_tokens: tokens.len(),
            chunks: 0,
            chunk_rows: 0,
            fallback_reason: Some(reason),
        };
        Ok(logits)
    }

    fn prefill_latent_loop_chunk(
        &mut self,
        tokens: &[u32],
        batch: &mut LatentLoopBatch,
        compute_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let start_pos = self.pos;
        let eps = self.rms_epsilon;
        self.upload_latent_loop_tokens(tokens, &mut batch.x)?;
        self.run_latent_loop_layers_batch(batch, LatentLoopBatchTarget::Prefill { start_pos }, n)?;
        self.pos += n;
        if !compute_logits {
            return Ok(Vec::new());
        }

        let output_norm = self
            .head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "latent_loop requires a single output norm"))?;
        copy_d2d(
            &self.cuda,
            &self.scratch.x,
            0,
            &batch.x,
            (n - 1) * hidden,
            hidden,
        )?;
        rmsnorm(
            &self.cuda,
            &mut self.scratch.norm,
            &self.scratch.x,
            output_norm,
            eps,
        )?;
        let _ = run_lm_head(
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
        self.scratch
            .logits
            .download(&self.cuda, &mut self.scratch.host_logits)?;
        Ok(self.scratch.host_logits[..self.vocab_size()].to_vec())
    }

    pub(super) fn step_batch_latent_loop(
        &mut self,
        seqs: &mut [&mut DeviceSequenceState],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let vocab = self.output.rows;
        let keep_vocab = self.output_vocab_len();
        let eps = self.rms_epsilon;

        let mut decode_cache = {
            let need_alloc = self
                .latent_loop
                .as_deref()
                .and_then(|ll| ll.decode_batch.as_deref())
                .is_none_or(|cache| cache.cap < n);
            if need_alloc {
                let cap = n.next_power_of_two().max(4);
                let ll_ref = self
                    .latent_loop
                    .as_deref()
                    .ok_or_else(|| unsupported("missing latent-loop device state"))?;
                let batch = LatentLoopBatch::new(&self.cuda, self, ll_ref, cap)?;
                let logits = self.cuda.alloc_f32(cap * vocab)?;
                Box::new(LatentLoopDecodeCache { cap, batch, logits })
            } else {
                self.latent_loop
                    .as_deref_mut()
                    .and_then(|ll| ll.decode_batch.take())
                    .expect("latent-loop decode batch cache")
            }
        };

        let _stage = StageGuard::new(&self.cuda, Stage::Decode, n);
        let run_res = (|| -> Result<Vec<Vec<f32>>, DeviceError> {
            self.upload_latent_loop_tokens(tokens, &mut decode_cache.batch.x)?;
            self.run_latent_loop_layers_batch(
                &mut decode_cache.batch,
                LatentLoopBatchTarget::Decode { seqs },
                n,
            )?;
            let output_norm = self
                .head_input
                .norm()
                .ok_or_else(|| shape("output_norm", "latent_loop requires a single output norm"))?;
            rmsnorm_rows(
                &self.cuda,
                &mut decode_cache.batch.y,
                &decode_cache.batch.x,
                output_norm,
                eps,
                hidden,
                n,
            )?;
            let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);
            gemm.project(
                Op::LmHead,
                &mut decode_cache.batch.gemm,
                &self.output,
                &decode_cache.batch.y,
                &mut decode_cache.logits,
                n,
            )?;
            let total_elems = n * vocab;
            let lm_scale = branch_scale(self.lm_head_multiplier);
            if lm_scale != 1.0 {
                scale_f32_in_place_n(&self.cuda, &mut decode_cache.logits, lm_scale, total_elems)?;
            }
            if self.final_logit_softcap > 0.0 {
                logit_softcap_n(
                    &self.cuda,
                    &mut decode_cache.logits,
                    self.final_logit_softcap,
                    total_elems,
                )?;
            }
            let mut flat = vec![0.0f32; (n - 1) * vocab + keep_vocab];
            decode_cache
                .logits
                .download_f32_prefix(&self.cuda, &mut flat)?;
            let mut rows = Vec::with_capacity(n);
            for r in 0..n {
                let base = r * vocab;
                rows.push(flat[base..base + keep_vocab].to_vec());
            }
            Ok(rows)
        })();
        if let Some(ll) = self.latent_loop.as_deref_mut() {
            ll.decode_batch = Some(decode_cache);
        }
        if run_res.is_err() {
            let _ = self.cuda.synchronize();
        }
        let logits = run_res?;
        for seq in seqs.iter_mut() {
            seq.pos += 1;
        }
        Ok(logits)
    }

    fn upload_latent_loop_tokens(
        &mut self,
        tokens: &[u32],
        dst: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let mut host_rows = vec![0.0f32; n * hidden];
        let mut row_tmp = std::mem::take(&mut self.host_token_row);
        let embed_mul = if self.embedding_multiplier == 0.0 {
            1.0
        } else {
            self.embedding_multiplier
        };
        let total_scale = embed_mul * self.mu_p_scale;
        let embed_res = (|| -> Result<(), DeviceError> {
            for (r, &tok) in tokens.iter().enumerate() {
                host_embedding_row(&self.embedding, tok, &mut row_tmp)?;
                let row = &mut host_rows[r * hidden..(r + 1) * hidden];
                row.copy_from_slice(&row_tmp[..hidden]);
                if total_scale != 1.0 {
                    for v in row.iter_mut() {
                        *v *= total_scale;
                    }
                }
            }
            Ok(())
        })();
        self.host_token_row = row_tmp;
        embed_res?;
        dst.upload_f32_at(&self.cuda, 0, &host_rows)?;
        Ok(())
    }

    fn run_latent_loop_layers_batch(
        &mut self,
        batch: &mut LatentLoopBatch,
        mut target: LatentLoopBatchTarget<'_, '_>,
        n: usize,
    ) -> Result<(), DeviceError> {
        let hidden = self.dims.hidden;
        let eps = self.rms_epsilon;
        let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);
        let ll = self
            .latent_loop
            .as_deref_mut()
            .ok_or_else(|| unsupported("missing latent-loop device state"))?;
        let n_in = ll.cfg.n_input_layers;
        let rec_end = n_in + ll.cfg.n_recurrent_layers;
        let passes = ll.passes;
        let kv_mode = ll.cfg.kv_mode;

        for (layer_idx, layer) in ll.layers[..n_in].iter_mut().enumerate() {
            run_latent_loop_layer_batch(
                &gemm,
                layer,
                layer_idx,
                0,
                0,
                kv_mode,
                target.reborrow(),
                &mut self.scratch.attn_splits,
                n,
                hidden,
                eps,
                batch,
            )?;
        }
        copy_d2d(&self.cuda, &batch.input_h, 0, &batch.x, 0, n * hidden)?;
        copy_d2d(&self.cuda, &batch.state, 0, &batch.x, 0, n * hidden)?;

        for t in 0..passes {
            add2(
                &self.cuda,
                &mut batch.loop_input,
                &batch.state,
                &batch.input_h,
                n * hidden,
            )?;
            if t == 0 {
                copy_d2d(&self.cuda, &batch.x, 0, &batch.loop_input, 0, n * hidden)?;
            } else {
                let seam = &ll.seams[t];
                let film = match (&seam.entry_scale, &seam.entry_shift) {
                    (Some(sc), Some(sh)) => Some((sc, sh)),
                    _ => None,
                };
                let mix = seam.input_mix.as_ref().map(|m| (m, &batch.input_h));
                rmsnorm_film(
                    &self.cuda,
                    &mut batch.x,
                    &batch.loop_input,
                    &ll.seam_entry_norm,
                    film,
                    mix,
                    eps,
                    n,
                    hidden,
                )?;
            }

            for (offset, layer) in ll.layers[n_in..rec_end].iter_mut().enumerate() {
                let layer_idx = n_in + offset;
                run_latent_loop_layer_batch(
                    &gemm,
                    layer,
                    layer_idx,
                    t,
                    t,
                    kv_mode,
                    target.reborrow(),
                    &mut self.scratch.attn_splits,
                    n,
                    hidden,
                    eps,
                    batch,
                )?;
            }

            gemm.project(
                Op::MessageGate,
                &mut batch.gemm,
                &ll.state_proj,
                &batch.loop_input,
                &mut batch.state_proj_out,
                n,
            )?;
            loop_state_update_exit(
                &self.cuda,
                &mut batch.state,
                &batch.x,
                &batch.state_proj_out,
                &ll.state_proj_bias,
                &ll.base_alpha_sp,
                &ll.seams[t].exit_gate,
                n,
                hidden,
            )?;
        }

        copy_d2d(&self.cuda, &batch.x, 0, &batch.state, 0, n * hidden)?;
        for (offset, layer) in ll.layers[rec_end..].iter_mut().enumerate() {
            let layer_idx = rec_end + offset;
            run_latent_loop_layer_batch(
                &gemm,
                layer,
                layer_idx,
                0,
                0,
                kv_mode,
                target.reborrow(),
                &mut self.scratch.attn_splits,
                n,
                hidden,
                eps,
                batch,
            )?;
        }
        Ok(())
    }
}

enum LatentLoopBatchTarget<'a, 'b> {
    Prefill {
        start_pos: usize,
    },
    Decode {
        seqs: &'a mut [&'b mut DeviceSequenceState],
    },
}

impl<'b> LatentLoopBatchTarget<'_, 'b> {
    fn reborrow(&mut self) -> LatentLoopBatchTarget<'_, 'b> {
        match self {
            Self::Prefill { start_pos } => LatentLoopBatchTarget::Prefill {
                start_pos: *start_pos,
            },
            Self::Decode { seqs } => LatentLoopBatchTarget::Decode { seqs },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_latent_loop_layer_batch(
    gemm: &Gemm<'_>,
    layer: &mut DeviceLatentLoopLayer,
    layer_idx: usize,
    cond_slot: usize,
    visit_slot: usize,
    kv_mode: LoopKvMode,
    mut target: LatentLoopBatchTarget<'_, '_>,
    attn_splits: &mut AttentionSplits,
    n: usize,
    hidden: usize,
    eps: f32,
    batch: &mut LatentLoopBatch,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let can_fuse_hidden = |w: &Resident| {
        hidden == w.cols
            && hidden.is_multiple_of(32)
            && !weight_wants_rht64(w)
            && gemm.can_reuse_single_term(w, &batch.gemm, n)
            && batch.gemm.xq.len() >= n * hidden
            && batch.gemm.xsc.len() >= n * (hidden / 32)
    };
    let first_proj: Option<&Resident> = match &layer.mixer {
        DeviceLatentLoopMixer::Gdp(gdp) => Some(&gdp.z_proj),
        DeviceLatentLoopMixer::FullAttn(attn) => Some(&attn.wq),
        DeviceLatentLoopMixer::Mlp { up, .. } => Some(up),
        DeviceLatentLoopMixer::HostMlp(_) => None,
    };
    if let Some(cond) = &layer.cond {
        let slot = &cond.slots[cond_slot];
        let adapter = if cond.rank > 0 {
            match (&cond.down_proj, &cond.up_proj, &slot.adapter_gate) {
                (Some(down), Some(up), Some(ag)) => Some((down, up, ag)),
                _ => None,
            }
        } else {
            None
        };
        let consumer = adapter.map(|(down, _, _)| down).or(first_proj);
        if consumer.is_some_and(can_fuse_hidden) {
            rmsnorm_film_quant(
                cuda,
                &mut batch.y,
                &batch.x,
                &layer.norm,
                Some((&slot.scale, &slot.shift)),
                None,
                Some(QuantTarget {
                    xq: &mut batch.gemm.xq,
                    xs: &mut batch.gemm.xsc,
                    cols: hidden,
                }),
                eps,
                n,
                hidden,
            )?;
            gemm.arm_prequantised(&mut batch.gemm, &batch.y, n, hidden, false);
        } else {
            rmsnorm_film(
                cuda,
                &mut batch.y,
                &batch.x,
                &layer.norm,
                Some((&slot.scale, &slot.shift)),
                None,
                eps,
                n,
                hidden,
            )?;
        }
        if let Some((down, up, ag)) = adapter {
            gemm.project(
                Op::MessageGate,
                &mut batch.gemm,
                down,
                &batch.y,
                &mut batch.adapter_mid,
                n,
            )?;
            mul_broadcast(cuda, &mut batch.adapter_mid, ag, n, cond.rank)?;
            gemm.project(
                Op::MessageGate,
                &mut batch.gemm,
                up,
                &batch.adapter_mid,
                &mut batch.adapter_out,
                n,
            )?;
            add_vectors_n(cuda, &mut batch.y, &batch.adapter_out, n * hidden)?;
        }
    } else if first_proj.is_some_and(can_fuse_hidden) {
        rmsnorm_film_quant(
            cuda,
            &mut batch.y,
            &batch.x,
            &layer.norm,
            None,
            None,
            Some(QuantTarget {
                xq: &mut batch.gemm.xq,
                xs: &mut batch.gemm.xsc,
                cols: hidden,
            }),
            eps,
            n,
            hidden,
        )?;
        gemm.arm_prequantised(&mut batch.gemm, &batch.y, n, hidden, false);
    } else {
        rmsnorm_rows(cuda, &mut batch.y, &batch.x, &layer.norm, eps, hidden, n)?;
    }

    match &mut layer.mixer {
        DeviceLatentLoopMixer::Gdp(gdp) => {
            gemm.project(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.z_proj,
                &batch.y,
                &mut batch.gdp_z,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.v_proj,
                &batch.y,
                &mut batch.gdp_v,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.k_proj,
                &batch.y,
                &mut batch.gdp_k,
                n,
            )?;
            gemm.project_again(
                Op::RecurrentProj,
                &mut batch.gemm,
                &gdp.q_proj,
                &batch.y,
                &mut batch.gdp_q,
                n,
            )?;
            let ab_rows = gdp.a_proj.rows + gdp.b_proj.rows;
            let fused_ab_wins = n >= SMALL_AB_MATMUL_MIN_ROWS
                && (n <= SMALL_AB_MATMUL_MAX_ROWS
                    || (n <= SMALL_AB_MATMUL_NARROW_MAX_ROWS
                        && ab_rows <= SMALL_AB_MATMUL_NARROW_ROWS));
            if fused_ab_wins
                && gdp.a_proj.layout == ResidentLayout::DenseBf16
                && gdp.b_proj.layout == ResidentLayout::DenseBf16
                && gdp.a_proj.cols == gdp.b_proj.cols
                && gdp.a_proj.stride == gdp.a_proj.cols
                && gdp.b_proj.stride == gdp.b_proj.cols
            {
                let _r = span!(
                    cuda,
                    Op::RecurrentProj,
                    Cost::traffic(0),
                    "gdp.ab_proj [{n}x{}->{}+{}]",
                    gdp.a_proj.cols,
                    gdp.a_proj.rows,
                    gdp.b_proj.rows
                );
                small_bf16_matmul2_f32(
                    cuda,
                    &gdp.a_proj.buffers.primary,
                    &mut batch.gdp_a,
                    gdp.a_proj.rows,
                    &gdp.b_proj.buffers.primary,
                    &mut batch.gdp_b,
                    gdp.b_proj.rows,
                    &batch.y,
                    n,
                    gdp.a_proj.cols,
                )?;
            } else {
                gemm.project_again(
                    Op::RecurrentProj,
                    &mut batch.gemm,
                    &gdp.a_proj,
                    &batch.y,
                    &mut batch.gdp_a,
                    n,
                )?;
                gemm.project_again(
                    Op::RecurrentProj,
                    &mut batch.gemm,
                    &gdp.b_proj,
                    &batch.y,
                    &mut batch.gdp_b,
                    n,
                )?;
            }

            concat_gdp_channels(
                cuda,
                gdp,
                &mut batch.gdp_mixed,
                &batch.gdp_v,
                &batch.gdp_k,
                &batch.gdp_q,
                n,
            )?;

            let scale = (1.0f64 / (gdp.head_key_dim as f64).sqrt()) as f32;
            let qkv_order = gdp.channel_order == GdpChannelOrder::Qkv;
            match &mut target {
                LatentLoopBatchTarget::Prefill { .. } => {
                    let visit = &mut gdp.visits[visit_slot];
                    deltanet_conv_silu_batch(
                        cuda,
                        &batch.gdp_mixed,
                        &gdp.conv_kernel,
                        &mut visit.conv_state,
                        &mut batch.gdp_conv,
                        n,
                        gdp.conv_dim,
                        gdp.conv_klen,
                    )?;
                    gdp_recurrent(
                        cuda,
                        &mut visit.ssm_state,
                        &batch.gdp_conv,
                        &gdp.a_log,
                        &batch.gdp_a,
                        &batch.gdp_b,
                        &gdp.dt_bias,
                        &mut batch.gdp_out,
                        scale,
                        gdp.l2_eps,
                        n,
                        gdp.head_key_dim,
                        gdp.head_value_dim,
                        gdp.num_value_heads,
                        gdp.num_key_heads,
                        gdp.num_householder,
                        qkv_order,
                    )?;
                }
                LatentLoopBatchTarget::Decode { seqs } => {
                    for (row, seq) in seqs.iter_mut().enumerate() {
                        let seq_ll = seq
                            .latent_loop
                            .as_mut()
                            .ok_or_else(|| shape("step_batch", "missing latent-loop state"))?;
                        let DeviceLatentLoopLayerState::Gdp(visits) = &mut seq_ll.layers[layer_idx]
                        else {
                            return Err(shape("step_batch", "expected latent-loop GDP state"));
                        };
                        let visit = &mut visits[visit_slot];
                        let mixed_row = batch.gdp_mixed.view(row * gdp.conv_dim, gdp.conv_dim)?;
                        let mut conv_row = batch.gdp_conv.view(row * gdp.conv_dim, gdp.conv_dim)?;
                        let a_row = batch
                            .gdp_a
                            .view(row * gdp.num_value_heads, gdp.num_value_heads)?;
                        let b_row = batch.gdp_b.view(row * gdp.b_dim, gdp.b_dim)?;
                        let mut out_row = batch.gdp_out.view(row * gdp.v_dim, gdp.v_dim)?;
                        deltanet_conv_silu_batch(
                            cuda,
                            &mixed_row,
                            &gdp.conv_kernel,
                            &mut visit.conv_state,
                            &mut conv_row,
                            1,
                            gdp.conv_dim,
                            gdp.conv_klen,
                        )?;
                        gdp_recurrent(
                            cuda,
                            &mut visit.ssm_state,
                            &conv_row,
                            &gdp.a_log,
                            &a_row,
                            &b_row,
                            &gdp.dt_bias,
                            &mut out_row,
                            scale,
                            gdp.l2_eps,
                            1,
                            gdp.head_key_dim,
                            gdp.head_value_dim,
                            gdp.num_value_heads,
                            gdp.num_key_heads,
                            gdp.num_householder,
                            qkv_order,
                        )?;
                    }
                }
            }

            let group_size = gdp.v_dim / gdp.num_key_heads;
            let fuse_out_quant = gdp.v_dim == gdp.out_proj.cols
                && gdp.v_dim.is_multiple_of(32)
                && group_size.is_multiple_of(32)
                && !weight_wants_rht64(&gdp.out_proj)
                && gemm.can_reuse_single_term(&gdp.out_proj, &batch.gemm, n)
                && batch.gemm.xq.len() >= n * gdp.v_dim
                && batch.gemm.xsc.len() >= n * (gdp.v_dim / 32);
            if fuse_out_quant {
                group_rmsnorm_gated(
                    cuda,
                    None,
                    &batch.gdp_out,
                    &batch.gdp_z,
                    &gdp.norm,
                    eps,
                    group_size,
                    gdp.num_key_heads,
                    n,
                    gdp.norm_before_gate,
                    Some(QuantTarget {
                        xq: &mut batch.gemm.xq,
                        xs: &mut batch.gemm.xsc,
                        cols: gdp.v_dim,
                    }),
                )?;
                gemm.arm_prequantised(&mut batch.gemm, &batch.gdp_out, n, gdp.v_dim, false);
            } else {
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
        DeviceLatentLoopMixer::FullAttn(attn) => {
            gemm.project(
                Op::QkvProj,
                &mut batch.gemm,
                &attn.wq,
                &batch.y,
                &mut batch.q,
                n,
            )?;
            gemm.project_again(
                Op::QkvProj,
                &mut batch.gemm,
                &attn.wk,
                &batch.y,
                &mut batch.k,
                n,
            )?;
            gemm.project_again(
                Op::QkvProj,
                &mut batch.gemm,
                &attn.wv,
                &batch.y,
                &mut batch.v,
                n,
            )?;

            match &mut target {
                LatentLoopBatchTarget::Decode { seqs } => {
                    let kv_slot = match kv_mode {
                        LoopKvMode::LastLoop => 0,
                        LoopKvMode::PerLoop => visit_slot,
                    };
                    for (row, seq) in seqs.iter_mut().enumerate() {
                        let pos = seq.pos;
                        let mut q_row = batch.q.view(row * attn.q_dim, attn.q_dim)?;
                        let mut k_row = batch.k.view(row * attn.kv_stride, attn.kv_stride)?;
                        let v_row = batch.v.view(row * attn.kv_stride, attn.kv_stride)?;
                        let mut out_row = batch.attn_out.view(row * attn.q_dim, attn.q_dim)?;
                        if let Some(inv_freq) = &attn.rope_inv_freq {
                            let pos_i32 = i32::try_from(pos)
                                .map_err(|_| shape("rope_pos", format!("pos {pos} exceeds i32")))?;
                            apply_rope_pair(
                                cuda,
                                &mut q_row,
                                &mut k_row,
                                inv_freq,
                                pos_i32,
                                attn.rope_scale,
                                attn.head_dim,
                                attn.rope_half,
                                attn.head_count,
                                attn.kv_heads,
                            )?;
                        }
                        let seq_ll = seq
                            .latent_loop
                            .as_mut()
                            .ok_or_else(|| shape("step_batch", "missing latent-loop state"))?;
                        let DeviceLatentLoopLayerState::FullAttn(slots) =
                            &mut seq_ll.layers[layer_idx]
                        else {
                            return Err(shape("step_batch", "expected latent-loop FullAttn state"));
                        };
                        let cache = &mut slots[kv_slot];
                        let is_fp4 = matches!(cache.storage, DeviceKvStorage::Fp4 { .. });
                        match &mut cache.storage {
                            DeviceKvStorage::F16 { k, v } => {
                                store_kv_pairs_f16(
                                    cuda,
                                    k,
                                    v,
                                    &k_row,
                                    &v_row,
                                    pos,
                                    attn.kv_stride,
                                )?;
                            }
                            DeviceKvStorage::Q8 {
                                k,
                                k_scales,
                                v,
                                v_scales,
                                blocks_per_row,
                            } => {
                                store_kv_pairs_q8_row_broadcast(
                                    cuda,
                                    k,
                                    k_scales,
                                    v,
                                    v_scales,
                                    &k_row,
                                    &v_row,
                                    pos,
                                    attn.kv_stride,
                                    *blocks_per_row,
                                )?;
                            }
                            DeviceKvStorage::Fp4 {
                                k,
                                k_scales,
                                v,
                                v_scales,
                                ..
                            } => {
                                store_kv_pairs_fp4(
                                    cuda,
                                    k,
                                    k_scales,
                                    v,
                                    v_scales,
                                    &k_row,
                                    &v_row,
                                    Some((&mut q_row, attn.head_count)),
                                    pos,
                                    attn.kv_heads,
                                    attn.head_dim,
                                    attn.kv_stride,
                                )?;
                            }
                            DeviceKvStorage::Specache(_) => {
                                return Err(unsupported(
                                    "latent-looped decoder does not support SpeCache",
                                ));
                            }
                        }
                        attend_kv_storage(
                            cuda,
                            &q_row,
                            &mut out_row,
                            attn_splits,
                            &cache.storage,
                            pos,
                            0,
                            None,
                            attn.kv_stride,
                            attn.head_dim,
                            attn.head_count,
                            attn.kv_heads,
                            cache.cache_len,
                            false,
                            attn.scale,
                            0.0,
                        )?;
                        if is_fp4 {
                            hadamard_heads(
                                cuda,
                                &mut out_row,
                                attn.head_count,
                                attn.head_dim,
                                false,
                            )?;
                        }
                    }
                }
                LatentLoopBatchTarget::Prefill { start_pos } => {
                    let start_pos = *start_pos;
                    if let Some(inv_freq) = &attn.rope_inv_freq {
                        let start_i32 = i32::try_from(start_pos).map_err(|_| {
                            shape("rope_pos", format!("start_pos {start_pos} exceeds i32"))
                        })?;
                        apply_rope_rows(
                            cuda,
                            &mut batch.q,
                            inv_freq,
                            start_i32,
                            attn.rope_scale,
                            attn.head_dim,
                            attn.rope_half,
                            attn.head_count,
                            n,
                        )?;
                        apply_rope_rows(
                            cuda,
                            &mut batch.k,
                            inv_freq,
                            start_i32,
                            attn.rope_scale,
                            attn.head_dim,
                            attn.rope_half,
                            attn.kv_heads,
                            n,
                        )?;
                    }

                    let cache = &mut attn.kv_slots[visit_slot];
                    let tiled = batch.tiled
                        && start_pos + n <= cache.cache_len
                        && attention_prefill_f16_supported(
                            cuda,
                            attn.head_dim,
                            attn.head_count,
                            attn.kv_heads,
                        )?;
                    match &mut cache.storage {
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
                                attn.kv_stride,
                                cache.cache_len,
                            )?;
                            if tiled {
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
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    attn.scale,
                                    0.0,
                                    0,
                                    PrefillBias::default(),
                                )?;
                            } else {
                                attention_batch_mixed_biased(
                                    cuda,
                                    &batch.q,
                                    &mut batch.attn_out,
                                    Some(k),
                                    Some(v),
                                    None,
                                    None,
                                    None,
                                    None,
                                    false,
                                    false,
                                    n,
                                    start_pos,
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    0,
                                    attn.scale,
                                    0.0,
                                    0,
                                    false,
                                    AttentionBiasInputs::default(),
                                )?;
                            }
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
                                attn.kv_stride,
                                *blocks_per_row,
                                cache.cache_len,
                            )?;
                            if tiled {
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
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    *blocks_per_row,
                                    attn.scale,
                                    0.0,
                                    0,
                                    PrefillBias::default(),
                                )?;
                            } else {
                                attention_batch_mixed_biased(
                                    cuda,
                                    &batch.q,
                                    &mut batch.attn_out,
                                    None,
                                    None,
                                    Some(k),
                                    Some(v),
                                    Some(k_scales),
                                    Some(v_scales),
                                    true,
                                    true,
                                    n,
                                    start_pos,
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    *blocks_per_row,
                                    attn.scale,
                                    0.0,
                                    0,
                                    false,
                                    AttentionBiasInputs::default(),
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
                            hadamard_heads(
                                cuda,
                                &mut batch.q,
                                n * attn.head_count,
                                attn.head_dim,
                                true,
                            )?;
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
                                attn.kv_heads,
                                attn.head_dim,
                                attn.kv_stride,
                                cache.cache_len,
                            )?;
                            if tiled {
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
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    attn.scale,
                                    0.0,
                                    0,
                                    PrefillBias::default(),
                                )?;
                            } else {
                                attention_batch_fp4_biased(
                                    cuda,
                                    &batch.q,
                                    &mut batch.attn_out,
                                    k,
                                    v,
                                    k_scales,
                                    v_scales,
                                    n,
                                    start_pos,
                                    attn.kv_stride,
                                    attn.head_dim,
                                    attn.head_count,
                                    attn.kv_heads,
                                    cache.cache_len,
                                    attn.scale,
                                    0.0,
                                    0,
                                    false,
                                    AttentionBiasInputs::default(),
                                )?;
                            }
                            hadamard_heads(
                                cuda,
                                &mut batch.attn_out,
                                n * attn.head_count,
                                attn.head_dim,
                                false,
                            )?;
                        }
                        DeviceKvStorage::Specache(_) => {
                            return Err(unsupported(
                                "latent-looped decoder does not support SpeCache",
                            ));
                        }
                    }
                }
            }
            gemm.project(
                Op::OProj,
                &mut batch.gemm,
                &attn.wo,
                &batch.attn_out,
                &mut batch.mixer_out,
                n,
            )?;
        }
        DeviceLatentLoopMixer::Mlp { up, down } => {
            gemm.project(
                Op::GateUp,
                &mut batch.gemm,
                up,
                &batch.y,
                &mut batch.mlp_up,
                n,
            )?;
            let width = up.rows;
            // `relu2_quant` quantises the flat `[n, width]` activation, which
            // matches the MMA kernels' `[n, width]` / `[n, width / 32]` layout
            // when `width` is a whole number of blocks.
            let fuse_down_quant = width == down.cols
                && width.is_multiple_of(32)
                && !weight_wants_rht64(down)
                && gemm.can_reuse_single_term(down, &batch.gemm, n)
                && batch.gemm.xq.len() >= n * width
                && batch.gemm.xsc.len() >= n * (width / 32);
            if fuse_down_quant {
                relu2_quant(
                    cuda,
                    None,
                    &batch.mlp_up,
                    n * width,
                    Some(QuantTarget {
                        xq: &mut batch.gemm.xq,
                        xs: &mut batch.gemm.xsc,
                        cols: n * width,
                    }),
                )?;
                gemm.arm_prequantised(&mut batch.gemm, &batch.mlp_up, n, width, false);
            } else {
                relu2_in_place(cuda, &mut batch.mlp_up, n * width)?;
            }
            gemm.project(
                Op::Down,
                &mut batch.gemm,
                down,
                &batch.mlp_up,
                &mut batch.mixer_out,
                n,
            )?;
        }
        DeviceLatentLoopMixer::HostMlp(host) => {
            host.run_batch(cuda, &batch.y, &mut batch.mixer_out, n)?;
        }
    }

    if let Some(cond) = &layer.cond {
        let gate = &cond.slots[cond_slot].gate;
        gated_residual(cuda, &mut batch.x, &batch.mixer_out, gate, n, hidden)?;
    } else {
        add_vectors_n(cuda, &mut batch.x, &batch.mixer_out, n * hidden)?;
    }
    Ok(())
}

/// Orders latent-loop `"mlp"` layers for greedy VRAM placement: recurrent-stage
/// MLPs (visited `passes` times per token) first, then input/output-stage MLPs.
pub(super) fn order_latent_loop_mlp_candidates(instance: &Instance, passes: usize) -> Vec<usize> {
    let Ok(cfg) = latent_loop_cfg(instance) else {
        return Vec::new();
    };
    let mut rec = Vec::new();
    let mut non_rec = Vec::new();
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.attn_type != "mlp" {
            continue;
        }
        if layer_visit_count(cfg, index, passes) > 1 {
            rec.push(index);
        } else {
            non_rec.push(index);
        }
    }
    rec.extend(non_rec);
    rec
}

/// Planned exact bytes and granule-rounded VRAM footprint for one two-matrix
/// `"mlp"` layer (`up_proj` + `down_proj`).
pub(super) fn latent_loop_mlp_weight_bytes_and_footprint(
    layer: &Layer,
) -> Result<(usize, usize), DeviceError> {
    let mut seen = WeightSeen::new();
    let mut total = 0usize;
    if let Some(up) = &layer.ffn_up {
        account_weight(up, &mut seen, &mut total)?;
    }
    if let Some(down) = &layer.ffn_down {
        account_weight(down, &mut seen, &mut total)?;
    }
    Ok((total, weight_seen_footprint(&seen, total)))
}
