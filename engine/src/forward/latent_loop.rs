//! Generic latent-looped decoder execution and Gated DeltaProduct (GDP)
//! linear-attention primitives on the shared [`super::Model`].
//!
//! Supports any single-sublayer architecture (`linear_attention` GDP with
//! configurable Householder rank `M`, `channel_order`, `norm_before_gate`, and
//! `l2_eps`; `full_attention` with optional RoPE via `layer.no_rope`; or
//! two-matrix `relu2` MLP) executing an `input -> recurrent^k -> output`
//! schedule with scalar `(progress, budget)` conditioning, loop seam
//! modulation/gating, and per-layer FiLM + low-rank adapter conditioning.

use mantle_kernels::parallel;
use mantle_ops::activations::{exact_sigmoid, exact_softplus, relu2_in_place, softcap_vec};
use mantle_ops::norm::{l2_norm_in_place, rms_norm, rms_norm_grouped_in_place};
use mantle_ops::position::{loop_budget, sinusoidal_scalar_embedding};
use mantle_ops::rope::apply_rope;
use rayon::prelude::*;

use super::{
    ForwardError, Scratch, depthwise_conv, matvec, run_attention, shape_error, unsupported,
};
use crate::kv::AttnCache;
use crate::runtime::{
    GdpChannelOrder, GdpLayer, Instance, LatentLoopConfig, LatentLoopWeights, Layer, LinearBias,
    LoopConditioning, LoopKvMode, TraceSink, Weight,
};

const LOOP_CONDITIONER_BASE: f32 = 100.0;

#[inline]
fn exact_silu_val(x: f32) -> f32 {
    x * exact_sigmoid(x)
}

fn matvec_linear_bias(
    out: &mut [f32],
    lb: &LinearBias,
    x: &[f32],
    q16: &mut [i16],
    scales: &mut [f32],
) -> Result<(), ForwardError> {
    matvec(out, &lb.weight, x, q16, scales)?;
    for (o, &b) in out.iter_mut().zip(&lb.bias.values) {
        *o += b;
    }
    Ok(())
}

/// Scratch dimensions needed for GDP layers and latent-loop execution.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GdpDims {
    pub(crate) conv_dim: usize,
    pub(crate) v_dim: usize,
    pub(crate) v_heads: usize,
    pub(crate) b_dim: usize,
}

/// Scratch buffers for Gated DeltaProduct (GDP) linear attention.
pub(crate) struct GdpScratch {
    pub(crate) mixed: Vec<f32>,
    pub(crate) conv: Vec<f32>,
    pub(crate) z: Vec<f32>,
    pub(crate) a: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) out: Vec<f32>,
}

impl GdpScratch {
    pub(crate) fn new(d: &GdpDims) -> Self {
        Self {
            mixed: vec![0.0; d.conv_dim],
            conv: vec![0.0; d.conv_dim],
            z: vec![0.0; d.v_dim],
            a: vec![0.0; d.v_heads],
            b: vec![0.0; d.b_dim],
            out: vec![0.0; d.v_dim],
        }
    }
}

/// Runs one token through a Gated DeltaProduct (GDP) linear-attention layer
/// against caller-supplied `(conv_state, ssm_state)`, writing the hidden-width
/// output into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_step(
    gdp: &GdpLayer,
    input: &[f32],
    out: &mut [f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    eps: f32,
    gdp_scratch: &mut GdpScratch,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let hidden = input.len();
    let q_dim = gdp.q_dim();
    let k_dim = gdp.k_dim();
    let v_dim = gdp.v_dim();
    let v_proj_dim = gdp.v_proj_dim();
    let b_dim = gdp.b_dim();
    let conv_dim = gdp.conv_dim();
    let h_k = gdp.num_key_heads;
    let h_v = gdp.num_value_heads;
    let d_k = gdp.head_key_dim;
    let d_v = gdp.head_value_dim;
    let m = gdp.num_householder;

    matvec(
        &mut gdp_scratch.z[..v_dim],
        &gdp.z_proj,
        input,
        quant_q16,
        quant_scales,
    )?;

    match gdp.channel_order {
        GdpChannelOrder::Vkq => {
            matvec(
                &mut gdp_scratch.mixed[..v_proj_dim],
                &gdp.v_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
            matvec(
                &mut gdp_scratch.mixed[v_proj_dim..v_proj_dim + k_dim],
                &gdp.k_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
            matvec(
                &mut gdp_scratch.mixed[v_proj_dim + k_dim..conv_dim],
                &gdp.q_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
        }
        GdpChannelOrder::Qkv => {
            matvec(
                &mut gdp_scratch.mixed[..q_dim],
                &gdp.q_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
            matvec(
                &mut gdp_scratch.mixed[q_dim..q_dim + k_dim],
                &gdp.k_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
            matvec(
                &mut gdp_scratch.mixed[q_dim + k_dim..conv_dim],
                &gdp.v_proj,
                input,
                quant_q16,
                quant_scales,
            )?;
        }
    }

    matvec(
        &mut gdp_scratch.b[..b_dim],
        &gdp.b_proj,
        input,
        quant_q16,
        quant_scales,
    )?;
    matvec(
        &mut gdp_scratch.a[..h_v],
        &gdp.a_proj,
        input,
        quant_q16,
        quant_scales,
    )?;

    depthwise_conv(
        &mut gdp_scratch.conv[..conv_dim],
        &gdp_scratch.mixed[..conv_dim],
        &gdp.conv,
        None,
        conv_state,
    );
    for val in &mut gdp_scratch.conv[..conv_dim] {
        *val = exact_silu_val(*val);
    }

    let (v_steps, k_steps, q_vec): (&[f32], &[f32], &[f32]) = match gdp.channel_order {
        GdpChannelOrder::Vkq => {
            let (v_part, kq) = gdp_scratch.conv[..conv_dim].split_at_mut(v_proj_dim);
            let (k_part, q_part) = kq.split_at_mut(k_dim);
            for head in k_part.chunks_exact_mut(d_k) {
                l2_norm_in_place(head, gdp.l2_eps);
            }
            for head in q_part.chunks_exact_mut(d_k) {
                l2_norm_in_place(head, gdp.l2_eps);
            }
            (v_part, k_part, q_part)
        }
        GdpChannelOrder::Qkv => {
            let (qk, v_part) = gdp_scratch.conv[..conv_dim].split_at_mut(q_dim + k_dim);
            let (q_part, k_part) = qk.split_at_mut(q_dim);
            for head in k_part.chunks_exact_mut(d_k) {
                l2_norm_in_place(head, gdp.l2_eps);
            }
            for head in q_part.chunks_exact_mut(d_k) {
                l2_norm_in_place(head, gdp.l2_eps);
            }
            (v_part, k_part, q_part)
        }
    };

    let group_ratio = h_v / h_k;
    let q_scale = (1.0f64 / (d_k as f64).sqrt()) as f32;
    let state_per_head = d_k * d_v;
    let a_log = &gdp.a_log.values;
    let dt_bias = &gdp.dt_bias.values;
    let a_in = &gdp_scratch.a[..h_v];
    let b_in = &gdp_scratch.b[..b_dim];

    let run_head = |hv: usize, head_state: &mut [f32], out_head: &mut [f32]| {
        let g = hv / group_ratio;
        let q_head = &q_vec[g * d_k..(g + 1) * d_k];
        let log_decay = -a_log[hv].exp() * exact_softplus(a_in[hv] + dt_bias[hv]);
        let decay = match gdp.decay_lower_bound {
            Some(min) => log_decay.max(min),
            None => log_decay,
        }
        .exp();
        for s in 0..m {
            let (ki, vi) = if gdp.head_major {
                (g * m + s, hv * m + s)
            } else {
                (s * h_k + g, s * h_v + hv)
            };
            let k_head = &k_steps[ki * d_k..(ki + 1) * d_k];
            let v_head = &v_steps[vi * d_v..(vi + 1) * d_v];
            let beta = exact_sigmoid(b_in[vi]);
            let step_decay = if s == 0 { decay } else { 1.0 };
            let step_scale = if s + 1 == m { q_scale } else { 0.0 };
            mantle_kernels::f32::delta_net_head_step(
                head_state, q_head, k_head, v_head, out_head, d_k, d_v, step_decay, beta,
                step_scale,
            );
        }
    };

    if h_v >= 4 && state_per_head >= 512 {
        parallel::init();
        ssm_state[..h_v * state_per_head]
            .par_chunks_exact_mut(state_per_head)
            .zip(gdp_scratch.out[..v_dim].par_chunks_exact_mut(d_v))
            .enumerate()
            .for_each(|(hv, (head_state, out_head))| {
                run_head(hv, head_state, out_head);
            });
    } else {
        for hv in 0..h_v {
            let s_off = hv * state_per_head;
            let o_off = hv * d_v;
            run_head(
                hv,
                &mut ssm_state[s_off..s_off + state_per_head],
                &mut gdp_scratch.out[o_off..o_off + d_v],
            );
        }
    }

    let group_size = v_dim / h_k;
    if gdp.norm_before_gate {
        rms_norm_grouped_in_place(
            &mut gdp_scratch.out[..v_dim],
            &gdp.norm.values,
            group_size,
            eps,
        );
        for j in 0..v_dim {
            gdp_scratch.out[j] *= exact_silu_val(gdp_scratch.z[j]);
        }
    } else {
        for j in 0..v_dim {
            gdp_scratch.out[j] *= exact_silu_val(gdp_scratch.z[j]);
        }
        rms_norm_grouped_in_place(
            &mut gdp_scratch.out[..v_dim],
            &gdp.norm.values,
            group_size,
            eps,
        );
    }

    matvec(
        &mut out[..hidden],
        &gdp.out_proj,
        &gdp_scratch.out[..v_dim],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

struct SeamVectors {
    entry_scale: Vec<f32>,
    entry_shift: Vec<f32>,
    input_mix: Option<Vec<f32>>,
    exit_gate: Vec<f32>,
}

struct SublayerVectors {
    scale: Vec<f32>,
    shift: Vec<f32>,
    gate: Vec<f32>,
    adapter_gate: Vec<f32>,
}

struct GdpVisitState {
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

impl GdpVisitState {
    fn new(gdp: &GdpLayer) -> Self {
        let conv_len = gdp.conv.cols.saturating_sub(1) * gdp.conv_dim();
        let ssm_len = gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim;
        Self {
            conv_state: vec![0.0; conv_len],
            ssm_state: vec![0.0; ssm_len],
        }
    }

    fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

enum VisitState {
    Gdp(Vec<GdpVisitState>),
    FullAttn(Vec<AttnCache>),
    Mlp,
}

struct LoopScratch {
    input_h: Vec<f32>,
    state: Vec<f32>,
    loop_input: Vec<f32>,
    residual: Vec<f32>,
    y: Vec<f32>,
    adapter_mid: Vec<f32>,
    adapter_out: Vec<f32>,
    state_proj_out: Vec<f32>,
    cond_in: Vec<f32>,
    cond_mid: Vec<f32>,
    cond_out: Vec<f32>,
    scores: Vec<f32>,
}

struct PrecomputedConditioning {
    seams: Vec<SeamVectors>,
    rec_conds: Vec<Vec<SublayerVectors>>,
    out_conds: Vec<SublayerVectors>,
}

/// Per-visit runtime state and precomputed conditioning vectors for a
/// latent-looped decoder attached to [`super::Model`].
pub(crate) struct LatentLoopState {
    cfg: LatentLoopConfig,
    passes: usize,
    kv_mode: LoopKvMode,
    base_alpha: Vec<f32>,
    seams: Vec<SeamVectors>,
    rec_conds: Vec<Vec<SublayerVectors>>,
    out_conds: Vec<SublayerVectors>,
    visit_states: Vec<VisitState>,
    scratch: LoopScratch,
}

fn compute_conditioner(
    weights: &LatentLoopWeights,
    dim: usize,
    progress: f32,
    budget: f32,
    loop_scratch: &mut LoopScratch,
    q16: &mut [i16],
    scales: &mut [f32],
) -> Result<(), ForwardError> {
    sinusoidal_scalar_embedding(
        progress,
        dim,
        LOOP_CONDITIONER_BASE,
        &mut loop_scratch.cond_in[..dim],
    );
    sinusoidal_scalar_embedding(
        budget,
        dim,
        LOOP_CONDITIONER_BASE,
        &mut loop_scratch.cond_in[dim..2 * dim],
    );
    matvec_linear_bias(
        &mut loop_scratch.cond_mid[..dim],
        &weights.conditioner.mlp_0,
        &loop_scratch.cond_in[..2 * dim],
        q16,
        scales,
    )?;
    for v in &mut loop_scratch.cond_mid[..dim] {
        *v = exact_silu_val(*v);
    }
    matvec_linear_bias(
        &mut loop_scratch.cond_out[..dim],
        &weights.conditioner.mlp_2,
        &loop_scratch.cond_mid[..dim],
        q16,
        scales,
    )?;
    Ok(())
}

fn compute_seam_vectors(
    weights: &LatentLoopWeights,
    c: &[f32],
    loop_idx: usize,
    hidden: usize,
    q16: &mut [i16],
    scales: &mut [f32],
) -> Result<SeamVectors, ForwardError> {
    let mut entry_scale = vec![0.0; hidden];
    let mut entry_shift = vec![0.0; hidden];
    let mut exit_gate = vec![0.0; hidden];
    matvec_linear_bias(&mut entry_scale, &weights.seam.entry_gamma, c, q16, scales)?;
    for v in &mut entry_scale {
        *v += 1.0;
    }
    matvec_linear_bias(&mut entry_shift, &weights.seam.entry_beta, c, q16, scales)?;
    let input_mix = match &weights.seam.input_mix {
        Some(mix_lb) => {
            let mut mix = vec![0.0; hidden];
            matvec_linear_bias(&mut mix, mix_lb, c, q16, scales)?;
            Some(mix)
        }
        None => None,
    };
    matvec_linear_bias(&mut exit_gate, &weights.seam.exit_gate, c, q16, scales)?;
    if loop_idx == 0 {
        for v in &mut exit_gate {
            *v += 1.0;
        }
    }
    Ok(SeamVectors {
        entry_scale,
        entry_shift,
        input_mix,
        exit_gate,
    })
}

fn compute_sublayer_vectors(
    lc: &LoopConditioning,
    c: &[f32],
    hidden: usize,
    q16: &mut [i16],
    scales: &mut [f32],
) -> Result<SublayerVectors, ForwardError> {
    let mut scale = vec![0.0; hidden];
    let mut shift = vec![0.0; hidden];
    let mut gate = vec![0.0; hidden];
    matvec_linear_bias(&mut scale, &lc.gamma_head, c, q16, scales)?;
    for v in &mut scale {
        *v += 1.0;
    }
    matvec_linear_bias(&mut shift, &lc.beta_head, c, q16, scales)?;
    matvec_linear_bias(&mut gate, &lc.gate_head, c, q16, scales)?;
    for v in &mut gate {
        *v += 1.0;
    }
    let mut adapter_gate = vec![0.0; lc.rank];
    if lc.rank > 0 {
        matvec_linear_bias(&mut adapter_gate, &lc.adapter_gate, c, q16, scales)?;
    }
    Ok(SublayerVectors {
        scale,
        shift,
        gate,
        adapter_gate,
    })
}

fn precompute_conditioning(
    instance: &Instance,
    cfg: &LatentLoopConfig,
    passes: usize,
    loop_scratch: &mut LoopScratch,
    q16: &mut [i16],
    scales: &mut [f32],
) -> Result<PrecomputedConditioning, ForwardError> {
    let weights = instance
        .latent_loop
        .as_ref()
        .ok_or_else(|| shape_error("latent_loop", "missing model-level latent-loop weights"))?;
    let hidden = instance.config.embedding_length;
    let lc_dim = cfg.cond_hidden_size;
    let budget = loop_budget(passes, cfg.max_loops);
    let n_in = cfg.n_input_layers;
    let n_rec = cfg.n_recurrent_layers;

    let mut last_c = vec![0.0; lc_dim];
    let mut seams = Vec::with_capacity(passes);
    let mut rec_conds = Vec::with_capacity(passes);
    for t in 0..passes {
        let progress = ((t + 1) as f32) / (passes as f32);
        compute_conditioner(weights, lc_dim, progress, budget, loop_scratch, q16, scales)?;
        last_c.copy_from_slice(&loop_scratch.cond_out[..lc_dim]);
        let seam = compute_seam_vectors(weights, &last_c, t, hidden, q16, scales)?;
        let mut layer_conds = Vec::with_capacity(n_rec);
        for (i, layer) in instance.layers.iter().enumerate().skip(n_in).take(n_rec) {
            let lc = layer.loop_conditioning.as_ref().ok_or_else(|| {
                shape_error(
                    &format!("layer {i}"),
                    "missing per-layer loop conditioning weights",
                )
            })?;
            layer_conds.push(compute_sublayer_vectors(lc, &last_c, hidden, q16, scales)?);
        }
        seams.push(seam);
        rec_conds.push(layer_conds);
    }

    // Output stage uses `progress = 1.0`, which equals the final loop's vector.
    let mut out_conds = Vec::with_capacity(instance.layers.len() - (n_in + n_rec));
    for (i, layer) in instance.layers.iter().enumerate().skip(n_in + n_rec) {
        let lc = layer.loop_conditioning.as_ref().ok_or_else(|| {
            shape_error(
                &format!("layer {i}"),
                "missing per-layer loop conditioning weights",
            )
        })?;
        out_conds.push(compute_sublayer_vectors(lc, &last_c, hidden, q16, scales)?);
    }

    Ok(PrecomputedConditioning {
        seams,
        rec_conds,
        out_conds,
    })
}

fn build_visit_states(
    instance: &Instance,
    cfg: &LatentLoopConfig,
    passes: usize,
    kv_mode: LoopKvMode,
) -> Result<Vec<VisitState>, ForwardError> {
    let rec_start = cfg.n_input_layers;
    let rec_end = rec_start + cfg.n_recurrent_layers;
    let mut states = Vec::with_capacity(instance.layers.len());
    for (idx, layer) in instance.layers.iter().enumerate() {
        let is_rec = idx >= rec_start && idx < rec_end;
        let loop_slots = if is_rec { passes } else { 1 };
        if let Some(gdp) = &layer.gdp {
            // GDP recurrent states are always per-loop in the recurrent block.
            let slots = (0..loop_slots).map(|_| GdpVisitState::new(gdp)).collect();
            states.push(VisitState::Gdp(slots));
        } else if layer.wq.is_some() {
            let kv_slots = if is_rec && kv_mode == LoopKvMode::LastLoop {
                1
            } else {
                loop_slots
            };
            let stride = layer.kv_stride();
            let caches = (0..kv_slots)
                .map(|_| AttnCache::new(instance.config.cache_type, stride, instance.max_context))
                .collect();
            states.push(VisitState::FullAttn(caches));
        } else if layer.ffn_up.is_some() && layer.ffn_down.is_some() {
            states.push(VisitState::Mlp);
        } else {
            return Err(unsupported(
                &format!("layer {idx}"),
                "unsupported sublayer in latent-looped decoder",
            ));
        }
    }
    Ok(states)
}

impl LatentLoopState {
    pub(crate) fn new(
        instance: &Instance,
        cfg: &LatentLoopConfig,
        passes: usize,
        kv_mode: LoopKvMode,
        scratch: &mut Scratch,
    ) -> Result<Self, ForwardError> {
        let weights = instance
            .latent_loop
            .as_ref()
            .ok_or_else(|| shape_error("latent_loop", "missing model-level latent-loop weights"))?;
        if passes == 0 || passes > cfg.max_loops {
            return Err(unsupported(
                "latent_loop",
                format!("loop count {passes} out of range 1..={}", cfg.max_loops),
            ));
        }
        if cfg.cond_hidden_size == 0 || !cfg.cond_hidden_size.is_multiple_of(2) {
            return Err(shape_error(
                "latent_loop",
                format!(
                    "cond_hidden_size {} must be positive and even",
                    cfg.cond_hidden_size
                ),
            ));
        }
        let split_sum = cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers;
        if split_sum != instance.layers.len() {
            return Err(shape_error(
                "latent_loop",
                format!(
                    "stage split {split_sum} != layer count {}",
                    instance.layers.len()
                ),
            ));
        }

        let hidden = instance.config.embedding_length;
        let lc_dim = cfg.cond_hidden_size;
        let mut loop_scratch = LoopScratch {
            input_h: vec![0.0; hidden],
            state: vec![0.0; hidden],
            loop_input: vec![0.0; hidden],
            residual: vec![0.0; hidden],
            y: vec![0.0; hidden],
            adapter_mid: vec![0.0; cfg.adapter_rank],
            adapter_out: vec![0.0; hidden],
            state_proj_out: vec![0.0; hidden],
            cond_in: vec![0.0; 2 * lc_dim],
            cond_mid: vec![0.0; lc_dim],
            cond_out: vec![0.0; lc_dim],
            scores: Vec::new(),
        };

        let base_alpha: Vec<f32> = weights
            .state_update
            .base_alpha_raw
            .values
            .iter()
            .map(|&v| exact_softplus(v))
            .collect();

        let PrecomputedConditioning {
            seams,
            rec_conds,
            out_conds,
        } = precompute_conditioning(
            instance,
            cfg,
            passes,
            &mut loop_scratch,
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )?;
        let visit_states = build_visit_states(instance, cfg, passes, kv_mode)?;

        Ok(Self {
            cfg: cfg.clone(),
            passes,
            kv_mode,
            base_alpha,
            seams,
            rec_conds,
            out_conds,
            visit_states,
            scratch: loop_scratch,
        })
    }

    pub(crate) fn passes(&self) -> usize {
        self.passes
    }

    pub(crate) fn kv_mode(&self) -> LoopKvMode {
        self.kv_mode
    }

    pub(crate) fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        let mut total = 0usize;
        for state in &self.visit_states {
            if let VisitState::FullAttn(caches) = state {
                for cache in caches {
                    total = total.checked_add(cache.bytes_at(context)?)?;
                }
            }
        }
        Some(total)
    }

    pub(crate) fn limit_context(&mut self, instance: &Instance) {
        if let Ok(states) = build_visit_states(instance, &self.cfg, self.passes, self.kv_mode) {
            self.visit_states = states;
        }
    }

    pub(crate) fn reset(&mut self) {
        for state in &mut self.visit_states {
            if let VisitState::Gdp(slots) = state {
                for s in slots {
                    s.reset();
                }
            }
        }
    }

    pub(crate) fn snapshot_gdp(&self) -> Vec<(usize, usize, Vec<f32>, Vec<f32>)> {
        let mut out = Vec::new();
        for (layer_idx, state) in self.visit_states.iter().enumerate() {
            if let VisitState::Gdp(slots) = state {
                for (slot_idx, slot) in slots.iter().enumerate() {
                    out.push((
                        layer_idx,
                        slot_idx,
                        slot.conv_state.clone(),
                        slot.ssm_state.clone(),
                    ));
                }
            }
        }
        out
    }

    pub(crate) fn restore_gdp(&mut self, saved: &[(usize, usize, Vec<f32>, Vec<f32>)]) {
        for (layer_idx, slot_idx, conv, ssm) in saved {
            if let Some(VisitState::Gdp(slots)) = self.visit_states.get_mut(*layer_idx)
                && let Some(slot) = slots.get_mut(*slot_idx)
            {
                slot.conv_state.copy_from_slice(conv);
                slot.ssm_state.copy_from_slice(ssm);
            }
        }
    }

    /// Runs the three-stage latent-looped decoder on `scratch.x[..hidden]`
    /// (already populated with the token embedding) and writes the final
    /// pre-head residual back into `scratch.x[..hidden]`.
    pub(crate) fn run_stages<T: TraceSink + ?Sized>(
        &mut self,
        instance: &Instance,
        scratch: &mut Scratch,
        pos: usize,
        mut trace: Option<&mut T>,
    ) -> Result<(), ForwardError> {
        // When activation capture (`mantle probe` / `quantize --calibrate`) is
        // active, evaluate the conditioner, seam, and per-layer conditioning
        // projections so their activation rows and Hessians are captured.
        if crate::taps::is_active() {
            let pre = precompute_conditioning(
                instance,
                &self.cfg,
                self.passes,
                &mut self.scratch,
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            self.seams = pre.seams;
            self.rec_conds = pre.rec_conds;
            self.out_conds = pre.out_conds;
        }

        let hidden = instance.config.embedding_length;
        let eps = instance.rms_epsilon;
        let n_in = self.cfg.n_input_layers;
        let n_rec = self.cfg.n_recurrent_layers;
        let n_layers = instance.layers.len();

        // 1. Input stage (0 .. n_in).
        for i in 0..n_in {
            run_conditioned_sublayer(
                instance,
                &instance.layers[i],
                &mut self.visit_states[i],
                0,
                pos,
                None,
                eps,
                &mut self.scratch,
                scratch,
                trace.as_deref_mut(),
            )?;
        }

        self.scratch.input_h[..hidden].copy_from_slice(&scratch.x[..hidden]);
        self.scratch.state[..hidden].copy_from_slice(&scratch.x[..hidden]);

        // 2. Recurrent stage (n_in .. n_in + n_rec), executed `passes` times.
        let weights = instance
            .latent_loop
            .as_ref()
            .ok_or_else(|| shape_error("latent_loop", "missing model-level latent-loop weights"))?;
        for t in 0..self.passes {
            let seam = &self.seams[t];
            for j in 0..hidden {
                self.scratch.loop_input[j] = self.scratch.state[j] + self.scratch.input_h[j];
            }
            if t == 0 {
                scratch.x[..hidden].copy_from_slice(&self.scratch.loop_input[..hidden]);
            } else {
                rms_norm(
                    &mut scratch.norm[..hidden],
                    &self.scratch.loop_input[..hidden],
                    &weights.seam.entry_norm.values,
                    eps,
                );
                for j in 0..hidden {
                    scratch.x[j] = seam.entry_scale[j] * scratch.norm[j] + seam.entry_shift[j];
                }
                if let Some(mix) = &seam.input_mix {
                    for j in 0..hidden {
                        scratch.x[j] += mix[j] * self.scratch.input_h[j];
                    }
                }
            }

            for i in n_in..n_in + n_rec {
                let layer = &instance.layers[i];
                let slot = if layer.wq.is_some() && self.kv_mode == LoopKvMode::LastLoop {
                    0
                } else {
                    t
                };
                run_conditioned_sublayer(
                    instance,
                    layer,
                    &mut self.visit_states[i],
                    slot,
                    pos,
                    Some(&self.rec_conds[t][i - n_in]),
                    eps,
                    &mut self.scratch,
                    scratch,
                    trace.as_deref_mut(),
                )?;
            }

            matvec_linear_bias(
                &mut self.scratch.state_proj_out[..hidden],
                &weights.state_update.proj,
                &self.scratch.loop_input[..hidden],
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            for j in 0..hidden {
                let beta_s = exact_sigmoid(self.scratch.state_proj_out[j]) * self.base_alpha[j];
                let old_s = self.scratch.state[j];
                let new_s = old_s + beta_s * (scratch.x[j] - old_s);
                self.scratch.state[j] = old_s + seam.exit_gate[j] * (new_s - old_s);
            }
        }

        // 3. Output stage (n_in + n_rec .. n_layers).
        scratch.x[..hidden].copy_from_slice(&self.scratch.state[..hidden]);
        for i in n_in + n_rec..n_layers {
            run_conditioned_sublayer(
                instance,
                &instance.layers[i],
                &mut self.visit_states[i],
                0,
                pos,
                Some(&self.out_conds[i - (n_in + n_rec)]),
                eps,
                &mut self.scratch,
                scratch,
                trace.as_deref_mut(),
            )?;
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conditioned_sublayer<T: TraceSink + ?Sized>(
    instance: &Instance,
    layer: &Layer,
    visit_state: &mut VisitState,
    slot: usize,
    pos: usize,
    cond: Option<&SublayerVectors>,
    eps: f32,
    loop_scratch: &mut LoopScratch,
    scratch: &mut Scratch,
    trace: Option<&mut T>,
) -> Result<(), ForwardError> {
    let (norm_w, _) = layer
        .single_norms()
        .ok_or_else(|| shape_error(&format!("layer {}", layer.index), "missing layer norm"))?;
    let hidden = norm_w.len();

    loop_scratch.residual[..hidden].copy_from_slice(&scratch.x[..hidden]);
    rms_norm(
        &mut loop_scratch.y[..hidden],
        &scratch.x[..hidden],
        &norm_w.values,
        eps,
    );

    if let Some(cond) = cond {
        for j in 0..hidden {
            loop_scratch.y[j] = cond.scale[j] * loop_scratch.y[j] + cond.shift[j];
        }
        if let Some(lc) = &layer.loop_conditioning
            && lc.rank > 0
        {
            matvec(
                &mut loop_scratch.adapter_mid[..lc.rank],
                &lc.down_proj,
                &loop_scratch.y[..hidden],
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            for r in 0..lc.rank {
                loop_scratch.adapter_mid[r] *= cond.adapter_gate[r];
            }
            matvec(
                &mut loop_scratch.adapter_out[..hidden],
                &lc.up_proj,
                &loop_scratch.adapter_mid[..lc.rank],
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
            for j in 0..hidden {
                loop_scratch.y[j] += loop_scratch.adapter_out[j];
            }
        }
    }

    let is_mlp;
    match visit_state {
        VisitState::Gdp(slots) => {
            is_mlp = false;
            let gdp = layer
                .gdp
                .as_ref()
                .ok_or_else(|| shape_error(&format!("layer {}", layer.index), "missing GDP"))?;
            let n_slots = slots.len();
            let gdp_state = slots.get_mut(slot).ok_or_else(|| {
                shape_error(
                    &format!("layer {}", layer.index),
                    format!("GDP slot {slot} out of range {n_slots}"),
                )
            })?;
            gdp_step(
                gdp,
                &loop_scratch.y[..hidden],
                &mut scratch.attn_proj[..hidden],
                &mut gdp_state.conv_state,
                &mut gdp_state.ssm_state,
                eps,
                &mut scratch.gdp,
                &mut scratch.quant_q16,
                &mut scratch.quant_scales,
            )?;
        }
        VisitState::FullAttn(caches) => {
            is_mlp = false;
            let n_caches = caches.len();
            let cache = caches.get_mut(slot).ok_or_else(|| {
                shape_error(
                    &format!("layer {}", layer.index),
                    format!("KV slot {slot} out of range {n_caches}"),
                )
            })?;
            run_sublayer_attention(
                instance,
                layer,
                cache,
                pos,
                &loop_scratch.y[..hidden],
                &mut loop_scratch.scores,
                scratch,
            )?;
        }
        VisitState::Mlp => {
            is_mlp = true;
            run_relu2_mlp(layer, &loop_scratch.y[..hidden], scratch)?;
        }
    }

    if let Some(cond) = cond {
        for j in 0..hidden {
            scratch.x[j] = loop_scratch.residual[j] + scratch.attn_proj[j] * cond.gate[j];
        }
    } else {
        for j in 0..hidden {
            scratch.x[j] = loop_scratch.residual[j] + scratch.attn_proj[j];
        }
    }

    if let Some(trace) = trace {
        if is_mlp {
            trace.ffn_output(layer.index, &scratch.attn_proj[..hidden]);
        } else {
            trace.attention_output(layer.index, &scratch.attn_proj[..hidden]);
        }
        trace.hidden_state(layer.index as i32, &scratch.x[..hidden]);
    }

    Ok(())
}

fn run_sublayer_attention(
    instance: &Instance,
    layer: &Layer,
    cache: &mut AttnCache,
    pos: usize,
    y: &[f32],
    scores: &mut Vec<f32>,
    scratch: &mut Scratch,
) -> Result<(), ForwardError> {
    let (Some(wq), Some(wk), Some(wv), Some(wo)) = (
        layer.wq.as_ref(),
        layer.wk.as_ref(),
        layer.wv.as_ref(),
        layer.wo.as_ref(),
    ) else {
        return Err(shape_error(
            &format!("layer {}", layer.index),
            "missing attention weights",
        ));
    };
    let hidden = y.len();
    let q_dim = layer.head_count * layer.head_dim;
    let kv_dim = layer.head_kv * layer.head_dim;

    matvec(
        &mut scratch.q[..q_dim],
        wq,
        y,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    matvec(
        &mut scratch.k[..kv_dim],
        wk,
        y,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    matvec(
        &mut scratch.v[..kv_dim],
        wv,
        y,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;

    if !layer.no_rope {
        let (inv_freq, attn_scale) = layer.rope(instance);
        apply_rope(
            &mut scratch.q[..q_dim],
            layer.head_count,
            layer.head_dim,
            pos,
            inv_freq,
            attn_scale,
        );
        apply_rope(
            &mut scratch.k[..kv_dim],
            layer.head_kv,
            layer.head_dim,
            pos,
            inv_freq,
            attn_scale,
        );
    }

    cache.ensure_pos(pos);
    cache.store(pos, &scratch.k[..kv_dim], &scratch.v[..kv_dim]);

    let need_scores = layer.head_count * (pos + 1);
    if scores.len() < need_scores {
        scores.resize(need_scores, 0.0);
    }
    run_attention(
        cache,
        &scratch.q[..q_dim],
        &mut scratch.attn_out[..q_dim],
        &mut scores[..need_scores],
        pos,
        0,
        layer.head_dim,
        layer.head_count,
        layer.head_kv,
        layer.attn_scale,
        0.0,
        None,
    )?;

    matvec(
        &mut scratch.attn_proj[..hidden],
        wo,
        &scratch.attn_out[..q_dim],
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )?;
    Ok(())
}

pub(crate) fn relu2_ffn_into(
    up: &Weight,
    down: &Weight,
    y: &[f32],
    out: &mut [f32],
    ffn_up: &mut [f32],
    clamp_scale: Option<f32>,
    (quant_q16, quant_scales): (&mut [i16], &mut [f32]),
) -> Result<(), ForwardError> {
    let hidden = y.len();
    let inter = up.rows();
    if inter == 0
        || up.cols() != hidden
        || down.cols() != inter
        || down.rows() != hidden
        || out.len() < hidden
    {
        return Err(shape_error(up.name(), "incompatible ReLU² projections"));
    }
    if inter > ffn_up.len() {
        return Err(shape_error(
            up.name(),
            "FFN scratch shorter than the layer width",
        ));
    }
    matvec(&mut ffn_up[..inter], up, y, quant_q16, quant_scales)?;
    if let Some(scale) = clamp_scale {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(shape_error(
                up.name(),
                "ReLU² clamp must be positive and finite",
            ));
        }
        softcap_vec(&mut ffn_up[..inter], scale);
    }
    relu2_in_place(&mut ffn_up[..inter]);
    matvec(
        &mut out[..hidden],
        down,
        &ffn_up[..inter],
        quant_q16,
        quant_scales,
    )?;
    Ok(())
}

pub(crate) fn run_relu2_mlp(
    layer: &Layer,
    y: &[f32],
    scratch: &mut Scratch,
) -> Result<(), ForwardError> {
    let (Some(up), Some(down)) = (layer.ffn_up.as_ref(), layer.ffn_down.as_ref()) else {
        return Err(shape_error(
            &format!("layer {}", layer.index),
            "missing ReLU^2 MLP weights",
        ));
    };
    relu2_ffn_into(
        up,
        down,
        y,
        &mut scratch.attn_proj,
        &mut scratch.ffn_up,
        None,
        (&mut scratch.quant_q16, &mut scratch.quant_scales),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Mat;
    use crate::runtime::{ConvKernel, LoadedVec};
    use mcf::DType;

    fn f32_weight(name: &str, rows: usize, cols: usize, seed: f32) -> Weight {
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for i in 0..rows * cols {
            let v = (((i as f32) * 0.37 + seed).sin()) * 0.25;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Weight::Dense {
            name: name.to_string(),
            mat: Mat::from_owned_raw(rows, cols, DType::F32, bytes).expect("f32 mat"),
        }
    }

    fn make_gdp(channel_order: GdpChannelOrder, norm_before_gate: bool) -> GdpLayer {
        let hidden = 8;
        let h_k = 2;
        let h_v = 4;
        let d_k = 4;
        let d_v = 4;
        let m = 2;
        let q_dim = h_k * d_k;
        let k_dim = m * h_k * d_k;
        let v_dim = h_v * d_v;
        let v_proj_dim = m * v_dim;
        let conv_dim = v_proj_dim + k_dim + q_dim;
        let conv_kernel = 4;
        let conv_data: Vec<f32> = (0..conv_dim * conv_kernel)
            .map(|i| ((i as f32) * 0.19).cos() * 0.3)
            .collect();
        GdpLayer {
            q_proj: f32_weight("q", q_dim, hidden, 0.1),
            k_proj: f32_weight("k", k_dim, hidden, 0.2),
            v_proj: f32_weight("v", v_proj_dim, hidden, 0.3),
            z_proj: f32_weight("z", v_dim, hidden, 0.4),
            a_proj: f32_weight("a", h_v, hidden, 0.5),
            b_proj: f32_weight("b", m * h_v, hidden, 0.6),
            out_proj: f32_weight("o", hidden, v_dim, 0.7),
            conv: ConvKernel {
                name: "conv".to_string(),
                dtype: DType::F32,
                rows: conv_dim,
                cols: conv_kernel,
                data: conv_data,
            },
            norm: LoadedVec {
                name: "norm".to_string(),
                dtype: DType::F32,
                values: (0..v_dim).map(|i| 0.8 + 0.05 * (i as f32)).collect(),
            },
            a_log: LoadedVec {
                name: "a_log".to_string(),
                dtype: DType::F32,
                values: vec![-0.5, -0.2, 0.1, 0.3],
            },
            dt_bias: LoadedVec {
                name: "dt_bias".to_string(),
                dtype: DType::F32,
                values: vec![0.1, -0.1, 0.2, 0.0],
            },
            num_key_heads: h_k,
            num_value_heads: h_v,
            head_key_dim: d_k,
            head_value_dim: d_v,
            num_householder: m,
            channel_order,
            head_major: false,
            decay_lower_bound: None,
            norm_before_gate,
            l2_eps: 1e-6,
            conv_state: Vec::new(),
            recurrent_state: Vec::new(),
        }
    }

    fn run_gdp_seq(gdp: &GdpLayer, inputs: &[[f32; 8]]) -> Vec<f32> {
        let mut conv_state = vec![0.0; (gdp.conv.cols - 1) * gdp.conv_dim()];
        let mut ssm_state = vec![0.0; gdp.num_value_heads * gdp.head_key_dim * gdp.head_value_dim];
        let mut scratch = GdpScratch::new(&GdpDims {
            conv_dim: gdp.conv_dim(),
            v_dim: gdp.v_dim(),
            v_heads: gdp.num_value_heads,
            b_dim: gdp.b_dim(),
        });
        let mut q16 = Vec::new();
        let mut scales = Vec::new();
        let mut out = vec![0.0; 8];
        for inp in inputs {
            gdp_step(
                gdp,
                inp,
                &mut out,
                &mut conv_state,
                &mut ssm_state,
                1e-6,
                &mut scratch,
                &mut q16,
                &mut scales,
            )
            .expect("gdp_step");
        }
        out
    }

    #[test]
    fn gdp_channel_order_and_gate_norm_order_are_distinct() {
        let inputs = [
            [0.3, -0.4, 0.5, 0.2, -0.7, 0.1, 0.6, -0.2],
            [-0.1, 0.8, -0.3, 0.4, 0.2, -0.5, 0.3, 0.7],
        ];
        let vkq_gate_first = run_gdp_seq(&make_gdp(GdpChannelOrder::Vkq, false), &inputs);
        let qkv_gate_first = run_gdp_seq(&make_gdp(GdpChannelOrder::Qkv, false), &inputs);
        let vkq_norm_first = run_gdp_seq(&make_gdp(GdpChannelOrder::Vkq, true), &inputs);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(&vkq_gate_first, &qkv_gate_first) > 1e-3,
            "Vkq vs Qkv channel order must visibly differ"
        );
        assert!(
            max_diff(&vkq_gate_first, &vkq_norm_first) > 1e-3,
            "norm_before_gate=false vs true must visibly differ"
        );
    }
}
