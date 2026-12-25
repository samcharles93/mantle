//! On-device Inkling-2-Mini MTP speculative drafter (`mtp.*`).
//!
//! Keeps all 53 dense MTP layer & Markov projection weights resident on GPU,
//! while keeping the `[vocab, markov_rank]` `markov_w1` embedding table (~98 MiB
//! BF16) on the host (7 single-row lookups of 512 B per round). Target hidden
//! taps stay on GPU and are fused directly via [`crate::mtp_mix_taps`] into
//! the 3 per-layer F16 KV caches without crossing PCIe.

use std::collections::{HashMap, HashSet};

use mantle_engine::runtime::{MtpConfig, TapDrafterLayerWeights, TapDrafterWeights, Weight};

use super::graphs::{GraphCache, GraphStats};
use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch};
use super::{
    CudaGraphExec, DeviceError, Int8Decode, MmaTerms, Resident, WeightCache, account_weight,
    branch_scale, host_embedding_row, matvec_selected, require_device_weight, shape,
    upload_step_meta, upload_values, upload_weight,
};
use crate::profile::Op;
use crate::{
    Blas, Cuda, DeviceBuffer, add_vectors_n, apply_rope_rows, apply_rope_rows_dev, argmax_into_n,
    attention_mtp_block_f16, attention_mtp_block_f16_dev, logit_softcap, mtp_add_hidden,
    mtp_copy_f_rnn_dev, mtp_markov_step, mtp_mix_taps, rmsnorm_rows, scale_f32_in_place,
    silu_mul_n, store_kv_f16_rows,
};

pub(super) type DraftSampler<'a> = &'a mut dyn FnMut(&mut [f32]) -> i32;
/// Maximum rows held in the target tap capture & MTP injection scratch per chunk.
pub(super) const MTP_TAP_CAP: usize = 64;

/// Per-layer F16 KV cache for the MTP drafter.
struct MtpLayerKv {
    k: DeviceBuffer,
    v: DeviceBuffer,
    cache_len: usize,
}

impl MtpLayerKv {
    fn byte_len(&self) -> usize {
        self.k.byte_len() + self.v.byte_len()
    }
}

/// Device-resident weights for one MTP transformer layer.
struct DeviceMtpLayer {
    is_local: bool,
    sliding_window: usize,
    dflare_norm: DeviceBuffer,
    input_layernorm: DeviceBuffer,
    post_attention_layernorm: DeviceBuffer,
    q_proj: Resident,
    q_norm: DeviceBuffer,
    k_proj: Resident,
    k_norm: DeviceBuffer,
    v_proj: Resident,
    k_proj_ctx: Resident,
    k_norm_ctx: DeviceBuffer,
    v_proj_ctx: Resident,
    o_proj: Resident,
    gate_proj: Resident,
    up_proj: Resident,
    down_proj: Resident,
}

impl DeviceMtpLayer {
    fn aux_byte_len(&self) -> usize {
        self.dflare_norm.byte_len()
            + self.input_layernorm.byte_len()
            + self.post_attention_layernorm.byte_len()
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.k_norm_ctx.byte_len()
    }
}

/// Device-resident weights for the MTP RNN-hidden Markov head (`markov_w1_dev`
/// is uploaded when VRAM allows alongside target weights).
struct DeviceMtpMarkov {
    dflare_norm: DeviceBuffer,
    markov_w1: Weight,
    markov_w1_dev: Option<Resident>,
    rnn_proj_weight: Resident,
    rnn_proj_bias: DeviceBuffer,
    hidden_out_weight: Resident,
    hidden_out_bias: DeviceBuffer,
}

impl DeviceMtpMarkov {
    fn aux_byte_len(&self) -> usize {
        self.dflare_norm.byte_len()
            + self.rnn_proj_bias.byte_len()
            + self.hidden_out_bias.byte_len()
    }
}

/// Reusable device scratch for MTP injection (up to `MTP_TAP_CAP` rows) and
/// block drafting (up to `block_size` rows).
struct MtpScratch {
    // Injection buffers (cap = MTP_TAP_CAP).
    mix: DeviceBuffer,
    ctx: DeviceBuffer,
    k_ctx: DeviceBuffer,
    k_ctx_norm: DeviceBuffer,
    v_ctx: DeviceBuffer,
    // Block drafting buffers (cap = block_size).
    h: DeviceBuffer,
    h_tmp: DeviceBuffer,
    h_out: DeviceBuffer,
    normed: DeviceBuffer,
    q: DeviceBuffer,
    q_normed: DeviceBuffer,
    k_blk: DeviceBuffer,
    k_normed: DeviceBuffer,
    v_blk: DeviceBuffer,
    attn_out: DeviceBuffer,
    proj: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    act: DeviceBuffer,
    // Markov RNN buffers (1 row).
    w1_row: DeviceBuffer,
    state: DeviceBuffer,
    joint_in: DeviceBuffer,
    joint: DeviceBuffer,
    markov_out: DeviceBuffer,
    delta_h: DeviceBuffer,
    h_adj: DeviceBuffer,
    draft_tokens: DeviceBuffer,
    // Batched GEMM scratch (sized for max(MTP_TAP_CAP, block_size) rows).
    gemm: GemmScratch,
    // Matvec activation scratch (sized for widest 1-row Markov/unembed input).
    bf16_act: DeviceBuffer,
    x_quant: DeviceBuffer,
    x_scale: DeviceBuffer,
    // Ring buffer of f_rnn[pos]: [(block_size + 1) * hidden].
    f_rnn_ring: DeviceBuffer,
}

impl MtpScratch {
    fn planned_bytes(cfg: &MtpConfig) -> usize {
        let cap = MTP_TAP_CAP.max(cfg.block_size);
        let b = cfg.block_size;
        let h = cfg.hidden_size;
        let q = cfg.q_dim();
        let kv = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let rank = cfg.markov_rank;
        let joint_in_w = 2 * rank + 2 * h;
        let gemm_widest = h.max(q).max(inter);
        let gemm_blocks = gemm_widest.div_ceil(32);
        let matvec_widest = joint_in_w.max(h);
        let matvec_blocks = matvec_widest.div_ceil(32);

        let f32_elems = cap * h * 2 // mix, ctx
            + cap * kv * 3 // k_ctx, k_ctx_norm, v_ctx
            + b * h * 5 // h, h_out, normed, proj, (h_tmp is 1*h counted below)
            - (b - 1) * h // h_tmp is only 1*h
            + b * q * 3 // q, q_normed, attn_out
            + b * kv * 3 // k_blk, k_normed, v_blk
            + b * inter * 3 // gate, up, act
            + rank // w1_row
            + rank // state
            + joint_in_w // joint_in
            + 3 * rank // joint
            + rank // markov_out
            + h * 2 // delta_h, h_adj
            + (b + 1) * h // f_rnn_ring
            + cap * gemm_blocks * 2 // xsc, xsc2
            + matvec_blocks; // x_scale
        let bf16_elems = cap * gemm_widest + matvec_widest;
        let i8_elems = cap * gemm_blocks * 32 * 2 + matvec_blocks * 32;
        let i32_elems = b; // draft_tokens
        f32_elems * 4 + bf16_elems * 2 + i8_elems + i32_elems * 4
    }

    fn new(cuda: &Cuda, cfg: &MtpConfig) -> Result<Self, DeviceError> {
        let cap = MTP_TAP_CAP.max(cfg.block_size);
        let b = cfg.block_size;
        let h = cfg.hidden_size;
        let q = cfg.q_dim();
        let kv = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let rank = cfg.markov_rank;
        let joint_in_w = 2 * rank + 2 * h;
        let gemm_widest = h.max(q).max(inter);
        let gemm_blocks = gemm_widest.div_ceil(32);
        let matvec_widest = joint_in_w.max(h);
        let matvec_blocks = matvec_widest.div_ceil(32);

        let gemm = GemmScratch {
            bf16: vec![cuda.alloc_bf16(cap * gemm_widest)?],
            xq: cuda.alloc_i8(cap * gemm_blocks * 32)?,
            xsc: cuda.alloc_f32(cap * gemm_blocks)?,
            xq2: cuda.alloc_i8(cap * gemm_blocks * 32)?,
            xsc2: cuda.alloc_f32(cap * gemm_blocks)?,
            reuse: Default::default(),
        };

        Ok(Self {
            mix: cuda.alloc_f32(cap * h)?,
            ctx: cuda.alloc_f32(cap * h)?,
            k_ctx: cuda.alloc_f32(cap * kv)?,
            k_ctx_norm: cuda.alloc_f32(cap * kv)?,
            v_ctx: cuda.alloc_f32(cap * kv)?,
            h: cuda.alloc_f32(b * h)?,
            h_tmp: cuda.alloc_f32(h)?,
            h_out: cuda.alloc_f32(b * h)?,
            normed: cuda.alloc_f32(b * h)?,
            q: cuda.alloc_f32(b * q)?,
            q_normed: cuda.alloc_f32(b * q)?,
            k_blk: cuda.alloc_f32(b * kv)?,
            k_normed: cuda.alloc_f32(b * kv)?,
            v_blk: cuda.alloc_f32(b * kv)?,
            attn_out: cuda.alloc_f32(b * q)?,
            proj: cuda.alloc_f32(b * h)?,
            gate: cuda.alloc_f32(b * inter)?,
            up: cuda.alloc_f32(b * inter)?,
            act: cuda.alloc_f32(b * inter)?,
            state: cuda.alloc_f32(rank)?,
            w1_row: cuda.alloc_f32(rank)?,
            joint_in: cuda.alloc_f32(joint_in_w)?,
            joint: cuda.alloc_f32(3 * rank)?,
            markov_out: cuda.alloc_f32(rank)?,
            delta_h: cuda.alloc_f32(h)?,
            h_adj: cuda.alloc_f32(h)?,
            draft_tokens: cuda.alloc_i32(b)?,
            gemm,
            bf16_act: cuda.alloc_bf16(matvec_widest)?,
            x_quant: cuda.alloc_i8(matvec_blocks * 32)?,
            x_scale: cuda.alloc_f32(matvec_blocks)?,
            f_rnn_ring: cuda.alloc_f32((b + 1) * h)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.mix.byte_len()
            + self.ctx.byte_len()
            + self.k_ctx.byte_len()
            + self.k_ctx_norm.byte_len()
            + self.v_ctx.byte_len()
            + self.h.byte_len()
            + self.h_tmp.byte_len()
            + self.h_out.byte_len()
            + self.normed.byte_len()
            + self.q.byte_len()
            + self.q_normed.byte_len()
            + self.k_blk.byte_len()
            + self.k_normed.byte_len()
            + self.v_blk.byte_len()
            + self.attn_out.byte_len()
            + self.proj.byte_len()
            + self.gate.byte_len()
            + self.up.byte_len()
            + self.act.byte_len()
            + self.w1_row.byte_len()
            + self.state.byte_len()
            + self.joint_in.byte_len()
            + self.joint.byte_len()
            + self.markov_out.byte_len()
            + self.delta_h.byte_len()
            + self.h_adj.byte_len()
            + self.draft_tokens.byte_len()
            + self
                .gemm
                .bf16
                .iter()
                .map(DeviceBuffer::byte_len)
                .sum::<usize>()
            + self.gemm.xq.byte_len()
            + self.gemm.xsc.byte_len()
            + self.gemm.xq2.byte_len()
            + self.gemm.xsc2.byte_len()
            + self.bf16_act.byte_len()
            + self.x_quant.byte_len()
            + self.x_scale.byte_len()
            + self.f_rnn_ring.byte_len()
    }
}

/// Validates that every on-device MTP matrix uses a device-supported dtype.
pub(super) fn validate_mtp_weights(weights: &TapDrafterWeights) -> Result<(), DeviceError> {
    for layer in &weights.layers {
        for (w, label) in [
            (&layer.q_proj, "q_proj"),
            (&layer.k_proj, "k_proj"),
            (&layer.v_proj, "v_proj"),
            (&layer.k_proj_ctx, "k_proj_ctx"),
            (&layer.v_proj_ctx, "v_proj_ctx"),
            (&layer.o_proj, "o_proj"),
            (&layer.gate_proj, "gate_proj"),
            (&layer.up_proj, "up_proj"),
            (&layer.down_proj, "down_proj"),
        ] {
            require_device_weight(w, &format!("mtp.layers.{}.{label}", layer.index))?;
        }
    }
    require_device_weight(&weights.markov.rnn_proj_weight, "mtp.markov_head.rnn_proj")?;
    require_device_weight(
        &weights.markov.hidden_out_weight,
        "mtp.markov_head.hidden_out",
    )?;
    Ok(())
}

/// Accounts for all device-resident MTP matrices (including `markov_w1` when resident).
pub(super) fn account_mtp_matrices(
    weights: &TapDrafterWeights,
    resident_markov_w1: bool,
    seen: &mut HashMap<(usize, usize, u8), usize>,
    total: &mut usize,
) -> Result<(), DeviceError> {
    for layer in &weights.layers {
        for w in [
            &layer.q_proj,
            &layer.k_proj,
            &layer.v_proj,
            &layer.k_proj_ctx,
            &layer.v_proj_ctx,
            &layer.o_proj,
            &layer.gate_proj,
            &layer.up_proj,
            &layer.down_proj,
        ] {
            account_weight(w, seen, total)?;
        }
    }
    if resident_markov_w1 {
        account_weight(&weights.markov.markov_w1, seen, total)?;
    }
    account_weight(&weights.markov.rnn_proj_weight, seen, total)?;
    account_weight(&weights.markov.hidden_out_weight, seen, total)?;
    Ok(())
}

/// Planned aux bytes & tensor count for MTP norms, biases, fuse weights, mask embed, and RoPE table.
pub(super) fn planned_mtp_aux_bytes(weights: &TapDrafterWeights) -> (usize, usize) {
    let cfg = &weights.config;
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let rank = cfg.markov_rank;
    let taps = cfg.target_layer_ids.len();

    let mut bytes = 0usize;
    let mut count = 0usize;
    let mut add = |elems: usize, elem_bytes: usize| {
        bytes += elems * elem_bytes;
        count += 1;
    };
    for _ in 0..=cfg.num_hidden_layers {
        add(taps, 4); // fuse_alpha[r]
    }
    add(h, 4); // mask_embed
    add(h, 4); // norm
    add(hd / 2, 8); // inv_freq f64
    for _ in 0..cfg.num_hidden_layers {
        add(h, 4); // dflare_norm
        add(h, 4); // input_layernorm
        add(h, 4); // post_attention_layernorm
        add(hd, 4); // q_norm
        add(hd, 4); // k_norm
        add(hd, 4); // k_norm_ctx
    }
    add(h, 4); // markov dflare_norm
    add(3 * rank, 4); // rnn_proj_bias
    add(h, 4); // hidden_out_bias
    (bytes, count)
}

/// Planned scratch bytes for `MtpScratch`.
pub(super) fn planned_mtp_scratch_bytes(cfg: &MtpConfig) -> usize {
    MtpScratch::planned_bytes(cfg)
}

fn mtp_layer_cache_len(
    layer: &TapDrafterLayerWeights,
    max_context: usize,
    block_size: usize,
) -> usize {
    let floor = max_context.max(block_size);
    if layer.is_local && layer.sliding_window > 0 {
        (layer.sliding_window + block_size).min(floor)
    } else {
        floor
    }
}

/// Planned MTP F16 KV cache bytes (rounded per buffer to `granule`).
pub(super) fn planned_mtp_kv_rounded(
    weights: &TapDrafterWeights,
    max_context: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("mtp kv", "allocation size overflows usize");
    let kv_dim = weights.config.kv_dim();
    let block_size = weights.config.block_size;
    let mut total = 0usize;
    for layer in &weights.layers {
        let len = mtp_layer_cache_len(layer, max_context, block_size);
        let one_side = len
            .checked_mul(kv_dim)
            .and_then(|e| e.checked_mul(2))
            .ok_or_else(overflow)?;
        let rounded = one_side
            .div_ceil(granule)
            .checked_mul(granule)
            .ok_or_else(overflow)?;
        total = total
            .checked_add(rounded.checked_mul(2).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
    }
    Ok(total)
}

/// Context-independent uploaded MTP drafter state, awaiting KV cache allocation.
pub(super) struct MtpStatic {
    config: MtpConfig,
    draft_tokens: usize,
    fuse_alpha: Vec<DeviceBuffer>,
    mask_embed: DeviceBuffer,
    norm: DeviceBuffer,
    inv_freq: DeviceBuffer,
    layers: Vec<DeviceMtpLayer>,
    markov: DeviceMtpMarkov,
    scratch: MtpScratch,
}

impl MtpStatic {
    pub(super) fn build(
        cuda: &Cuda,
        weights: &TapDrafterWeights,
        draft_tokens: usize,
        device_markov_w1: bool,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let cfg = &weights.config;
        let mut fuse_alpha = Vec::with_capacity(weights.fuse_alpha.len());
        for row in &weights.fuse_alpha {
            fuse_alpha.push(cuda.alloc_from(row)?);
        }
        let mask_embed = upload_values(cuda, &weights.mask_embed)?;
        let norm = upload_values(cuda, &weights.norm)?;
        let half = cfg.head_dim / 2;
        let inv_freq_host: Vec<f64> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64))
            .collect();
        let inv_freq = cuda.alloc_from_f64(&inv_freq_host)?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            layers.push(DeviceMtpLayer {
                is_local: layer.is_local,
                sliding_window: layer.sliding_window,
                dflare_norm: upload_values(cuda, &layer.dflare_norm)?,
                input_layernorm: upload_values(cuda, &layer.input_layernorm)?,
                post_attention_layernorm: upload_values(cuda, &layer.post_attention_layernorm)?,
                q_proj: upload_weight(cuda, &layer.q_proj, cache)?,
                q_norm: upload_values(cuda, &layer.q_norm)?,
                k_proj: upload_weight(cuda, &layer.k_proj, cache)?,
                k_norm: upload_values(cuda, &layer.k_norm)?,
                v_proj: upload_weight(cuda, &layer.v_proj, cache)?,
                k_proj_ctx: upload_weight(cuda, &layer.k_proj_ctx, cache)?,
                k_norm_ctx: upload_values(cuda, &layer.k_norm_ctx)?,
                v_proj_ctx: upload_weight(cuda, &layer.v_proj_ctx, cache)?,
                o_proj: upload_weight(cuda, &layer.o_proj, cache)?,
                gate_proj: upload_weight(cuda, &layer.gate_proj, cache)?,
                up_proj: upload_weight(cuda, &layer.up_proj, cache)?,
                down_proj: upload_weight(cuda, &layer.down_proj, cache)?,
            });
        }

        let markov = DeviceMtpMarkov {
            dflare_norm: upload_values(cuda, &weights.markov.dflare_norm)?,
            markov_w1: weights.markov.markov_w1.clone(),
            markov_w1_dev: if device_markov_w1 {
                Some(upload_weight(cuda, &weights.markov.markov_w1, cache)?)
            } else {
                None
            },
            rnn_proj_weight: upload_weight(cuda, &weights.markov.rnn_proj_weight, cache)?,
            rnn_proj_bias: upload_values(cuda, &weights.markov.rnn_proj_bias)?,
            hidden_out_weight: upload_weight(cuda, &weights.markov.hidden_out_weight, cache)?,
            hidden_out_bias: upload_values(cuda, &weights.markov.hidden_out_bias)?,
        };

        let scratch = MtpScratch::new(cuda, cfg)?;
        Ok(Self {
            config: cfg.clone(),
            draft_tokens,
            fuse_alpha,
            mask_embed,
            norm,
            inv_freq,
            layers,
            markov,
            scratch,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.fuse_alpha
            .iter()
            .map(DeviceBuffer::byte_len)
            .sum::<usize>()
            + self.mask_embed.byte_len()
            + self.norm.byte_len()
            + self.inv_freq.byte_len()
            + self
                .layers
                .iter()
                .map(DeviceMtpLayer::aux_byte_len)
                .sum::<usize>()
            + self.markov.aux_byte_len()
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        self.scratch.byte_len()
    }

    pub(super) fn with_kv(
        self,
        cuda: &Cuda,
        max_context: usize,
        draft_graphs_enabled: bool,
    ) -> Result<DeviceTapDrafter, DeviceError> {
        let kv_dim = self.config.kv_dim();
        let block_size = self.config.block_size;
        let floor = max_context.max(block_size);
        let mut kv = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let cache_len = if layer.is_local && layer.sliding_window > 0 {
                (layer.sliding_window + block_size).min(floor)
            } else {
                floor
            };
            let elems = cache_len * kv_dim;
            kv.push(MtpLayerKv {
                k: cuda.alloc_f16(elems)?,
                v: cuda.alloc_f16(elems)?,
                cache_len,
            });
        }
        let rank = self.config.markov_rank;
        let hidden = self.config.hidden_size;
        Ok(DeviceTapDrafter {
            config: self.config,
            draft_tokens: self.draft_tokens,
            fuse_alpha: self.fuse_alpha,
            mask_embed: self.mask_embed,
            norm: self.norm,
            inv_freq: self.inv_freq,
            layers: self.layers,
            markov: self.markov,
            kv,
            scratch: self.scratch,
            host_anchor_row: vec![0.0f32; hidden],
            host_w1_row: vec![0.0f32; rank],
            position: 0,
            enabled: true,
            draft_graphs_enabled,
            draft_warmed: HashSet::new(),
            draft_execs: HashMap::new(),
            draft_stats: GraphStats::default(),
        })
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct MtpDraftGraphKey {
    n_draft: usize,
    resident_embed: bool,
    has_embed_norm: bool,
    scale_logits: bool,
    mode: Int8Decode,
    target_output_addr: usize,
}

pub(super) struct MtpCheckpoint {
    position: usize,
    f_rnn_ring: Vec<u8>,
    local_kv: Vec<(usize, Vec<u8>, Vec<u8>)>,
}

/// Complete on-device tap drafter.
pub(super) struct DeviceTapDrafter {
    config: MtpConfig,
    draft_tokens: usize,
    fuse_alpha: Vec<DeviceBuffer>,
    mask_embed: DeviceBuffer,
    norm: DeviceBuffer,
    inv_freq: DeviceBuffer,
    layers: Vec<DeviceMtpLayer>,
    markov: DeviceMtpMarkov,
    kv: Vec<MtpLayerKv>,
    scratch: MtpScratch,
    host_anchor_row: Vec<f32>,
    host_w1_row: Vec<f32>,
    position: usize,
    enabled: bool,
    draft_graphs_enabled: bool,
    draft_warmed: HashSet<MtpDraftGraphKey>,
    draft_execs: HashMap<MtpDraftGraphKey, CudaGraphExec>,
    draft_stats: GraphStats,
}

impl DeviceTapDrafter {
    pub(super) fn config(&self) -> &MtpConfig {
        &self.config
    }

    pub(super) fn draft_tokens(&self) -> usize {
        self.draft_tokens
    }

    pub(super) fn position(&self) -> usize {
        self.position
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(test)]
    pub(super) fn draft_graph_stats(&self) -> &GraphStats {
        &self.draft_stats
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub(super) fn kv_byte_len(&self) -> usize {
        self.kv.iter().map(MtpLayerKv::byte_len).sum()
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.position = 0;
        scale_f32_in_place(cuda, &mut self.scratch.f_rnn_ring, 0.0)?;
        Ok(())
    }

    pub(super) fn truncate(&mut self, pos: usize) {
        if pos < self.position {
            self.position = pos;
        }
    }

    pub(super) fn checkpoint_async(&self, cuda: &Cuda) -> Result<MtpCheckpoint, DeviceError> {
        let f_rnn_ring = self.scratch.f_rnn_ring.snapshot_bytes_async(cuda)?;
        let mut local_kv = Vec::new();
        for (i, (layer, kv)) in self.layers.iter().zip(&self.kv).enumerate() {
            if layer.is_local && layer.sliding_window > 0 {
                local_kv.push((
                    i,
                    kv.k.snapshot_bytes_async(cuda)?,
                    kv.v.snapshot_bytes_async(cuda)?,
                ));
            }
        }
        Ok(MtpCheckpoint {
            position: self.position,
            f_rnn_ring,
            local_kv,
        })
    }

    pub(super) fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        ckpt: &MtpCheckpoint,
    ) -> Result<(), DeviceError> {
        self.position = ckpt.position;
        self.scratch
            .f_rnn_ring
            .upload_bytes_at(cuda, 0, &ckpt.f_rnn_ring)?;
        for (i, k, v) in &ckpt.local_kv {
            self.kv[*i].k.upload_bytes_at(cuda, 0, k)?;
            self.kv[*i].v.upload_bytes_at(cuda, 0, v)?;
        }
        Ok(())
    }

    /// Injects `n` target positions starting at `start_pos` directly from the
    /// on-device target hidden-state taps buffer `[num_taps, tap_cap, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject_from_taps(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mma_terms: MmaTerms,
        taps_buf: &DeviceBuffer,
        tap_cap: usize,
        start_pos: usize,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if start_pos != self.position {
            return Err(shape(
                "mtp inject",
                format!("expected start_pos {}, got {start_pos}", self.position),
            ));
        }
        let hidden = self.config.hidden_size;
        let kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let kv_dim = self.config.kv_dim();
        let eps = self.config.rms_norm_eps;
        let num_taps = self.config.target_layer_ids.len();
        let num_layers = self.config.num_hidden_layers;
        let ring_len = self.config.block_size + 1;
        let gemm = Gemm::new(cuda, blas, mma_terms);

        // 1. Markov head context vector f_rnn (row `num_layers` of fuse_alpha).
        mtp_mix_taps(
            cuda,
            &mut self.scratch.mix,
            taps_buf,
            &self.fuse_alpha[num_layers],
            num_taps,
            tap_cap,
            n,
            hidden,
        )?;
        rmsnorm_rows(
            cuda,
            &mut self.scratch.ctx,
            &self.scratch.mix,
            &self.markov.dflare_norm,
            eps,
            hidden,
            n,
        )?;
        let first_keep = n.saturating_sub(ring_len);
        for row in first_keep..n {
            let slot = (start_pos + row) % ring_len;
            copy_d2d(
                cuda,
                &self.scratch.f_rnn_ring,
                slot * hidden,
                &self.scratch.ctx,
                row * hidden,
                hidden,
            )?;
        }

        // 2. Per-layer fused context K/V -> k_norm_ctx -> RoPE -> F16 ring store.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            mtp_mix_taps(
                cuda,
                &mut self.scratch.mix,
                taps_buf,
                &self.fuse_alpha[layer_idx],
                num_taps,
                tap_cap,
                n,
                hidden,
            )?;
            rmsnorm_rows(
                cuda,
                &mut self.scratch.ctx,
                &self.scratch.mix,
                &layer.dflare_norm,
                eps,
                hidden,
                n,
            )?;
            gemm.project(
                Op::QkvProj,
                &mut self.scratch.gemm,
                &layer.k_proj_ctx,
                &self.scratch.ctx,
                &mut self.scratch.k_ctx,
                n,
            )?;
            gemm.project(
                Op::QkvProj,
                &mut self.scratch.gemm,
                &layer.v_proj_ctx,
                &self.scratch.ctx,
                &mut self.scratch.v_ctx,
                n,
            )?;
            rmsnorm_rows(
                cuda,
                &mut self.scratch.k_ctx_norm,
                &self.scratch.k_ctx,
                &layer.k_norm_ctx,
                eps,
                head_dim,
                n * kv_heads,
            )?;
            apply_rope_rows(
                cuda,
                &mut self.scratch.k_ctx_norm,
                &self.inv_freq,
                start_pos as i32,
                1.0,
                head_dim,
                head_dim / 2,
                kv_heads,
                n,
            )?;

            let kv = &mut self.kv[layer_idx];
            // Chunk by kv.cache_len if a small-window synthetic test injects > cache_len rows.
            let mut row0 = 0usize;
            while row0 < n {
                let row1 = (row0 + kv.cache_len).min(n);
                store_kv_f16_rows(
                    cuda,
                    &mut kv.k,
                    &mut kv.v,
                    &self.scratch.k_ctx_norm,
                    &self.scratch.v_ctx,
                    start_pos,
                    row0,
                    row1,
                    kv_dim,
                    kv.cache_len,
                )?;
                row0 = row1;
            }
        }

        self.position = start_pos + n;
        Ok(())
    }

    /// Drafts `n_draft` tokens (`1..=block_size - 1`) following `anchor` on GPU,
    /// leaving `self.position` unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_block(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mma_terms: MmaTerms,
        int8_decode: Int8Decode,
        step_meta: &DeviceBuffer,
        anchor: u32,
        n_draft: usize,
        target_embedding: &Weight,
        target_resident_embedding: Option<&Resident>,
        target_embed_norm: Option<&DeviceBuffer>,
        target_rms_eps: f32,
        embedding_multiplier: f32,
        mu_p_scale: f32,
        target_output: &Resident,
        lm_head_multiplier: f32,
        final_logit_softcap: f32,
        keep_vocab: usize,
        target_logits: &mut DeviceBuffer,
        target_argmax: &mut DeviceBuffer,
        target_host_logits: &mut [f32],
        return_logits: bool,
        mut sample_draft: Option<DraftSampler<'_>>,
    ) -> Result<(Vec<i32>, Vec<Vec<f32>>), DeviceError> {
        let max_draft = self.config.block_size.saturating_sub(1);
        if n_draft == 0 || n_draft > max_draft {
            return Err(shape(
                "mtp draft",
                format!("n_draft {n_draft} outside 1..={max_draft}"),
            ));
        }
        let pos = self.position;
        if pos == 0 {
            return Err(shape(
                "mtp draft",
                "cannot draft before any target token is injected",
            ));
        }

        let b = n_draft + 1;
        let hidden = self.config.hidden_size;
        let rank = self.config.markov_rank;
        let ring_len = self.config.block_size + 1;
        let emb_mult = if embedding_multiplier == 0.0 {
            1.0
        } else {
            embedding_multiplier
        };
        let lm_scale = branch_scale(lm_head_multiplier);
        let sync_free_greedy =
            sample_draft.is_none() && !return_logits && self.markov.markov_w1_dev.is_some();

        // When sync-free greedy drafting runs with CUDA graphs enabled, capture
        // the entire 3-layer block + Markov RNN loop + LM head + argmax pass
        // once per shape, reading `anchor` and `pos` from `step_meta`.
        if sync_free_greedy && self.draft_graphs_enabled {
            upload_step_meta(cuda, step_meta, anchor, pos, pos)?;
            if target_resident_embedding.is_none() {
                host_embedding_row(target_embedding, anchor, &mut self.host_anchor_row)?;
                if emb_mult != 1.0 {
                    for v in &mut self.host_anchor_row {
                        *v *= emb_mult;
                    }
                }
                if mu_p_scale != 1.0 {
                    for v in &mut self.host_anchor_row {
                        *v *= mu_p_scale;
                    }
                }
                let dst = if target_embed_norm.is_some() {
                    &mut self.scratch.h_tmp
                } else {
                    &mut self.scratch.h
                };
                dst.upload_f32_at(cuda, 0, &self.host_anchor_row)?;
            }

            let scale_logits = lm_scale != 1.0 && lm_scale < 0.0;
            let key = MtpDraftGraphKey {
                n_draft,
                resident_embed: target_resident_embedding.is_some(),
                has_embed_norm: target_embed_norm.is_some(),
                scale_logits,
                mode: int8_decode,
                target_output_addr: target_output.buffers.primary.address(),
            };
            let Self {
                config,
                mask_embed,
                norm,
                inv_freq,
                layers,
                markov,
                kv,
                scratch,
                draft_graphs_enabled,
                draft_warmed,
                draft_execs,
                draft_stats,
                ..
            } = self;
            let w1_dev = markov
                .markov_w1_dev
                .as_ref()
                .expect("sync_free_greedy requires device markov_w1");
            let gemm = Gemm::new(cuda, blas, mma_terms);
            let warmed = draft_warmed.contains(&key);
            GraphCache::capture_or_launch_stateful(
                draft_graphs_enabled,
                warmed,
                || {
                    draft_warmed.insert(key);
                },
                key,
                draft_execs,
                |execs, k| execs.get(k),
                |execs, k, exec| {
                    execs.insert(k, exec);
                },
                draft_stats,
                cuda,
                "mtp_draft",
                |cuda| {
                    scratch.gemm.reuse = Default::default();

                    if let Some(table) = target_resident_embedding {
                        if let Some(enorm) = target_embed_norm {
                            super::gather_embedding_row_dev(
                                cuda,
                                table,
                                step_meta,
                                &mut scratch.h_tmp,
                                emb_mult,
                                mu_p_scale,
                            )?;
                            rmsnorm_rows(
                                cuda,
                                &mut scratch.h,
                                &scratch.h_tmp,
                                enorm,
                                target_rms_eps,
                                hidden,
                                1,
                            )?;
                        } else {
                            super::gather_embedding_row_dev(
                                cuda,
                                table,
                                step_meta,
                                &mut scratch.h,
                                emb_mult,
                                mu_p_scale,
                            )?;
                        }
                    } else if let Some(enorm) = target_embed_norm {
                        rmsnorm_rows(
                            cuda,
                            &mut scratch.h,
                            &scratch.h_tmp,
                            enorm,
                            target_rms_eps,
                            hidden,
                            1,
                        )?;
                    }
                    run_mtp_layers(
                        cuda,
                        &gemm,
                        config,
                        mask_embed,
                        norm,
                        inv_freq,
                        layers,
                        kv,
                        scratch,
                        b,
                        pos,
                        Some(step_meta),
                    )?;
                    scale_f32_in_place(cuda, &mut scratch.state, 0.0)?;
                    mtp_copy_f_rnn_dev(
                        cuda,
                        &mut scratch.joint_in,
                        2 * rank + hidden,
                        &scratch.f_rnn_ring,
                        step_meta,
                        1,
                        ring_len,
                        hidden,
                    )?;

                    for i in 1..b {
                        let slot: &DeviceBuffer = if i == 1 { step_meta } else { &*target_argmax };
                        super::gather_embedding_row_dev(
                            cuda,
                            w1_dev,
                            slot,
                            &mut scratch.w1_row,
                            1.0,
                            1.0,
                        )?;
                        copy_d2d(cuda, &scratch.joint_in, rank, &scratch.w1_row, 0, rank)?;
                        run_mtp_markov_slot(
                            cuda,
                            blas,
                            int8_decode,
                            markov,
                            scratch,
                            target_output,
                            target_logits,
                            i,
                            rank,
                            hidden,
                        )?;
                        if scale_logits {
                            scale_f32_in_place(cuda, target_logits, lm_scale)?;
                        }
                        argmax_into_n(cuda, target_logits, keep_vocab, target_argmax)?;
                        scratch.draft_tokens.copy_device_range(
                            cuda,
                            &scratch.draft_tokens,
                            i - 1,
                            target_argmax,
                            0,
                            1,
                        )?;
                    }
                    Ok(())
                },
            )?;
            let mut drafted = vec![0i32; n_draft];
            self.scratch
                .draft_tokens
                .download_i32_prefix(cuda, &mut drafted)?;
            return Ok((drafted, Vec::new()));
        }

        let gemm = Gemm::new(cuda, blas, mma_terms);

        // 1. Build block input: slot 0 = target embed_norm(embed[anchor]), slots 1..B = mask_embed.
        if let Some(table) = target_resident_embedding {
            if let Some(enorm) = target_embed_norm {
                super::gather_embedding_row(
                    cuda,
                    table,
                    anchor as usize,
                    &mut self.scratch.h_tmp,
                    emb_mult,
                    mu_p_scale,
                )?;
                rmsnorm_rows(
                    cuda,
                    &mut self.scratch.h,
                    &self.scratch.h_tmp,
                    enorm,
                    target_rms_eps,
                    hidden,
                    1,
                )?;
            } else {
                super::gather_embedding_row(
                    cuda,
                    table,
                    anchor as usize,
                    &mut self.scratch.h,
                    emb_mult,
                    mu_p_scale,
                )?;
            }
        } else {
            host_embedding_row(target_embedding, anchor, &mut self.host_anchor_row)?;
            if emb_mult != 1.0 {
                for v in &mut self.host_anchor_row {
                    *v *= emb_mult;
                }
            }
            if mu_p_scale != 1.0 {
                for v in &mut self.host_anchor_row {
                    *v *= mu_p_scale;
                }
            }
            if let Some(enorm) = target_embed_norm {
                self.scratch
                    .h_tmp
                    .upload_f32_at(cuda, 0, &self.host_anchor_row)?;
                rmsnorm_rows(
                    cuda,
                    &mut self.scratch.h,
                    &self.scratch.h_tmp,
                    enorm,
                    target_rms_eps,
                    hidden,
                    1,
                )?;
            } else {
                self.scratch
                    .h
                    .upload_f32_at(cuda, 0, &self.host_anchor_row)?;
            }
        }
        run_mtp_layers(
            cuda,
            &gemm,
            &self.config,
            &self.mask_embed,
            &self.norm,
            &self.inv_freq,
            &self.layers,
            &self.kv,
            &mut self.scratch,
            b,
            pos,
            None,
        )?;

        // 4. Sequential RNN-hidden Markov head over slots i = 1..B.
        let f_ctx_slot = (pos - 1) % ring_len;
        scale_f32_in_place(cuda, &mut self.scratch.state, 0.0)?;
        // Copy f_rnn[pos - 1] once into joint_in[2*rank + hidden ..].
        copy_d2d(
            cuda,
            &self.scratch.joint_in,
            2 * rank + hidden,
            &self.scratch.f_rnn_ring,
            f_ctx_slot * hidden,
            hidden,
        )?;

        let mut prev_tok = anchor;
        let mut drafted = Vec::with_capacity(n_draft);
        let mut all_logits = Vec::with_capacity(if return_logits { n_draft } else { 0 });

        for i in 1..b {
            match (sync_free_greedy, &self.markov.markov_w1_dev) {
                (true, Some(w1_dev)) => {
                    if i == 1 {
                        super::gather_embedding_row(
                            cuda,
                            w1_dev,
                            anchor as usize,
                            &mut self.scratch.w1_row,
                            1.0,
                            1.0,
                        )?;
                    } else {
                        super::gather_embedding_row_dev(
                            cuda,
                            w1_dev,
                            target_argmax,
                            &mut self.scratch.w1_row,
                            1.0,
                            1.0,
                        )?;
                    }
                    copy_d2d(
                        cuda,
                        &self.scratch.joint_in,
                        rank,
                        &self.scratch.w1_row,
                        0,
                        rank,
                    )?;
                }
                (false, Some(w1_dev)) => {
                    super::gather_embedding_row(
                        cuda,
                        w1_dev,
                        prev_tok as usize,
                        &mut self.scratch.w1_row,
                        1.0,
                        1.0,
                    )?;
                    copy_d2d(
                        cuda,
                        &self.scratch.joint_in,
                        rank,
                        &self.scratch.w1_row,
                        0,
                        rank,
                    )?;
                }
                (_, None) => {
                    host_embedding_row(&self.markov.markov_w1, prev_tok, &mut self.host_w1_row)?;
                    self.scratch
                        .joint_in
                        .upload_f32_at(cuda, rank, &self.host_w1_row)?;
                }
            }
            run_mtp_markov_slot(
                cuda,
                blas,
                int8_decode,
                &self.markov,
                &mut self.scratch,
                target_output,
                target_logits,
                i,
                rank,
                hidden,
            )?;
            if lm_scale != 1.0 && (!sync_free_greedy || lm_scale < 0.0) {
                scale_f32_in_place(cuda, target_logits, lm_scale)?;
            }

            if sync_free_greedy {
                argmax_into_n(cuda, target_logits, keep_vocab, target_argmax)?;
                self.scratch.draft_tokens.copy_device_range(
                    cuda,
                    &self.scratch.draft_tokens,
                    i - 1,
                    target_argmax,
                    0,
                    1,
                )?;
            } else if sample_draft.is_some() || return_logits {
                if final_logit_softcap > 0.0 {
                    logit_softcap(cuda, target_logits, final_logit_softcap)?;
                }
                target_logits.download(cuda, target_host_logits)?;
                let row = &mut target_host_logits[..keep_vocab];
                if return_logits {
                    all_logits.push(row.to_vec());
                }
                let next_tok = match sample_draft.as_deref_mut() {
                    Some(sample) => sample(row).max(0) as u32,
                    None => row
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map_or(0, |(idx, _)| idx) as u32,
                };
                drafted.push(next_tok as i32);
                prev_tok = next_tok;
            } else {
                // Softcap (30 * tanh(x/30)) is strictly monotonic, so argmax is identical.
                argmax_into_n(cuda, target_logits, keep_vocab, target_argmax)?;
                let mut idx = [0i32; 1];
                target_argmax.download_i32(cuda, &mut idx)?;
                let next_tok = idx[0].max(0) as u32;
                drafted.push(next_tok as i32);
                prev_tok = next_tok;
            }
        }
        if sync_free_greedy {
            drafted.resize(n_draft, 0);
            self.scratch
                .draft_tokens
                .download_i32_prefix(cuda, &mut drafted)?;
        }

        Ok((drafted, all_logits))
    }
}

/// Copies `mask_embed` into block slots `1..b`, executes the MTP transformer
/// layers, and applies the final RMSNorm into `scratch.h_out`. When
/// `step_meta` is `Some`, RoPE and block attention read `pos` from slot 1 on
/// device so the sequence captures into a position-independent CUDA graph.
#[allow(clippy::too_many_arguments)]
fn run_mtp_layers(
    cuda: &Cuda,
    gemm: &Gemm<'_>,
    config: &MtpConfig,
    mask_embed: &DeviceBuffer,
    norm: &DeviceBuffer,
    inv_freq: &DeviceBuffer,
    layers: &[DeviceMtpLayer],
    kv: &[MtpLayerKv],
    scratch: &mut MtpScratch,
    b: usize,
    pos: usize,
    step_meta: Option<&DeviceBuffer>,
) -> Result<(), DeviceError> {
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let kv_dim = config.kv_dim();
    let inter = config.intermediate_size;
    let eps = config.rms_norm_eps;
    let scale = 1.0 / (head_dim as f32).sqrt();

    for s in 1..b {
        copy_d2d(cuda, &scratch.h, s * hidden, mask_embed, 0, hidden)?;
    }

    for (layer_idx, layer) in layers.iter().enumerate() {
        rmsnorm_rows(
            cuda,
            &mut scratch.normed,
            &scratch.h,
            &layer.input_layernorm,
            eps,
            hidden,
            b,
        )?;
        gemm.project(
            Op::QkvProj,
            &mut scratch.gemm,
            &layer.q_proj,
            &scratch.normed,
            &mut scratch.q,
            b,
        )?;
        gemm.project(
            Op::QkvProj,
            &mut scratch.gemm,
            &layer.k_proj,
            &scratch.normed,
            &mut scratch.k_blk,
            b,
        )?;
        gemm.project(
            Op::QkvProj,
            &mut scratch.gemm,
            &layer.v_proj,
            &scratch.normed,
            &mut scratch.v_blk,
            b,
        )?;
        rmsnorm_rows(
            cuda,
            &mut scratch.q_normed,
            &scratch.q,
            &layer.q_norm,
            eps,
            head_dim,
            b * heads,
        )?;
        rmsnorm_rows(
            cuda,
            &mut scratch.k_normed,
            &scratch.k_blk,
            &layer.k_norm,
            eps,
            head_dim,
            b * kv_heads,
        )?;
        if let Some(meta) = step_meta {
            apply_rope_rows_dev(
                cuda,
                &mut scratch.q_normed,
                inv_freq,
                meta,
                1,
                1.0,
                head_dim,
                head_dim / 2,
                heads,
                b,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut scratch.k_normed,
                inv_freq,
                meta,
                1,
                1.0,
                head_dim,
                head_dim / 2,
                kv_heads,
                b,
            )?;
        } else {
            apply_rope_rows(
                cuda,
                &mut scratch.q_normed,
                inv_freq,
                pos as i32,
                1.0,
                head_dim,
                head_dim / 2,
                heads,
                b,
            )?;
            apply_rope_rows(
                cuda,
                &mut scratch.k_normed,
                inv_freq,
                pos as i32,
                1.0,
                head_dim,
                head_dim / 2,
                kv_heads,
                b,
            )?;
        }

        let layer_kv = &kv[layer_idx];
        let window = if layer.is_local {
            layer.sliding_window
        } else {
            0
        };
        if let Some(meta) = step_meta {
            attention_mtp_block_f16_dev(
                cuda,
                &scratch.q_normed,
                &scratch.k_normed,
                &scratch.v_blk,
                &layer_kv.k,
                &layer_kv.v,
                &mut scratch.attn_out,
                b,
                meta,
                1,
                kv_dim,
                head_dim,
                heads,
                kv_heads,
                layer_kv.cache_len,
                scale,
                window,
            )?;
        } else {
            attention_mtp_block_f16(
                cuda,
                &scratch.q_normed,
                &scratch.k_normed,
                &scratch.v_blk,
                &layer_kv.k,
                &layer_kv.v,
                &mut scratch.attn_out,
                b,
                pos,
                kv_dim,
                head_dim,
                heads,
                kv_heads,
                layer_kv.cache_len,
                scale,
                window,
            )?;
        }

        gemm.project(
            Op::OProj,
            &mut scratch.gemm,
            &layer.o_proj,
            &scratch.attn_out,
            &mut scratch.proj,
            b,
        )?;
        add_vectors_n(cuda, &mut scratch.h, &scratch.proj, b * hidden)?;

        rmsnorm_rows(
            cuda,
            &mut scratch.normed,
            &scratch.h,
            &layer.post_attention_layernorm,
            eps,
            hidden,
            b,
        )?;
        gemm.project(
            Op::GateUp,
            &mut scratch.gemm,
            &layer.gate_proj,
            &scratch.normed,
            &mut scratch.gate,
            b,
        )?;
        gemm.project(
            Op::GateUp,
            &mut scratch.gemm,
            &layer.up_proj,
            &scratch.normed,
            &mut scratch.up,
            b,
        )?;
        silu_mul_n(
            cuda,
            &mut scratch.act,
            &scratch.gate,
            &scratch.up,
            b * inter,
        )?;
        gemm.project(
            Op::Down,
            &mut scratch.gemm,
            &layer.down_proj,
            &scratch.act,
            &mut scratch.proj,
            b,
        )?;
        add_vectors_n(cuda, &mut scratch.h, &scratch.proj, b * hidden)?;
    }

    rmsnorm_rows(cuda, &mut scratch.h_out, &scratch.h, norm, eps, hidden, b)?;
    Ok(())
}

/// Runs one RNN-hidden Markov update + target unembed for draft slot `slot`.
#[allow(clippy::too_many_arguments)]
fn run_mtp_markov_slot(
    cuda: &Cuda,
    blas: &Blas,
    int8_decode: Int8Decode,
    markov: &DeviceMtpMarkov,
    scratch: &mut MtpScratch,
    target_output: &Resident,
    target_logits: &mut DeviceBuffer,
    slot: usize,
    rank: usize,
    hidden: usize,
) -> Result<(), DeviceError> {
    copy_d2d(cuda, &scratch.joint_in, 0, &scratch.state, 0, rank)?;
    copy_d2d(
        cuda,
        &scratch.joint_in,
        2 * rank,
        &scratch.h_out,
        slot * hidden,
        hidden,
    )?;
    matvec_selected(
        cuda,
        blas,
        int8_decode,
        &markov.rnn_proj_weight,
        &mut scratch.joint,
        &scratch.joint_in,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    mtp_markov_step(
        cuda,
        &scratch.joint,
        &markov.rnn_proj_bias,
        &mut scratch.state,
        &mut scratch.markov_out,
        rank,
    )?;
    matvec_selected(
        cuda,
        blas,
        int8_decode,
        &markov.hidden_out_weight,
        &mut scratch.delta_h,
        &scratch.markov_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    mtp_add_hidden(
        cuda,
        &mut scratch.h_adj,
        &scratch.h_out,
        slot * hidden,
        &scratch.delta_h,
        &markov.hidden_out_bias,
        hidden,
    )?;
    matvec_selected(
        cuda,
        blas,
        int8_decode,
        target_output,
        target_logits,
        &scratch.h_adj,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    Ok(())
}
