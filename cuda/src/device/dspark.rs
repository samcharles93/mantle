//! CUDA device implementation of the DSpark speculative drafter.
//!
//! Keeps the Qwen3 draft decoder stack, tap projector (`fc` + `hidden_norm`),
//! final `norm`, `markov_w2`, and optional dequantised confidence head row
//! resident on GPU with a linear (non-ring) F16/Q8 KV cache sized to the paired
//! target's fitted `max_context`. `markov_w1` lives on GPU when gatherable and
//! VRAM allows, falling back to host row lookups.
//!
//! Non-adaptive greedy drafting skips per-slot confidence scoring and D2H
//! stat copies so `run_block_layers` and the Markov loop stay ready for CUDA
//! graph capture.

use std::collections::{HashMap, HashSet};

use mantle_engine::dspark::{
    AdaptiveCriterion, AdaptiveDraft, DSparkConfig, DSparkLayerWeights, DSparkWeights,
    next_adaptive_block_len, should_stop_after_logits, should_stop_before_markov,
};
use mantle_engine::runtime::Weight;

use super::graphs::{BoundedGraphs, GraphCache, GraphStats, graphs_env_enabled};
use super::kv_cache::{DeviceKvStorage, allocate_kv_storage};
use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch};
use super::sidecar::{
    DeviceSidecarDrafter, SampleCandidateFn, SidecarCapturedTaps, SidecarTapSpec, SidecarTargetCtx,
    account_buf, account_resident, collect_hidden_tap_refs, collect_kv_vram, ensure_dev_buf,
    load_target_token_row, store_kv_rows,
};
use super::{
    DeviceError, DeviceKvType, Int8Decode, MmaTerms, Resident, WeightCache, branch_scale,
    embedding_gatherable, gather_embedding_row, gather_embedding_row_dev, host_embedding_row,
    matvec_selected, require_device_weight, shape, unsupported, upload_values, upload_weight,
};
use crate::dspark_ops::{
    DsparkArgmaxScratch, dspark_add_bias_argmax_stats_f32, dspark_confidence_logit_f32,
};
use crate::profile::{Cost, Op, span};
use crate::sigma::sigma_block_attention_ext_clamped;
use crate::{
    Blas, Cuda, DeviceBuffer, SigmaBlockAttnExtArgs, SigmaPrefixKv, add_vectors_n, apply_rope_rows,
    apply_rope_rows_dev, copy_strided_rows, logit_softcap_n, rmsnorm_rows, scale_f32_in_place_n,
    silu_mul_n,
};

/// Maximum target tap rows projected per chunk during `on_target_commit`.
const DSPARK_TAP_CHUNK_CAP: usize = 64;

/// Free VRAM kept aside before placing `markov_w1` on device in auto mode.
const DSPARK_AUTO_MARKOV_W1_HEADROOM: usize = 64usize << 20;

/// Maximum captured greedy-draft CUDA graphs cached per drafter instance.
const DSPARK_GRAPH_CAP: usize = 16;

/// Profiler bucket used for every DSpark sidecar operation.
const DSPARK_PROFILE_OP: Op = Op::SidecarDraft;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct DsparkDraftGraphKey {
    n: usize,
    kv_type_tag: u8,
    has_embed_norm: bool,
    embed_norm_ptr: usize,
    embed_ptr: usize,
    embed_scales_ptr: usize,
    embed_sub_scales_ptr: usize,
    output_ptr: usize,
    output_scales_ptr: usize,
    output_sub_scales_ptr: usize,
    out_rows: usize,
    eff_vocab: usize,
    mma_terms: u8,
    int8_decode: Int8Decode,
    rms_eps_bits: u32,
    emb_scale_bits: u32,
    mu_p_scale_bits: u32,
    lm_scale_bits: u32,
    softcap_bits: u32,
}

fn kv_type_tag(kv_type: DeviceKvType) -> u8 {
    match kv_type {
        DeviceKvType::F16 => 0,
        DeviceKvType::Q8 => 1,
        DeviceKvType::Fp4 => 2,
    }
}

struct DeviceDSparkLayer {
    input_layernorm: DeviceBuffer,
    post_attention_layernorm: DeviceBuffer,
    q_proj: Resident,
    k_proj: Resident,
    v_proj: Resident,
    o_proj: Resident,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    gate_proj: Resident,
    up_proj: Resident,
    down_proj: Resident,
}

impl DeviceDSparkLayer {
    fn from_weights(
        cuda: &Cuda,
        w: &DSparkLayerWeights,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let p = format!("dspark.layers.{}", w.index);
        for (mat, label) in [
            (&w.q_proj, "q_proj"),
            (&w.k_proj, "k_proj"),
            (&w.v_proj, "v_proj"),
            (&w.o_proj, "o_proj"),
            (&w.gate_proj, "gate_proj"),
            (&w.up_proj, "up_proj"),
            (&w.down_proj, "down_proj"),
        ] {
            require_device_weight(mat, &format!("{p}.{label}"))?;
        }
        Ok(Self {
            input_layernorm: upload_values(cuda, &w.input_layernorm)?,
            post_attention_layernorm: upload_values(cuda, &w.post_attention_layernorm)?,
            q_proj: upload_weight(cuda, &w.q_proj, cache)?,
            k_proj: upload_weight(cuda, &w.k_proj, cache)?,
            v_proj: upload_weight(cuda, &w.v_proj, cache)?,
            o_proj: upload_weight(cuda, &w.o_proj, cache)?,
            q_norm: upload_values(cuda, &w.q_norm)?,
            k_norm: upload_values(cuda, &w.k_norm)?,
            gate_proj: upload_weight(cuda, &w.gate_proj, cache)?,
            up_proj: upload_weight(cuda, &w.up_proj, cache)?,
            down_proj: upload_weight(cuda, &w.down_proj, cache)?,
        })
    }

    fn collect_vram(&self, addrs: &mut HashSet<usize>, total: &mut usize) {
        for buf in [
            &self.input_layernorm,
            &self.post_attention_layernorm,
            &self.q_norm,
            &self.k_norm,
        ] {
            account_buf(buf, addrs, total);
        }
        for res in [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ] {
            account_resident(res, addrs, total);
        }
    }
}

enum MarkovW1Storage {
    Device(Resident),
    Host(Weight),
}

impl MarkovW1Storage {
    fn collect_vram(&self, addrs: &mut HashSet<usize>, total: &mut usize) {
        if let Self::Device(res) = self {
            account_resident(res, addrs, total);
        }
    }
}

struct DSparkScratch {
    // Tap ingestion buffers (cap = tap_chunk_cap).
    tap_cat: DeviceBuffer,
    proj_ctx: DeviceBuffer,
    ctx_normed: DeviceBuffer,
    k_ctx: DeviceBuffer,
    k_ctx_norm: DeviceBuffer,
    v_ctx: DeviceBuffer,
    // Block forward buffers (cap = block_size).
    h_row0_tmp: DeviceBuffer,
    h_row0: DeviceBuffer,
    h: DeviceBuffer,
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
    // Head + Markov buffers (cap = max_draft = block_size - 1).
    logits: DeviceBuffer,
    logits_padded: Option<DeviceBuffer>,
    markov_row: DeviceBuffer,
    markov_bias: DeviceBuffer,
    argmax_idx: DeviceBuffer,
    draft_tokens_dev: DeviceBuffer,
    conf_out: DeviceBuffer,
    stat_margin: DeviceBuffer,
    stat_prob: DeviceBuffer,
    argmax_scratch: DsparkArgmaxScratch,
    matvec_bf16: DeviceBuffer,
    matvec_xq: DeviceBuffer,
    matvec_xsc: DeviceBuffer,
    gemm: GemmScratch,
}

impl DSparkScratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cuda: &Cuda,
        tap_cap: usize,
        block_size: usize,
        hidden: usize,
        taps_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        inter: usize,
        vocab: usize,
        rank: usize,
    ) -> Result<Self, DeviceError> {
        let max_draft = block_size - 1;
        let gemm_cap = tap_cap.max(block_size);
        let gemm_widest = hidden.max(taps_dim).max(q_dim).max(inter);
        let gemm_blocks = gemm_widest.div_ceil(32);
        let rank_blocks = rank.div_ceil(32);

        let mut bf16_lens = vec![
            gemm_cap * hidden,
            gemm_cap * taps_dim,
            gemm_cap * q_dim,
            gemm_cap * inter,
        ];
        bf16_lens.sort_unstable();
        bf16_lens.dedup();
        let bf16 = bf16_lens
            .into_iter()
            .map(|len| cuda.alloc_bf16(len))
            .collect::<Result<Vec<_>, _>>()?;

        let gemm = GemmScratch {
            bf16,
            xq: cuda.alloc_i8(gemm_cap * gemm_blocks * 32)?,
            xsc: cuda.alloc_f32(gemm_cap * gemm_blocks)?,
            xq2: cuda.alloc_i8(gemm_cap * gemm_blocks * 32)?,
            xsc2: cuda.alloc_f32(gemm_cap * gemm_blocks)?,
            reuse: Default::default(),
        };

        Ok(Self {
            tap_cat: cuda.alloc_f32(tap_cap * taps_dim)?,
            proj_ctx: cuda.alloc_f32(tap_cap * hidden)?,
            ctx_normed: cuda.alloc_f32(tap_cap * hidden)?,
            k_ctx: cuda.alloc_f32(tap_cap * kv_dim)?,
            k_ctx_norm: cuda.alloc_f32(tap_cap * kv_dim)?,
            v_ctx: cuda.alloc_f32(tap_cap * kv_dim)?,
            h_row0_tmp: cuda.alloc_f32(hidden)?,
            h_row0: cuda.alloc_f32(hidden)?,
            h: cuda.alloc_f32(block_size * hidden)?,
            h_out: cuda.alloc_f32(block_size * hidden)?,
            normed: cuda.alloc_f32(block_size * hidden)?,
            q: cuda.alloc_f32(block_size * q_dim)?,
            q_normed: cuda.alloc_f32(block_size * q_dim)?,
            k_blk: cuda.alloc_f32(block_size * kv_dim)?,
            k_normed: cuda.alloc_f32(block_size * kv_dim)?,
            v_blk: cuda.alloc_f32(block_size * kv_dim)?,
            attn_out: cuda.alloc_f32(block_size * q_dim)?,
            proj: cuda.alloc_f32(block_size * hidden)?,
            gate: cuda.alloc_f32(block_size * inter)?,
            up: cuda.alloc_f32(block_size * inter)?,
            act: cuda.alloc_f32(block_size * inter)?,
            logits: cuda.alloc_f32(max_draft * vocab)?,
            logits_padded: None,
            markov_row: cuda.alloc_f32(rank)?,
            markov_bias: cuda.alloc_f32(vocab)?,
            argmax_idx: cuda.alloc_i32(1)?,
            draft_tokens_dev: cuda.alloc_i32(max_draft)?,
            conf_out: cuda.alloc_f32(1)?,
            stat_margin: cuda.alloc_f32(1)?,
            stat_prob: cuda.alloc_f32(1)?,
            argmax_scratch: DsparkArgmaxScratch::new(cuda)?,
            matvec_bf16: cuda.alloc_bf16(rank)?,
            matvec_xq: cuda.alloc_i8(rank_blocks * 32)?,
            matvec_xsc: cuda.alloc_f32(rank_blocks)?,
            gemm,
        })
    }

    fn collect_vram(&self, addrs: &mut HashSet<usize>, total: &mut usize) {
        for buf in [
            &self.tap_cat,
            &self.proj_ctx,
            &self.ctx_normed,
            &self.k_ctx,
            &self.k_ctx_norm,
            &self.v_ctx,
            &self.h_row0_tmp,
            &self.h_row0,
            &self.h,
            &self.h_out,
            &self.normed,
            &self.q,
            &self.q_normed,
            &self.k_blk,
            &self.k_normed,
            &self.v_blk,
            &self.attn_out,
            &self.proj,
            &self.gate,
            &self.up,
            &self.act,
            &self.logits,
            &self.markov_row,
            &self.markov_bias,
            &self.argmax_idx,
            &self.draft_tokens_dev,
            &self.conf_out,
            &self.stat_margin,
            &self.stat_prob,
            &self.argmax_scratch.partial_v,
            &self.argmax_scratch.partial_i,
            &self.argmax_scratch.partial_second,
            &self.argmax_scratch.partial_sum,
            &self.matvec_bf16,
            &self.matvec_xq,
            &self.matvec_xsc,
            &self.gemm.xq,
            &self.gemm.xsc,
            &self.gemm.xq2,
            &self.gemm.xsc2,
        ] {
            account_buf(buf, addrs, total);
        }
        if let Some(padded) = &self.logits_padded {
            account_buf(padded, addrs, total);
        }
        for b in &self.gemm.bf16 {
            account_buf(b, addrs, total);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_target_row_dev(
    cuda: &Cuda,
    table: &Resident,
    tok_dev: &DeviceBuffer,
    embedding_norm: Option<&DeviceBuffer>,
    rms_eps: f32,
    emb_scale: f32,
    mu_p_scale: f32,
    hidden: usize,
    tmp_row: &mut DeviceBuffer,
    out_row: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    if let Some(enorm) = embedding_norm {
        gather_embedding_row_dev(cuda, table, tok_dev, tmp_row, 1.0, 1.0)?;
        rmsnorm_rows(cuda, out_row, tmp_row, enorm, rms_eps, hidden, 1)?;
        let scale = emb_scale * mu_p_scale;
        if scale != 1.0 {
            scale_f32_in_place_n(cuda, out_row, scale, hidden)?;
        }
    } else {
        gather_embedding_row_dev(cuda, table, tok_dev, out_row, emb_scale, mu_p_scale)?;
    }
    Ok(())
}

/// Runs the non-causal Qwen3 draft block layers and final RMSNorm on
/// `scratch.h[..b * hidden]`, reading the prefix length from `prefix_len_dev`
/// on device so captured graphs replay cleanly across advancing positions.
#[allow(clippy::too_many_arguments)]
fn run_dspark_block_layers(
    cuda: &Cuda,
    blas: &Blas,
    mma_terms: MmaTerms,
    layers: &[DeviceDSparkLayer],
    kv: &[DeviceKvStorage],
    norm: &DeviceBuffer,
    inv_freq: &DeviceBuffer,
    prefix_len_dev: &DeviceBuffer,
    scratch: &mut DSparkScratch,
    hidden: usize,
    intermediate: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    cache_len: usize,
    rotary_half: usize,
    rms_eps: f32,
    b: usize,
) -> Result<(), DeviceError> {
    let gemm = Gemm::new(cuda, blas, mma_terms);
    scratch.gemm.reuse = Default::default();
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let h_elems = b * hidden;
    let q_elems = b * q_dim;
    let kv_elems = b * kv_dim;

    for (layer_idx, layer) in layers.iter().enumerate() {
        rmsnorm_rows(
            cuda,
            &mut scratch.normed,
            &scratch.h,
            &layer.input_layernorm,
            rms_eps,
            hidden,
            b,
        )?;
        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.q_proj,
            &scratch.normed,
            &mut scratch.q,
            b,
        )?;
        gemm.project_again(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.k_proj,
            &scratch.normed,
            &mut scratch.k_blk,
            b,
        )?;
        gemm.project_again(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.v_proj,
            &scratch.normed,
            &mut scratch.v_blk,
            b,
        )?;

        {
            let _s = span!(
                cuda,
                DSPARK_PROFILE_OP,
                Cost::traffic(0),
                "dspark L{layer_idx} qk_norm_rope [{b}]"
            );
            rmsnorm_rows(
                cuda,
                &mut scratch.q_normed,
                &scratch.q,
                &layer.q_norm,
                rms_eps,
                head_dim,
                b * num_heads,
            )?;
            rmsnorm_rows(
                cuda,
                &mut scratch.k_normed,
                &scratch.k_blk,
                &layer.k_norm,
                rms_eps,
                head_dim,
                b * num_kv_heads,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut scratch.q_normed,
                inv_freq,
                prefix_len_dev,
                0,
                1.0,
                head_dim,
                rotary_half,
                num_heads,
                b,
            )?;
            apply_rope_rows_dev(
                cuda,
                &mut scratch.k_normed,
                inv_freq,
                prefix_len_dev,
                0,
                1.0,
                head_dim,
                rotary_half,
                num_kv_heads,
                b,
            )?;
        }

        let prefix = match &kv[layer_idx] {
            DeviceKvStorage::F16 { k, v } => SigmaPrefixKv::F16 { k, v, cache_len },
            DeviceKvStorage::Q8 {
                k,
                v,
                k_scales,
                v_scales,
                blocks_per_row,
            } => SigmaPrefixKv::Q8 {
                k,
                v,
                k_scales,
                v_scales,
                blocks_per_row: *blocks_per_row,
                cache_len,
            },
            DeviceKvStorage::Fp4 { .. } | DeviceKvStorage::Specache(_) => {
                return Err(unsupported("DSpark draft KV supports F16 and Q8"));
            }
        };
        {
            let _s = span!(
                cuda,
                DSPARK_PROFILE_OP,
                Cost::traffic(0),
                "dspark L{layer_idx} attn [{b}]"
            );
            sigma_block_attention_ext_clamped(
                cuda,
                SigmaBlockAttnExtArgs {
                    q: &*scratch.q_normed.view(0, q_elems)?,
                    k_blk: &*scratch.k_normed.view(0, kv_elems)?,
                    v_blk: &*scratch.v_blk.view(0, kv_elems)?,
                    prefix,
                    out: &mut *scratch.attn_out.view(0, q_elems)?,
                    block_len: b,
                    prefix_len: 0,
                    prefix_len_dev: Some(prefix_len_dev),
                    sink_logits: None,
                    sparse_indices: None,
                    sparse_len: 0,
                    guided: false,
                    causal_in_block: false,
                    ring: false,
                    kv_stride: kv_dim,
                    head_dim,
                    n_head: num_heads,
                    kv_heads: num_kv_heads,
                    scale: attn_scale,
                    softcap: 0.0,
                    window: 0,
                },
                0,
                None,
            )?;
        }

        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.o_proj,
            &scratch.attn_out,
            &mut scratch.proj,
            b,
        )?;
        add_vectors_n(cuda, &mut scratch.h, &scratch.proj, h_elems)?;

        rmsnorm_rows(
            cuda,
            &mut scratch.normed,
            &scratch.h,
            &layer.post_attention_layernorm,
            rms_eps,
            hidden,
            b,
        )?;
        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.gate_proj,
            &scratch.normed,
            &mut scratch.gate,
            b,
        )?;
        gemm.project_again(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.up_proj,
            &scratch.normed,
            &mut scratch.up,
            b,
        )?;
        {
            let _s = span!(
                cuda,
                DSPARK_PROFILE_OP,
                Cost::traffic(0),
                "dspark L{layer_idx} silu_mul [{b}]"
            );
            silu_mul_n(
                cuda,
                &mut scratch.act,
                &scratch.gate,
                &scratch.up,
                b * intermediate,
            )?;
        }
        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            &layer.down_proj,
            &scratch.act,
            &mut scratch.proj,
            b,
        )?;
        add_vectors_n(cuda, &mut scratch.h, &scratch.proj, h_elems)?;
    }

    rmsnorm_rows(
        cuda,
        &mut scratch.h_out,
        &scratch.h,
        norm,
        rms_eps,
        hidden,
        b,
    )?;
    Ok(())
}

/// Projects `scratch.h_out[..block_n * hidden]` through `output` into
/// `scratch.logits[..block_n * eff_vocab]`, applying target multiplier and
/// final logit softcap before the Markov bias is added.
#[allow(clippy::too_many_arguments)]
fn project_dspark_logits(
    cuda: &Cuda,
    blas: &Blas,
    mma_terms: MmaTerms,
    output: &Resident,
    scratch: &mut DSparkScratch,
    block_n: usize,
    eff_vocab: usize,
    lm_scale: f32,
    final_logit_softcap: f32,
) -> Result<(), DeviceError> {
    let out_rows = output.rows;
    let gemm = Gemm::new(cuda, blas, mma_terms);
    scratch.gemm.reuse = Default::default();
    if out_rows == eff_vocab {
        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            output,
            &scratch.h_out,
            &mut scratch.logits,
            block_n,
        )?;
    } else {
        let padded_buf = scratch
            .logits_padded
            .as_mut()
            .expect("preallocated logits_padded");
        gemm.project(
            DSPARK_PROFILE_OP,
            &mut scratch.gemm,
            output,
            &scratch.h_out,
            padded_buf,
            block_n,
        )?;
        copy_strided_rows(
            cuda,
            &mut *scratch.logits.view(0, block_n * eff_vocab)?,
            padded_buf,
            block_n,
            eff_vocab,
            out_rows,
            0,
        )?;
    }

    if lm_scale != 1.0 {
        scale_f32_in_place_n(cuda, &mut scratch.logits, lm_scale, block_n * eff_vocab)?;
    }
    if final_logit_softcap > 0.0 {
        logit_softcap_n(
            cuda,
            &mut scratch.logits,
            final_logit_softcap,
            block_n * eff_vocab,
        )?;
    }
    Ok(())
}

/// Projects `scratch.markov_row` through `markov_w2` into `scratch.markov_bias`.
#[allow(clippy::too_many_arguments)]
fn project_markov_bias_bufs(
    cuda: &Cuda,
    blas: &Blas,
    int8_decode: Int8Decode,
    markov_w2: &Resident,
    scratch: &mut DSparkScratch,
    slot: usize,
) -> Result<(), DeviceError> {
    let _s = span!(
        cuda,
        DSPARK_PROFILE_OP,
        Cost::traffic(0),
        "dspark markov_step [slot {slot}]"
    );
    matvec_selected(
        cuda,
        blas,
        int8_decode,
        markov_w2,
        &mut scratch.markov_bias,
        &scratch.markov_row,
        &mut scratch.matvec_bf16,
        &mut scratch.matvec_xq,
        &mut scratch.matvec_xsc,
    )
}

/// CUDA-resident DSpark speculative drafter with confidence scoring and
/// lossless adaptive draft truncation.
pub(super) struct DeviceDSpark {
    tap_spec: SidecarTapSpec,
    target_layer_ids: Vec<usize>,
    block_size: usize,
    hidden: usize,
    intermediate: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    vocab_size: usize,
    markov_rank: usize,
    mask_token_id: usize,
    cache_len: usize,
    kv_type: DeviceKvType,
    rotary_half: usize,
    rms_eps: f32,
    tap_chunk_cap: usize,
    fc: Resident,
    hidden_norm: DeviceBuffer,
    norm: DeviceBuffer,
    layers: Vec<DeviceDSparkLayer>,
    markov_w1: MarkovW1Storage,
    markov_w2: Resident,
    conf_w: Option<DeviceBuffer>,
    conf_b: f32,
    inv_freq: DeviceBuffer,
    prefix_len_dev: DeviceBuffer,
    anchor_tok_dev: DeviceBuffer,
    mask_tok_dev: DeviceBuffer,
    kv: Vec<DeviceKvStorage>,
    verify_taps: Vec<DeviceBuffer>,
    verify_start_pos: usize,
    verify_seq_len: usize,
    scratch: DSparkScratch,
    draft_graphs_enabled: bool,
    draft_warmed: HashSet<DsparkDraftGraphKey>,
    draft_execs: BoundedGraphs<DsparkDraftGraphKey>,
    draft_stats: GraphStats,
    host_embed_row: Vec<f32>,
    host_markov_row: Vec<f32>,
    host_logits_row: Vec<f32>,
    confidence: f64,
    adaptive: Option<AdaptiveDraft>,
    current_block_len: usize,
    last_block_n: usize,
    last_actual_n: usize,
    last_draft_conf: Vec<f32>,
    pos: usize,
    vram_bytes: usize,
}

impl DeviceDSpark {
    /// Uploads DSpark weights and allocates a linear (non-ring) KV cache sized
    /// from `target_max_context` rather than `cfg.max_position_embeddings`.
    pub(super) fn load(
        cuda: &Cuda,
        cfg: &DSparkConfig,
        weights: &DSparkWeights,
        target_max_context: usize,
        kv_type: DeviceKvType,
        graphs_enabled: bool,
    ) -> Result<Self, DeviceError> {
        let block_size = usize::try_from(cfg.block_size)
            .map_err(|_| shape("dspark.config", "negative block_size"))?;
        if block_size < 2 {
            return Err(shape(
                "dspark.config",
                format!("block_size {block_size} is below the minimum 2"),
            ));
        }
        if target_max_context == 0 {
            return Err(shape(
                "dspark.config",
                "target_max_context must be greater than zero",
            ));
        }
        let num_layers = usize::try_from(cfg.num_hidden_layers)
            .map_err(|_| shape("dspark.config", "negative num_hidden_layers"))?;
        if weights.layers.len() != num_layers {
            return Err(shape(
                "dspark.layers",
                format!("got {} layers, expected {num_layers}", weights.layers.len()),
            ));
        }

        let hidden = cfg.hidden_size as usize;
        let intermediate = cfg.intermediate_size as usize;
        let num_heads = cfg.num_attention_heads as usize;
        let num_kv_heads = cfg.num_key_value_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let vocab_size = cfg.vocab_size as usize;
        let mask_token_id = cfg.mask_token_id as usize;
        let markov_rank = cfg.markov_rank as usize;
        let rotary_half = head_dim / 2;
        let rms_eps = cfg.rms_norm_eps as f32;

        // `sigma_block_attention_ext_clamped` supports F16 and Q8 prefix caches.
        let effective_kv_type = match kv_type {
            DeviceKvType::F16 => DeviceKvType::F16,
            DeviceKvType::Q8 | DeviceKvType::Fp4 => DeviceKvType::Q8,
        };

        require_device_weight(&weights.fc, "dspark.fc")?;
        require_device_weight(&weights.markov_w2, "dspark.markov_w2")?;

        let target_layer_ids: Vec<usize> = cfg
            .target_layer_ids
            .iter()
            .map(|&id| {
                usize::try_from(id).map_err(|_| {
                    shape(
                        "dspark.target_layer_ids",
                        format!("negative target layer id {id}"),
                    )
                })
            })
            .collect::<Result<_, _>>()?;
        let mut hidden_layers = target_layer_ids.clone();
        hidden_layers.sort_unstable();
        hidden_layers.dedup();
        let tap_spec = SidecarTapSpec {
            hidden_layers,
            aux_prev_layers: Vec::new(),
            qsa_layers: Vec::new(),
            gdn_layers: Vec::new(),
            needs_final_hidden: false,
        };

        let mut cache: WeightCache = HashMap::new();
        let fc = upload_weight(cuda, &weights.fc, &mut cache)?;
        let hidden_norm = upload_values(cuda, &weights.hidden_norm)?;
        let norm = upload_values(cuda, &weights.norm)?;
        let markov_w2 = upload_weight(cuda, &weights.markov_w2, &mut cache)?;
        let (conf_w, conf_b) = if cfg.enable_confidence_head {
            let want = hidden + markov_rank;
            if weights.conf_w.len() != want {
                return Err(shape(
                    "dspark.confidence_head",
                    format!("got {} weights, expected {want}", weights.conf_w.len()),
                ));
            }
            (Some(cuda.alloc_from(&weights.conf_w)?), weights.conf_b)
        } else {
            (None, 0.0)
        };

        let mut layers = Vec::with_capacity(num_layers);
        for lw in &weights.layers {
            layers.push(DeviceDSparkLayer::from_weights(cuda, lw, &mut cache)?);
        }

        let inv_freq_host: Vec<f64> = (0..rotary_half)
            .map(|i| {
                1.0 / cfg
                    .rope_parameters
                    .rope_theta
                    .powf((2 * i) as f64 / (rotary_half * 2) as f64)
            })
            .collect();
        let inv_freq = cuda.alloc_from_f64(&inv_freq_host)?;
        let prefix_len_dev = cuda.alloc_i32(1)?;
        prefix_len_dev.upload_i32_async(cuda, &[0i32])?;
        let anchor_tok_dev = cuda.alloc_i32(1)?;
        anchor_tok_dev.upload_i32_async(cuda, &[0i32])?;
        let mask_tok_i32 = i32::try_from(mask_token_id)
            .map_err(|_| shape("dspark.config", "mask_token_id overflows i32"))?;
        let mask_tok_dev = cuda.alloc_i32(1)?;
        mask_tok_dev.upload_i32_async(cuda, &[mask_tok_i32])?;

        let cache_len = target_max_context;
        let mut kv = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            kv.push(allocate_kv_storage(
                cuda,
                effective_kv_type,
                cache_len,
                kv_dim,
            )?);
        }

        let num_taps = target_layer_ids.len();
        let mut verify_taps = Vec::with_capacity(num_taps);
        for _ in 0..num_taps {
            verify_taps.push(cuda.alloc_f32(block_size * hidden)?);
        }

        let tap_chunk_cap = DSPARK_TAP_CHUNK_CAP.min(cache_len).max(1);
        let scratch = DSparkScratch::new(
            cuda,
            tap_chunk_cap,
            block_size,
            hidden,
            num_taps * hidden,
            q_dim,
            kv_dim,
            intermediate,
            vocab_size,
            markov_rank,
        )?;

        let (free_vram, _) = cuda.mem_info()?;
        let markov_w1_bytes = weights.markov_w1.raw().len();
        let use_device_markov_w1 = embedding_gatherable(&weights.markov_w1)
            && require_device_weight(&weights.markov_w1, "dspark.markov_w1").is_ok()
            && free_vram >= markov_w1_bytes.saturating_add(DSPARK_AUTO_MARKOV_W1_HEADROOM);
        let markov_w1 = if use_device_markov_w1 {
            MarkovW1Storage::Device(upload_weight(cuda, &weights.markov_w1, &mut cache)?)
        } else {
            MarkovW1Storage::Host(weights.markov_w1.clone())
        };

        let mut addrs = HashSet::new();
        let mut vram_bytes = 0usize;
        account_resident(&fc, &mut addrs, &mut vram_bytes);
        account_buf(&hidden_norm, &mut addrs, &mut vram_bytes);
        account_buf(&norm, &mut addrs, &mut vram_bytes);
        markov_w1.collect_vram(&mut addrs, &mut vram_bytes);
        account_resident(&markov_w2, &mut addrs, &mut vram_bytes);
        if let Some(cw) = &conf_w {
            account_buf(cw, &mut addrs, &mut vram_bytes);
        }
        for layer in &layers {
            layer.collect_vram(&mut addrs, &mut vram_bytes);
        }
        account_buf(&inv_freq, &mut addrs, &mut vram_bytes);
        account_buf(&prefix_len_dev, &mut addrs, &mut vram_bytes);
        account_buf(&anchor_tok_dev, &mut addrs, &mut vram_bytes);
        account_buf(&mask_tok_dev, &mut addrs, &mut vram_bytes);
        collect_kv_vram(&kv, &mut addrs, &mut vram_bytes);
        for buf in &verify_taps {
            account_buf(buf, &mut addrs, &mut vram_bytes);
        }
        scratch.collect_vram(&mut addrs, &mut vram_bytes);

        Ok(Self {
            tap_spec,
            target_layer_ids,
            block_size,
            hidden,
            intermediate,
            num_heads,
            num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            vocab_size,
            markov_rank,
            mask_token_id,
            cache_len,
            kv_type: effective_kv_type,
            rotary_half,
            rms_eps,
            tap_chunk_cap,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2,
            conf_w,
            conf_b,
            inv_freq,
            prefix_len_dev,
            anchor_tok_dev,
            mask_tok_dev,
            kv,
            verify_taps,
            verify_start_pos: 0,
            verify_seq_len: 0,
            scratch,
            draft_graphs_enabled: graphs_enabled,
            draft_warmed: HashSet::new(),
            draft_execs: BoundedGraphs::new(DSPARK_GRAPH_CAP),
            draft_stats: GraphStats::default(),
            host_embed_row: vec![0.0f32; hidden],
            host_markov_row: vec![0.0f32; markov_rank],
            host_logits_row: Vec::new(),
            confidence: 0.0,
            adaptive: None,
            current_block_len: block_size - 1,
            last_block_n: 0,
            last_actual_n: 0,
            last_draft_conf: Vec::new(),
            pos: 0,
            vram_bytes,
        })
    }

    fn commit_tap_buffers(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        tap_bufs: &[&DeviceBuffer],
        start_pos: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        if seq_len == 0 {
            return Ok(());
        }
        if start_pos != self.pos {
            return Err(shape(
                "dspark.commit",
                format!("expected start_pos {}, got {start_pos}", self.pos),
            ));
        }
        if start_pos + seq_len > self.cache_len {
            return Err(shape(
                "dspark.commit",
                format!(
                    "inject {seq_len} rows at {start_pos} exceeds linear KV cache {}",
                    self.cache_len
                ),
            ));
        }
        let num_taps = self.target_layer_ids.len();
        if tap_bufs.len() != num_taps {
            return Err(shape(
                "dspark.commit",
                format!("expected {num_taps} tap buffers, got {}", tap_bufs.len()),
            ));
        }

        let h = self.hidden;
        let taps_dim = num_taps * h;
        let gemm = Gemm::new(ctx.cuda, ctx.blas, ctx.mma_terms);
        self.scratch.gemm.reuse = Default::default();

        let mut row0 = 0usize;
        while row0 < seq_len {
            let chunk_len = (seq_len - row0).min(self.tap_chunk_cap);
            for r in 0..chunk_len {
                for (tap_i, buf) in tap_bufs.iter().enumerate() {
                    copy_d2d(
                        ctx.cuda,
                        &self.scratch.tap_cat,
                        r * taps_dim + tap_i * h,
                        buf,
                        (row0 + r) * h,
                        h,
                    )?;
                }
            }

            gemm.project(
                DSPARK_PROFILE_OP,
                &mut self.scratch.gemm,
                &self.fc,
                &self.scratch.tap_cat,
                &mut self.scratch.proj_ctx,
                chunk_len,
            )?;
            rmsnorm_rows(
                ctx.cuda,
                &mut self.scratch.ctx_normed,
                &self.scratch.proj_ctx,
                &self.hidden_norm,
                self.rms_eps,
                h,
                chunk_len,
            )?;

            let chunk_pos = start_pos + row0;
            let pos_i32 = i32::try_from(chunk_pos)
                .map_err(|_| shape("dspark.commit", "chunk position overflows i32"))?;

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                gemm.project(
                    DSPARK_PROFILE_OP,
                    &mut self.scratch.gemm,
                    &layer.k_proj,
                    &self.scratch.ctx_normed,
                    &mut self.scratch.k_ctx,
                    chunk_len,
                )?;
                gemm.project_again(
                    DSPARK_PROFILE_OP,
                    &mut self.scratch.gemm,
                    &layer.v_proj,
                    &self.scratch.ctx_normed,
                    &mut self.scratch.v_ctx,
                    chunk_len,
                )?;
                {
                    let _s = span!(
                        ctx.cuda,
                        DSPARK_PROFILE_OP,
                        Cost::traffic(0),
                        "dspark L{layer_idx} ctx_kv_store [{chunk_len}]"
                    );
                    rmsnorm_rows(
                        ctx.cuda,
                        &mut self.scratch.k_ctx_norm,
                        &self.scratch.k_ctx,
                        &layer.k_norm,
                        self.rms_eps,
                        self.head_dim,
                        chunk_len * self.num_kv_heads,
                    )?;
                    apply_rope_rows(
                        ctx.cuda,
                        &mut self.scratch.k_ctx_norm,
                        &self.inv_freq,
                        pos_i32,
                        1.0,
                        self.head_dim,
                        self.rotary_half,
                        self.num_kv_heads,
                        chunk_len,
                    )?;
                    store_kv_rows(
                        ctx.cuda,
                        "DSpark",
                        &mut self.kv[layer_idx],
                        &self.scratch.k_ctx_norm,
                        &self.scratch.v_ctx,
                        chunk_pos,
                        chunk_len,
                        self.kv_dim,
                        self.cache_len,
                    )?;
                }
            }

            row0 += chunk_len;
        }

        self.pos = start_pos + seq_len;
        self.sync_prefix_len(ctx.cuda)?;
        Ok(())
    }

    fn sync_prefix_len(&self, cuda: &Cuda) -> Result<(), DeviceError> {
        let pos_i32 = i32::try_from(self.pos)
            .map_err(|_| shape("dspark.prefix", "position overflows i32"))?;
        self.prefix_len_dev.upload_i32_async(cuda, &[pos_i32])?;
        Ok(())
    }

    fn graphs_active(&self, ctx: &SidecarTargetCtx<'_>) -> bool {
        self.draft_graphs_enabled
            && ctx.cuda.profile_handle().is_none()
            && !mantle_engine::profile::enabled()
            && graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
    }

    #[cfg(test)]
    fn draft_graph_stats(&self) -> &GraphStats {
        &self.draft_stats
    }

    /// Runs the non-causal Qwen3 draft block layers and final RMSNorm on
    /// `self.scratch.h[..b * hidden]`, writing normalised rows to `h_out`.
    fn run_block_layers(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mma_terms: MmaTerms,
        b: usize,
    ) -> Result<(), DeviceError> {
        run_dspark_block_layers(
            cuda,
            blas,
            mma_terms,
            &self.layers,
            &self.kv,
            &self.norm,
            &self.inv_freq,
            &self.prefix_len_dev,
            &mut self.scratch,
            self.hidden,
            self.intermediate,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_dim,
            self.kv_dim,
            self.cache_len,
            self.rotary_half,
            self.rms_eps,
            b,
        )
    }

    /// Configures lossless confidence-adaptive draft truncation on device.
    #[allow(dead_code)]
    pub(super) fn set_adaptive_draft(&mut self, adaptive: Option<AdaptiveDraft>) {
        self.adaptive = adaptive;
        self.current_block_len = self.max_draft_tokens();
    }

    /// Loads `markov_w1[prev_tok]` into `self.scratch.markov_row`.
    fn load_markov_row(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        prev_tok: u32,
    ) -> Result<(), DeviceError> {
        match &self.markov_w1 {
            MarkovW1Storage::Device(table) => {
                gather_embedding_row(
                    ctx.cuda,
                    table,
                    prev_tok as usize,
                    &mut self.scratch.markov_row,
                    1.0,
                    1.0,
                )?;
            }
            MarkovW1Storage::Host(weight) => {
                host_embedding_row(weight, prev_tok, &mut self.host_markov_row)?;
                self.scratch
                    .markov_row
                    .upload_f32_at(ctx.cuda, 0, &self.host_markov_row)?;
            }
        }
        Ok(())
    }

    /// Evaluates the confidence head on `(h_out[slot], markov_row)` and downloads
    /// the single probability scalar.
    fn score_confidence(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        slot: usize,
    ) -> Result<f32, DeviceError> {
        let Some(conf_w) = &self.conf_w else {
            return Ok(1.0);
        };
        let _s = span!(
            ctx.cuda,
            DSPARK_PROFILE_OP,
            Cost::traffic(0),
            "dspark confidence_head [slot {slot}]"
        );
        dspark_confidence_logit_f32(
            ctx.cuda,
            conf_w,
            self.conf_b,
            &*self.scratch.h_out.view(slot * self.hidden, self.hidden)?,
            &self.scratch.markov_row,
            self.hidden,
            self.markov_rank,
            &mut self.scratch.conf_out,
        )?;
        let mut out = [0.0f32; 1];
        self.scratch.conf_out.download(ctx.cuda, &mut out)?;
        Ok(out[0])
    }

    /// Projects `self.scratch.markov_row` through `markov_w2` into `self.scratch.markov_bias`.
    fn project_markov_bias(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        slot: usize,
    ) -> Result<(), DeviceError> {
        project_markov_bias_bufs(
            ctx.cuda,
            ctx.blas,
            ctx.int8_decode,
            &self.markov_w2,
            &mut self.scratch,
            slot,
        )
    }

    fn draft_block_inner(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        anchor: u32,
        n: usize,
        mut sample_candidates: Option<&mut SampleCandidateFn<'_>>,
    ) -> Result<Vec<i32>, DeviceError> {
        let max_draft = self.max_draft_tokens();
        if n == 0 || n > max_draft {
            return Err(shape(
                "dspark.draft",
                format!("n ({n}) outside 1..={max_draft}"),
            ));
        }
        if ctx.target_hidden != self.hidden {
            return Err(shape(
                "dspark.draft",
                format!(
                    "target_hidden {} does not match drafter hidden {}",
                    ctx.target_hidden, self.hidden
                ),
            ));
        }
        let eff_vocab = if ctx.unpadded_vocab_size > 0 && ctx.unpadded_vocab_size <= self.vocab_size
        {
            ctx.unpadded_vocab_size
        } else {
            self.vocab_size
        };
        if (anchor as usize) >= eff_vocab {
            return Err(DeviceError::TokenOutOfRange {
                token: anchor,
                vocab: eff_vocab,
            });
        }
        if ctx.output.cols != self.hidden || ctx.output.rows < eff_vocab {
            return Err(shape(
                "dspark.draft",
                format!(
                    "target output shape [{}, {}] incompatible with vocab {eff_vocab} hidden {}",
                    ctx.output.rows, ctx.output.cols, self.hidden
                ),
            ));
        }

        let block_n = match self.adaptive {
            Some(policy) if policy.adapt_block_len && n >= 2 => self.current_block_len.clamp(2, n),
            _ => n,
        };
        if self.pos + block_n > self.cache_len {
            return Err(shape(
                "dspark.draft",
                format!(
                    "draft {block_n} rows at {} exceeds linear KV cache {}",
                    self.pos, self.cache_len
                ),
            ));
        }

        // CPU `DSparkDraft::draft_block(anchor, block_n)` builds
        // `[anchor, mask * (block_n - 1)]` and predicts `block_n` drafted tokens
        // from slots `0..block_n` (so verify batch is `actual_n + 1`).
        let emb_scale = branch_scale(ctx.embedding_multiplier);
        let lm_scale = branch_scale(ctx.lm_head_multiplier);
        let out_rows = ctx.output.rows;
        if out_rows != eff_vocab {
            let reallocated = ensure_dev_buf(
                &mut self.scratch.logits_padded,
                &mut self.vram_bytes,
                max_draft * out_rows,
                |len| ctx.cuda.alloc_f32(len),
            )?;
            if reallocated {
                self.draft_execs = BoundedGraphs::new(DSPARK_GRAPH_CAP);
                self.draft_warmed.clear();
            }
        }

        let non_adaptive_greedy =
            self.adaptive.is_none() && self.confidence == 0.0 && sample_candidates.is_none();
        let can_graph = non_adaptive_greedy
            && self.graphs_active(ctx)
            && ctx.resident_embedding.is_some_and(|table| {
                (anchor as usize) < table.rows && self.mask_token_id < table.rows
            })
            && matches!(&self.markov_w1, MarkovW1Storage::Device(w1) if eff_vocab <= w1.rows);

        if can_graph {
            let embed_table = ctx
                .resident_embedding
                .expect("can_graph requires resident_embedding");
            let anchor_i32 = i32::try_from(anchor)
                .map_err(|_| shape("dspark.draft", "anchor token overflows i32"))?;
            self.anchor_tok_dev
                .upload_i32_async(ctx.cuda, &[anchor_i32])?;

            let key = DsparkDraftGraphKey {
                n: block_n,
                kv_type_tag: kv_type_tag(self.kv_type),
                has_embed_norm: ctx.embedding_norm.is_some(),
                embed_norm_ptr: ctx.embedding_norm.map_or(0, DeviceBuffer::address),
                embed_ptr: embed_table.buffers.primary.address(),
                embed_scales_ptr: embed_table
                    .buffers
                    .scales
                    .as_deref()
                    .map_or(0, DeviceBuffer::address),
                embed_sub_scales_ptr: embed_table
                    .buffers
                    .sub_scales
                    .as_deref()
                    .map_or(0, DeviceBuffer::address),
                output_ptr: ctx.output.buffers.primary.address(),
                output_scales_ptr: ctx
                    .output
                    .buffers
                    .scales
                    .as_deref()
                    .map_or(0, DeviceBuffer::address),
                output_sub_scales_ptr: ctx
                    .output
                    .buffers
                    .sub_scales
                    .as_deref()
                    .map_or(0, DeviceBuffer::address),
                out_rows,
                eff_vocab,
                mma_terms: match ctx.mma_terms {
                    MmaTerms::One => 1,
                    MmaTerms::Two => 2,
                },
                int8_decode: ctx.int8_decode,
                rms_eps_bits: ctx.rms_epsilon.to_bits(),
                emb_scale_bits: emb_scale.to_bits(),
                mu_p_scale_bits: ctx.mu_p_scale.to_bits(),
                lm_scale_bits: lm_scale.to_bits(),
                softcap_bits: ctx.final_logit_softcap.to_bits(),
            };

            let Self {
                hidden,
                intermediate,
                num_heads,
                num_kv_heads,
                head_dim,
                q_dim,
                kv_dim,
                cache_len,
                rotary_half,
                rms_eps,
                norm,
                layers,
                markov_w1,
                markov_w2,
                inv_freq,
                prefix_len_dev,
                anchor_tok_dev,
                mask_tok_dev,
                kv,
                scratch,
                draft_graphs_enabled,
                draft_warmed,
                draft_execs,
                draft_stats,
                ..
            } = self;
            let MarkovW1Storage::Device(w1_dev) = markov_w1 else {
                unreachable!("can_graph requires device markov_w1");
            };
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
                |execs, k, exec| execs.insert(k, exec),
                draft_stats,
                ctx.cuda,
                "dspark_draft",
                |cuda| {
                    gather_target_row_dev(
                        cuda,
                        embed_table,
                        anchor_tok_dev,
                        ctx.embedding_norm,
                        ctx.rms_epsilon,
                        emb_scale,
                        ctx.mu_p_scale,
                        *hidden,
                        &mut scratch.h_row0_tmp,
                        &mut scratch.h_row0,
                    )?;
                    copy_d2d(cuda, &scratch.h, 0, &scratch.h_row0, 0, *hidden)?;
                    if block_n > 1 {
                        gather_target_row_dev(
                            cuda,
                            embed_table,
                            mask_tok_dev,
                            ctx.embedding_norm,
                            ctx.rms_epsilon,
                            emb_scale,
                            ctx.mu_p_scale,
                            *hidden,
                            &mut scratch.h_row0_tmp,
                            &mut scratch.h_row0,
                        )?;
                        for slot in 1..block_n {
                            copy_d2d(
                                cuda,
                                &scratch.h,
                                slot * *hidden,
                                &scratch.h_row0,
                                0,
                                *hidden,
                            )?;
                        }
                    }

                    run_dspark_block_layers(
                        cuda,
                        ctx.blas,
                        ctx.mma_terms,
                        layers,
                        kv,
                        norm,
                        inv_freq,
                        prefix_len_dev,
                        scratch,
                        *hidden,
                        *intermediate,
                        *num_heads,
                        *num_kv_heads,
                        *head_dim,
                        *q_dim,
                        *kv_dim,
                        *cache_len,
                        *rotary_half,
                        *rms_eps,
                        block_n,
                    )?;
                    project_dspark_logits(
                        cuda,
                        ctx.blas,
                        ctx.mma_terms,
                        ctx.output,
                        scratch,
                        block_n,
                        eff_vocab,
                        lm_scale,
                        ctx.final_logit_softcap,
                    )?;

                    for slot in 0..block_n {
                        let tok_dev: &DeviceBuffer = if slot == 0 {
                            anchor_tok_dev
                        } else {
                            &scratch.argmax_idx
                        };
                        gather_embedding_row_dev(
                            cuda,
                            w1_dev,
                            tok_dev,
                            &mut scratch.markov_row,
                            1.0,
                            1.0,
                        )?;
                        project_markov_bias_bufs(
                            cuda,
                            ctx.blas,
                            ctx.int8_decode,
                            markov_w2,
                            scratch,
                            slot,
                        )?;
                        dspark_add_bias_argmax_stats_f32(
                            cuda,
                            &mut *scratch.logits.view(slot * eff_vocab, eff_vocab)?,
                            &scratch.markov_bias,
                            eff_vocab,
                            Some(&mut scratch.argmax_scratch),
                            &mut scratch.argmax_idx,
                            None,
                            None,
                        )?;
                        scratch.draft_tokens_dev.copy_device_range(
                            cuda,
                            &scratch.draft_tokens_dev,
                            slot,
                            &scratch.argmax_idx,
                            0,
                            1,
                        )?;
                    }
                    Ok(())
                },
            )?;

            let mut proposed = vec![0i32; block_n];
            self.scratch
                .draft_tokens_dev
                .download_i32_prefix(ctx.cuda, &mut proposed)?;
            for &chosen in &proposed {
                if chosen < 0 || (chosen as usize) >= eff_vocab {
                    return Err(DeviceError::TokenOutOfRange {
                        token: chosen.max(0) as u32,
                        vocab: eff_vocab,
                    });
                }
            }
            self.last_draft_conf.clear();
            self.last_block_n = block_n;
            self.last_actual_n = proposed.len();
            return Ok(proposed);
        }

        load_target_token_row(
            ctx,
            None,
            anchor,
            emb_scale,
            self.hidden,
            &mut self.scratch.h_row0_tmp,
            &mut self.scratch.h_row0,
            &mut self.host_embed_row,
        )?;
        copy_d2d(
            ctx.cuda,
            &self.scratch.h,
            0,
            &self.scratch.h_row0,
            0,
            self.hidden,
        )?;
        if block_n > 1 {
            load_target_token_row(
                ctx,
                None,
                self.mask_token_id as u32,
                emb_scale,
                self.hidden,
                &mut self.scratch.h_row0_tmp,
                &mut self.scratch.h_row0,
                &mut self.host_embed_row,
            )?;
            for slot in 1..block_n {
                copy_d2d(
                    ctx.cuda,
                    &self.scratch.h,
                    slot * self.hidden,
                    &self.scratch.h_row0,
                    0,
                    self.hidden,
                )?;
            }
        }

        self.run_block_layers(ctx.cuda, ctx.blas, ctx.mma_terms, block_n)?;
        // Apply target output scaling and softcapping before adding the Markov
        // bias, matching `engine::dspark::DSparkDraft::draft_block_adaptive`.
        project_dspark_logits(
            ctx.cuda,
            ctx.blas,
            ctx.mma_terms,
            ctx.output,
            &mut self.scratch,
            block_n,
            eff_vocab,
            lm_scale,
            ctx.final_logit_softcap,
        )?;

        let has_conf = self.conf_w.is_some();
        let need_conf = has_conf
            && (self.confidence > 0.0
                || matches!(
                    self.adaptive.map(|p| p.criterion),
                    Some(
                        AdaptiveCriterion::PerTokenConfidence
                            | AdaptiveCriterion::CumulativeConfidence
                    )
                ));
        let need_margin = matches!(
            self.adaptive.map(|p| p.criterion),
            Some(AdaptiveCriterion::LogitMargin)
        );
        let need_prob = matches!(
            self.adaptive.map(|p| p.criterion),
            Some(AdaptiveCriterion::Top1Prob)
        );

        self.last_draft_conf.clear();
        let mut proposed = Vec::with_capacity(block_n);
        let mut prev_tok = anchor;
        let mut cum_conf = 1.0f32;
        for slot in 0..block_n {
            self.load_markov_row(ctx, prev_tok)?;
            let c = if need_conf {
                let c = self.score_confidence(ctx, slot)?;
                cum_conf *= c;
                if let Some(policy) = self.adaptive
                    && should_stop_before_markov(policy, slot, has_conf, c, cum_conf)
                {
                    break;
                }
                c
            } else {
                1.0
            };

            self.project_markov_bias(ctx, slot)?;
            let chosen = if let Some(sampler) = sample_candidates.as_deref_mut() {
                let mut margin = 0.0f32;
                let mut prob = 0.0f32;
                if need_margin || need_prob {
                    let _s = span!(
                        ctx.cuda,
                        DSPARK_PROFILE_OP,
                        Cost::traffic(0),
                        "dspark add_bias_argmax [slot {slot}]"
                    );
                    dspark_add_bias_argmax_stats_f32(
                        ctx.cuda,
                        &mut *self.scratch.logits.view(slot * eff_vocab, eff_vocab)?,
                        &self.scratch.markov_bias,
                        eff_vocab,
                        Some(&mut self.scratch.argmax_scratch),
                        &mut self.scratch.argmax_idx,
                        need_margin.then_some(&mut self.scratch.stat_margin),
                        need_prob.then_some(&mut self.scratch.stat_prob),
                    )?;
                    if need_margin {
                        let mut m = [0.0f32; 1];
                        self.scratch.stat_margin.download(ctx.cuda, &mut m)?;
                        margin = m[0];
                    }
                    if need_prob {
                        let mut p = [0.0f32; 1];
                        self.scratch.stat_prob.download(ctx.cuda, &mut p)?;
                        prob = p[0];
                    }
                } else {
                    add_vectors_n(
                        ctx.cuda,
                        &mut *self.scratch.logits.view(slot * eff_vocab, eff_vocab)?,
                        &self.scratch.markov_bias,
                        eff_vocab,
                    )?;
                }
                if let Some(policy) = self.adaptive
                    && should_stop_after_logits(policy, slot, margin, prob)
                {
                    break;
                }
                // Pass exact full-vocabulary logits so rejection sampling stays lossless.
                self.host_logits_row.resize(eff_vocab, 0.0);
                self.scratch
                    .logits
                    .view(slot * eff_vocab, eff_vocab)?
                    .download(ctx.cuda, &mut self.host_logits_row)?;
                let pairs: Vec<(usize, f32)> =
                    self.host_logits_row.iter().copied().enumerate().collect();
                sampler(&pairs)
            } else {
                let _s = span!(
                    ctx.cuda,
                    DSPARK_PROFILE_OP,
                    Cost::traffic(0),
                    "dspark add_bias_argmax [slot {slot}]"
                );
                dspark_add_bias_argmax_stats_f32(
                    ctx.cuda,
                    &mut *self.scratch.logits.view(slot * eff_vocab, eff_vocab)?,
                    &self.scratch.markov_bias,
                    eff_vocab,
                    Some(&mut self.scratch.argmax_scratch),
                    &mut self.scratch.argmax_idx,
                    need_margin.then_some(&mut self.scratch.stat_margin),
                    need_prob.then_some(&mut self.scratch.stat_prob),
                )?;
                let mut best = [0i32; 1];
                self.scratch.argmax_idx.download_i32(ctx.cuda, &mut best)?;
                if let Some(policy) = self.adaptive
                    && (need_margin || need_prob)
                {
                    let mut margin = 0.0f32;
                    let mut prob = 0.0f32;
                    if need_margin {
                        let mut m = [0.0f32; 1];
                        self.scratch.stat_margin.download(ctx.cuda, &mut m)?;
                        margin = m[0];
                    }
                    if need_prob {
                        let mut p = [0.0f32; 1];
                        self.scratch.stat_prob.download(ctx.cuda, &mut p)?;
                        prob = p[0];
                    }
                    if should_stop_after_logits(policy, slot, margin, prob) {
                        break;
                    }
                }
                best[0]
            };
            if chosen < 0 || (chosen as usize) >= eff_vocab {
                return Err(DeviceError::TokenOutOfRange {
                    token: chosen.max(0) as u32,
                    vocab: eff_vocab,
                });
            }
            proposed.push(chosen);
            if need_conf {
                self.last_draft_conf.push(c);
            }
            prev_tok = chosen as u32;
        }
        self.last_block_n = block_n;
        self.last_actual_n = proposed.len();
        if proposed.is_empty()
            && let Some(policy) = self.adaptive
            && policy.adapt_block_len
        {
            self.current_block_len = 2.min(max_draft.max(1));
        }
        Ok(proposed)
    }
}

impl DeviceSidecarDrafter for DeviceDSpark {
    fn kind_name(&self) -> &'static str {
        "dspark"
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    fn tap_spec(&self) -> &SidecarTapSpec {
        &self.tap_spec
    }

    fn on_target_commit(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError> {
        if taps.seq_len == 0 {
            return Ok(());
        }
        let tap_bufs = collect_hidden_tap_refs(
            "dspark.taps",
            &self.target_layer_ids,
            self.hidden,
            taps,
            ctx.target_hidden,
        )?;
        self.commit_tap_buffers(ctx, &tap_bufs, taps.start_pos, taps.seq_len)
    }

    fn on_verify_taps(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError> {
        if taps.seq_len == 0 {
            self.verify_seq_len = 0;
            return Ok(());
        }
        if taps.seq_len > self.block_size {
            return Err(shape(
                "dspark.verify_taps",
                format!(
                    "seq_len {} exceeds max verify block {}",
                    taps.seq_len, self.block_size
                ),
            ));
        }
        if taps.start_pos != self.pos {
            return Err(shape(
                "dspark.verify_taps",
                format!("expected start_pos {}, got {}", self.pos, taps.start_pos),
            ));
        }
        if taps.start_pos + taps.seq_len > self.cache_len {
            return Err(shape(
                "dspark.verify_taps",
                format!(
                    "verify {} rows at {} exceeds linear KV cache {}",
                    taps.seq_len, taps.start_pos, self.cache_len
                ),
            ));
        }
        let tap_bufs = collect_hidden_tap_refs(
            "dspark.taps",
            &self.target_layer_ids,
            self.hidden,
            taps,
            ctx.target_hidden,
        )?;
        let elems = taps.seq_len * self.hidden;
        for (dst, src) in self.verify_taps.iter().zip(tap_bufs) {
            copy_d2d(ctx.cuda, dst, 0, src, 0, elems)?;
        }
        self.verify_start_pos = taps.start_pos;
        self.verify_seq_len = taps.seq_len;
        Ok(())
    }

    fn on_commit_block(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        accepted_count: usize,
    ) -> Result<(), DeviceError> {
        if accepted_count == 0 {
            self.verify_seq_len = 0;
            return Ok(());
        }
        if accepted_count > self.verify_seq_len {
            return Err(shape(
                "dspark.commit_block",
                format!(
                    "accepted_count {accepted_count} exceeds stashed verify_seq_len {}",
                    self.verify_seq_len
                ),
            ));
        }
        let verify_taps = std::mem::take(&mut self.verify_taps);
        let tap_refs: Vec<&DeviceBuffer> = verify_taps.iter().collect();
        let res = self.commit_tap_buffers(ctx, &tap_refs, self.verify_start_pos, accepted_count);
        self.verify_taps = verify_taps;
        res?;
        self.verify_seq_len = 0;
        Ok(())
    }

    fn draft_greedy(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        _scratch: &mut super::Scratch,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<i32>, DeviceError> {
        self.draft_block_inner(ctx, anchor, n, None)
    }

    fn draft_stochastic(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        _scratch: &mut super::Scratch,
        anchor: u32,
        n: usize,
        sample_candidates: &mut SampleCandidateFn<'_>,
    ) -> Result<Vec<i32>, DeviceError> {
        self.draft_block_inner(ctx, anchor, n, Some(sample_candidates))
    }

    fn truncate(&mut self, cuda: &Cuda, pos: usize) -> Result<(), DeviceError> {
        if pos > self.pos {
            return Err(shape(
                "dspark.truncate",
                format!("truncate pos {pos} exceeds committed pos {}", self.pos),
            ));
        }
        self.pos = pos;
        self.sync_prefix_len(cuda)?;
        self.verify_start_pos = 0;
        self.verify_seq_len = 0;
        self.last_draft_conf.clear();
        if pos == 0 {
            self.current_block_len = self.max_draft_tokens();
            self.last_block_n = 0;
            self.last_actual_n = 0;
        }
        Ok(())
    }

    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.pos = 0;
        self.sync_prefix_len(cuda)?;
        self.verify_start_pos = 0;
        self.verify_seq_len = 0;
        self.last_draft_conf.clear();
        self.current_block_len = self.max_draft_tokens();
        self.last_block_n = 0;
        self.last_actual_n = 0;
        Ok(())
    }

    fn set_confidence(&mut self, confidence: f64) -> Result<(), DeviceError> {
        if !(0.0..=1.0).contains(&confidence) {
            return Err(unsupported(format!(
                "draft confidence {confidence} outside [0, 1]"
            )));
        }
        self.confidence = confidence;
        if confidence == 0.0 {
            self.last_draft_conf.clear();
        }
        Ok(())
    }

    fn confidence(&self) -> f64 {
        self.confidence
    }

    fn last_draft_confidences(&self) -> &[f32] {
        &self.last_draft_conf
    }

    fn on_round_accepted(&mut self, accepted_drafts: usize) {
        if let Some(policy) = self.adaptive
            && policy.adapt_block_len
        {
            let max_tokens = self.max_draft_tokens();
            if max_tokens < 2 || self.last_actual_n == 0 {
                self.current_block_len = 2.min(max_tokens.max(1));
            } else {
                self.current_block_len = next_adaptive_block_len(
                    self.last_block_n,
                    self.last_actual_n,
                    accepted_drafts,
                    max_tokens,
                );
            }
        }
    }

    #[cfg(test)]
    fn draft_graph_stats(&self) -> Option<&GraphStats> {
        Some(&self.draft_stats)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "full-parity")]
    use std::path::PathBuf;

    use mantle_engine::dspark::parse_dspark_config;
    #[cfg(feature = "full-parity")]
    use mantle_engine::dspark::{DSparkDraft, load_draft};
    #[cfg(feature = "full-parity")]
    use mantle_engine::kv::KvDtype;
    #[cfg(feature = "full-parity")]
    use mantle_engine::loader::{LoadOptions, load_model};
    use mantle_engine::model::Mat;
    #[cfg(feature = "full-parity")]
    use mantle_engine::model::ModelFile;
    #[cfg(feature = "full-parity")]
    use mantle_engine::runtime::HiddenTaps;
    use mantle_engine::runtime::LoadedVec;
    use mcf::DType as ModelDType;

    use super::*;
    use crate::device::{Int8Decode, Scratch};

    fn make_ctx<'a>(
        cuda: &'a Cuda,
        blas: &'a Blas,
        embedding: &'a Weight,
        output: &'a Resident,
        target_hidden: usize,
        vocab: usize,
        rms_epsilon: f32,
    ) -> SidecarTargetCtx<'a> {
        SidecarTargetCtx {
            cuda,
            blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding,
            resident_embedding: None,
            embedding_norm: None,
            output,
            lm_head_screen: None,
            target_hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: 0,
        }
    }

    fn synth_bf16_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
        let mut state = seed;
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 2.0 * scale;
            let bits = v.to_bits();
            let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            bytes.extend_from_slice(&((round >> 16) as u16).to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::BF16, bytes).expect("bf16 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn synth_vec(name: &str, len: usize, base: f32, seed: u64) -> LoadedVec {
        let mut state = seed;
        let values = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                base + (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 0.2
            })
            .collect();
        LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::BF16,
            values,
        }
    }

    fn synth_dspark_fixture() -> (DSparkConfig, DSparkWeights, Weight, Weight) {
        let raw = r#"{
            "architectures": ["Qwen3DSparkModel"],
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "draft_vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "block_size": 5,
            "mask_token_id": 7,
            "target_layer_ids": [0, 1],
            "num_target_layers": 2,
            "markov_rank": 16,
            "markov_head_type": "vanilla",
            "projector_type": "dspark",
            "enable_confidence_head": false,
            "hidden_act": "silu",
            "max_position_embeddings": 131072,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
        }"#;
        let cfg = parse_dspark_config(raw.as_bytes()).expect("parse synth dspark config");
        let h = 128usize;
        let inter = 256usize;
        let q = 4 * 32;
        let kv = 2 * 32;
        let vocab = 64usize;
        let rank = 16usize;

        let layer = |idx: usize, seed: u64| DSparkLayerWeights {
            index: idx,
            input_layernorm: synth_vec("in_ln", h, 1.0, seed),
            post_attention_layernorm: synth_vec("post_ln", h, 1.0, seed + 1),
            q_proj: synth_bf16_weight("q_proj", q, h, seed + 2, 0.08),
            k_proj: synth_bf16_weight("k_proj", kv, h, seed + 3, 0.08),
            v_proj: synth_bf16_weight("v_proj", kv, h, seed + 4, 0.08),
            o_proj: synth_bf16_weight("o_proj", h, q, seed + 5, 0.08),
            q_norm: synth_vec("q_norm", 32, 1.0, seed + 6),
            k_norm: synth_vec("k_norm", 32, 1.0, seed + 7),
            gate_proj: synth_bf16_weight("gate_proj", inter, h, seed + 8, 0.08),
            up_proj: synth_bf16_weight("up_proj", inter, h, seed + 9, 0.08),
            down_proj: synth_bf16_weight("down_proj", h, inter, seed + 10, 0.08),
        };
        let weights = DSparkWeights {
            fc: synth_bf16_weight("fc.weight", h, 2 * h, 10, 0.08),
            hidden_norm: synth_vec("hidden_norm.weight", h, 1.0, 11),
            norm: synth_vec("norm.weight", h, 1.0, 12),
            markov_w1: synth_bf16_weight("markov_head.markov_w1.weight", vocab, rank, 13, 0.15),
            markov_w2: synth_bf16_weight("markov_head.markov_w2.weight", vocab, rank, 14, 0.15),
            conf_w: Vec::new(),
            conf_b: 0.0,
            layers: vec![layer(0, 100), layer(1, 200)],
        };
        let embed = synth_bf16_weight("embed_tokens", vocab, h, 300, 0.25);
        let lm_head = synth_bf16_weight("lm_head", vocab, h, 400, 0.25);
        (cfg, weights, embed, lm_head)
    }

    fn synth_tap_data(taps: usize, rows: usize, hidden: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed;
        (0..taps)
            .map(|_| {
                (0..rows * hidden)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 0.4
                    })
                    .collect()
            })
            .collect()
    }

    fn upload_tap_pair(
        cuda: &Cuda,
        layer_ids: &[usize],
        data: &[Vec<f32>],
    ) -> Vec<(usize, DeviceBuffer)> {
        layer_ids
            .iter()
            .zip(data)
            .map(|(&id, vals)| {
                let buf = cuda.alloc_from(vals).expect("alloc tap buf");
                (id, buf)
            })
            .collect()
    }

    fn empty_dims(hidden: usize, vocab: usize, max_context: usize) -> super::super::Dims {
        super::super::Dims {
            hidden,
            vocab,
            max_ffn: 256,
            head_count: 4,
            max_q_dim: 128,
            max_fused_q_dim: 128,
            max_kv_stride: 64,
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
            max_gate_concat: 0,
            has_v_norm: false,
            streams: 0,
            max_stream_rank: 0,
            max_ngram_embed: 0,
            max_qsa_heads: 0,
            max_qsa_head_dim: 0,
            max_qsa_keep: 0,
            max_qsa_selected_len: 0,
            max_qsa_blocks: 0,
            max_context,
        }
    }

    #[test]
    fn kv_sizing_caps_to_target_max_context_and_supports_rollback_lifecycle() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda");
        let blas = Blas::new(&cuda).expect("blas");
        let (cfg, weights, embed, lm_head) = synth_dspark_fixture();
        let mut cache = HashMap::new();
        let output = upload_weight(&cuda, &lm_head, &mut cache).expect("upload lm_head");
        let mut scratch = Scratch::new(&cuda, &empty_dims(128, 64, 64)).expect("scratch");

        let mut drafter = DeviceDSpark::load(&cuda, &cfg, &weights, 64, DeviceKvType::F16, false)
            .expect("load DeviceDSpark");
        assert_eq!(drafter.kind_name(), "dspark");
        assert_eq!(drafter.block_size(), 5);
        assert_eq!(drafter.max_draft_tokens(), 4);
        assert_eq!(
            drafter.cache_len, 64,
            "KV cache must cap to target max_context"
        );
        assert!(!drafter.has_ring_kv());
        assert!(!drafter.has_wrapped_kv());
        assert!(drafter.checkpoint_async(&cuda).expect("ckpt").is_none());

        let ctx = make_ctx(&cuda, &blas, &embed, &output, 128, 64, 1e-6);
        let prefix_len = 6usize;
        let prefix_data = synth_tap_data(2, prefix_len, 128, 500);
        let prefix_devs = upload_tap_pair(&cuda, &[0, 1], &prefix_data);
        drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: prefix_len,
                    hidden_taps: &prefix_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit prefix");
        assert_eq!(drafter.position(), prefix_len);

        let full_draft = drafter
            .draft_greedy(&ctx, &mut scratch, 3, 4)
            .expect("draft full");
        assert_eq!(full_draft.len(), 4);
        // Drafting does not advance committed position.
        assert_eq!(drafter.position(), prefix_len);

        // Verify taps + partial accept leaves position at prefix_len + 2.
        let verify_data = synth_tap_data(2, 5, 128, 600);
        let verify_devs = upload_tap_pair(&cuda, &[0, 1], &verify_data);
        drafter
            .on_verify_taps(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: prefix_len,
                    seq_len: 5,
                    hidden_taps: &verify_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("on_verify_taps");
        assert_eq!(drafter.position(), prefix_len);
        drafter.on_commit_block(&ctx, 2).expect("partial commit");
        assert_eq!(drafter.position(), prefix_len + 2);

        // Truncating back to prefix_len and drafting again must match exactly.
        drafter.truncate(&cuda, prefix_len).expect("truncate");
        assert_eq!(drafter.position(), prefix_len);
        let after_truncate = drafter
            .draft_greedy(&ctx, &mut scratch, 3, 4)
            .expect("draft after truncate");
        assert_eq!(after_truncate, full_draft);

        // Reset + re-commit the same prefix reproduces the exact same draft.
        drafter.reset(&cuda).expect("reset");
        assert_eq!(drafter.position(), 0);
        drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: prefix_len,
                    hidden_taps: &prefix_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("recommit");
        let after_reset = drafter
            .draft_greedy(&ctx, &mut scratch, 3, 4)
            .expect("draft after reset");
        assert_eq!(after_reset, full_draft);

        // Exceeding linear cache length fails loudly rather than wrapping.
        let overflow_buf = cuda.alloc_f32(60 * 128).expect("alloc overflow buf");
        let overflow_buf2 = cuda.alloc_f32(60 * 128).expect("alloc overflow buf");
        let overflow_devs = [(0usize, overflow_buf), (1usize, overflow_buf2)];
        let overflow_err = drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: prefix_len,
                    seq_len: 60,
                    hidden_taps: &overflow_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect_err("overflow must fail");
        assert!(
            overflow_err.to_string().contains("exceeds linear KV cache"),
            "{overflow_err}"
        );
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn minicpm5_dspark_matches_cpu_reference_greedy_draft_tokens() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let target_path = PathBuf::from("/work/models/mcf/MiniCPM5-2B/MiniCPM5-2B.k4m.mcf");
        let draft_path = PathBuf::from("/work/models/mcf/MiniCPM5-2B/MiniCPM5-2B-DSpark.k4m.mcf");
        if !target_path.is_file() || !draft_path.is_file() {
            return;
        }

        let target_opts = LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F16,
            disable_swa: false,
            load_mtp: false,
        };
        let target = load_model(&target_path, 128, &target_opts).expect("load target");
        let draft_file = ModelFile::map(&draft_path).expect("map draft");
        let hf_bytes = draft_file
            .section_bytes(mcf::SectionType::HF_CONFIG_JSON)
            .expect("draft hf config");
        let cfg = parse_dspark_config(hf_bytes).expect("parse dspark config");

        let mut cpu_draft: DSparkDraft =
            load_draft(&draft_file, hf_bytes, &cfg, &target, 128, &target_opts)
                .expect("load cpu dspark");
        let dev_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            disable_swa: false,
            load_mtp: false,
        };
        let dev_weights = mantle_engine::dspark::load_dspark_weights(&draft_file, &cfg, &dev_opts)
            .expect("load device dspark weights");

        let cuda = Cuda::new().expect("cuda");
        let blas = Blas::new(&cuda).expect("blas");
        let mut cache = HashMap::new();
        let output = upload_weight(&cuda, &target.output, &mut cache).expect("upload output");
        let mut scratch = Scratch::new(
            &cuda,
            &empty_dims(
                target.config.embedding_length,
                target.config.vocab_size,
                128,
            ),
        )
        .expect("scratch");
        let mut gpu_draft =
            DeviceDSpark::load(&cuda, &cfg, &dev_weights, 128, DeviceKvType::F16, true)
                .expect("load gpu dspark");

        let layer_ids: Vec<usize> = cfg.target_layer_ids.iter().map(|&v| v as usize).collect();
        let h = cfg.hidden_size as usize;
        let prefix_len = 5usize;
        let tap_data = synth_tap_data(layer_ids.len(), prefix_len, h, 9001);

        let mut cpu_taps = HiddenTaps::default();
        let layer_ids_i32: Vec<i32> = layer_ids.iter().map(|&v| v as i32).collect();
        cpu_taps
            .configure(&layer_ids_i32, prefix_len, target.layers.len(), h)
            .expect("configure cpu taps");
        for (slot, vals) in tap_data.iter().enumerate() {
            for r in 0..prefix_len {
                cpu_taps.store_row(slot as i32, r, &vals[r * h..(r + 1) * h]);
            }
        }
        cpu_draft
            .inject(&cpu_taps, 0, prefix_len)
            .expect("cpu inject");

        let ctx = make_ctx(
            &cuda,
            &blas,
            &target.embeddings,
            &output,
            h,
            cfg.vocab_size as usize,
            target.rms_epsilon,
        );
        let tap_devs = upload_tap_pair(&cuda, &layer_ids, &tap_data);
        gpu_draft
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: prefix_len,
                    hidden_taps: &tap_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("gpu inject");
        assert_eq!(gpu_draft.position(), cpu_draft.position());

        let anchor = 42i32;
        let n = gpu_draft.max_draft_tokens();
        let (cpu_tokens, cpu_conf) = cpu_draft.draft_block(anchor, n).expect("cpu draft_block");

        // Fast non-adaptive greedy path skips confidence scoring and D2H downloads.
        let gpu_tokens = gpu_draft
            .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
            .expect("gpu draft_greedy");
        assert_eq!(gpu_tokens, cpu_tokens, "GPU vs CPU DSpark draft mismatch");
        assert!(
            gpu_draft.last_draft_confidences().is_empty(),
            "non-adaptive greedy with confidence=0.0 must skip confidence downloads"
        );

        // With resident target embeddings and device markov_w1, graphed replay
        // matches CPU and eager DSpark across advancing positions (covering K4
        // gather_embedding_row_dev if MiniCPM5 uses K4 embeddings/markov_w1).
        if embedding_gatherable(&target.embeddings) {
            let resident_embed =
                upload_weight(&cuda, &target.embeddings, &mut cache).expect("upload target embed");
            let graphed_ctx = SidecarTargetCtx {
                resident_embedding: Some(&resident_embed),
                ..ctx
            };
            let env_graphs_enabled =
                graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
                    && cuda.profile_handle().is_none()
                    && !mantle_engine::profile::enabled();
            let mut graphed_draft =
                DeviceDSpark::load(&cuda, &cfg, &dev_weights, 128, DeviceKvType::F16, true)
                    .expect("load graphed minicpm5 dspark");
            let mut eager_draft =
                DeviceDSpark::load(&cuda, &cfg, &dev_weights, 128, DeviceKvType::F16, false)
                    .expect("load eager minicpm5 dspark");
            for d in [&mut graphed_draft, &mut eager_draft] {
                d.on_target_commit(
                    &graphed_ctx,
                    &SidecarCapturedTaps {
                        start_pos: 0,
                        seq_len: prefix_len,
                        hidden_taps: &tap_devs,
                        aux_prev_taps: &[],
                        final_hidden: None,
                        gdn_views: &[],
                        qsa_indices: &[],
                    },
                )
                .expect("inject prefix");
            }
            let extra_taps = synth_tap_data(layer_ids.len(), 2, h, 9002);
            for (step, step_anchor) in [anchor, 17i32, 99i32].into_iter().enumerate() {
                let (want_step, _) = if step == 0 {
                    (cpu_tokens.clone(), Vec::new())
                } else {
                    cpu_draft
                        .draft_block(step_anchor, n)
                        .expect("cpu draft_block step")
                };
                let got_g = graphed_draft
                    .draft_greedy(&graphed_ctx, &mut scratch, step_anchor as u32, n)
                    .expect("graphed minicpm5 draft");
                let got_e = eager_draft
                    .draft_greedy(&graphed_ctx, &mut scratch, step_anchor as u32, n)
                    .expect("eager minicpm5 draft");
                assert_eq!(got_g, got_e, "step {step}: graphed vs eager mismatch");
                assert_eq!(got_g, want_step, "step {step}: graphed vs CPU mismatch");
                if step < 2 {
                    let row_data: Vec<Vec<f32>> = extra_taps
                        .iter()
                        .map(|v| v[step * h..(step + 1) * h].to_vec())
                        .collect();
                    let mut cpu_row = HiddenTaps::default();
                    cpu_row
                        .configure(&layer_ids_i32, 1, target.layers.len(), h)
                        .expect("configure cpu row");
                    for (slot, vals) in row_data.iter().enumerate() {
                        cpu_row.store_row(slot as i32, 0, vals);
                    }
                    let row_devs = upload_tap_pair(&cuda, &layer_ids, &row_data);
                    let pos = prefix_len + step;
                    cpu_draft.inject(&cpu_row, pos, 1).expect("cpu step inject");
                    for d in [&mut graphed_draft, &mut eager_draft] {
                        d.on_target_commit(
                            &graphed_ctx,
                            &SidecarCapturedTaps {
                                start_pos: pos,
                                seq_len: 1,
                                hidden_taps: &row_devs,
                                aux_prev_taps: &[],
                                final_hidden: None,
                                gdn_views: &[],
                                qsa_indices: &[],
                            },
                        )
                        .expect("gpu step inject");
                    }
                }
            }
            assert_eq!(eager_draft.draft_graph_stats().graph_launches, 0);
            if env_graphs_enabled && matches!(graphed_draft.markov_w1, MarkovW1Storage::Device(_)) {
                let stats = graphed_draft.draft_graph_stats();
                assert_eq!(stats.direct_launches, 1, "minicpm5 warmup direct_launches");
                assert_eq!(stats.graph_launches, 2, "minicpm5 graph_launches");
                assert_eq!(graphed_draft.draft_execs.execs.len(), 1);
                assert!(
                    stats.fallback_reasons.is_empty(),
                    "unexpected graph fallback: {:?}",
                    stats.fallback_reasons
                );
                eprintln!(
                    "minicpm5 dspark graph stats: direct={} graph={} cached={} embed_layout={:?}",
                    stats.direct_launches,
                    stats.graph_launches,
                    graphed_draft.draft_execs.execs.len(),
                    resident_embed.layout,
                );
            }
        }

        // Enabling confidence scores every slot and matches the CPU confidence head.
        gpu_draft.set_confidence(0.5).expect("set_confidence");
        let gpu_tokens_conf = gpu_draft
            .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
            .expect("gpu draft_greedy with confidence");
        assert_eq!(gpu_tokens_conf, cpu_tokens);
        let gpu_conf = gpu_draft.last_draft_confidences();
        assert_eq!(gpu_conf.len(), cpu_conf.len());
        let mut max_err = 0.0f32;
        for (slot, (&gc, &cc)) in gpu_conf.iter().zip(&cpu_conf).enumerate() {
            let err = (gc - cc).abs();
            max_err = max_err.max(err);
            assert!(
                err <= 2e-2,
                "slot {slot}: gpu conf {gc} vs cpu conf {cc} (err {err})"
            );
        }
        eprintln!(
            "dspark confidence parity max_abs_err = {max_err:.6e} (gpu={gpu_conf:?}, cpu={cpu_conf:?})"
        );

        // Adaptive truncation modes and zero-draft slot-0 rejection.
        gpu_draft.set_confidence(0.0).expect("clear confidence");
        for criterion in [
            AdaptiveCriterion::PerTokenConfidence,
            AdaptiveCriterion::CumulativeConfidence,
            AdaptiveCriterion::LogitMargin,
            AdaptiveCriterion::Top1Prob,
        ] {
            // Impossible threshold with min_tokens=0 must reject slot 0 (actual_n == 0).
            gpu_draft.set_adaptive_draft(Some(AdaptiveDraft {
                criterion,
                threshold: f32::MAX,
                min_tokens: 0,
                adapt_block_len: true,
            }));
            let rejected = gpu_draft
                .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
                .expect("adaptive reject slot 0");
            assert!(
                rejected.is_empty(),
                "{criterion:?}: expected actual_n==0, got {rejected:?}"
            );
            assert_eq!(
                gpu_draft.current_block_len, 2,
                "{criterion:?}: zero-draft round resets adaptive block len to 2"
            );

            // Permissive threshold keeps the full greedy block verbatim.
            gpu_draft.set_adaptive_draft(Some(AdaptiveDraft {
                criterion,
                threshold: 0.0,
                min_tokens: 0,
                adapt_block_len: false,
            }));
            let full = gpu_draft
                .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
                .expect("adaptive permissive");
            assert_eq!(full, cpu_tokens, "{criterion:?}: permissive mismatch");

            // min_tokens=2 retains at least 2 slots even when threshold is impossible.
            gpu_draft.set_adaptive_draft(Some(AdaptiveDraft {
                criterion,
                threshold: f32::MAX,
                min_tokens: 2,
                adapt_block_len: false,
            }));
            let floored = gpu_draft
                .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
                .expect("adaptive min_tokens");
            assert_eq!(floored.len(), 2, "{criterion:?}: expected min_tokens=2");
            assert_eq!(floored, cpu_tokens[..2]);
        }

        // Verify adapt_block_len controller delegates to next_adaptive_block_len.
        gpu_draft.set_adaptive_draft(Some(AdaptiveDraft {
            criterion: AdaptiveCriterion::PerTokenConfidence,
            threshold: 0.0,
            min_tokens: 0,
            adapt_block_len: true,
        }));
        let _ = gpu_draft
            .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
            .expect("seed block len");
        gpu_draft.on_round_accepted(0);
        assert_eq!(gpu_draft.current_block_len, 2);
        let two = gpu_draft
            .draft_greedy(&ctx, &mut scratch, anchor as u32, n)
            .expect("block len 2");
        assert_eq!(two.len(), 2);
        gpu_draft.on_round_accepted(2);
        assert_eq!(gpu_draft.current_block_len, 4);
    }

    #[test]
    fn dspark_cuda_graph_matches_eager_across_advancing_positions() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let cuda = Cuda::new().expect("cuda");
        let blas = Blas::new(&cuda).expect("blas");
        let (cfg, weights, embed, lm_head) = synth_dspark_fixture();
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &embed, &mut cache).expect("upload embed");
        let output = upload_weight(&cuda, &lm_head, &mut cache).expect("upload lm_head");
        let mut scratch = Scratch::new(&cuda, &empty_dims(128, 64, 64)).expect("scratch");
        let env_graphs_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
                && cuda.profile_handle().is_none()
                && !mantle_engine::profile::enabled();

        let base_ctx = SidecarTargetCtx {
            resident_embedding: Some(&resident_embed),
            ..make_ctx(&cuda, &blas, &embed, &output, 128, 64, 1e-6)
        };
        let init_len = 4usize;
        let init_taps = synth_tap_data(2, init_len, 128, 700);
        let init_devs = upload_tap_pair(&cuda, &[0, 1], &init_taps);
        let step_taps = synth_tap_data(2, 3, 128, 800);

        for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
            let mut eager =
                DeviceDSpark::load(&cuda, &cfg, &weights, 64, kv_type, false).expect("load eager");
            let mut graphed =
                DeviceDSpark::load(&cuda, &cfg, &weights, 64, kv_type, true).expect("load graphed");
            assert!(
                matches!(graphed.markov_w1, MarkovW1Storage::Device(_)),
                "synth markov_w1 should be device-resident"
            );
            for d in [&mut eager, &mut graphed] {
                d.on_target_commit(
                    &base_ctx,
                    &SidecarCapturedTaps {
                        start_pos: 0,
                        seq_len: init_len,
                        hidden_taps: &init_devs,
                        aux_prev_taps: &[],
                        final_hidden: None,
                        gdn_views: &[],
                        qsa_indices: &[],
                    },
                )
                .expect("commit init prefix");
            }

            let mut round_outputs = Vec::new();
            for (step, anchor) in [3u32, 11, 27, 45].into_iter().enumerate() {
                let got_e = eager
                    .draft_greedy(&base_ctx, &mut scratch, anchor, 4)
                    .expect("eager draft");
                let got_g = graphed
                    .draft_greedy(&base_ctx, &mut scratch, anchor, 4)
                    .expect("graphed draft");
                assert_eq!(got_g, got_e, "kv={kv_type:?} step={step}: graph vs eager");
                round_outputs.push(got_e);

                if step < 3 {
                    let row_data: Vec<Vec<f32>> = step_taps
                        .iter()
                        .map(|v| v[step * 128..(step + 1) * 128].to_vec())
                        .collect();
                    let row_devs = upload_tap_pair(&cuda, &[0, 1], &row_data);
                    let pos = init_len + step;
                    for d in [&mut eager, &mut graphed] {
                        d.on_target_commit(
                            &base_ctx,
                            &SidecarCapturedTaps {
                                start_pos: pos,
                                seq_len: 1,
                                hidden_taps: &row_devs,
                                aux_prev_taps: &[],
                                final_hidden: None,
                                gdn_views: &[],
                                qsa_indices: &[],
                            },
                        )
                        .expect("commit step tap");
                    }
                }
            }

            assert_eq!(eager.draft_graph_stats().graph_launches, 0);
            if env_graphs_enabled {
                let stats = graphed.draft_graph_stats();
                assert_eq!(
                    stats.direct_launches, 1,
                    "kv={kv_type:?}: expected 1 warmup"
                );
                assert_eq!(
                    stats.graph_launches, 3,
                    "kv={kv_type:?}: expected 3 graph launches across 4 advancing positions"
                );
                assert_eq!(
                    graphed.draft_execs.execs.len(),
                    1,
                    "kv={kv_type:?}: single graph should be reused across positions"
                );
                assert!(
                    stats.fallback_reasons.is_empty(),
                    "kv={kv_type:?}: unexpected fallback {:?}",
                    stats.fallback_reasons
                );
            } else {
                assert_eq!(graphed.draft_graph_stats().graph_launches, 0);
            }

            // Truncating back to pos=5 must match round 1 and reuse the cached graph.
            graphed.truncate(&cuda, init_len + 1).expect("truncate");
            let after_trunc = graphed
                .draft_greedy(&base_ctx, &mut scratch, 11, 4)
                .expect("draft after truncate");
            assert_eq!(after_trunc, round_outputs[1]);

            // Reset + re-commit init prefix must match round 0 and reuse the cached graph.
            for d in [&mut eager, &mut graphed] {
                d.reset(&cuda).expect("reset");
                d.on_target_commit(
                    &base_ctx,
                    &SidecarCapturedTaps {
                        start_pos: 0,
                        seq_len: init_len,
                        hidden_taps: &init_devs,
                        aux_prev_taps: &[],
                        final_hidden: None,
                        gdn_views: &[],
                        qsa_indices: &[],
                    },
                )
                .expect("recommit");
            }
            let after_reset = graphed
                .draft_greedy(&base_ctx, &mut scratch, 3, 4)
                .expect("draft after reset");
            assert_eq!(after_reset, round_outputs[0]);

            // Changing draft length n=2 warms and caches a second graph entry.
            let got_e2 = eager
                .draft_greedy(&base_ctx, &mut scratch, 3, 2)
                .expect("eager n=2");
            let got_g2_warm = graphed
                .draft_greedy(&base_ctx, &mut scratch, 3, 2)
                .expect("graphed n=2 warm");
            let got_g2_replay = graphed
                .draft_greedy(&base_ctx, &mut scratch, 3, 2)
                .expect("graphed n=2 replay");
            assert_eq!(got_g2_warm, got_e2);
            assert_eq!(got_g2_replay, got_e2);

            if env_graphs_enabled {
                let stats = graphed.draft_graph_stats();
                assert_eq!(
                    stats.direct_launches, 2,
                    "kv={kv_type:?}: n=4 + n=2 warmups"
                );
                assert_eq!(
                    stats.graph_launches, 6,
                    "kv={kv_type:?}: 3 advancing + trunc + reset + n=2 capture/launch"
                );
                assert_eq!(graphed.draft_execs.execs.len(), 2);
                assert!(stats.fallback_reasons.is_empty());
                eprintln!(
                    "dspark synth graph stats kv={kv_type:?}: direct={} graph={} cached={}",
                    stats.direct_launches,
                    stats.graph_launches,
                    graphed.draft_execs.execs.len()
                );
            }
        }

        // Exercise embedding_norm, multipliers, softcap, and padded output rows inside the graph.
        let embed_norm_buf = cuda.alloc_from(&vec![1.05f32; 128]).expect("embed_norm");
        let mut padded_bytes = Vec::with_capacity(80 * 128 * 2);
        padded_bytes.extend_from_slice(match &lm_head {
            Weight::Dense { mat, .. } => mat.raw(),
            _ => unreachable!(),
        });
        for _ in 0..(16 * 128) {
            padded_bytes.extend_from_slice(&0x4200u16.to_le_bytes()); // +3.0 BF16 padding rows
        }
        let padded_weight = Weight::Dense {
            name: "lm_head_padded".to_string(),
            mat: Mat::from_owned(80, 128, ModelDType::BF16, padded_bytes).expect("padded mat"),
        };
        let padded_output =
            upload_weight(&cuda, &padded_weight, &mut cache).expect("upload padded output");
        let scaled_ctx = SidecarTargetCtx {
            resident_embedding: Some(&resident_embed),
            embedding_norm: Some(&embed_norm_buf),
            output: &padded_output,
            embedding_multiplier: 1.25,
            mu_p_scale: 0.9,
            lm_head_multiplier: 1.15,
            final_logit_softcap: 20.0,
            ..base_ctx
        };
        let mut eager_scaled =
            DeviceDSpark::load(&cuda, &cfg, &weights, 64, DeviceKvType::F16, false)
                .expect("load eager scaled");
        let mut graphed_scaled =
            DeviceDSpark::load(&cuda, &cfg, &weights, 64, DeviceKvType::F16, true)
                .expect("load graphed scaled");
        for d in [&mut eager_scaled, &mut graphed_scaled] {
            d.on_target_commit(
                &scaled_ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: init_len,
                    hidden_taps: &init_devs,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit scaled");
        }
        for anchor in [5u32, 19, 31] {
            let want = eager_scaled
                .draft_greedy(&scaled_ctx, &mut scratch, anchor, 4)
                .expect("eager scaled");
            let got = graphed_scaled
                .draft_greedy(&scaled_ctx, &mut scratch, anchor, 4)
                .expect("graphed scaled");
            assert_eq!(got, want, "scaled/padded/normed anchor={anchor}");
        }
        if env_graphs_enabled {
            let stats = graphed_scaled.draft_graph_stats();
            assert_eq!(stats.direct_launches, 1);
            assert_eq!(stats.graph_launches, 2);
            assert!(stats.fallback_reasons.is_empty());
        }
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn minicpm5_dspark_zero_draft_falls_back_to_single_token_forward() {
        let _gpu_guard = mantle_testkit::gpu_lock();
        let target_path = PathBuf::from("/work/models/mcf/MiniCPM5-2B/MiniCPM5-2B.k4m.mcf");
        let draft_path = PathBuf::from("/work/models/mcf/MiniCPM5-2B/MiniCPM5-2B-DSpark.k4m.mcf");
        if !target_path.is_file() || !draft_path.is_file() {
            return;
        }
        let cuda = Cuda::new().expect("cuda");
        let opts = crate::device::DeviceOptions {
            max_context: 128,
            kv_type: DeviceKvType::F16,
            ..Default::default()
        };
        let mut dev =
            crate::device::DeviceModel::load(cuda, &target_path, &opts).expect("load target cuda");
        let base_tok = dev.forward_token_argmax(42).expect("base step");
        dev.reset().expect("reset before zero-draft test");

        let draft_file = ModelFile::map(&draft_path).expect("map draft");
        let hf_bytes = draft_file
            .section_bytes(mcf::SectionType::HF_CONFIG_JSON)
            .expect("draft config")
            .to_vec();
        let target_file = ModelFile::map(&target_path).expect("map target");
        let target_hf_bytes = target_file
            .section_bytes(mcf::SectionType::HF_CONFIG_JSON)
            .expect("target config");
        let target_hf = mantle_engine::load_hf_config_bytes(target_hf_bytes).expect("parse target");
        dev.attach_dspark(&draft_path, &target_hf)
            .expect("attach dspark");
        dev.set_sidecar_confidence(0.5).expect("valid confidence");
        assert!(dev.set_sidecar_confidence(1.5).is_err());
        assert!(dev.set_sidecar_confidence(-0.1).is_err());
        assert!(dev.set_sidecar_confidence(f64::NAN).is_err());
        dev.set_sidecar_confidence(0.0).expect("clear confidence");
        let env_graphs_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref());
        assert_eq!(
            dev.graphs.enabled, env_graphs_enabled,
            "target graphs flag should track MANTLE_CUDA_GRAPHS"
        );
        assert!(
            dev.resident_embedding.is_some(),
            "MiniCPM5-2B target embedding should be resident"
        );
        use mantle_engine::generate::SpeculativeDraft;
        let mut tok = 42i32;
        for _ in 0..3 {
            let (_, next_tok) = dev
                .speculate_greedy(tok, 6)
                .expect("sidecar speculate_greedy")
                .expect("attached dspark ok");
            tok = next_tok;
        }
        let stats = dev
            .sidecar
            .as_deref()
            .expect("sc")
            .draft_graph_stats()
            .expect("dspark stats");
        eprintln!("attached minicpm5 dspark graph stats: {stats:?}");
        if env_graphs_enabled {
            assert_eq!(stats.direct_launches, 1, "attached warmup");
            assert_eq!(stats.graph_launches, 2, "attached capture + replay");
            assert!(stats.fallback_reasons.is_empty());
        } else {
            assert_eq!(stats.graph_launches, 0);
        }
        dev.reset().expect("reset before zero-draft test");
        dev.sidecar = None;

        // Verify DeviceModel::speculate_greedy handles actual_n==0 identically to
        // forward_token_argmax when DeviceDSpark rejects slot 0.
        let dspark_cfg = parse_dspark_config(&hf_bytes).expect("parse dspark cfg");
        let dev_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            disable_swa: false,
            load_mtp: false,
        };
        let dspark_w =
            mantle_engine::dspark::load_dspark_weights(&draft_file, &dspark_cfg, &dev_opts)
                .expect("load dspark weights");
        let mut adaptive_dspark = DeviceDSpark::load(
            &dev.cuda,
            &dspark_cfg,
            &dspark_w,
            128,
            DeviceKvType::F16,
            true,
        )
        .expect("load adaptive dspark");
        adaptive_dspark.set_adaptive_draft(Some(AdaptiveDraft {
            criterion: AdaptiveCriterion::PerTokenConfidence,
            threshold: f32::MAX,
            min_tokens: 0,
            adapt_block_len: true,
        }));
        dev.sidecar = Some(Box::new(adaptive_dspark));
        let (acc, next_tok) = dev
            .speculate_greedy(42, 6)
            .expect("sidecar speculate_greedy")
            .expect("zero-draft fallback ok");
        assert_eq!(acc, vec![42]);
        assert_eq!(next_tok, base_tok as i32);
        assert_eq!(dev.last_round_drafted(), Some(0));
        assert_eq!(dev.pos, 1);
        assert_eq!(dev.sidecar.as_deref().expect("sc").position(), 1);
    }
}
