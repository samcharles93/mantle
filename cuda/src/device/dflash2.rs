//! CUDA device implementation of the DFlash 2 sidecar speculative drafter.
//!
//! Keeps the 5-layer (or N-layer) DFlash 2 backbone, two-tap grouped dynamic
//! convolutions, sliding-window ring KV caches (F16 or Q8), and selector
//! projection resident on GPU, while placing the large `[vocab, rank]`
//! predecessor/successor codebooks on host RAM or device VRAM according to
//! [`DraftCodebookPlacement`].

use std::collections::{HashMap, HashSet};

use mantle_engine::DFlash2Config;
use mantle_engine::dflash2::{DFlash2LayerWeights, DFlash2Weights, SelectorSoftcapMode};
use mantle_engine::dspark::{
    AdaptiveCriterion, AdaptiveDraft, next_adaptive_block_len, should_stop_after_logits,
};
use mantle_engine::model::Mat;
use mantle_engine::runtime::Weight;
use mcf::DType as ModelDType;

use super::kv_cache::{DeviceKvSnapshot, DeviceKvStorage, allocate_kv_storage};
use super::looped::copy_d2d;
use super::prefill::{Gemm, GemmScratch};
use super::sidecar::{
    DeviceSidecarDrafter, DraftCodebookPlacement, SidecarCapturedTaps, SidecarCheckpoint,
    SidecarTapSpec, SidecarTargetCtx, account_buf, account_resident, collect_hidden_tap_refs,
    collect_kv_vram, ensure_dev_buf, load_target_token_row, store_kv_rows,
};
use super::{
    BoundedGraphs, DeviceError, DeviceKvType, MmaTerms, Resident, ResidentLayout, TableFormat,
    WeightCache, branch_scale, graphs_env_enabled, host_embedding_row, require_device_embedding,
    require_device_weight, shape, unsupported, upload_values, upload_weight,
};
use crate::graph::capture_graph;
use crate::profile::{Cost, Op, span};
use crate::sigma::sigma_block_attention_ext_clamped;
use crate::{
    Blas, Cuda, DFLASH_TOPK_MAX_K, DFLASH_TOPK_MAX_ROWS, DeviceBuffer, DflashSuccessor,
    GatherWeight, LM_HEAD_SCREEN_BATCH_MAX_ROWS, LM_HEAD_SCREEN_BATCH_MAX_TOPK, LmHeadScreen,
    PinnedBuffer, SigmaBlockAttnExtArgs, SigmaPrefixKv, add_vectors_n, apply_rope_rows,
    apply_rope_rows_dev, argmax_into_n, batch_topk_logits, copy_strided_rows,
    dflash_candidate_score, gather_codebook_rows_bf16, grouped_dynamic_conv2, lm_head_gather_dot,
    lm_head_screen_supported_cols, logit_softcap_n, quant_decode_quantize_x_batch, rmsnorm_rows,
    scale_f32_in_place_n, silu_mul_n,
};

/// Maximum target tap rows projected per chunk during `on_target_commit` so
/// prefill tap projection uses bounded scratch regardless of prompt length.
const DFLASH2_TAP_CHUNK_CAP: usize = 64;

/// Extra VRAM headroom kept free when `DraftCodebookPlacement::Auto` decides
/// whether to upload both `[vocab, rank]` codebooks to the GPU.
const DFLASH2_AUTO_CODEBOOK_HEADROOM: usize = 512usize << 20;

/// Maximum captured Stage-1 CUDA graphs cached per drafter instance.
const DFLASH2_GRAPH_CAP: usize = 16;

/// Profiler operation attributed to every DFlash 2 GEMM, attention, conv,
/// screened-head, and selector span so sidecar drafting stays separate from
/// target-model buckets.
const DFLASH2_PROFILE_OP: Op = Op::SidecarDraft;

pub(super) trait StashedVerifyBlock {
    const COMMIT_LABEL: &'static str;
    fn verify_seq_len_mut(&mut self) -> &mut usize;
    fn verify_taps_mut(&mut self) -> &mut Vec<DeviceBuffer>;
    fn commit_stashed(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        tap_refs: &[&DeviceBuffer],
        accepted_count: usize,
    ) -> Result<(), DeviceError>;
}

pub(super) fn commit_stashed_block<T: StashedVerifyBlock>(
    owner: &mut T,
    ctx: &SidecarTargetCtx<'_>,
    accepted_count: usize,
) -> Result<(), DeviceError> {
    if accepted_count == 0 {
        *owner.verify_seq_len_mut() = 0;
        return Ok(());
    }
    let verify_seq_len = *owner.verify_seq_len_mut();
    if accepted_count > verify_seq_len {
        return Err(shape(
            T::COMMIT_LABEL,
            format!(
                "accepted_count {accepted_count} exceeds stashed verify_seq_len {verify_seq_len}"
            ),
        ));
    }
    let stashed = std::mem::take(owner.verify_taps_mut());
    let tap_refs: Vec<&DeviceBuffer> = stashed.iter().collect();
    let res = owner.commit_stashed(ctx, &tap_refs, accepted_count);
    *owner.verify_taps_mut() = stashed;
    res?;
    *owner.verify_seq_len_mut() = 0;
    Ok(())
}

pub(super) fn apply_draft_confidence(
    target: &mut f64,
    last_draft_conf: &mut Vec<f32>,
    confidence: f64,
) -> Result<(), DeviceError> {
    if !(0.0..=1.0).contains(&confidence) {
        return Err(unsupported(format!(
            "draft confidence {confidence} outside [0, 1]"
        )));
    }
    *target = confidence;
    if confidence == 0.0 {
        last_draft_conf.clear();
    }
    Ok(())
}

pub(super) fn update_adaptive_block_len(
    adaptive: Option<AdaptiveDraft>,
    max_tokens: usize,
    last_block_n: usize,
    last_actual_n: usize,
    accepted_drafts: usize,
    current_block_len: &mut usize,
) {
    if let Some(policy) = adaptive
        && policy.adapt_block_len
    {
        if max_tokens < 2 || last_actual_n == 0 {
            *current_block_len = 2.min(max_tokens.max(1));
        } else {
            *current_block_len =
                next_adaptive_block_len(last_block_n, last_actual_n, accepted_drafts, max_tokens);
        }
    }
}

/// Device-resident weights for one DFlash 2 transformer + conv layer.
struct DeviceDFlash2Layer {
    input_layernorm: DeviceBuffer,
    post_attention_layernorm: DeviceBuffer,
    attn_conv_base: DeviceBuffer,
    attn_conv_proj: Resident,
    q_proj: Resident,
    k_proj: Resident,
    v_proj: Resident,
    o_proj: Resident,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    mlp_conv_base: DeviceBuffer,
    mlp_conv_proj: Resident,
    gate_proj: Resident,
    up_proj: Resident,
    down_proj: Resident,
}

impl DeviceDFlash2Layer {
    fn from_weights(
        cuda: &Cuda,
        w: &DFlash2LayerWeights,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let p = format!("dflash2.layers.{}", w.index);
        for (mat, label) in [
            (&w.attention_conv_kernel_projection, "attn_conv_proj"),
            (&w.q_proj, "q_proj"),
            (&w.k_proj, "k_proj"),
            (&w.v_proj, "v_proj"),
            (&w.o_proj, "o_proj"),
            (&w.mlp_conv_kernel_projection, "mlp_conv_proj"),
            (&w.gate_proj, "gate_proj"),
            (&w.up_proj, "up_proj"),
            (&w.down_proj, "down_proj"),
        ] {
            require_device_weight(mat, &format!("{p}.{label}"))?;
        }
        Ok(Self {
            input_layernorm: upload_values(cuda, &w.input_layernorm)?,
            post_attention_layernorm: upload_values(cuda, &w.post_attention_layernorm)?,
            attn_conv_base: upload_values(cuda, &w.attention_conv_base_kernel)?,
            attn_conv_proj: upload_weight(cuda, &w.attention_conv_kernel_projection, cache)?,
            q_proj: upload_weight(cuda, &w.q_proj, cache)?,
            k_proj: upload_weight(cuda, &w.k_proj, cache)?,
            v_proj: upload_weight(cuda, &w.v_proj, cache)?,
            o_proj: upload_weight(cuda, &w.o_proj, cache)?,
            q_norm: upload_values(cuda, &w.q_norm)?,
            k_norm: upload_values(cuda, &w.k_norm)?,
            mlp_conv_base: upload_values(cuda, &w.mlp_conv_base_kernel)?,
            mlp_conv_proj: upload_weight(cuda, &w.mlp_conv_kernel_projection, cache)?,
            gate_proj: upload_weight(cuda, &w.gate_proj, cache)?,
            up_proj: upload_weight(cuda, &w.up_proj, cache)?,
            down_proj: upload_weight(cuda, &w.down_proj, cache)?,
        })
    }

    fn collect_vram(&self, addrs: &mut HashSet<usize>, total: &mut usize) {
        for buf in [
            &self.input_layernorm,
            &self.post_attention_layernorm,
            &self.attn_conv_base,
            &self.q_norm,
            &self.k_norm,
            &self.mlp_conv_base,
        ] {
            account_buf(buf, addrs, total);
        }
        for res in [
            &self.attn_conv_proj,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.mlp_conv_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ] {
            account_resident(res, addrs, total);
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum CodebookStorage {
    Device {
        pred: DeviceBuffer,
        succ: DeviceBuffer,
    },
    Host {
        pred: Weight,
        succ: Weight,
        stage1_pinned: PinnedBuffer,
        pred_row: Vec<f32>,
        succ_row: Vec<f32>,
        q_vec: Vec<f32>,
    },
}

impl CodebookStorage {
    fn collect_vram(&self, addrs: &mut HashSet<usize>, total: &mut usize) {
        if let Self::Device { pred, succ } = self {
            account_buf(pred, addrs, total);
            account_buf(succ, addrs, total);
        }
    }
}

/// Preallocated scratch buffers for tap projection, block forward, and path selection.
struct DFlash2Scratch {
    // Tap ingestion buffers (cap = DFLASH2_TAP_CHUNK_CAP).
    tap_cat: DeviceBuffer,
    proj_ctx: DeviceBuffer,
    ctx_normed: DeviceBuffer,
    k_ctx: DeviceBuffer,
    k_ctx_norm: DeviceBuffer,
    v_ctx: DeviceBuffer,
    // Block forward buffers (cap = block_size).
    h_row0_tmp: DeviceBuffer,
    h_row0: DeviceBuffer,
    h_in: DeviceBuffer,
    h: DeviceBuffer,
    h_out: DeviceBuffer,
    normed: DeviceBuffer,
    conv_dyn: DeviceBuffer,
    conv_out: DeviceBuffer,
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
    // Selector buffers (cap = max_draft = block_size - 1).
    logits: DeviceBuffer,
    logits_padded: Option<DeviceBuffer>,
    cand_ids: DeviceBuffer,
    cand_vals: DeviceBuffer,
    h_sel: DeviceBuffer,
    pred_id_dev: DeviceBuffer,
    pred_vec: DeviceBuffer,
    scores: DeviceBuffer,
    best_k_idx: DeviceBuffer,
    screen_xq: Option<DeviceBuffer>,
    screen_xs: Option<DeviceBuffer>,
    screen_scores_scratch: Option<DeviceBuffer>,
    screen_ids: Option<DeviceBuffer>,
    screen_cand_scores: Option<DeviceBuffer>,
    screen_local_idx: Option<DeviceBuffer>,
    screen_ids_host: Vec<i32>,
    screen_local_host: Vec<i32>,
    gemm: GemmScratch,
}

impl DFlash2Scratch {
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
        conv_groups: usize,
        vocab: usize,
        rank: usize,
        top_k: usize,
    ) -> Result<Self, DeviceError> {
        let max_draft = block_size - 1;
        let dyn_cols = 4 * conv_groups;
        let gemm_cap = tap_cap.max(block_size);
        let gemm_widest = hidden.max(taps_dim).max(q_dim).max(inter);
        let gemm_blocks = gemm_widest.div_ceil(32);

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
            h_in: cuda.alloc_f32(block_size * hidden)?,
            h: cuda.alloc_f32(block_size * hidden)?,
            h_out: cuda.alloc_f32(block_size * hidden)?,
            normed: cuda.alloc_f32(block_size * hidden)?,
            conv_dyn: cuda.alloc_f32(block_size * dyn_cols)?,
            conv_out: cuda.alloc_f32(block_size * hidden)?,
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
            cand_ids: cuda.alloc_i32(max_draft * top_k)?,
            cand_vals: cuda.alloc_f32(max_draft * top_k)?,
            h_sel: cuda.alloc_f32(max_draft * rank)?,
            pred_id_dev: cuda.alloc_i32(1)?,
            pred_vec: cuda.alloc_f32(rank)?,
            scores: cuda.alloc_f32(top_k)?,
            best_k_idx: cuda.alloc_i32(1)?,
            screen_xq: None,
            screen_xs: None,
            screen_scores_scratch: None,
            screen_ids: None,
            screen_cand_scores: None,
            screen_local_idx: None,
            screen_ids_host: Vec::new(),
            screen_local_host: Vec::new(),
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
            &self.h_in,
            &self.h,
            &self.h_out,
            &self.normed,
            &self.conv_dyn,
            &self.conv_out,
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
            &self.cand_ids,
            &self.cand_vals,
            &self.h_sel,
            &self.pred_id_dev,
            &self.pred_vec,
            &self.scores,
            &self.best_k_idx,
            &self.gemm.xq,
            &self.gemm.xsc,
            &self.gemm.xq2,
            &self.gemm.xsc2,
        ] {
            account_buf(buf, addrs, total);
        }
        for opt in [
            &self.logits_padded,
            &self.screen_xq,
            &self.screen_xs,
            &self.screen_scores_scratch,
            &self.screen_ids,
            &self.screen_cand_scores,
            &self.screen_local_idx,
        ]
        .into_iter()
        .flatten()
        {
            account_buf(opt, addrs, total);
        }
        for b in &self.gemm.bf16 {
            account_buf(b, addrs, total);
        }
    }
}

fn gather_weight_for_screen<'a>(res: &'a Resident, vocab: usize) -> Option<GatherWeight<'a>> {
    let vocab = vocab.min(res.rows);
    let primary = &res.buffers.primary;
    let scales = res.buffers.scales.as_deref();
    let sub = res.buffers.sub_scales.as_deref();
    match res.layout {
        ResidentLayout::DenseBf16 => Some(GatherWeight::Bf16 {
            weights: primary,
            vocab,
            stride: res.stride,
        }),
        ResidentLayout::CachedInt8 { blocks_per_row } => Some(GatherWeight::Q8 {
            q: primary,
            scales: scales?,
            vocab,
            blocks_per_row,
        }),
        ResidentLayout::RawK4 { blocks_per_row } => Some(GatherWeight::K4 {
            q: primary,
            super_scales: scales?,
            sub_scales: sub?,
            vocab,
            blocks_per_row,
        }),
        ResidentLayout::RawK6 { blocks_per_row } => Some(GatherWeight::K6 {
            q: primary,
            super_scales: scales?,
            sub_scales: sub?,
            vocab,
            blocks_per_row,
        }),
        ResidentLayout::RawTable {
            blocks_per_row,
            format: TableFormat::Nq4 { group },
        } => Some(GatherWeight::Nq4 {
            q: primary,
            scales: scales?,
            vocab,
            blocks_per_row,
            groups_per_row: res.cols.div_ceil(group),
            group,
        }),
        ResidentLayout::RawAq4 {
            blocks_per_row,
            group,
            form,
        } => Some(GatherWeight::Aq4 {
            codes: primary,
            scales: scales?,
            bias: sub?,
            vocab,
            blocks_per_row,
            groups_per_row: res.cols.div_ceil(group),
            group,
            form,
        }),
        _ => None,
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let is_nan = (bits & 0x7fff_ffff) > 0x7f80_0000;
    if is_nan {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }
}

fn dense_bf16_mat(weight: &Weight) -> Option<&Mat> {
    match weight {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. }
            if mat.dtype == ModelDType::BF16 && mat.stride == mat.cols =>
        {
            Some(mat)
        }
        _ => None,
    }
}

/// Computes `(best_idx, top1_prob, margin)` from a slot's `top_k` candidate
/// selector scores without allocating. `top1_prob` is the softmax probability of
/// the highest-scoring candidate within the shortlisted `top_k` set; `margin`
/// is `best - second_best` (`INFINITY` when only one candidate is finite).
fn selector_slot_stats(scores: &[f32]) -> (usize, f32, f32) {
    let mut best_j = 0usize;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    let mut found = false;
    for (j, &sc) in scores.iter().enumerate() {
        if sc.is_nan() {
            continue;
        }
        if !found || sc > best {
            if found {
                second = best;
            }
            best = sc;
            best_j = j;
            found = true;
        } else if sc > second {
            second = sc;
        }
    }
    if !found || !best.is_finite() {
        return (best_j, 0.0, 0.0);
    }
    let margin = if second.is_finite() {
        best - second
    } else {
        f32::INFINITY
    };
    let mut sum_exp = 0.0f32;
    for &sc in scores {
        if sc.is_finite() {
            sum_exp += (sc - best).exp();
        }
    }
    let top1_prob = if sum_exp > 0.0 && sum_exp.is_finite() {
        (1.0 / sum_exp).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (best_j, top1_prob, margin)
}

/// Softmax probability of `chosen_id` among `cand_ids`/`scores` within the
/// shortlisted `top_k` set, returning `0.0` when scores are non-finite or the
/// token is absent.
fn selector_token_prob(cand_ids: &[i32], scores: &[f32], chosen_id: i32) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut chosen_score: Option<f32> = None;
    for (&cid, &sc) in cand_ids.iter().zip(scores) {
        if sc.is_finite() {
            if sc > best {
                best = sc;
            }
            if cid == chosen_id && chosen_score.is_none_or(|prev| sc > prev) {
                chosen_score = Some(sc);
            }
        }
    }
    let Some(target) = chosen_score else {
        return 0.0;
    };
    let mut sum_exp = 0.0f32;
    for &sc in scores {
        if sc.is_finite() {
            sum_exp += (sc - best).exp();
        }
    }
    if sum_exp > 0.0 && sum_exp.is_finite() {
        ((target - best).exp() / sum_exp).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Default lossless adaptive truncation policy for DFlash 2.
///
/// On host-offloaded MoE targets (`host_expert_layers > 0`), verify latency
/// scales nearly linearly with the number of drafted tokens because each
/// additional token widens the active expert set read from host RAM. Truncating
/// uncertain slots (`top1_prob < 0.50`, including skipping verification when
/// slot 0 is uncertain) prunes low-probability prose drafts while preserving
/// exact greedy target parity and full acceptance on high-confidence math/code
/// spans. All-GPU targets keep fixed-length drafting by default.
pub(super) fn default_dflash2_adaptive(host_expert_layers: usize) -> Option<AdaptiveDraft> {
    if host_expert_layers > 0 {
        Some(AdaptiveDraft {
            criterion: AdaptiveCriterion::Top1Prob,
            threshold: 0.50,
            min_tokens: 0,
            adapt_block_len: false,
        })
    } else {
        None
    }
}

/// Parses an explicit `MANTLE_DFLASH2_ADAPTIVE` override (`off`,
/// `prob:<threshold>[:min<m>][:adapt]`, or `margin:<threshold>[:min<m>][:adapt]`).
/// Returns `None` when unset or invalid so callers keep their default policy.
pub(super) fn parse_dflash2_adaptive_spec(raw: &str) -> Option<Option<AdaptiveDraft>> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("none")
        || s == "0"
        || s.eq_ignore_ascii_case("false")
    {
        return Some(None);
    }
    let mut parts = s.split(':');
    let criterion = match parts.next()?.to_ascii_lowercase().as_str() {
        "prob" | "top1" => AdaptiveCriterion::Top1Prob,
        "margin" => AdaptiveCriterion::LogitMargin,
        _ => return None,
    };
    let threshold: f32 = parts.next()?.parse().ok()?;
    if !threshold.is_finite() || threshold < 0.0 {
        return None;
    }
    let mut min_tokens = 0usize;
    let mut adapt_block_len = false;
    for part in parts {
        if let Some(rest) = part.strip_prefix("min") {
            min_tokens = rest.parse().ok()?;
        } else if part.eq_ignore_ascii_case("adapt") {
            adapt_block_len = true;
        } else {
            return None;
        }
    }
    Some(Some(AdaptiveDraft {
        criterion,
        threshold,
        min_tokens,
        adapt_block_len,
    }))
}

fn upload_codebook_bf16(
    cuda: &Cuda,
    weight: &Weight,
    vocab: usize,
    rank: usize,
) -> Result<DeviceBuffer, DeviceError> {
    let elems = vocab
        .checked_mul(rank)
        .ok_or_else(|| shape(weight.name(), "codebook element count overflows usize"))?;
    let buf = cuda.alloc_bf16(elems)?;
    if let Some(mat) = dense_bf16_mat(weight) {
        let bytes = elems * 2;
        if mat.raw().len() < bytes {
            return Err(shape(
                weight.name(),
                format!("payload {} bytes, expected {bytes}", mat.raw().len()),
            ));
        }
        buf.upload_bytes(cuda, &mat.raw()[..bytes])?;
        return Ok(buf);
    }

    const CHUNK_ROWS: usize = 1024;
    let mut row_f32 = vec![0.0f32; rank];
    let mut chunk_bytes = vec![0u8; CHUNK_ROWS.min(vocab) * rank * 2];
    let mut row0 = 0usize;
    while row0 < vocab {
        let rows = (vocab - row0).min(CHUNK_ROWS);
        let needed_bytes = rows * rank * 2;
        for r in 0..rows {
            host_embedding_row(weight, (row0 + r) as u32, &mut row_f32)?;
            let dst = &mut chunk_bytes[r * rank * 2..(r + 1) * rank * 2];
            for (d, &val) in row_f32.iter().enumerate() {
                let le = f32_to_bf16_bits(val).to_le_bytes();
                dst[d * 2] = le[0];
                dst[d * 2 + 1] = le[1];
            }
        }
        buf.upload_bytes_at(cuda, row0 * rank, &chunk_bytes[..needed_bytes])?;
        row0 += rows;
    }
    cuda.synchronize()?;
    Ok(buf)
}

fn gather_host_bf16_row_into_f32(
    mat: &Mat,
    row: usize,
    rank: usize,
    out: &mut [f32],
    name: &str,
) -> Result<(), DeviceError> {
    if row >= mat.rows {
        return Err(DeviceError::TokenOutOfRange {
            token: row as u32,
            vocab: mat.rows,
        });
    }
    let (chunks, _) = mat.raw().as_chunks::<2>();
    let start = row * mat.stride;
    let slice = chunks
        .get(start..start + rank)
        .ok_or_else(|| shape(name, "BF16 codebook row out of bounds"))?;
    for (dst, pair) in out[..rank].iter_mut().zip(slice) {
        *dst = mcf::bf16_to_f32(u16::from_le_bytes(*pair));
    }
    Ok(())
}

fn dot_host_bf16_row(mat: &Mat, row: usize, q_vec: &[f32], name: &str) -> Result<f32, DeviceError> {
    let rank = q_vec.len();
    if row >= mat.rows {
        return Err(DeviceError::TokenOutOfRange {
            token: row as u32,
            vocab: mat.rows,
        });
    }
    let (chunks, _) = mat.raw().as_chunks::<2>();
    let start = row * mat.stride;
    let slice = chunks
        .get(start..start + rank)
        .ok_or_else(|| shape(name, "BF16 codebook row out of bounds"))?;
    let mut acc = 0.0f32;
    for (&q, pair) in q_vec.iter().zip(slice) {
        acc = q.mul_add(mcf::bf16_to_f32(u16::from_le_bytes(*pair)), acc);
    }
    Ok(acc)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct DFlash2GraphKey {
    b: usize,
    screen_ready: bool,
    screen_k: usize,
    output_ptr: usize,
    output_scales_ptr: usize,
    output_sub_scales_ptr: usize,
    screen_ptr: usize,
    kv_epoch: u64,
    mma_terms: u8,
    scale_bits: u32,
    unary_softcap_bits: u32,
    eff_vocab: usize,
    out_rows: usize,
}

struct Stage1Params<'a> {
    n: usize,
    b: usize,
    scale: f32,
    unary_softcap: f32,
    eff_vocab: usize,
    screen: Option<(&'a LmHeadScreen, GatherWeight<'a>, usize)>,
}

/// CUDA-resident DFlash 2 sidecar speculative drafter.
pub(super) struct DeviceDFlash2 {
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
    mask_token_id: usize,
    conv_group_size: usize,
    conv_groups: usize,
    selector_rank: usize,
    selector_top_k: usize,
    sliding_window: usize,
    cache_len: usize,
    rotary_half: usize,
    rms_eps: f32,
    output_multiplier: f32,
    final_logit_softcap: f32,
    is_causal: bool,
    selector_softcap_mode: SelectorSoftcapMode,
    tap_chunk_cap: usize,
    fc: Resident,
    hidden_norm: DeviceBuffer,
    norm: DeviceBuffer,
    embed_tokens: Option<Weight>,
    layers: Vec<DeviceDFlash2Layer>,
    hidden_projection: Resident,
    codebooks: CodebookStorage,
    inv_freq: DeviceBuffer,
    prefix_len_dev: DeviceBuffer,
    min_prefix_pos_dev: DeviceBuffer,
    kv: Vec<DeviceKvStorage>,
    verify_taps: Vec<DeviceBuffer>,
    verify_start_pos: usize,
    verify_seq_len: usize,
    scratch: DFlash2Scratch,
    draft_graphs: BoundedGraphs<DFlash2GraphKey>,
    kv_epoch: u64,
    allow_graphs: bool,
    draft_graphs_disabled: bool,
    host_embed_row: Vec<f32>,
    host_cand_ids: Vec<i32>,
    host_scores: Vec<f32>,
    confidence: f64,
    last_draft_conf: Vec<f32>,
    adaptive: Option<AdaptiveDraft>,
    auto_adaptive: Option<AdaptiveDraft>,
    adaptive_explicit: bool,
    current_block_len: usize,
    last_block_n: usize,
    last_actual_n: usize,
    pos: usize,
    max_written_pos: usize,
    valid_start: usize,
    vram_bytes: usize,
}

impl DeviceDFlash2 {
    /// Uploads DFlash 2 weights, allocates per-layer SWA ring KV caches, and
    /// places the `[vocab, rank]` codebooks on host or device according to
    /// `codebook_placement` and remaining free VRAM.
    pub(super) fn load(
        cuda: &Cuda,
        _blas: &Blas,
        cfg: &DFlash2Config,
        weights: &DFlash2Weights,
        kv_type: DeviceKvType,
        codebook_placement: DraftCodebookPlacement,
    ) -> Result<Self, DeviceError> {
        let dims = mantle_engine::dflash2::resolve_dflash2_dims(cfg)
            .map_err(|e| shape("dflash2.config", e.to_string()))?;
        if weights.layers.len() != dims.num_layers {
            return Err(shape(
                "dflash2.layers",
                format!(
                    "got {} layers, expected {}",
                    weights.layers.len(),
                    dims.num_layers
                ),
            ));
        }
        let max_draft = dims.block_size - 1;
        if max_draft > DFLASH_TOPK_MAX_ROWS {
            return Err(unsupported(format!(
                "DFlash2 max_draft={max_draft} exceeds DFLASH_TOPK_MAX_ROWS ({DFLASH_TOPK_MAX_ROWS})"
            )));
        }
        if dims.selector_top_k > DFLASH_TOPK_MAX_K {
            return Err(unsupported(format!(
                "DFlash2 selector_top_k={} exceeds DFLASH_TOPK_MAX_K ({DFLASH_TOPK_MAX_K})",
                dims.selector_top_k
            )));
        }
        let effective_kv_type = match kv_type {
            DeviceKvType::F16 => DeviceKvType::F16,
            DeviceKvType::Q8 | DeviceKvType::Fp4 => DeviceKvType::Q8,
        };

        require_device_weight(&weights.fc, "dflash2.fc")?;
        require_device_weight(&weights.hidden_projection, "dflash2.hidden_projection")?;
        require_device_embedding(&weights.predecessor_codebook)?;
        require_device_embedding(&weights.successor_codebook)?;
        if let Some(emb) = &weights.embed_tokens {
            require_device_embedding(emb)?;
        }

        let target_layer_ids: Vec<usize> = cfg
            .target_layer_ids
            .iter()
            .map(|&id| {
                usize::try_from(id).map_err(|_| {
                    shape(
                        "dflash2.target_layer_ids",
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
        let hidden_projection = upload_weight(cuda, &weights.hidden_projection, &mut cache)?;

        let mut layers = Vec::with_capacity(dims.num_layers);
        for lw in &weights.layers {
            layers.push(DeviceDFlash2Layer::from_weights(cuda, lw, &mut cache)?);
        }

        let inv_freq_host: Vec<f64> = (0..dims.rotary_half)
            .map(|i| {
                1.0 / dims
                    .rope_theta
                    .powf((2 * i) as f64 / (dims.rotary_half * 2) as f64)
            })
            .collect();
        let inv_freq = cuda.alloc_from_f64(&inv_freq_host)?;
        let prefix_len_dev = cuda.alloc_i32(1)?;
        prefix_len_dev.upload_i32(cuda, &[0i32])?;
        let min_prefix_pos_dev = cuda.alloc_i32(1)?;
        min_prefix_pos_dev.upload_i32(cuda, &[0i32])?;

        let cache_len = if dims.sliding_window > 0 {
            dims.sliding_window
        } else if cfg.max_position_embeddings > 0 {
            (cfg.max_position_embeddings as usize).min(4096)
        } else {
            2048
        };
        let mut kv = Vec::with_capacity(dims.num_layers);
        for _ in 0..dims.num_layers {
            kv.push(allocate_kv_storage(
                cuda,
                effective_kv_type,
                cache_len,
                dims.kv_dim,
            )?);
        }

        let num_taps = target_layer_ids.len();
        let mut verify_taps = Vec::with_capacity(num_taps);
        for _ in 0..num_taps {
            verify_taps.push(cuda.alloc_f32(dims.block_size * dims.hidden)?);
        }

        let tap_chunk_cap = DFLASH2_TAP_CHUNK_CAP.min(cache_len).max(1);
        let scratch = DFlash2Scratch::new(
            cuda,
            tap_chunk_cap,
            dims.block_size,
            dims.hidden,
            num_taps * dims.hidden,
            dims.q_dim,
            dims.kv_dim,
            dims.intermediate,
            dims.conv_groups,
            dims.vocab_size,
            dims.selector_rank,
            dims.selector_top_k,
        )?;

        let codebook_bf16_bytes = dims
            .vocab_size
            .checked_mul(dims.selector_rank)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| shape("dflash2.codebooks", "codebook size overflows usize"))?;
        let (free_vram, _) = cuda.mem_info()?;
        let use_device_codebooks = match codebook_placement {
            DraftCodebookPlacement::Host => false,
            DraftCodebookPlacement::Device => true,
            DraftCodebookPlacement::Auto => {
                free_vram >= codebook_bf16_bytes.saturating_add(DFLASH2_AUTO_CODEBOOK_HEADROOM)
            }
        };

        let codebooks = if use_device_codebooks {
            CodebookStorage::Device {
                pred: upload_codebook_bf16(
                    cuda,
                    &weights.predecessor_codebook,
                    dims.vocab_size,
                    dims.selector_rank,
                )?,
                succ: upload_codebook_bf16(
                    cuda,
                    &weights.successor_codebook,
                    dims.vocab_size,
                    dims.selector_rank,
                )?,
            }
        } else {
            let init_words = max_draft
                .checked_mul(dims.selector_rank + 2 * dims.selector_top_k)
                .ok_or_else(|| shape("dflash2.codebooks", "host stage1 buffer size overflows"))?;
            CodebookStorage::Host {
                pred: weights.predecessor_codebook.clone(),
                succ: weights.successor_codebook.clone(),
                stage1_pinned: PinnedBuffer::new(cuda, init_words.max(1))?,
                pred_row: vec![0.0f32; dims.selector_rank],
                succ_row: vec![0.0f32; dims.selector_rank],
                q_vec: vec![0.0f32; dims.selector_rank],
            }
        };

        let mut addrs = HashSet::new();
        let mut vram_bytes = 0usize;
        account_resident(&fc, &mut addrs, &mut vram_bytes);
        account_buf(&hidden_norm, &mut addrs, &mut vram_bytes);
        account_buf(&norm, &mut addrs, &mut vram_bytes);
        account_resident(&hidden_projection, &mut addrs, &mut vram_bytes);
        for layer in &layers {
            layer.collect_vram(&mut addrs, &mut vram_bytes);
        }
        account_buf(&inv_freq, &mut addrs, &mut vram_bytes);
        account_buf(&prefix_len_dev, &mut addrs, &mut vram_bytes);
        account_buf(&min_prefix_pos_dev, &mut addrs, &mut vram_bytes);
        collect_kv_vram(&kv, &mut addrs, &mut vram_bytes);
        for buf in &verify_taps {
            account_buf(buf, &mut addrs, &mut vram_bytes);
        }
        scratch.collect_vram(&mut addrs, &mut vram_bytes);
        codebooks.collect_vram(&mut addrs, &mut vram_bytes);

        Ok(Self {
            tap_spec,
            target_layer_ids,
            block_size: dims.block_size,
            hidden: dims.hidden,
            intermediate: dims.intermediate,
            num_heads: dims.num_heads,
            num_kv_heads: dims.num_kv_heads,
            head_dim: dims.head_dim,
            q_dim: dims.q_dim,
            kv_dim: dims.kv_dim,
            vocab_size: dims.vocab_size,
            mask_token_id: dims.mask_token_id,
            conv_group_size: dims.conv_group_size,
            conv_groups: dims.conv_groups,
            selector_rank: dims.selector_rank,
            selector_top_k: dims.selector_top_k,
            sliding_window: dims.sliding_window,
            cache_len,
            rotary_half: dims.rotary_half,
            rms_eps: dims.rms_eps,
            output_multiplier: dims.output_multiplier,
            final_logit_softcap: dims.final_logit_softcap,
            is_causal: dims.is_causal,
            selector_softcap_mode: dims.selector_softcap_mode,
            tap_chunk_cap,
            fc,
            hidden_norm,
            norm,
            embed_tokens: weights.embed_tokens.clone(),
            layers,
            hidden_projection,
            codebooks,
            inv_freq,
            prefix_len_dev,
            min_prefix_pos_dev,
            kv,
            verify_taps,
            verify_start_pos: 0,
            verify_seq_len: 0,
            scratch,
            draft_graphs: BoundedGraphs::new(DFLASH2_GRAPH_CAP),
            kv_epoch: 0,
            allow_graphs: true,
            draft_graphs_disabled: false,
            host_embed_row: vec![0.0f32; dims.hidden],
            host_cand_ids: vec![0i32; max_draft * dims.selector_top_k],
            host_scores: vec![0.0f32; dims.selector_top_k],
            confidence: 0.0,
            last_draft_conf: Vec::with_capacity(max_draft),
            adaptive: None,
            auto_adaptive: None,
            adaptive_explicit: false,
            current_block_len: max_draft,
            last_block_n: 0,
            last_actual_n: 0,
            pos: 0,
            max_written_pos: 0,
            valid_start: 0,
            vram_bytes,
        })
    }

    /// Configures lossless confidence-adaptive draft truncation on this
    /// drafter. Passing `None` restores fixed-length drafting.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn set_adaptive_draft(&mut self, adaptive: Option<AdaptiveDraft>) {
        self.adaptive = adaptive;
        self.adaptive_explicit = true;
        if adaptive.is_none() {
            self.current_block_len = self.max_draft_tokens();
        }
    }

    /// Configures adaptive draft truncation from load-time auto defaults or an
    /// explicit environment override. Auto defaults yield to explicit
    /// `--draft-tokens` overrides; explicit env policies stay active.
    pub(super) fn configure_adaptive_draft(
        &mut self,
        auto_default: Option<AdaptiveDraft>,
        explicit_override: Option<Option<AdaptiveDraft>>,
    ) {
        self.auto_adaptive = auto_default;
        match explicit_override {
            Some(policy) => {
                self.adaptive_explicit = true;
                self.adaptive = policy;
            }
            None => {
                self.adaptive_explicit = false;
                self.adaptive = auto_default;
            }
        }
        if self.adaptive.is_none() {
            self.current_block_len = self.max_draft_tokens();
        }
    }

    fn sync_prefix_bounds(&self, cuda: &Cuda) -> Result<(), DeviceError> {
        let pos_i32 = i32::try_from(self.pos)
            .map_err(|_| shape("dflash2.prefix", "position overflows i32"))?;
        let valid_i32 = i32::try_from(self.valid_start)
            .map_err(|_| shape("dflash2.prefix", "valid_start overflows i32"))?;
        self.prefix_len_dev
            .upload_bytes_at(cuda, 0, &pos_i32.to_le_bytes())?;
        self.min_prefix_pos_dev
            .upload_bytes_at(cuda, 0, &valid_i32.to_le_bytes())?;
        Ok(())
    }

    #[cfg(test)]
    fn last_slot_scores(&self, cuda: &Cuda) -> Vec<f32> {
        let top_k = self.selector_top_k;
        match self.codebooks {
            CodebookStorage::Host { .. } => self.host_scores[..top_k].to_vec(),
            CodebookStorage::Device { .. } => {
                let mut scores = vec![0.0f32; top_k];
                self.scratch
                    .scores
                    .download(cuda, &mut scores)
                    .expect("download scores");
                scores
            }
        }
    }

    fn collect_hidden_tap_refs<'a>(
        &self,
        taps: &'a SidecarCapturedTaps<'_>,
        target_hidden: usize,
    ) -> Result<Vec<&'a DeviceBuffer>, DeviceError> {
        collect_hidden_tap_refs(
            "dflash2.taps",
            &self.target_layer_ids,
            self.hidden,
            taps,
            target_hidden,
        )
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
                "dflash2.commit",
                format!("expected start_pos {}, got {start_pos}", self.pos),
            ));
        }
        let num_taps = self.target_layer_ids.len();
        if tap_bufs.len() != num_taps {
            return Err(shape(
                "dflash2.commit",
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
            if chunk_len == 1 {
                for (tap_i, buf) in tap_bufs.iter().enumerate() {
                    copy_d2d(ctx.cuda, &self.scratch.tap_cat, tap_i * h, buf, row0 * h, h)?;
                }
            } else {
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
            }

            gemm.project(
                DFLASH2_PROFILE_OP,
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
                .map_err(|_| shape("dflash2.commit", "chunk position overflows i32"))?;

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                gemm.project(
                    DFLASH2_PROFILE_OP,
                    &mut self.scratch.gemm,
                    &layer.k_proj,
                    &self.scratch.ctx_normed,
                    &mut self.scratch.k_ctx,
                    chunk_len,
                )?;
                gemm.project_again(
                    DFLASH2_PROFILE_OP,
                    &mut self.scratch.gemm,
                    &layer.v_proj,
                    &self.scratch.ctx_normed,
                    &mut self.scratch.v_ctx,
                    chunk_len,
                )?;
                {
                    let _s = span!(
                        ctx.cuda,
                        DFLASH2_PROFILE_OP,
                        Cost::traffic(0),
                        "dflash2 L{layer_idx} ctx_kv_store [{chunk_len}]"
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
                        "DFlash2",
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
        self.max_written_pos = self.max_written_pos.max(self.pos);
        self.valid_start = self
            .valid_start
            .max(self.pos.saturating_sub(self.cache_len));
        self.sync_prefix_bounds(ctx.cuda)?;
        Ok(())
    }

    fn load_token_row_into_h_row0(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        token: u32,
        emb_scale: f32,
    ) -> Result<(), DeviceError> {
        load_target_token_row(
            ctx,
            self.embed_tokens.as_ref(),
            token,
            emb_scale,
            self.hidden,
            &mut self.scratch.h_row0_tmp,
            &mut self.scratch.h_row0,
            &mut self.host_embed_row,
        )
    }

    fn run_block_layers(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mma_terms: MmaTerms,
        b: usize,
    ) -> Result<(), DeviceError> {
        let h_dim = self.hidden;
        let gemm = Gemm::new(cuda, blas, mma_terms);
        let attn_scale = 1.0 / (self.head_dim as f32).sqrt();
        let dyn_elems = b * 4 * self.conv_groups;
        let h_elems = b * h_dim;
        let q_elems = b * self.q_dim;
        let kv_elems = b * self.kv_dim;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rmsnorm_rows(
                cuda,
                &mut self.scratch.normed,
                &self.scratch.h,
                &layer.input_layernorm,
                self.rms_eps,
                h_dim,
                b,
            )?;
            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.attn_conv_proj,
                &self.scratch.normed,
                &mut self.scratch.conv_dyn,
                b,
            )?;
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} attn_conv_pre [{b}]"
                );
                grouped_dynamic_conv2(
                    cuda,
                    &*self.scratch.normed.view(0, h_elems)?,
                    &layer.attn_conv_base,
                    &*self.scratch.conv_dyn.view(0, dyn_elems)?,
                    &mut *self.scratch.conv_out.view(0, h_elems)?,
                    b,
                    h_dim,
                    self.conv_group_size,
                    0,
                )?;
            }

            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.q_proj,
                &self.scratch.conv_out,
                &mut self.scratch.q,
                b,
            )?;
            gemm.project_again(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.k_proj,
                &self.scratch.conv_out,
                &mut self.scratch.k_blk,
                b,
            )?;
            gemm.project_again(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.v_proj,
                &self.scratch.conv_out,
                &mut self.scratch.v_blk,
                b,
            )?;

            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} qk_norm_rope [{b}]"
                );
                rmsnorm_rows(
                    cuda,
                    &mut self.scratch.q_normed,
                    &self.scratch.q,
                    &layer.q_norm,
                    self.rms_eps,
                    self.head_dim,
                    b * self.num_heads,
                )?;
                rmsnorm_rows(
                    cuda,
                    &mut self.scratch.k_normed,
                    &self.scratch.k_blk,
                    &layer.k_norm,
                    self.rms_eps,
                    self.head_dim,
                    b * self.num_kv_heads,
                )?;

                apply_rope_rows_dev(
                    cuda,
                    &mut self.scratch.q_normed,
                    &self.inv_freq,
                    &self.prefix_len_dev,
                    0,
                    1.0,
                    self.head_dim,
                    self.rotary_half,
                    self.num_heads,
                    b,
                )?;
                apply_rope_rows_dev(
                    cuda,
                    &mut self.scratch.k_normed,
                    &self.inv_freq,
                    &self.prefix_len_dev,
                    0,
                    1.0,
                    self.head_dim,
                    self.rotary_half,
                    self.num_kv_heads,
                    b,
                )?;
            }

            let prefix = match &self.kv[layer_idx] {
                DeviceKvStorage::F16 { k, v } => SigmaPrefixKv::F16 {
                    k,
                    v,
                    cache_len: self.cache_len,
                },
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
                    cache_len: self.cache_len,
                },
                DeviceKvStorage::Fp4 { .. } | DeviceKvStorage::Specache(_) => {
                    return Err(unsupported("DFlash2 draft KV supports F16 and Q8"));
                }
            };
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} attn [{b}]"
                );
                sigma_block_attention_ext_clamped(
                    cuda,
                    SigmaBlockAttnExtArgs {
                        q: &*self.scratch.q_normed.view(0, q_elems)?,
                        k_blk: &*self.scratch.k_normed.view(0, kv_elems)?,
                        v_blk: &*self.scratch.v_blk.view(0, kv_elems)?,
                        prefix,
                        out: &mut *self.scratch.attn_out.view(0, q_elems)?,
                        block_len: b,
                        prefix_len: 0,
                        prefix_len_dev: Some(&self.prefix_len_dev),
                        sink_logits: None,
                        sparse_indices: None,
                        sparse_len: 0,
                        guided: false,
                        causal_in_block: self.is_causal,
                        ring: true,
                        kv_stride: self.kv_dim,
                        head_dim: self.head_dim,
                        n_head: self.num_heads,
                        kv_heads: self.num_kv_heads,
                        scale: attn_scale,
                        softcap: 0.0,
                        window: self.sliding_window,
                    },
                    0,
                    Some(&self.min_prefix_pos_dev),
                )?;
            }

            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.o_proj,
                &self.scratch.attn_out,
                &mut self.scratch.proj,
                b,
            )?;
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} attn_conv_post [{b}]"
                );
                grouped_dynamic_conv2(
                    cuda,
                    &*self.scratch.proj.view(0, h_elems)?,
                    &layer.attn_conv_base,
                    &*self.scratch.conv_dyn.view(0, dyn_elems)?,
                    &mut *self.scratch.conv_out.view(0, h_elems)?,
                    b,
                    h_dim,
                    self.conv_group_size,
                    1,
                )?;
                add_vectors_n(cuda, &mut self.scratch.h, &self.scratch.conv_out, h_elems)?;

                rmsnorm_rows(
                    cuda,
                    &mut self.scratch.normed,
                    &self.scratch.h,
                    &layer.post_attention_layernorm,
                    self.rms_eps,
                    h_dim,
                    b,
                )?;
            }
            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.mlp_conv_proj,
                &self.scratch.normed,
                &mut self.scratch.conv_dyn,
                b,
            )?;
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} mlp_conv_pre [{b}]"
                );
                grouped_dynamic_conv2(
                    cuda,
                    &*self.scratch.normed.view(0, h_elems)?,
                    &layer.mlp_conv_base,
                    &*self.scratch.conv_dyn.view(0, dyn_elems)?,
                    &mut *self.scratch.conv_out.view(0, h_elems)?,
                    b,
                    h_dim,
                    self.conv_group_size,
                    0,
                )?;
            }
            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.gate_proj,
                &self.scratch.conv_out,
                &mut self.scratch.gate,
                b,
            )?;
            gemm.project_again(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.up_proj,
                &self.scratch.conv_out,
                &mut self.scratch.up,
                b,
            )?;
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} silu_mul [{b}]"
                );
                silu_mul_n(
                    cuda,
                    &mut self.scratch.act,
                    &self.scratch.gate,
                    &self.scratch.up,
                    b * self.intermediate,
                )?;
            }
            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &layer.down_proj,
                &self.scratch.act,
                &mut self.scratch.proj,
                b,
            )?;
            {
                let _s = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 L{layer_idx} mlp_conv_post [{b}]"
                );
                grouped_dynamic_conv2(
                    cuda,
                    &*self.scratch.proj.view(0, h_elems)?,
                    &layer.mlp_conv_base,
                    &*self.scratch.conv_dyn.view(0, dyn_elems)?,
                    &mut *self.scratch.conv_out.view(0, h_elems)?,
                    b,
                    h_dim,
                    self.conv_group_size,
                    1,
                )?;
                add_vectors_n(cuda, &mut self.scratch.h, &self.scratch.conv_out, h_elems)?;
            }
        }

        rmsnorm_rows(
            cuda,
            &mut self.scratch.h_out,
            &self.scratch.h,
            &self.norm,
            self.rms_eps,
            h_dim,
            b,
        )?;
        Ok(())
    }

    fn score_slot_on_device(
        &mut self,
        cuda: &Cuda,
        slot: usize,
        pred_tok: u32,
    ) -> Result<(), DeviceError> {
        let top_k = self.selector_top_k;
        let rank = self.selector_rank;
        let vocab = self.vocab_size;

        let CodebookStorage::Device { pred, succ } = &self.codebooks else {
            return Err(shape(
                "dflash2.selector",
                "device slot scoring requires device codebooks",
            ));
        };
        let pred_i32 = i32::try_from(pred_tok)
            .map_err(|_| shape("dflash2.selector", "pred_tok overflows i32"))?;
        self.scratch
            .pred_id_dev
            .upload_bytes_at(cuda, 0, &pred_i32.to_le_bytes())?;
        let _s = span!(
            cuda,
            DFLASH2_PROFILE_OP,
            Cost::traffic(0),
            "dflash2 selector_score [{top_k}x{rank}]"
        );
        gather_codebook_rows_bf16(
            cuda,
            pred,
            &self.scratch.pred_id_dev,
            &mut self.scratch.pred_vec,
            vocab,
            rank,
            1,
        )?;
        dflash_candidate_score(
            cuda,
            &*self.scratch.cand_vals.view(slot * top_k, top_k)?,
            &self.scratch.pred_vec,
            &*self.scratch.h_sel.view(slot * rank, rank)?,
            DflashSuccessor::IndexedBf16 {
                codebook: succ,
                cand_ids: &*self.scratch.cand_ids.view(slot * top_k, top_k)?,
                vocab,
            },
            &mut self.scratch.scores,
            top_k,
            rank,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_slots_on_host(
        &mut self,
        cuda: &Cuda,
        anchor: u32,
        n: usize,
        eff_vocab: usize,
        softcap: f32,
        screen_k: Option<usize>,
        mut sample_candidates: Option<&mut super::sidecar::SampleCandidateFn<'_>>,
    ) -> Result<Vec<i32>, DeviceError> {
        let top_k = self.selector_top_k;
        let rank = self.selector_rank;
        let vocab = self.vocab_size;
        let h_sel_len = n * rank;
        let cand_vals_len = n * top_k;
        let ids_words = match screen_k {
            Some(sk) => n * sk + n * top_k,
            None => n * top_k,
        };
        let total_words = h_sel_len + cand_vals_len + ids_words;

        let CodebookStorage::Host {
            pred,
            succ,
            stage1_pinned,
            pred_row,
            succ_row,
            q_vec,
        } = &mut self.codebooks
        else {
            return Err(shape(
                "dflash2.selector",
                "host slot scoring requires host codebooks",
            ));
        };
        if stage1_pinned.len() < total_words {
            *stage1_pinned = PinnedBuffer::new(cuda, total_words)?;
        }

        let off_h = 0usize;
        let off_v = h_sel_len;
        let off_ids = off_v + cand_vals_len;
        self.scratch
            .h_sel
            .download_words_into_pinned_at(cuda, stage1_pinned, off_h, h_sel_len)?;
        self.scratch.cand_vals.download_words_into_pinned_at(
            cuda,
            stage1_pinned,
            off_v,
            cand_vals_len,
        )?;
        if let Some(sk) = screen_k {
            let screen_ids = self
                .scratch
                .screen_ids
                .as_ref()
                .expect("preallocated screen_ids");
            let local_idx = self
                .scratch
                .screen_local_idx
                .as_ref()
                .expect("preallocated screen_local_idx");
            screen_ids.download_words_into_pinned_at(cuda, stage1_pinned, off_ids, n * sk)?;
            local_idx.download_words_into_pinned_at(
                cuda,
                stage1_pinned,
                off_ids + n * sk,
                n * top_k,
            )?;
        } else {
            self.scratch.cand_ids.download_words_into_pinned_at(
                cuda,
                stage1_pinned,
                off_ids,
                n * top_k,
            )?;
        }
        cuda.synchronize()?;

        let pinned_i32 = stage1_pinned.as_i32_slice();
        if let Some(sk) = screen_k {
            let screen_ids_host = &pinned_i32[off_ids..off_ids + n * sk];
            let local_host = &pinned_i32[off_ids + n * sk..off_ids + n * sk + n * top_k];
            for r in 0..n {
                for j in 0..top_k {
                    let loc = local_host[r * top_k + j] as usize;
                    self.host_cand_ids[r * top_k + j] = screen_ids_host[r * sk + loc];
                }
            }
        } else {
            self.host_cand_ids[..n * top_k]
                .copy_from_slice(&pinned_i32[off_ids..off_ids + n * top_k]);
        }

        let pinned_f32 = stage1_pinned.as_slice();
        let h_sel_host = &pinned_f32[off_h..off_h + h_sel_len];
        let cand_vals_host = &pinned_f32[off_v..off_v + cand_vals_len];
        let apply_after_softcap =
            self.selector_softcap_mode == SelectorSoftcapMode::AfterCorrection && softcap > 0.0;
        let pred_bf16 = dense_bf16_mat(pred);
        let succ_bf16 = dense_bf16_mat(succ);

        let need_conf = self.confidence > 0.0;
        let adaptive = self.adaptive;
        self.last_draft_conf.clear();
        let mut proposed = Vec::with_capacity(n);
        let mut pred_tok = anchor;
        for slot in 0..n {
            if let Some(mat) = pred_bf16 {
                gather_host_bf16_row_into_f32(mat, pred_tok as usize, rank, pred_row, pred.name())?;
            } else {
                host_embedding_row(pred, pred_tok, pred_row)?;
            }
            let h_slot = &h_sel_host[slot * rank..(slot + 1) * rank];
            for ((q, &p), &h) in q_vec[..rank].iter_mut().zip(&pred_row[..rank]).zip(h_slot) {
                *q = p * h;
            }

            let unary_slot = &cand_vals_host[slot * top_k..(slot + 1) * top_k];
            let cids_slot = &self.host_cand_ids[slot * top_k..(slot + 1) * top_k];
            for (j, (&cid, &unary)) in cids_slot.iter().zip(unary_slot).enumerate() {
                let mut sc = if cid < 0 || (cid as usize) >= vocab {
                    f32::NEG_INFINITY
                } else {
                    let dot = if let Some(mat) = succ_bf16 {
                        dot_host_bf16_row(mat, cid as usize, &q_vec[..rank], succ.name())?
                    } else {
                        host_embedding_row(succ, cid as u32, succ_row)?;
                        let mut acc = 0.0f32;
                        for (&q, &s) in q_vec[..rank].iter().zip(&succ_row[..rank]) {
                            acc = q.mul_add(s, acc);
                        }
                        acc
                    };
                    unary + dot
                };
                if apply_after_softcap {
                    sc = softcap * (sc / softcap).tanh();
                }
                self.host_scores[j] = sc;
            }

            let (best_j, top1_prob, margin) = selector_slot_stats(&self.host_scores[..top_k]);
            if let Some(policy) = adaptive
                && should_stop_after_logits(policy, slot, margin, top1_prob)
            {
                break;
            }

            let (chosen, chosen_prob) = if let Some(sampler) = sample_candidates.as_deref_mut() {
                let pairs: Vec<(usize, f32)> = cids_slot
                    .iter()
                    .zip(&self.host_scores[..top_k])
                    .map(|(&id, &sc)| (id as usize, sc))
                    .collect();
                let tok = sampler(&pairs);
                let prob = if need_conf {
                    selector_token_prob(cids_slot, &self.host_scores[..top_k], tok)
                } else {
                    0.0
                };
                (tok, prob)
            } else {
                (cids_slot[best_j], top1_prob)
            };

            if chosen < 0 || (chosen as usize) >= eff_vocab {
                return Err(DeviceError::TokenOutOfRange {
                    token: chosen.max(0) as u32,
                    vocab: eff_vocab,
                });
            }
            proposed.push(chosen);
            if need_conf {
                self.last_draft_conf.push(chosen_prob);
            }
            pred_tok = chosen as u32;
        }
        Ok(proposed)
    }

    fn graphs_active(&self, ctx: &SidecarTargetCtx<'_>) -> bool {
        self.allow_graphs
            && !self.draft_graphs_disabled
            && ctx.cuda.profile_handle().is_none()
            && !mantle_engine::profile::enabled()
            && graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
    }

    fn run_stage1_direct(
        &mut self,
        cuda: &Cuda,
        ctx: &SidecarTargetCtx<'_>,
        params: &Stage1Params<'_>,
    ) -> Result<(), DeviceError> {
        // Reset reuse tracking and restore `h` from `h_in` so warm-up, capture,
        // and replay see identical input state even though layers mutate `h`.
        self.scratch.gemm.reuse = Default::default();
        copy_d2d(
            cuda,
            &self.scratch.h,
            0,
            &self.scratch.h_in,
            0,
            params.b * self.hidden,
        )?;
        self.run_block_layers(cuda, ctx.blas, ctx.mma_terms, params.b)?;

        let gemm = Gemm::new(cuda, ctx.blas, ctx.mma_terms);
        let n = params.n;
        let eff_vocab = params.eff_vocab;
        let out_rows = ctx.output.rows;
        let top_k = self.selector_top_k;
        let h_prop = self.scratch.h_out.view(self.hidden, n * self.hidden)?;

        if let Some((screen, gw, screen_k)) = params.screen {
            let blocks = self.hidden / 32;
            let s = &mut self.scratch;
            {
                let _sp = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 screened_head [{n}x{screen_k}]"
                );
                let xq_buf = s.screen_xq.as_mut().expect("preallocated screen_xq");
                let xs_buf = s.screen_xs.as_mut().expect("preallocated screen_xs");
                quant_decode_quantize_x_batch(
                    cuda,
                    xq_buf,
                    xs_buf,
                    &h_prop,
                    n,
                    self.hidden,
                    blocks,
                )?;

                let scores_scratch = s
                    .screen_scores_scratch
                    .as_mut()
                    .expect("preallocated screen_scores_scratch");
                let screen_ids = s.screen_ids.as_mut().expect("preallocated screen_ids");
                screen.screen_batch_topk(
                    cuda,
                    xq_buf,
                    xs_buf,
                    n,
                    screen_k,
                    params.scale,
                    scores_scratch,
                    screen_ids,
                )?;

                let cand_scores = s
                    .screen_cand_scores
                    .as_mut()
                    .expect("preallocated screen_cand_scores");
                lm_head_gather_dot(
                    cuda,
                    gw,
                    &h_prop,
                    screen_ids,
                    cand_scores,
                    n,
                    screen_k,
                    self.hidden,
                    params.scale,
                    params.unary_softcap,
                )?;

                let local_idx = s
                    .screen_local_idx
                    .as_mut()
                    .expect("preallocated screen_local_idx");
                batch_topk_logits(
                    cuda,
                    cand_scores,
                    local_idx,
                    &mut *s.cand_vals.view(0, n * top_k)?,
                    n,
                    screen_k,
                    top_k,
                )?;
            }

            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut s.gemm,
                &self.hidden_projection,
                &h_prop,
                &mut s.h_sel,
                n,
            )?;
        } else {
            if out_rows == eff_vocab {
                gemm.project(
                    DFLASH2_PROFILE_OP,
                    &mut self.scratch.gemm,
                    ctx.output,
                    &h_prop,
                    &mut self.scratch.logits,
                    n,
                )?;
            } else {
                let padded_buf = self
                    .scratch
                    .logits_padded
                    .as_mut()
                    .expect("preallocated logits_padded");
                gemm.project(
                    DFLASH2_PROFILE_OP,
                    &mut self.scratch.gemm,
                    ctx.output,
                    &h_prop,
                    padded_buf,
                    n,
                )?;
                copy_strided_rows(
                    cuda,
                    &mut *self.scratch.logits.view(0, n * eff_vocab)?,
                    padded_buf,
                    n,
                    eff_vocab,
                    out_rows,
                    0,
                )?;
            }

            {
                let _sp = span!(
                    cuda,
                    DFLASH2_PROFILE_OP,
                    Cost::traffic(0),
                    "dflash2 topk [{n}x{eff_vocab}]"
                );
                if params.scale != 1.0 {
                    scale_f32_in_place_n(
                        cuda,
                        &mut self.scratch.logits,
                        params.scale,
                        n * eff_vocab,
                    )?;
                }
                if params.unary_softcap > 0.0 {
                    logit_softcap_n(
                        cuda,
                        &mut self.scratch.logits,
                        params.unary_softcap,
                        n * eff_vocab,
                    )?;
                }

                batch_topk_logits(
                    cuda,
                    &*self.scratch.logits.view(0, n * eff_vocab)?,
                    &mut *self.scratch.cand_ids.view(0, n * top_k)?,
                    &mut *self.scratch.cand_vals.view(0, n * top_k)?,
                    n,
                    eff_vocab,
                    top_k,
                )?;
            }
            gemm.project(
                DFLASH2_PROFILE_OP,
                &mut self.scratch.gemm,
                &self.hidden_projection,
                &h_prop,
                &mut self.scratch.h_sel,
                n,
            )?;
        }
        Ok(())
    }

    fn fallback_direct(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        disable_graphs: &mut bool,
        params: &Stage1Params<'_>,
        reason: &dyn std::fmt::Display,
    ) -> Result<(), DeviceError> {
        eprintln!("CUDA DFlash2 graph replay disabled, using direct launches: {reason}");
        *disable_graphs = true;
        self.run_stage1_direct(ctx.cuda, ctx, params)
    }

    fn run_stage1_graphed(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        graphs: &mut BoundedGraphs<DFlash2GraphKey>,
        disable_graphs: &mut bool,
        key: DFlash2GraphKey,
        params: &Stage1Params<'_>,
    ) -> Result<(), DeviceError> {
        if let Some(exec) = graphs.get(&key) {
            match exec.launch(ctx.cuda) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    return self.fallback_direct(ctx, disable_graphs, params, &error);
                }
            }
        }

        let captured = {
            let mut direct = |cuda: &Cuda| self.run_stage1_direct(cuda, ctx, params);
            capture_graph(ctx.cuda, &mut direct)
        };
        match captured {
            Ok(exec) => match exec.launch(ctx.cuda) {
                Ok(()) => {
                    graphs.insert(key, exec);
                    Ok(())
                }
                Err(error) => {
                    drop(exec);
                    self.fallback_direct(ctx, disable_graphs, params, &error)
                }
            },
            Err(reason) => self.fallback_direct(ctx, disable_graphs, params, &reason),
        }
    }

    fn launch_or_run_stage1(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        key: DFlash2GraphKey,
        params: &Stage1Params<'_>,
    ) -> Result<(), DeviceError> {
        if !self.graphs_active(ctx) {
            return self.run_stage1_direct(ctx.cuda, ctx, params);
        }

        let mut graphs = std::mem::replace(&mut self.draft_graphs, BoundedGraphs::new(0));
        let mut disable_graphs = false;
        let res = self.run_stage1_graphed(ctx, &mut graphs, &mut disable_graphs, key, params);
        self.draft_graphs = graphs;
        if disable_graphs {
            self.draft_graphs_disabled = true;
        }
        res
    }

    fn draft_block_inner(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        anchor: u32,
        n: usize,
        mut sample_candidates: Option<&mut super::sidecar::SampleCandidateFn<'_>>,
    ) -> Result<Vec<i32>, DeviceError> {
        let max_draft = self.max_draft_tokens();
        if n == 0 || n > max_draft {
            return Err(shape(
                "dflash2.draft",
                format!("n ({n}) outside 1..={max_draft}"),
            ));
        }
        if (anchor as usize) >= self.vocab_size {
            return Err(DeviceError::TokenOutOfRange {
                token: anchor,
                vocab: self.vocab_size,
            });
        }
        if ctx.target_hidden != self.hidden {
            return Err(shape(
                "dflash2.draft",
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
        if ctx.output.cols != self.hidden || ctx.output.rows < eff_vocab {
            return Err(shape(
                "dflash2.draft",
                format!(
                    "target output shape [{}, {}] incompatible with vocab {} hidden {}",
                    ctx.output.rows, ctx.output.cols, eff_vocab, self.hidden
                ),
            ));
        }

        let block_n = if let Some(policy) = self.adaptive
            && policy.adapt_block_len
        {
            n.min(self.current_block_len).max(1)
        } else {
            n
        };

        let emb_scale = branch_scale(ctx.embedding_multiplier);
        self.load_token_row_into_h_row0(ctx, anchor, emb_scale)?;
        copy_d2d(
            ctx.cuda,
            &self.scratch.h_in,
            0,
            &self.scratch.h_row0,
            0,
            self.hidden,
        )?;
        self.load_token_row_into_h_row0(ctx, self.mask_token_id as u32, emb_scale)?;
        for slot in 1..=block_n {
            copy_d2d(
                ctx.cuda,
                &self.scratch.h_in,
                slot * self.hidden,
                &self.scratch.h_row0,
                0,
                self.hidden,
            )?;
        }

        let b = 1 + block_n;
        let out_rows = ctx.output.rows;
        let scale = if (self.output_multiplier - 1.0).abs() > 1e-6 {
            self.output_multiplier
        } else {
            branch_scale(ctx.lm_head_multiplier)
        };
        let softcap = if self.final_logit_softcap > 0.0 {
            self.final_logit_softcap
        } else {
            ctx.final_logit_softcap
        };
        let unary_softcap = match self.selector_softcap_mode {
            SelectorSoftcapMode::BeforeCorrection => softcap,
            SelectorSoftcapMode::AfterCorrection => 0.0,
        };
        let top_k = self.selector_top_k;

        let screen_ready = ctx.lm_head_screen.and_then(|screen| {
            if scale.is_finite()
                && scale > 0.0
                && block_n <= LM_HEAD_SCREEN_BATCH_MAX_ROWS
                && top_k <= 64
                && top_k <= LM_HEAD_SCREEN_BATCH_MAX_TOPK
                && screen.cols() == self.hidden
                && screen.rows() >= top_k
                && screen.rows() <= eff_vocab
                && lm_head_screen_supported_cols(self.hidden)
            {
                gather_weight_for_screen(ctx.output, eff_vocab).map(|gw| (screen, gw))
            } else {
                None
            }
        });

        let mut reallocated = false;
        let screen_params = if let Some((screen, gw)) = screen_ready {
            let screen_k = 128usize
                .max(top_k * 4)
                .min(screen.rows())
                .min(LM_HEAD_SCREEN_BATCH_MAX_TOPK);
            let blocks = self.hidden / 32;
            let s = &mut self.scratch;
            reallocated |= ensure_dev_buf(
                &mut s.screen_xq,
                &mut self.vram_bytes,
                max_draft * self.hidden,
                |len| ctx.cuda.alloc_i8(len),
            )?;
            reallocated |= ensure_dev_buf(
                &mut s.screen_xs,
                &mut self.vram_bytes,
                max_draft * blocks,
                |len| ctx.cuda.alloc_f32(len),
            )?;
            reallocated |= ensure_dev_buf(
                &mut s.screen_scores_scratch,
                &mut self.vram_bytes,
                screen.batch_scratch_elems(max_draft),
                |len| ctx.cuda.alloc_f32(len),
            )?;
            reallocated |= ensure_dev_buf(
                &mut s.screen_ids,
                &mut self.vram_bytes,
                max_draft * screen_k,
                |len| ctx.cuda.alloc_i32(len),
            )?;
            reallocated |= ensure_dev_buf(
                &mut s.screen_cand_scores,
                &mut self.vram_bytes,
                max_draft * screen_k,
                |len| ctx.cuda.alloc_f32(len),
            )?;
            reallocated |= ensure_dev_buf(
                &mut s.screen_local_idx,
                &mut self.vram_bytes,
                max_draft * top_k,
                |len| ctx.cuda.alloc_i32(len),
            )?;
            Some((screen, gw, screen_k))
        } else {
            if out_rows != eff_vocab {
                reallocated |= ensure_dev_buf(
                    &mut self.scratch.logits_padded,
                    &mut self.vram_bytes,
                    max_draft * out_rows,
                    |len| ctx.cuda.alloc_f32(len),
                )?;
            }
            None
        };
        if reallocated {
            self.draft_graphs = BoundedGraphs::new(DFLASH2_GRAPH_CAP);
        }

        let key = DFlash2GraphKey {
            b,
            screen_ready: screen_params.is_some(),
            screen_k: screen_params.as_ref().map_or(0, |&(_, _, k)| k),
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
            screen_ptr: screen_params
                .as_ref()
                .map_or(0, |&(s, _, _)| s as *const LmHeadScreen as usize),
            kv_epoch: self.kv_epoch,
            mma_terms: match ctx.mma_terms {
                MmaTerms::One => 1,
                MmaTerms::Two => 2,
            },
            scale_bits: scale.to_bits(),
            unary_softcap_bits: unary_softcap.to_bits(),
            eff_vocab,
            out_rows,
        };
        let stage1 = Stage1Params {
            n: block_n,
            b,
            scale,
            unary_softcap,
            eff_vocab,
            screen: screen_params,
        };
        self.launch_or_run_stage1(ctx, key, &stage1)?;

        let proposed = if matches!(self.codebooks, CodebookStorage::Host { .. }) {
            self.score_slots_on_host(
                ctx.cuda,
                anchor,
                block_n,
                eff_vocab,
                softcap,
                stage1.screen.map(|(_, _, sk)| sk),
                sample_candidates,
            )?
        } else {
            if let Some((_screen, _gw, screen_k)) = stage1.screen {
                let s = &mut self.scratch;
                let screen_ids = s.screen_ids.as_ref().expect("preallocated screen_ids");
                let local_idx = s
                    .screen_local_idx
                    .as_ref()
                    .expect("preallocated screen_local_idx");
                s.screen_ids_host.resize(block_n * screen_k, 0);
                s.screen_local_host.resize(block_n * top_k, 0);
                screen_ids.download_i32_prefix(ctx.cuda, &mut s.screen_ids_host)?;
                local_idx.download_i32_prefix(ctx.cuda, &mut s.screen_local_host)?;
                for r in 0..block_n {
                    for j in 0..top_k {
                        let loc = s.screen_local_host[r * top_k + j] as usize;
                        self.host_cand_ids[r * top_k + j] = s.screen_ids_host[r * screen_k + loc];
                    }
                }
                s.cand_ids
                    .upload_i32_prefix(ctx.cuda, &self.host_cand_ids[..block_n * top_k])?;
            } else {
                self.scratch
                    .cand_ids
                    .download_i32_prefix(ctx.cuda, &mut self.host_cand_ids[..block_n * top_k])?;
            }

            let need_conf = self.confidence > 0.0;
            let adaptive = self.adaptive;
            let need_scores = need_conf || adaptive.is_some();
            self.last_draft_conf.clear();
            let mut proposed = Vec::with_capacity(block_n);
            let mut pred_tok = anchor;
            for slot in 0..block_n {
                self.score_slot_on_device(ctx.cuda, slot, pred_tok)?;
                if self.selector_softcap_mode == SelectorSoftcapMode::AfterCorrection
                    && softcap > 0.0
                {
                    logit_softcap_n(ctx.cuda, &mut self.scratch.scores, softcap, top_k)?;
                }

                let cids_slot = &self.host_cand_ids[slot * top_k..(slot + 1) * top_k];
                let (chosen, chosen_prob) = if sample_candidates.is_some() || need_scores {
                    self.scratch
                        .scores
                        .download(ctx.cuda, &mut self.host_scores[..top_k])?;
                    let (best_j, top1_prob, margin) =
                        selector_slot_stats(&self.host_scores[..top_k]);
                    if let Some(policy) = adaptive
                        && should_stop_after_logits(policy, slot, margin, top1_prob)
                    {
                        break;
                    }
                    if let Some(sampler) = sample_candidates.as_deref_mut() {
                        let pairs: Vec<(usize, f32)> = cids_slot
                            .iter()
                            .zip(&self.host_scores[..top_k])
                            .map(|(&id, &sc)| (id as usize, sc))
                            .collect();
                        let tok = sampler(&pairs);
                        let prob = if need_conf {
                            selector_token_prob(cids_slot, &self.host_scores[..top_k], tok)
                        } else {
                            0.0
                        };
                        (tok, prob)
                    } else {
                        (cids_slot[best_j], top1_prob)
                    }
                } else {
                    argmax_into_n(
                        ctx.cuda,
                        &self.scratch.scores,
                        top_k,
                        &mut self.scratch.best_k_idx,
                    )?;
                    let mut best_k = [0i32; 1];
                    self.scratch
                        .best_k_idx
                        .download_i32(ctx.cuda, &mut best_k)?;
                    (cids_slot[best_k[0].max(0) as usize], 0.0)
                };

                if chosen < 0 || (chosen as usize) >= eff_vocab {
                    return Err(DeviceError::TokenOutOfRange {
                        token: chosen.max(0) as u32,
                        vocab: eff_vocab,
                    });
                }
                proposed.push(chosen);
                if need_conf {
                    self.last_draft_conf.push(chosen_prob);
                }
                pred_tok = chosen as u32;
            }
            proposed
        };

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

impl StashedVerifyBlock for DeviceDFlash2 {
    const COMMIT_LABEL: &'static str = "dflash2.commit_block";

    fn verify_seq_len_mut(&mut self) -> &mut usize {
        &mut self.verify_seq_len
    }

    fn verify_taps_mut(&mut self) -> &mut Vec<DeviceBuffer> {
        &mut self.verify_taps
    }

    fn commit_stashed(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        tap_refs: &[&DeviceBuffer],
        accepted_count: usize,
    ) -> Result<(), DeviceError> {
        self.commit_tap_buffers(ctx, tap_refs, self.verify_start_pos, accepted_count)
    }
}

impl DeviceSidecarDrafter for DeviceDFlash2 {
    fn kind_name(&self) -> &'static str {
        "dflash2"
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
        let tap_bufs = self.collect_hidden_tap_refs(taps, ctx.target_hidden)?;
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
                "dflash2.verify_taps",
                format!(
                    "seq_len {} exceeds max verify block {}",
                    taps.seq_len, self.block_size
                ),
            ));
        }
        if taps.start_pos != self.pos {
            return Err(shape(
                "dflash2.verify_taps",
                format!("expected start_pos {}, got {}", self.pos, taps.start_pos),
            ));
        }
        let tap_bufs = self.collect_hidden_tap_refs(taps, ctx.target_hidden)?;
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
        commit_stashed_block(self, ctx, accepted_count)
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
        sample_candidates: &mut super::sidecar::SampleCandidateFn<'_>,
    ) -> Result<Vec<i32>, DeviceError> {
        self.draft_block_inner(ctx, anchor, n, Some(sample_candidates))
    }

    fn truncate(&mut self, cuda: &Cuda, pos: usize) -> Result<(), DeviceError> {
        if pos > self.pos {
            return Err(shape(
                "dflash2.truncate",
                format!("truncate pos {pos} exceeds committed pos {}", self.pos),
            ));
        }
        if pos == self.pos {
            return Ok(());
        }
        if pos == 0 {
            return self.reset(cuda);
        }
        self.pos = pos;
        if self.valid_start > pos {
            self.valid_start = pos;
        }
        self.sync_prefix_bounds(cuda)?;
        self.verify_start_pos = 0;
        self.verify_seq_len = 0;
        self.last_draft_conf.clear();
        Ok(())
    }

    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.pos = 0;
        self.max_written_pos = 0;
        self.valid_start = 0;
        self.verify_start_pos = 0;
        self.verify_seq_len = 0;
        self.last_draft_conf.clear();
        self.current_block_len = self.max_draft_tokens();
        self.last_block_n = 0;
        self.last_actual_n = 0;
        self.draft_graphs = BoundedGraphs::new(DFLASH2_GRAPH_CAP);
        self.sync_prefix_bounds(cuda)?;
        Ok(())
    }

    fn set_confidence(&mut self, confidence: f64) -> Result<(), DeviceError> {
        apply_draft_confidence(&mut self.confidence, &mut self.last_draft_conf, confidence)
    }

    fn confidence(&self) -> f64 {
        self.confidence
    }

    fn last_draft_confidences(&self) -> &[f32] {
        &self.last_draft_conf
    }

    fn on_round_accepted(&mut self, accepted_drafts: usize) {
        update_adaptive_block_len(
            self.adaptive,
            self.max_draft_tokens(),
            self.last_block_n,
            self.last_actual_n,
            accepted_drafts,
            &mut self.current_block_len,
        );
    }

    fn on_explicit_draft_tokens(&mut self, explicit: bool) {
        if !self.adaptive_explicit {
            self.adaptive = if explicit { None } else { self.auto_adaptive };
            if self.adaptive.is_none() {
                self.current_block_len = self.max_draft_tokens();
            }
        }
    }

    fn has_ring_kv(&self) -> bool {
        true
    }

    fn has_wrapped_kv(&self) -> bool {
        self.max_written_pos > self.cache_len
    }

    fn checkpoint_async(&self, cuda: &Cuda) -> Result<Option<SidecarCheckpoint>, DeviceError> {
        let mut kv = Vec::with_capacity(self.kv.len());
        for storage in &self.kv {
            kv.push(DeviceKvSnapshot::capture_async(storage, cuda)?);
        }
        Ok(Some(SidecarCheckpoint::DFlash2 {
            pos: self.pos,
            max_written_pos: self.max_written_pos,
            valid_start: self.valid_start,
            kv,
        }))
    }

    fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        ckpt: &SidecarCheckpoint,
    ) -> Result<(), DeviceError> {
        let SidecarCheckpoint::DFlash2 {
            pos,
            max_written_pos,
            valid_start,
            kv,
        } = ckpt;
        if kv.len() != self.kv.len() {
            return Err(shape(
                "dflash2.restore_checkpoint",
                format!(
                    "checkpoint has {} KV layers, drafter expects {}",
                    kv.len(),
                    self.kv.len()
                ),
            ));
        }
        for (dst, snap) in self.kv.iter_mut().zip(kv) {
            snap.restore_async(dst, cuda)?;
        }
        self.pos = *pos;
        self.max_written_pos = *max_written_pos;
        self.valid_start = *valid_start;
        self.verify_start_pos = 0;
        self.verify_seq_len = 0;
        self.last_draft_conf.clear();
        self.current_block_len = self.max_draft_tokens();
        self.last_block_n = 0;
        self.last_actual_n = 0;
        self.sync_prefix_bounds(cuda)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use mantle_engine::dflash2::load_dflash2_weights;
    use mantle_engine::loader::LoadOptions;
    use mantle_engine::model::{Mat, ModelFile};
    use mantle_engine::{SidecarConfig, parse_sidecar_config};
    use mcf::{DType as ModelDType, SectionType};
    use serde::Deserialize;

    use super::*;
    use crate::device::{Dims, Int8Decode, MmaTerms, Scratch};

    #[derive(Deserialize)]
    struct TensorSummaryJson {
        shape: Vec<usize>,
        values: serde_json::Value,
    }

    #[derive(Deserialize)]
    struct IntermediatesJson {
        final_norm: TensorSummaryJson,
    }

    #[derive(Deserialize)]
    struct ProposalsJson {
        anchor: u32,
        slots: usize,
        greedy_tokens: Vec<i32>,
        candidate_ids: Vec<Vec<i32>>,
        scores: Vec<Vec<f32>>,
    }

    #[derive(Deserialize)]
    struct TargetInputsJson {
        target_taps: TensorSummaryJson,
    }

    #[derive(Deserialize)]
    struct ExpectedJson {
        target_inputs: TargetInputsJson,
        intermediates: IntermediatesJson,
        proposals: ProposalsJson,
    }

    fn flatten_f32(val: &serde_json::Value) -> Vec<f32> {
        let mut out = Vec::new();
        fn walk(v: &serde_json::Value, out: &mut Vec<f32>) {
            match v {
                serde_json::Value::Number(n) => out.push(n.as_f64().expect("number") as f32),
                serde_json::Value::Array(arr) => {
                    for item in arr {
                        walk(item, out);
                    }
                }
                other => panic!("unexpected JSON value: {other:?}"),
            }
        }
        walk(val, &mut out);
        out
    }

    fn oracle_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("oracle")
            .join("dflash2")
    }

    fn map_st_dtype(st: &str) -> ModelDType {
        match st {
            "BF16" => ModelDType::BF16,
            "F16" => ModelDType::F16,
            "F32" => ModelDType::F32,
            other => panic!("unexpected safetensors dtype {other}"),
        }
    }

    fn pack_safetensors_to_mcf(st_path: &Path, out_path: &Path) {
        let st = mcf::SafetensorsModel::open(st_path).expect("open safetensors");
        let mut writer =
            mcf::Writer::new(std::fs::File::create(out_path).expect("create mcf")).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("align64");
        let mut td = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin tensor data");
        let mut records = Vec::with_capacity(st.tensors.len());
        for (name, tref) in &st.tensors {
            td.align(64).expect("align64");
            let off = td.current_abs_offset().expect("offset");
            let bytes = tref.read_all().expect("read tensor");
            td.write_all(&bytes).expect("write tensor");
            let shape: Vec<u64> = tref.info.shape.iter().map(|&d| d as u64).collect();
            records.push(mcf::TensorIndexRecord {
                name: name.clone(),
                dtype: map_st_dtype(&tref.info.dtype),
                shape,
                shard_index: 0,
                data_off: off,
                data_size: bytes.len() as u64,
            });
        }
        td.end().expect("end tensor data");
        let idx = mcf::encode_tensor_index_section(&records).expect("encode index");
        writer
            .write_section(SectionType::TENSOR_INDEX, mcf::TENSOR_INDEX_VERSION, &idx)
            .expect("write index");
        writer.finalise().expect("finalise");
    }

    fn load_bf16_weight_from_st(st: &mcf::SafetensorsModel, name: &str) -> Weight {
        let tref = st.tensors.get(name).expect("missing target tensor");
        let shape: Vec<usize> = tref.info.shape.iter().map(|&d| d as usize).collect();
        let bytes = tref.read_all().expect("read target tensor");
        let mat = Mat::from_owned(shape[0], shape[1], ModelDType::BF16, bytes).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn dummy_scratch(cuda: &Cuda, hidden: usize, vocab: usize, head_count: usize) -> Scratch {
        let dims = Dims {
            hidden,
            vocab,
            max_ffn: hidden,
            head_count,
            max_q_dim: hidden,
            max_fused_q_dim: 0,
            max_kv_stride: hidden,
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
            max_context: 64,
        };
        Scratch::new(cuda, &dims).expect("scratch")
    }

    #[test]
    fn device_dflash2_tiny_oracle_parity_across_kv_and_codebook_placements() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read config");
        let Some(SidecarConfig::DFlash2(cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse config")
        else {
            panic!("expected DFlash2Config");
        };

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cuda-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);

        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights =
            load_dflash2_weights(&model_file, &cfg, &LoadOptions::default()).expect("load weights");
        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let target_st =
            mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors")).expect("target st");
        let target_embed = load_bf16_weight_from_st(&target_st, "target_embed");
        let target_lm_head = load_bf16_weight_from_st(&target_st, "target_lm_head");
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("upload embed");
        let resident_output =
            upload_weight(&cuda, &target_lm_head, &mut cache).expect("upload lm_head");

        let taps_shape = &expected.target_inputs.target_taps.shape;
        let num_taps = taps_shape[0];
        let ctx_len = taps_shape[1];
        let hidden = taps_shape[2];
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);
        let tap_devs: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &layer_id)| {
                let slice = &taps_flat[i * ctx_len * hidden..(i + 1) * ctx_len * hidden];
                (
                    layer_id as usize,
                    cuda.alloc_from(slice).expect("alloc tap"),
                )
            })
            .collect();

        let mut scratch = dummy_scratch(&cuda, hidden, cfg.vocab_size as usize, 4);
        let ctx = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: cfg.vocab_size as usize,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };

        let mut vram_by_placement = Vec::new();
        for (kv_type, placement) in [
            (DeviceKvType::F16, DraftCodebookPlacement::Device),
            (DeviceKvType::F16, DraftCodebookPlacement::Host),
            (DeviceKvType::Q8, DraftCodebookPlacement::Device),
            (DeviceKvType::Q8, DraftCodebookPlacement::Host),
            (DeviceKvType::Fp4, DraftCodebookPlacement::Host),
            (DeviceKvType::F16, DraftCodebookPlacement::Auto),
        ] {
            let mut drafter = DeviceDFlash2::load(&cuda, &blas, &cfg, &weights, kv_type, placement)
                .expect("DeviceDFlash2::load");
            assert_eq!(drafter.kind_name(), "dflash2");
            assert_eq!(drafter.block_size(), 8);
            assert_eq!(drafter.max_draft_tokens(), 7);
            assert_eq!(drafter.tap_spec().hidden_layers, vec![1, 3]);
            assert!(!drafter.tap_spec().needs_final_hidden);
            vram_by_placement.push((kv_type, placement, drafter.vram_bytes()));

            let taps = SidecarCapturedTaps {
                start_pos: 0,
                seq_len: ctx_len,
                hidden_taps: &tap_devs,
                aux_prev_taps: &[],
                final_hidden: None,
                gdn_views: &[],
                qsa_indices: &[],
            };
            drafter.on_target_commit(&ctx, &taps).expect("commit taps");
            assert_eq!(drafter.position(), ctx_len);

            let proposed = drafter
                .draft_greedy(
                    &ctx,
                    &mut scratch,
                    expected.proposals.anchor,
                    expected.proposals.slots,
                )
                .expect("draft_greedy");

            let want_h_out = flatten_f32(&expected.intermediates.final_norm.values);
            let mut got_h_out = vec![0.0f32; want_h_out.len()];
            drafter
                .scratch
                .h_out
                .download(&cuda, &mut got_h_out)
                .expect("download h_out");
            let h_out_diff = mantle_testkit::max_abs_diff(&got_h_out, &want_h_out);
            let h_out_tol = if kv_type == DeviceKvType::F16 {
                0.08
            } else {
                0.15
            };
            assert!(
                h_out_diff < h_out_tol,
                "{kv_type:?}/{placement:?}: h_out_diff={h_out_diff} >= {h_out_tol}"
            );

            let top_k = cfg.selector_top_k as usize;
            let got_scores = drafter.last_slot_scores(&cuda);
            let slot6_cands = &drafter.host_cand_ids[6 * top_k..7 * top_k];
            let want_cands = &expected.proposals.candidate_ids[6];
            let want_scores = &expected.proposals.scores[6];
            let mut score_diff = 0.0f32;
            let mut matched = 0usize;
            for (i, &cid) in slot6_cands.iter().enumerate() {
                if let Some(pos) = want_cands.iter().position(|&w| w == cid) {
                    score_diff = score_diff.max((got_scores[i] - want_scores[pos]).abs());
                    matched += 1;
                }
            }
            assert!(
                matched >= top_k - 2,
                "{kv_type:?}/{placement:?}: only {matched}/{top_k} slot-6 candidates matched expected top-k ({slot6_cands:?})"
            );
            let score_tol = if kv_type == DeviceKvType::F16 {
                0.12
            } else {
                0.25
            };
            assert!(
                score_diff < score_tol,
                "{kv_type:?}/{placement:?}: slot6 score_diff={score_diff} >= {score_tol}"
            );

            assert_eq!(
                &proposed[..6],
                &expected.proposals.greedy_tokens[..6],
                "{kv_type:?}/{placement:?}: first 6 tokens diverged"
            );
            // In expected.json (F32 activations), slot 6 top-2 candidates 64 (-1.23889
            // logprob / 11.31601 score) and 84 (-1.24422 logprob / 11.31068 score)
            // differ by only 0.00533, so cublasGemmEx BF16 activation rounding flips
            // slot 6 between 64 and 84 while h_out and scores stay within BF16 precision.
            assert!(
                matches!(proposed[6], 64 | 84),
                "{kv_type:?}/{placement:?}: unexpected slot 6 token {}",
                proposed[6]
            );

            // Verify stochastic callback drives chaining.
            let mut cb_counts = Vec::new();
            let stoch = drafter
                .draft_stochastic(
                    &ctx,
                    &mut scratch,
                    expected.proposals.anchor,
                    3,
                    &mut |cands| {
                        cb_counts.push(cands.len());
                        cands[1].0 as i32
                    },
                )
                .expect("draft_stochastic");
            assert_eq!(cb_counts, vec![16, 16, 16]);
            assert_ne!(stoch, proposed[..3]);

            // Verify stash + partial commit + truncate + reset lifecycle.
            let verify_taps = SidecarCapturedTaps {
                start_pos: ctx_len,
                seq_len: ctx_len,
                hidden_taps: &tap_devs,
                aux_prev_taps: &[],
                final_hidden: None,
                gdn_views: &[],
                qsa_indices: &[],
            };
            drafter
                .on_verify_taps(&ctx, &verify_taps)
                .expect("on_verify_taps");
            drafter.on_commit_block(&ctx, 3).expect("on_commit_block");
            assert_eq!(drafter.position(), ctx_len + 3);
            drafter.truncate(&cuda, ctx_len).expect("truncate");
            assert_eq!(drafter.position(), ctx_len);
            drafter.reset(&cuda).expect("reset");
            assert_eq!(drafter.position(), 0);
        }

        // Device placement must report strictly larger VRAM than Host placement.
        assert!(vram_by_placement[0].2 > vram_by_placement[1].2);
        assert!(vram_by_placement[2].2 > vram_by_placement[3].2);
        assert_eq!(num_taps, 2);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn device_dflash2_ring_wrap_truncate_guard_and_exact_swa_window() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read config");
        let Some(SidecarConfig::DFlash2(mut cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse config")
        else {
            panic!("expected DFlash2Config");
        };
        cfg.sliding_window = 5;
        cfg.use_sliding_window = true;

        let tmp_dir =
            std::env::temp_dir().join(format!("mantle-dflash2-cuda-swa-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let mcf_path = tmp_dir.join("tiny-dflash2.mcf");
        pack_safetensors_to_mcf(&dir.join("tiny-model").join("model.safetensors"), &mcf_path);

        let model_file = ModelFile::map(&mcf_path).expect("map tiny mcf");
        let weights =
            load_dflash2_weights(&model_file, &cfg, &LoadOptions::default()).expect("load weights");
        let expected: ExpectedJson = serde_json::from_slice(
            &std::fs::read(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let target_st =
            mcf::SafetensorsModel::open(dir.join("target_inputs.safetensors")).expect("target st");
        let target_embed = load_bf16_weight_from_st(&target_st, "target_embed");
        let target_lm_head = load_bf16_weight_from_st(&target_st, "target_lm_head");
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("upload embed");
        let resident_output =
            upload_weight(&cuda, &target_lm_head, &mut cache).expect("upload lm_head");

        let taps_shape = &expected.target_inputs.target_taps.shape;
        let num_taps = taps_shape[0];
        let src_ctx = taps_shape[1];
        let hidden = taps_shape[2];
        let taps_flat = flatten_f32(&expected.target_inputs.target_taps.values);

        let prefix_len = 9usize;
        let tap_host: Vec<Vec<f32>> = (0..num_taps)
            .map(|t| {
                let mut out = Vec::with_capacity(prefix_len * hidden);
                for p in 0..prefix_len {
                    let src_row = p % src_ctx;
                    let start = (t * src_ctx + src_row) * hidden;
                    out.extend_from_slice(&taps_flat[start..start + hidden]);
                }
                out
            })
            .collect();
        let tap_devs: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &layer_id)| (layer_id as usize, cuda.alloc_from(&tap_host[i]).unwrap()))
            .collect();

        let mut scratch = dummy_scratch(&cuda, hidden, cfg.vocab_size as usize, 4);
        let ctx = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: cfg.vocab_size as usize,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: prefix_len,
        };

        let mut drafter = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg,
            &weights,
            DeviceKvType::Fp4,
            DraftCodebookPlacement::Host,
        )
        .expect("DeviceDFlash2::load");

        // 1. No-op truncate(pos) must preserve stashed verify taps.
        let init_taps: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                (
                    id as usize,
                    cuda.alloc_from(&tap_host[i][..4 * hidden]).unwrap(),
                )
            })
            .collect();
        drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: 4,
                    hidden_taps: &init_taps,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit 4");
        let ver_taps: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                (
                    id as usize,
                    cuda.alloc_from(&tap_host[i][4 * hidden..7 * hidden])
                        .unwrap(),
                )
            })
            .collect();
        drafter
            .on_verify_taps(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 4,
                    seq_len: 3,
                    hidden_taps: &ver_taps,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("verify taps");
        drafter.truncate(&cuda, 4).expect("no-op truncate");
        drafter
            .on_commit_block(&ctx, 2)
            .expect("commit_block after no-op truncate");
        assert_eq!(drafter.position(), 6);

        // 2. Capture a checkpoint at pos = 6 (already wrapped past cache_len = 5),
        // then commit to pos = 9 overwriting ring slots 1, 2, 3.
        let ckpt_pos6 = drafter
            .checkpoint_async(&cuda)
            .expect("checkpoint_async")
            .expect("dflash2 checkpoint");
        cuda.synchronize().expect("sync checkpoint");
        let proposed_at_6 = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("draft at 6");
        let mut h_out_at_6 = vec![0.0f32; 7 * hidden];
        drafter
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut h_out_at_6)
            .expect("dl h_out 6");

        let tail_taps: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                (
                    id as usize,
                    cuda.alloc_from(&tap_host[i][6 * hidden..9 * hidden])
                        .unwrap(),
                )
            })
            .collect();
        drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 6,
                    seq_len: 3,
                    hidden_taps: &tail_taps,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit to 9");
        assert_eq!(drafter.position(), 9);
        assert_eq!(drafter.valid_start, 4);
        assert!(drafter.has_ring_kv());
        assert!(drafter.has_wrapped_kv());

        // 3. Exact SWA window parity between GPU and CPU past cache_len.
        let gpu_proposed = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("gpu draft_greedy");
        let mut cpu = mantle_engine::dflash2::CpuDFlash2::new(cfg.clone(), weights.clone())
            .expect("CpuDFlash2");
        let tap_slices: Vec<&[f32]> = tap_host.iter().map(Vec::as_slice).collect();
        cpu.ingest_taps(&tap_slices, 0, prefix_len)
            .expect("cpu ingest");
        let cpu_res = cpu
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 6)
            .expect("cpu draft_greedy");
        assert_eq!(gpu_proposed, cpu_res.proposed);

        // 4. Post-wrap truncate(7) must succeed, clamp valid prefix to [4..7),
        // match CpuDFlash2 across all slots, replay cached Stage-1 CUDA graphs
        // without recapture, and never read overwritten future slots 7..9.
        let graphs_before_trunc = drafter.draft_graphs.execs.len();
        drafter.truncate(&cuda, 7).expect("post-wrap truncate(7)");
        assert_eq!(drafter.position(), 7);
        assert_eq!(drafter.valid_start, 4);
        cpu.truncate(7);
        let cpu_trunc7 = cpu
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 6)
            .expect("cpu draft after truncate(7)");
        // Drive GPU along CPU's greedy path so every slot scores with the same
        // predecessor even if Q8 KV rounding flips a near-tied argmax.
        let mut gpu_trunc7_scores: Vec<Vec<(usize, f32)>> = Vec::new();
        let mut slot_idx = 0usize;
        let _ = drafter
            .draft_stochastic(
                &ctx,
                &mut scratch,
                expected.proposals.anchor,
                6,
                &mut |pairs| {
                    gpu_trunc7_scores.push(pairs.to_vec());
                    let tok = cpu_trunc7.proposed[slot_idx];
                    slot_idx += 1;
                    tok
                },
            )
            .expect("gpu draft after truncate(7)");
        assert_eq!(
            drafter.draft_graphs.execs.len(),
            graphs_before_trunc,
            "post-wrap truncate must replay existing Stage-1 graph without recapture"
        );
        for slot in 0..6 {
            let mut matched = 0usize;
            let mut max_score_diff = 0.0f32;
            for &(cid, gsc) in &gpu_trunc7_scores[slot] {
                if let Some(pos) = cpu_trunc7.candidate_ids[slot]
                    .iter()
                    .position(|&w| w == cid as i32)
                {
                    max_score_diff = max_score_diff.max((gsc - cpu_trunc7.scores[slot][pos]).abs());
                    matched += 1;
                }
            }
            assert!(
                matched >= cfg.selector_top_k as usize - 2,
                "truncate(7) slot {slot}: only {matched} candidates matched cpu"
            );
            assert!(
                max_score_diff < 0.25,
                "truncate(7) slot {slot}: score diff {max_score_diff} >= 0.25"
            );
        }
        let gpu_trunc7 = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("gpu greedy after truncate(7)");
        let mut gpu_trunc7_hout = vec![0.0f32; 7 * hidden];
        drafter
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut gpu_trunc7_hout)
            .expect("dl trunc7 h_out");

        // Verify poisoned future slots 7..9 cannot leak into truncate(7).
        let mut poisoned_drafter = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg,
            &weights,
            DeviceKvType::Fp4,
            DraftCodebookPlacement::Host,
        )
        .expect("load poisoned");
        let poisoned_taps: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let mut buf = tap_host[i].clone();
                for v in &mut buf[7 * hidden..9 * hidden] {
                    *v = 12.0;
                }
                (id as usize, cuda.alloc_from(&buf).unwrap())
            })
            .collect();
        poisoned_drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 0,
                    seq_len: 9,
                    hidden_taps: &poisoned_taps,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit poisoned 9");
        poisoned_drafter
            .truncate(&cuda, 7)
            .expect("truncate poisoned 7");
        let poisoned_trunc7 = poisoned_drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("draft poisoned 7");
        let mut poisoned_trunc7_hout = vec![0.0f32; 7 * hidden];
        poisoned_drafter
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut poisoned_trunc7_hout)
            .expect("dl poisoned trunc7 h_out");
        assert_eq!(
            poisoned_trunc7, gpu_trunc7,
            "overwritten ring slots leaked across post-wrap truncate"
        );
        assert!(
            mantle_testkit::max_abs_diff(&poisoned_trunc7_hout, &gpu_trunc7_hout) < 1e-4,
            "overwritten ring slots perturbed h_out across post-wrap truncate (diff={})",
            mantle_testkit::max_abs_diff(&poisoned_trunc7_hout, &gpu_trunc7_hout)
        );

        // 5. Deep post-wrap truncate below valid_start (pos = 2 < 4) clamps prefix
        // empty, stays finite, matches CpuDFlash2, and recovers after new commits.
        drafter.truncate(&cuda, 2).expect("deep truncate(2)");
        assert_eq!(drafter.position(), 2);
        assert_eq!(drafter.valid_start, 2);
        let gpu_empty = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("draft empty prefix");
        assert!(
            drafter
                .last_slot_scores(&cuda)
                .iter()
                .all(|s| s.is_finite())
        );
        cpu.truncate(2);
        let cpu_empty = cpu
            .draft_greedy(&target_embed, &target_lm_head, expected.proposals.anchor, 6)
            .expect("cpu empty prefix");
        assert_eq!(gpu_empty, cpu_empty.proposed);

        let mid_taps: Vec<(usize, DeviceBuffer)> = cfg
            .target_layer_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                (
                    id as usize,
                    cuda.alloc_from(&tap_host[i][2 * hidden..5 * hidden])
                        .unwrap(),
                )
            })
            .collect();
        drafter
            .on_target_commit(
                &ctx,
                &SidecarCapturedTaps {
                    start_pos: 2,
                    seq_len: 3,
                    hidden_taps: &mid_taps,
                    aux_prev_taps: &[],
                    final_hidden: None,
                    gdn_views: &[],
                    qsa_indices: &[],
                },
            )
            .expect("commit 2..5 after deep truncate");
        assert_eq!(drafter.position(), 5);
        assert_eq!(drafter.valid_start, 2);

        // 6. Checkpoint restore recovers bit-exact ring KV + valid_start at pos = 6
        // even after slots 1..4 were overwritten and truncated.
        drafter
            .restore_checkpoint_async(&cuda, &ckpt_pos6)
            .expect("restore_checkpoint_async");
        cuda.synchronize().expect("sync restore");
        assert_eq!(drafter.position(), 6);
        assert_eq!(drafter.max_written_pos, 6);
        assert_eq!(drafter.valid_start, 1);
        let restored_at_6 = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("draft restored 6");
        let mut h_out_restored = vec![0.0f32; 7 * hidden];
        drafter
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut h_out_restored)
            .expect("dl h_out restored");
        assert_eq!(restored_at_6, proposed_at_6);
        assert_eq!(h_out_restored, h_out_at_6);
        assert_eq!(
            drafter.draft_graphs.execs.len(),
            graphs_before_trunc,
            "checkpoint restore must replay existing Stage-1 graph without recapture"
        );

        // 7. Truncate(0) resets cleanly and re-commits.
        drafter.truncate(&cuda, 0).expect("truncate(0)");
        assert_eq!(drafter.position(), 0);
        assert_eq!(drafter.valid_start, 0);
        drafter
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
            .expect("recommit");
        let gpu_re = drafter
            .draft_greedy(&ctx, &mut scratch, expected.proposals.anchor, 6)
            .expect("gpu draft_greedy 2");
        assert_eq!(gpu_re, cpu_res.proposed);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn synth_bf16_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
        let mut state = seed;
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 2.0 * scale;
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::BF16, bytes).expect("mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn synth_loaded_vec(
        name: &str,
        len: usize,
        base: f32,
        seed: u64,
    ) -> mantle_engine::runtime::LoadedVec {
        let mut state = seed;
        let values = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                base + (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 0.2
            })
            .collect();
        mantle_engine::runtime::LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::BF16,
            values,
        }
    }

    fn build_screened_dflash2_fixture() -> (DFlash2Config, DFlash2Weights, Weight, Weight) {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read config");
        let Some(SidecarConfig::DFlash2(mut cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse config")
        else {
            panic!("expected DFlash2Config");
        };
        let hidden = 256usize;
        let inter = 256usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let vocab = 256usize;
        let rank = 32usize;
        let top_k = 16usize;
        let conv_groups = hidden / 16;
        cfg.hidden_size = hidden as i64;
        cfg.intermediate_size = inter as i64;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = heads as i64;
        cfg.num_key_value_heads = kv_heads as i64;
        cfg.head_dim = head_dim as i64;
        cfg.vocab_size = vocab as i64;
        cfg.draft_vocab_size = vocab as i64;
        cfg.target_layer_ids = vec![1, 3];
        cfg.selector_rank = rank as i64;
        cfg.selector_top_k = top_k as i64;
        cfg.sliding_window = 32;

        let weights = DFlash2Weights {
            fc: synth_bf16_weight("fc.weight", hidden, 2 * hidden, 101, 0.08),
            hidden_norm: synth_loaded_vec("hidden_norm.weight", hidden, 1.0, 102),
            norm: synth_loaded_vec("norm.weight", hidden, 1.0, 103),
            embed_tokens: None,
            layers: vec![DFlash2LayerWeights {
                index: 0,
                input_layernorm: synth_loaded_vec("l0.in", hidden, 1.0, 104),
                post_attention_layernorm: synth_loaded_vec("l0.post", hidden, 1.0, 105),
                attention_conv_base_kernel: synth_loaded_vec("l0.acb", 4 * hidden, 0.5, 106),
                attention_conv_kernel_projection: synth_bf16_weight(
                    "l0.acp",
                    4 * conv_groups,
                    hidden,
                    107,
                    0.05,
                ),
                q_proj: synth_bf16_weight("l0.q", heads * head_dim, hidden, 108, 0.06),
                k_proj: synth_bf16_weight("l0.k", kv_heads * head_dim, hidden, 109, 0.06),
                v_proj: synth_bf16_weight("l0.v", kv_heads * head_dim, hidden, 110, 0.06),
                o_proj: synth_bf16_weight("l0.o", hidden, heads * head_dim, 111, 0.06),
                q_norm: synth_loaded_vec("l0.qn", head_dim, 1.0, 112),
                k_norm: synth_loaded_vec("l0.kn", head_dim, 1.0, 113),
                mlp_conv_base_kernel: synth_loaded_vec("l0.mcb", 4 * hidden, 0.5, 114),
                mlp_conv_kernel_projection: synth_bf16_weight(
                    "l0.mcp",
                    4 * conv_groups,
                    hidden,
                    115,
                    0.05,
                ),
                gate_proj: synth_bf16_weight("l0.gate", inter, hidden, 116, 0.06),
                up_proj: synth_bf16_weight("l0.up", inter, hidden, 117, 0.06),
                down_proj: synth_bf16_weight("l0.down", hidden, inter, 118, 0.06),
            }],
            hidden_projection: synth_bf16_weight("hidden_proj", rank, hidden, 119, 0.08),
            predecessor_codebook: synth_bf16_weight("pred_cb", vocab, rank, 120, 0.2),
            successor_codebook: synth_bf16_weight("succ_cb", vocab, rank, 121, 0.2),
        };
        let target_embed = synth_bf16_weight("target_embed", vocab, hidden, 201, 0.3);
        let target_lm_head = synth_bf16_weight("target_lm_head", vocab, hidden, 202, 0.3);
        (cfg, weights, target_embed, target_lm_head)
    }

    #[test]
    fn device_dflash2_lm_head_screen_matches_full_head() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (cfg, weights, target_embed, target_lm_head) = build_screened_dflash2_fixture();
        let hidden = cfg.hidden_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let vocab = cfg.vocab_size as usize;
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let screen = LmHeadScreen::pack_bf16(
            &cuda,
            &resident_output.buffers.primary,
            vocab,
            hidden,
            hidden,
        )
        .expect("pack_bf16 screen");

        let ctx_len = 5usize;
        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];

        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx_full = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.1,
            final_logit_softcap: 20.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };
        let ctx_screened = SidecarTargetCtx {
            lm_head_screen: Some(&screen),
            ..ctx_full
        };

        for placement in [DraftCodebookPlacement::Device, DraftCodebookPlacement::Host] {
            let mut drafter =
                DeviceDFlash2::load(&cuda, &blas, &cfg, &weights, DeviceKvType::Q8, placement)
                    .expect("load");
            drafter
                .on_target_commit(
                    &ctx_full,
                    &SidecarCapturedTaps {
                        start_pos: 0,
                        seq_len: ctx_len,
                        hidden_taps: &tap_devs,
                        aux_prev_taps: &[],
                        final_hidden: None,
                        gdn_views: &[],
                        qsa_indices: &[],
                    },
                )
                .expect("commit");
            let full = drafter
                .draft_greedy(&ctx_full, &mut scratch, 7, 5)
                .expect("full");
            let screened = drafter
                .draft_greedy(&ctx_screened, &mut scratch, 7, 5)
                .expect("screened");
            assert_eq!(full, screened, "screened mismatch for {placement:?}");
        }
    }

    fn snapshot_draft_outputs(
        drafter: &DeviceDFlash2,
        cuda: &Cuda,
        n: usize,
        hidden: usize,
        top_k: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
        let mut h_out = vec![0.0f32; (1 + n) * hidden];
        drafter
            .scratch
            .h_out
            .download_f32_prefix(cuda, &mut h_out)
            .expect("download h_out");
        let mut cand_vals = vec![0.0f32; n * top_k];
        drafter
            .scratch
            .cand_vals
            .download_f32_prefix(cuda, &mut cand_vals)
            .expect("download cand_vals");
        let cand_ids = drafter.host_cand_ids[..n * top_k].to_vec();
        (h_out, cand_vals, cand_ids)
    }

    #[test]
    fn device_dflash2_cuda_graph_matches_ungraphed_across_positions_and_truncate() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (cfg, weights, target_embed, target_lm_head) = build_screened_dflash2_fixture();
        let hidden = cfg.hidden_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let vocab = cfg.vocab_size as usize;
        let top_k = cfg.selector_top_k as usize;
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let screen = LmHeadScreen::pack_bf16(
            &cuda,
            &resident_output.buffers.primary,
            vocab,
            hidden,
            hidden,
        )
        .expect("pack_bf16 screen");

        let total_len = 8usize;
        let tap_a: Vec<f32> = (0..total_len * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let tap_b: Vec<f32> = (0..total_len * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let slice_taps = |start: usize, len: usize| -> Vec<(usize, DeviceBuffer)> {
            let s = start * hidden;
            let e = (start + len) * hidden;
            vec![
                (1usize, cuda.alloc_from(&tap_a[s..e]).expect("tap a")),
                (3usize, cuda.alloc_from(&tap_b[s..e]).expect("tap b")),
            ]
        };

        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx_full = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.1,
            final_logit_softcap: 20.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: total_len,
        };
        let ctx_screened = SidecarTargetCtx {
            lm_head_screen: Some(&screen),
            ..ctx_full
        };
        let env_graphs_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref())
                && cuda.profile_handle().is_none()
                && !mantle_engine::profile::enabled();

        for (label, run_ctx) in [("full", &ctx_full), ("screened", &ctx_screened)] {
            let mut ungraphed = DeviceDFlash2::load(
                &cuda,
                &blas,
                &cfg,
                &weights,
                DeviceKvType::Q8,
                DraftCodebookPlacement::Device,
            )
            .expect("load ungraphed");
            ungraphed.allow_graphs = false;

            let mut graphed = DeviceDFlash2::load(
                &cuda,
                &blas,
                &cfg,
                &weights,
                DeviceKvType::Q8,
                DraftCodebookPlacement::Device,
            )
            .expect("load graphed");

            let taps_0_4 = slice_taps(0, 4);
            let commit_0_4 = SidecarCapturedTaps {
                start_pos: 0,
                seq_len: 4,
                hidden_taps: &taps_0_4,
                aux_prev_taps: &[],
                final_hidden: None,
                gdn_views: &[],
                qsa_indices: &[],
            };
            ungraphed
                .on_target_commit(run_ctx, &commit_0_4)
                .expect("ungraphed commit 0..4");
            graphed
                .on_target_commit(run_ctx, &commit_0_4)
                .expect("graphed commit 0..4");

            let mut assert_step_eq =
                |tag: &str, u: &mut DeviceDFlash2, g: &mut DeviceDFlash2, anchor: u32, n: usize| {
                    let u_toks = u
                        .draft_greedy(run_ctx, &mut scratch, anchor, n)
                        .expect("ungraphed draft");
                    let g_toks = g
                        .draft_greedy(run_ctx, &mut scratch, anchor, n)
                        .expect("graphed draft");
                    let (u_hout, u_cvals, u_cids) =
                        snapshot_draft_outputs(u, &cuda, n, hidden, top_k);
                    let (g_hout, g_cvals, g_cids) =
                        snapshot_draft_outputs(g, &cuda, n, hidden, top_k);
                    assert_eq!(g_toks, u_toks, "{label}/{tag}: greedy tokens mismatch");
                    assert_eq!(g_hout, u_hout, "{label}/{tag}: h_out not bit-exact");
                    assert_eq!(g_cvals, u_cvals, "{label}/{tag}: cand_vals not bit-exact");
                    assert_eq!(g_cids, u_cids, "{label}/{tag}: host_cand_ids mismatch");
                };

            assert_step_eq("pos4_n5", &mut ungraphed, &mut graphed, 7, 5);
            if env_graphs_enabled {
                assert_eq!(graphed.draft_graphs.execs.len(), 1);
            }

            let taps_4_3 = slice_taps(4, 3);
            let commit_4_3 = SidecarCapturedTaps {
                start_pos: 4,
                seq_len: 3,
                hidden_taps: &taps_4_3,
                aux_prev_taps: &[],
                final_hidden: None,
                gdn_views: &[],
                qsa_indices: &[],
            };
            ungraphed
                .on_target_commit(run_ctx, &commit_4_3)
                .expect("ungraphed commit 4..7");
            graphed
                .on_target_commit(run_ctx, &commit_4_3)
                .expect("graphed commit 4..7");
            assert_step_eq("pos7_n5_replay", &mut ungraphed, &mut graphed, 11, 5);
            if env_graphs_enabled {
                assert_eq!(graphed.draft_graphs.execs.len(), 1);
            }

            ungraphed.truncate(&cuda, 5).expect("ungraphed truncate");
            graphed.truncate(&cuda, 5).expect("graphed truncate");
            assert_step_eq("trunc5_n5_replay", &mut ungraphed, &mut graphed, 13, 5);
            if env_graphs_enabled {
                assert_eq!(graphed.draft_graphs.execs.len(), 1);
            }

            assert_step_eq("trunc5_n3", &mut ungraphed, &mut graphed, 13, 3);
            if env_graphs_enabled {
                assert_eq!(graphed.draft_graphs.execs.len(), 2);
            }

            ungraphed.reset(&cuda).expect("ungraphed reset");
            graphed.reset(&cuda).expect("graphed reset");
            assert!(graphed.draft_graphs.execs.is_empty());

            ungraphed
                .on_target_commit(run_ctx, &commit_0_4)
                .expect("ungraphed recommit");
            graphed
                .on_target_commit(run_ctx, &commit_0_4)
                .expect("graphed recommit");
            assert_step_eq("reset_pos4_n5", &mut ungraphed, &mut graphed, 7, 5);
            assert!(ungraphed.draft_graphs.execs.is_empty());
            if env_graphs_enabled {
                assert_eq!(graphed.draft_graphs.execs.len(), 1);
            }
        }
    }

    fn build_synth_dflash2_fixture(
        is_causal: bool,
        softcap: Option<f64>,
        softcap_mode: SelectorSoftcapMode,
        lm_scale: f32,
    ) -> (DFlash2Config, DFlash2Weights, Weight, Weight) {
        let dir = oracle_dir();
        let cfg_bytes =
            std::fs::read(dir.join("tiny-model").join("config.json")).expect("read config");
        let Some(SidecarConfig::DFlash2(mut cfg)) =
            parse_sidecar_config(&cfg_bytes).expect("parse config")
        else {
            panic!("expected DFlash2Config");
        };
        let hidden = 128usize;
        let inter = 128usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let vocab = 64usize;
        let rank = 16usize;
        let top_k = 8usize;
        let conv_groups = hidden / 16;
        cfg.hidden_size = hidden as i64;
        cfg.intermediate_size = inter as i64;
        cfg.num_hidden_layers = 1;
        cfg.num_attention_heads = heads as i64;
        cfg.num_key_value_heads = kv_heads as i64;
        cfg.head_dim = head_dim as i64;
        cfg.vocab_size = vocab as i64;
        cfg.draft_vocab_size = vocab as i64;
        cfg.mask_token_id = (vocab - 1) as i64;
        cfg.target_layer_ids = vec![1, 3];
        cfg.selector_rank = rank as i64;
        cfg.selector_top_k = top_k as i64;
        cfg.sliding_window = 5;
        cfg.is_causal = is_causal;
        cfg.final_logit_softcapping = softcap;
        cfg.selector_softcap_mode = softcap_mode;

        let weights = DFlash2Weights {
            fc: synth_bf16_weight("fc.weight", hidden, 2 * hidden, 301, 0.12),
            hidden_norm: synth_loaded_vec("hidden_norm.weight", hidden, 1.0, 302),
            norm: synth_loaded_vec("norm.weight", hidden, 1.0, 303),
            embed_tokens: None,
            layers: vec![DFlash2LayerWeights {
                index: 0,
                input_layernorm: synth_loaded_vec("l0.in", hidden, 1.0, 304),
                post_attention_layernorm: synth_loaded_vec("l0.post", hidden, 1.0, 305),
                attention_conv_base_kernel: synth_loaded_vec("l0.acb", 4 * hidden, 0.5, 306),
                attention_conv_kernel_projection: synth_bf16_weight(
                    "l0.acp",
                    4 * conv_groups,
                    hidden,
                    307,
                    0.08,
                ),
                q_proj: synth_bf16_weight("l0.q", heads * head_dim, hidden, 308, 0.1),
                k_proj: synth_bf16_weight("l0.k", kv_heads * head_dim, hidden, 309, 0.1),
                v_proj: synth_bf16_weight("l0.v", kv_heads * head_dim, hidden, 310, 0.1),
                o_proj: synth_bf16_weight("l0.o", hidden, heads * head_dim, 311, 0.1),
                q_norm: synth_loaded_vec("l0.qn", head_dim, 1.0, 312),
                k_norm: synth_loaded_vec("l0.kn", head_dim, 1.0, 313),
                mlp_conv_base_kernel: synth_loaded_vec("l0.mcb", 4 * hidden, 0.5, 314),
                mlp_conv_kernel_projection: synth_bf16_weight(
                    "l0.mcp",
                    4 * conv_groups,
                    hidden,
                    315,
                    0.08,
                ),
                gate_proj: synth_bf16_weight("l0.gate", inter, hidden, 316, 0.1),
                up_proj: synth_bf16_weight("l0.up", inter, hidden, 317, 0.1),
                down_proj: synth_bf16_weight("l0.down", hidden, inter, 318, 0.1),
            }],
            hidden_projection: synth_bf16_weight("hidden_proj", rank, hidden, 319, 0.12),
            predecessor_codebook: synth_bf16_weight("pred_cb", vocab, rank, 320, 0.4),
            successor_codebook: synth_bf16_weight("succ_cb", vocab, rank, 321, 0.4),
        };
        let target_embed = synth_bf16_weight("target_embed", vocab, hidden, 401, 0.4);
        let target_lm_head = synth_bf16_weight("target_lm_head", vocab, hidden, 402, lm_scale);
        (cfg, weights, target_embed, target_lm_head)
    }

    #[test]
    fn device_dflash2_non_causal_block_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (cfg_nc, weights, target_embed, target_lm_head) =
            build_synth_dflash2_fixture(false, None, SelectorSoftcapMode::BeforeCorrection, 0.4);
        let mut cfg_c = cfg_nc.clone();
        cfg_c.is_causal = true;

        let hidden = cfg_nc.hidden_size as usize;
        let vocab = cfg_nc.vocab_size as usize;
        let heads = cfg_nc.num_attention_heads as usize;
        let prefix_len = 9usize;
        let n_draft = 5usize;

        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let tap_a: Vec<f32> = (0..prefix_len * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let tap_b: Vec<f32> = (0..prefix_len * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.06)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_a).unwrap()),
            (3usize, cuda.alloc_from(&tap_b).unwrap()),
        ];

        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg_nc.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: prefix_len,
        };
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: prefix_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };

        let mut gpu_nc = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg_nc,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load nc");
        gpu_nc.on_target_commit(&ctx, &taps).expect("commit nc");
        let gpu_nc_toks = gpu_nc
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("draft nc");
        let mut gpu_nc_hout = vec![0.0f32; (1 + n_draft) * hidden];
        gpu_nc
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut gpu_nc_hout)
            .expect("download nc h_out");

        let mut gpu_c = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg_c,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load c");
        gpu_c.on_target_commit(&ctx, &taps).expect("commit c");
        gpu_c
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("draft c");
        let mut gpu_c_hout = vec![0.0f32; (1 + n_draft) * hidden];
        gpu_c
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut gpu_c_hout)
            .expect("download c h_out");
        assert!(
            mantle_testkit::max_abs_diff(&gpu_nc_hout[..hidden], &gpu_c_hout[..hidden]) > 1e-2,
            "row 0 h_out should differ between causal and non-causal block attention"
        );

        let mut cpu_nc =
            mantle_engine::dflash2::CpuDFlash2::new(cfg_nc, weights).expect("CpuDFlash2");
        cpu_nc
            .ingest_taps(&[&tap_a, &tap_b], 0, prefix_len)
            .expect("cpu ingest");
        let cpu_res = cpu_nc
            .draft_greedy(&target_embed, &target_lm_head, 3, n_draft)
            .expect("cpu draft");
        assert_eq!(gpu_nc_toks, cpu_res.proposed);
    }

    #[test]
    fn device_dflash2_selector_softcap_after_correction_matches_cpu() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (cfg_after, weights, target_embed, target_lm_head) = build_synth_dflash2_fixture(
            false,
            Some(2.0),
            SelectorSoftcapMode::AfterCorrection,
            1.5,
        );
        let mut cfg_before = cfg_after.clone();
        cfg_before.selector_softcap_mode = SelectorSoftcapMode::BeforeCorrection;

        let hidden = cfg_after.hidden_size as usize;
        let vocab = cfg_after.vocab_size as usize;
        let heads = cfg_after.num_attention_heads as usize;
        let ctx_len = 4usize;
        let n_draft = 3usize;

        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.09)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];

        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg_after.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: ctx_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };

        let mut gpu_after = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg_after,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load after");
        gpu_after
            .on_target_commit(&ctx, &taps)
            .expect("commit after");
        let mut gpu_after_scores: Vec<Vec<(usize, f32)>> = Vec::new();
        let gpu_after_toks = gpu_after
            .draft_stochastic(&ctx, &mut scratch, 5, n_draft, &mut |pairs| {
                gpu_after_scores.push(pairs.to_vec());
                pairs[0].0 as i32
            })
            .expect("draft after");

        let mut gpu_before = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg_before,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load before");
        gpu_before
            .on_target_commit(&ctx, &taps)
            .expect("commit before");
        let mut gpu_before_scores: Vec<Vec<(usize, f32)>> = Vec::new();
        gpu_before
            .draft_stochastic(&ctx, &mut scratch, 5, n_draft, &mut |pairs| {
                gpu_before_scores.push(pairs.to_vec());
                pairs[0].0 as i32
            })
            .expect("draft before");

        let mut cpu_after =
            mantle_engine::dflash2::CpuDFlash2::new(cfg_after, weights).expect("CpuDFlash2");
        cpu_after
            .ingest_taps(&[&tap_vals, &tap_vals], 0, ctx_len)
            .expect("cpu ingest");
        let mut cpu_after_scores: Vec<Vec<(usize, f32)>> = Vec::new();
        let cpu_after_toks = cpu_after
            .draft_block(
                &target_embed,
                &target_lm_head,
                5,
                n_draft,
                Some(&mut |pairs| {
                    cpu_after_scores.push(pairs.to_vec());
                    pairs[0].0 as i32
                }),
            )
            .expect("cpu draft")
            .proposed;

        assert_eq!(gpu_after_toks, cpu_after_toks);
        let mut max_mode_diff = 0.0f32;
        for slot in 0..n_draft {
            for &(cid, gsc) in &gpu_after_scores[slot] {
                assert!(
                    gsc.abs() <= 2.0 + 1e-5,
                    "after_correction score {gsc} exceeded cap"
                );
                let (_, csc) = cpu_after_scores[slot]
                    .iter()
                    .find(|&&(id, _)| id == cid)
                    .expect("candidate id match");
                assert!(
                    (gsc - csc).abs() < 0.1,
                    "slot {slot} cid {cid} diff {} >= 0.1 (gpu={gsc}, cpu={csc})",
                    (gsc - csc).abs()
                );
                if let Some(&(_, bsc)) = gpu_before_scores[slot].iter().find(|&&(id, _)| id == cid)
                {
                    max_mode_diff = max_mode_diff.max((gsc - bsc).abs());
                }
            }
        }
        assert!(
            max_mode_diff > 1e-2,
            "after_correction and before_correction scores unexpectedly identical"
        );
    }

    #[test]
    fn device_dflash2_applies_target_embedding_norm_before_scaling() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (mut cfg, weights, target_embed, target_lm_head) =
            build_synth_dflash2_fixture(false, None, SelectorSoftcapMode::BeforeCorrection, 0.8);
        cfg.selector_rank = 16;
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let ctx_len = 4usize;
        let n_draft = 4usize;

        let mut weights = weights;
        weights.hidden_projection = synth_bf16_weight("hp", 16, hidden, 319, 0.12);
        weights.predecessor_codebook = synth_bf16_weight("pc", vocab, 16, 320, 0.4);
        weights.successor_codebook = synth_bf16_weight("sc", vocab, 16, 321, 0.4);

        let mut embed_norm_vals: Vec<f32> = (0..hidden)
            .map(|i| if i % 7 == 0 { -0.8 } else { 0.6 })
            .collect();
        embed_norm_vals[0] = 6.0;
        embed_norm_vals[1] = -2.5;
        let enorm_dev = cuda.alloc_from(&embed_norm_vals).expect("enorm_dev");

        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];

        let emb_mult = 2.0f32;
        let eps = cfg.rms_norm_eps as f32;
        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx_res = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: Some(&enorm_dev),
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: emb_mult,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: eps,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };
        let ctx_host = SidecarTargetCtx {
            resident_embedding: None,
            ..ctx_res
        };
        let ctx_unnorm = SidecarTargetCtx {
            embedding_norm: None,
            ..ctx_res
        };
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: ctx_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };

        let mut norm_embed_bytes = Vec::with_capacity(vocab * hidden * 2);
        let mut row = Vec::with_capacity(hidden);
        let mut normed = vec![0.0f32; hidden];
        for tok in 0..vocab {
            host_embedding_row(&target_embed, tok as u32, &mut row).expect("host_embedding_row");
            mantle_ops::norm::rms_norm(&mut normed, &row, &embed_norm_vals, eps);
            for &v in &normed {
                norm_embed_bytes.extend_from_slice(&f32_to_bf16_bits(v * emb_mult).to_le_bytes());
            }
        }
        let cpu_embed = Weight::Dense {
            name: "normed_embed".to_string(),
            mat: Mat::from_owned(vocab, hidden, ModelDType::BF16, norm_embed_bytes).expect("mat"),
        };
        let mut cpu = mantle_engine::dflash2::CpuDFlash2::new(cfg.clone(), weights.clone())
            .expect("CpuDFlash2");
        cpu.ingest_taps(&[&tap_vals, &tap_vals], 0, ctx_len)
            .expect("cpu ingest");
        let cpu_toks = cpu
            .draft_greedy(&cpu_embed, &target_lm_head, 5, n_draft)
            .expect("cpu draft")
            .proposed;

        for (label, run_ctx) in [("resident", &ctx_res), ("host", &ctx_host)] {
            let mut gpu = DeviceDFlash2::load(
                &cuda,
                &blas,
                &cfg,
                &weights,
                DeviceKvType::F16,
                DraftCodebookPlacement::Host,
            )
            .expect("load gpu");
            gpu.on_target_commit(run_ctx, &taps).expect("commit gpu");
            let gpu_toks = gpu
                .draft_greedy(run_ctx, &mut scratch, 5, n_draft)
                .expect("draft gpu");
            assert_eq!(gpu_toks, cpu_toks, "{label} embedding_norm mismatch");
        }

        let mut gpu_unnorm = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load unnorm");
        gpu_unnorm
            .on_target_commit(&ctx_unnorm, &taps)
            .expect("commit unnorm");
        gpu_unnorm
            .draft_greedy(&ctx_unnorm, &mut scratch, 5, n_draft)
            .expect("draft unnorm");
        let mut h_unnorm = vec![0.0f32; (1 + n_draft) * hidden];
        gpu_unnorm
            .scratch
            .h_out
            .download_f32_prefix(&cuda, &mut h_unnorm)
            .expect("download unnorm");
        let mut cpu_ref_in = vec![0.0f32; (1 + n_draft) * hidden];
        for r in 0..=n_draft {
            let tok = if r == 0 {
                5u32
            } else {
                cfg.mask_token_id as u32
            };
            host_embedding_row(&cpu_embed, tok, &mut row).expect("host_embedding_row");
            cpu_ref_in[r * hidden..(r + 1) * hidden].copy_from_slice(&row);
        }
        let cpu_hout = cpu
            .forward_hidden(&cpu_ref_in, 1 + n_draft)
            .expect("cpu forward_hidden");
        assert!(
            mantle_testkit::max_abs_diff(&h_unnorm, &cpu_hout) > 1e-1,
            "unnormalized and normalized h_out must differ significantly"
        );
    }

    #[test]
    fn device_dflash2_respects_unpadded_vocab_size() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (cfg, weights, target_embed, target_lm_head) = build_screened_dflash2_fixture();
        let hidden = cfg.hidden_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let full_vocab = cfg.vocab_size as usize;
        let eff_vocab = 200usize;
        let ctx_len = 5usize;
        let n_draft = 4usize;

        let lm_mat = match &target_lm_head {
            Weight::Dense { mat, .. } => mat,
            other => panic!("unexpected lm_head {other:?}"),
        };
        let mut poisoned_bytes = lm_mat.raw().to_vec();
        let pos_100 = f32_to_bf16_bits(100.0).to_le_bytes();
        for row in eff_vocab..full_vocab {
            for col in 0..hidden {
                let off = (row * hidden + col) * 2;
                poisoned_bytes[off..off + 2].copy_from_slice(&pos_100);
            }
        }
        let poisoned_lm_head = Weight::Dense {
            name: "poisoned_lm_head".to_string(),
            mat: Mat::from_owned(full_vocab, hidden, ModelDType::BF16, poisoned_bytes)
                .expect("poisoned mat"),
        };
        let sliced_bytes = lm_mat.raw()[..eff_vocab * hidden * 2].to_vec();
        let sliced_lm_head = Weight::Dense {
            name: "sliced_lm_head".to_string(),
            mat: Mat::from_owned(eff_vocab, hidden, ModelDType::BF16, sliced_bytes)
                .expect("sliced mat"),
        };

        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &poisoned_lm_head, &mut cache).expect("lm_head");
        let screen = LmHeadScreen::pack_bf16(
            &cuda,
            &resident_output.buffers.primary,
            eff_vocab,
            hidden,
            hidden,
        )
        .expect("pack_bf16 screen");

        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 21) as f32 - 10.0) * 0.05)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];

        let mut cpu =
            mantle_engine::dflash2::CpuDFlash2::new(cfg.clone(), weights.clone()).expect("cpu");
        cpu.ingest_taps(&[&tap_vals, &tap_vals], 0, ctx_len)
            .expect("cpu ingest");
        let cpu_toks = cpu
            .draft_greedy(&target_embed, &sliced_lm_head, 7, n_draft)
            .expect("cpu draft")
            .proposed;
        assert!(cpu_toks.iter().all(|&t| (t as usize) < eff_vocab));

        let mut scratch = dummy_scratch(&cuda, hidden, full_vocab, heads);
        let ctx_full = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: eff_vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };
        let ctx_screened = SidecarTargetCtx {
            lm_head_screen: Some(&screen),
            ..ctx_full
        };
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: ctx_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };

        for (label, run_ctx) in [("unscreened", &ctx_full), ("screened", &ctx_screened)] {
            let mut gpu = DeviceDFlash2::load(
                &cuda,
                &blas,
                &cfg,
                &weights,
                DeviceKvType::F16,
                DraftCodebookPlacement::Host,
            )
            .expect("load");
            gpu.on_target_commit(run_ctx, &taps).expect("commit");
            let gpu_toks = gpu
                .draft_greedy(run_ctx, &mut scratch, 7, n_draft)
                .expect("draft");
            assert!(
                gpu_toks.iter().all(|&t| t >= 0 && (t as usize) < eff_vocab),
                "{label} picked padded vocab token: {gpu_toks:?}"
            );
            assert_eq!(gpu_toks, cpu_toks, "{label} unpadded_vocab_size mismatch");
        }
    }

    #[test]
    fn device_dflash2_host_codebook_cpu_scoring_matches_device_across_modes() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");

        let (mut cfg, base_weights, target_embed, target_lm_head) = build_synth_dflash2_fixture(
            false,
            Some(2.5),
            SelectorSoftcapMode::AfterCorrection,
            1.2,
        );
        // Use rank = 32 so nq4-32 codebook encoding exercises the quantized host path.
        let hidden = 256usize;
        let vocab = 128usize;
        let rank = 32usize;
        let top_k = 8usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 64usize;
        let inter = 128usize;
        let conv_groups = hidden / 16;
        cfg.hidden_size = hidden as i64;
        cfg.intermediate_size = inter as i64;
        cfg.num_attention_heads = heads as i64;
        cfg.num_key_value_heads = kv_heads as i64;
        cfg.head_dim = head_dim as i64;
        cfg.vocab_size = vocab as i64;
        cfg.draft_vocab_size = vocab as i64;
        cfg.mask_token_id = (vocab - 1) as i64;
        cfg.selector_rank = rank as i64;
        cfg.selector_top_k = top_k as i64;
        let _ = (base_weights, target_embed, target_lm_head);

        let make_nq4_cb = |name: &str, seed: u64| -> Weight {
            let mut state = seed;
            let vals: Vec<f32> = (0..vocab * rank)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((state >> 33) as f32) / 2_147_483_648.0 - 0.5) * 0.6
                })
                .collect();
            let (dt, raw) = mcf::encode_nq_tensor(&vals, vocab, rank, 32).expect("encode nq4");
            let mat = Mat::from_owned_raw(vocab, rank, dt, raw).expect("nq4 mat");
            Weight::QuantRaw {
                name: name.to_string(),
                mat,
            }
        };

        let layer = mantle_engine::dflash2::DFlash2LayerWeights {
            index: 0,
            input_layernorm: synth_loaded_vec("in_ln", hidden, 1.0, 11),
            post_attention_layernorm: synth_loaded_vec("post_ln", hidden, 1.0, 13),
            attention_conv_base_kernel: synth_loaded_vec("ac_base", 4 * hidden, 0.25, 17),
            attention_conv_kernel_projection: synth_bf16_weight(
                "ac_proj",
                4 * conv_groups,
                hidden,
                19,
                0.08,
            ),
            q_proj: synth_bf16_weight("q_proj", heads * head_dim, hidden, 23, 0.12),
            k_proj: synth_bf16_weight("k_proj", kv_heads * head_dim, hidden, 29, 0.12),
            v_proj: synth_bf16_weight("v_proj", kv_heads * head_dim, hidden, 31, 0.12),
            o_proj: synth_bf16_weight("o_proj", hidden, heads * head_dim, 37, 0.12),
            q_norm: synth_loaded_vec("q_norm", head_dim, 1.0, 41),
            k_norm: synth_loaded_vec("k_norm", head_dim, 1.0, 43),
            mlp_conv_base_kernel: synth_loaded_vec("mc_base", 4 * hidden, 0.25, 47),
            mlp_conv_kernel_projection: synth_bf16_weight(
                "mc_proj",
                4 * conv_groups,
                hidden,
                53,
                0.08,
            ),
            gate_proj: synth_bf16_weight("gate", inter, hidden, 59, 0.12),
            up_proj: synth_bf16_weight("up", inter, hidden, 61, 0.12),
            down_proj: synth_bf16_weight("down", hidden, inter, 67, 0.12),
        };
        let bf16_weights = DFlash2Weights {
            fc: synth_bf16_weight("fc", hidden, 2 * hidden, 71, 0.1),
            hidden_norm: synth_loaded_vec("h_norm", hidden, 1.0, 73),
            norm: synth_loaded_vec("norm", hidden, 1.0, 79),
            embed_tokens: None,
            layers: vec![layer],
            hidden_projection: synth_bf16_weight("hp", rank, hidden, 83, 0.15),
            predecessor_codebook: synth_bf16_weight("pred", vocab, rank, 89, 0.35),
            successor_codebook: synth_bf16_weight("succ", vocab, rank, 97, 0.35),
        };
        let mut nq4_weights = bf16_weights.clone();
        nq4_weights.predecessor_codebook = make_nq4_cb("pred_nq4", 101);
        nq4_weights.successor_codebook = make_nq4_cb("succ_nq4", 103);

        let target_embed = synth_bf16_weight("embed", vocab, hidden, 107, 0.3);
        let target_lm_head = synth_bf16_weight("lm_head", vocab, hidden, 109, 0.3);
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let screen = LmHeadScreen::pack_bf16(
            &cuda,
            &resident_output.buffers.primary,
            vocab,
            hidden,
            hidden,
        )
        .expect("pack_bf16 screen");

        let ctx_len = 4usize;
        let n_draft = 5usize;
        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: ctx_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };
        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx_full = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };
        let ctx_screened = SidecarTargetCtx {
            lm_head_screen: Some(&screen),
            ..ctx_full
        };

        for (cb_label, weights, score_tol) in [
            ("bf16", &bf16_weights, 1e-4f32),
            ("nq4", &nq4_weights, 2e-2f32),
        ] {
            for mode in [
                SelectorSoftcapMode::BeforeCorrection,
                SelectorSoftcapMode::AfterCorrection,
            ] {
                let mut mode_cfg = cfg.clone();
                mode_cfg.selector_softcap_mode = mode;
                for (head_label, run_ctx) in [("full", &ctx_full), ("screened", &ctx_screened)] {
                    let mut dev = DeviceDFlash2::load(
                        &cuda,
                        &blas,
                        &mode_cfg,
                        weights,
                        DeviceKvType::F16,
                        DraftCodebookPlacement::Device,
                    )
                    .expect("load dev");
                    let mut host = DeviceDFlash2::load(
                        &cuda,
                        &blas,
                        &mode_cfg,
                        weights,
                        DeviceKvType::F16,
                        DraftCodebookPlacement::Host,
                    )
                    .expect("load host");
                    assert!(dev.vram_bytes() > host.vram_bytes());

                    dev.on_target_commit(run_ctx, &taps).expect("commit dev");
                    host.on_target_commit(run_ctx, &taps).expect("commit host");

                    let dev_greedy = dev
                        .draft_greedy(run_ctx, &mut scratch, 7, n_draft)
                        .expect("dev greedy");
                    let host_greedy = host
                        .draft_greedy(run_ctx, &mut scratch, 7, n_draft)
                        .expect("host greedy");
                    assert_eq!(
                        host_greedy, dev_greedy,
                        "{cb_label}/{mode:?}/{head_label}: greedy mismatch"
                    );

                    let mut dev_pairs: Vec<Vec<(usize, f32)>> = Vec::new();
                    let mut host_pairs: Vec<Vec<(usize, f32)>> = Vec::new();
                    let dev_stoch = dev
                        .draft_stochastic(run_ctx, &mut scratch, 7, n_draft, &mut |pairs| {
                            dev_pairs.push(pairs.to_vec());
                            pairs[1 % pairs.len()].0 as i32
                        })
                        .expect("dev stoch");
                    let host_stoch = host
                        .draft_stochastic(run_ctx, &mut scratch, 7, n_draft, &mut |pairs| {
                            host_pairs.push(pairs.to_vec());
                            pairs[1 % pairs.len()].0 as i32
                        })
                        .expect("host stoch");
                    assert_eq!(
                        host_stoch, dev_stoch,
                        "{cb_label}/{mode:?}/{head_label}: stochastic mismatch"
                    );
                    assert_eq!(host_pairs.len(), n_draft);
                    for slot in 0..n_draft {
                        assert_eq!(host_pairs[slot].len(), top_k);
                        for (j, (&(hid, hsc), &(did, dsc))) in
                            host_pairs[slot].iter().zip(&dev_pairs[slot]).enumerate()
                        {
                            assert_eq!(
                                hid, did,
                                "{cb_label}/{mode:?}/{head_label} slot {slot}[{j}] id"
                            );
                            assert!(
                                (hsc - dsc).abs() < score_tol,
                                "{cb_label}/{mode:?}/{head_label} slot {slot}[{j}] diff={} >= {score_tol} (host={hsc}, dev={dsc})",
                                (hsc - dsc).abs()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn selector_slot_stats_and_token_prob_handle_edge_cases() {
        // Distinct scores: verify top1_prob and margin against closed form.
        let scores = [1.0f32, 3.0, 2.0, f32::NEG_INFINITY];
        let (best_j, top1_prob, margin) = selector_slot_stats(&scores);
        assert_eq!(best_j, 1);
        assert!((margin - 1.0).abs() < 1e-6);
        let denom = (-2.0f32).exp() + 1.0 + (-1.0f32).exp();
        assert!((top1_prob - 1.0 / denom).abs() < 1e-6);
        let cids = [10i32, 20, 30, 40];
        assert!((selector_token_prob(&cids, &scores, 20) - top1_prob).abs() < 1e-6);
        assert!((selector_token_prob(&cids, &scores, 30) - (-1.0f32).exp() / denom).abs() < 1e-6);
        assert_eq!(selector_token_prob(&cids, &scores, 99), 0.0);

        // Single finite candidate has prob = 1.0 and infinite margin.
        let single = [f32::NEG_INFINITY, 2.5, f32::NAN];
        let (best_j, prob, margin) = selector_slot_stats(&single);
        assert_eq!(best_j, 1);
        assert!((prob - 1.0).abs() < 1e-6);
        assert!(margin.is_infinite() && margin.is_sign_positive());

        // All non-finite scores yield zero confidence and zero margin.
        let (_, prob, margin) = selector_slot_stats(&[f32::NEG_INFINITY, f32::NAN]);
        assert_eq!(prob, 0.0);
        assert_eq!(margin, 0.0);
    }

    #[test]
    fn dflash2_adaptive_defaults_and_env_parser() {
        assert_eq!(default_dflash2_adaptive(0), None);
        assert_eq!(
            default_dflash2_adaptive(23),
            Some(AdaptiveDraft {
                criterion: AdaptiveCriterion::Top1Prob,
                threshold: 0.50,
                min_tokens: 0,
                adapt_block_len: false,
            })
        );
        assert_eq!(parse_dflash2_adaptive_spec("off"), Some(None));
        assert_eq!(parse_dflash2_adaptive_spec("0"), Some(None));
        assert_eq!(
            parse_dflash2_adaptive_spec("prob:0.45:min1:adapt"),
            Some(Some(AdaptiveDraft {
                criterion: AdaptiveCriterion::Top1Prob,
                threshold: 0.45,
                min_tokens: 1,
                adapt_block_len: true,
            }))
        );
        assert_eq!(
            parse_dflash2_adaptive_spec("margin:1.25"),
            Some(Some(AdaptiveDraft {
                criterion: AdaptiveCriterion::LogitMargin,
                threshold: 1.25,
                min_tokens: 0,
                adapt_block_len: false,
            }))
        );
        assert_eq!(parse_dflash2_adaptive_spec(""), None);
        assert_eq!(parse_dflash2_adaptive_spec("bogus:0.5"), None);
        assert_eq!(parse_dflash2_adaptive_spec("prob:-0.1"), None);
    }

    #[test]
    fn dflash2_confidence_and_adaptive_truncation_match_host_and_device() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = Blas::new(&cuda).expect("blas");
        let (cfg, weights, target_embed, target_lm_head) =
            build_synth_dflash2_fixture(false, None, SelectorSoftcapMode::BeforeCorrection, 1.0);
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let heads = cfg.num_attention_heads as usize;
        let mut cache = HashMap::new();
        let resident_embed = upload_weight(&cuda, &target_embed, &mut cache).expect("embed");
        let resident_output = upload_weight(&cuda, &target_lm_head, &mut cache).expect("lm_head");
        let ctx_len = 4usize;
        let tap_vals: Vec<f32> = (0..ctx_len * hidden)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let tap_devs = vec![
            (1usize, cuda.alloc_from(&tap_vals).unwrap()),
            (3usize, cuda.alloc_from(&tap_vals).unwrap()),
        ];
        let taps = SidecarCapturedTaps {
            start_pos: 0,
            seq_len: ctx_len,
            hidden_taps: &tap_devs,
            aux_prev_taps: &[],
            final_hidden: None,
            gdn_views: &[],
            qsa_indices: &[],
        };
        let mut scratch = dummy_scratch(&cuda, hidden, vocab, heads);
        let ctx = SidecarTargetCtx {
            cuda: &cuda,
            blas: &blas,
            mma_terms: MmaTerms::One,
            int8_decode: Int8Decode::Fast,
            embedding: &target_embed,
            resident_embedding: Some(&resident_embed),
            embedding_norm: None,
            output: &resident_output,
            lm_head_screen: None,
            target_hidden: hidden,
            embedding_multiplier: 1.0,
            mu_p_scale: 1.0,
            lm_head_multiplier: 1.0,
            final_logit_softcap: 0.0,
            rms_epsilon: cfg.rms_norm_eps as f32,
            unpadded_vocab_size: vocab,
            kv_cache: &[],
            gdn_states: &[],
            gdn_boundaries: &[],
            target_pos: ctx_len,
        };

        let mut dev = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Device,
        )
        .expect("load device");
        let mut host = DeviceDFlash2::load(
            &cuda,
            &blas,
            &cfg,
            &weights,
            DeviceKvType::F16,
            DraftCodebookPlacement::Host,
        )
        .expect("load host");
        dev.on_target_commit(&ctx, &taps).expect("commit dev");
        host.on_target_commit(&ctx, &taps).expect("commit host");

        // Confidence validation and disabled default.
        assert_eq!(dev.confidence(), 0.0);
        assert!(dev.set_confidence(-0.1).is_err());
        assert!(dev.set_confidence(1.1).is_err());
        assert!(dev.set_confidence(f64::NAN).is_err());
        let n_draft = 4usize;
        let full_dev = dev
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("full dev");
        assert!(dev.last_draft_confidences().is_empty());

        // Enabling confidence produces identical per-slot probabilities on Host and Device.
        dev.set_confidence(0.5).expect("set dev conf");
        host.set_confidence(0.5).expect("set host conf");
        let dev_toks = dev
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("dev greedy conf");
        let host_toks = host
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("host greedy conf");
        assert_eq!(dev_toks, full_dev);
        assert_eq!(host_toks, full_dev);
        let dev_conf = dev.last_draft_confidences().to_vec();
        let host_conf = host.last_draft_confidences().to_vec();
        assert_eq!(dev_conf.len(), n_draft);
        assert_eq!(host_conf.len(), n_draft);
        for (slot, (&dc, &hc)) in dev_conf.iter().zip(&host_conf).enumerate() {
            assert!(
                (0.0..=1.0).contains(&dc) && dc > 0.0,
                "slot {slot}: dev prob {dc} outside (0, 1]"
            );
            assert!(
                (dc - hc).abs() < 1e-4,
                "slot {slot}: dev prob {dc} != host prob {hc}"
            );
        }

        // Lossless adaptive truncation: impossible threshold with min_tokens=0 yields 0 tokens.
        let zero_policy = AdaptiveDraft {
            criterion: AdaptiveCriterion::Top1Prob,
            threshold: 1.01,
            min_tokens: 0,
            adapt_block_len: true,
        };
        dev.set_adaptive_draft(Some(zero_policy));
        host.set_adaptive_draft(Some(zero_policy));
        assert!(
            dev.draft_greedy(&ctx, &mut scratch, 3, n_draft)
                .expect("dev zero")
                .is_empty()
        );
        assert!(
            host.draft_greedy(&ctx, &mut scratch, 3, n_draft)
                .expect("host zero")
                .is_empty()
        );
        assert!(dev.last_draft_confidences().is_empty());
        assert!(host.last_draft_confidences().is_empty());

        // Impossible threshold with min_tokens=2 keeps exact 2-token prefix on both paths.
        let min2_policy = AdaptiveDraft {
            criterion: AdaptiveCriterion::LogitMargin,
            threshold: 1e6,
            min_tokens: 2,
            adapt_block_len: false,
        };
        dev.set_adaptive_draft(Some(min2_policy));
        host.set_adaptive_draft(Some(min2_policy));
        let dev_min2 = dev
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("dev min2");
        let host_min2 = host
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("host min2");
        assert_eq!(dev_min2, full_dev[..2]);
        assert_eq!(host_min2, full_dev[..2]);
        assert_eq!(dev.last_draft_confidences().len(), 2);
        assert_eq!(host.last_draft_confidences().len(), 2);

        // Adaptive block length grows back on full acceptance and resets on `reset`.
        let grow_policy = AdaptiveDraft {
            criterion: AdaptiveCriterion::Top1Prob,
            threshold: 0.0,
            min_tokens: 0,
            adapt_block_len: true,
        };
        host.set_adaptive_draft(Some(grow_policy));
        host.current_block_len = 2;
        let grown0 = host
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("adapt 2");
        assert_eq!(grown0, full_dev[..2]);
        host.on_round_accepted(2);
        let grown1 = host
            .draft_greedy(&ctx, &mut scratch, 3, n_draft)
            .expect("adapt 4");
        assert_eq!(grown1, full_dev);
        host.set_confidence(0.0).expect("clear conf");
        assert!(host.last_draft_confidences().is_empty());
        host.reset(&cuda).expect("reset host");
        assert_eq!(host.current_block_len, host.max_draft_tokens());
    }
}
