//! Shared interface between [`DeviceModel`] and sidecar speculative drafters
//! (`DFlash 2`, `DSpine2`, and `DSpark`).

use std::collections::HashSet;

use super::*;
use crate::{DType, rmsnorm_rows, scale_f32_in_place_n, store_kv_f16_rows, store_kv_q8_rows};

/// Adds `buf`'s VRAM size to `total` if its device address has not been counted yet.
pub(super) fn account_buf(buf: &DeviceBuffer, addrs: &mut HashSet<usize>, total: &mut usize) {
    if addrs.insert(buf.address()) {
        *total = total.saturating_add(buf.byte_len());
    }
}

/// Ensures `slot` holds a device buffer of at least `needed` elements,
/// updating `vram_bytes` and returning `true` when allocated or replaced.
pub(super) fn ensure_dev_buf(
    slot: &mut Option<DeviceBuffer>,
    vram_bytes: &mut usize,
    needed: usize,
    alloc: impl FnOnce(usize) -> Result<DeviceBuffer, CudaError>,
) -> Result<bool, DeviceError> {
    if slot.as_ref().is_none_or(|b| b.len() < needed) {
        let old_bytes = slot.as_ref().map_or(0, DeviceBuffer::byte_len);
        let buf = alloc(needed)?;
        *vram_bytes = vram_bytes
            .saturating_sub(old_bytes)
            .saturating_add(buf.byte_len());
        *slot = Some(buf);
        return Ok(true);
    }
    Ok(false)
}

/// Adds `res`'s backing buffers to `total`, deduplicating shared addresses.
pub(super) fn account_resident(res: &Resident, addrs: &mut HashSet<usize>, total: &mut usize) {
    account_buf(&res.buffers.primary, addrs, total);
    if let Some(scales) = &res.buffers.scales {
        account_buf(scales, addrs, total);
    }
    if let Some(sub) = &res.buffers.sub_scales {
        account_buf(sub, addrs, total);
    }
}

/// Adds every buffer backing `kv` to `total`, deduplicating shared addresses.
pub(super) fn collect_kv_vram(
    kv: &[DeviceKvStorage],
    addrs: &mut HashSet<usize>,
    total: &mut usize,
) {
    for storage in kv {
        match storage {
            DeviceKvStorage::F16 { k, v } => {
                account_buf(k, addrs, total);
                account_buf(v, addrs, total);
            }
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                ..
            }
            | DeviceKvStorage::Fp4 {
                k,
                k_scales,
                v,
                v_scales,
                ..
            } => {
                account_buf(k, addrs, total);
                account_buf(k_scales, addrs, total);
                account_buf(v, addrs, total);
                account_buf(v_scales, addrs, total);
            }
            DeviceKvStorage::Specache(_) => {}
        }
    }
}

/// Validates and gathers references to `target_layer_ids` hidden tap buffers.
pub(super) fn collect_hidden_tap_refs<'a>(
    label: &str,
    target_layer_ids: &[usize],
    hidden: usize,
    taps: &'a SidecarCapturedTaps<'_>,
    target_hidden: usize,
) -> Result<Vec<&'a DeviceBuffer>, DeviceError> {
    if target_hidden != hidden {
        return Err(shape(
            label,
            format!("target_hidden {target_hidden} does not match drafter hidden {hidden}"),
        ));
    }
    let need = taps
        .seq_len
        .checked_mul(target_hidden)
        .ok_or_else(|| shape(label, "tap element count overflows usize"))?;
    let mut out = Vec::with_capacity(target_layer_ids.len());
    for &layer_id in target_layer_ids {
        let buf = taps
            .hidden_taps
            .iter()
            .find(|(id, _)| *id == layer_id)
            .map(|(_, buf)| buf)
            .ok_or_else(|| {
                shape(
                    label,
                    format!("missing target hidden tap for layer {layer_id}"),
                )
            })?;
        if buf.dtype() != DType::F32 || buf.len() < need {
            return Err(shape(
                label,
                format!(
                    "layer {layer_id} tap has {:?} len {}, need F32 len >= {need}",
                    buf.dtype(),
                    buf.len()
                ),
            ));
        }
        out.push(buf);
    }
    Ok(out)
}

/// Loads one token embedding row into `out_row`, applying `ctx.embedding_norm`,
/// `emb_scale`, and `ctx.mu_p_scale` identically to the target model.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_target_token_row(
    ctx: &SidecarTargetCtx<'_>,
    embed_tokens: Option<&Weight>,
    token: u32,
    emb_scale: f32,
    hidden: usize,
    tmp_row: &mut DeviceBuffer,
    out_row: &mut DeviceBuffer,
    host_row: &mut Vec<f32>,
) -> Result<(), DeviceError> {
    let scale = emb_scale * ctx.mu_p_scale;
    if embed_tokens.is_none()
        && let Some(enorm) = ctx.embedding_norm
    {
        if let Some(table) = ctx.resident_embedding {
            gather_embedding_row(ctx.cuda, table, token as usize, tmp_row, 1.0, 1.0)?;
        } else {
            host_embedding_row(ctx.embedding, token, host_row)?;
            tmp_row.upload_f32_at(ctx.cuda, 0, host_row)?;
        }
        rmsnorm_rows(
            ctx.cuda,
            out_row,
            tmp_row,
            enorm,
            ctx.rms_epsilon,
            hidden,
            1,
        )?;
        if scale != 1.0 {
            scale_f32_in_place_n(ctx.cuda, out_row, scale, hidden)?;
        }
        return Ok(());
    }
    if embed_tokens.is_none()
        && let Some(table) = ctx.resident_embedding
    {
        gather_embedding_row(
            ctx.cuda,
            table,
            token as usize,
            out_row,
            emb_scale,
            ctx.mu_p_scale,
        )?;
        return Ok(());
    }
    let table = embed_tokens.unwrap_or(ctx.embedding);
    host_embedding_row(table, token, host_row)?;
    if scale != 1.0 {
        for v in host_row.iter_mut() {
            *v *= scale;
        }
    }
    out_row.upload_f32_at(ctx.cuda, 0, host_row)?;
    Ok(())
}

/// Writes `chunk_len` normalised K and raw V rows into an F16 or Q8 KV cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn store_kv_rows(
    cuda: &Cuda,
    label: &str,
    storage: &mut DeviceKvStorage,
    k_norm: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    chunk_len: usize,
    kv_dim: usize,
    cache_len: usize,
) -> Result<(), DeviceError> {
    match storage {
        DeviceKvStorage::F16 { k, v: cv } => {
            store_kv_f16_rows(
                cuda, k, cv, k_norm, v, start_pos, 0, chunk_len, kv_dim, cache_len,
            )?;
        }
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v: cv,
            v_scales,
            blocks_per_row,
        } => {
            store_kv_q8_rows(
                cuda,
                k,
                k_scales,
                cv,
                v_scales,
                k_norm,
                v,
                start_pos,
                0,
                chunk_len,
                kv_dim,
                *blocks_per_row,
                cache_len,
            )?;
        }
        DeviceKvStorage::Fp4 { .. } | DeviceKvStorage::Specache(_) => {
            return Err(unsupported(format!("{label} draft KV supports F16 and Q8")));
        }
    }
    Ok(())
}

/// Where DFlash 2's large `[vocab, selector_rank]` selector codebooks live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftCodebookPlacement {
    /// Keep codebooks on host RAM unless free VRAM comfortably covers them.
    #[default]
    Auto,
    /// Pin codebooks to host RAM and copy only `1 + top_k` rows per slot.
    Host,
    /// Keep codebooks resident on GPU in their stored format.
    Device,
}

/// Declares which target layers and state views a sidecar drafter requires
/// during target prefill, single-token decode, and verify blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SidecarTapSpec {
    /// Sorted unique target layer indices whose post-layer residual hidden
    /// state `[seq_len, target_hidden]` must be captured.
    pub(super) hidden_layers: Vec<usize>,
    /// Sorted unique target layer indices whose normalized mixer input
    /// `[seq_len, target_hidden]` must be captured at layer entry
    /// (DSpine2 `aux_prev`: `target_layer_ids + 1`).
    pub(super) aux_prev_layers: Vec<usize>,
    /// Target QSA layer indices whose selected sparse indices and prefix KV are read.
    pub(super) qsa_layers: Vec<usize>,
    /// Unique sorted target GDN layer indices whose pre-mixer input history
    /// (`c_{-3:-1}`) and recurrent state `S` are read.
    pub(super) gdn_layers: Vec<usize>,
    /// Whether final target hidden states `[seq_len, target_hidden]` are needed.
    pub(super) needs_final_hidden: bool,
}

/// Read-only view of one target Gated DeltaNet layer's state.
#[allow(dead_code)]
pub(super) struct TargetGdnView<'a> {
    pub(super) layer: usize,
    /// Recurrent state `[v_heads, k_head_dim, v_head_dim]` F32 at `start_pos`.
    pub(super) rec_state: &'a DeviceBuffer,
    /// Last 3 same-sequence mixer inputs `[3, hidden]` F32 ending before `start_pos`.
    pub(super) boundary_x: &'a DeviceBuffer,
    /// Validity flags for the 3 boundary rows `[oldest, mid, newest]`.
    pub(super) boundary_valid: [bool; 3],
}

/// Target model weights and runtime helpers exposed to a sidecar drafter.
#[allow(dead_code)]
pub(super) struct SidecarTargetCtx<'a> {
    pub(super) cuda: &'a Cuda,
    pub(super) blas: &'a Blas,
    pub(super) mma_terms: MmaTerms,
    pub(super) int8_decode: Int8Decode,
    pub(super) embedding: &'a Weight,
    pub(super) resident_embedding: Option<&'a Resident>,
    pub(super) embedding_norm: Option<&'a DeviceBuffer>,
    pub(super) output: &'a Resident,
    pub(super) lm_head_screen: Option<&'a LmHeadScreen>,
    pub(super) target_hidden: usize,
    pub(super) embedding_multiplier: f32,
    pub(super) mu_p_scale: f32,
    pub(super) lm_head_multiplier: f32,
    pub(super) final_logit_softcap: f32,
    pub(super) rms_epsilon: f32,
    pub(super) unpadded_vocab_size: usize,
    pub(super) kv_cache: &'a [Option<DeviceKv>],
    /// Live target GDN recurrent states `(layer_idx, rec_state)` read-only at `target_pos`.
    pub(super) gdn_states: &'a [(usize, &'a DeviceBuffer)],
    /// Live committed GDN boundary inputs `(layer_idx, [3, target_hidden] F32, valid)` at `target_pos`.
    pub(super) gdn_boundaries: &'a [(usize, &'a DeviceBuffer, [bool; 3])],
    pub(super) target_pos: usize,
}

/// Taps recorded during a target prefill, decode, or verify forward.
#[allow(dead_code)]
pub(super) struct SidecarCapturedTaps<'a> {
    /// Target sequence position of row `0` in this batch.
    pub(super) start_pos: usize,
    /// Number of rows processed in this batch (`>= 1`).
    pub(super) seq_len: usize,
    /// `(layer_idx, buf)` where `buf` holds `[seq_len * target_hidden]` F32.
    pub(super) hidden_taps: &'a [(usize, DeviceBuffer)],
    /// `(layer_idx, buf)` where `buf` holds `[seq_len * target_hidden]` F32.
    pub(super) aux_prev_taps: &'a [(usize, DeviceBuffer)],
    /// Target final pre-head hidden states `[seq_len * target_hidden]` F32.
    pub(super) final_hidden: Option<&'a DeviceBuffer>,
    /// Target GDN state views for `SidecarTapSpec::gdn_layers`.
    pub(super) gdn_views: &'a [TargetGdnView<'a>],
    /// `(layer_idx, indices_i32, row_lens, row_stride)` for target QSA layers when sparse selection ran.
    pub(super) qsa_indices: &'a [(usize, DeviceBuffer, Vec<usize>, usize)],
}

pub(super) type SampleCandidateFn<'a> = dyn FnMut(&[(usize, f32)]) -> i32 + 'a;

/// Snapshot of mutable sidecar drafter state stored inside [`DeviceCheckpoint`].
pub(super) enum SidecarCheckpoint {
    /// DFlash 2 ring KV caches and committed/valid window bounds.
    DFlash2 {
        pos: usize,
        max_written_pos: usize,
        valid_start: usize,
        kv: Vec<DeviceKvSnapshot>,
    },
}

/// Contract implemented by DFlash 2, DSpine2, and DSpark sidecar drafters on CUDA.
#[allow(dead_code)]
pub(super) trait DeviceSidecarDrafter {
    /// Human-readable kind tag (`"dflash2"` / `"dspine2"` / `"dspark"`).
    fn kind_name(&self) -> &'static str;

    /// Block size of the drafter (`8`).
    fn block_size(&self) -> usize;

    /// Maximum draft tokens proposed per round (`block_size - 1`, i.e., `7`).
    fn max_draft_tokens(&self) -> usize;

    /// Current committed position tracked by the drafter.
    fn position(&self) -> usize;

    /// Resident VRAM footprint in bytes (weights + KV/scratch).
    fn vram_bytes(&self) -> usize;

    /// Declares which target layers and states must be captured.
    fn tap_spec(&self) -> &SidecarTapSpec;

    /// Ingests taps from a target prefill or single-token forward (`start_pos .. start_pos + seq_len`).
    fn on_target_commit(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError>;

    /// Records verify-block taps from `start_pos .. start_pos + seq_len` before accept count is known.
    fn on_verify_taps(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError>;

    /// Commits `accepted_count` rows (`1..=verify_len`) from the last verify block,
    /// discarding rejected rows.
    fn on_commit_block(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        accepted_count: usize,
    ) -> Result<(), DeviceError>;

    /// Proposes up to `n` draft tokens greedily after `anchor` on device.
    fn draft_greedy(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        scratch: &mut Scratch,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<i32>, DeviceError>;

    /// Proposes up to `n` draft tokens stochastically, invoking `sample_candidates(&[(tok, logit)])`
    /// to record filtered draft distributions inside the caller's oracle.
    fn draft_stochastic(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        scratch: &mut Scratch,
        anchor: u32,
        n: usize,
        sample_candidates: &mut SampleCandidateFn<'_>,
    ) -> Result<Vec<i32>, DeviceError>;

    /// Rewinds drafter state to committed sequence position `pos`.
    fn truncate(&mut self, cuda: &Cuda, pos: usize) -> Result<(), DeviceError>;

    /// Clears all mutable drafter state back to position `0`.
    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError>;

    /// True when this sidecar owns a ring KV cache that benefits from
    /// turn-boundary checkpoints for exact post-wrap restoration.
    fn has_ring_kv(&self) -> bool {
        false
    }

    /// True when this sidecar's ring KV cache has wrapped past its capacity.
    fn has_wrapped_kv(&self) -> bool {
        false
    }

    /// Captures an asynchronous snapshot of mutable drafter KV/position state.
    /// Stateless drafters return `Ok(None)`.
    fn checkpoint_async(&self, _cuda: &Cuda) -> Result<Option<SidecarCheckpoint>, DeviceError> {
        Ok(None)
    }

    /// Restores a previously captured [`SidecarCheckpoint`] asynchronously.
    /// The caller synchronizes the stream after issuing all checkpoint uploads.
    fn restore_checkpoint_async(
        &mut self,
        _cuda: &Cuda,
        _ckpt: &SidecarCheckpoint,
    ) -> Result<(), DeviceError> {
        Ok(())
    }

    /// Sets the sampling-time confidence override (`0.0` disables scoring).
    fn set_confidence(&mut self, confidence: f64) -> Result<(), DeviceError> {
        if confidence > 0.0 {
            return Err(unsupported(
                "draft confidence override is only supported for DSpark and DFlash 2",
            ));
        }
        Ok(())
    }

    /// Active sampling-time confidence override reported via [`Speculator::confidence`].
    fn confidence(&self) -> f64 {
        0.0
    }

    /// Per-slot confidence probabilities produced by the most recent draft call
    /// (empty when confidence scoring was skipped or the drafter has no head).
    fn last_draft_confidences(&self) -> &[f32] {
        &[]
    }

    /// Updates adaptive draft state after verification accepted `accepted_drafts` tokens.
    fn on_round_accepted(&mut self, _accepted_drafts: usize) {}

    /// Notifies the drafter when the caller explicitly pins or clears `--draft-tokens`.
    fn on_explicit_draft_tokens(&mut self, _explicit: bool) {}

    /// Graph replay counters for drafters that capture CUDA graphs.
    #[cfg(test)]
    fn draft_graph_stats(&self) -> Option<&super::graphs::GraphStats> {
        None
    }
}
