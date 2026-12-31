//! On-device Qwen4 next-token prediction (`mtp.*`) speculative drafter.
//!
//! Runs the checkpoint's single full-attention QSA + MoE prediction block
//! sharing the target's token tables (`embeddings` and `output`) and decode
//! [`Scratch`]. On constrained VRAM, the block's routed experts stay on the
//! host via [`HostRoutedFfn`] while its dense attention, HC mixers, QSA
//! indexer, and fusion projections remain resident on the GPU.
//!
//! Maintains the same pairing invariant as `engine::nextn_mtp`:
//! `target.pos == P`, `nextn.pos == P - 1`, and `h_prev == h_{P - 1}` (the
//! trunk's pre-head-mixer residual streams `[streams * hidden]`).
//!
//! ```text
//! e_norm = rms_norm(scale(embed(token)), mtp.embedding_norm, eps)
//! h_norm = rms_norm(h_prev, mtp.hidden_norm, eps)  // one RMS over all streams * hidden
//! res_hc[s] = fc_embedding(e_norm) + fc_hidden(h_norm[s])
//! res_hc' = mtp.layer(res_hc, pos)
//! logits  = lm_head(head_mixer(res_hc'))
//! ```

use std::collections::HashMap;
use std::rc::Rc;

use mantle_engine::runtime::{HeadInput, Instance, Layer, NextnMtpWeights, Residual, Weight};

use super::looped::copy_d2d;
use super::streams::{
    DeviceStreamMixer, mix_read, run_stream_layer_pre_ffn, run_stream_layer_range, upload_mixer,
    validate_mixer,
};
use super::{
    Blas, Cuda, DeviceBuffer, DeviceError, DeviceKv, DeviceKvType, DeviceLayer, HeadOutput,
    Int8Decode, LmHeadScreen, Resident, Scratch, WeightCache, allocate_kv, branch_scale,
    check_weight_shape, gather_embedding_row, host_embedding_row, layer_aux_byte_len,
    layer_head_count, lm_head_quantised_width_for_screen, matvec_selected, require_device_weight,
    run_lm_head, shape, unsupported, upload_layer_inner, upload_values, upload_weight,
};
use crate::argmax_into_n;
use crate::{add_vectors_n, rmsnorm, scale_f32_in_place};

pub(super) type NextnDraftSampler<'a> = &'a mut dyn FnMut(&mut [f32]) -> i32;

/// Source of the `[streams * hidden]` pre-head-mixer hidden state fed into
/// [`DeviceNextnMtp::step_internal`].
pub(super) enum HiddenSource<'a> {
    SelfPrev,
    SelfMtp,
    Buf(&'a DeviceBuffer, usize),
}

/// Host snapshot of mutable `nextn_mtp` state for turn-boundary checkpoints.
pub(super) struct NextnMtpCheckpoint {
    pub(super) pos: usize,
    pub(super) has_last_h: bool,
    pub(super) h_prev: Vec<u8>,
    pub(super) qsa_tail: Option<Vec<u8>>,
}

/// Default hot-expert pool cap for a quantized `nextn_mtp` MoE layer.
const NEXTN_MTP_DEFAULT_POOL_CAP: usize = 16;

/// Planned GPU MoE residency for `nextn_mtp`: either all experts pinned on
/// device, or a hot-expert pool grown to fit remaining free VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NextnMoePlan {
    pub(super) on_device: bool,
    pub(super) pool_cap: Option<usize>,
}

/// Placement for `nextn_mtp`'s optional MoE block:
/// `(moe_on_device, router_on_device, shared_on_device, pool_cap)`.
pub(super) fn nextn_mtp_moe_placement_for(
    instance: &Instance,
    plan: NextnMoePlan,
) -> (bool, bool, bool, usize) {
    let Some(nextn) = instance.nextn_mtp.as_deref() else {
        return (false, false, false, 0);
    };
    let Some(moe) = nextn.layer.moe.as_ref() else {
        return (false, false, false, 0);
    };
    let hidden = instance.config.embedding_length;
    if plan.on_device && super::placement::supports_device_moe(moe, hidden) {
        return (true, false, false, 0);
    }
    let shared = super::placement::supports_device_shared_ffn(moe, hidden);
    let pool_cap = if moe.experts.len() >= 2
        && super::host_routed::supports_expert_pool(moe, hidden, shared)
    {
        let target = plan.pool_cap.unwrap_or(NEXTN_MTP_DEFAULT_POOL_CAP);
        moe.experts.len().min(target)
    } else {
        0
    };
    let router = pool_cap == 0 && super::routed::supports_device_host_router(moe, hidden);
    (false, router, shared, pool_cap)
}

/// Default host-routed placement for `nextn_mtp`'s optional MoE block:
/// `(router_on_device, shared_on_device, pool_cap)`.
pub(super) fn nextn_mtp_moe_placement(instance: &Instance) -> (bool, bool, usize) {
    let (_, router, shared, pool_cap) =
        nextn_mtp_moe_placement_for(instance, NextnMoePlan::default());
    (router, shared, pool_cap)
}

/// Plans `nextn_mtp`'s MoE placement within `free_after_plan`, keeping
/// `screen_reserve + FIT_HEADROOM` free so the LM head screen, verify scratch,
/// and CUDA graph executables stay resident. Pins all experts on-device when
/// the trunk is all on-device and they fit; otherwise grows the MTP hot-expert
/// pool beyond the default 16-expert cap to fill the remaining headroom.
pub(super) fn nextn_mtp_plan_moe(
    instance: &Instance,
    all_trunk_moe_on_device: bool,
    free_after_plan: usize,
    screen_reserve: usize,
) -> Result<NextnMoePlan, DeviceError> {
    let Some(nextn) = instance.nextn_mtp.as_deref() else {
        return Ok(NextnMoePlan::default());
    };
    let Some(moe) = nextn.layer.moe.as_ref() else {
        return Ok(NextnMoePlan::default());
    };
    let hidden = instance.config.embedding_length;
    let avail = free_after_plan.saturating_sub(screen_reserve.saturating_add(super::FIT_HEADROOM));
    if avail == 0 {
        return Ok(NextnMoePlan::default());
    }
    let (_, router, shared, base_pool_cap) =
        nextn_mtp_moe_placement_for(instance, NextnMoePlan::default());
    let shared_fp = if shared {
        super::placement::planned_host_shared_footprint(
            moe.shared.as_ref().expect("shared"),
            hidden,
        )?
    } else {
        0
    };
    let current_fp = if base_pool_cap > 0 {
        super::placement::host_expert_pool_footprint(moe, hidden, shared, base_pool_cap)?
            .saturating_add(shared_fp)
    } else {
        let r_fp = if router {
            super::routed::DeviceHostRouter::planned_footprint(moe, hidden)
        } else {
            0
        };
        r_fp.saturating_add(shared_fp)
    };
    if all_trunk_moe_on_device && super::placement::supports_device_moe(moe, hidden) {
        let full_fp = super::placement::planned_device_moe_footprint(moe, hidden)?;
        if full_fp.saturating_sub(current_fp) <= avail {
            return Ok(NextnMoePlan {
                on_device: true,
                pool_cap: None,
            });
        }
    }
    if base_pool_cap > 0 && base_pool_cap < moe.experts.len() {
        let base_pool_fp =
            super::placement::host_expert_pool_footprint(moe, hidden, shared, base_pool_cap)?;
        let mut lo = base_pool_cap;
        let mut hi = moe.experts.len();
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let mid_fp = super::placement::host_expert_pool_footprint(moe, hidden, shared, mid)?;
            if mid_fp.saturating_sub(base_pool_fp) <= avail {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo > base_pool_cap {
            return Ok(NextnMoePlan {
                on_device: false,
                pool_cap: Some(lo),
            });
        }
    }
    Ok(NextnMoePlan::default())
}

/// Scratch bytes allocated by [`NextnMtpStatic::build`].
pub(super) fn planned_nextn_scratch_bytes(hidden: usize, streams: usize) -> usize {
    let width = streams.saturating_mul(hidden);
    // e_raw, e_norm, e_proj, h_proj (4 * hidden)
    // + h_norm, h_prev, h_mtp, res_hc (4 * width)
    (4usize
        .saturating_mul(hidden)
        .saturating_add(4usize.saturating_mul(width)))
    .saturating_mul(4)
}

/// Checks shapes and device-supported dtypes before anything is uploaded.
pub(super) fn validate_nextn_mtp_weights(
    instance: &Instance,
    mtp: &NextnMtpWeights,
) -> Result<(), DeviceError> {
    let hidden = instance.config.embedding_length;
    let HeadInput::Streams(trunk_head) = &instance.head_input else {
        return Err(unsupported(
            "nextn_mtp requires a hyper-connection stream target model",
        ));
    };
    let streams = mtp.head_mixer.streams;
    if hidden == 0 || streams < 2 || streams != trunk_head.streams {
        return Err(unsupported(format!(
            "nextn_mtp: stream geometry ({streams}x{hidden}) disagrees with target ({}x{hidden})",
            trunk_head.streams
        )));
    }
    let width = streams * hidden;
    if mtp.embedding_norm.len() != hidden || mtp.hidden_norm.len() != width {
        return Err(shape(
            "nextn_mtp",
            "embedding_norm/hidden_norm width disagrees with hidden/stream dims",
        ));
    }
    check_weight_shape(&mtp.embedding_proj, hidden, hidden, "mtp.fc_embedding")?;
    check_weight_shape(&mtp.hidden_proj, hidden, hidden, "mtp.fc_hidden")?;
    require_device_weight(&mtp.embedding_proj, "mtp.fc_embedding")?;
    require_device_weight(&mtp.hidden_proj, "mtp.fc_hidden")?;
    validate_mixer(&mtp.head_mixer, streams, hidden, false, "nextn_mtp head")?;

    let layer = &mtp.layer;
    if layer.is_recurrent || layer.shared_kv_source.is_some() {
        return Err(unsupported(
            "nextn_mtp: prediction block must own a non-recurrent KV cache",
        ));
    }
    if layer.ngram_embed.is_some()
        || layer.post_attn_norm.is_some()
        || layer.post_ffn_norm.is_some()
        || layer.per_layer_input.is_some()
        || layer.round_activations_bf16
        || (layer.layer_scale != 0.0 && layer.layer_scale != 1.0)
    {
        return Err(unsupported(
            "nextn_mtp: unsupported auxiliary blocks inside prediction layer",
        ));
    }
    let Residual::Streams { attn, ffn } = &layer.residual else {
        return Err(unsupported(
            "nextn_mtp: prediction layer must use hyper-connection streams",
        ));
    };
    validate_mixer(attn, streams, hidden, true, "nextn_mtp attn mixer")?;
    validate_mixer(ffn, streams, hidden, true, "nextn_mtp ffn mixer")?;

    if layer.head_dim == 0 || layer.head_kv == 0 {
        return Err(shape(
            "nextn_mtp",
            "prediction layer attention dimensions must be positive",
        ));
    }
    let heads = layer_head_count(instance, layer);
    let q_dim = heads * layer.head_dim;
    let kv_stride = layer.kv_stride();
    let wq = layer
        .wq
        .as_ref()
        .ok_or_else(|| shape("nextn_mtp", "prediction layer missing q_proj"))?;
    let wk = layer
        .wk
        .as_ref()
        .ok_or_else(|| shape("nextn_mtp", "prediction layer missing k_proj"))?;
    let wv = layer
        .wv
        .as_ref()
        .ok_or_else(|| shape("nextn_mtp", "prediction layer missing v_proj"))?;
    let wo = layer
        .wo
        .as_ref()
        .ok_or_else(|| shape("nextn_mtp", "prediction layer missing o_proj"))?;
    let want_q_rows = if layer.fused_q_gate { 2 * q_dim } else { q_dim };
    check_weight_shape(wq, hidden, want_q_rows, "mtp.wq")?;
    check_weight_shape(wk, hidden, kv_stride, "mtp.wk")?;
    check_weight_shape(wv, hidden, kv_stride, "mtp.wv")?;
    check_weight_shape(wo, q_dim, hidden, "mtp.wo")?;
    require_device_weight(wq, "mtp.wq")?;
    require_device_weight(wk, "mtp.wk")?;
    require_device_weight(wv, "mtp.wv")?;
    require_device_weight(wo, "mtp.wo")?;
    if let Some(gate) = &layer.attn_gate {
        require_device_weight(gate, "mtp.attn_gate")?;
    }
    if let Some(qsa) = &layer.qsa_indexer {
        check_weight_shape(
            &qsa.qk_proj,
            hidden,
            (qsa.heads + 1) * qsa.head_dim,
            "mtp.qsa.qk_proj",
        )?;
        require_device_weight(&qsa.qk_proj, "mtp.qsa.qk_proj")?;
        if qsa.q_norm.len() != qsa.head_dim || qsa.k_norm.len() != qsa.head_dim {
            return Err(shape("nextn_mtp", "QSA norm width disagrees with head_dim"));
        }
    }
    if layer.moe.is_none() {
        let up = layer
            .ffn_up
            .as_ref()
            .ok_or_else(|| shape("nextn_mtp", "dense prediction layer missing ffn_up"))?;
        let gate = layer
            .ffn_gate
            .as_ref()
            .ok_or_else(|| shape("nextn_mtp", "dense prediction layer missing ffn_gate"))?;
        let down = layer
            .ffn_down
            .as_ref()
            .ok_or_else(|| shape("nextn_mtp", "dense prediction layer missing ffn_down"))?;
        require_device_weight(up, "mtp.ffn_up")?;
        require_device_weight(gate, "mtp.ffn_gate")?;
        require_device_weight(down, "mtp.ffn_down")?;
    }
    let (inv_freq, _) = layer.rope(instance);
    if !layer.no_rope && !inv_freq.is_empty() && inv_freq.len() * 2 > layer.head_dim {
        return Err(shape(
            "nextn_mtp",
            "RoPE table does not fit prediction layer head_dim",
        ));
    }
    Ok(())
}

/// Context-independent weights and scratch uploaded before sizing the KV cache.
pub(super) struct NextnMtpStatic {
    draft_tokens: usize,
    streams: usize,
    hidden: usize,
    width: usize,
    embedding_norm: DeviceBuffer,
    hidden_norm: DeviceBuffer,
    embedding_proj: Resident,
    hidden_proj: Resident,
    head_mixer: Box<DeviceStreamMixer>,
    layer: DeviceLayer,
    e_raw: DeviceBuffer,
    e_norm: DeviceBuffer,
    e_proj: DeviceBuffer,
    h_norm: DeviceBuffer,
    h_proj: DeviceBuffer,
    h_prev: DeviceBuffer,
    h_mtp: DeviceBuffer,
    res_hc: DeviceBuffer,
}

impl NextnMtpStatic {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        cuda: &Cuda,
        instance: &Instance,
        mtp: &NextnMtpWeights,
        draft_tokens: usize,
        nextn_moe: NextnMoePlan,
        cache: &mut WeightCache,
        v_ones_cache: &mut HashMap<usize, Rc<DeviceBuffer>>,
    ) -> Result<Self, DeviceError> {
        let hidden = instance.config.embedding_length;
        let streams = mtp.head_mixer.streams;
        let width = streams * hidden;
        let (inv_freq, rope_scale) = mtp.layer.rope(instance);
        let layer_heads = layer_head_count(instance, &mtp.layer);
        let (moe_on_device, router_on_device, shared_on_device, pool_cap) =
            nextn_mtp_moe_placement_for(instance, nextn_moe);
        let layer = upload_layer_inner(
            cuda,
            0,
            &mtp.layer,
            hidden,
            true,
            0,
            mtp.layer.head_kv,
            layer_heads,
            inv_freq,
            rope_scale,
            false,
            moe_on_device,
            router_on_device,
            shared_on_device,
            pool_cap,
            true,
            cache,
            v_ones_cache,
        )?;
        Ok(Self {
            draft_tokens,
            streams,
            hidden,
            width,
            embedding_norm: upload_values(cuda, &mtp.embedding_norm)?,
            hidden_norm: upload_values(cuda, &mtp.hidden_norm)?,
            embedding_proj: upload_weight(cuda, &mtp.embedding_proj, cache)?,
            hidden_proj: upload_weight(cuda, &mtp.hidden_proj, cache)?,
            head_mixer: Box::new(upload_mixer(cuda, &mtp.head_mixer, cache)?),
            layer,
            e_raw: cuda.alloc_f32(hidden)?,
            e_norm: cuda.alloc_f32(hidden)?,
            e_proj: cuda.alloc_f32(hidden)?,
            h_norm: cuda.alloc_f32(width)?,
            h_proj: cuda.alloc_f32(hidden)?,
            h_prev: cuda.alloc_f32(width)?,
            h_mtp: cuda.alloc_f32(width)?,
            res_hc: cuda.alloc_f32(width)?,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.embedding_norm.byte_len()
            + self.hidden_norm.byte_len()
            + self.head_mixer.aux_byte_len()
            + layer_aux_byte_len(&self.layer)
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        self.e_raw.byte_len()
            + self.e_norm.byte_len()
            + self.e_proj.byte_len()
            + self.h_norm.byte_len()
            + self.h_proj.byte_len()
            + self.h_prev.byte_len()
            + self.h_mtp.byte_len()
            + self.res_hc.byte_len()
    }

    pub(super) fn with_kv(
        self,
        cuda: &Cuda,
        layer_spec: &Layer,
        context: usize,
        kv_type: DeviceKvType,
    ) -> Result<DeviceNextnMtp, DeviceError> {
        // The prediction layer bypasses `validate_supported_with`, which
        // checks Q8 KV geometry for trunk layers. The mixed-cache kernels
        // index Q8 scale strips by `head_dim / 32` per head and
        // `kv_stride / 32` per row, so reject unaligned geometry before
        // allocating anything.
        if kv_type == DeviceKvType::Q8 {
            let head_dim = layer_spec.head_dim;
            let kv_stride = layer_spec.kv_stride();
            if !head_dim.is_multiple_of(32) || !kv_stride.is_multiple_of(32) {
                return Err(unsupported(format!(
                    "nextn_mtp Q8 KV cache requires head_dim ({head_dim}) and kv_stride ({kv_stride}) to be multiples of 32"
                )));
            }
        }
        let kv = vec![allocate_kv(cuda, layer_spec, context, kv_type, false, 0)?];
        Ok(DeviceNextnMtp {
            draft_tokens: self.draft_tokens,
            streams: self.streams,
            hidden: self.hidden,
            width: self.width,
            embedding_norm: self.embedding_norm,
            hidden_norm: self.hidden_norm,
            embedding_proj: self.embedding_proj,
            hidden_proj: self.hidden_proj,
            head_mixer: self.head_mixer,
            layer: self.layer,
            kv,
            e_raw: self.e_raw,
            e_norm: self.e_norm,
            e_proj: self.e_proj,
            h_norm: self.h_norm,
            h_proj: self.h_proj,
            h_prev: self.h_prev,
            h_mtp: self.h_mtp,
            res_hc: self.res_hc,
            host_e_row: vec![0.0; self.hidden],
            verify_h_buf: None,
            saved_qsa_tail_dev: None,
            pos: 0,
            has_last_h: false,
            enabled: true,
        })
    }
}

/// Active device-side Qwen4 `nextn_mtp` speculative drafter.
pub(super) struct DeviceNextnMtp {
    draft_tokens: usize,
    pub(super) streams: usize,
    pub(super) hidden: usize,
    pub(super) width: usize,
    pub(super) embedding_norm: DeviceBuffer,
    pub(super) hidden_norm: DeviceBuffer,
    pub(super) embedding_proj: Resident,
    pub(super) hidden_proj: Resident,
    head_mixer: Box<DeviceStreamMixer>,
    pub(super) layer: DeviceLayer,
    pub(super) kv: Vec<Option<DeviceKv>>,
    e_raw: DeviceBuffer,
    e_norm: DeviceBuffer,
    e_proj: DeviceBuffer,
    h_norm: DeviceBuffer,
    h_proj: DeviceBuffer,
    pub(super) h_prev: DeviceBuffer,
    h_mtp: DeviceBuffer,
    res_hc: DeviceBuffer,
    host_e_row: Vec<f32>,
    verify_h_buf: Option<DeviceBuffer>,
    saved_qsa_tail_dev: Option<DeviceBuffer>,
    pub(super) pos: usize,
    has_last_h: bool,
    enabled: bool,
}

impl DeviceNextnMtp {
    pub(super) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub(super) fn draft_tokens(&self) -> usize {
        self.draft_tokens
    }

    pub(super) fn stream_width(&self) -> usize {
        self.width
    }

    pub(super) fn position(&self) -> usize {
        self.pos
    }

    pub(super) fn has_last_h(&self) -> bool {
        self.has_last_h
    }

    pub(super) fn kv_byte_len(&self) -> usize {
        self.kv.iter().flatten().map(DeviceKv::byte_len).sum()
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.pos = 0;
        self.has_last_h = false;
        if let Some(cache) = self.kv.first_mut().and_then(Option::as_mut)
            && let Some(tail) = &mut cache.qsa_tail
        {
            scale_f32_in_place(cuda, tail, 0.0)?;
        }
        Ok(())
    }

    pub(super) fn checkpoint_async(&self, cuda: &Cuda) -> Result<NextnMtpCheckpoint, DeviceError> {
        let h_prev = self.h_prev.snapshot_bytes_async(cuda)?;
        let qsa_tail = self
            .kv
            .first()
            .and_then(Option::as_ref)
            .and_then(|c| c.qsa_tail.as_ref())
            .map(|t| t.snapshot_bytes_async(cuda))
            .transpose()?;
        Ok(NextnMtpCheckpoint {
            pos: self.pos,
            has_last_h: self.has_last_h,
            h_prev,
            qsa_tail,
        })
    }

    pub(super) fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        ckpt: &NextnMtpCheckpoint,
    ) -> Result<(), DeviceError> {
        self.h_prev.upload_bytes_at(cuda, 0, &ckpt.h_prev)?;
        if let (Some(bytes), Some(cache)) =
            (&ckpt.qsa_tail, self.kv.first_mut().and_then(Option::as_mut))
            && let Some(tail) = &mut cache.qsa_tail
        {
            tail.upload_bytes_at(cuda, 0, bytes)?;
        }
        self.pos = ckpt.pos;
        self.has_last_h = ckpt.has_last_h;
        Ok(())
    }

    pub(super) fn save_h_prev(
        &mut self,
        cuda: &Cuda,
        src: &DeviceBuffer,
        offset_elems: usize,
    ) -> Result<(), DeviceError> {
        copy_d2d(cuda, &self.h_prev, 0, src, offset_elems, self.width)?;
        self.has_last_h = true;
        Ok(())
    }

    pub(super) fn save_h_prev_from_verify_row(
        &mut self,
        cuda: &Cuda,
        row: usize,
    ) -> Result<(), DeviceError> {
        let buf = self
            .verify_h_buf
            .as_ref()
            .ok_or_else(|| shape("nextn_mtp", "missing verify hidden buffer"))?;
        copy_d2d(cuda, &self.h_prev, 0, buf, row * self.width, self.width)?;
        self.has_last_h = true;
        Ok(())
    }

    pub(super) fn ensure_verify_h_buf(
        &mut self,
        cuda: &Cuda,
        rows: usize,
    ) -> Result<&mut DeviceBuffer, DeviceError> {
        let need = rows * self.width;
        if self.verify_h_buf.as_ref().is_none_or(|b| b.len() < need) {
            let cap = need.max(4 * self.width);
            self.verify_h_buf = Some(cuda.alloc_f32(cap)?);
        }
        Ok(self.verify_h_buf.as_mut().expect("verify_h_buf allocated"))
    }

    /// Snapshots the QSA tail asynchronously on-device so multi-token draft
    /// truncation avoids host allocation, PCIe D2H/H2D copies, and stream sync.
    pub(super) fn save_qsa_tail_dev(&mut self, cuda: &Cuda) -> Result<bool, DeviceError> {
        let Some(tail) = self
            .kv
            .first()
            .and_then(Option::as_ref)
            .and_then(|c| c.qsa_tail.as_ref())
        else {
            return Ok(false);
        };
        let len = tail.len();
        let dtype = tail.dtype();
        if self
            .saved_qsa_tail_dev
            .as_ref()
            .is_none_or(|b| b.len() < len || b.dtype() != dtype)
        {
            self.saved_qsa_tail_dev = Some(cuda.alloc_typed(dtype, len)?);
        }
        let dst = self
            .saved_qsa_tail_dev
            .as_ref()
            .expect("saved_qsa_tail_dev allocated");
        copy_d2d(cuda, dst, 0, tail, 0, len)?;
        Ok(true)
    }

    pub(super) fn truncate(
        &mut self,
        cuda: &Cuda,
        pos: usize,
        restore_saved_qsa_tail: bool,
    ) -> Result<(), DeviceError> {
        self.pos = pos;
        if restore_saved_qsa_tail
            && let (Some(src), Some(cache)) = (
                self.saved_qsa_tail_dev.as_ref(),
                self.kv.first_mut().and_then(Option::as_mut),
            )
            && let Some(tail) = &mut cache.qsa_tail
        {
            copy_d2d(cuda, tail, 0, src, 0, tail.len())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_internal(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        scratch: &mut Scratch,
        h_src: HiddenSource<'_>,
        token: u32,
        embedding: &Weight,
        resident_embedding: Option<&Resident>,
        embedding_multiplier: f32,
        mu_p_scale: f32,
        rms_epsilon: f32,
        attn_logit_softcap: f32,
        int8_decode: Int8Decode,
        output: &Resident,
        lm_head_screen: Option<(&LmHeadScreen, bool)>,
        lm_head_multiplier: f32,
        final_logit_softcap: f32,
        save_h_mtp: bool,
        head_output: Option<HeadOutput>,
    ) -> Result<bool, DeviceError> {
        let hidden = self.hidden;
        let width = self.width;
        let emb_scale = branch_scale(embedding_multiplier);
        if let Some(table) = resident_embedding {
            gather_embedding_row(
                cuda,
                table,
                token as usize,
                &mut self.e_raw,
                emb_scale,
                mu_p_scale,
            )?;
        } else {
            host_embedding_row(embedding, token, &mut self.host_e_row)?;
            self.e_raw.upload_f32_at(cuda, 0, &self.host_e_row)?;
            if emb_scale != 1.0 {
                scale_f32_in_place(cuda, &mut self.e_raw, emb_scale)?;
            }
            if mu_p_scale != 1.0 {
                scale_f32_in_place(cuda, &mut self.e_raw, mu_p_scale)?;
            }
        }
        rmsnorm(
            cuda,
            &mut self.e_norm,
            &self.e_raw,
            &self.embedding_norm,
            rms_epsilon,
        )?;

        match h_src {
            HiddenSource::SelfPrev => {
                rmsnorm(
                    cuda,
                    &mut self.h_norm,
                    &self.h_prev,
                    &self.hidden_norm,
                    rms_epsilon,
                )?;
            }
            HiddenSource::SelfMtp => {
                rmsnorm(
                    cuda,
                    &mut self.h_norm,
                    &self.h_mtp,
                    &self.hidden_norm,
                    rms_epsilon,
                )?;
            }
            HiddenSource::Buf(buf, offset) => {
                let row = buf.view(offset, width)?;
                rmsnorm(cuda, &mut self.h_norm, &row, &self.hidden_norm, rms_epsilon)?;
            }
        }

        matvec_selected(
            cuda,
            blas,
            int8_decode,
            &self.embedding_proj,
            &mut self.e_proj,
            &self.e_norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        for s in 0..self.streams {
            let h_slice = self.h_norm.view(s * hidden, hidden)?;
            matvec_selected(
                cuda,
                blas,
                int8_decode,
                &self.hidden_proj,
                &mut self.h_proj,
                &h_slice,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
            let mut dst = self.res_hc.view(s * hidden, hidden)?;
            copy_d2d(cuda, &dst, 0, &self.e_proj, 0, hidden)?;
            add_vectors_n(cuda, &mut dst, &self.h_proj, hidden)?;
        }

        {
            let ss = scratch
                .streams
                .as_mut()
                .ok_or_else(|| shape("nextn_mtp", "missing stream scratch"))?;
            copy_d2d(cuda, &ss.state, 0, &self.res_hc, 0, width)?;
        }
        let pos = self.pos;
        if !save_h_mtp && head_output.is_none() {
            // The single MTP layer persists only its KV cache (written by
            // attention). When neither hidden state nor logits are read back,
            // skip the FFN mixer and MoE/dense FFN bit-for-bit.
            let mut pending_wb = false;
            let _ = run_stream_layer_pre_ffn(
                cuda,
                blas,
                &mut self.layer,
                0,
                &mut self.kv,
                None,
                scratch,
                pos,
                pos,
                hidden,
                self.streams,
                rms_epsilon,
                attn_logit_softcap,
                int8_decode,
                None,
                None,
                &mut pending_wb,
                false,
            )?;
        } else {
            run_stream_layer_range(
                cuda,
                blas,
                std::slice::from_mut(&mut self.layer),
                0,
                &mut self.kv,
                None,
                scratch,
                pos,
                pos,
                hidden,
                rms_epsilon,
                attn_logit_softcap,
                int8_decode,
                None,
                None,
                None,
                false,
                false,
            )?;
        }

        if save_h_mtp {
            let ss = scratch
                .streams
                .as_ref()
                .ok_or_else(|| shape("nextn_mtp", "missing stream scratch"))?;
            copy_d2d(cuda, &self.h_mtp, 0, &ss.state, 0, width)?;
        }
        let mut screened = false;
        if let Some(head) = head_output {
            let screen = match head {
                HeadOutput::FullLogits | HeadOutput::None => None,
                HeadOutput::Argmax => lm_head_screen,
                HeadOutput::ScreenedTopK => lm_head_screen,
            };
            let lm_ready = {
                let ss = scratch
                    .streams
                    .as_mut()
                    .ok_or_else(|| shape("nextn_mtp", "missing stream scratch"))?;
                mix_read(
                    cuda,
                    blas,
                    &self.head_mixer,
                    ss,
                    &mut scratch.norm,
                    hidden,
                    rms_epsilon,
                    int8_decode,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    lm_head_quantised_width_for_screen(output, int8_decode, screen),
                )?
            };
            screened = run_lm_head(
                cuda,
                blas,
                int8_decode,
                output,
                screen,
                scratch,
                lm_ready,
                lm_head_multiplier,
                final_logit_softcap,
            )?;
        }
        self.pos += 1;
        Ok(screened)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_from_verify_row(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        scratch: &mut Scratch,
        row: usize,
        token: u32,
        embedding: &Weight,
        resident_embedding: Option<&Resident>,
        embedding_multiplier: f32,
        mu_p_scale: f32,
        rms_epsilon: f32,
        attn_logit_softcap: f32,
        int8_decode: Int8Decode,
        output: &Resident,
        lm_head_multiplier: f32,
        final_logit_softcap: f32,
    ) -> Result<(), DeviceError> {
        // Temporarily take `verify_h_buf` out so we can pass `&mut self` alongside it.
        let buf = self
            .verify_h_buf
            .take()
            .ok_or_else(|| shape("nextn_mtp", "missing verify hidden buffer"))?;
        let res = self.step_internal(
            cuda,
            blas,
            scratch,
            HiddenSource::Buf(&buf, row * self.width),
            token,
            embedding,
            resident_embedding,
            embedding_multiplier,
            mu_p_scale,
            rms_epsilon,
            attn_logit_softcap,
            int8_decode,
            output,
            None,
            lm_head_multiplier,
            final_logit_softcap,
            false,
            None,
        );
        self.verify_h_buf = Some(buf);
        res.map(|_| ())
    }

    /// Drafts `n_draft` tokens starting from committed `(h_prev, anchor)` at
    /// `self.pos`. When `n_draft > 1`, returns the QSA tail saved right after
    /// draft step 0 so speculative steps `1..` can be discarded after verify.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_chain(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        scratch: &mut Scratch,
        anchor: u32,
        n_draft: usize,
        keep_vocab: usize,
        embedding: &Weight,
        resident_embedding: Option<&Resident>,
        embedding_multiplier: f32,
        mu_p_scale: f32,
        rms_epsilon: f32,
        attn_logit_softcap: f32,
        int8_decode: Int8Decode,
        output: &Resident,
        lm_head_screen: Option<&LmHeadScreen>,
        lm_head_multiplier: f32,
        final_logit_softcap: f32,
        mut sample_draft: Option<NextnDraftSampler<'_>>,
    ) -> Result<(Vec<i32>, bool), DeviceError> {
        let mut drafted = Vec::with_capacity(n_draft);
        let mut saved_qsa_tail = false;
        let mut prev_tok = anchor;
        let head = if sample_draft.is_some() {
            HeadOutput::FullLogits
        } else {
            HeadOutput::Argmax
        };
        let screen = if sample_draft.is_some() {
            None
        } else {
            lm_head_screen.map(|s| (s, false))
        };
        let mut argmax_host = [0i32; 1];

        for j in 0..n_draft {
            let h_src = if j == 0 {
                HiddenSource::SelfPrev
            } else {
                HiddenSource::SelfMtp
            };
            let save_h_mtp = j + 1 < n_draft;
            let screened = self.step_internal(
                cuda,
                blas,
                scratch,
                h_src,
                prev_tok,
                embedding,
                resident_embedding,
                embedding_multiplier,
                mu_p_scale,
                rms_epsilon,
                attn_logit_softcap,
                int8_decode,
                output,
                screen,
                lm_head_multiplier,
                final_logit_softcap,
                save_h_mtp,
                Some(head),
            )?;
            if j == 0 && n_draft > 1 {
                saved_qsa_tail = self.save_qsa_tail_dev(cuda)?;
            }
            let tok = if let Some(sampler) = sample_draft.as_deref_mut() {
                let row = &mut scratch.host_logits[..keep_vocab];
                scratch.logits.download_f32_prefix(cuda, row)?;
                sampler(row)
            } else {
                if !screened {
                    argmax_into_n(cuda, &scratch.logits, keep_vocab, &mut scratch.argmax_idx)?;
                }
                scratch
                    .argmax_idx
                    .download_i32_prefix(cuda, &mut argmax_host)?;
                argmax_host[0]
            };
            prev_tok = u32::try_from(tok)
                .map_err(|_| shape("nextn_mtp", format!("drafted negative token {tok}")))?;
            drafted.push(tok);
        }
        Ok((drafted, saved_qsa_tail))
    }
}
