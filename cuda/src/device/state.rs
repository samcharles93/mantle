//! Checkpoints, rewind and reset of the per-position device state.

use super::*;
use crate::{excise_kv_f16, excise_kv_q8};

pub(super) const MAX_DEVICE_CHECKPOINTS: usize = 2;

pub(super) struct DeviceCheckpoint {
    pub(super) pos: usize,
    pub(super) short_conv: Vec<(usize, Vec<u8>)>,
    pub(super) delta_net: Vec<(usize, Vec<u8>, Vec<u8>)>,
    pub(super) ngram_embed: Vec<(usize, Vec<i64>, Vec<u8>)>,
    pub(super) qsa_tail: Vec<(usize, Vec<u8>)>,
    pub(super) ring_kv: Vec<(usize, DeviceKvSnapshot)>,
    pub(super) looped: Option<looped::LoopedCheckpoint>,
    pub(super) mtp: Option<mtp::MtpCheckpoint>,
}

impl DeviceModel {
    /// Clear the position and the recurrent states (short-conv and DeltaNet).
    /// KV rows are not zeroed: attention only reads positions that were written
    /// at or before the current one.
    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.pos = 0;
        self.checkpoints.clear();
        self.verify_block = None;
        for layer in &mut self.layers {
            if let Some(conv) = &mut layer.short_conv {
                scale_f32_in_place(&self.cuda, &mut conv.state, 0.0)?;
            }
            if let Some(dn) = &mut layer.delta_net {
                scale_f32_in_place(&self.cuda, &mut dn.conv_state, 0.0)?;
                scale_f32_in_place(&self.cuda, &mut dn.recurrent_state, 0.0)?;
            }
            if let Some(ngram) = &mut layer.ngram_embed {
                ngram.reset(&self.cuda)?;
            }
        }
        if let Some(looped) = &mut self.looped {
            looped.reset(&self.cuda)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.reset(&self.cuda)?;
        }
        if let Some(sc) = self.specache.as_deref_mut() {
            sc.discard_pending_d2h()?;
        }
        for cache in self.kv.iter_mut().flatten() {
            if let Some(tail) = &mut cache.qsa_tail {
                scale_f32_in_place(&self.cuda, tail, 0.0)?;
            }
            if let DeviceKvStorage::Specache(sc) = &mut cache.storage {
                sc.reset();
            }
        }
        Ok(())
    }

    pub(super) fn has_non_kv_state(&self) -> bool {
        self.looped.is_some()
            || self.mtp.is_some()
            || self.layers.iter().any(|l| {
                l.short_conv.is_some()
                    || l.delta_net.is_some()
                    || l.ngram_embed.is_some()
                    || l.attention
                        .as_ref()
                        .is_some_and(|a| a.qsa_indexer.is_some())
            })
    }

    pub(super) fn has_wrapped_cache(&self) -> bool {
        self.kv
            .iter()
            .flatten()
            .any(|c| c.ring && self.pos > c.cache_len)
            || self
                .looped
                .as_deref()
                .is_some_and(|l| l.kv_would_overflow_ring(&self.layers, self.pos))
    }

    /// True when the model holds recurrent, QSA, looped, MTP, or ring-KV state
    /// that needs a turn-boundary checkpoint to rewind across edits or thinking tags.
    pub fn needs_checkpoint(&self) -> bool {
        self.has_non_kv_state()
            || self.kv.iter().flatten().any(|c| c.ring)
            || self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_ring_kv)
    }

    /// Snapshots mutable device recurrent, QSA-tail, looped, MTP, and ring-KV
    /// state into host RAM at the current position.
    pub fn checkpoint(&mut self) -> Result<(), DeviceError> {
        let ckpt = self.snapshot()?;
        let pos = ckpt.pos;
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(ckpt);
        while self.checkpoints.len() > MAX_DEVICE_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        Ok(())
    }

    /// Copies the recurrent, QSA-tail, looped, MTP and ring-KV state at the
    /// current position into host RAM.
    pub(super) fn snapshot(&self) -> Result<DeviceCheckpoint, DeviceError> {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut ngram_embed = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, conv.state.snapshot_bytes_async(&self.cuda)?));
            }
            if let Some(dn) = &layer.delta_net {
                delta_net.push((
                    i,
                    dn.conv_state.snapshot_bytes_async(&self.cuda)?,
                    dn.recurrent_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    ngram.inner.history.clone(),
                    ngram.conv_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }
        let mut qsa_tail = Vec::new();
        let mut ring_kv = Vec::new();
        for (i, cache) in self.kv.iter().enumerate() {
            let Some(cache) = cache else { continue };
            if let Some(tail) = &cache.qsa_tail {
                qsa_tail.push((i, tail.snapshot_bytes_async(&self.cuda)?));
            }
            if cache.ring {
                ring_kv.push((
                    i,
                    DeviceKvSnapshot::capture_async(&cache.storage, &self.cuda)?,
                ));
            }
        }
        let looped = self
            .looped
            .as_deref()
            .map(|l| l.checkpoint_async(&self.cuda))
            .transpose()?;
        let mtp = self
            .mtp
            .as_deref()
            .map(|m| m.checkpoint_async(&self.cuda))
            .transpose()?;
        self.cuda.synchronize()?;

        Ok(DeviceCheckpoint {
            pos: self.pos,
            short_conv,
            delta_net,
            ngram_embed,
            qsa_tail,
            ring_kv,
            looped,
            mtp,
        })
    }

    pub(super) fn restore_checkpoint(&mut self, idx: usize) -> Result<usize, DeviceError> {
        // The list is moved out for the restore, which needs `self` mutably.
        let checkpoints = std::mem::take(&mut self.checkpoints);
        let restored = self.restore_snapshot(&checkpoints[idx]);
        self.checkpoints = checkpoints;
        let pos = restored?;
        self.checkpoints.truncate(idx + 1);
        Ok(pos)
    }

    /// Writes a snapshot's state back to the device and moves to its position.
    pub(super) fn restore_snapshot(
        &mut self,
        ckpt: &DeviceCheckpoint,
    ) -> Result<usize, DeviceError> {
        for (i, state) in &ckpt.short_conv {
            if let Some(conv) = &mut self.layers[*i].short_conv {
                conv.state.upload_bytes_at(&self.cuda, 0, state)?;
            }
        }
        for (i, conv_state, rec_state) in &ckpt.delta_net {
            if let Some(dn) = &mut self.layers[*i].delta_net {
                dn.conv_state.upload_bytes_at(&self.cuda, 0, conv_state)?;
                dn.recurrent_state
                    .upload_bytes_at(&self.cuda, 0, rec_state)?;
            }
        }
        for (i, history, conv_state) in &ckpt.ngram_embed {
            if let Some(ngram) = &mut self.layers[*i].ngram_embed {
                ngram.inner.history.copy_from_slice(history);
                ngram
                    .conv_state
                    .upload_bytes_at(&self.cuda, 0, conv_state)?;
            }
        }
        for (i, tail) in &ckpt.qsa_tail {
            if let Some(cache) = &mut self.kv[*i]
                && let Some(dst) = &mut cache.qsa_tail
            {
                dst.upload_bytes_at(&self.cuda, 0, tail)?;
            }
        }
        for (i, snap) in &ckpt.ring_kv {
            if let Some(cache) = &mut self.kv[*i] {
                snap.restore_async(&mut cache.storage, &self.cuda)?;
            }
        }
        if let (Some(looped), Some(saved)) = (&mut self.looped, &ckpt.looped) {
            looped.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(mtp), Some(saved)) = (&mut self.mtp, &ckpt.mtp) {
            mtp.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let Some(sc) = self.specache.as_deref_mut() {
            rewind_specache_layers(&self.cuda, &mut self.kv, sc, ckpt.pos)?;
        }
        self.cuda.synchronize()?;

        self.pos = ckpt.pos;
        Ok(ckpt.pos)
    }

    /// Moves back to `pos` when the KV rows before it are still intact.
    ///
    /// Checkpoints past `pos` belong to the abandoned continuation. Keeping
    /// them would let a later rewind, once a ring cache has wrapped, restore
    /// ring KV from that continuation instead of the current one.
    pub(super) fn rewind_kv_only(&mut self, pos: usize) {
        if let Some(sc) = self.specache.as_deref_mut()
            && let Err(err) = rewind_specache_layers(&self.cuda, &mut self.kv, sc, pos)
        {
            self.reset_error = Some(err);
            return;
        }
        self.pos = pos;
        self.checkpoints.retain(|c| c.pos <= pos);
    }

    /// Rewinds to the highest valid state at or before `pos`, restoring a saved
    /// checkpoint when recurrent, QSA, looped, MTP, or wrapped ring-KV state
    /// prevents arbitrary-position rewind.
    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.pos {
            return None;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return self.reset_error.is_none().then_some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| c.pos <= pos)?;
        match self.restore_checkpoint(idx) {
            Ok(restored) => Some(restored),
            Err(err) => {
                self.reset_error = Some(err);
                None
            }
        }
    }

    /// Move back to `pos`, keeping the KV rows before it; the rows after are
    /// overwritten as new positions arrive. Returns `true` when non-recurrent
    /// and unwrapped, or when an exact checkpoint exists at `pos`.
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return self.reset_error.is_none();
        }
        let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) else {
            return false;
        };
        match self.restore_checkpoint(idx) {
            Ok(_) => true,
            Err(err) => {
                self.reset_error = Some(err);
                false
            }
        }
    }

    /// True when mid-history KV excision is supported on this device model.
    pub fn can_excise_kv(&self) -> bool {
        !self.specache_enabled && !self.needs_checkpoint()
    }

    /// Excise KV rows `[cut_start, cut_end)` across all KV-owning attention
    /// layers on the GPU, rotating surviving tail keys by `R(-(cut_end - cut_start))`.
    pub fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> Result<usize, DeviceError> {
        if !self.can_excise_kv() {
            return Err(unsupported(
                "excise_kv requires unwrapped full-attention caches without recurrent state",
            ));
        }
        if cut_start < mantle_engine::kv::MIN_EXCISE_SINK_TOKENS {
            return Err(shape(
                "excise_kv",
                format!(
                    "cut_start ({cut_start}) must preserve at least {} attention-sink tokens",
                    mantle_engine::kv::MIN_EXCISE_SINK_TOKENS
                ),
            ));
        }
        if cut_start >= cut_end || cut_end > self.pos {
            return Err(shape(
                "excise_kv",
                format!(
                    "invalid range [{cut_start}, {cut_end}) for pos {}",
                    self.pos
                ),
            ));
        }
        let cur_len = self.pos;
        let delta = cut_end - cut_start;
        for (layer, cache_slot) in self.layers.iter().zip(self.kv.iter_mut()) {
            let Some(attn) = layer.attention.as_ref() else {
                continue;
            };
            if !attn.owns_kv {
                continue;
            }
            let Some(cache) = cache_slot.as_mut() else {
                continue;
            };
            let (inv_freq, half) = if attn.apply_rope && attn.rope_half > 0 {
                (Some(attn.rope_inv_freq.as_ref()), attn.rope_half)
            } else {
                (None, 0)
            };
            match &mut cache.storage {
                DeviceKvStorage::F16 { k, v } => {
                    excise_kv_f16(
                        &self.cuda,
                        k,
                        v,
                        inv_freq,
                        cut_start,
                        cut_end,
                        cur_len,
                        attn.kv_heads,
                        attn.head_dim,
                        half,
                    )?;
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    blocks_per_row,
                } => {
                    excise_kv_q8(
                        &self.cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        inv_freq,
                        cut_start,
                        cut_end,
                        cur_len,
                        attn.kv_heads,
                        attn.head_dim,
                        half,
                        *blocks_per_row,
                    )?;
                }
                DeviceKvStorage::Specache(_) => {
                    return Err(unsupported("excise_kv does not support SpeCache"));
                }
            }
        }
        self.pos -= delta;
        self.checkpoints.clear();
        self.verify_block = None;
        self.graphs.invalidate_state_graphs();
        Ok(delta)
    }
}
