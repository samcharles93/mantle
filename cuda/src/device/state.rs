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

/// Host-RAM snapshot of a [`DeviceSequenceState`] parked off the GPU.
///
/// Captures only live KV rows (`0..pos.min(cache_len)`), live compressed QSA
/// blocks, and recurrent/n-gram states so an inactive sequence can release its
/// VRAM slot and resume bit-identically later in any compatible slot.
pub struct ParkedDeviceSequence {
    pos: usize,
    recurrent_dirty: bool,
    kv: Vec<Option<DeviceKvSnapshot>>,
    qsa_tail: Vec<(usize, Vec<u8>)>,
    qsa_blocks: Vec<(usize, Vec<u8>)>,
    short_conv: Vec<(usize, Vec<u8>)>,
    delta_net: Vec<(usize, Vec<u8>, Vec<u8>)>,
    ngram_embed: Vec<(usize, Vec<i64>, Vec<u8>)>,
}

impl ParkedDeviceSequence {
    /// Sequence position at which this state was parked.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Total host-RAM payload bytes held by this parked sequence.
    pub fn host_bytes(&self) -> usize {
        let kv_bytes: usize = self
            .kv
            .iter()
            .flatten()
            .map(DeviceKvSnapshot::byte_len)
            .sum();
        let tail_bytes: usize = self.qsa_tail.iter().map(|(_, b)| b.len()).sum();
        let block_bytes: usize = self.qsa_blocks.iter().map(|(_, b)| b.len()).sum();
        let sc_bytes: usize = self.short_conv.iter().map(|(_, b)| b.len()).sum();
        let dn_bytes: usize = self
            .delta_net
            .iter()
            .map(|(_, conv, rec)| conv.len() + rec.len())
            .sum();
        let ng_bytes: usize = self
            .ngram_embed
            .iter()
            .map(|(_, hist, conv)| hist.len() * std::mem::size_of::<i64>() + conv.len())
            .sum();
        kv_bytes + tail_bytes + block_bytes + sc_bytes + dn_bytes + ng_bytes
    }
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

    fn validate_park_slot(&self, op: &str, seq: &DeviceSequenceState) -> Result<(), DeviceError> {
        if seq.kv.len() != self.kv.len() {
            return Err(shape(
                op,
                format!("expected {} KV slots, got {}", self.kv.len(), seq.kv.len()),
            ));
        }
        if seq.short_conv.len() != self.layers.len()
            || seq.delta_net.len() != self.layers.len()
            || seq.ngram.len() != self.layers.len()
        {
            return Err(shape(
                op,
                format!(
                    "expected {} recurrent slots, got {} short-conv, {} DeltaNet and {} n-gram",
                    self.layers.len(),
                    seq.short_conv.len(),
                    seq.delta_net.len(),
                    seq.ngram.len()
                ),
            ));
        }
        for (i, (model_kv, seq_kv)) in self.kv.iter().zip(seq.kv.iter()).enumerate() {
            match (model_kv, seq_kv) {
                (None, None) => {}
                (Some(model_kv), Some(seq_kv)) => {
                    if model_kv.qsa_tail.is_some() != seq_kv.qsa_tail.is_some()
                        || model_kv.qsa_blocks.is_some() != seq_kv.qsa_blocks.is_some()
                    {
                        return Err(shape(op, format!("layer {i}: QSA slot mismatch")));
                    }
                }
                _ => return Err(shape(op, format!("layer {i}: KV slot mismatch"))),
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.short_conv.is_some() != seq.short_conv[i].is_some() {
                return Err(shape(op, format!("layer {i}: short-conv slot mismatch")));
            }
            if layer.delta_net.is_some() != seq.delta_net[i].is_some() {
                return Err(shape(op, format!("layer {i}: DeltaNet slot mismatch")));
            }
            if layer.ngram_embed.is_some() != seq.ngram[i].is_some() {
                return Err(shape(op, format!("layer {i}: n-gram slot mismatch")));
            }
        }
        Ok(())
    }

    /// Snapshot `seq`'s live KV prefixes (`0..rows`), QSA tail and live
    /// compressed blocks, and recurrent/n-gram states into host RAM so the
    /// VRAM slot can be recycled for another sequence.
    pub fn park_sequence(
        &self,
        seq: &DeviceSequenceState,
    ) -> Result<ParkedDeviceSequence, DeviceError> {
        if self.specache_enabled {
            return Err(unsupported(
                "sequence parking is not supported when SpeCache is enabled",
            ));
        }
        self.validate_park_slot("park_sequence", seq)?;

        let mut kv = Vec::with_capacity(seq.kv.len());
        let mut qsa_tail = Vec::new();
        let mut qsa_blocks = Vec::new();
        for (i, slot) in seq.kv.iter().enumerate() {
            let Some(seq_kv) = slot else {
                kv.push(None);
                continue;
            };
            let rows = seq_kv.live_rows(seq.pos);
            kv.push(Some(DeviceKvSnapshot::capture_prefix_async(
                &seq_kv.storage,
                seq_kv.kv_stride,
                rows,
                &self.cuda,
            )?));
            if let Some(tail) = &seq_kv.qsa_tail {
                qsa_tail.push((i, tail.snapshot_bytes_async(&self.cuda)?));
            }
            if let Some(blocks) = &seq_kv.qsa_blocks {
                let live_elems = self.layers[i]
                    .attention
                    .as_ref()
                    .and_then(|attn| attn.qsa_indexer.as_ref())
                    .map_or(0, |qsa| {
                        (seq.pos / qsa.compress_ratio)
                            .saturating_mul(qsa.head_dim)
                            .min(blocks.len())
                    });
                qsa_blocks.push((
                    i,
                    snapshot_prefix_bytes_async(blocks, live_elems, &self.cuda)?,
                ));
            }
        }

        let mut short_conv = Vec::new();
        for (i, slot) in seq.short_conv.iter().enumerate() {
            if let Some(buf) = slot {
                short_conv.push((i, buf.snapshot_bytes_async(&self.cuda)?));
            }
        }

        let mut delta_net = Vec::new();
        for (i, slot) in seq.delta_net.iter().enumerate() {
            if let Some(dn) = slot {
                delta_net.push((
                    i,
                    dn.conv_state.snapshot_bytes_async(&self.cuda)?,
                    dn.recurrent_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }

        let mut ngram_embed = Vec::new();
        for (i, slot) in seq.ngram.iter().enumerate() {
            if let Some(ng) = slot {
                ngram_embed.push((
                    i,
                    ng.history.clone(),
                    ng.conv_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }

        self.cuda.synchronize()?;

        Ok(ParkedDeviceSequence {
            pos: seq.pos,
            recurrent_dirty: seq.recurrent_dirty,
            kv,
            qsa_tail,
            qsa_blocks,
            short_conv,
            delta_net,
            ngram_embed,
        })
    }

    /// Restore a previously parked sequence into any compatible
    /// [`DeviceSequenceState`] slot, uploading only the live KV prefixes and
    /// recurrent states and updating `dst`'s position.
    pub fn restore_parked_sequence(
        &self,
        parked: &ParkedDeviceSequence,
        dst: &mut DeviceSequenceState,
    ) -> Result<(), DeviceError> {
        const OP: &str = "restore_parked_sequence";
        if self.specache_enabled {
            return Err(unsupported(
                "sequence parking is not supported when SpeCache is enabled",
            ));
        }
        self.validate_park_slot(OP, dst)?;
        if parked.kv.len() != dst.kv.len() {
            return Err(shape(
                OP,
                format!(
                    "parked sequence has {} KV slots, destination has {}",
                    parked.kv.len(),
                    dst.kv.len()
                ),
            ));
        }
        for (i, (snap_slot, dst_slot)) in parked.kv.iter().zip(dst.kv.iter()).enumerate() {
            match (snap_slot, dst_slot) {
                (None, None) => {}
                (Some(_), Some(dst_kv)) => {
                    if !dst_kv.ring && parked.pos > dst_kv.cache_len {
                        return Err(DeviceError::ContextExceeded {
                            pos: parked.pos - 1,
                            max: dst_kv.cache_len,
                        });
                    }
                }
                (Some(_), None) => {
                    return Err(shape(OP, format!("layer {i}: destination missing KV slot")));
                }
                (None, Some(_)) => {
                    return Err(shape(
                        OP,
                        format!("layer {i}: parked sequence missing KV slot"),
                    ));
                }
            }
        }
        for (i, tail) in &parked.qsa_tail {
            let dst_tail = dst
                .kv
                .get(*i)
                .and_then(|s| s.as_ref())
                .and_then(|kv| kv.qsa_tail.as_ref())
                .ok_or_else(|| shape(OP, format!("layer {i}: destination missing qsa_tail")))?;
            if tail.len() != dst_tail.byte_len() {
                return Err(shape(
                    OP,
                    format!("layer {i}: qsa_tail byte length mismatch"),
                ));
            }
        }
        for (i, blocks) in &parked.qsa_blocks {
            let dst_blocks = dst
                .kv
                .get(*i)
                .and_then(|s| s.as_ref())
                .and_then(|kv| kv.qsa_blocks.as_ref())
                .ok_or_else(|| shape(OP, format!("layer {i}: destination missing qsa_blocks")))?;
            if blocks.len() > dst_blocks.byte_len() {
                return Err(shape(
                    OP,
                    format!("layer {i}: qsa_blocks exceeds destination capacity"),
                ));
            }
        }
        for (i, state) in &parked.short_conv {
            let dst_sc = dst
                .short_conv
                .get(*i)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| shape(OP, format!("layer {i}: destination missing short_conv")))?;
            if state.len() != dst_sc.byte_len() {
                return Err(shape(
                    OP,
                    format!("layer {i}: short_conv byte length mismatch"),
                ));
            }
        }
        for (i, conv_state, rec_state) in &parked.delta_net {
            let dst_dn = dst
                .delta_net
                .get(*i)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| shape(OP, format!("layer {i}: destination missing delta_net")))?;
            if conv_state.len() != dst_dn.conv_state.byte_len()
                || rec_state.len() != dst_dn.recurrent_state.byte_len()
            {
                return Err(shape(
                    OP,
                    format!("layer {i}: delta_net byte length mismatch"),
                ));
            }
        }
        for (i, history, conv_state) in &parked.ngram_embed {
            let dst_ng =
                dst.ngram.get(*i).and_then(|s| s.as_ref()).ok_or_else(|| {
                    shape(OP, format!("layer {i}: destination missing ngram_embed"))
                })?;
            if history.len() != dst_ng.history.len()
                || conv_state.len() != dst_ng.conv_state.byte_len()
            {
                return Err(shape(OP, format!("layer {i}: ngram_embed shape mismatch")));
            }
        }

        for (snap_slot, dst_slot) in parked.kv.iter().zip(dst.kv.iter_mut()) {
            if let (Some(snap), Some(dst_kv)) = (snap_slot, dst_slot) {
                snap.restore_prefix_async(&mut dst_kv.storage, &self.cuda)?;
            }
        }
        for (i, tail) in &parked.qsa_tail {
            if let Some(dst_kv) = &mut dst.kv[*i]
                && let Some(dst_tail) = &mut dst_kv.qsa_tail
            {
                upload_prefix_bytes_async(dst_tail, tail, &self.cuda)?;
            }
        }
        for (i, blocks) in &parked.qsa_blocks {
            if let Some(dst_kv) = &mut dst.kv[*i]
                && let Some(dst_blocks) = &mut dst_kv.qsa_blocks
            {
                upload_prefix_bytes_async(dst_blocks, blocks, &self.cuda)?;
            }
        }
        for (i, state) in &parked.short_conv {
            if let Some(dst_sc) = &mut dst.short_conv[*i] {
                upload_prefix_bytes_async(dst_sc, state, &self.cuda)?;
            }
        }
        for (i, conv_state, rec_state) in &parked.delta_net {
            if let Some(dst_dn) = &mut dst.delta_net[*i] {
                upload_prefix_bytes_async(&dst_dn.conv_state, conv_state, &self.cuda)?;
                upload_prefix_bytes_async(&dst_dn.recurrent_state, rec_state, &self.cuda)?;
            }
        }
        for (i, history, conv_state) in &parked.ngram_embed {
            if let Some(dst_ng) = &mut dst.ngram[*i] {
                dst_ng.history.copy_from_slice(history);
                upload_prefix_bytes_async(&dst_ng.conv_state, conv_state, &self.cuda)?;
            }
        }

        self.cuda.synchronize()?;
        dst.pos = parked.pos;
        dst.recurrent_dirty = parked.recurrent_dirty;
        Ok(())
    }
}
