//! Recurrent and KV state checkpoints for rewind and verify blocks.

use crate::kv::AttnCache;
use crate::runtime::{Instance, Layer};

pub(super) const MAX_CPU_CHECKPOINTS: usize = 2;

#[derive(Clone)]
pub(crate) struct CpuCheckpoint {
    pub(crate) pos: usize,
    pub(crate) rope_delta: isize,
    pub(crate) decode_axis_delta: Option<[isize; 3]>,
    pub(crate) multimodal_prefill_end: usize,
    pub(crate) short_conv: Vec<(usize, Vec<f32>)>,
    pub(crate) delta_net: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub(crate) gdp: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub(crate) latent_loop_gdp: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
    pub(crate) mamba: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub(crate) cca: Vec<(usize, Vec<f32>, Vec<f32>)>,
    /// Layer, history, conv state, and the EOS a fresh history is filled
    /// with.
    pub(crate) ngram_embed: Vec<(usize, Vec<i64>, Vec<f32>, i64)>,
    pub(crate) qsa_tail: Vec<(usize, Vec<f32>)>,
    pub(crate) ring_kv: Vec<(usize, AttnCache)>,
}

impl CpuCheckpoint {
    /// Allocate a zero-initialized checkpoint for `instance` without touching
    /// live layer state (excluding `ring_kv`, which `SequenceState` owns in
    /// `caches`).
    pub(crate) fn zeroed_for(instance: &Instance) -> Self {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut gdp = Vec::new();
        let mut mamba = Vec::new();
        let mut cca = Vec::new();
        let mut ngram_embed = Vec::new();
        let mut qsa_tail = Vec::new();

        for (i, layer) in instance.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, vec![0.0; conv.state.len()]));
            }
            if let Some(delta) = &layer.delta_net {
                delta_net.push((
                    i,
                    vec![0.0; delta.conv_state.len()],
                    vec![0.0; delta.recurrent_state.len()],
                ));
            }
            if let Some(g) = &layer.gdp {
                gdp.push((
                    i,
                    vec![0.0; g.conv_state.len()],
                    vec![0.0; g.recurrent_state.len()],
                ));
            }
            if let Some(m) = &layer.mamba {
                mamba.push((
                    i,
                    vec![0.0; m.conv_state.len()],
                    vec![0.0; m.ssm_state.len()],
                ));
            }
            if let Some(c) = &layer.cca {
                cca.push((
                    i,
                    vec![0.0; c.qk_history.len()],
                    vec![0.0; c.delayed_v_state.len()],
                ));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    vec![ngram.eos_token; ngram.history.len()],
                    vec![0.0; ngram.conv_state.len()],
                    ngram.eos_token,
                ));
            }
            if let Some(indexer) = &layer.qsa_indexer {
                qsa_tail.push((i, vec![0.0; indexer.tail.len()]));
            }
        }

        Self {
            pos: 0,
            rope_delta: 0,
            decode_axis_delta: None,
            multimodal_prefill_end: 0,
            short_conv,
            delta_net,
            gdp,
            latent_loop_gdp: Vec::new(),
            mamba,
            cca,
            ngram_embed,
            qsa_tail,
            ring_kv: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.pos = 0;
        for (_, state) in &mut self.short_conv {
            state.fill(0.0);
        }
        for (_, conv, rec) in &mut self.delta_net {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, conv, rec) in &mut self.gdp {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, _, conv, rec) in &mut self.latent_loop_gdp {
            conv.fill(0.0);
            rec.fill(0.0);
        }
        for (_, conv, ssm) in &mut self.mamba {
            conv.fill(0.0);
            ssm.fill(0.0);
        }
        for (_, qk_hist, del_v) in &mut self.cca {
            qk_hist.fill(0.0);
            del_v.fill(0.0);
        }
        for (_, history, conv, eos) in &mut self.ngram_embed {
            history.fill(*eos);
            conv.fill(0.0);
        }
        for (_, tail) in &mut self.qsa_tail {
            tail.fill(0.0);
        }
        self.ring_kv.clear();
    }

    /// Whether any layer keeps state beyond its KV cache, so a position cannot
    /// simply move back.
    pub(crate) fn has_recurrent_state(&self) -> bool {
        !(self.short_conv.is_empty()
            && self.delta_net.is_empty()
            && self.gdp.is_empty()
            && self.latent_loop_gdp.is_empty()
            && self.mamba.is_empty()
            && self.cca.is_empty()
            && self.ngram_embed.is_empty()
            && self.qsa_tail.is_empty())
    }

    /// Layer `layer`'s DeltaNet conv and recurrent state.
    pub(crate) fn delta_net_state_mut(
        &mut self,
        layer: usize,
    ) -> Option<(&mut Vec<f32>, &mut Vec<f32>)> {
        self.delta_net
            .iter_mut()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, conv, recurrent)| (conv, recurrent))
    }

    /// Layer `layer`'s n-gram history, read-only.
    pub(crate) fn ngram_history(&self, layer: usize) -> Option<&[i64]> {
        self.ngram_embed
            .iter()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, history, ..)| history.as_slice())
    }

    /// Layer `layer`'s n-gram history and conv state.
    pub(crate) fn ngram_state_mut(
        &mut self,
        layer: usize,
    ) -> Option<(&mut Vec<i64>, &mut Vec<f32>)> {
        self.ngram_embed
            .iter_mut()
            .find(|(idx, ..)| *idx == layer)
            .map(|(_, history, conv, _)| (history, conv))
    }

    /// Layer `layer`'s QSA indexer tail.
    pub(crate) fn qsa_tail_mut(&mut self, layer: usize) -> Option<&mut Vec<f32>> {
        self.qsa_tail
            .iter_mut()
            .find(|(idx, _)| *idx == layer)
            .map(|(_, tail)| tail)
    }

    pub(crate) fn short_conv_state_mut(&mut self, layer: usize) -> Option<&mut [f32]> {
        self.short_conv
            .iter_mut()
            .find(|(idx, _)| *idx == layer)
            .map(|(_, state)| state.as_mut_slice())
    }
}

/// Copy a snapshot's recurrent and ring-KV state back into `layers` and
/// return the position it was taken at.
pub(crate) fn restore_layers(layers: &mut [Layer], ckpt: &CpuCheckpoint) -> usize {
    let pos = ckpt.pos;

    for (i, state) in &ckpt.short_conv {
        if let Some(conv) = &mut layers[*i].short_conv {
            conv.state.copy_from_slice(state);
        }
    }
    for (i, conv_state, rec_state) in &ckpt.delta_net {
        if let Some(delta) = &mut layers[*i].delta_net {
            delta.conv_state.copy_from_slice(conv_state);
            delta.recurrent_state.copy_from_slice(rec_state);
        }
    }
    for (i, conv_state, rec_state) in &ckpt.gdp {
        if let Some(g) = &mut layers[*i].gdp {
            g.conv_state.copy_from_slice(conv_state);
            g.recurrent_state.copy_from_slice(rec_state);
        }
    }
    for (i, conv_state, ssm_state) in &ckpt.mamba {
        if let Some(m) = &mut layers[*i].mamba {
            m.conv_state.copy_from_slice(conv_state);
            m.ssm_state.copy_from_slice(ssm_state);
        }
    }
    for (i, qk_hist, del_v) in &ckpt.cca {
        if let Some(c) = &mut layers[*i].cca {
            c.qk_history.copy_from_slice(qk_hist);
            c.delayed_v_state.copy_from_slice(del_v);
        }
    }
    for (i, history, conv_state, _) in &ckpt.ngram_embed {
        if let Some(ngram) = &mut layers[*i].ngram_embed {
            ngram.history.copy_from_slice(history);
            ngram.conv_state.copy_from_slice(conv_state);
        }
    }
    for (i, tail) in &ckpt.qsa_tail {
        if let Some(indexer) = &mut layers[*i].qsa_indexer {
            indexer.tail.copy_from_slice(tail);
            let complete = pos / indexer.compress_ratio;
            indexer.blocks.truncate(complete * indexer.head_dim);
            indexer.selection.clear();
        }
    }
    for (i, cache) in &ckpt.ring_kv {
        layers[*i].attn_cache = cache.clone();
    }
    pos
}
