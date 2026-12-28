//! Token-local Vulkan extensions for the shared decoder. The mixed input
//! and sublayer output use the ordinary norm_buf and ffn_down slots.

mod engram;
mod qsa;
mod streams;

use mantle_engine::runtime::{HeadInput, Instance, Residual, Weight};

use super::resident::{DeviceWeight, upload_f32_slice, upload_weight};
use super::validate::validate_weight_dtype;
use super::{ScratchBuffers, VulkanKvType};
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, DeviceArena, ModelTransfers};
use crate::ops::matmul::{dispatch_gemv, quantize_act_q8};
use crate::pipeline::PipelineRegistry;
use qsa::Indexer;
use streams::Streams;

pub(super) use qsa::cache_bytes;
type Result<T> = std::result::Result<T, VulkanError>;

fn require(ok: bool, what: &str) -> Result<()> {
    if !ok {
        return Err(VulkanError::Unsupported(what.into()));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct Plan {
    pub weights: usize,
    pub scratch: usize,
    pub max_cols: usize,
    pub tc_cols: usize,
    rank: usize,
    embed: usize,
}

impl Plan {
    fn matrix(&mut self, w: &Weight, rows: usize, cols: usize) -> Result<()> {
        require(
            rows != 0
                && cols != 0
                && w.rows() == rows
                && w.cols() == cols
                && rows.saturating_mul(cols) <= u32::MAX as usize,
            &format!(
                "{}: expected [{rows}, {cols}] within shader index range",
                w.name()
            ),
        )?;
        validate_weight_dtype(w)?;
        self.weights += w.raw().len();
        self.max_cols = self.max_cols.max(cols);
        if w.mat().dtype.is_tc() {
            self.tc_cols = self.tc_cols.max(cols);
        }
        Ok(())
    }

    pub fn new(instance: &Instance, kv_type: VulkanKvType) -> Result<Self> {
        let mut plan = Self::default();
        let hidden = instance.config.embedding_length;
        let count = match &instance.head_input {
            HeadInput::Norm(_) => 0,
            HeadInput::Streams(head) => {
                require(
                    head.streams >= 2 && head.streams <= 65535,
                    "invalid residual stream count",
                )?;
                plan.mixer(head, head.streams, hidden, false)?;
                head.streams
            }
        };
        for l in &instance.layers {
            match &l.residual {
                Residual::Single { .. } if count == 0 && l.ngram_embed.is_none() => {}
                Residual::Streams { attn, ffn } if count != 0 => {
                    require(
                        l.post_attn_norm.is_none()
                            && l.post_ffn_norm.is_none()
                            && !l.round_activations_bf16
                            && !l.single_sublayer
                            && matches!(l.layer_scale, 0.0 | 1.0)
                            && matches!(instance.config.residual_scale, 0.0 | 1.0),
                        "post-norm, rounding or residual scaling on stream layers",
                    )?;
                    plan.mixer(attn, count, hidden, true)?;
                    plan.mixer(ffn, count, hidden, true)?;
                    if let Some(block) = &l.ngram_embed {
                        plan.engram(block, count * hidden, hidden)?;
                    }
                }
                _ => {
                    return Err(VulkanError::Unsupported(
                        "inconsistent residual streams, n-gram block or head".into(),
                    ));
                }
            }
            if let Some(indexer) = &l.qsa_indexer {
                plan.indexer(instance, l, indexer, kv_type)?;
            }
        }
        if count != 0 {
            let width = hidden * count;
            // state, normalised, up; low rank; inject logits. Engram
            // reuses normalised and up as its query and key.
            plan.scratch += 4 * (3 * width + plan.rank + count);
            if plan.embed != 0 {
                plan.scratch += 4 * (plan.embed + width + hidden);
            }
        }
        Ok(plan)
    }
}

pub(super) struct Loader<'a> {
    pub dev: &'a VulkanDevice,
    pub arena: &'a mut DeviceArena,
    pub staging: &'a ModelTransfers,
    pub cmd: &'a mut CommandRecorder,
    pub state_bytes: usize,
}

impl Loader<'_> {
    fn weight(&mut self, w: &Weight) -> Result<DeviceWeight> {
        upload_weight(self.dev, self.arena, self.staging, self.cmd, w)
    }

    fn vector(&mut self, values: &[f32]) -> Result<BufferSlice> {
        upload_f32_slice(self.dev, self.arena, self.staging, self.cmd, values)
    }

    fn alloc(&mut self, words: usize) -> Result<BufferSlice> {
        let slice = self.arena.alloc(self.dev, (words * 4) as u64)?;
        self.state_bytes += slice.size as usize;
        Ok(slice)
    }
}

#[derive(Default)]
pub(super) struct Extras {
    pub streams: Option<Streams>,
    indices: Vec<Option<Box<Indexer>>>,
}

impl Extras {
    pub fn load(
        loader: &mut Loader<'_>,
        instance: &Instance,
        plan: &Plan,
        context: usize,
        kv_type: VulkanKvType,
    ) -> Result<Self> {
        let mut result = Self::default();
        if let HeadInput::Streams(head) = &instance.head_input {
            result.streams = Some(Streams::load(loader, instance, plan, head)?);
        }
        for (i, l) in instance.layers.iter().enumerate() {
            if let Some(q) = &l.qsa_indexer
                && context / q.compress_ratio > q.budget / q.compress_ratio
            {
                result.indices.resize_with(instance.layers.len(), || None);
                result.indices[i] = Some(Box::new(Indexer::load(
                    loader,
                    q,
                    l.kv_stride(),
                    context,
                    kv_type,
                )?));
            }
        }
        Ok(result)
    }

    pub fn indexer(&self, layer: usize) -> Option<&Indexer> {
        self.indices.get(layer)?.as_deref()
    }

    pub fn token_only(&self) -> bool {
        self.streams.is_some() || !self.indices.is_empty()
    }

    pub fn destroy(&mut self, dev: &VulkanDevice) {
        if let Some(s) = &mut self.streams {
            s.destroy(dev);
        }
        for index in self.indices.iter_mut().flatten() {
            index.selected.destroy(dev);
        }
    }
}

pub(super) struct Step<'a> {
    pub dev: &'a VulkanDevice,
    pub reg: &'a PipelineRegistry,
    pub scratch: &'a ScratchBuffers,
    pub eps: f32,
}

impl Step<'_> {
    fn dispatch(
        &self,
        cmd: &mut CommandRecorder,
        name: &'static str,
        bindings: &[BufferSlice],
        push: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        cmd.dispatch(
            self.dev,
            self.reg.get(name)?,
            bindings,
            crate::as_bytes(push),
            groups,
            Some(name),
        )?;
        cmd.barrier(self.dev);
        Ok(())
    }

    fn project(
        &self,
        cmd: &mut CommandRecorder,
        w: &DeviceWeight,
        src: BufferSlice,
        dst: BufferSlice,
        label: &'static str,
    ) -> Result<()> {
        let q = self.scratch.act_q.as_slice();
        let s = self.scratch.act_s.as_slice();
        if w.meta.needs_q8() {
            quantize_act_q8(
                self.dev,
                self.reg,
                cmd,
                src,
                q,
                s,
                1,
                w.meta.cols,
                0,
                Some("quantize_act"),
            )?;
            cmd.barrier(self.dev);
        }
        dispatch_gemv(
            self.dev,
            self.reg,
            cmd,
            w.slice,
            &w.meta,
            src,
            q,
            s,
            dst,
            false,
            Some(label),
        )?;
        cmd.barrier(self.dev);
        Ok(())
    }
}
