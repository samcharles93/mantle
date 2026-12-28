//! Compressed-key index and packed KV gather. Keys and tail slots are
//! overwritten in position order, so resetting the cursor invalidates both.

use mantle_engine::runtime::{Instance, Layer, QsaIndexer};

use super::{
    BufferSlice, CommandRecorder, DeviceWeight, Loader, Plan, Result, Step, VulkanKvType, require,
};
use crate::model::{DeviceAttention, KvCacheLayer};
use crate::ops::grid_2d;

impl Plan {
    pub(super) fn indexer(
        &mut self,
        instance: &Instance,
        layer: &Layer,
        q: &QsaIndexer,
        kv: VulkanKvType,
    ) -> Result<()> {
        let d = q.head_dim;
        let ratio = q.compress_ratio;
        let ctx = instance.max_context;
        require(
            !layer.is_recurrent
                && layer.delta_net.is_none()
                && layer.short_conv.is_none()
                && layer.shared_kv_source.is_none()
                && layer.attn_window == 0,
            "QSA requires full attention with a private KV cache",
        )?;
        require(
            (1..65535).contains(&q.heads)
                && (1..=512).contains(&d)
                && q.q_norm.values.len() == d
                && q.k_norm.values.len() == d
                && layer.rope(instance).0.len() * 2 <= d
                && ratio != 0
                && ratio <= q.budget
                && ctx.saturating_mul(d.max(layer.kv_stride())) <= u32::MAX as usize
                && layer
                    .kv_stride()
                    .is_multiple_of(if kv == VulkanKvType::Q8 { 32 } else { 2 }),
            "invalid QSA projection, block geometry, RoPE or KV stride",
        )?;
        self.matrix(
            &q.qk_proj,
            (q.heads + 1) * d,
            instance.config.embedding_length,
        )?;
        self.weights += 8 * d;
        Ok(())
    }
}

pub(crate) fn cache_bytes(q: &QsaIndexer, stride: usize, ctx: usize, kv: VulkanKvType) -> usize {
    let ratio = q.compress_ratio;
    let complete = ctx / ratio;
    let keep = q.budget / ratio;
    if complete <= keep {
        return 0;
    }
    let rows = (keep + 1) * ratio - 1;
    let side = match kv {
        VulkanKvType::F16 => rows * stride * 2,
        VulkanKvType::Q8 => rows * stride + rows * (stride / 32) * 4,
    };
    let indexed = (q.heads + 1 + ratio + complete) * q.head_dim;
    2 * side + 4 * (indexed + complete + keep + 1)
}

pub(crate) struct Indexer {
    proj: DeviceWeight,
    q_norm: BufferSlice,
    k_norm: BufferSlice,
    qk: BufferSlice,
    tail: BufferSlice,
    blocks: BufferSlice,
    scores: BufferSlice,
    indices: BufferSlice,
    heads: u32,
    dim: u32,
    ratio: u32,
    keep: u32,
    pub(super) selected: KvCacheLayer,
}

impl Indexer {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        q: &QsaIndexer,
        stride: usize,
        context: usize,
        kv: VulkanKvType,
    ) -> Result<Self> {
        let ratio = q.compress_ratio;
        let keep = q.budget / ratio;
        let complete = context / ratio;
        Ok(Self {
            proj: loader.weight(&q.qk_proj)?,
            q_norm: loader.vector(&q.q_norm.values)?,
            k_norm: loader.vector(&q.k_norm.values)?,
            qk: loader.alloc(q.qk_proj.rows())?,
            tail: loader.alloc(ratio * q.head_dim)?,
            blocks: loader.alloc(complete * q.head_dim)?,
            scores: loader.alloc(complete)?,
            indices: loader.alloc(keep + 1)?,
            heads: q.heads as u32,
            dim: q.head_dim as u32,
            ratio: ratio as u32,
            keep: keep as u32,
            selected: KvCacheLayer::new(loader.dev, (keep + 1) * ratio - 1, stride, kv)?,
        })
    }

    pub fn select<'a>(
        &'a self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        attn: &DeviceAttention,
        kv: &'a KvCacheLayer,
        pos: u32,
    ) -> Result<(&'a KvCacheLayer, usize)> {
        let complete = (pos + 1) / self.ratio;
        let sparse = complete > self.keep;
        step.project(
            cmd,
            &self.proj,
            step.scratch.norm_buf.as_slice(),
            self.qk,
            "qsa_proj",
        )?;
        step.dispatch(
            cmd,
            "qsa_prepare",
            &[
                self.qk,
                self.q_norm,
                self.k_norm,
                attn.rope_inv_freq,
                self.tail,
                self.blocks,
            ],
            &[
                self.heads,
                self.dim,
                self.ratio,
                pos,
                attn.rope_half as u32,
                step.eps.to_bits(),
                attn.rope_attn_scale.to_bits(),
            ],
            [if sparse { self.heads + 1 } else { 1 }, 1, 1],
        )?;
        if !sparse {
            return Ok((kv, pos as usize + 1));
        }
        step.dispatch(
            cmd,
            "qsa_score",
            &[self.qk, self.blocks, self.scores],
            &[self.heads, self.dim, complete],
            grid_2d(complete),
        )?;
        step.dispatch(
            cmd,
            "qsa_select",
            &[self.scores, self.indices],
            &[complete, self.keep],
            [1, 1, 1],
        )?;

        let rows = self.keep * self.ratio + (pos + 1) % self.ratio;
        let stride = kv.kv_stride as u32;
        let (words, scales) = if kv.is_q8 {
            (stride / 4, stride / 32)
        } else {
            (stride / 2, 0)
        };
        let dst = &self.selected;
        for (data, scale, out_data, out_scale) in [
            (&kv.k_data, &kv.k_scales, &dst.k_data, &dst.k_scales),
            (&kv.v_data, &kv.v_scales, &dst.v_data, &dst.v_scales),
        ] {
            step.dispatch(
                cmd,
                "qsa_gather",
                &[
                    self.indices,
                    data.as_slice(),
                    scale.as_ref().unwrap_or(data).as_slice(),
                    out_data.as_slice(),
                    out_scale.as_ref().unwrap_or(out_data).as_slice(),
                ],
                &[rows, self.ratio, words, scales],
                grid_2d(rows),
            )?;
        }
        Ok((dst, rows as usize))
    }
}
