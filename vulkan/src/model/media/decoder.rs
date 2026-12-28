use super::super::{
    CommandRecorder, DeviceAttention, DeviceBuffer, LayerMixer, PREFILL_CHUNK, PipelineRegistry,
    ScratchBuffers, VulkanDevice,
};
use super::*;
use crate::{as_bytes, push_bytes};

#[derive(Clone, Copy, Default)]
pub(in crate::model) struct Chunk<'a> {
    embeds: Option<&'a [Option<Vec<f32>>]>,
    positions: Option<&'a [[usize; 3]]>,
    upload: Option<&'a DeviceBuffer>,
}

pub(in crate::model) struct Staged {
    data: Option<BufferSlice>,
    batch: u32,
    rows_start: u32,
    row_count: u32,
    pub(in crate::model) mrope: bool,
    pub(in crate::model) rope_start: u32,
}

impl VulkanModel {
    pub(in crate::model) fn prefill_media(
        &mut self,
        ids: &[i32],
        embeds: &[Option<Vec<f32>>],
        positions: Option<&[[usize; 3]]>,
        delta: isize,
    ) -> std::result::Result<Vec<f32>, String> {
        if embeds.len() != ids.len() || embeds.iter().flatten().any(|row| row.len() != self.hidden)
        {
            return Err("input embeddings must match the token count and hidden width".into());
        }
        if let Some(pos) = positions {
            if self.pos != 0
                || pos.len() != ids.len()
                || pos.as_flattened().iter().any(|&p| p > u32::MAX as usize)
            {
                return Err(
                    "3D MRoPE requires one THW triple per token starting at position zero".into(),
                );
            }
            let axes = &self.media.axes;
            if axes.is_empty() || axes.iter().any(|&axis| axis > 2) || self.layers.iter().any(|l| {
                matches!(&l.mixer, LayerMixer::Attention(a) if !a.no_rope && a.rope_half != axes.len())
            }) {
                return Err("decoder has no compatible MRoPE axis map".into());
            }
            if ids.len().checked_add_signed(delta).is_none()
                || self
                    .max_context
                    .checked_add_signed(delta)
                    .is_none_or(|n| n > u32::MAX as usize)
            {
                return Err("invalid multimodal RoPE delta".into());
            }
        } else if delta != 0 {
            return Err("RoPE delta without 3D positions".into());
        }
        let tokens = ids
            .iter()
            .copied()
            .map(mantle_engine::generate::token_id)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let batch = ids.len().min(PREFILL_CHUNK);
        let overrides = embeds.iter().flatten().count().min(batch);
        let positions_len = if positions.is_some() {
            batch * 3 + self.media.axes.len()
        } else {
            0
        };
        let words = overrides
            .checked_mul(self.hidden + 1)
            .and_then(|n| n.checked_add(positions_len))
            .filter(|&n| n <= self.dev.caps.max_storage_buffer_range as usize / 4)
            .ok_or("media row buffer too large")?;
        if words == 0 {
            return Ok(self.prefill(&tokens)?);
        }
        let mut upload = DeviceBuffer::new_host_visible(&self.dev, words as u64 * 4, true)?;
        let result = self.prefill_rows(
            &tokens,
            Chunk {
                embeds: Some(embeds),
                positions,
                upload: Some(&upload),
            },
        );
        upload.destroy(&self.dev);
        let logits = result?;
        if positions.is_some() {
            self.media.rope_delta = delta;
            self.media.prompt_end = self.pos;
        }
        Ok(logits)
    }
}

impl<'a> Chunk<'a> {
    pub(in crate::model) fn slice(self, range: std::ops::Range<usize>) -> Self {
        Self {
            embeds: self.embeds.map(|r| &r[range.clone()]),
            positions: self.positions.map(|p| &p[range]),
            upload: self.upload,
        }
    }

    // Each chunk completes before the next reuses this coherent allocation.
    pub(in crate::model) fn stage(&self, model: &VulkanModel, batch: usize) -> Result<Staged> {
        let mut start = 0;
        if let (Some(pos), Some(upload)) = (self.positions, self.upload) {
            let triples: Vec<_> = pos.as_flattened().iter().map(|&v| v as u32).collect();
            upload.write_host(0, as_bytes(&triples))?;
            start += triples.len();
            upload.write_host(start * 4, as_bytes(&model.media.axes))?;
            start += model.media.axes.len();
        }
        let mut words = start;
        let mut row_count = 0;
        if let (Some(rows), Some(upload)) = (self.embeds, self.upload) {
            for (i, row) in rows.iter().enumerate() {
                if let Some(row) = row {
                    upload.write_host(words * 4, as_bytes(&[i as u32]))?;
                    upload.write_host((words + 1) * 4, as_bytes(row))?;
                    words += row.len() + 1;
                    row_count += 1;
                }
            }
        }
        Ok(Staged {
            data: self.upload.map(DeviceBuffer::as_slice),
            batch: batch as u32,
            rows_start: start as u32,
            row_count,
            mrope: self.positions.is_some(),
            rope_start: model
                .pos
                .checked_add_signed(model.media.rope_delta)
                .ok_or_else(|| shape("invalid RoPE position"))? as u32,
        })
    }
}

impl Staged {
    pub(in crate::model) fn splice(&self, model: &mut VulkanModel) -> Result<()> {
        if self.row_count != 0 {
            let params = [
                self.rows_start,
                model.hidden as u32,
                model.embedding_scale.to_bits(),
            ];
            model.cmd.dispatch(
                &model.dev,
                model.reg.get("media_splice")?,
                &[
                    self.data.expect("uploaded rows"),
                    model.scratch.hidden.as_slice(),
                ],
                push_bytes(&params),
                [self.row_count, 1, 1],
                Some("media_splice"),
            )?;
            model.cmd.barrier(&model.dev);
        }
        Ok(())
    }

    pub(in crate::model) fn rotate(
        &self,
        dev: &VulkanDevice,
        reg: &PipelineRegistry,
        cmd: &mut CommandRecorder,
        scratch: &ScratchBuffers,
        attn: &DeviceAttention,
    ) -> Result<()> {
        let params = [
            self.batch,
            attn.head_dim as u32,
            attn.rope_half as u32,
            attn.rope_attn_scale.to_bits(),
        ];
        for (x, heads) in [
            (&scratch.q_buf, attn.head_count),
            (&scratch.k_buf, attn.head_kv),
        ] {
            cmd.dispatch(
                dev,
                reg.get("media_mrope")?,
                &[
                    x.as_slice(),
                    attn.rope_inv_freq,
                    self.data.expect("uploaded positions"),
                ],
                push_bytes(&params),
                [heads as u32, self.batch, 1],
                Some("media_mrope"),
            )?;
        }
        cmd.barrier(dev);
        Ok(())
    }
}
