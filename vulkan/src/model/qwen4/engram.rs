//! The multi-GiB sharded table stays mapped. The engine hashes the input
//! token IDs on the host for I/O only: copy each selected raw row into one
//! coherent buffer, then unpack it and run all tensor arithmetic on device.

use mantle_engine::runtime::NgramEmbedding;
use mcf::DType;

use super::streams::Buffers;
use super::{BufferSlice, CommandRecorder, DeviceWeight, Loader, Plan, Result, Step, require};
use crate::error::VulkanError;
use crate::memory::DeviceBuffer;
use crate::ops::matmul::WeightMeta;
use crate::ops::norm_rope::embed_gather;

impl Plan {
    pub(super) fn engram(&mut self, b: &NgramEmbedding, width: usize, hidden: usize) -> Result<()> {
        let heads = b.head_sizes.len();
        let embed = heads.saturating_mul(b.head_dim);
        let rows = b.shards.len().saturating_mul(b.shard_rows);
        require(
            b.ngram_size >= 2
                && b.history.len() == b.ngram_size - 1
                && b.multipliers.len() == b.ngram_size
                && b.head_offsets.len() == heads
                && b.heads_per_ngram.checked_mul(b.ngram_size - 1) == Some(heads)
                && b.head_offsets
                    .iter()
                    .zip(&b.head_sizes)
                    .all(|(&offset, &size)| {
                        offset >= 0
                            && size > 0
                            && offset
                                .checked_add(size)
                                .is_some_and(|end| end as usize <= rows)
                    }),
            "invalid n-gram history or hash parameters",
        )?;
        require(
            !b.shards.is_empty()
                && rows > 0
                && b.shards.iter().all(|shard| {
                    let mat = shard.mat();
                    matches!(mat.dtype, DType::F32 | DType::BF16 | DType::F16)
                        && mat.dtype == b.shards[0].mat().dtype
                        && mat.rows == b.shard_rows
                        && mat.cols == b.head_dim
                        && mat.stride >= mat.cols
                })
                && embed.is_multiple_of(2)
                && embed <= 65535 * 128,
            "n-gram table requires uniform dense F32/BF16/F16 shards and even embedding width",
        )?;
        self.matrix(&b.key_proj, width, embed)?;
        self.matrix(&b.value_proj, hidden, embed)?;
        let taps = b.conv.cols;
        let history = taps
            .saturating_sub(1)
            .saturating_mul(b.conv_dilation)
            .saturating_mul(width);
        require(
            [&b.norm_key, &b.norm_query, &b.norm_conv]
                .iter()
                .all(|n| n.values.len() == width)
                && b.conv.rows == width
                && taps > 0
                && b.conv_dilation != 0
                && b.conv.data.len() == width.saturating_mul(taps)
                && history == b.conv_state.len()
                && history.max(b.conv.data.len()) <= u32::MAX as usize,
            "invalid n-gram normalisation or dilated convolution",
        )?;
        self.embed = self.embed.max(embed);
        self.weights += (width * 3 + b.conv.data.len()) * 4;
        self.scratch += (history + embed) * 4;
        Ok(())
    }
}

pub(super) struct EngramScratch {
    zero: BufferSlice,
    embed: BufferSlice,
    value: BufferSlice,
    gated: BufferSlice,
}

impl EngramScratch {
    pub fn new(loader: &mut Loader<'_>, embed: usize, hidden: usize, width: usize) -> Result<Self> {
        Ok(Self {
            zero: loader.vector(&[0.0])?,
            embed: loader.alloc(embed)?,
            value: loader.alloc(hidden)?,
            gated: loader.alloc(width)?,
        })
    }
}

pub(super) struct Engram {
    table: NgramEmbedding,
    ids: Vec<i64>,
    pub rows: DeviceBuffer,
    meta: WeightMeta,
    key: DeviceWeight,
    value: DeviceWeight,
    norm_key: BufferSlice,
    norm_query: BufferSlice,
    norm_conv: BufferSlice,
    taps: BufferSlice,
    history: BufferSlice,
}

impl Engram {
    pub fn load(loader: &mut Loader<'_>, b: &NgramEmbedding) -> Result<Self> {
        let embed = b.key_proj.cols();
        let dtype = b.shards[0].mat().dtype;
        let bytes = if dtype == DType::F32 { 4 } else { 2 };
        Ok(Self {
            table: b.clone(),
            ids: Vec::with_capacity(b.head_sizes.len()),
            rows: DeviceBuffer::new_host_visible(loader.dev, (embed * bytes) as u64, false)?,
            meta: WeightMeta::dense(dtype, 1, embed, embed),
            key: loader.weight(&b.key_proj)?,
            value: loader.weight(&b.value_proj)?,
            norm_key: loader.vector(&b.norm_key.values)?,
            norm_query: loader.vector(&b.norm_query.values)?,
            norm_conv: loader.vector(&b.norm_conv.values)?,
            taps: loader.vector(&b.conv.data)?,
            history: loader.alloc(b.conv_state.len())?,
        })
    }

    pub fn stage(&mut self, token: u32, pos: u32) -> Result<()> {
        let b = &mut self.table;
        if pos == 0 {
            b.history.fill(b.eos_token);
        }
        b.hash_rows(i64::from(token), &mut self.ids);
        let bytes = if self.meta.dtype == DType::F32 { 4 } else { 2 };
        let len = b.head_dim * bytes;
        for (i, &row) in self.ids.iter().enumerate() {
            let row = row as usize;
            let shard = &b.shards[row / b.shard_rows];
            let raw = (row % b.shard_rows)
                .checked_mul(shard.mat().stride)
                .and_then(|at| at.checked_mul(bytes))
                .and_then(|at| shard.raw().get(at..)?.get(..len))
                .ok_or_else(|| VulkanError::Unsupported("truncated n-gram shard".into()))?;
            self.rows.write_host(i * len, raw)?;
        }
        b.advance_history(i64::from(token));
        Ok(())
    }

    pub fn add(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        b: &Buffers,
        tmp: &EngramScratch,
        pos: u32,
    ) -> Result<()> {
        // The raw rows are concatenated in head order as a single embedding.
        embed_gather(
            step.dev,
            step.reg,
            cmd,
            self.rows.as_slice(),
            &self.meta,
            tmp.zero,
            tmp.embed,
            1,
            1.0,
            Some("ngram_rows"),
        )?;
        cmd.barrier(step.dev);
        step.project(cmd, &self.key, tmp.embed, b.up, "ngram_key")?;
        step.project(cmd, &self.value, tmp.embed, tmp.value, "ngram_value")?;
        b.normalize(step, cmd, b.up, self.norm_key, b.up)?;
        b.normalize(step, cmd, b.state, self.norm_query, b.normed)?;
        step.dispatch(
            cmd,
            "ngram_gate",
            &[b.up, b.normed, tmp.value, tmp.gated],
            &[b.hidden],
            [b.count, 1, 1],
        )?;
        b.normalize(step, cmd, tmp.gated, self.norm_conv, b.normed)?;
        let width = b.count * b.hidden;
        step.dispatch(
            cmd,
            "ngram_conv",
            &[b.normed, tmp.gated, self.taps, self.history, b.state],
            &[
                width,
                self.table.conv.cols as u32,
                self.table.conv_dilation as u32,
                pos,
            ],
            [width.div_ceil(128), 1, 1],
        )
    }
}
