//! Per-layer inputs: prepare token-major segments once, then gate one segment
//! into each layer's residual stream before its scalar multiplier.

use mantle_engine::model::{Mat, RowByteLayout};
use mantle_engine::runtime::{Instance, Weight};
use mantle_kernels::gemm::layout::quant_layout;

use super::forward::project_linear;
use super::resident::{DeviceWeight, upload_f32_slice, upload_weight};
use super::validate::validate_weight_dtype;
use super::{FfnAct, PREFILL_CHUNK, ScratchBuffers, VulkanModel};
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, DeviceArena, DeviceBuffer, ModelTransfers};
use crate::ops::elementwise::{
    add, round_bf16, round_bf16_into, rounded_add, rounded_gate, scale_inplace,
};
use crate::ops::matmul::{WeightMeta, quantize_act_q8};
use crate::ops::norm_rope::{embed_gather, rmsnorm};
use crate::pipeline::PipelineRegistry;

fn unsupported(message: &str) -> VulkanError {
    VulkanError::Unsupported(format!("per-layer inputs: {message}"))
}

fn check_matrix(w: &Weight, rows: usize, cols: usize) -> Result<(), VulkanError> {
    if w.rows() != rows || w.cols() != cols {
        return Err(VulkanError::Shape {
            tensor: w.name().into(),
            message: format!(
                "expected [{rows}, {cols}], got [{}, {}]",
                w.rows(),
                w.cols()
            ),
        });
    }
    validate_weight_dtype(w)
}

pub(super) fn validate(instance: &Instance) -> Result<(), VulkanError> {
    let Some(ple) = &instance.per_layer_inputs else {
        if instance.layers.iter().any(|l| l.per_layer_input.is_some()) {
            return Err(unsupported("gate without a model projection"));
        }
        return Ok(());
    };
    let hidden = instance.config.embedding_length;
    let width = ple.hidden_size;
    let total = width
        .checked_mul(ple.layer_count)
        .filter(|&n| n > 0 && n <= u32::MAX as usize / (PREFILL_CHUNK * size_of::<f32>()))
        .ok_or_else(|| unsupported("invalid or overflowing segment dimensions"))?;
    if ple.layer_count != instance.layers.len() || ple.projection_norm.len() != width {
        return Err(unsupported("layer count or projection norm width mismatch"));
    }
    if ![ple.embedding_scale, ple.projection_scale, ple.input_scale]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(unsupported("non-finite scale"));
    }
    check_matrix(&ple.embeddings, instance.config.vocab_size, total)?;
    table_layout(&ple.embeddings)?;
    check_matrix(&ple.projection, total, hidden)?;
    for layer in &instance.layers {
        let block = layer
            .per_layer_input
            .as_ref()
            .ok_or_else(|| unsupported("missing layer gate"))?;
        if layer.is_recurrent || layer.single_sublayer || block.post_norm.len() != hidden {
            return Err(unsupported("unsupported layer or invalid post norm"));
        }
        check_matrix(&block.input_gate, width, hidden)?;
        check_matrix(&block.projection, hidden, width)?;
    }
    Ok(())
}

fn table_layout(w: &Weight) -> Result<RowByteLayout, VulkanError> {
    w.mat()
        .row_byte_layout()
        .ok_or_else(|| unsupported("invalid embedding row layout"))
}

fn plane_bytes(layout: &RowByteLayout) -> usize {
    layout.planes().iter().map(|p| p.len * PREFILL_CHUNK).sum()
}

pub(super) fn scratch_bytes(instance: &Instance) -> usize {
    instance.per_layer_inputs.as_ref().map_or(0, |p| {
        plane_bytes(&table_layout(&p.embeddings).expect("validated PLE layout"))
            + PREFILL_CHUNK * p.total_size() * size_of::<f32>()
    })
}

pub(super) fn scratch_widths(instance: &Instance, ffn: usize) -> (usize, usize) {
    // The gate scratch holds one segment. The up scratch holds the entire
    // token embedding only until it is mixed into the persistent PLE input.
    instance.per_layer_inputs.as_ref().map_or((ffn, ffn), |p| {
        (ffn.max(p.hidden_size), ffn.max(p.total_size()))
    })
}

struct Block {
    gate: DeviceWeight,
    projection: DeviceWeight,
    norm: BufferSlice,
}

pub(crate) struct DevicePle {
    table: Mat,
    layout: RowByteLayout,
    rows: DeviceBuffer,
    row_ids: BufferSlice,
    meta: WeightMeta,
    projection: DeviceWeight,
    projection_norm: BufferSlice,
    input: DeviceBuffer,
    embedding_scale: f32,
    projection_scale: f32,
    input_scale: f32,
    blocks: Vec<Block>,
}

impl DevicePle {
    pub(super) fn upload(
        dev: &VulkanDevice,
        arena: &mut DeviceArena,
        staging: &ModelTransfers,
        cmd: &mut CommandRecorder,
        instance: &Instance,
    ) -> Result<Option<Self>, VulkanError> {
        let Some(ple) = &instance.per_layer_inputs else {
            return Ok(None);
        };
        let table = ple.embeddings.mat().clone();
        let layout = table_layout(&ple.embeddings)?;
        let planes = layout.planes();
        // The table can exceed a single storage descriptor. Compact only the
        // requested rows into the same plane order, and decode them on device.
        let bytes = plane_bytes(&layout);
        let meta = if planes.len() == 1 {
            WeightMeta::dense(table.dtype, PREFILL_CHUNK, table.cols, table.cols)
        } else {
            let mut quant = quant_layout(table.rows, table.cols, table.dtype, table.raw().len())
                .map_err(|message| VulkanError::Quant {
                    tensor: ple.embeddings.name().into(),
                    message,
                })?;
            quant.data_off = bytes - planes.last().unwrap().len * PREFILL_CHUNK;
            if planes.len() == 3 {
                quant.bias_off = planes[0].len * PREFILL_CHUNK;
                quant.sub_scale_off = quant.bias_off;
            }
            WeightMeta::quant(table.dtype, PREFILL_CHUNK, table.cols, &quant)
        };
        let ids: [u32; PREFILL_CHUNK] = std::array::from_fn(|i| i as u32);
        let row_ids = arena.upload(dev, staging, cmd, crate::as_bytes(&ids))?;
        let projection = upload_weight(dev, arena, staging, cmd, &ple.projection)?;
        let projection_norm =
            upload_f32_slice(dev, arena, staging, cmd, &ple.projection_norm.values)?;
        let mut blocks = Vec::with_capacity(ple.layer_count);
        for layer in &instance.layers {
            let block = layer.per_layer_input.as_ref().expect("validated PLE block");
            blocks.push(Block {
                gate: upload_weight(dev, arena, staging, cmd, &block.input_gate)?,
                projection: upload_weight(dev, arena, staging, cmd, &block.projection)?,
                norm: upload_f32_slice(dev, arena, staging, cmd, &block.post_norm.values)?,
            });
        }
        let input_bytes = PREFILL_CHUNK * table.cols * size_of::<f32>();
        Ok(Some(Self {
            table,
            layout,
            rows: DeviceBuffer::new_host_visible(dev, bytes as u64, true)?,
            row_ids,
            meta,
            projection,
            projection_norm,
            input: DeviceBuffer::new_device_local(dev, input_bytes as u64)?,
            embedding_scale: ple.embedding_scale,
            projection_scale: ple.projection_scale,
            input_scale: ple.input_scale,
            blocks,
        }))
    }

    pub(super) fn destroy(&mut self, dev: &VulkanDevice) {
        self.rows.destroy(dev);
        self.input.destroy(dev);
    }

    fn stage(&self, tokens: &[u32]) -> Result<(), VulkanError> {
        let raw = self.table.raw();
        let mut base = 0;
        for plane in self.layout.planes() {
            for (slot, &token) in tokens.iter().enumerate() {
                let range = plane
                    .mapped_row_range(&(0..raw.len()), token as usize)
                    .ok_or_else(|| unsupported("embedding row out of bounds"))?;
                self.rows.write_host(base + slot * plane.len, &raw[range])?;
            }
            base += PREFILL_CHUNK * plane.len;
        }
        Ok(())
    }
}

struct Batch<'a> {
    dev: &'a VulkanDevice,
    reg: &'a PipelineRegistry,
    cmd: &'a mut CommandRecorder,
    scratch: &'a ScratchBuffers,
    rows: u32,
}

impl Batch<'_> {
    fn linear(
        &mut self,
        weight: &DeviceWeight,
        src: BufferSlice,
        dst: BufferSlice,
        label: &'static str,
    ) -> Result<(), VulkanError> {
        let q = self.scratch.act_q.as_slice();
        let s = self.scratch.act_s.as_slice();
        if self.rows == 1 && weight.meta.needs_q8() {
            quantize_act_q8(
                self.dev,
                self.reg,
                self.cmd,
                src,
                q,
                s,
                1,
                weight.meta.cols,
                0,
                Some("quantize_act"),
            )?;
            self.cmd.barrier(self.dev);
        }
        project_linear(
            self.dev,
            self.reg,
            self.cmd,
            weight,
            src,
            q,
            s,
            dst,
            self.rows,
            Some(label),
        )?;
        self.cmd.barrier(self.dev);
        Ok(())
    }

    fn scale(
        &mut self,
        x: BufferSlice,
        count: u32,
        factor: f32,
        label: &'static str,
    ) -> Result<(), VulkanError> {
        if factor != 1.0 {
            scale_inplace(self.dev, self.reg, self.cmd, x, count, factor, Some(label))?;
            self.cmd.barrier(self.dev);
        }
        Ok(())
    }
}

impl VulkanModel {
    pub(super) fn prepare_ple(&mut self, tokens: &[u32]) -> Result<(), VulkanError> {
        let Some(ple) = &self.ple else { return Ok(()) };
        let batch = tokens.len() as u32;
        let input = ple.input.as_slice();
        let gathered = self.scratch.ffn_up.as_slice();
        let count = batch * ple.meta.cols;
        let width = ple.blocks[0].gate.meta.rows;
        ple.stage(tokens)?;
        embed_gather(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            ple.rows.as_slice(),
            &ple.meta,
            ple.row_ids,
            gathered,
            batch,
            ple.embedding_scale,
            Some("ple_embed"),
        )?;
        let mut ops = Batch {
            dev: &self.dev,
            reg: &self.reg,
            cmd: &mut self.cmd,
            scratch: &self.scratch,
            rows: batch,
        };
        ops.linear(
            &ple.projection,
            self.scratch.hidden.as_slice(),
            input,
            "ple_projection",
        )?;
        ops.scale(input, count, ple.projection_scale, "ple_projection_scale")?;
        rmsnorm(
            ops.dev,
            ops.reg,
            ops.cmd,
            input,
            Some(ple.projection_norm),
            input,
            count / width,
            width,
            self.rms_epsilon,
            Some("ple_norm"),
        )?;
        ops.cmd.barrier(ops.dev);
        add(
            ops.dev,
            ops.reg,
            ops.cmd,
            input,
            gathered,
            input,
            count,
            Some("ple_mix"),
        )?;
        ops.cmd.barrier(ops.dev);
        ops.scale(input, count, ple.input_scale, "ple_input_scale")
    }

    pub(super) fn ple_residual(&mut self, index: usize, batch: u32) -> Result<(), VulkanError> {
        let Some(ple) = &self.ple else { return Ok(()) };
        let block = &ple.blocks[index];
        let input = ple.input.as_slice();
        let width = block.gate.meta.rows;
        let stride = ple.meta.cols;
        let is_gelu = self.layers[index].ffn_activation == FfnAct::Gelu;
        let x = self.scratch.hidden.as_slice();
        let gated = self.scratch.ffn_gate.as_slice();
        let projected = self.scratch.ffn_down.as_slice();
        let count = batch * self.hidden as u32;
        let gate_src = if self.layers[index].round_activations_bf16 {
            x
        } else {
            let rounded = self.scratch.norm_buf.as_slice();
            round_bf16_into(
                &self.dev,
                &self.reg,
                &mut self.cmd,
                x,
                rounded,
                count,
                Some("ple_round_input"),
            )?;
            self.cmd.barrier(&self.dev);
            rounded
        };
        let mut ops = Batch {
            dev: &self.dev,
            reg: &self.reg,
            cmd: &mut self.cmd,
            scratch: &self.scratch,
            rows: batch,
        };
        ops.linear(&block.gate, gate_src, gated, "ple_gate")?;
        rounded_gate(
            ops.dev,
            ops.reg,
            ops.cmd,
            gated,
            input,
            batch * width,
            is_gelu,
            Some((width, stride, index as u32 * width)),
        )?;
        ops.cmd.barrier(ops.dev);
        ops.linear(&block.projection, gated, projected, "ple_out")?;
        round_bf16(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            projected,
            count,
            Some("ple_round_output"),
        )?;
        self.cmd.barrier(&self.dev);
        rmsnorm(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            projected,
            Some(block.norm),
            projected,
            batch,
            self.hidden as u32,
            self.rms_epsilon,
            Some("ple_post_norm"),
        )?;
        self.cmd.barrier(&self.dev);
        rounded_add(
            &self.dev,
            &self.reg,
            &mut self.cmd,
            x,
            projected,
            count,
            1.0,
        )?;
        self.cmd.barrier(&self.dev);
        Ok(())
    }
}
