//! Single-token Mamba-2. Convolution history and SSM state live in distinct
//! arena slices per layer; only the scratch projections are reused.

use mantle_engine::runtime::{Layer, MambaLayer, ModelConfig};

use super::ScratchBuffers;
use super::resident::{DeviceWeight, upload_f32_slice, upload_weight};
use super::validate::validate_weight_dtype;
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, DeviceArena, ModelTransfers};
use crate::ops::elementwise::{add_scaled, scale_inplace};
use crate::ops::grid_2d;
use crate::ops::matmul::{dispatch_gemv, quantize_act_q8};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    stage: u32,
    inner: u32,
    heads: u32,
    groups: u32,
    state_dim: u32,
    kernel: u32,
    norm_groups: u32,
    norm_first: u32,
    eps: f32,
    projection: [f32; 5],
}

pub(super) fn register(dev: &VulkanDevice, reg: &mut PipelineRegistry) -> Result<(), VulkanError> {
    reg.register(
        dev,
        "mamba",
        include_bytes!(concat!(env!("OUT_DIR"), "/mamba.spv")),
        6,
        size_of::<Params>(),
    )
}

pub(super) fn validate(
    layer: &Layer,
    m: &MambaLayer,
    cfg: &ModelConfig,
) -> Result<(), VulkanError> {
    validate_weight_dtype(&m.in_proj)?;
    validate_weight_dtype(&m.out_proj)?;
    let invalid =
        || VulkanError::Unsupported(format!("layer {}: invalid Mamba geometry", layer.index));
    let channels = m
        .groups
        .checked_mul(m.d_state)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(m.inner))
        .ok_or_else(invalid)?;
    let rows = channels
        .checked_add(m.inner)
        .and_then(|n| n.checked_add(m.head_count))
        .ok_or_else(invalid)?;
    if layer.delta_net.is_some()
        || layer.short_conv.is_some()
        || layer.gdp.is_some()
        || (layer.is_recurrent
            && (layer.head_kv != 0
                || layer.wq.is_some()
                || layer.wk.is_some()
                || layer.wv.is_some()
                || layer.wo.is_some()))
        || m.inner == 0
        || m.head_count == 0
        || m.groups == 0
        || m.d_state == 0
        || m.conv_kernel == 0
        || m.controls.norm_groups == 0
        || !m.inner.is_multiple_of(m.controls.norm_groups)
        || m.head_count.checked_mul(m.head_dim) != Some(m.inner)
        || !m.head_count.is_multiple_of(m.groups)
        || m.group_size != m.head_count / m.groups
        || m.conv_channels != channels
        || m.conv.rows != channels
        || m.conv.cols != m.conv_kernel
        || channels.checked_mul(m.conv_kernel) != Some(m.conv.data.len())
        || m.inner.checked_mul(m.d_state) != Some(m.ssm_state.len())
        || channels.checked_mul(m.conv_kernel - 1) != Some(m.conv_state.len())
        || m.in_proj.rows() != rows
        || m.in_proj.cols() != cfg.embedding_length
        || m.out_proj.rows() != cfg.embedding_length
        || m.out_proj.cols() != m.inner
        || m.conv_bias.as_ref().is_some_and(|b| b.len() != channels)
        || [m.d.len(), m.dt_bias.len(), m.a_log.len()] != [m.head_count; 3]
        || cfg.mamba_rms_norm && m.norm.as_ref().is_none_or(|w| w.len() != m.inner)
        || m.inner != cfg.mamba_inner
        || m.groups != cfg.mamba_groups
        || m.d_state != cfg.mamba_d_state
        || m.head_dim != cfg.mamba_head_dim
        || m.head_count != cfg.mamba_head_count
        || m.conv_kernel != cfg.mamba_conv_kernel
        || m.conv_channels != cfg.mamba_conv_channels
        || rows > u32::MAX as usize
        || auxiliary_bytes(m) > u32::MAX as usize
    {
        return Err(invalid());
    }
    Ok(())
}

pub(super) fn auxiliary_bytes(m: &MambaLayer) -> usize {
    (m.conv.data.len()
        + m.conv_channels
        + 3 * m.head_count
        + m.norm.as_ref().map_or(0, |w| w.len())
        + m.conv_state.len().max(4)
        + m.ssm_state.len().max(4))
        * size_of::<f32>()
}

pub(crate) struct DeviceMamba {
    params: Params,
    in_proj: DeviceWeight,
    out_proj: DeviceWeight,
    controls: BufferSlice,
    history: BufferSlice,
    state: BufferSlice,
    ssm_in: f32,
    ssm_out: f32,
    attn_in: f32,
    attn_out: f32,
    pub key: f32,
    pub mlp_gate: f32,
    pub mlp_down: f32,
}

impl DeviceMamba {
    pub(super) fn upload(
        dev: &VulkanDevice,
        arena: &mut DeviceArena,
        staging: &ModelTransfers,
        cmd: &mut CommandRecorder,
        m: &MambaLayer,
        cfg: &ModelConfig,
    ) -> Result<Self, VulkanError> {
        let mut controls = m.conv.data.clone();
        if let Some(bias) = &m.conv_bias {
            controls.extend_from_slice(&bias.values);
        } else {
            controls.resize(controls.len() + m.conv_channels, 0.0);
        }
        for v in [&m.a_log, &m.d, &m.dt_bias] {
            controls.extend_from_slice(&v.values);
        }
        if let Some(norm) = &m.norm {
            controls.extend_from_slice(&norm.values);
        }
        let scale = |s| if s == 0.0 { 1.0 } else { s };
        let mixer = Self {
            params: Params {
                stage: 0,
                inner: m.inner as u32,
                heads: m.head_count as u32,
                groups: m.groups as u32,
                state_dim: m.d_state as u32,
                kernel: m.conv_kernel as u32,
                norm_groups: if cfg.mamba_rms_norm {
                    m.controls.norm_groups as u32
                } else {
                    0
                },
                norm_first: u32::from(cfg.mamba_rms_norm && cfg.mamba_norm_before_gate),
                eps: cfg.rms_epsilon as f32,
                projection: m.controls.projection,
            },
            in_proj: upload_weight(dev, arena, staging, cmd, &m.in_proj)?,
            out_proj: upload_weight(dev, arena, staging, cmd, &m.out_proj)?,
            controls: upload_f32_slice(dev, arena, staging, cmd, &controls)?,
            history: arena.alloc(dev, (m.conv_state.len() * 4) as u64)?,
            state: arena.alloc(dev, (m.ssm_state.len() * 4) as u64)?,
            ssm_in: scale(cfg.ssm_in_multiplier),
            ssm_out: scale(cfg.ssm_out_multiplier),
            attn_in: scale(cfg.attention_in_multiplier),
            attn_out: scale(cfg.attention_out_multiplier),
            key: m.controls.key,
            mlp_gate: m.controls.mlp_gate,
            mlp_down: m.controls.mlp_down,
        };
        cmd.begin(dev)?;
        mixer.reset(dev, cmd);
        cmd.submit_and_wait(dev)?;
        Ok(mixer)
    }

    pub(super) fn reset(&self, dev: &VulkanDevice, cmd: &CommandRecorder) {
        cmd.fill_buffer(dev, self.history, 0);
        cmd.fill_buffer(dev, self.state, 0);
    }

    pub(super) fn run(
        &self,
        dev: &VulkanDevice,
        reg: &PipelineRegistry,
        cmd: &mut CommandRecorder,
        scratch: &ScratchBuffers,
        parallel: bool,
    ) -> Result<(), VulkanError> {
        let hidden = self.in_proj.meta.cols;
        let norm = scratch.norm_buf.as_slice();
        let proj = scratch.rec_proj.as_slice();
        let y = scratch.rec_y.as_slice();
        let tmp = scratch.rec_z.as_slice();
        let out = if parallel {
            tmp
        } else {
            scratch.ffn_down.as_slice()
        };
        let project = |cmd: &mut CommandRecorder, weight: &DeviceWeight, src, dst, label| {
            let q = scratch.act_q.as_slice();
            let scales = scratch.act_s.as_slice();
            if weight.meta.needs_q8() {
                quantize_act_q8(
                    dev,
                    reg,
                    cmd,
                    src,
                    q,
                    scales,
                    1,
                    weight.meta.cols,
                    0,
                    Some("mamba_quant"),
                )?;
                cmd.barrier(dev);
            }
            dispatch_gemv(
                dev,
                reg,
                cmd,
                weight.slice,
                &weight.meta,
                src,
                q,
                scales,
                dst,
                false,
                Some(label),
            )?;
            cmd.barrier(dev);
            Ok::<_, VulkanError>(())
        };
        let input = if self.ssm_in == 1.0 {
            norm
        } else {
            add_scaled(
                dev,
                reg,
                cmd,
                norm,
                norm,
                tmp,
                hidden,
                self.ssm_in - 1.0,
                Some("mamba_input"),
            )?;
            cmd.barrier(dev);
            tmp
        };
        project(cmd, &self.in_proj, input, proj, "mamba_in")?;
        let mut p = self.params;
        let channels = p.inner + 2 * p.groups * p.state_dim;
        for (stage, workgroups, label) in [
            (0, channels.div_ceil(128), "mamba_conv"),
            (1, p.inner.div_ceil(128), "mamba_scan"),
            (2, p.norm_groups, "mamba_norm"),
        ] {
            if workgroups > 0 {
                p.stage = stage;
                cmd.dispatch(
                    dev,
                    reg.get("mamba")?,
                    &[
                        proj,
                        self.controls,
                        self.history,
                        self.state,
                        scratch.rec_out.as_slice(),
                        y,
                    ],
                    push_bytes(&p),
                    grid_2d(workgroups),
                    Some(label),
                )?;
                cmd.barrier(dev);
            }
        }
        project(cmd, &self.out_proj, y, out, "mamba_out")?;
        if self.ssm_out != 1.0 {
            scale_inplace(
                dev,
                reg,
                cmd,
                out,
                hidden,
                self.ssm_out,
                Some("mamba_output"),
            )?;
            cmd.barrier(dev);
        }
        if parallel && self.attn_in != 1.0 {
            scale_inplace(
                dev,
                reg,
                cmd,
                norm,
                hidden,
                self.attn_in,
                Some("attn_input"),
            )?;
            cmd.barrier(dev);
        }
        Ok(())
    }

    pub(super) fn merge(
        &self,
        dev: &VulkanDevice,
        reg: &PipelineRegistry,
        cmd: &mut CommandRecorder,
        scratch: &ScratchBuffers,
    ) -> Result<(), VulkanError> {
        let attn = scratch.ffn_down.as_slice();
        cmd.barrier(dev);
        add_scaled(
            dev,
            reg,
            cmd,
            scratch.rec_z.as_slice(),
            attn,
            attn,
            self.in_proj.meta.cols,
            self.attn_out,
            Some("mamba_attention"),
        )
    }
}
