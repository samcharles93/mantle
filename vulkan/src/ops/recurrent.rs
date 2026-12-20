//! Recurrent ShortConv and Gated DeltaNet dispatch helpers.

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::grid_2d;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShortConvParams {
    pub batch: u32,
    pub embd: u32,
    pub klen: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeltaConvParams {
    pub batch: u32,
    pub conv_dim: u32,
    pub klen: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeltaStepParams {
    pub batch: u32,
    pub head_key_dim: u32,
    pub head_value_dim: u32,
    pub n_value_heads: u32,
    pub n_key_heads: u32,
    pub group_size: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeltaNormParams {
    pub rows: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub is_sigmoid: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn shortconv(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    proj: BufferSlice,
    conv_w: BufferSlice,
    state: BufferSlice,
    out: BufferSlice,
    batch: u32,
    embd: u32,
    klen: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = ShortConvParams { batch, embd, klen };
    cmd.dispatch(
        dev,
        reg.get("shortconv")?,
        &[proj, conv_w, state, out],
        push_bytes(&p),
        [embd.div_ceil(256), 1, 1],
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    qkv: BufferSlice,
    conv_w: BufferSlice,
    state: BufferSlice,
    out: BufferSlice,
    batch: u32,
    conv_dim: u32,
    klen: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = DeltaConvParams {
        batch,
        conv_dim,
        klen,
    };
    cmd.dispatch(
        dev,
        reg.get("deltanet_conv")?,
        &[qkv, conv_w, state, out],
        push_bytes(&p),
        [conv_dim.div_ceil(256), 1, 1],
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_step(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    conv_out: BufferSlice,
    a_log: BufferSlice,
    delta_a: BufferSlice,
    delta_b: BufferSlice,
    dt_bias: BufferSlice,
    state: BufferSlice,
    out: BufferSlice,
    batch: u32,
    head_key_dim: u32,
    head_value_dim: u32,
    n_value_heads: u32,
    n_key_heads: u32,
    group_size: u32,
    scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = DeltaStepParams {
        batch,
        head_key_dim,
        head_value_dim,
        n_value_heads,
        n_key_heads,
        group_size,
        scale,
    };
    cmd.dispatch(
        dev,
        reg.get("deltanet_step")?,
        &[conv_out, a_log, delta_a, delta_b, dt_bias, state, out],
        push_bytes(&p),
        [n_value_heads, 1, 1],
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_norm(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    y: BufferSlice,
    z: BufferSlice,
    weight: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    head_dim: u32,
    eps: f32,
    is_sigmoid: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = DeltaNormParams {
        rows,
        head_dim,
        eps,
        is_sigmoid: u32::from(is_sigmoid),
    };
    cmd.dispatch(
        dev,
        reg.get("deltanet_norm")?,
        &[y, z, weight, dst],
        push_bytes(&p),
        grid_2d(rows),
        label,
    )
}
