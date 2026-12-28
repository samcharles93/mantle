//! Elementwise and argmax dispatch helpers.

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::grid_2d;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ElementwiseParams {
    pub count: u32,
    pub op: u32,
    pub param_u: u32,
    pub param_f: f32,
    pub stride: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArgmaxParams {
    pub count: u32,
}

#[allow(clippy::too_many_arguments)]
fn dispatch_ew(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    a: BufferSlice,
    b: BufferSlice,
    dst: BufferSlice,
    count: u32,
    op: u32,
    param_u: u32,
    param_f: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = ElementwiseParams {
        count,
        op,
        param_u,
        param_f,
        stride: 0,
        offset: 0,
    };
    dispatch(dev, reg, cmd, [a, b, dst], p, label)
}

fn dispatch(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    buffers: [BufferSlice; 3],
    p: ElementwiseParams,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    if p.count == 0 {
        return Ok(());
    }
    cmd.dispatch(
        dev,
        reg.get("elementwise")?,
        &buffers,
        push_bytes(&p),
        grid_2d(p.count.div_ceil(256)),
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn add(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    a: BufferSlice,
    b: BufferSlice,
    dst: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, a, b, dst, count, 0, 0, 0.0, label)
}

#[allow(clippy::too_many_arguments)]
pub fn add_scaled(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    a: BufferSlice,
    b: BufferSlice,
    dst: BufferSlice,
    count: u32,
    scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, a, b, dst, count, 1, 0, scale, label)
}

pub fn scale_inplace(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    dst: BufferSlice,
    count: u32,
    scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, dst, dst, dst, count, 2, 0, scale, label)
}

#[allow(clippy::too_many_arguments)]
pub fn add_bias(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    dst: BufferSlice,
    bias: BufferSlice,
    total_elems: u32,
    cols: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(
        dev,
        reg,
        cmd,
        dst,
        bias,
        dst,
        total_elems,
        3,
        cols,
        0.0,
        label,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gated(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    dst: BufferSlice,
    count: u32,
    op: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, gate, up, dst, count, op, 0, 0.0, label)
}

#[allow(clippy::too_many_arguments)]
pub fn silu_mul(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    dst: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_gated(dev, reg, cmd, gate, up, dst, count, 4, label)
}

#[allow(clippy::too_many_arguments)]
pub fn gelu_mul(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    dst: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_gated(dev, reg, cmd, gate, up, dst, count, 5, label)
}

pub fn round_bf16(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    dst: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    round_bf16_into(dev, reg, cmd, dst, dst, count, label)
}

pub(crate) fn round_bf16_into(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    src: BufferSlice,
    dst: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, src, src, dst, count, 6, 0, 0.0, label)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rounded_gate(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    count: u32,
    is_gelu: bool,
    segment: Option<(u32, u32, u32)>,
) -> Result<(), VulkanError> {
    let (width, stride, offset) = segment.unwrap_or_default();
    let p = ElementwiseParams {
        count,
        op: 10 + u32::from(is_gelu),
        param_u: width,
        param_f: 0.0,
        stride,
        offset,
    };
    dispatch(dev, reg, cmd, [gate, up, gate], p, Some("rounded_gate"))
}

pub(crate) fn rounded_add(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    delta: BufferSlice,
    count: u32,
    scale: f32,
) -> Result<(), VulkanError> {
    dispatch_ew(
        dev,
        reg,
        cmd,
        x,
        delta,
        x,
        count,
        12,
        0,
        scale,
        Some("rounded_add"),
    )
}

pub fn logit_softcap(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    dst: BufferSlice,
    count: u32,
    cap: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(dev, reg, cmd, dst, dst, dst, count, 7, 0, cap, label)
}

#[allow(clippy::too_many_arguments)]
pub fn split_q_gate(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    q_gate: BufferSlice,
    q: BufferSlice,
    gate: BufferSlice,
    half_elems: u32,
    head_dim: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(
        dev, reg, cmd, q_gate, gate, q, half_elems, 8, head_dim, 0.0, label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attn_gate_mul(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    out: BufferSlice,
    count: u32,
    gate_broadcast: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    dispatch_ew(
        dev,
        reg,
        cmd,
        gate,
        out,
        out,
        count,
        9,
        gate_broadcast,
        0.0,
        label,
    )
}

/// Number of stage-1 groups used by [`argmax`].
pub const ARGMAX_STAGE1_GROUPS: u32 = 256;

#[allow(clippy::too_many_arguments)]
pub fn argmax(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    logits: BufferSlice,
    partial_vals: BufferSlice,
    partial_idx: BufferSlice,
    result_idx: BufferSlice,
    count: u32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let groups = count.div_ceil(256).clamp(1, ARGMAX_STAGE1_GROUPS);
    let p1 = ArgmaxParams { count };
    cmd.dispatch(
        dev,
        reg.get("argmax")?,
        &[logits, partial_vals, partial_idx],
        push_bytes(&p1),
        [groups, 1, 1],
        label,
    )?;
    cmd.barrier(dev);
    let p2 = ArgmaxParams { count: groups };
    cmd.dispatch(
        dev,
        reg.get("argmax_final")?,
        &[partial_vals, partial_idx, result_idx],
        push_bytes(&p2),
        [1, 1, 1],
        label,
    )
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfnActQuantParams {
    pub cols: u32,
    pub blocks_per_row: u32,
    pub act_type: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn ffn_act_quant_q8(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    xq: BufferSlice,
    xs: BufferSlice,
    cols: u32,
    is_gelu: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let bpr = cols.div_ceil(32);
    let p = FfnActQuantParams {
        cols,
        blocks_per_row: bpr,
        act_type: u32::from(is_gelu),
    };
    cmd.dispatch(
        dev,
        reg.get("ffn_act_quant_q8")?,
        &[gate, up, xq, xs],
        push_bytes(&p),
        [bpr, 1, 1],
        label,
    )
}
