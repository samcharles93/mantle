//! Elementwise, activation quantisation, and GPU argmax dispatches.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::ops::{ArgmaxParams, ElemOp, ElemParams, QuantActParams};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[allow(clippy::too_many_arguments)]
pub fn dispatch_elementwise(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    a: BufferSlice,
    b: BufferSlice,
    out: BufferSlice,
    n: u32,
    op: ElemOp,
    scalar: f32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "elementwise")?;
    let params = ElemParams {
        n,
        op: op as u32,
        scalar,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[a, b, out],
        push_bytes(&params),
        [u64::from(n).div_ceil(256), 1, 1],
        [256, 1, 1],
        Some("elementwise"),
    )
}

pub fn dispatch_quantize_act_q8(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    out_q: BufferSlice,
    out_scales: BufferSlice,
    rows: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "quantize_act_q8")?;
    let params = QuantActParams { rows, blocks };
    cmd.dispatch(
        dev,
        pipe,
        &[x, out_q, out_scales],
        push_bytes(&params),
        [u64::from(blocks).div_ceil(64), u64::from(rows), 1],
        [64, 1, 1],
        Some("quantize_act_q8"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_ffn_act_quant_q8(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    out_q: BufferSlice,
    out_scales: BufferSlice,
    rows: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "ffn_act_quant_q8")?;
    let params = QuantActParams { rows, blocks };
    cmd.dispatch(
        dev,
        pipe,
        &[gate, up, out_q, out_scales],
        push_bytes(&params),
        [u64::from(blocks).div_ceil(64), u64::from(rows), 1],
        [64, 1, 1],
        Some("ffn_act_quant_q8"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_argmax(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    logits: BufferSlice,
    partial_vals: BufferSlice,
    partial_idx: BufferSlice,
    out_token: BufferSlice,
    n: u32,
    groups: u32,
) -> Result<(), MetalError> {
    let params = ArgmaxParams { n, groups };
    let p1 = reg.get(dev, "argmax")?;
    cmd.dispatch(
        dev,
        p1,
        &[logits, partial_vals.clone(), partial_idx.clone()],
        push_bytes(&params),
        [u64::from(groups), 1, 1],
        [256, 1, 1],
        Some("argmax"),
    )?;
    cmd.barrier();
    let p2 = reg.get(dev, "argmax_final")?;
    cmd.dispatch(
        dev,
        p2,
        &[partial_vals, partial_idx, out_token],
        push_bytes(&params),
        [1, 1, 1],
        [256, 1, 1],
        Some("argmax_final"),
    )
}
