//! Matrix-vector and batched GEMM dispatch helpers for Metal.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::ops::{GateAct, GemmParams, K4Params, MatvecParams, Nq4Params, Q8Params};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[allow(clippy::too_many_arguments)]
pub fn dispatch_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    kernel: &str,
    w: BufferSlice,
    x: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    stride: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, kernel)?;
    let params = MatvecParams { rows, cols, stride };
    cmd.dispatch(
        dev,
        pipe,
        &[w, x, dst],
        push_bytes(&params),
        [u64::from(rows), 1, 1],
        [128, 1, 1],
        Some(kernel),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_gemm(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    kernel: &str,
    w: BufferSlice,
    x: BufferSlice,
    dst: BufferSlice,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, kernel)?;
    let params = GemmParams { m, n, k, act: 0 };
    cmd.dispatch(
        dev,
        pipe,
        &[w, x, dst],
        push_bytes(&params),
        [u64::from(n).div_ceil(16), u64::from(m).div_ceil(8), 1],
        [16, 8, 1],
        Some(kernel),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_half_gate_up_act(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    kernel: &str,
    w_gate: BufferSlice,
    w_up: BufferSlice,
    x: BufferSlice,
    dst: BufferSlice,
    m: u32,
    n: u32,
    k: u32,
    act: GateAct,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, kernel)?;
    let params = GemmParams {
        m,
        n,
        k,
        act: act as u32,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_gate, w_up, x, dst],
        push_bytes(&params),
        [u64::from(n).div_ceil(16), u64::from(m).div_ceil(8), 1],
        [16, 8, 1],
        Some(kernel),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_k4_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_data: BufferSlice,
    w_subs: BufferSlice,
    w_supers: BufferSlice,
    x_q: BufferSlice,
    x_scales: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "k4_matvec")?;
    let params = K4Params {
        rows,
        blocks,
        super_blocks: blocks.div_ceil(8),
        act: 0,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_data, w_subs, w_supers, x_q, x_scales, dst],
        push_bytes(&params),
        [u64::from(rows).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("k4_matvec"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_q8_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_data: BufferSlice,
    w_scales: BufferSlice,
    x_q: BufferSlice,
    x_scales: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "q8_matvec")?;
    let params = Q8Params {
        rows,
        cols,
        blocks,
        act: 0,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_data, w_scales, x_q, x_scales, dst],
        push_bytes(&params),
        [u64::from(rows).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("q8_matvec"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_q4_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_data: BufferSlice,
    w_scales: BufferSlice,
    x_q: BufferSlice,
    x_scales: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "q4_matvec")?;
    let params = Q8Params {
        rows,
        cols,
        blocks,
        act: 0,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_data, w_scales, x_q, x_scales, dst],
        push_bytes(&params),
        [u64::from(rows).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("q4_matvec"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_k6_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_data: BufferSlice,
    w_scales: BufferSlice,
    x_q: BufferSlice,
    x_scales: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "k6_matvec")?;
    let params = Q8Params {
        rows,
        cols,
        blocks,
        act: 0,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_data, w_scales, x_q, x_scales, dst],
        push_bytes(&params),
        [u64::from(rows).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("k6_matvec"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_nq4_matvec(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    w_data: BufferSlice,
    w_scales: BufferSlice,
    w_mins: BufferSlice,
    x: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    blocks: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "nq4_matvec")?;
    let params = Nq4Params {
        rows,
        cols,
        blocks,
        act: 0,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[w_data, w_scales, w_mins, x, dst],
        push_bytes(&params),
        [u64::from(rows).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("nq4_matvec"),
    )
}
