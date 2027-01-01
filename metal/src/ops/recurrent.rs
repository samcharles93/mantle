//! Recurrent mixer dispatches: ShortConv, Gated DeltaNet, and Mamba2.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::ops::{DeltaNetParams, MambaParams, ShortConvParams};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[allow(clippy::too_many_arguments)]
pub fn dispatch_shortconv(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    proj: BufferSlice,
    conv_w: BufferSlice,
    state: BufferSlice,
    out: BufferSlice,
    embd: u32,
    klen: u32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "shortconv")?;
    let params = ShortConvParams { embd, klen };
    cmd.dispatch(
        dev,
        pipe,
        &[proj, conv_w, state, out],
        push_bytes(&params),
        [u64::from(embd).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("shortconv"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_deltanet_conv(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    qkv: BufferSlice,
    conv_w: BufferSlice,
    conv_state: BufferSlice,
    out: BufferSlice,
    params: DeltaNetParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "deltanet_conv")?;
    cmd.dispatch(
        dev,
        pipe,
        &[qkv, conv_w, conv_state, out],
        push_bytes(&params),
        [u64::from(params.conv_dim).div_ceil(64), 1, 1],
        [64, 1, 1],
        Some("deltanet_conv"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_deltanet_step(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    qkv_conv: BufferSlice,
    a_proj: BufferSlice,
    b_proj: BufferSlice,
    a_log: BufferSlice,
    dt_bias: BufferSlice,
    rec_state: BufferSlice,
    out: BufferSlice,
    params: DeltaNetParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "deltanet_step")?;
    cmd.dispatch(
        dev,
        pipe,
        &[qkv_conv, a_proj, b_proj, a_log, dt_bias, rec_state, out],
        push_bytes(&params),
        [
            u64::from(params.head_v_dim).div_ceil(32),
            u64::from(params.num_v_heads),
            1,
        ],
        [32, 1, 1],
        Some("deltanet_step"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_deltanet_norm(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    y: BufferSlice,
    z: BufferSlice,
    norm_w: BufferSlice,
    out: BufferSlice,
    params: DeltaNetParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "deltanet_norm")?;
    cmd.dispatch(
        dev,
        pipe,
        &[y, z, norm_w, out],
        push_bytes(&params),
        [u64::from(params.num_v_heads), 1, 1],
        [64, 1, 1],
        Some("deltanet_norm"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_mamba_step(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    b: BufferSlice,
    c: BufferSlice,
    dt: BufferSlice,
    a_log: BufferSlice,
    d_skip: BufferSlice,
    state: BufferSlice,
    out: BufferSlice,
    params: MambaParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "mamba_step")?;
    cmd.dispatch(
        dev,
        pipe,
        &[x, b, c, dt, a_log, d_skip, state, out],
        push_bytes(&params),
        [
            u64::from(params.head_dim).div_ceil(32),
            u64::from(params.num_heads),
            1,
        ],
        [32, 1, 1],
        Some("mamba_step"),
    )
}
