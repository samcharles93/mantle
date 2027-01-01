//! RMSNorm, residual+RMSNorm, RoPE, fused QK prep, and embedding gather dispatches.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::ops::{EmbedParams, QkPrepParams, RmsNormParams, RopeParams};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[allow(clippy::too_many_arguments)]
pub fn dispatch_rmsnorm(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    weight: BufferSlice,
    out: BufferSlice,
    dim: u32,
    rows: u32,
    eps: f32,
    add_weight_one: f32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "rmsnorm")?;
    let params = RmsNormParams {
        dim,
        rows,
        eps,
        add_weight_one,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[x, weight, out],
        push_bytes(&params),
        [u64::from(rows), 1, 1],
        [128, 1, 1],
        Some("rmsnorm"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_residual_add_rmsnorm(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    residual: BufferSlice,
    delta: BufferSlice,
    weight: BufferSlice,
    out: BufferSlice,
    dim: u32,
    rows: u32,
    eps: f32,
    add_weight_one: f32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "residual_add_rmsnorm")?;
    let params = RmsNormParams {
        dim,
        rows,
        eps,
        add_weight_one,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[residual, delta, weight, out],
        push_bytes(&params),
        [u64::from(rows), 1, 1],
        [128, 1, 1],
        Some("residual_add_rmsnorm"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_rope(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    inv_freq: BufferSlice,
    head_count: u32,
    head_dim: u32,
    rope_half: u32,
    pos: u32,
    attn_scale: f32,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "rope")?;
    let params = RopeParams {
        head_count,
        head_dim,
        rope_half,
        pos,
        attn_scale,
    };
    cmd.dispatch(
        dev,
        pipe,
        &[x, inv_freq],
        push_bytes(&params),
        [u64::from(rope_half).div_ceil(32), u64::from(head_count), 1],
        [32, 1, 1],
        Some("rope"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_qk_prep_decode(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    q: BufferSlice,
    k: BufferSlice,
    v: BufferSlice,
    q_norm: BufferSlice,
    k_norm: BufferSlice,
    inv_freq: BufferSlice,
    kv_k_f16: BufferSlice,
    kv_v_f16: BufferSlice,
    params: QkPrepParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "qk_prep_decode")?;
    let groups = u64::from(params.q_heads + params.k_heads);
    cmd.dispatch(
        dev,
        pipe,
        &[q, k, v, q_norm, k_norm, inv_freq, kv_k_f16, kv_v_f16],
        push_bytes(&params),
        [groups, 1, 1],
        [128, 1, 1],
        Some("qk_prep_decode"),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_embed_gather(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    table: BufferSlice,
    tokens: BufferSlice,
    out: BufferSlice,
    params: EmbedParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "embed_gather")?;
    cmd.dispatch(
        dev,
        pipe,
        &[table, tokens, out],
        push_bytes(&params),
        [
            u64::from(params.hidden).div_ceil(64),
            u64::from(params.count),
            1,
        ],
        [64, 1, 1],
        Some("embed_gather"),
    )
}
