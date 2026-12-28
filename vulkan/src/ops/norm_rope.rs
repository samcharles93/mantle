//! Embedding gather, RMSNorm, fused residual+RMSNorm, and RoPE dispatch helpers.

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::grid_2d;
use crate::ops::matmul::WeightMeta;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmbedParams {
    pub batch: u32,
    pub hidden: u32,
    pub dtype: u32,
    pub stride_or_bpr: u32,
    pub sbpr_or_gpr: u32,
    pub group_blocks: u32,
    pub sub_off_u8: u32,
    pub data_off_u8: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormParams {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub has_weight: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResidualRmsNormParams {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub res_scale: f32,
    pub round_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RopeParams {
    pub batch: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub half_rotary: u32,
    pub pos_start: u32,
    pub attn_scale: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn embed_gather(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    table: BufferSlice,
    meta: &WeightMeta,
    tokens: BufferSlice,
    dst: BufferSlice,
    batch: u32,
    scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    if meta.dtype.is_tc() {
        let p = meta.tc_params(batch, false, scale);
        let lut = cmd.tc_lut(dev)?;
        return cmd.dispatch(
            dev,
            reg.get("tc_embed")?,
            &[table, tokens, dst, lut],
            push_bytes(&p),
            [meta.cols.div_ceil(64), batch, 1],
            label,
        );
    }
    let dtype = meta.embed_dtype_code()?;
    let (stride_or_bpr, sbpr_or_gpr) = if meta.is_quant() {
        (
            meta.blocks_per_row,
            if meta.super_blocks_per_row > 0 {
                meta.super_blocks_per_row
            } else {
                meta.groups_per_row
            },
        )
    } else {
        (meta.stride_elems, 0)
    };
    let p = EmbedParams {
        batch,
        hidden: meta.cols,
        dtype,
        stride_or_bpr,
        sbpr_or_gpr,
        group_blocks: meta.group_blocks,
        sub_off_u8: meta.sub_off_u8,
        data_off_u8: meta.data_off_u8,
        scale,
    };
    let groups = [meta.cols.div_ceil(128), batch, 1];
    cmd.dispatch(
        dev,
        reg.get("embed_gather")?,
        &[table, tokens, dst],
        push_bytes(&p),
        groups,
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    weight: Option<BufferSlice>,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    eps: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = RmsNormParams {
        rows,
        cols,
        eps,
        has_weight: u32::from(weight.is_some()),
    };
    let w_slice = weight.unwrap_or(x);
    cmd.dispatch(
        dev,
        reg.get("rmsnorm")?,
        &[x, w_slice, dst],
        push_bytes(&p),
        grid_2d(rows),
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn residual_add_rmsnorm(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    residual: BufferSlice,
    delta: BufferSlice,
    weight: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    eps: f32,
    res_scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    residual_add_rmsnorm_with_rounding(
        dev, reg, cmd, residual, delta, weight, dst, rows, cols, eps, res_scale, false, label,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_add_rmsnorm_with_rounding(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    residual: BufferSlice,
    delta: BufferSlice,
    weight: BufferSlice,
    dst: BufferSlice,
    rows: u32,
    cols: u32,
    eps: f32,
    res_scale: f32,
    round_bf16: bool,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    let p = ResidualRmsNormParams {
        rows,
        cols,
        eps,
        res_scale,
        round_bf16: u32::from(round_bf16),
    };
    cmd.dispatch(
        dev,
        reg.get("residual_add_rmsnorm")?,
        &[residual, delta, weight, dst],
        push_bytes(&p),
        grid_2d(rows),
        label,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn rope(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    x: BufferSlice,
    inv_freq: BufferSlice,
    batch: u32,
    n_heads: u32,
    head_dim: u32,
    half_rotary: u32,
    pos_start: u32,
    attn_scale: f32,
    label: Option<&'static str>,
) -> Result<(), VulkanError> {
    if half_rotary == 0 {
        return Ok(());
    }
    let p = RopeParams {
        batch,
        n_heads,
        head_dim,
        half_rotary,
        pos_start,
        attn_scale,
    };
    cmd.dispatch(
        dev,
        reg.get("rope")?,
        &[x, inv_freq],
        push_bytes(&p),
        [n_heads, batch, 1],
        label,
    )
}
