//! Dispatch wrappers for the `moe_ew` shader.

use std::mem::size_of;

use mantle_engine::runtime::{MoEActivation, StackedRows};

use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::BufferSlice;
use crate::ops::grid_2d;
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

const OP_ACT: u32 = 0;
const OP_GATHER: u32 = 1;
const OP_SCATTER_ADD: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct EwParams {
    count: u32,
    op: u32,
    width: u32,
    table_off: u32,
    n_rows: u32,
    layout: u32,
    kind: u32,
    gate_cap: f32,
    up_cap: f32,
}

pub(super) fn register(dev: &VulkanDevice, reg: &mut PipelineRegistry) -> Result<(), VulkanError> {
    reg.register(
        dev,
        "moe_ew",
        include_bytes!(concat!(env!("OUT_DIR"), "/moe_ew.spv")),
        3,
        size_of::<EwParams>(),
    )
}

/// Where the up values of a gate/up pair come from.
#[derive(Clone, Copy)]
pub(super) enum GateUp {
    Fused(StackedRows),
    /// Gate in the first buffer, up in the second.
    Split,
}

fn dispatch(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    bindings: [BufferSlice; 3],
    p: EwParams,
    label: &'static str,
) -> Result<(), VulkanError> {
    if p.count == 0 {
        return Ok(());
    }
    cmd.dispatch(
        dev,
        reg.get("moe_ew")?,
        &bindings,
        push_bytes(&p),
        grid_2d(p.count.div_ceil(256)),
        Some(label),
    )
}

fn params(op: u32, count: usize, width: usize) -> EwParams {
    EwParams {
        count: count as u32,
        op,
        width: width as u32,
        table_off: 0,
        n_rows: 0,
        layout: 0,
        kind: 0,
        gate_cap: 1.0,
        up_cap: 1.0,
    }
}

/// `act[r, u] = activation(gate, up)` over `rows` rows of `width` units.
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_act(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    gate: BufferSlice,
    up: BufferSlice,
    dst: BufferSlice,
    rows: usize,
    width: usize,
    source: GateUp,
    activation: MoEActivation,
) -> Result<(), VulkanError> {
    let mut p = params(OP_ACT, rows * width, width);
    p.layout = match source {
        GateUp::Fused(StackedRows::Interleaved) => 0,
        GateUp::Fused(StackedRows::Halves) => 1,
        GateUp::Split => 2,
    };
    if let MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } = activation {
        p.kind = 1;
        p.gate_cap = gate_cap;
        p.up_cap = up_cap;
    }
    let second = if matches!(source, GateUp::Split) {
        up
    } else {
        gate
    };
    dispatch(dev, reg, cmd, [gate, second, dst], p, "moe_act")
}

/// `dst[j] = src[table[table_off + j]]` for `n` rows of `width`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gather_rows(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    src: BufferSlice,
    table: BufferSlice,
    table_off: usize,
    dst: BufferSlice,
    n: usize,
    width: usize,
) -> Result<(), VulkanError> {
    let mut p = params(OP_GATHER, n * width, width);
    p.table_off = table_off as u32;
    p.n_rows = n as u32;
    dispatch(dev, reg, cmd, [src, table, dst], p, "moe_gather")
}

/// `dst[table[j]] += weight[j] * src[j]` for `n` rows of `width`; the weights
/// follow the `n` token ids in the table.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_add_rows(
    dev: &VulkanDevice,
    reg: &PipelineRegistry,
    cmd: &mut CommandRecorder,
    src: BufferSlice,
    table: BufferSlice,
    table_off: usize,
    dst: BufferSlice,
    n: usize,
    width: usize,
) -> Result<(), VulkanError> {
    let mut p = params(OP_SCATTER_ADD, n * width, width);
    p.table_off = table_off as u32;
    p.n_rows = n as u32;
    dispatch(dev, reg, cmd, [src, table, dst], p, "moe_scatter")
}
