//! Mixture-of-Experts routing, execution, and combine helpers for Metal.

use crate::cmd::CommandRecorder;
use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::{BufferSlice, MetalBuffer};
use crate::model::resident::DeviceWeight;
use crate::ops::{MoeCombineParams, MoeRouterParams};
use crate::pipeline::PipelineRegistry;
use crate::push_bytes;

pub(crate) struct ExpertWeights {
    pub gate: DeviceWeight,
    pub up: DeviceWeight,
    pub down: DeviceWeight,
}

pub(crate) struct SharedExpert {
    pub gate: DeviceWeight,
    pub up: DeviceWeight,
    pub down: DeviceWeight,
    pub output_gate: Option<DeviceWeight>,
}

pub(crate) struct DeviceMoe {
    pub router: DeviceWeight,
    pub expert_bias: BufferSlice,
    pub experts: Vec<ExpertWeights>,
    pub shared: Option<SharedExpert>,
    pub top_k: usize,
    pub use_sigmoid: bool,
    pub renormalize: bool,
    pub route_scale: f32,
}

pub(crate) struct MoeScratch {
    pub router_logits: MetalBuffer,
    pub indices: MetalBuffer,
    pub weights: MetalBuffer,
    pub expert_outs: MetalBuffer,
    pub shared_out: MetalBuffer,
    pub shared_gate: MetalBuffer,
}

impl MoeScratch {
    pub fn new(
        dev: &MetalDevice,
        max_experts: usize,
        max_top_k: usize,
        hidden: usize,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            router_logits: MetalBuffer::new_shared(dev, (max_experts.max(1) * 4) as u64)?,
            indices: MetalBuffer::new_shared(dev, (max_top_k.max(1) * 4) as u64)?,
            weights: MetalBuffer::new_shared(dev, (max_top_k.max(1) * 4) as u64)?,
            expert_outs: MetalBuffer::new_shared(
                dev,
                (max_top_k.max(1) * hidden.max(1) * 4) as u64,
            )?,
            shared_out: MetalBuffer::new_shared(dev, (hidden.max(1) * 4) as u64)?,
            shared_gate: MetalBuffer::new_shared(dev, 16)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_router_topk(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    logits: BufferSlice,
    bias: BufferSlice,
    out_indices: BufferSlice,
    out_weights: BufferSlice,
    params: MoeRouterParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "moe_router_topk")?;
    cmd.dispatch(
        dev,
        pipe,
        &[logits, bias, out_indices, out_weights],
        push_bytes(&params),
        [1, 1, 1],
        [1, 1, 1],
        Some("moe_router_topk"),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_combine(
    dev: &MetalDevice,
    reg: &mut PipelineRegistry,
    cmd: &mut CommandRecorder,
    expert_outs: BufferSlice,
    weights: BufferSlice,
    shared_out: BufferSlice,
    shared_gate: BufferSlice,
    dst: BufferSlice,
    params: MoeCombineParams,
) -> Result<(), MetalError> {
    let pipe = reg.get(dev, "moe_combine")?;
    cmd.dispatch(
        dev,
        pipe,
        &[expert_outs, weights, shared_out, shared_gate, dst],
        push_bytes(&params),
        [u64::from(params.hidden).div_ceil(128), 1, 1],
        [128, 1, 1],
        Some("moe_combine"),
    )
}
