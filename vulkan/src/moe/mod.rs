//! Routed mixture-of-experts FFN on Vulkan.
//!
//! The router projection and every expert matvec/GEMM run on the device with
//! the same kernels as the dense path, so every weight format the dense path
//! reads works for experts too. The top-k selection runs on the host through
//! the shared `mantle_ops` selector: it is the contract every backend must
//! match bit for bit (tie-break, bias-only ranking, renormalisation), and the
//! device cannot choose which expert weights a dispatch binds, so the chosen
//! ids have to reach the host before the experts are recorded. Each routed
//! layer therefore ends one submission and starts another.

mod ew;
mod load;
mod run;

use mantle_engine::RouterScore;
use mantle_engine::runtime::{MoEActivation, MoELayer, StackedMat, StackedRows};

use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{DeviceBuffer, ModelTransfers};
use crate::model::resident::DeviceWeight;
use crate::pipeline::PipelineRegistry;

pub(crate) use load::upload_moe;
pub(crate) use run::{MoeCtx, run_moe};

/// How an expert's gate and up projections are stored.
pub(crate) enum ExpertProj {
    /// One `[2 * width, hidden]` matrix with the gate and up rows ordered by `rows`.
    Fused {
        gate_up: DeviceWeight,
        rows: StackedRows,
    },
    Split {
        gate: DeviceWeight,
        up: DeviceWeight,
    },
}

pub(crate) struct DeviceExpert {
    pub proj: ExpertProj,
    pub down: DeviceWeight,
    pub width: usize,
}

pub(crate) struct DeviceSharedExpert {
    pub expert: DeviceExpert,
    pub output_gate: Option<DeviceWeight>,
}

pub(crate) struct DeviceMoe {
    pub router: DeviceWeight,
    pub bias: Vec<f32>,
    pub shared: Option<DeviceSharedExpert>,
    pub experts: Vec<DeviceExpert>,
    pub activation: MoEActivation,
    pub router_score: RouterScore,
    pub top_k: usize,
    pub route_scale: f32,
    pub norm_eps: f32,
}

/// Device buffers shared by every routed layer; sized for the widest block.
pub(crate) struct MoeScratch {
    pub logits: DeviceBuffer,
    pub table: DeviceBuffer,
    pub xe: DeviceBuffer,
    pub gate_up: DeviceBuffer,
    pub up: DeviceBuffer,
    pub act: DeviceBuffer,
    pub y: DeviceBuffer,
    pub shared_gate: DeviceBuffer,
    pub act_q: DeviceBuffer,
    pub act_s: DeviceBuffer,
}

/// Row counts the scratch buffers must hold.
#[derive(Clone, Copy, Default)]
struct MoeDims {
    experts: usize,
    top_k: usize,
    width: usize,
}

fn dims(instance: &mantle_engine::runtime::Instance) -> Option<MoeDims> {
    let mut found = false;
    let mut d = MoeDims::default();
    for block in instance.layers.iter().filter_map(|l| l.moe.as_ref()) {
        found = true;
        d.experts = d.experts.max(block.experts.len());
        d.top_k = d.top_k.max(block.top_k);
        d.width = d
            .width
            .max(mantle_engine::forward::moe_scratch_widths(block).0);
    }
    found.then_some(d)
}

const F32: usize = size_of::<f32>();

/// Bytes `MoeScratch::new` allocates for `instance`, or zero without routed layers.
pub(crate) fn planned_scratch_bytes(instance: &mantle_engine::runtime::Instance) -> usize {
    let Some(d) = dims(instance) else { return 0 };
    let chunk = crate::model::PREFILL_CHUNK;
    let hidden = instance.config.embedding_length;
    F32 * chunk * (d.experts + hidden * 2 + d.width * 4 + 1)
        + F32 * chunk * d.top_k * 2
        + hidden.max(d.width).next_multiple_of(32)
        + hidden.max(d.width).div_ceil(32) * F32
}

impl MoeScratch {
    pub(crate) fn new(
        dev: &VulkanDevice,
        transfers: &ModelTransfers,
        instance: &mantle_engine::runtime::Instance,
    ) -> Result<Option<Self>, VulkanError> {
        let Some(d) = dims(instance) else {
            return Ok(None);
        };
        let chunk = crate::model::PREFILL_CHUNK;
        let hidden = instance.config.embedding_length;
        let buf = |bytes: usize| DeviceBuffer::new_device_local(dev, bytes.max(16) as u64);
        let cols = hidden.max(d.width).next_multiple_of(32);
        Ok(Some(Self {
            logits: transfers.alloc_io(dev, (F32 * chunk * d.experts) as u64)?,
            table: transfers.alloc_io(dev, (F32 * chunk * d.top_k * 2) as u64)?,
            xe: buf(F32 * chunk * hidden)?,
            gate_up: buf(F32 * chunk * d.width * 2)?,
            up: buf(F32 * chunk * d.width)?,
            act: buf(F32 * chunk * d.width)?,
            y: buf(F32 * chunk * hidden)?,
            shared_gate: buf(F32 * chunk)?,
            act_q: buf(cols)?,
            act_s: buf(cols.div_ceil(32) * F32)?,
        }))
    }

    pub(crate) fn destroy(&mut self, dev: &VulkanDevice) {
        for b in [
            &mut self.logits,
            &mut self.table,
            &mut self.xe,
            &mut self.gate_up,
            &mut self.up,
            &mut self.act,
            &mut self.y,
            &mut self.shared_gate,
            &mut self.act_q,
            &mut self.act_s,
        ] {
            b.destroy(dev);
        }
    }
}

/// Registers the routed-block pipelines.
pub(crate) fn register(dev: &VulkanDevice, reg: &mut PipelineRegistry) -> Result<(), VulkanError> {
    ew::register(dev, reg)
}

/// Weights the generic accounting walks: the router, shared expert and any
/// per-expert triples. Stacked tensors are accounted by [`stacked_planned`].
pub(crate) fn plain_weights(block: &MoELayer) -> Vec<&mantle_engine::runtime::Weight> {
    let mut out = vec![&block.router];
    if let Some(s) = &block.shared {
        out.extend([&s.up, &s.gate, &s.down]);
        out.extend(s.output_gate.as_ref());
    }
    if let mantle_engine::runtime::MoEExperts::Separate(list) = &block.experts {
        for e in list {
            out.extend([&e.up, &e.gate, &e.down]);
        }
    }
    out
}

/// `(bytes, widest trellis column count)` of a block's stacked expert tensors.
pub(crate) fn stacked_planned(block: &MoELayer) -> (usize, usize) {
    let mantle_engine::runtime::MoEExperts::Stacked(s) = &block.experts else {
        return (0, 0);
    };
    let mut tc_cols = 0;
    let mut bytes = 0;
    for m in [&s.gate_up, &s.down] {
        bytes += m.raw().len();
        if m.dtype().is_tc() {
            tc_cols = tc_cols.max(m.cols());
        }
    }
    (bytes, tc_cols)
}

/// The stacked matrix behind a dense or row-coded stack, `None` for native blocks.
pub(crate) fn stacked_mat(m: &StackedMat) -> Option<&mantle_engine::model::Mat> {
    match m {
        StackedMat::Dense(mat) | StackedMat::Quant(mat) => Some(mat),
        StackedMat::Native(_) => None,
    }
}
