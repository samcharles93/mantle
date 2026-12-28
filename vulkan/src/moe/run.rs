//! Recording one routed block: router, host top-k, then per-expert FFNs.

use mantle_engine::{MAX_TOP_K, select_routed_experts};

use super::ew::{GateUp, gated_act, gather_rows, scatter_add_rows};
use super::{DeviceExpert, DeviceMoe, ExpertProj, MoeScratch};
use crate::cmd::CommandRecorder;
use crate::context::VulkanDevice;
use crate::error::VulkanError;
use crate::memory::{BufferSlice, ModelTransfers};
use crate::model::resident::DeviceWeight;
use crate::ops::elementwise::{add_scaled, attn_gate_mul};
use crate::ops::matmul::{dispatch_gemm, dispatch_gemv, quantize_act_q8};
use crate::pipeline::PipelineRegistry;

/// Everything a routed block needs to record and submit work.
pub(crate) struct MoeCtx<'a> {
    pub dev: &'a VulkanDevice,
    pub reg: &'a PipelineRegistry,
    pub cmd: &'a mut CommandRecorder,
    pub staging: &'a ModelTransfers,
    pub scratch: &'a MoeScratch,
}

impl MoeCtx<'_> {
    fn linear(
        &mut self,
        w: &DeviceWeight,
        x: BufferSlice,
        dst: BufferSlice,
        m: u32,
        label: &'static str,
    ) -> Result<(), VulkanError> {
        if m > 1 {
            return dispatch_gemm(
                self.dev,
                self.reg,
                self.cmd,
                w.slice,
                &w.meta,
                x,
                dst,
                m,
                false,
                Some(label),
            );
        }
        if w.meta.needs_q8() {
            quantize_act_q8(
                self.dev,
                self.reg,
                self.cmd,
                x,
                self.scratch.act_q.as_slice(),
                self.scratch.act_s.as_slice(),
                1,
                w.meta.cols,
                0,
                Some("moe_quantize_act"),
            )?;
            self.cmd.barrier(self.dev);
        }
        dispatch_gemv(
            self.dev,
            self.reg,
            self.cmd,
            w.slice,
            &w.meta,
            x,
            self.scratch.act_q.as_slice(),
            self.scratch.act_s.as_slice(),
            dst,
            false,
            Some(label),
        )
    }

    /// `y = down(activation(gate(x), up(x)))` for `n` rows of `x`.
    fn expert(
        &mut self,
        e: &DeviceExpert,
        moe: &DeviceMoe,
        x: BufferSlice,
        y: BufferSlice,
        n: usize,
    ) -> Result<(), VulkanError> {
        let s = self.scratch;
        let (gate_up, up, act) = (s.gate_up.as_slice(), s.up.as_slice(), s.act.as_slice());
        let m = n as u32;
        let source = match &e.proj {
            ExpertProj::Fused { gate_up: w, rows } => {
                self.linear(w, x, gate_up, m, "moe_gate_up")?;
                GateUp::Fused(*rows)
            }
            ExpertProj::Split { gate, up: up_w } => {
                self.linear(gate, x, gate_up, m, "moe_gate")?;
                if m == 1 && gate.meta.needs_q8() && up_w.meta.needs_q8() {
                    // The next projection rewrites the same activation scratch.
                    self.cmd.barrier(self.dev);
                }
                self.linear(up_w, x, up, m, "moe_up")?;
                GateUp::Split
            }
        };
        self.cmd.barrier(self.dev);
        gated_act(
            self.dev,
            self.reg,
            self.cmd,
            gate_up,
            up,
            act,
            n,
            e.width,
            source,
            moe.activation,
        )?;
        self.cmd.barrier(self.dev);
        self.linear(&e.down, act, y, m, "moe_down")
    }
}

/// Routed experts and weights per token, as ascending `(token, weight)` lists.
fn select(
    moe: &DeviceMoe,
    logits: &[f32],
    batch: usize,
) -> Result<Vec<Vec<(u32, f32)>>, VulkanError> {
    let experts = moe.experts.len();
    let mut per_expert = vec![Vec::new(); experts];
    let mut ids = [0usize; MAX_TOP_K];
    let mut weights = [0.0f32; MAX_TOP_K];
    for token in 0..batch {
        select_routed_experts(
            &logits[token * experts..(token + 1) * experts],
            &moe.bias,
            moe.top_k,
            moe.route_scale,
            moe.norm_eps,
            moe.router_score,
            &mut ids[..moe.top_k],
            &mut weights[..moe.top_k],
        )
        .map_err(VulkanError::Vulkan)?;
        for (&id, &w) in ids[..moe.top_k].iter().zip(&weights) {
            if w != 0.0 && id < experts {
                per_expert[id].push((token as u32, w));
            }
        }
    }
    Ok(per_expert)
}

/// Runs the block over `batch` rows of `x` (normalised hidden states) and
/// writes the combined output into `out`. Ends the current submission to read
/// the router logits and leaves a new recording open.
pub(crate) fn run_moe(
    ctx: &mut MoeCtx<'_>,
    moe: &DeviceMoe,
    x: BufferSlice,
    out: BufferSlice,
    batch: usize,
    hidden: usize,
) -> Result<(), VulkanError> {
    let experts = moe.experts.len();
    let s = ctx.scratch;
    let logits = s
        .logits
        .as_slice()
        .subslice(0, (batch * experts * 4) as u64)?;
    ctx.linear(&moe.router, x, logits, batch as u32, "moe_router")?;
    let mut host = vec![0.0f32; batch * experts];
    ctx.staging.readback_logits(
        ctx.dev,
        ctx.cmd,
        &s.logits,
        host.len(),
        std::slice::from_mut(&mut host),
    )?;
    let per_expert = select(moe, &host, batch)?;
    let mut offsets = Vec::new();
    if batch > 1 {
        // Upload all token ids and weights once, before recording expert work.
        let mut words = Vec::with_capacity(2 * batch * moe.top_k);
        for list in &per_expert {
            offsets.push(words.len());
            words.extend(list.iter().map(|&(t, _)| t));
            words.extend(list.iter().map(|&(_, w)| w.to_bits()));
        }
        if words.is_empty() {
            ctx.cmd.begin(ctx.dev)?;
        } else {
            ctx.staging
                .begin_tokens(ctx.dev, ctx.cmd, &s.table, &words)?;
        }
    } else {
        ctx.cmd.begin(ctx.dev)?;
    }

    let out = out.subslice(0, (batch * hidden * 4) as u64)?;
    let y = s.y.as_slice();
    if let Some(shared) = &moe.shared {
        ctx.expert(&shared.expert, moe, x, out, batch)?;
        ctx.cmd.barrier(ctx.dev);
        if let Some(gate) = &shared.output_gate {
            let g = s.shared_gate.as_slice();
            ctx.linear(gate, x, g, batch as u32, "moe_shared_gate")?;
            ctx.cmd.barrier(ctx.dev);
            attn_gate_mul(
                ctx.dev,
                ctx.reg,
                ctx.cmd,
                g,
                out,
                (batch * hidden) as u32,
                hidden as u32,
                Some("moe_shared_scale"),
            )?;
            ctx.cmd.barrier(ctx.dev);
        }
    } else {
        ctx.cmd.fill_buffer(ctx.dev, out, 0);
        ctx.cmd.transfer_to_compute_barrier(ctx.dev);
    }

    if batch == 1 {
        for (id, list) in per_expert.iter().enumerate() {
            let Some(&(_, w)) = list.first() else {
                continue;
            };
            ctx.expert(&moe.experts[id], moe, x, y, 1)?;
            ctx.cmd.barrier(ctx.dev);
            add_scaled(
                ctx.dev,
                ctx.reg,
                ctx.cmd,
                out,
                y,
                out,
                hidden as u32,
                w,
                Some("moe_axpy"),
            )?;
            ctx.cmd.barrier(ctx.dev);
        }
        return Ok(());
    }

    let (table, xe) = (s.table.as_slice(), s.xe.as_slice());
    for (id, list) in per_expert.iter().enumerate() {
        let n = list.len();
        if n == 0 {
            continue;
        }
        gather_rows(
            ctx.dev,
            ctx.reg,
            ctx.cmd,
            x,
            table,
            offsets[id],
            xe,
            n,
            hidden,
        )?;
        ctx.cmd.barrier(ctx.dev);
        ctx.expert(&moe.experts[id], moe, xe, y, n)?;
        ctx.cmd.barrier(ctx.dev);
        scatter_add_rows(
            ctx.dev,
            ctx.reg,
            ctx.cmd,
            y,
            table,
            offsets[id],
            out,
            n,
            hidden,
        )?;
        ctx.cmd.barrier(ctx.dev);
    }
    Ok(())
}
