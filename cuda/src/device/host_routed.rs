//! Routed MoE FFNs whose experts run on the host, overlapped with device work.

use super::*;

pub(super) fn ensure_pinned_batch_buffers(
    cuda: &Cuda,
    xs: &mut Option<PinnedBuffer>,
    ys: &mut Option<PinnedBuffer>,
    h2d_event: Option<&StreamEvent>,
    h2d_pending: &mut bool,
    elems: usize,
) -> Result<(), CudaError> {
    let need_grow =
        xs.as_ref().is_none_or(|b| b.len() < elems) || ys.as_ref().is_none_or(|b| b.len() < elems);
    if need_grow {
        if *h2d_pending {
            if let Some(event) = h2d_event {
                event.synchronize()?;
            }
            *h2d_pending = false;
        }
        *xs = Some(cuda.alloc_pinned_f32(elems)?);
        *ys = Some(cuda.alloc_pinned_f32(elems)?);
    }
    Ok(())
}

/// A routed (mixture-of-experts) FFN whose router and experts stay in host
/// memory, mapped from the container, and run through the engine's
/// [`moe_block`] on the CPU.
///
/// Transfers stage through page-locked host memory ([`PinnedBuffer`]). When the
/// layer has an eligible shared expert that fits the VRAM budget, the shared
/// expert stays resident on the device (`gpu_shared`) and executes concurrently
/// on the GPU stream while the CPU evaluates the routed experts, then the two
/// outputs are summed on the device.
pub(super) struct HostRoutedFfn {
    pub(super) block: MoELayer,
    pub(super) hidden: usize,
    pub(super) gpu_router: Option<DeviceHostRouter>,
    pub(super) gpu_shared: Option<DeviceSharedFfn>,
    pub(super) routed_out: Option<DeviceBuffer>,
    pub(super) pinned_in: PinnedBuffer,
    pub(super) pinned_out: PinnedBuffer,
    pub(super) batch_xs: Option<PinnedBuffer>,
    pub(super) batch_ys: Option<PinnedBuffer>,
    pub(super) d2h_event: StreamEvent,
    pub(super) h2d_event: StreamEvent,
    pub(super) h2d_pending: bool,
    pub(super) logits: Vec<f32>,
    pub(super) indices: Vec<usize>,
    pub(super) weights: Vec<f32>,
    pub(super) gate_up: Vec<f32>,
    pub(super) act: Vec<f32>,
    pub(super) expert_out: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) quant_q16: Vec<i16>,
    pub(super) quant_scales: Vec<f32>,
}

impl Drop for HostRoutedFfn {
    fn drop(&mut self) {
        if self.h2d_pending {
            let _ = self.h2d_event.synchronize();
            self.h2d_pending = false;
        }
    }
}

impl HostRoutedFfn {
    pub(super) fn new(
        cuda: &Cuda,
        mut block: MoELayer,
        hidden: usize,
        router_on_device: bool,
        shared_on_device: bool,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let gpu_router = if router_on_device {
            Some(DeviceHostRouter::from_moe(cuda, &block, hidden)?)
        } else {
            None
        };
        let (gpu_shared, routed_out) = if shared_on_device {
            let shared = block.shared.take().ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "shared expert requested on device but absent from layer",
                )
            })?;
            (
                Some(DeviceSharedFfn::from_shared(cuda, &shared, hidden, cache)?),
                Some(cuda.alloc_f32(hidden)?),
            )
        } else {
            (None, None)
        };
        let (intermediate, gate_up_len) = moe_scratch_widths(&block);
        // Every matrix the block reads has `hidden` or `intermediate` columns,
        // so this many 32-element activation blocks covers the widest.
        let quant_blocks = hidden.max(intermediate).div_ceil(32).max(1);
        let experts = block.experts.len();
        let top_k = block.top_k;
        let pinned_in_words = if gpu_router.is_some() {
            hidden + 2 * top_k
        } else {
            hidden
        };
        Ok(Self {
            hidden,
            gpu_router,
            gpu_shared,
            routed_out,
            pinned_in: cuda.alloc_pinned_f32(pinned_in_words)?,
            pinned_out: cuda.alloc_pinned_f32(hidden)?,
            batch_xs: None,
            batch_ys: None,
            d2h_event: StreamEvent::new(cuda)?,
            h2d_event: StreamEvent::new(cuda)?,
            h2d_pending: false,
            logits: vec![0.0; experts],
            indices: vec![0; top_k],
            weights: vec![0.0; top_k],
            gate_up: vec![0.0; gate_up_len],
            act: vec![0.0; intermediate],
            expert_out: vec![0.0; hidden],
            up: vec![0.0; intermediate],
            gate: vec![0.0; intermediate],
            quant_q16: vec![0; quant_blocks * 32],
            quant_scales: vec![0.0; quant_blocks],
            block,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.gpu_router
            .as_ref()
            .map_or(0, DeviceHostRouter::aux_byte_len)
            + self
                .gpu_shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + self.routed_out.as_ref().map_or(0, DeviceBuffer::byte_len)
    }

    /// Runs the block on `norm` (the layer's normed input, on the device) and
    /// writes its output into `proj` (host-only shared expert path).
    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, None, norm, proj)
    }

    /// Runs the block on `norm` and writes its output into `proj`, overlapping
    /// the GPU-resident shared expert with CPU routed experts when resident.
    pub(super) fn run_with_shared(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, Some((blas, mode)), norm, proj)
    }

    pub(super) fn run_inner(
        &mut self,
        cuda: &Cuda,
        shared_ctx: Option<(&Blas, Int8Decode)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        use mantle_engine::profile::host_moe;
        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        norm.download_f32_into_pinned(cuda, &mut self.pinned_in, self.hidden)?;
        let blas_opt = shared_ctx.map(|(blas, _)| blas);
        let routed_on_gpu = if let Some(router) = &mut self.gpu_router
            && router.can_run(blas_opt)
        {
            router.run_and_stage(cuda, blas_opt, norm, &mut self.pinned_in, self.hidden)?;
            true
        } else {
            false
        };
        self.d2h_event.record(cuda)?;
        let has_gpu_shared = if let Some(shared) = &mut self.gpu_shared {
            let (blas, mode) = shared_ctx.ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "GPU shared expert requires cuBLAS context",
                )
            })?;
            shared.run(cuda, blas, mode, norm, proj, None)?;
            true
        } else {
            false
        };
        drop(d2h_enq);
        mantle_kernels::parallel::prewake_moe_pool();
        // Wait only for the D2H copies (`norm` + device routing selection); GPU
        // shared expert continues concurrently on the stream while CPU computes
        // routed experts.
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            self.d2h_event.synchronize()?;
        }
        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let pinned_in = self.pinned_in.as_slice();
        if routed_on_gpu {
            let top_k = self.block.top_k;
            let experts = self.block.experts.len();
            let staged_weights = &pinned_in[self.hidden..self.hidden + top_k];
            let staged_indices = &pinned_in[self.hidden + top_k..self.hidden + 2 * top_k];
            for slot in 0..top_k {
                let raw_idx = staged_indices[slot].to_bits() as i32;
                let w = staged_weights[slot];
                if raw_idx >= 0 && (raw_idx as usize) < experts && w != 0.0 {
                    self.indices[slot] = raw_idx as usize;
                    self.weights[slot] = w;
                } else {
                    self.indices[slot] = 0;
                    self.weights[slot] = 0.0;
                }
            }
        }
        let mut scratch = MoeScratch {
            logits: &mut self.logits,
            indices: &mut self.indices,
            weights: &mut self.weights,
            out: self.pinned_out.as_mut_slice(),
            gate_up: &mut self.gate_up,
            act: &mut self.act,
            expert_out: &mut self.expert_out,
            up: &mut self.up,
            gate: &mut self.gate,
        };
        let x = &pinned_in[..self.hidden];
        let res = if routed_on_gpu {
            moe_block_prerouted(
                &self.block,
                self.hidden,
                x,
                &mut self.quant_q16,
                &mut self.quant_scales,
                &mut scratch,
            )
        } else {
            moe_block(
                &self.block,
                self.hidden,
                x,
                &mut self.quant_q16,
                &mut self.quant_scales,
                &mut scratch,
            )
        };
        res.map_err(|error| DeviceError::Shape {
            tensor: "host routed FFN".to_string(),
            message: error.to_string(),
        })?;
        let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
        if has_gpu_shared {
            let routed_out = self
                .routed_out
                .as_ref()
                .ok_or_else(|| shape("host routed FFN", "missing device routed_out buffer"))?;
            routed_out.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
            self.h2d_event.record(cuda)?;
            self.h2d_pending = true;
            add_vectors_n(cuda, proj, routed_out, self.hidden)?;
        } else {
            proj.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
            self.h2d_event.record(cuda)?;
            self.h2d_pending = true;
        }
        Ok(())
    }

    /// Runs the routed block across `n` contiguous hidden rows on the CPU using
    /// expert-grouped [`moe_block_seq`] and uploads the result back to `proj`.
    pub(super) fn run_batch(
        &mut self,
        cuda: &Cuda,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        self.run_batch_inner(cuda, None, norm, proj, n)
    }

    /// Runs the routed block across `n` rows, overlapping the batched GPU
    /// shared expert with CPU `moe_block_seq` when resident.
    pub(super) fn run_batch_with_shared(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        self.run_batch_inner(gemm.cuda, Some((gemm, moe_scratch)), norm, proj, n)
    }

    pub(super) fn run_batch_inner(
        &mut self,
        cuda: &Cuda,
        mut shared_ctx: Option<(&prefill::Gemm, &mut MoeBatchScratch)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        let elems = n * self.hidden;
        if self.gpu_shared.is_some() && shared_ctx.is_none() {
            return Err(shape(
                "host routed FFN",
                "GPU shared expert batch requires GEMM context",
            ));
        }
        let (batch_xs, batch_ys, h2d_event, h2d_pending, shared_runner) = match &mut shared_ctx {
            Some((gemm, moe_scratch)) => {
                if moe_scratch.host_h2d_event.is_none() {
                    moe_scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
                }
                if self.gpu_shared.is_some()
                    && moe_scratch
                        .host_routed_out
                        .as_ref()
                        .is_none_or(|b| b.len() < elems)
                {
                    if moe_scratch.host_h2d_pending {
                        if let Some(event) = &moe_scratch.host_h2d_event {
                            event.synchronize()?;
                        }
                        moe_scratch.host_h2d_pending = false;
                    }
                    moe_scratch.host_routed_out = Some(cuda.alloc_f32(elems)?);
                }
                (
                    &mut moe_scratch.host_batch_xs,
                    &mut moe_scratch.host_batch_ys,
                    moe_scratch
                        .host_h2d_event
                        .as_ref()
                        .expect("host_h2d_event allocated"),
                    &mut moe_scratch.host_h2d_pending,
                    Some((*gemm, &mut moe_scratch.shared, &moe_scratch.host_routed_out)),
                )
            }
            None => (
                &mut self.batch_xs,
                &mut self.batch_ys,
                &self.h2d_event,
                &mut self.h2d_pending,
                None,
            ),
        };
        ensure_pinned_batch_buffers(
            cuda,
            batch_xs,
            batch_ys,
            Some(h2d_event),
            h2d_pending,
            elems,
        )?;
        let xs_buf = batch_xs.as_mut().expect("batch_xs allocated");
        norm.download_f32_into_pinned(cuda, xs_buf, elems)?;
        self.d2h_event.record(cuda)?;
        let mut routed_out_dev: Option<&DeviceBuffer> = None;
        if let (Some(shared), Some((gemm, shared_scratch, host_routed_out))) =
            (&mut self.gpu_shared, shared_runner)
        {
            shared.run_batch(gemm, shared_scratch, norm, proj, n)?;
            routed_out_dev = host_routed_out.as_ref();
        }
        // Wait only for the D2H copy of `norm`; GPU shared expert continues
        // concurrently on the stream while CPU computes routed experts.
        self.d2h_event.synchronize()?;
        let xs = &batch_xs.as_ref().expect("batch_xs allocated").as_slice()[..elems];
        let ys = &mut batch_ys
            .as_mut()
            .expect("batch_ys allocated")
            .as_mut_slice()[..elems];
        moe_block_seq(&self.block, self.hidden, xs, ys).map_err(|error| DeviceError::Shape {
            tensor: "host routed FFN".to_string(),
            message: error.to_string(),
        })?;
        let ys_buf = batch_ys.as_ref().expect("batch_ys allocated");
        if let Some(routed_out) = routed_out_dev {
            routed_out.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
            add_vectors_n(cuda, proj, routed_out, elems)?;
        } else {
            proj.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
        }
        Ok(())
    }
}
