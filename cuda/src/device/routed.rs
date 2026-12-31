//! On-device routed MoE FFNs, shared experts and the device-side router for host experts.

use super::*;

/// Uploads a router weight matrix (decoded to f32 for cuBLAS GEMV) and optional
/// selection bias vector to the device.
pub(super) fn router_is_bf16(moe: &MoELayer, experts: usize, hidden: usize) -> bool {
    matches!(
        &moe.router,
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. }
            if mat.dtype == ModelDType::BF16
                && mat.rows >= experts
                && mat.cols == hidden
                && mat.raw().len() >= experts * hidden * 2
    )
}

pub(super) fn router_planned_bytes(moe: &MoELayer, experts: usize, hidden: usize) -> usize {
    experts
        * hidden
        * if router_is_bf16(moe, experts, hidden) {
            2
        } else {
            4
        }
}

pub(super) fn upload_router_and_bias(
    cuda: &Cuda,
    moe: &MoELayer,
    experts: usize,
    hidden: usize,
) -> Result<(DeviceBuffer, Option<DeviceBuffer>, usize), DeviceError> {
    let router = if router_is_bf16(moe, experts, hidden) {
        let (Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. }) = &moe.router else {
            return Err(unsupported("expected dense bf16 router"));
        };
        let buf = cuda.alloc_bf16(experts * hidden)?;
        buf.upload_bytes(cuda, &mat.raw()[..experts * hidden * 2])?;
        buf
    } else {
        let mut router_f32 = vec![0.0f32; experts * hidden];
        let mut row = Vec::with_capacity(hidden);
        for expert in 0..experts {
            host_embedding_row(&moe.router, expert as u32, &mut row)?;
            router_f32[expert * hidden..(expert + 1) * hidden].copy_from_slice(&row);
        }
        cuda.alloc_from(&router_f32)?
    };
    let (bias, bias_len) = if moe.expert_bias.is_empty() {
        (None, 0)
    } else {
        let len = moe.expert_bias.len();
        (Some(upload_values(cuda, &moe.expert_bias)?), len)
    };
    Ok((router, bias, bias_len))
}

pub(super) fn routed_activation(activation: MoEActivation) -> RoutedActivation {
    match activation {
        MoEActivation::Silu => RoutedActivation::Silu,
        MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } => {
            RoutedActivation::SoftcappedSwiglu { gate_cap, up_cap }
        }
    }
}

/// Always-on shared expert inside an on-device MoE block.
pub(super) struct DeviceSharedFfn {
    pub(super) up: Resident,
    pub(super) gate: Resident,
    pub(super) down: Resident,
    pub(super) hidden: usize,
    pub(super) width: usize,
    pub(super) output_gate: Option<(String, DeviceBuffer)>,
    pub(super) up_out: DeviceBuffer,
    pub(super) gate_out: DeviceBuffer,
    pub(super) act_out: DeviceBuffer,
    pub(super) bf16_act: DeviceBuffer,
    pub(super) x_quant: DeviceBuffer,
    pub(super) x_scale: DeviceBuffer,
}

impl DeviceSharedFfn {
    pub(super) fn from_shared(
        cuda: &Cuda,
        shared: &MoEShared,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let width = shared.intermediate;
        let up = upload_weight(cuda, &shared.up, cache)?;
        let gate = upload_weight(cuda, &shared.gate, cache)?;
        let down = upload_weight(cuda, &shared.down, cache)?;
        let output_gate = match &shared.output_gate {
            Some(weight) => {
                let mut row = Vec::with_capacity(hidden);
                host_embedding_row(weight, 0, &mut row)?;
                Some((weight.name().to_owned(), cuda.alloc_from(&row)?))
            }
            None => None,
        };
        let max_w = hidden.max(width);
        let max_blocks = max_w.div_ceil(32).max(1);
        Ok(Self {
            up,
            gate,
            down,
            hidden,
            width,
            output_gate,
            up_out: cuda.alloc_f32(width)?,
            gate_out: cuda.alloc_f32(width)?,
            act_out: cuda.alloc_f32(width)?,
            bf16_act: cuda.alloc_bf16(max_w)?,
            x_quant: cuda.alloc_i8(max_blocks * 32)?,
            x_scale: cuda.alloc_f32(max_blocks)?,
        })
    }

    pub(super) fn planned_aux_bytes(shared: &MoEShared, hidden: usize) -> (usize, usize) {
        let width = shared.intermediate;
        let max_w = hidden.max(width);
        let max_blocks = max_w.div_ceil(32).max(1);
        let gate_bytes = if shared.output_gate.is_some() {
            hidden * 4
        } else {
            0
        };
        let gate_tensors = usize::from(shared.output_gate.is_some());
        let bytes =
            gate_bytes + (3 * width * 4) + (max_w * 2) + (max_blocks * 32) + (max_blocks * 4);
        (bytes, 6 + gate_tensors)
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.output_gate
            .as_ref()
            .map_or(0, |(_, gate)| gate.byte_len())
            + self.up_out.byte_len()
            + self.gate_out.byte_len()
            + self.act_out.byte_len()
            + self.bf16_act.byte_len()
            + self.x_quant.byte_len()
            + self.x_scale.byte_len()
    }

    pub(super) fn is_cublas_free(&self, mode: Int8Decode, _has_pre_quant: bool) -> bool {
        let dp4a_ok = |w: &Resident, cols: usize| {
            quantised_width(w) == Some(cols)
                || super::decode::rht64_quantised_width(w) == Some(cols)
        };
        mode == Int8Decode::Fast
            && dp4a_ok(&self.up, self.hidden)
            && dp4a_ok(&self.gate, self.hidden)
            && dp4a_ok(&self.down, self.width)
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        self.run_with_prequant(cuda, blas, mode, input, out, pre_quant, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_prequant(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        pre_quant_rht64: bool,
    ) -> Result<(), DeviceError> {
        let up_gate_fused = {
            let mut pairs = [
                (&self.up, &mut self.up_out),
                (&self.gate, &mut self.gate_out),
            ];
            let up_rht64 = self
                .up
                .raw_table()
                .is_some_and(|(_, _, _, f)| f.wants_rht64());
            let gate_rht64 = self
                .gate
                .raw_table()
                .is_some_and(|(_, _, _, f)| f.wants_rht64());
            let matching_pre_quant = pre_quant.filter(|_| {
                if pre_quant_rht64 {
                    up_rht64 && gate_rht64
                } else {
                    !up_rht64 && !gate_rht64
                }
            });
            if let Some((xq, xs)) = matching_pre_quant {
                try_dp4a_group_with(cuda, mode, &mut pairs, xq, xs)?
            } else {
                try_dp4a_group(
                    cuda,
                    mode,
                    &mut pairs,
                    input,
                    &mut self.x_quant,
                    &mut self.x_scale,
                    None,
                )?
            }
        };
        if !up_gate_fused {
            matvec_selected(
                cuda,
                blas,
                mode,
                &self.up,
                &mut self.up_out,
                input,
                &mut self.bf16_act,
                &mut self.x_quant,
                &mut self.x_scale,
            )?;
            matvec_selected(
                cuda,
                blas,
                mode,
                &self.gate,
                &mut self.gate_out,
                input,
                &mut self.bf16_act,
                &mut self.x_quant,
                &mut self.x_scale,
            )?;
        }
        let fused_down_quant = (mode == Int8Decode::Fast
            && quantised_width(&self.down) == Some(self.width))
        .then_some(self.width);
        if fused_down_quant.is_some() {
            act_mul_quantize(
                cuda,
                GatedActivation::Silu,
                &mut self.act_out,
                &self.gate_out,
                &self.up_out,
                QuantTarget {
                    xq: &mut self.x_quant,
                    xs: &mut self.x_scale,
                    cols: self.width,
                },
                self.width,
            )?;
        } else {
            silu_mul_n(
                cuda,
                &mut self.act_out,
                &self.gate_out,
                &self.up_out,
                self.width,
            )?;
        }
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &self.down,
            out,
            &self.act_out,
            &mut self.bf16_act,
            &mut self.x_quant,
            &mut self.x_scale,
            fused_down_quant,
        )?;
        if let Some((_, gate_w)) = &self.output_gate {
            dot_sigmoid_scale_f32(cuda, out, gate_w, input, self.hidden)?;
        }
        Ok(())
    }

    pub(super) fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        scratch: &mut Option<SharedBatchScratch>,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let buf = SharedBatchScratch::ensure(
            scratch,
            gemm.cuda,
            n,
            self.width,
            self.hidden,
            self.output_gate.is_some(),
        )?;
        gemm.project(
            Op::GateUp,
            &mut buf.gemm,
            &self.up,
            input,
            &mut buf.up_out,
            n,
        )?;
        gemm.project_again(
            Op::GateUp,
            &mut buf.gemm,
            &self.gate,
            input,
            &mut buf.gate_out,
            n,
        )?;
        silu_mul_n(
            gemm.cuda,
            &mut buf.act_out,
            &buf.gate_out,
            &buf.up_out,
            n * self.width,
        )?;
        gemm.project(Op::Down, &mut buf.gemm, &self.down, &buf.act_out, out, n)?;
        if let (Some((_, gate_w)), Some(logits)) = (&self.output_gate, &mut buf.gate_logits) {
            gemm.blas.gemm_f32(
                logits,
                gate_w,
                input,
                GemmShape {
                    rows: 1,
                    n,
                    cols: self.hidden,
                    stride: self.hidden,
                },
            )?;
            scale_by_sigmoid_rows(gemm.cuda, out, logits, n, self.hidden)?;
        }
        Ok(())
    }
}

/// Prefill-scoped temporary scratch for batched [`DeviceSharedFfn`] execution.
pub(super) struct SharedBatchScratch {
    pub(super) up_out: DeviceBuffer,
    pub(super) gate_out: DeviceBuffer,
    pub(super) act_out: DeviceBuffer,
    pub(super) gate_logits: Option<DeviceBuffer>,
    pub(super) gemm: prefill::GemmScratch,
}

impl SharedBatchScratch {
    pub(super) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        cuda: &Cuda,
        n: usize,
        width: usize,
        hidden: usize,
        need_gate_logits: bool,
    ) -> Result<&'a mut Self, CudaError> {
        let widest = hidden.max(width);
        let blocks = widest.div_ceil(32).max(1);
        let fits = slot.as_ref().is_some_and(|s| {
            s.up_out.len() >= n * width
                && s.gate_out.len() >= n * width
                && s.act_out.len() >= n * width
                && s.gemm.bf16.iter().any(|b| b.len() >= n * widest)
                && s.gemm.xq.len() >= n * blocks * 32
                && s.gemm.xsc.len() >= n * blocks
                && (!need_gate_logits || s.gate_logits.as_ref().is_some_and(|b| b.len() >= n))
        });
        if !fits {
            *slot = None;
            let gemm = prefill::GemmScratch {
                bf16: vec![cuda.alloc_bf16(n * widest)?],
                xq: cuda.alloc_i8(n * blocks * 32)?,
                xsc: cuda.alloc_f32(n * blocks)?,
                xq2: cuda.alloc_i8(n * blocks * 32)?,
                xsc2: cuda.alloc_f32(n * blocks)?,
                reuse: Default::default(),
            };
            let gate_logits = if need_gate_logits {
                Some(cuda.alloc_f32(n)?)
            } else {
                None
            };
            *slot = Some(Self {
                up_out: cuda.alloc_f32(n * width)?,
                gate_out: cuda.alloc_f32(n * width)?,
                act_out: cuda.alloc_f32(n * width)?,
                gate_logits,
                gemm,
            });
        }
        Ok(slot.as_mut().expect("shared batch scratch allocated"))
    }
}

/// Prefill-scoped temporary scratch reused across MoE layers in one prefill.
///
/// Initialises empty (zero device bytes) and drops when the prefill batch ends,
/// keeping load-time residency budgets unchanged.
#[derive(Default)]
pub(super) struct MoeBatchScratch {
    pub(super) table: TableRoutedBatchScratch,
    pub(super) native: NativeRoutedBatchScratch,
    pub(super) shared: Option<SharedBatchScratch>,
    pub(super) host_routed_out: Option<DeviceBuffer>,
    pub(super) host_batch_xs: Option<PinnedBuffer>,
    pub(super) host_batch_ys: Option<PinnedBuffer>,
    pub(super) host_h2d_event: Option<StreamEvent>,
    pub(super) host_h2d_pending: bool,
}

impl MoeBatchScratch {
    /// Pre-allocates worst-case MoE batch scratch across `model.layers` for `n`
    /// rows so VRAM budgeting happens during batch-size probing instead of
    /// failing lazily inside `prefill_batched` / `prefill_looped`.
    ///
    /// When `allow_stream` is `false` (verify or decode batches that never
    /// stream host experts through the ping-pong arena), the 64 MiB
    /// `TablePrefillArena` is skipped completely.
    pub(super) fn preallocate(
        cuda: &Cuda,
        model: &DeviceModel,
        n: usize,
        allow_stream: bool,
    ) -> Result<Self, CudaError> {
        let mut shared_shape: Option<(usize, usize, bool)> = None;
        let mut host_routed_hidden: Option<usize> = None;
        let mut table_shape: Option<(usize, usize, usize, usize)> = None;
        let mut native_shape: Option<(usize, usize, usize, usize)> = None;
        let mut has_device_table = false;
        let mut arena_spec: Option<(usize, usize)> = None;
        let mut arena_layers: Vec<(usize, usize)> = Vec::new();

        let record_shared = |acc: &mut Option<(usize, usize, bool)>, s: &DeviceSharedFfn| {
            let need_gate = s.output_gate.is_some();
            *acc = Some(match *acc {
                Some((w, h, g)) => (w.max(s.width), h.max(s.hidden), g || need_gate),
                None => (s.width, s.hidden, need_gate),
            });
        };
        let record_moe = |acc: &mut Option<(usize, usize, usize, usize)>,
                          shape: (usize, usize, usize, usize)| {
            *acc = Some(match *acc {
                Some((e, k, w, h)) => (
                    e.max(shape.0),
                    k.max(shape.1),
                    w.max(shape.2),
                    h.max(shape.3),
                ),
                None => shape,
            });
        };

        for layer in &model.layers {
            match &layer.ffn {
                DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
                DeviceFfn::HostRouted(host) => {
                    if let Some(shared) = &host.gpu_shared {
                        record_shared(&mut shared_shape, shared);
                        host_routed_hidden =
                            Some(host_routed_hidden.map_or(host.hidden, |h| h.max(host.hidden)));
                    }
                    if allow_stream {
                        if let Some((experts, top_k, width, hidden, single_expert_bytes)) =
                            host.arena_stream_info()
                            && !host
                                .prefers_host_only_batch(n, crate::moe::DEFAULT_ARENA_BANK_BYTES)
                        {
                            record_moe(&mut table_shape, (experts, top_k, width, hidden));
                            arena_spec = Some(match arena_spec {
                                Some((e, b)) => (e.max(experts), b.max(single_expert_bytes)),
                                None => (experts, single_expert_bytes),
                            });
                            arena_layers.push((experts, single_expert_bytes));
                        }
                    } else if let Some(pool) = host.pool.as_ref() {
                        let layout = pool.table.layout();
                        record_moe(
                            &mut table_shape,
                            (
                                layout.experts(),
                                host.block.top_k,
                                layout.intermediate(),
                                layout.hidden(),
                            ),
                        );
                    }
                }
                DeviceFfn::DeviceRouted(routed) => match routed.as_ref() {
                    DeviceRoutedFfn::Table(table) => {
                        has_device_table = true;
                        if let Some(shared) = &table.shared {
                            record_shared(&mut shared_shape, shared);
                        }
                        record_moe(
                            &mut table_shape,
                            (
                                table.experts.experts(),
                                table.top_k,
                                table.experts.intermediate(),
                                table.experts.hidden(),
                            ),
                        );
                    }
                    DeviceRoutedFfn::Native(native) => {
                        if let Some(shared) = &native.shared {
                            record_shared(&mut shared_shape, shared);
                        }
                        record_moe(&mut native_shape, native.batch_shape());
                    }
                    DeviceRoutedFfn::ResidentSeparate(sep) => {
                        if let Some(shared) = &sep.shared {
                            record_shared(&mut shared_shape, shared);
                        }
                    }
                },
            }
        }

        let mut scratch = Self::default();
        if let Some((width, hidden, need_gate)) = shared_shape {
            SharedBatchScratch::ensure(&mut scratch.shared, cuda, n, width, hidden, need_gate)?;
        }
        if let Some(hidden) = host_routed_hidden {
            scratch.host_routed_out = Some(cuda.alloc_f32(n * hidden)?);
            scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
        }
        let mut max_arena_bank_cap = 1usize;
        if let Some((max_experts, max_single_expert_bytes)) = arena_spec {
            let bank_bytes =
                scratch
                    .table
                    .ensure_arena(cuda, max_experts, max_single_expert_bytes)?;
            for &(experts, single_expert_bytes) in &arena_layers {
                let bank_cap = (bank_bytes / single_expert_bytes.max(1)).clamp(1, experts);
                max_arena_bank_cap = max_arena_bank_cap.max(bank_cap);
            }
        }
        if let Some((experts, top_k, width, hidden)) = table_shape {
            if arena_spec.is_some() {
                scratch.table.ensure_pooled(
                    cuda,
                    n,
                    experts,
                    top_k,
                    width,
                    hidden,
                    max_arena_bank_cap,
                    has_device_table,
                    n > 2,
                )?;
            } else {
                scratch
                    .table
                    .ensure(cuda, n, experts, top_k, width, hidden)?;
            }
        }
        if let Some((experts, top_k, width, hidden)) = native_shape {
            scratch
                .native
                .ensure(cuda, n, experts, top_k, width, hidden)?;
        }
        Ok(scratch)
    }
}

impl Drop for MoeBatchScratch {
    fn drop(&mut self) {
        drop_pending_h2d(self.host_h2d_event.as_ref(), &mut self.host_h2d_pending);
    }
}

/// On-device level-table (`nq4` / `tq`) routed mixture-of-experts FFN.
pub(super) struct TableRoutedFfn {
    pub(super) router: DeviceBuffer,
    pub(super) bias: Option<DeviceBuffer>,
    pub(super) bias_len: usize,
    pub(super) experts: TableExpertLayout,
    pub(super) shared: Option<DeviceSharedFfn>,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
    pub(super) router_score: mantle_engine::RouterScore,
    pub(super) activation: RoutedActivation,
    pub(super) scratch: TableRoutedScratch,
}

pub(super) fn raw_table_mat(weight: &Weight) -> Result<&Mat, DeviceError> {
    match weight {
        Weight::QuantRaw { mat, .. } | Weight::Packed4 { mat, .. } => Ok(mat),
        _ => Err(unsupported(format!(
            "{}: on-device table MoE requires raw nq4/tq weights",
            weight.name()
        ))),
    }
}

impl TableRoutedFfn {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let experts = moe.experts.len();
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;
        let (experts_layout, intermediate) = match &moe.experts {
            MoEExperts::Separate(list) => {
                let mut gates = Vec::with_capacity(list.len());
                let mut ups = Vec::with_capacity(list.len());
                let mut downs = Vec::with_capacity(list.len());
                for expert in list {
                    gates.push(raw_table_mat(&expert.gate)?);
                    ups.push(raw_table_mat(&expert.up)?);
                    downs.push(raw_table_mat(&expert.down)?);
                }
                let width = ups[0].rows;
                (
                    TableExpertLayout::Separate {
                        gate: TableExpertMatrix::from_separate(cuda, &gates)?,
                        up: TableExpertMatrix::from_separate(cuda, &ups)?,
                        down: TableExpertMatrix::from_separate(cuda, &downs)?,
                    },
                    width,
                )
            }
            MoEExperts::Stacked(stacked) => {
                let (StackedMat::Quant(gu), StackedMat::Quant(dn)) =
                    (&stacked.gate_up, &stacked.down)
                else {
                    return Err(unsupported(
                        "on-device table MoE requires stacked quant experts",
                    ));
                };
                let layout = match stacked.rows {
                    StackedRows::Interleaved => TableGateUpLayout::Interleaved,
                    StackedRows::Halves => TableGateUpLayout::Halves,
                };
                (
                    TableExpertLayout::Stacked {
                        gate_up: TableExpertMatrix::from_stacked(
                            cuda,
                            gu,
                            stacked.experts,
                            2 * stacked.intermediate,
                        )?,
                        down: TableExpertMatrix::from_stacked(cuda, dn, stacked.experts, hidden)?,
                        layout,
                    },
                    stacked.intermediate,
                )
            }
        };
        let shared = moe
            .shared
            .as_ref()
            .map(|s| DeviceSharedFfn::from_shared(cuda, s, hidden, cache))
            .transpose()?;
        let scratch = TableRoutedScratch::new(cuda, experts, moe.top_k, intermediate, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            experts: experts_layout,
            shared,
            top_k: moe.top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
            activation: routed_activation(moe.activation),
            scratch,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.experts.byte_len()
            + self
                .shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + self.scratch.byte_len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        pre_quant_rht64: bool,
    ) -> Result<(), DeviceError> {
        let can_fork_shared = cuda.profile_handle().is_none()
            && self
                .shared
                .as_ref()
                .is_some_and(|s| s.is_cublas_free(mode, true));
        let routed_rht64 = self.experts.gate_up_wants_rht64();
        let (accumulate, pending_join, routed_pre_quant) = if let Some((xq, xs)) = pre_quant {
            let (acc, join) = if let Some(shared) = &mut self.shared {
                if can_fork_shared {
                    let (aux, guard) = cuda.fork_aux()?;
                    shared.run_with_prequant(
                        &aux,
                        blas,
                        mode,
                        input,
                        out,
                        Some((xq, xs)),
                        pre_quant_rht64,
                    )?;
                    (true, Some(guard))
                } else {
                    shared.run_with_prequant(
                        cuda,
                        blas,
                        mode,
                        input,
                        out,
                        Some((xq, xs)),
                        pre_quant_rht64,
                    )?;
                    (true, None)
                }
            } else {
                (false, None)
            };
            let pq = if routed_rht64 {
                if pre_quant_rht64 {
                    TablePreQuant::ExternalRht64 { xq, xs }
                } else {
                    TablePreQuant::QuantizeScratch
                }
            } else if pre_quant_rht64 {
                TablePreQuant::QuantizeScratch
            } else {
                TablePreQuant::External { xq, xs }
            };
            (acc, join, pq)
        } else if mode == Int8Decode::Fast && !routed_rht64 {
            let hidden = self.experts.hidden();
            self.scratch.quantize_x(cuda, input, hidden)?;
            let (acc, join) = if let Some(shared) = &mut self.shared {
                let (xq, xs) = self.scratch.x_quant_buffers();
                if can_fork_shared {
                    let (aux, guard) = cuda.fork_aux()?;
                    shared.run(&aux, blas, mode, input, out, Some((xq, xs)))?;
                    (true, Some(guard))
                } else {
                    shared.run(cuda, blas, mode, input, out, Some((xq, xs)))?;
                    (true, None)
                }
            } else {
                (false, None)
            };
            (acc, join, TablePreQuant::ScratchReady)
        } else {
            let (acc, join) = if let Some(shared) = &mut self.shared {
                if can_fork_shared {
                    let (aux, guard) = cuda.fork_aux()?;
                    shared.run(&aux, blas, mode, input, out, None)?;
                    (true, Some(guard))
                } else {
                    shared.run(cuda, blas, mode, input, out, None)?;
                    (true, None)
                }
            } else {
                (false, None)
            };
            (acc, join, TablePreQuant::QuantizeScratch)
        };
        crate::moe::routed_table_ffn_inner(
            cuda,
            blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.experts,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.activation,
            &mut self.scratch,
            out,
            accumulate,
            routed_pre_quant,
            pending_join,
        )?;
        Ok(())
    }

    pub(super) fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let accumulate = if let Some(shared) = &mut self.shared {
            shared.run_batch(gemm, &mut moe_scratch.shared, input, out, n)?;
            true
        } else {
            false
        };
        routed_table_ffn_batch(
            gemm.cuda,
            gemm.blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.experts,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.activation,
            &mut moe_scratch.table,
            out,
            n,
            accumulate,
        )?;
        Ok(())
    }
}

/// On-device resident separate-expert MoE FFN for formats without a level-table
/// layout (e.g. `k4`, `k6`, `q8`, `bf16`).
pub(super) struct ResidentExpert {
    pub(super) gate: Resident,
    pub(super) up: Resident,
    pub(super) down: Resident,
}

fn resident_separate_scratch_bytes(
    experts: usize,
    top_k: usize,
    width: usize,
    hidden: usize,
) -> usize {
    let max_w = hidden.max(width);
    let max_blocks = max_w.div_ceil(32).max(1);
    (experts + 2 * top_k + 3 * width + hidden) * 4
        + max_w * 2
        + 2 * (max_blocks * 32 + max_blocks * 4)
}

fn record_resident_buf(seen: &mut BTreeSet<usize>, total: &mut usize, buf: &DeviceBuffer) {
    if seen.insert(buf.address()) {
        *total += buf.byte_len();
    }
}

fn record_resident_weight_bytes(seen: &mut BTreeSet<usize>, total: &mut usize, w: &Resident) {
    record_resident_buf(seen, total, &w.buffers.primary);
    if let Some(scales) = &w.buffers.scales {
        record_resident_buf(seen, total, scales);
    }
    if let Some(sub_scales) = &w.buffers.sub_scales {
        record_resident_buf(seen, total, sub_scales);
    }
}

pub(super) fn supports_resident_separate_moe(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    if hidden == 0
        || experts == 0
        || moe.top_k == 0
        || moe.top_k > MAX_ROUTED_TOP_K
        || moe.top_k > experts
        || moe.router.rows() != experts
        || moe.router.cols() != hidden
        || require_device_embedding(&moe.router).is_err()
        || (!moe.expert_bias.is_empty() && moe.expert_bias.len() != experts)
        || !matches!(moe.activation, MoEActivation::Silu)
    {
        return false;
    }
    if moe.shared.is_some() && !supports_device_shared_ffn(moe, hidden) {
        return false;
    }
    let MoEExperts::Separate(list) = &moe.experts else {
        return false;
    };
    let width = list[0].up.rows();
    if width == 0 {
        return false;
    }
    list.iter().all(|expert| {
        expert.up.rows() == width
            && expert.up.cols() == hidden
            && expert.gate.rows() == width
            && expert.gate.cols() == hidden
            && expert.down.rows() == hidden
            && expert.down.cols() == width
            && [&expert.gate, &expert.up, &expert.down]
                .into_iter()
                .all(|w| {
                    matches!(
                        w,
                        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. }
                    ) && require_device_weight(w, "").is_ok()
                })
    })
}

pub(super) fn planned_resident_separate_moe_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    let MoEExperts::Separate(list) = &moe.experts else {
        return Err(unsupported(
            "resident separate MoE requires separate experts",
        ));
    };
    let experts = list.len();
    let width = list[0].up.rows();
    let router_bytes = router_planned_bytes(moe, experts, hidden);
    let bias_bytes = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let mut seen = WeightSeen::new();
    let mut exp_bytes = 0usize;
    for expert in list {
        for weight in [&expert.gate, &expert.up, &expert.down] {
            account_weight(weight, &mut seen, &mut exp_bytes)?;
        }
    }
    let exp_tensors: usize = seen
        .values()
        .map(|bufs| bufs.iter().filter(|&&b| b > 0).count())
        .sum();
    let (shared_bytes, shared_tensors) = moe
        .shared
        .as_ref()
        .map_or((0, 0), |s| DeviceSharedFfn::planned_aux_bytes(s, hidden));
    let scratch_bytes = resident_separate_scratch_bytes(experts, moe.top_k, width, hidden);
    let tensors = 1 + usize::from(!moe.expert_bias.is_empty()) + exp_tensors + shared_tensors;
    Ok((
        router_bytes + bias_bytes + exp_bytes + shared_bytes + scratch_bytes,
        tensors,
    ))
}

pub(super) fn planned_resident_separate_moe_footprint(
    moe: &MoELayer,
    hidden: usize,
) -> Result<usize, DeviceError> {
    let MoEExperts::Separate(list) = &moe.experts else {
        return Err(unsupported(
            "resident separate MoE requires separate experts",
        ));
    };
    let experts = list.len();
    let width = list[0].up.rows();
    let mut footprint = granule_round(router_planned_bytes(moe, experts, hidden));
    if !moe.expert_bias.is_empty() {
        footprint = footprint.saturating_add(moe.expert_bias.len() * 4);
    }
    let mut seen = WeightSeen::new();
    let mut exp_bytes = 0usize;
    for expert in list {
        for weight in [&expert.gate, &expert.up, &expert.down] {
            account_weight(weight, &mut seen, &mut exp_bytes)?;
        }
    }
    footprint = footprint
        .saturating_add(weight_seen_footprint(&seen, exp_bytes))
        .saturating_add(resident_separate_scratch_bytes(
            experts, moe.top_k, width, hidden,
        ));
    if let Some(shared) = &moe.shared {
        footprint = footprint.saturating_add(planned_shared_ffn_footprint(shared, hidden)?);
    }
    Ok(footprint)
}

/// `(cols, blocks_per_row)` when an expert's up/gate pair can run as one
/// fused DP4A group over a non-rht64 quantisation of the activation.
fn expert_dp4a_pair_spec(mode: Int8Decode, expert: &ResidentExpert) -> Option<(usize, usize)> {
    if mode != Int8Decode::Fast || expert.gate.cols != expert.up.cols {
        return None;
    }
    let tag = expert.up.layout.tag();
    let bpr = expert.up.layout.blocks_per_row()?;
    for w in [&expert.up, &expert.gate] {
        let supported = w.cached_int8().is_some()
            || w.raw_k4().is_some()
            || w.raw_k6().is_some()
            || w.raw_table().is_some()
            || w.raw_aq4().is_some();
        if w.layout.tag() != tag
            || w.layout.blocks_per_row() != Some(bpr)
            || w.raw_table().is_some_and(|(_, _, _, f)| f.wants_rht64())
            || !supported
        {
            return None;
        }
    }
    if let Some((_, _, _, _, group, form)) = expert.up.raw_aq4()
        && !expert
            .gate
            .raw_aq4()
            .is_some_and(|(_, _, _, _, g, f)| g == group && f == form)
    {
        return None;
    }
    Some((expert.up.cols, bpr))
}

pub(super) struct ResidentSeparateRoutedFfn {
    pub(super) router: DeviceBuffer,
    pub(super) bias: Option<DeviceBuffer>,
    pub(super) bias_len: usize,
    pub(super) experts: Vec<ResidentExpert>,
    pub(super) shared: Option<DeviceSharedFfn>,
    pub(super) hidden: usize,
    pub(super) width: usize,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
    pub(super) router_score: mantle_engine::RouterScore,
    pub(super) logits: DeviceBuffer,
    pub(super) top_idx: DeviceBuffer,
    pub(super) top_w: DeviceBuffer,
    pub(super) gate_out: DeviceBuffer,
    pub(super) up_out: DeviceBuffer,
    pub(super) act_out: DeviceBuffer,
    pub(super) exp_out: DeviceBuffer,
    pub(super) bf16_act: DeviceBuffer,
    pub(super) x_quant: DeviceBuffer,
    pub(super) x_scale: DeviceBuffer,
    // Activation quantisation shared by every routed expert in a layer, kept
    // apart from `x_quant`/`x_scale` which the fused down projection overwrites.
    in_quant: DeviceBuffer,
    in_scale: DeviceBuffer,
    host_route: PinnedBuffer,
    route_event: StreamEvent,
}

impl ResidentSeparateRoutedFfn {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let MoEExperts::Separate(list) = &moe.experts else {
            return Err(unsupported(
                "resident separate MoE requires separate experts",
            ));
        };
        let num_experts = list.len();
        let width = list[0].up.rows();
        let top_k = moe.top_k;
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, num_experts, hidden)?;
        let mut experts = Vec::with_capacity(num_experts);
        // Keep routed expert weights out of the shared `WeightCache` because
        // `collect_planned_weights` only tracks shared-expert weights and
        // `aux_byte_len` accounts for these buffers directly.
        let mut exp_cache = WeightCache::new();
        for expert in list {
            experts.push(ResidentExpert {
                gate: upload_weight(cuda, &expert.gate, &mut exp_cache)?,
                up: upload_weight(cuda, &expert.up, &mut exp_cache)?,
                down: upload_weight(cuda, &expert.down, &mut exp_cache)?,
            });
        }
        let shared = moe
            .shared
            .as_ref()
            .map(|s| DeviceSharedFfn::from_shared(cuda, s, hidden, cache))
            .transpose()?;
        let max_w = hidden.max(width);
        let max_blocks = max_w.div_ceil(32).max(1);
        Ok(Self {
            router,
            bias,
            bias_len,
            experts,
            shared,
            hidden,
            width,
            top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
            logits: cuda.alloc_f32(num_experts)?,
            top_idx: cuda.alloc_i32(top_k)?,
            top_w: cuda.alloc_f32(top_k)?,
            gate_out: cuda.alloc_f32(width)?,
            up_out: cuda.alloc_f32(width)?,
            act_out: cuda.alloc_f32(width)?,
            exp_out: cuda.alloc_f32(hidden)?,
            bf16_act: cuda.alloc_bf16(max_w)?,
            x_quant: cuda.alloc_i8(max_blocks * 32)?,
            x_scale: cuda.alloc_f32(max_blocks)?,
            in_quant: cuda.alloc_i8(max_blocks * 32)?,
            in_scale: cuda.alloc_f32(max_blocks)?,
            host_route: PinnedBuffer::new(cuda, 2 * top_k)?,
            route_event: StreamEvent::new(cuda)?,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        let mut seen = BTreeSet::new();
        let mut exp_bytes = 0usize;
        for expert in &self.experts {
            record_resident_weight_bytes(&mut seen, &mut exp_bytes, &expert.gate);
            record_resident_weight_bytes(&mut seen, &mut exp_bytes, &expert.up);
            record_resident_weight_bytes(&mut seen, &mut exp_bytes, &expert.down);
        }
        let scratch_bytes = self.logits.byte_len()
            + self.top_idx.byte_len()
            + self.top_w.byte_len()
            + self.gate_out.byte_len()
            + self.up_out.byte_len()
            + self.act_out.byte_len()
            + self.exp_out.byte_len()
            + self.bf16_act.byte_len()
            + self.x_quant.byte_len()
            + self.x_scale.byte_len()
            + self.in_quant.byte_len()
            + self.in_scale.byte_len();
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + exp_bytes
            + self
                .shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + scratch_bytes
    }

    fn router_score_mode(&self) -> i32 {
        match self.router_score {
            mantle_engine::RouterScore::FastSigmoid => crate::moe::MOE_ROUTER_FAST_SIGMOID,
            mantle_engine::RouterScore::ExactSigmoid => crate::moe::MOE_ROUTER_EXACT_SIGMOID,
            mantle_engine::RouterScore::Softmax => crate::moe::MOE_ROUTER_SOFTMAX,
        }
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        let num_experts = self.experts.len();
        crate::moe::route_single_token(
            cuda,
            Some(blas),
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            num_experts,
            self.hidden,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            &mut self.logits,
            &mut self.top_idx,
            &mut self.top_w,
        )?;
        self.top_idx
            .download_words_into_pinned_at(cuda, &mut self.host_route, 0, self.top_k)?;
        self.top_w.download_words_into_pinned_at(
            cuda,
            &mut self.host_route,
            self.top_k,
            self.top_k,
        )?;
        self.route_event.record(cuda)?;
        // The event covers only the route D2H copies, so the shared expert (or
        // zeroing of `out`) runs on the GPU while the host waits for them.
        if let Some(shared) = &mut self.shared {
            shared.run(cuda, blas, mode, input, out, pre_quant)?;
        } else {
            crate::zero_f32_async(cuda, out)?;
        }
        self.route_event.synchronize()?;

        let mut selected = [(0usize, 0.0f32); MAX_ROUTED_TOP_K];
        {
            let idx_slice = self.host_route.as_i32_slice();
            let w_slice = self.host_route.as_slice();
            for slot in 0..self.top_k {
                let raw_id = idx_slice[slot];
                if raw_id < 0 || raw_id as usize >= num_experts {
                    return Err(shape(
                        "resident separate MoE",
                        format!("routed expert id {raw_id} out of range 0..{num_experts}"),
                    ));
                }
                selected[slot] = (raw_id as usize, w_slice[self.top_k + slot]);
            }
        }

        // Every selected expert sees the same activation, so quantise it once
        // instead of once per expert when the caller supplied no pre-quantised
        // pair. Experts whose up/gate group needs a different spec (rht64 or a
        // mixed layout) keep re-quantising through `try_dp4a_group`.
        let in_quant_spec = if pre_quant.is_none() {
            selected[..self.top_k]
                .iter()
                .find_map(|&(eid, _)| expert_dp4a_pair_spec(mode, &self.experts[eid]))
        } else {
            None
        };
        if let Some((cols, bpr)) = in_quant_spec {
            quantise_x(
                cuda,
                None,
                &mut self.in_quant,
                &mut self.in_scale,
                input,
                cols,
                bpr,
            )?;
        }

        for &(eid, w) in &selected[..self.top_k] {
            let expert = &self.experts[eid];
            let shared_in_quant = (pre_quant.is_none()
                && in_quant_spec.is_some()
                && in_quant_spec == expert_dp4a_pair_spec(mode, expert))
            .then_some((&self.in_quant, &self.in_scale));
            let up_gate_fused = {
                let mut pairs = [
                    (&expert.up, &mut self.up_out),
                    (&expert.gate, &mut self.gate_out),
                ];
                let spatial_pre_quant = pre_quant
                    .filter(|_| {
                        !expert
                            .up
                            .raw_table()
                            .is_some_and(|(_, _, _, f)| f.wants_rht64())
                            && !expert
                                .gate
                                .raw_table()
                                .is_some_and(|(_, _, _, f)| f.wants_rht64())
                    })
                    .or(shared_in_quant);
                if let Some((xq, xs)) = spatial_pre_quant {
                    try_dp4a_group_with(cuda, mode, &mut pairs, xq, xs)?
                } else {
                    try_dp4a_group(
                        cuda,
                        mode,
                        &mut pairs,
                        input,
                        &mut self.x_quant,
                        &mut self.x_scale,
                        None,
                    )?
                }
            };
            if !up_gate_fused {
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &expert.up,
                    &mut self.up_out,
                    input,
                    &mut self.bf16_act,
                    &mut self.x_quant,
                    &mut self.x_scale,
                )?;
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &expert.gate,
                    &mut self.gate_out,
                    input,
                    &mut self.bf16_act,
                    &mut self.x_quant,
                    &mut self.x_scale,
                )?;
            }
            let fused_down_quant = (mode == Int8Decode::Fast
                && quantised_width(&expert.down) == Some(self.width))
            .then_some(self.width);
            if fused_down_quant.is_some() {
                act_mul_quantize(
                    cuda,
                    GatedActivation::Silu,
                    &mut self.act_out,
                    &self.gate_out,
                    &self.up_out,
                    QuantTarget {
                        xq: &mut self.x_quant,
                        xs: &mut self.x_scale,
                        cols: self.width,
                    },
                    self.width,
                )?;
            } else {
                silu_mul_n(
                    cuda,
                    &mut self.act_out,
                    &self.gate_out,
                    &self.up_out,
                    self.width,
                )?;
            }
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &expert.down,
                &mut self.exp_out,
                &self.act_out,
                &mut self.bf16_act,
                &mut self.x_quant,
                &mut self.x_scale,
                fused_down_quant,
            )?;
            crate::weighted_accum_f32(cuda, out, &self.exp_out, w, self.hidden)?;
        }
        Ok(())
    }

    pub(super) fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let cuda = gemm.cuda;
        let num_experts = self.experts.len();
        let mut router_logits = cuda.alloc_f32(n * num_experts)?;
        match self.router.dtype() {
            DType::BF16 => {
                let mut x_bf16 = cuda.alloc_bf16(n * self.hidden)?;
                convert_f32_to_bf16_n(cuda, &mut x_bf16, input, n * self.hidden)?;
                gemm.blas.gemm_bf16(
                    &mut router_logits,
                    &self.router,
                    &x_bf16,
                    GemmShape {
                        rows: num_experts,
                        n,
                        cols: self.hidden,
                        stride: self.hidden,
                    },
                )?;
            }
            DType::F32 => {
                gemm.blas.gemm_f32(
                    &mut router_logits,
                    &self.router,
                    input,
                    GemmShape {
                        rows: num_experts,
                        n,
                        cols: self.hidden,
                        stride: self.hidden,
                    },
                )?;
            }
            other => {
                return Err(unsupported(format!(
                    "resident separate MoE router dtype {other:?} is not BF16 or F32"
                )));
            }
        }
        let mut top_idx_dev = cuda.alloc_i32(n * self.top_k)?;
        let mut top_w_dev = cuda.alloc_f32(n * self.top_k)?;
        crate::moe_router_batch(
            cuda,
            &mut router_logits,
            self.bias.as_ref(),
            self.bias_len,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score_mode(),
            num_experts,
            n,
            &mut top_idx_dev,
            &mut top_w_dev,
        )?;
        let mut host_idx = vec![0i32; n * self.top_k];
        let mut host_w = vec![0.0f32; n * self.top_k];
        top_idx_dev.download_i32(cuda, &mut host_idx)?;
        top_w_dev.download(cuda, &mut host_w)?;

        if let Some(shared) = &mut self.shared {
            shared.run_batch(gemm, &mut moe_scratch.shared, input, out, n)?;
        } else {
            crate::zero_f32_async(cuda, out)?;
        }

        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
        for tok in 0..n {
            let base = tok * self.top_k;
            for slot in 0..self.top_k {
                let raw_id = host_idx[base + slot];
                if raw_id < 0 || raw_id as usize >= num_experts {
                    return Err(shape(
                        "resident separate MoE",
                        format!("routed expert id {raw_id} out of range 0..{num_experts}"),
                    ));
                }
                buckets[raw_id as usize].push((tok, host_w[base + slot]));
            }
        }

        let max_m = buckets.iter().map(Vec::len).max().unwrap_or(0);
        if max_m == 0 {
            return Ok(());
        }
        let widest = self.hidden.max(self.width);
        let blocks = widest.div_ceil(32).max(1);
        let g_in = cuda.alloc_f32(max_m * self.hidden)?;
        let mut g_up = cuda.alloc_f32(max_m * self.width)?;
        let mut g_gate = cuda.alloc_f32(max_m * self.width)?;
        let mut g_act = cuda.alloc_f32(max_m * self.width)?;
        let mut g_out = cuda.alloc_f32(max_m * self.hidden)?;
        let mut dst_row = cuda.alloc_f32(self.hidden)?;
        let src_row = cuda.alloc_f32(self.hidden)?;
        let mut g_scratch = prefill::GemmScratch {
            bf16: vec![cuda.alloc_bf16(max_m * widest)?],
            xq: cuda.alloc_i8(max_m * blocks * 32)?,
            xsc: cuda.alloc_f32(max_m * blocks)?,
            xq2: cuda.alloc_i8(max_m * blocks * 32)?,
            xsc2: cuda.alloc_f32(max_m * blocks)?,
            reuse: Default::default(),
        };

        for (eid, bucket) in buckets.iter().enumerate() {
            let m = bucket.len();
            if m == 0 {
                continue;
            }
            for (r, &(tok, _)) in bucket.iter().enumerate() {
                g_in.copy_device_range(
                    cuda,
                    &g_in,
                    r * self.hidden,
                    input,
                    tok * self.hidden,
                    self.hidden,
                )?;
            }
            let expert = &self.experts[eid];
            gemm.project(Op::GateUp, &mut g_scratch, &expert.up, &g_in, &mut g_up, m)?;
            gemm.project_again(
                Op::GateUp,
                &mut g_scratch,
                &expert.gate,
                &g_in,
                &mut g_gate,
                m,
            )?;
            silu_mul_n(cuda, &mut g_act, &g_gate, &g_up, m * self.width)?;
            gemm.project(
                Op::Down,
                &mut g_scratch,
                &expert.down,
                &g_act,
                &mut g_out,
                m,
            )?;
            for (r, &(tok, w)) in bucket.iter().enumerate() {
                dst_row.copy_device_range(
                    cuda,
                    &dst_row,
                    0,
                    out,
                    tok * self.hidden,
                    self.hidden,
                )?;
                src_row.copy_device_range(
                    cuda,
                    &src_row,
                    0,
                    &g_out,
                    r * self.hidden,
                    self.hidden,
                )?;
                crate::weighted_accum_f32(cuda, &mut dst_row, &src_row, w, self.hidden)?;
                out.copy_device_range(cuda, out, tok * self.hidden, &dst_row, 0, self.hidden)?;
            }
        }
        Ok(())
    }
}

/// On-device routed MoE FFN (native `NVFP4`/`MXFP8`, level-table `nq4`/`tq`, or
/// resident separate experts for `k4`/`k6`/`q8`/`bf16`).
pub(super) enum DeviceRoutedFfn {
    Native(Box<looped::NativeRoutedFfn>),
    Table(Box<TableRoutedFfn>),
    ResidentSeparate(Box<ResidentSeparateRoutedFfn>),
}

impl DeviceRoutedFfn {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        if looped::supports_native_device_moe(moe, hidden) {
            Ok(Self::Native(Box::new(looped::NativeRoutedFfn::from_moe(
                cuda, moe, hidden, cache,
            )?)))
        } else if supports_table_device_moe(moe, hidden) {
            Ok(Self::Table(Box::new(TableRoutedFfn::from_moe(
                cuda, moe, hidden, cache,
            )?)))
        } else if supports_resident_separate_moe(moe, hidden) {
            Ok(Self::ResidentSeparate(Box::new(
                ResidentSeparateRoutedFfn::from_moe(cuda, moe, hidden, cache)?,
            )))
        } else {
            Err(unsupported("unsupported on-device MoE layer"))
        }
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        match self {
            Self::Native(native) => native.byte_len(),
            Self::Table(table) => table.aux_byte_len(),
            Self::ResidentSeparate(sep) => sep.aux_byte_len(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn graph_key(
        &self,
        layer_index: usize,
        input: &DeviceBuffer,
        out: &DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        pre_quant_rht64: bool,
        mode: Int8Decode,
        batch_n: usize,
    ) -> RoutedFfnGraphKey {
        let router = match self {
            Self::Native(native) => native.router_address(),
            Self::Table(table) => table.router.address(),
            Self::ResidentSeparate(sep) => sep.router.address(),
        };
        let (pre_quant_xq, pre_quant_xs) = pre_quant.map_or((0, 0), |(xq, xs)| {
            // Device allocations are >= 256-byte aligned, so bit 0 cleanly
            // distinguishes RHT-64 from spatial pre-quant graphs.
            (xq.address() | usize::from(pre_quant_rht64), xs.address())
        });
        RoutedFfnGraphKey {
            layer_index,
            router,
            input: input.address(),
            out: out.address(),
            pre_quant_xq,
            pre_quant_xs,
            mode,
            batch_n,
            batch_table_bufs: 0,
            batch_shared_bufs: 0,
        }
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        self.run_with_rht64(cuda, blas, mode, input, out, pre_quant, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_rht64(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        pre_quant_rht64: bool,
    ) -> Result<(), DeviceError> {
        match self {
            Self::Native(native) => native.run(cuda, blas, mode, input, out),
            Self::Table(table) => {
                table.run(cuda, blas, mode, input, out, pre_quant, pre_quant_rht64)
            }
            Self::ResidentSeparate(sep) => sep.run(
                cuda,
                blas,
                mode,
                input,
                out,
                (!pre_quant_rht64).then_some(pre_quant).flatten(),
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_graphed(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        layer_index: usize,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        graphs: Option<&mut GraphCache>,
    ) -> Result<(), DeviceError> {
        self.run_graphed_with_rht64(
            cuda,
            blas,
            mode,
            layer_index,
            input,
            out,
            pre_quant,
            false,
            graphs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_graphed_with_rht64(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        layer_index: usize,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        pre_quant_rht64: bool,
        graphs: Option<&mut GraphCache>,
    ) -> Result<(), DeviceError> {
        if matches!(self, Self::ResidentSeparate(_)) {
            return self.run_with_rht64(cuda, blas, mode, input, out, pre_quant, pre_quant_rht64);
        }
        if let Some(graphs) = graphs {
            let key = self.graph_key(layer_index, input, out, pre_quant, pre_quant_rht64, mode, 1);
            return graphs.run_routed(cuda, key, |cuda| {
                self.run_with_rht64(cuda, blas, mode, input, out, pre_quant, pre_quant_rht64)
            });
        }
        self.run_with_rht64(cuda, blas, mode, input, out, pre_quant, pre_quant_rht64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        mode: Int8Decode,
        layer_index: usize,
        moe_scratch: &mut MoeBatchScratch,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        row_in: &mut DeviceBuffer,
        row_out: &mut DeviceBuffer,
        hidden: usize,
        n: usize,
        graphs: Option<&mut GraphCache>,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            row_in.copy_device_range(gemm.cuda, row_in, 0, input, 0, hidden)?;
            self.run(gemm.cuda, gemm.blas, mode, row_in, row_out, None)?;
            out.copy_device_range(gemm.cuda, out, 0, row_out, 0, hidden)?;
            return Ok(());
        }
        match self {
            Self::Native(native) => native.run_batch(gemm, moe_scratch, input, out, n),
            Self::ResidentSeparate(sep) => sep.run_batch(gemm, moe_scratch, input, out, n),
            Self::Table(table) => {
                let table_bufs = moe_scratch.table.bufs_addr();
                let shared_bufs = moe_scratch
                    .shared
                    .as_ref()
                    .map_or(0, |s| s.up_out.address());
                let shared_ready = table.shared.is_none() || shared_bufs != 0;
                if n <= crate::moe::SMALL_BATCH_DIRECT_MAX
                    && table_bufs != 0
                    && shared_ready
                    && let Some(graphs) = graphs
                {
                    let key = RoutedFfnGraphKey {
                        layer_index,
                        router: table.router.address(),
                        input: input.address(),
                        out: out.address(),
                        pre_quant_xq: 0,
                        pre_quant_xs: 0,
                        mode,
                        batch_n: n,
                        batch_table_bufs: table_bufs,
                        batch_shared_bufs: shared_bufs,
                    };
                    return graphs.run_routed(gemm.cuda, key, |cuda| {
                        let g = gemm.with_cuda(cuda);
                        table.run_batch(&g, moe_scratch, input, out, n)
                    });
                }
                table.run_batch(gemm, moe_scratch, input, out, n)
            }
        }
    }
}

pub(super) const MAX_ROUTED_TOP_K: usize = 16;

pub(super) fn supports_device_host_router(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    hidden > 0
        && experts > 0
        && moe.top_k > 0
        && moe.top_k <= MAX_ROUTED_TOP_K
        && moe.top_k <= experts
        && moe.router.rows() == experts
        && moe.router.cols() == hidden
        && require_device_embedding(&moe.router).is_ok()
        && (moe.expert_bias.is_empty() || moe.expert_bias.len() == experts)
}

/// Device-resident router for a [`HostRoutedFfn`] layer: evaluates the router
/// matvec and top-k selection on the GPU stream and stages the `top_k` weights
/// and expert indices down alongside the normed hidden state.
pub(super) struct DeviceHostRouter {
    pub(super) router: DeviceBuffer,
    pub(super) bias: Option<DeviceBuffer>,
    pub(super) bias_len: usize,
    pub(super) logits: DeviceBuffer,
    pub(super) indices: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pub(super) experts: usize,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
    pub(super) router_score: mantle_engine::RouterScore,
}

impl DeviceHostRouter {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let experts = moe.experts.len();
        let top_k = moe.top_k;
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            logits: cuda.alloc_f32(experts)?,
            indices: cuda.alloc_i32(top_k)?,
            weights: cuda.alloc_f32(top_k)?,
            experts,
            top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
        })
    }

    pub(super) fn planned_aux_bytes(moe: &MoELayer, hidden: usize) -> (usize, usize) {
        let experts = moe.experts.len();
        let router_bytes = router_planned_bytes(moe, experts, hidden);
        let bias_bytes = if moe.expert_bias.is_empty() {
            0
        } else {
            moe.expert_bias.len() * 4
        };
        let scratch_bytes = (experts + 2 * moe.top_k) * 4;
        let tensors = 1 + usize::from(!moe.expert_bias.is_empty());
        (router_bytes + bias_bytes + scratch_bytes, tensors)
    }

    pub(super) fn planned_footprint(moe: &MoELayer, hidden: usize) -> usize {
        let experts = moe.experts.len();
        let router_bytes = granule_round(router_planned_bytes(moe, experts, hidden));
        let bias_bytes = if moe.expert_bias.is_empty() {
            0
        } else {
            moe.expert_bias.len() * 4
        };
        let scratch_bytes = (experts + 2 * moe.top_k) * 4;
        router_bytes
            .saturating_add(bias_bytes)
            .saturating_add(scratch_bytes)
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.logits.byte_len()
            + self.indices.byte_len()
            + self.weights.byte_len()
    }

    pub(super) fn can_run(&self, blas: Option<&Blas>) -> bool {
        self.router.dtype() == DType::BF16 || blas.is_some()
    }

    pub(super) fn run_and_stage(
        &mut self,
        cuda: &Cuda,
        blas: Option<&Blas>,
        x: &DeviceBuffer,
        pinned_in: &mut PinnedBuffer,
        hidden: usize,
    ) -> Result<(), CudaError> {
        crate::moe::route_single_token(
            cuda,
            blas,
            x,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            self.experts,
            hidden,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            &mut self.logits,
            &mut self.indices,
            &mut self.weights,
        )?;
        self.weights
            .download_words_into_pinned_at(cuda, pinned_in, hidden, self.top_k)?;
        self.indices.download_words_into_pinned_at(
            cuda,
            pinned_in,
            hidden + self.top_k,
            self.top_k,
        )?;
        Ok(())
    }
}
