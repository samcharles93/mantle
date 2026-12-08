//! Routed (mixture-of-experts) FFN on the device.
//!
//! The router matvec, the deterministic top-k, the selected experts' gate/up
//! and down matvecs read straight from native `NVFP4`/`MXFP8` payloads, the
//! gated activation and the weighted accumulation all run on the device. The
//! host sees the block's output rows only.

#![allow(clippy::too_many_arguments)]

use crate::ffi;
use crate::{Blas, Cuda, CudaError, DType, DeviceBuffer, check, dim, moe_accumulate, moe_router};
use mantle_engine::RouterScore;

use mcf::{ExpertFormat, NativeExpertLayout};

/// One stacked expert tensor resident on the device: `[experts, rows, cols]`
/// in its native payload layout.
///
/// Each expert is a byte offset into the shared code and scale buffers rather
/// than its own allocation, so a 128-expert layer is two allocations, not 256.
/// The per-expert factors are `experts` f32 values and stay on the host, where
/// the kernel launch can pass one as an argument.
pub struct NativeExpertWeights {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
    factors: Vec<f32>,
    layout: NativeExpertLayout,
}

impl NativeExpertWeights {
    /// Uploads a payload produced by `mcf::encode_native_experts`.
    pub fn from_payload(
        cuda: &Cuda,
        format: ExpertFormat,
        shape: [usize; 3],
        payload: &[u8],
    ) -> Result<Self, CudaError> {
        const OP: &str = "NativeExpertWeights::from_payload";
        if shape.contains(&0) {
            return Err(CudaError::invalid(OP, "empty expert shape"));
        }
        let shape64 = shape.map(|dim| dim as u64);
        let layout = mcf::native_experts_layout(format, &shape64, payload.len())
            .map_err(|err| CudaError::invalid(OP, err.to_string()))?;
        let region = |offset: u64, len: u64| -> Result<&[u8], CudaError> {
            let start = usize::try_from(offset)
                .map_err(|_| CudaError::invalid(OP, "region offset overflows usize"))?;
            let end = start
                .checked_add(usize::try_from(len).unwrap_or(0))
                .ok_or_else(|| CudaError::invalid(OP, "region end overflows usize"))?;
            payload
                .get(start..end)
                .ok_or_else(|| CudaError::invalid(OP, "region outside the payload"))
        };
        let codes_bytes = region(layout.codes_off, layout.codes_len)?;
        let codes = cuda.alloc_u8(codes_bytes.len())?;
        codes.upload_u8(cuda, codes_bytes)?;
        let scales_bytes = region(layout.scales_off, layout.scales_len)?;
        let scales = cuda.alloc_u8(scales_bytes.len())?;
        scales.upload_u8(cuda, scales_bytes)?;
        let factors = match layout.factors_off {
            Some(offset) => region(offset, layout.factors_len)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
            None => Vec::new(),
        };
        Ok(Self {
            codes,
            scales,
            factors,
            layout,
        })
    }

    pub fn experts(&self) -> usize {
        self.layout.experts
    }

    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    pub fn cols(&self) -> usize {
        self.layout.cols
    }

    /// Resident device bytes held by the codes and scales buffers.
    pub fn byte_len(&self) -> usize {
        self.codes.byte_len() + self.scales.byte_len()
    }

    /// Bytes of codes in one expert; the layout owns this stride so the two
    /// cannot drift.
    fn codes_per_expert(&self) -> usize {
        self.layout.rows * self.layout.packed_cols()
    }

    fn scales_per_expert(&self) -> usize {
        self.layout.rows * self.layout.scale_cols()
    }

    /// `y = W[expert] * x`, decoded in registers.
    ///
    /// `x` must be an allocation of its own: the kernels read it as `float4`,
    /// so a buffer whose base is not 16-byte aligned would fault.
    pub fn matvec(
        &self,
        cuda: &Cuda,
        expert: usize,
        x: &DeviceBuffer,
        y: &mut DeviceBuffer,
    ) -> Result<(), CudaError> {
        const OP: &str = "native expert matvec";
        if expert >= self.experts() {
            return Err(CudaError::invalid(
                OP,
                format!("expert {expert} outside {}", self.experts()),
            ));
        }
        if x.dtype() != DType::F32 || x.len() < self.cols() {
            return Err(CudaError::invalid(
                OP,
                format!("x must hold {} f32 values", self.cols()),
            ));
        }
        if y.dtype() != DType::F32 || y.len() < self.rows() {
            return Err(CudaError::invalid(
                OP,
                format!("y must hold {} f32 values", self.rows()),
            ));
        }
        if !(x.address()).is_multiple_of(16) {
            return Err(CudaError::invalid(OP, "x must be 16-byte aligned"));
        }
        let factor = self.factors.get(expert).copied().unwrap_or(1.0);
        let rows = dim(OP, "rows", self.rows())?;
        let cols = dim(OP, "cols", self.cols())?;
        let codes_base = self.codes.u8_const(OP)?;
        let scales_base = self.scales.u8_const(OP)?;
        let codes_offset = expert * self.codes_per_expert();
        let scales_offset = expert * self.scales_per_expert();
        // SAFETY: the expert was range-checked and both regions hold
        // `experts * per_expert` bytes, so each offset stays inside its buffer.
        let (codes, scales) =
            unsafe { (codes_base.add(codes_offset), scales_base.add(scales_offset)) };
        let x_ptr = x.f32_const(OP)?;
        let y_ptr = y.f32_ptr(OP)?;
        // SAFETY: the pointers cover rows x cols of the expert payload, the
        // activation holds cols f32 and the output rows f32, on a live stream.
        let status = unsafe {
            match self.layout.format {
                ExpertFormat::NvFp4 => ffi::mantleCudaNvfp4MatVecF32(
                    codes,
                    scales,
                    factor,
                    x_ptr,
                    y_ptr,
                    rows,
                    cols,
                    cuda.stream,
                ),
                ExpertFormat::MxFp8 => ffi::mantleCudaMxfp8MatVecF32(
                    codes,
                    scales,
                    x_ptr,
                    y_ptr,
                    rows,
                    cols,
                    cuda.stream,
                ),
            }
        };
        check(status, OP)
    }
}

/// The routed block's gated activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoutedActivation {
    /// `silu(gate) * up`.
    Silu,
    /// `softcap(gate) * sigmoid(gate) * softcap(up)`, the published Inkling
    /// block's activation.
    SoftcappedSwiglu { gate_cap: f32, up_cap: f32 },
}

impl RoutedActivation {
    fn code(self) -> i32 {
        match self {
            Self::Silu => 0,
            Self::SoftcappedSwiglu { .. } => 1,
        }
    }

    fn caps(self) -> (f32, f32) {
        match self {
            Self::Silu => (1.0, 1.0),
            Self::SoftcappedSwiglu { gate_cap, up_cap } => (gate_cap, up_cap),
        }
    }
}

/// The device router's fast sigmoid, matching the reference kernel.
pub const MOE_ROUTER_FAST_SIGMOID: i32 = 0;

/// The device router's exact sigmoid, matching [`RouterScore::ExactSigmoid`].
pub const MOE_ROUTER_EXACT_SIGMOID: i32 = 1;

/// Maps the CPU's router score onto the device kernel's mode. The kernel has
/// no softmax, so a softmax router is refused here; such a block runs its
/// router and experts on the host (`DeviceOptions::host_routed_experts`).
fn score_mode(score: RouterScore) -> Result<i32, CudaError> {
    match score {
        RouterScore::FastSigmoid => Ok(MOE_ROUTER_FAST_SIGMOID),
        RouterScore::ExactSigmoid => Ok(MOE_ROUTER_EXACT_SIGMOID),
        RouterScore::Softmax => Err(CudaError::invalid(
            "routed_ffn",
            "the device router has no softmax score; route this block on the host".to_string(),
        )),
    }
}

/// Reusable device buffers for one routed block, sized from the block's shape.
pub struct RoutedScratch {
    logits: DeviceBuffer,
    zeros: Vec<f32>,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    host_indices: Vec<i32>,
    host_weights: Vec<f32>,
    gate_up: DeviceBuffer,
    act: DeviceBuffer,
    expert_out: DeviceBuffer,
}

impl RoutedScratch {
    pub fn new(
        cuda: &Cuda,
        experts: usize,
        top_k: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Result<Self, CudaError> {
        const OP: &str = "RoutedScratch::new";
        if experts == 0 || top_k == 0 || top_k > experts || intermediate == 0 || hidden == 0 {
            return Err(CudaError::invalid(
                OP,
                format!(
                    "invalid routed shape: {experts} experts, top_k {top_k}, \
                     intermediate {intermediate}, hidden {hidden}"
                ),
            ));
        }
        Ok(Self {
            logits: cuda.alloc_f32(experts)?,
            zeros: vec![0.0; hidden],
            indices: cuda.alloc_i32(top_k)?,
            weights: cuda.alloc_f32(top_k)?,
            host_indices: vec![0; top_k],
            host_weights: vec![0.0; top_k],
            gate_up: cuda.alloc_f32(2 * intermediate)?,
            act: cuda.alloc_f32(intermediate)?,
            expert_out: cuda.alloc_f32(hidden)?,
        })
    }

    /// The selection the last [`routed_ffn`] made, as `(indices, weights)`.
    ///
    /// Both are host copies taken during the call, so this costs nothing extra and
    /// is what a caller (or a parity test) needs to see the routing decision.
    pub fn selection(&self) -> (&[i32], &[f32]) {
        (&self.host_indices, &self.host_weights)
    }

    /// Resident device bytes held by the routed-block scratch buffers.
    pub fn byte_len(&self) -> usize {
        self.logits.byte_len()
            + self.indices.byte_len()
            + self.weights.byte_len()
            + self.gate_up.byte_len()
            + self.act.byte_len()
            + self.expert_out.byte_len()
    }
}

/// Applies the block activation to an interleaved gate/up pair.
fn activate(
    cuda: &Cuda,
    gate_up: &DeviceBuffer,
    out: &mut DeviceBuffer,
    width: usize,
    activation: RoutedActivation,
) -> Result<(), CudaError> {
    const OP: &str = "moe activation";
    out.require_len(width, OP)?;
    let (gate_cap, up_cap) = activation.caps();
    let gate_up_ptr = gate_up.f32_const(OP)?;
    let out_ptr = out.f32_ptr(OP)?;
    let n = dim(OP, "width", width)?;
    // SAFETY: gate_up holds 2 * width and out holds width f32, on a live stream.
    check(
        unsafe {
            ffi::mantleCudaMoeSwigluInterleavedF32(
                gate_up_ptr,
                out_ptr,
                n,
                activation.code(),
                gate_cap,
                up_cap,
                cuda.stream,
            )
        },
        OP,
    )
}

/// Runs one routed block:
/// `out = Σ_j w_j · down_{e_j}(act(gate_up_{e_j}(x)))`.
///
/// `out` is overwritten, not accumulated into, matching [`crate::moe_block`]'s
/// CPU counterpart.
///
/// The router score is the block's own: `RouterScore::ExactSigmoid` runs the exact
/// sigmoid in the kernel rather than the fast one, so the device selects what the
/// CPU selector selects.
///
/// Three divergences from [`mantle_ops::select_routed_experts`] remain, none
/// reachable on a shipped model: a `top_k` above [`mantle_ops::MAX_TOP_K`]
/// selects here where the CPU selector refuses, the slot order is the kernel's
/// descending argmax rather than the CPU's insertion sort, which agree whenever
/// two experts do not score exactly equal, and the weights are normalised by the
/// plain sum where the CPU selector adds the architecture's `norm_eps`.
///
/// shortcut: the top-k indices round-trip to the host so each selected expert's
/// matvec can be launched by index. Fuse the loop into one kernel when this path
/// reaches the C2 critical path; today it costs one synchronisation per block.
#[allow(clippy::too_many_arguments)]
pub fn routed_ffn(
    cuda: &Cuda,
    blas: &Blas,
    x: &DeviceBuffer,
    router: &DeviceBuffer,
    bias: Option<&DeviceBuffer>,
    bias_len: usize,
    gate_up: &NativeExpertWeights,
    down: &NativeExpertWeights,
    top_k: usize,
    route_scale: f32,
    router_score: RouterScore,
    activation: RoutedActivation,
    scratch: &mut RoutedScratch,
    out: &mut DeviceBuffer,
) -> Result<(), CudaError> {
    const OP: &str = "routed_ffn";
    let hidden = x.len();
    let experts = gate_up.experts();
    let width = down.cols();
    if hidden == 0 || top_k == 0 || top_k > experts {
        return Err(CudaError::invalid(
            OP,
            format!("invalid routed shape: hidden {hidden}, top_k {top_k}, experts {experts}"),
        ));
    }
    if gate_up.rows() != 2 * width || gate_up.cols() != hidden {
        return Err(CudaError::invalid(
            OP,
            format!(
                "gate/up must be [{}, {hidden}], got [{}, {}]",
                2 * width,
                gate_up.rows(),
                gate_up.cols()
            ),
        ));
    }
    if down.rows() != hidden || down.experts() != experts {
        return Err(CudaError::invalid(
            OP,
            format!(
                "down must be [{experts}, {hidden}, {width}], got [{}, {}, {}]",
                down.experts(),
                down.rows(),
                down.cols()
            ),
        ));
    }
    if router.dtype() != DType::F32 || router.len() < experts * hidden {
        return Err(CudaError::invalid(
            OP,
            format!("router must hold {} f32 values", experts * hidden),
        ));
    }
    if out.dtype() != DType::F32 || out.len() != hidden {
        return Err(CudaError::invalid(
            OP,
            format!("out must hold exactly {hidden} f32 values"),
        ));
    }
    if bias_len > experts {
        return Err(CudaError::invalid(
            OP,
            format!("bias_len {bias_len} exceeds {experts} experts"),
        ));
    }

    blas.matvec_f32(&mut scratch.logits, router, x, experts, hidden, hidden)?;
    moe_router(
        cuda,
        &mut scratch.logits,
        bias,
        bias_len,
        top_k,
        route_scale,
        score_mode(router_score)?,
        experts,
        &mut scratch.indices,
        &mut scratch.weights,
    )?;
    scratch
        .indices
        .download_i32(cuda, &mut scratch.host_indices)?;
    scratch.weights.download(cuda, &mut scratch.host_weights)?;

    out.upload(cuda, &scratch.zeros)?;
    for slot in 0..top_k {
        let expert = scratch.host_indices[slot];
        let weight = scratch.host_weights[slot];
        if weight == 0.0 {
            continue;
        }
        let expert = usize::try_from(expert)
            .map_err(|_| CudaError::invalid(OP, format!("expert index {expert} is negative")))?;
        gate_up.matvec(cuda, expert, x, &mut scratch.gate_up)?;
        activate(cuda, &scratch.gate_up, &mut scratch.act, width, activation)?;
        down.matvec(cuda, expert, &scratch.act, &mut scratch.expert_out)?;
        moe_accumulate(cuda, out, &scratch.expert_out, weight, hidden)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use mantle_engine::RouterScore;
    use mantle_engine::forward::{MoeScratch, moe_block};
    use mantle_engine::model::{Mat, NativeExpertMat};
    use mantle_engine::runtime::{
        LoadedVec, MoEActivation, MoEExperts, MoELayer, StackedExperts, StackedMat, Weight,
    };
    use mcf::DType as ModelDType;

    fn synthetic_f32(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|index| ((index % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
            .collect()
    }

    /// The device block against the engine's CPU routed block on the same
    /// native payloads and router weights.
    #[test]
    fn routed_ffn_matches_the_cpu_moe_block() {
        let experts = 4usize;
        let top_k = 2usize;
        let hidden = 32usize;
        let width = 32usize;

        let gu_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
            .map(|i| (((i * 3 + 1) & 0x0F) << 4) as u8 | ((i * 5 + 2) & 0x0F) as u8)
            .collect();
        let gu_scales = vec![0x38u8; experts * 2 * width * hidden / 16];
        let gu_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
        let gu_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, (2 * width) as u64, hidden as u64],
            &gu_codes,
            &gu_scales,
            Some(&gu_factors),
        )
        .expect("encode gate_up");

        let dn_codes: Vec<u8> = (0..experts * hidden * width / 2)
            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 11 + 1) & 0x0F) as u8)
            .collect();
        let dn_scales = vec![0x30u8; experts * hidden * width / 16];
        let dn_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
        let dn_payload = mcf::encode_native_experts(
            ExpertFormat::NvFp4,
            &[experts as u64, hidden as u64, width as u64],
            &dn_codes,
            &dn_scales,
            Some(&dn_factors),
        )
        .expect("encode down");

        let router = synthetic_f32(experts, hidden);
        let router_bytes: Vec<u8> = router
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        let make_cpu_block = |activation: MoEActivation| MoELayer {
            router: Weight::Dense {
                name: "router".to_string(),
                mat: Mat::from_owned(experts, hidden, ModelDType::F32, router_bytes.clone())
                    .expect("router"),
            },
            expert_bias: LoadedVec {
                name: "bias".to_string(),
                dtype: ModelDType::F32,
                values: vec![0.0f32; experts],
            },
            shared: None,
            experts: MoEExperts::Stacked(Box::new(StackedExperts {
                gate_up: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::NVFP4,
                        [experts, 2 * width, hidden],
                        gu_payload.clone(),
                    )
                    .expect("cpu gate_up"),
                ),
                down: StackedMat::Native(
                    NativeExpertMat::from_owned(
                        ModelDType::NVFP4,
                        [experts, hidden, width],
                        dn_payload.clone(),
                    )
                    .expect("cpu down"),
                ),
                experts,
                intermediate: width,
                rows: mantle_engine::runtime::StackedRows::Interleaved,
            })),
            activation,
            router_score: RouterScore::ExactSigmoid,
            top_k,
            route_scale: 1.0,
            norm_eps: 0.0,
        };

        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 13) as f32 * 0.09 - 0.5).cos())
            .collect();

        let cuda = Cuda::new().expect("cuda device");
        let blas = Blas::new(&cuda).expect("cublas");
        let d_x = cuda.alloc_from(&x).expect("x");
        let d_router = cuda.alloc_from(&router).expect("router");
        let d_gate_up = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, 2 * width, hidden],
            &gu_payload,
        )
        .expect("device gate_up");
        let d_down = NativeExpertWeights::from_payload(
            &cuda,
            ExpertFormat::NvFp4,
            [experts, hidden, width],
            &dn_payload,
        )
        .expect("device down");
        let mut device_scratch =
            RoutedScratch::new(&cuda, experts, top_k, width, hidden).expect("scratch");
        let mut d_out = cuda.alloc_f32(hidden).expect("out");

        for (cpu_activation, device_activation) in [
            (MoEActivation::Silu, RoutedActivation::Silu),
            (
                MoEActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
                RoutedActivation::SoftcappedSwiglu {
                    gate_cap: 12.0,
                    up_cap: 8.0,
                },
            ),
        ] {
            // The CPU reference.
            let cpu_block = make_cpu_block(cpu_activation);
            let mut quant_q16: Vec<i16> = Vec::new();
            let mut quant_scales: Vec<f32> = Vec::new();
            let mut logits = vec![0.0f32; experts];
            let mut indices = vec![0usize; top_k];
            let mut weights = vec![0.0f32; top_k];
            let mut cpu_out = vec![0.0f32; hidden];
            let mut gate_up = vec![0.0f32; 2 * width];
            let mut act = vec![0.0f32; width];
            let mut expert_out = vec![0.0f32; hidden];
            let mut up = vec![0.0f32; width];
            let mut gate = vec![0.0f32; width];
            let mut scratch = MoeScratch {
                logits: &mut logits,
                indices: &mut indices,
                weights: &mut weights,
                out: &mut cpu_out,
                gate_up: &mut gate_up,
                act: &mut act,
                expert_out: &mut expert_out,
                up: &mut up,
                gate: &mut gate,
            };
            moe_block(
                &cpu_block,
                hidden,
                &x,
                &mut quant_q16,
                &mut quant_scales,
                &mut scratch,
            )
            .expect("cpu moe block");

            routed_ffn(
                &cuda,
                &blas,
                &d_x,
                &d_router,
                None,
                0,
                &d_gate_up,
                &d_down,
                top_k,
                1.0,
                RouterScore::ExactSigmoid,
                device_activation,
                &mut device_scratch,
                &mut d_out,
            )
            .expect("routed ffn");

            let mut got = vec![0.0f32; hidden];
            d_out.download(&cuda, &mut got).expect("download");

            // The device must pick the same experts, not merely a similar output:
            // this is what the router score mode is for.
            let (device_indices, _) = device_scratch.selection();
            let cpu_indices: Vec<i32> = indices[..top_k].iter().map(|&i| i as i32).collect();
            assert_eq!(
                device_indices, cpu_indices,
                "device routed {device_indices:?}, CPU routed {cpu_indices:?}"
            );

            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&cpu_out) {
                worst = worst.max((a - b).abs());
            }
            println!("routed block {device_activation:?}: device vs CPU {worst:e}");
            assert!(
                worst <= 1e-6,
                "device block differs from the CPU block by {worst:e}"
            );
        }
    }
}
