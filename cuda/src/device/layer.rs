//! Per-layer device structures: attention, short-conv, DeltaNet, per-layer inputs and FFN kinds.

use super::*;
use crate::host_transfer::{AsyncEvent, CopyStream, PinnedByteBuffer};
use std::time::Instant;

/// Upper bound on self-calibrated hybrid decode prefetch stride.
const MAX_HOST_DENSE_DECODE_STRIDE: usize = 8;
/// Default number of prefetched layers sampled before locking in the stride.
const HOST_DENSE_CALIB_SAMPLES: usize = 2;
/// Free VRAM cushion reserved during single-token hybrid decode prefetch.
/// Keeps enough headroom for CUDA token-graph instantiation and driver
/// scratch so tight-VRAM models never OOM when staging host dense layers.
const DECODE_PREFETCH_HEADROOM: usize = 192 * 1024 * 1024;

fn desired_decode_slots(free_bytes: usize, max_device_bytes: usize) -> usize {
    if free_bytes
        >= max_device_bytes
            .saturating_mul(2)
            .saturating_add(DECODE_PREFETCH_HEADROOM)
    {
        2
    } else if free_bytes >= max_device_bytes.saturating_add(DECODE_PREFETCH_HEADROOM) {
        1
    } else {
        0
    }
}

fn allocate_decode_slots(
    cuda: &Cuda,
    free_bytes: usize,
    max_device_bytes: usize,
    spec_refs: &[&StagedWeightSpec<'_>],
) -> Vec<StagedWeightSlot> {
    let desired = desired_decode_slots(free_bytes, max_device_bytes);
    if desired == 0 {
        return Vec::new();
    }
    let mut slots = Vec::with_capacity(desired);
    let mut slot0 = StagedWeightSlot::default();
    if slot0.preallocate_for_specs(cuda, spec_refs).is_err() {
        return Vec::new();
    }
    slots.push(slot0);
    if desired == 2 {
        let mut slot1 = StagedWeightSlot::default();
        if slot1.preallocate_for_specs(cuda, spec_refs).is_ok() {
            slots.push(slot1);
        }
    }
    slots
}

/// Contiguous range `[start, end)` of transformer layers assigned to one
/// pipeline stage out of `total_layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerShardRange {
    pub start: usize,
    pub end: usize,
    pub total_layers: usize,
}

impl LayerShardRange {
    pub fn full(total_layers: usize) -> Self {
        Self {
            start: 0,
            end: total_layers,
            total_layers,
        }
    }

    pub fn new(start: usize, end: usize, total_layers: usize) -> Result<Self, DeviceError> {
        if start >= end || end > total_layers {
            return Err(shape(
                "layer_shard",
                format!("invalid range {start}..{end} for {total_layers} layers"),
            ));
        }
        Ok(Self {
            start,
            end,
            total_layers,
        })
    }

    pub fn contains(&self, layer_index: usize) -> bool {
        layer_index >= self.start && layer_index < self.end
    }

    pub fn is_first_stage(&self) -> bool {
        self.start == 0
    }

    pub fn is_last_stage(&self) -> bool {
        self.end == self.total_layers
    }

    pub fn layer_count(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn range(&self) -> std::ops::Range<usize> {
        self.start..self.end
    }

    /// Computes a contiguous split point `k` assigning `[0..k)` to the local
    /// stage and `[k..total_layers)` to the remote stage, minimising deviation
    /// from the proportional VRAM share `local_free / (local_free + remote_free)`.
    pub fn split_by_vram(
        total_layers: usize,
        weights_per_layer: &[u64],
        local_free: u64,
        remote_free: u64,
    ) -> (Self, Self) {
        if total_layers == 0 {
            let empty = Self {
                start: 0,
                end: 0,
                total_layers: 0,
            };
            return (empty, empty);
        }

        let total_free = u128::from(local_free).saturating_add(u128::from(remote_free));
        let total_bytes: u128 = (0..total_layers)
            .map(|i| u128::from(weights_per_layer.get(i).copied().unwrap_or(0)))
            .sum();

        let split = if total_free == 0 {
            total_layers / 2
        } else if total_bytes == 0 {
            let rounded = (total_layers as u128)
                .saturating_mul(u128::from(local_free))
                .saturating_add(total_free / 2)
                / total_free;
            (rounded as usize).min(total_layers)
        } else {
            // Compare `prefix * total_free` against `total_bytes * local_free`
            // in u128 to avoid rounding drift and division by zero when one
            // side reports zero free VRAM.
            let target_scaled = total_bytes.saturating_mul(u128::from(local_free));
            let mut prefix: u128 = 0;
            let mut best_k = 0usize;
            let mut best_err = target_scaled;

            for k in 1..=total_layers {
                prefix = prefix.saturating_add(u128::from(
                    weights_per_layer.get(k - 1).copied().unwrap_or(0),
                ));
                let err = prefix.saturating_mul(total_free).abs_diff(target_scaled);
                if err < best_err {
                    best_err = err;
                    best_k = k;
                }
            }
            best_k
        };

        (
            Self {
                start: 0,
                end: split,
                total_layers,
            },
            Self {
                start: split,
                end: total_layers,
                total_layers,
            },
        )
    }
}

/// Parses `MANTLE_HOST_DENSE_DECODE`, enabled by default and disabled for
/// `0`/`false`/`off`/`no`.
pub(super) fn host_dense_decode_env_enabled(value: Option<&str>) -> bool {
    crate::host_transfer::pin_experts_env_enabled(value)
}

fn host_dense_decode_enabled() -> bool {
    host_dense_decode_env_enabled(std::env::var("MANTLE_HOST_DENSE_DECODE").ok().as_deref())
}

/// Parses optional `MANTLE_HOST_DENSE_DECODE_STRIDE=<k>` into a clamped
/// `1..=MAX_HOST_DENSE_DECODE_STRIDE` stride override.
pub(super) fn host_dense_decode_stride_env(value: Option<&str>) -> Option<usize> {
    value?
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&k| k > 0)
        .map(|k| k.min(MAX_HOST_DENSE_DECODE_STRIDE))
}

/// Picks the hybrid decode prefetch stride from measured per-layer timings:
/// - `0` disables hybrid decode when timings are invalid or unpinned CPU
///   staging takes `>= 45%` of CPU `gate+down`;
/// - `1` prefetches every host-dense layer when PCIe DMA fits within `1.15x`
///   of CPU `gate+down`;
/// - otherwise the smallest `k in 2..=8` satisfying
///   `t_pcie_ms <= (1.5 * k - 0.5) * t_cpu_gate_down_ms * 1.05`, capped at `8`.
pub(super) fn choose_stride(t_pcie_ms: f64, t_cpu_gate_down_ms: f64, t_cpu_stage_ms: f64) -> usize {
    if !t_pcie_ms.is_finite()
        || !t_cpu_gate_down_ms.is_finite()
        || !t_cpu_stage_ms.is_finite()
        || t_pcie_ms <= 0.0
        || t_cpu_gate_down_ms <= 0.0
        || t_cpu_stage_ms < 0.0
    {
        return 0;
    }
    if t_cpu_stage_ms >= 0.45 * t_cpu_gate_down_ms {
        return 0;
    }
    if t_pcie_ms <= 1.15 * t_cpu_gate_down_ms {
        return 1;
    }
    for k in 2..=MAX_HOST_DENSE_DECODE_STRIDE {
        let budget = (1.5 * k as f64 - 0.5) * t_cpu_gate_down_ms * 1.05;
        if t_pcie_ms <= budget {
            return k;
        }
    }
    MAX_HOST_DENSE_DECODE_STRIDE
}

/// Timing-enabled CUDA event pair used only during initial stride calibration
/// to measure exact `copy_stream` H2D DMA duration.
struct TimingEventPair {
    start: crate::ffi::CudaEvent,
    end: crate::ffi::CudaEvent,
}

impl TimingEventPair {
    fn new() -> Result<Self, CudaError> {
        const OP: &str = "cudaEventCreate (host dense decode timing)";
        let mut start: crate::ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `start` is a valid out-parameter.
        let code = unsafe { crate::ffi::cudaEventCreate(&mut start) };
        if code != crate::ffi::CUDA_SUCCESS {
            let _ = unsafe { crate::ffi::cudaGetLastError() };
        }
        crate::check(code, OP)?;
        if start.is_null() {
            return Err(CudaError::invalid(OP, "runtime returned a null event"));
        }
        let mut end: crate::ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `end` is a valid out-parameter.
        let code = unsafe { crate::ffi::cudaEventCreate(&mut end) };
        if code != crate::ffi::CUDA_SUCCESS {
            let _ = unsafe { crate::ffi::cudaGetLastError() };
            // SAFETY: `start` was created above and must be released on failure.
            unsafe {
                let _ = crate::ffi::cudaEventDestroy(start);
            }
        }
        crate::check(code, OP)?;
        if end.is_null() {
            // SAFETY: `start` was created above and must be released on failure.
            unsafe {
                let _ = crate::ffi::cudaEventDestroy(start);
            }
            return Err(CudaError::invalid(OP, "runtime returned a null event"));
        }
        Ok(Self { start, end })
    }

    fn record_start(&self, stream: crate::ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.start` and `stream` are live handles.
        crate::check(
            unsafe { crate::ffi::cudaEventRecord(self.start, stream) },
            "cudaEventRecord",
        )
    }

    fn record_end(&self, stream: crate::ffi::CudaStream) -> Result<(), CudaError> {
        // SAFETY: `self.end` and `stream` are live handles.
        crate::check(
            unsafe { crate::ffi::cudaEventRecord(self.end, stream) },
            "cudaEventRecord",
        )
    }

    fn elapsed_ms(&self) -> Result<f64, CudaError> {
        let mut ms = 0.0f32;
        // SAFETY: called only after the stream has synchronized past `self.end`.
        crate::check(
            unsafe { crate::ffi::cudaEventElapsedTime(&mut ms, self.start, self.end) },
            "cudaEventElapsedTime",
        )?;
        Ok(f64::from(ms))
    }
}

impl Drop for TimingEventPair {
    fn drop(&mut self) {
        if !self.start.is_null() {
            // SAFETY: `self.start` came from `cudaEventCreate` and is destroyed once.
            unsafe {
                let _ = crate::ffi::cudaEventDestroy(self.start);
            }
        }
        if !self.end.is_null() {
            // SAFETY: `self.end` came from `cudaEventCreate` and is destroyed once.
            unsafe {
                let _ = crate::ffi::cudaEventDestroy(self.end);
            }
        }
    }
}

/// Mode selection for 3-matrix full-GPU streaming of `HostDenseFfn` layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostDenseFullGpuMode {
    Auto,
    ForceFullGpu,
    ForceHybrid,
}

/// Parses `MANTLE_CUDA_HOST_DENSE_FULL_GPU`:
/// - `1`/`true`/`on`/`yes` -> `ForceFullGpu`
/// - `0`/`false`/`off`/`no` -> `ForceHybrid`
/// - unset/`auto`/other -> `Auto`
pub(super) fn host_dense_full_gpu_env(value: Option<&str>) -> HostDenseFullGpuMode {
    let Some(raw) = value else {
        return HostDenseFullGpuMode::Auto;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => HostDenseFullGpuMode::ForceFullGpu,
        "0" | "false" | "off" | "no" => HostDenseFullGpuMode::ForceHybrid,
        _ => HostDenseFullGpuMode::Auto,
    }
}

fn host_dense_full_gpu_mode() -> HostDenseFullGpuMode {
    host_dense_full_gpu_env(
        std::env::var("MANTLE_CUDA_HOST_DENSE_FULL_GPU")
            .ok()
            .as_deref(),
    )
}

/// Calibration state machine for choosing between Hybrid (`up` on GPU,
/// `gate+down` on CPU) and FullGpu (all 3 matrices pipelined on GPU).
#[derive(Clone, Copy, Debug, PartialEq)]
enum FullGpuCalibPhase {
    HybridLocked,
    FullGpuLocked,
    SamplingHybrid {
        samples: usize,
        target: usize,
        total_ms: f64,
    },
    SamplingFullGpu {
        samples: usize,
        target: usize,
        hybrid_avg_ms: f64,
        total_ms: f64,
    },
}

impl FullGpuCalibPhase {
    fn initial(mode: HostDenseFullGpuMode, eligible: bool, target: usize) -> Self {
        if !eligible {
            return Self::HybridLocked;
        }
        match mode {
            HostDenseFullGpuMode::ForceFullGpu => Self::FullGpuLocked,
            HostDenseFullGpuMode::ForceHybrid => Self::HybridLocked,
            HostDenseFullGpuMode::Auto => Self::SamplingHybrid {
                samples: 0,
                target: target.max(1),
                total_ms: 0.0,
            },
        }
    }

    fn use_full_gpu(self) -> bool {
        matches!(self, Self::FullGpuLocked | Self::SamplingFullGpu { .. })
    }

    fn is_sampling(self) -> bool {
        matches!(
            self,
            Self::SamplingHybrid { .. } | Self::SamplingFullGpu { .. }
        )
    }

    fn record_sample(&mut self, layer_ms: f64) -> Option<FullGpuCalibPhase> {
        match self {
            Self::SamplingHybrid {
                samples,
                target,
                total_ms,
            } => {
                *samples += 1;
                *total_ms += layer_ms;
                if *samples >= *target {
                    let hybrid_avg_ms = *total_ms / *samples as f64;
                    let next = Self::SamplingFullGpu {
                        samples: 0,
                        target: *target,
                        hybrid_avg_ms,
                        total_ms: 0.0,
                    };
                    *self = next;
                    return Some(next);
                }
            }
            Self::SamplingFullGpu {
                samples,
                target,
                hybrid_avg_ms,
                total_ms,
            } => {
                *samples += 1;
                *total_ms += layer_ms;
                if *samples >= *target {
                    let full_gpu_avg_ms = *total_ms / *samples as f64;
                    let next = if full_gpu_avg_ms.is_finite()
                        && hybrid_avg_ms.is_finite()
                        && full_gpu_avg_ms < *hybrid_avg_ms * 0.97
                    {
                        Self::FullGpuLocked
                    } else {
                        Self::HybridLocked
                    };
                    *self = next;
                    return Some(next);
                }
            }
            Self::HybridLocked | Self::FullGpuLocked => {}
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DenseMatrixKind {
    Gate,
    Up,
    Down,
}

impl DenseMatrixKind {
    fn weight(self, host: &HostDenseFfn) -> &Weight {
        match self {
            Self::Gate => &host.gate,
            Self::Up => &host.up,
            Self::Down => &host.down,
        }
    }
}

fn host_dense_full_gpu_layer_eligible(host: &HostDenseFfn) -> bool {
    StagedWeightSpec::from_weight(&host.gate).is_some()
        && StagedWeightSpec::from_weight(&host.up).is_some()
        && StagedWeightSpec::from_weight(&host.down).is_some()
}

fn host_dense_all_full_gpu_eligible(layers: &[DeviceLayer]) -> bool {
    let mut saw_host_dense = false;
    for layer in layers {
        if let DeviceFfn::HostDense(host) = &layer.ffn {
            saw_host_dense = true;
            if !host_dense_full_gpu_layer_eligible(host) {
                return false;
            }
        }
    }
    saw_host_dense
}

fn collect_host_dense_specs(
    layers: &[DeviceLayer],
    include_gate_down: bool,
) -> Vec<StagedWeightSpec<'_>> {
    let mut specs = Vec::new();
    for layer in layers {
        if let DeviceFfn::HostDense(host) = &layer.ffn {
            if let Some(spec) = StagedWeightSpec::from_weight(&host.up) {
                specs.push(spec);
            }
            if include_gate_down {
                if let Some(spec) = StagedWeightSpec::from_weight(&host.gate) {
                    specs.push(spec);
                }
                if let Some(spec) = StagedWeightSpec::from_weight(&host.down) {
                    specs.push(spec);
                }
            }
        }
    }
    specs
}

struct InFlightUp {
    layer_idx: usize,
    kind: DenseMatrixKind,
    ev: usize,
    slot_idx: usize,
    resident: Resident,
    timed: bool,
    cpu_stage_ms: f64,
}

fn find_next_eligible_host_dense(
    layer_idx: usize,
    tail: &[DeviceLayer],
    stride: usize,
) -> Option<(usize, &HostDenseFfn)> {
    let skip = stride.checked_sub(1)?;
    tail.iter()
        .enumerate()
        .filter_map(|(offset, layer)| match &layer.ffn {
            DeviceFfn::HostDense(host) if StagedWeightSpec::from_weight(&host.up).is_some() => {
                Some((layer_idx + 1 + offset, host.as_ref()))
            }
            _ => None,
        })
        .nth(skip)
}

/// Reusable single- or double-buffered PCIe prefetch state for hybrid GPU-`up`
/// / CPU-`gate+down` and full-GPU 3-matrix (`gate -> up -> down`) pipelined
/// evaluation of `HostDenseFfn` layers during single-token decode.
pub(super) struct HostDenseDecodePrefetch {
    in_flight: Option<InFlightUp>,
    slots: Vec<StagedWeightSlot>,
    pinned_ups: Vec<Option<PinnedStagedWeight>>,
    pinned_gates: Vec<Option<PinnedStagedWeight>>,
    pinned_downs: Vec<Option<PinnedStagedWeight>>,
    pinning_exhausted: bool,
    pinned_stages: [Option<PinnedByteBuffer>; 2],
    pinned_up: PinnedBuffer,
    gate_dev: Option<DeviceBuffer>,
    act_dev: Option<DeviceBuffer>,
    max_device_bytes: usize,
    max_width: usize,
    full_gpu_eligible: bool,
    full_gpu_calib: FullGpuCalibPhase,
    stride: usize,
    forced_stride: Option<usize>,
    calibrated: bool,
    calib_samples: usize,
    calib_target: usize,
    calib_pcie_ms: f64,
    calib_cpu_ms: f64,
    calib_stage_ms: f64,
    timing: Option<[TimingEventPair; 2]>,
    h2d_done: [AsyncEvent; 2],
    h2d_pending: [bool; 2],
    compute_done: [AsyncEvent; 2],
    compute_pending: [bool; 2],
    d2h_up_done: StreamEvent,
    d2h_up_pending: bool,
    next_ev: usize,
    // Declared last so `copy_stream` drops only after `Drop::drop` drains and
    // all buffers/events referencing it have been destroyed.
    copy_stream: CopyStream,
}

impl HostDenseDecodePrefetch {
    fn try_new(
        cuda: &Cuda,
        layers: &[DeviceLayer],
        forced_stride: Option<usize>,
        allow_pinning: bool,
        full_gpu_mode: HostDenseFullGpuMode,
    ) -> Option<Self> {
        let all_full_gpu_eligible = full_gpu_mode != HostDenseFullGpuMode::ForceHybrid
            && host_dense_all_full_gpu_eligible(layers);
        let specs = collect_host_dense_specs(layers, all_full_gpu_eligible);
        if specs.is_empty() {
            return None;
        }
        let max_device_bytes = specs.iter().filter_map(|s| s.device_bytes()).max()?;
        let max_width = specs
            .iter()
            .map(|s| {
                // `gate` and `up` produce `width` rows; `down` produces `hidden`.
                s.rows
            })
            .max()?;
        if max_device_bytes == 0 || max_width == 0 {
            return None;
        }
        let (free, _) = cuda.mem_info().ok()?;
        let spec_refs: Vec<&StagedWeightSpec<'_>> = specs.iter().collect();
        let slots = allocate_decode_slots(cuda, free, max_device_bytes, &spec_refs);
        if slots.is_empty() {
            return None;
        }
        let full_gpu_eligible = all_full_gpu_eligible && slots.len() >= 2;
        let layer_count = layers
            .iter()
            .filter(|l| matches!(&l.ffn, DeviceFfn::HostDense(_)))
            .count();
        let full_gpu_calib = FullGpuCalibPhase::initial(
            full_gpu_mode,
            full_gpu_eligible,
            HOST_DENSE_CALIB_SAMPLES.min(layer_count.max(1)),
        );
        let copy_stream = CopyStream::new().ok()?;
        let h0 = AsyncEvent::new().ok()?;
        let h1 = AsyncEvent::new().ok()?;
        let c0 = AsyncEvent::new().ok()?;
        let c1 = AsyncEvent::new().ok()?;
        let d2h_up_done = StreamEvent::new(cuda).ok()?;
        let pinned_up = PinnedBuffer::new(cuda, max_width).ok()?;
        let timing = if forced_stride.is_none() {
            Some([TimingEventPair::new().ok()?, TimingEventPair::new().ok()?])
        } else {
            None
        };
        let calib_target = if layer_count <= 1 {
            1
        } else {
            HOST_DENSE_CALIB_SAMPLES
        };
        Some(Self {
            in_flight: None,
            slots,
            pinned_ups: (0..layers.len()).map(|_| None).collect(),
            pinned_gates: if full_gpu_eligible {
                (0..layers.len()).map(|_| None).collect()
            } else {
                Vec::new()
            },
            pinned_downs: if full_gpu_eligible {
                (0..layers.len()).map(|_| None).collect()
            } else {
                Vec::new()
            },
            pinning_exhausted: !allow_pinning,
            pinned_stages: [None, None],
            pinned_up,
            gate_dev: None,
            act_dev: None,
            max_device_bytes,
            max_width,
            full_gpu_eligible,
            full_gpu_calib,
            stride: forced_stride.unwrap_or(1),
            forced_stride,
            calibrated: forced_stride.is_some(),
            calib_samples: 0,
            calib_target,
            calib_pcie_ms: 0.0,
            calib_cpu_ms: 0.0,
            calib_stage_ms: 0.0,
            timing,
            h2d_done: [h0, h1],
            h2d_pending: [false, false],
            compute_done: [c0, c1],
            compute_pending: [false, false],
            d2h_up_done,
            d2h_up_pending: false,
            next_ev: 0,
            copy_stream,
        })
    }

    fn has_allocated_slots(&self) -> bool {
        !self.slots.is_empty() && self.slots.iter().all(StagedWeightSlot::is_allocated)
    }

    fn is_full_gpu_active(&self) -> bool {
        self.full_gpu_eligible && self.slots.len() >= 2 && self.full_gpu_calib.use_full_gpu()
    }

    fn drop_full_gpu_caches(&mut self) {
        self.pinned_gates.clear();
        self.pinned_downs.clear();
        self.gate_dev = None;
        self.act_dev = None;
    }

    fn ensure_full_gpu_scratch(&mut self, cuda: &Cuda, width: usize) -> Result<(), CudaError> {
        let need = width.max(self.max_width);
        if self.gate_dev.as_ref().is_none_or(|b| b.len < need) {
            self.gate_dev = Some(cuda.alloc_f32(need)?);
        }
        if self.act_dev.as_ref().is_none_or(|b| b.len < need) {
            self.act_dev = Some(cuda.alloc_f32(need)?);
        }
        Ok(())
    }

    fn pinned_vec_mut(&mut self, kind: DenseMatrixKind) -> &mut Vec<Option<PinnedStagedWeight>> {
        match kind {
            DenseMatrixKind::Up => &mut self.pinned_ups,
            DenseMatrixKind::Gate => &mut self.pinned_gates,
            DenseMatrixKind::Down => &mut self.pinned_downs,
        }
    }

    fn sync_compute_for_slot(&mut self, slot_idx: usize) -> Result<(), CudaError> {
        let num_slots = self.slots.len().max(1);
        for c in 0..2 {
            if self.compute_pending[c] && c % num_slots == slot_idx {
                self.compute_done[c].synchronize()?;
                self.compute_pending[c] = false;
            }
        }
        Ok(())
    }

    fn wait_compute_for_slot_on_copy_stream(&mut self, slot_idx: usize) -> Result<(), CudaError> {
        let num_slots = self.slots.len().max(1);
        for c in 0..2 {
            if self.compute_pending[c] && c % num_slots == slot_idx {
                self.compute_done[c].wait_on(self.copy_stream.raw)?;
            }
        }
        Ok(())
    }

    pub(super) fn drain(&mut self) {
        for ev in 0..2 {
            if self.h2d_pending[ev] {
                let _ = self.h2d_done[ev].synchronize();
                self.h2d_pending[ev] = false;
            }
            if self.compute_pending[ev] {
                let _ = self.compute_done[ev].synchronize();
                self.compute_pending[ev] = false;
            }
        }
        if self.d2h_up_pending {
            let _ = self.d2h_up_done.synchronize();
            self.d2h_up_pending = false;
        }
        self.in_flight = None;
    }

    fn end_token(&mut self) {
        if self.in_flight.is_some()
            || self.h2d_pending[0]
            || self.h2d_pending[1]
            || self.compute_pending[0]
            || self.compute_pending[1]
            || self.d2h_up_pending
        {
            self.drain();
        }
        if self.calibrated && self.timing.is_some() {
            self.timing = None;
        }
    }

    fn has_in_flight(&self, layer_idx: usize) -> bool {
        self.in_flight
            .as_ref()
            .is_some_and(|flight| flight.layer_idx == layer_idx)
    }

    /// Uploads one matrix (`gate`, `up`, or `down`) for `layer_idx` into
    /// `slots[ev % slots.len()]` on `copy_stream`, lazily pinning into the
    /// corresponding cache or falling back to `pinned_stages[ev]`.
    fn enqueue_matrix(
        &mut self,
        cuda: &Cuda,
        layer_idx: usize,
        kind: DenseMatrixKind,
        host: &HostDenseFfn,
        ev: usize,
        timed: bool,
    ) -> Result<Option<InFlightUp>, CudaError> {
        if self.slots.is_empty() {
            return Ok(None);
        }
        let Some(spec) = StagedWeightSpec::from_weight(kind.weight(host)) else {
            return Ok(None);
        };
        let slot_idx = ev % self.slots.len();
        if self.h2d_pending[ev] {
            self.h2d_done[ev].synchronize()?;
            self.h2d_pending[ev] = false;
        }
        let should_pin = !self.pinning_exhausted;
        let is_pinned = {
            let vec = self.pinned_vec_mut(kind);
            if vec.len() <= layer_idx {
                vec.resize_with(layer_idx + 1, || None);
            }
            if vec[layer_idx].is_none() && should_pin {
                match PinnedStagedWeight::try_from_spec(&spec) {
                    Some(pw) => {
                        vec[layer_idx] = Some(pw);
                        true
                    }
                    None => {
                        self.pinning_exhausted = true;
                        false
                    }
                }
            } else {
                vec[layer_idx].is_some()
            }
        };
        let record_timed = timed && self.timing.is_some();
        if is_pinned {
            let fits = match kind {
                DenseMatrixKind::Up => self.pinned_ups[layer_idx]
                    .as_ref()
                    .is_some_and(|pw| self.slots[slot_idx].fits_pinned(pw)),
                DenseMatrixKind::Gate => self.pinned_gates[layer_idx]
                    .as_ref()
                    .is_some_and(|pw| self.slots[slot_idx].fits_pinned(pw)),
                DenseMatrixKind::Down => self.pinned_downs[layer_idx]
                    .as_ref()
                    .is_some_and(|pw| self.slots[slot_idx].fits_pinned(pw)),
            };
            if !fits {
                self.sync_compute_for_slot(slot_idx)?;
                let pw = match kind {
                    DenseMatrixKind::Up => self.pinned_ups[layer_idx].as_ref().expect("checked"),
                    DenseMatrixKind::Gate => {
                        self.pinned_gates[layer_idx].as_ref().expect("checked")
                    }
                    DenseMatrixKind::Down => {
                        self.pinned_downs[layer_idx].as_ref().expect("checked")
                    }
                };
                self.slots[slot_idx].ensure_capacity_pinned(cuda, pw)?;
            } else {
                self.wait_compute_for_slot_on_copy_stream(slot_idx)?;
            }
            let pw = match kind {
                DenseMatrixKind::Up => self.pinned_ups[layer_idx].as_ref().expect("checked"),
                DenseMatrixKind::Gate => self.pinned_gates[layer_idx].as_ref().expect("checked"),
                DenseMatrixKind::Down => self.pinned_downs[layer_idx].as_ref().expect("checked"),
            };
            if record_timed {
                self.timing.as_ref().expect("checked")[ev].record_start(self.copy_stream.raw)?;
            }
            let resident = self.slots[slot_idx].upload_from_pinned(&self.copy_stream, pw)?;
            if record_timed {
                self.timing.as_ref().expect("checked")[ev].record_end(self.copy_stream.raw)?;
            }
            self.h2d_done[ev].record(self.copy_stream.raw)?;
            self.h2d_pending[ev] = true;
            return Ok(Some(InFlightUp {
                layer_idx,
                kind,
                ev,
                slot_idx,
                resident,
                timed: record_timed,
                cpu_stage_ms: 0.0,
            }));
        }

        let Some((_, _, _, total_pinned)) = spec.pinned_layout() else {
            return Ok(None);
        };
        if self.pinned_stages[ev]
            .as_ref()
            .is_none_or(|buf| buf.len < total_pinned)
        {
            self.pinned_stages[ev] = None;
            self.pinned_stages[ev] = Some(PinnedByteBuffer::alloc(total_pinned)?);
        }
        if !self.slots[slot_idx].fits(&spec) {
            self.sync_compute_for_slot(slot_idx)?;
            self.slots[slot_idx].ensure_capacity(cuda, &spec)?;
        } else {
            self.wait_compute_for_slot_on_copy_stream(slot_idx)?;
        }
        let pinned = self.pinned_stages[ev]
            .as_mut()
            .ok_or_else(|| CudaError::invalid("enqueue_matrix", "missing pinned stage"))?;
        let t_stage = (!self.calibrated).then(Instant::now);
        StagedWeightSlot::stage_into_pinned(pinned, &spec)?;
        let cpu_stage_ms = t_stage.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        if record_timed {
            self.timing.as_ref().expect("checked")[ev].record_start(self.copy_stream.raw)?;
        }
        let resident =
            self.slots[slot_idx].upload_from_pinned_stage(&self.copy_stream, pinned, &spec)?;
        if record_timed {
            self.timing.as_ref().expect("checked")[ev].record_end(self.copy_stream.raw)?;
        }
        self.h2d_done[ev].record(self.copy_stream.raw)?;
        self.h2d_pending[ev] = true;
        Ok(Some(InFlightUp {
            layer_idx,
            kind,
            ev,
            slot_idx,
            resident,
            timed: record_timed,
            cpu_stage_ms,
        }))
    }

    /// Fast-path prefetch queued immediately after layer `L`'s GPU `up` launch
    /// while `L` is still executing on `cuda.stream`. Succeeds only when
    /// `pinned_ups[layer_idx]` is already populated and fits the target slot
    /// with zero reallocation or CPU copy.
    fn try_prefetch_pinned_after_compute(&mut self, layer_idx: usize) -> Result<bool, CudaError> {
        if self.slots.is_empty() {
            return Ok(false);
        }
        let ev = self.next_ev;
        let slot_idx = ev % self.slots.len();
        let fits = self
            .pinned_ups
            .get(layer_idx)
            .and_then(Option::as_ref)
            .is_some_and(|pw| self.slots[slot_idx].fits_pinned(pw));
        if !fits {
            return Ok(false);
        }
        self.next_ev ^= 1;
        if self.h2d_pending[ev] {
            self.h2d_done[ev].synchronize()?;
            self.h2d_pending[ev] = false;
        }
        self.wait_compute_for_slot_on_copy_stream(slot_idx)?;
        let pw = self.pinned_ups[layer_idx].as_ref().expect("checked");
        let timed = !self.calibrated && self.timing.is_some();
        if timed {
            self.timing.as_ref().expect("checked")[ev].record_start(self.copy_stream.raw)?;
        }
        let resident = self.slots[slot_idx].upload_from_pinned(&self.copy_stream, pw)?;
        if timed {
            self.timing.as_ref().expect("checked")[ev].record_end(self.copy_stream.raw)?;
        }
        self.h2d_done[ev].record(self.copy_stream.raw)?;
        self.h2d_pending[ev] = true;
        self.in_flight = Some(InFlightUp {
            layer_idx,
            kind: DenseMatrixKind::Up,
            ev,
            slot_idx,
            resident,
            timed,
            cpu_stage_ms: 0.0,
        });
        Ok(true)
    }

    /// Full prefetch path used at token start (`L0`), immediately in Step 3
    /// when double-buffered (`slots.len() >= 2`), or deferred to Step 5 after
    /// `d2h_up_done.synchronize()` in single-slot mode when `layer_idx` has not
    /// yet been pinned or requires resizing `slots[slot_idx]`.
    fn prefetch_layer_full(
        &mut self,
        cuda: &Cuda,
        layer_idx: usize,
        host: &HostDenseFfn,
    ) -> Result<bool, CudaError> {
        if self.slots.is_empty() {
            return Ok(false);
        }
        if self.calibrated && self.timing.is_some() && self.in_flight.is_none() {
            self.timing = None;
        }
        let ev = self.next_ev;
        self.next_ev ^= 1;
        let timed = !self.calibrated && self.timing.is_some();
        let Some(flight) =
            self.enqueue_matrix(cuda, layer_idx, DenseMatrixKind::Up, host, ev, timed)?
        else {
            return Ok(false);
        };
        self.in_flight = Some(flight);
        Ok(true)
    }

    /// Prefetches the first matrix (`gate`) of a host-dense layer for the
    /// 3-matrix full-GPU pipelined decode path.
    fn prefetch_gate_full_gpu(
        &mut self,
        cuda: &Cuda,
        layer_idx: usize,
        host: &HostDenseFfn,
        ev: usize,
    ) -> Result<bool, CudaError> {
        if !self.is_full_gpu_active() {
            return Ok(false);
        }
        let Some(flight) =
            self.enqueue_matrix(cuda, layer_idx, DenseMatrixKind::Gate, host, ev, false)?
        else {
            return Ok(false);
        };
        self.in_flight = Some(flight);
        Ok(true)
    }
}

impl Drop for HostDenseDecodePrefetch {
    fn drop(&mut self) {
        self.drain();
    }
}

/// Lifecycle state of hybrid CPU + PCIe-overlapped decode for `HostDenseFfn`.
pub(super) enum HostDenseDecodePrefetchState {
    Uninitialized,
    Active(Box<HostDenseDecodePrefetch>),
    Disabled,
}

impl HostDenseDecodePrefetchState {
    pub(super) fn begin_token(
        &mut self,
        cuda: &Cuda,
        layers: &[DeviceLayer],
        first: usize,
    ) -> Result<(), DeviceError> {
        if matches!(self, Self::Uninitialized) {
            if !host_dense_decode_enabled() {
                *self = Self::Disabled;
                return Ok(());
            }
            let forced_stride = host_dense_decode_stride_env(
                std::env::var("MANTLE_HOST_DENSE_DECODE_STRIDE")
                    .ok()
                    .as_deref(),
            );
            match HostDenseDecodePrefetch::try_new(
                cuda,
                layers,
                forced_stride,
                true,
                host_dense_full_gpu_mode(),
            ) {
                Some(prefetch) => *self = Self::Active(Box::new(prefetch)),
                None => {
                    *self = Self::Disabled;
                    return Ok(());
                }
            }
        }
        let Self::Active(prefetch) = self else {
            return Ok(());
        };
        if prefetch.in_flight.is_some() {
            prefetch.drain();
        }
        if prefetch.pinned_ups.len() < layers.len() {
            prefetch.pinned_ups.resize_with(layers.len(), || None);
        }
        if prefetch.full_gpu_eligible && prefetch.pinned_gates.len() < layers.len() {
            prefetch.pinned_gates.resize_with(layers.len(), || None);
        }
        if prefetch.full_gpu_eligible && prefetch.pinned_downs.len() < layers.len() {
            prefetch.pinned_downs.resize_with(layers.len(), || None);
        }
        if !prefetch.has_allocated_slots() {
            prefetch.slots.clear();
            let Ok((free, _)) = cuda.mem_info() else {
                return Ok(());
            };
            let specs = collect_host_dense_specs(layers, prefetch.full_gpu_eligible);
            let spec_refs: Vec<&StagedWeightSpec<'_>> = specs.iter().collect();
            let slots = allocate_decode_slots(cuda, free, prefetch.max_device_bytes, &spec_refs);
            if slots.is_empty() {
                return Ok(());
            }
            prefetch.slots = slots;
        }
        if let Some((l0, host)) = layers
            .iter()
            .enumerate()
            .skip(first)
            .find_map(|(idx, layer)| match &layer.ffn {
                DeviceFfn::HostDense(host) if StagedWeightSpec::from_weight(&host.up).is_some() => {
                    Some((idx, host.as_ref()))
                }
                _ => None,
            })
        {
            let res = if prefetch.is_full_gpu_active() {
                prefetch.prefetch_gate_full_gpu(cuda, l0, host, 0)
            } else {
                prefetch.prefetch_layer_full(cuda, l0, host)
            };
            if res.is_err() {
                prefetch.drain();
            }
        }
        Ok(())
    }

    pub(super) fn end_token(&mut self) {
        if let Self::Active(prefetch) = self {
            prefetch.end_token();
        }
    }

    pub(super) fn drain(&mut self) {
        if let Self::Active(prefetch) = self {
            prefetch.drain();
        }
    }

    /// Releases the reusable VRAM staging slot(s) for prefill headroom while
    /// preserving `pinned_*`, `copy_stream`, events, and calibrated `stride`.
    pub(super) fn release_device_slot(&mut self) -> bool {
        let Self::Active(prefetch) = self else {
            return false;
        };
        let had_slot = !prefetch.slots.is_empty();
        prefetch.drain();
        prefetch.slots.clear();
        prefetch.gate_dev = None;
        prefetch.act_dev = None;
        had_slot
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        host: &HostDenseFfn,
        layer_idx: usize,
        tail: &[DeviceLayer],
        activation: FfnActivation,
        round_bf16: bool,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        ffn_up_dev: &mut DeviceBuffer,
        bf16_act: &mut DeviceBuffer,
        x_quant: &mut DeviceBuffer,
        x_scale: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if let Self::Active(prefetch) = self
            && prefetch.has_in_flight(layer_idx)
        {
            let in_flight_kind = prefetch.in_flight.as_ref().map(|f| f.kind);
            if in_flight_kind == Some(DenseMatrixKind::Gate) {
                host.run_full_gpu_pipelined(
                    cuda,
                    blas,
                    mode,
                    layer_idx,
                    tail,
                    activation,
                    round_bf16,
                    mlp_gate_scale,
                    mlp_down_scale,
                    x_dev,
                    y_dev,
                    ffn_up_dev,
                    bf16_act,
                    x_quant,
                    x_scale,
                    prefetch,
                )?;
                return Ok(());
            }
            let should_disable = host.run_hybrid_up_on_gpu(
                cuda,
                blas,
                mode,
                layer_idx,
                tail,
                activation,
                round_bf16,
                mlp_gate_scale,
                mlp_down_scale,
                x_dev,
                y_dev,
                ffn_up_dev,
                bf16_act,
                x_quant,
                x_scale,
                prefetch,
            )?;
            if should_disable {
                prefetch.drain();
                *self = Self::Disabled;
            }
            return Ok(());
        }
        host.run_single_scaled(
            cuda,
            x_dev,
            y_dev,
            activation,
            round_bf16,
            mlp_gate_scale,
            mlp_down_scale,
        )
    }

    #[cfg(test)]
    fn new_for_test(
        cuda: &Cuda,
        layers: &[DeviceLayer],
        forced_stride: Option<usize>,
        allow_pinning: bool,
    ) -> Self {
        match HostDenseDecodePrefetch::try_new(
            cuda,
            layers,
            forced_stride,
            allow_pinning,
            HostDenseFullGpuMode::Auto,
        ) {
            Some(prefetch) => Self::Active(Box::new(prefetch)),
            None => Self::Disabled,
        }
    }
}

/// Per-layer feed-forward (and per-layer-input) gated activation.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum FfnActivation {
    Silu,
    Gelu,
}

pub(super) fn parse_ffn_activation(raw: &str) -> Result<FfnActivation, DeviceError> {
    let lower = raw.to_ascii_lowercase();
    if lower.is_empty() || lower == "silu" {
        Ok(FfnActivation::Silu)
    } else if lower.contains("gelu") {
        Ok(FfnActivation::Gelu)
    } else {
        Err(unsupported(format!("FFN activation {raw:?}")))
    }
}

pub(super) fn apply_activation_mul(
    cuda: &Cuda,
    activation: FfnActivation,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    match activation {
        FfnActivation::Silu => silu_mul_n(cuda, out, gate, up, n),
        FfnActivation::Gelu => gelu_mul_n(cuda, out, gate, up, n),
    }
}

/// The attention half of one layer.
pub(super) struct DeviceAttention {
    pub(super) wq: Resident,
    /// Absent on shared-KV consumer layers.
    pub(super) wk: Option<Resident>,
    /// Absent on shared-KV consumer layers and on `value_from_key` layers that
    /// omit a separate value projection.
    pub(super) wv: Option<Resident>,
    pub(super) wo: Resident,
    /// Standalone output gate (`gate_proj`), applied before `wo`.
    pub(super) gate: Option<Resident>,
    pub(super) gate_per_head: bool,
    /// Query projection packs `[q_0 | gate_0 | q_1 | gate_1 ...]`.
    pub(super) fused_q_gate: bool,
    /// Per-head Q/K norm weights (`head_dim` elements, shared across heads via
    /// `rmsnorm_rows` / `rmsnorm_rows_pair`).
    pub(super) q_norm: Option<DeviceBuffer>,
    pub(super) k_norm: Option<DeviceBuffer>,
    /// All-ones `head_dim` weight vector for weightless per-head V RMSNorm on
    /// non-consumer layers with `apply_v_norm`.
    pub(super) v_ones: Option<Rc<DeviceBuffer>>,
    pub(super) q_bias: Option<DeviceBuffer>,
    pub(super) k_bias: Option<DeviceBuffer>,
    pub(super) v_bias: Option<DeviceBuffer>,
    pub(super) rope_inv_freq: Rc<DeviceBuffer>,
    pub(super) rope_half: usize,
    pub(super) rope_scale: f32,
    pub(super) apply_rope: bool,
    pub(super) head_count: usize,
    pub(super) head_dim: usize,
    pub(super) q_dim: usize,
    pub(super) kv_heads: usize,
    pub(super) kv_stride: usize,
    pub(super) window: usize,
    pub(super) scale: f32,
    pub(super) value_from_key: bool,
    /// The layer whose KV cache this layer reads.
    pub(super) kv_source: usize,
    /// False on a shared-KV consumer layer, which reads `kv_source`'s cache and
    /// writes nothing.
    pub(super) owns_kv: bool,
    /// Why the batched prefill gate refuses this layer's RoPE setup, if it
    /// does (the reference's `batchedLayerEligible` NoRoPE and table checks).
    pub(super) prefill_blocker: Option<String>,
    /// Query-selected attention indexer weights and config, when present.
    pub(super) qsa_indexer: Option<Box<DeviceQsaIndexer>>,
    /// Llama 4 long-context query scale `(beta, original_max)`, when configured.
    pub(super) llama4_query_scale: Option<(f64, i64)>,
    /// Key multiplier (Falcon-H1 MuP `key_multiplier`, 1.0 otherwise).
    pub(super) key_scale: f32,
}

/// Llama 4 position-dependent query scale factor:
/// `1 + beta * ln(1 + floor(pos / original_max))`.
pub(super) fn llama4_scale_at(beta: f64, original_max: i64, pos: usize) -> f32 {
    if (pos as i64) < original_max {
        return 1.0;
    }
    let blocks = (pos as f64 / original_max as f64).floor();
    (1.0 + beta * (1.0 + blocks).ln()) as f32
}

/// Static device weights and metadata for one attention layer's QSA indexer.
pub(super) struct DeviceQsaIndexer {
    pub(super) qk_proj: Resident,
    pub(super) q_norm: DeviceBuffer,
    pub(super) k_norm: DeviceBuffer,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
    pub(super) budget: usize,
    pub(super) compress_ratio: usize,
    pub(super) apply_rope: bool,
}

/// The LFM2/LFM3 short-conv block of one recurrent layer.
///
/// The short-conv fast path is quantized-only: a dense BF16/F32 in- or
/// out-projection runs the depthwise stage with separate multiply and add
/// (matching the host fallback). The ordinary CUDA kernel contracts those into
/// FMA, a different rounding, so `exact` selects the non-contracting kernel for
/// the dense case. Both stay on device.
pub(super) struct DeviceShortConv {
    /// Row-major `[embd, klen]` f32, uploaded once.
    pub(super) kernel: DeviceBuffer,
    /// `embd * (klen - 1)` f32, oldest-first; updated in place per token.
    pub(super) state: DeviceBuffer,
    pub(super) in_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) embd: usize,
    pub(super) klen: usize,
    pub(super) exact: bool,
    /// What a verify block needs to rebuild `state` after any kept prefix
    /// without rerunning the layer. `None` until the first such block.
    pub(super) rollback: Option<ShortConvRollback>,
}

/// The state before a verify block and the block's gated conv inputs. The
/// state after keeping `k` rows is the state rotate over the first `k` rows,
/// so a partial accept costs one small kernel instead of a second prefill.
pub(super) struct ShortConvRollback {
    pub(super) before: DeviceBuffer,
    /// `[cap, embd]`; rows `..rows` hold the last recorded block.
    pub(super) bx: DeviceBuffer,
    pub(super) cap: usize,
    /// Rows the last recorded block held. 0 when nothing is recorded.
    pub(super) rows: usize,
    /// Record the next batched pass. Cleared once it has.
    pub(super) armed: bool,
}

/// Model-level per-layer inputs.
///
/// `embeddings` remains on the host and is decoded row by row per token so the
/// large `[vocab, layers * hidden_size]` table does not consume device VRAM.
pub(super) struct DevicePerLayerInputs {
    pub(super) embeddings: Weight,
    pub(super) projection: Resident,
    pub(super) projection_norm: DeviceBuffer,
    pub(super) hidden_size: usize,
    pub(super) layer_count: usize,
    pub(super) embedding_scale: f32,
    pub(super) projection_scale: f32,
    pub(super) input_scale: f32,
}

impl DevicePerLayerInputs {
    pub(super) fn total_size(&self) -> usize {
        self.layer_count * self.hidden_size
    }
}

/// One layer's per-layer input (PLE) gated residual weights.
pub(super) struct DevicePleLayer {
    pub(super) input_gate: Resident,
    pub(super) projection: Resident,
    pub(super) post_norm: DeviceBuffer,
}

/// One layer's Gated DeltaNet linear-attention block (Qwen3.5).
pub(super) struct DeviceDeltaNet {
    pub(super) qkv_proj: Resident,
    pub(super) a_proj: Resident,
    pub(super) b_proj: Resident,
    pub(super) z_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) conv_kernel: DeviceBuffer,
    pub(super) conv_state: DeviceBuffer,
    pub(super) norm: DeviceBuffer,
    pub(super) a_log: DeviceBuffer,
    pub(super) dt_bias: DeviceBuffer,
    pub(super) recurrent_state: DeviceBuffer,
    pub(super) num_key_heads: usize,
    pub(super) num_value_heads: usize,
    pub(super) head_key_dim: usize,
    pub(super) head_value_dim: usize,
    pub(super) value_dim: usize,
    pub(super) conv_dim: usize,
    pub(super) conv_klen: usize,
    pub(super) output_gate: GateActivation,
}

/// Model-level attention/SSM multipliers and Mamba runtime parameters
/// (Falcon-H1 / Granite-MoE-Hybrid).
#[derive(Clone, Copy, Debug)]
pub(super) struct MambaRuntimeConfig {
    pub(super) attn_in_scale: f32,
    pub(super) attn_out_scale: f32,
    pub(super) ssm_in_scale: f32,
    pub(super) ssm_out_scale: f32,
    pub(super) rms_norm: bool,
    pub(super) norm_before_gate: bool,
}

impl MambaRuntimeConfig {
    pub(super) fn from_config(config: &mantle_engine::runtime::ModelConfig) -> Self {
        Self {
            attn_in_scale: config.attention_in_multiplier,
            attn_out_scale: config.attention_out_multiplier,
            ssm_in_scale: config.ssm_in_multiplier,
            ssm_out_scale: config.ssm_out_multiplier,
            rms_norm: config.mamba_rms_norm,
            norm_before_gate: config.mamba_norm_before_gate,
        }
    }

    pub(super) fn has_attn_in_scale(self) -> bool {
        self.attn_in_scale != 0.0 && self.attn_in_scale != 1.0
    }

    pub(super) fn has_attn_out_scale(self) -> bool {
        self.attn_out_scale != 0.0 && self.attn_out_scale != 1.0
    }

    pub(super) fn has_ssm_in_scale(self) -> bool {
        self.ssm_in_scale != 0.0 && self.ssm_in_scale != 1.0
    }

    pub(super) fn has_ssm_out_scale(self) -> bool {
        self.ssm_out_scale != 0.0 && self.ssm_out_scale != 1.0
    }
}

/// One layer's Falcon-H1 / Granite-MoE-Hybrid Mamba selective state-space block.
pub(super) struct DeviceMamba {
    pub(super) in_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) conv_kernel: DeviceBuffer,
    pub(super) conv_bias: Option<DeviceBuffer>,
    pub(super) a_log: DeviceBuffer,
    pub(super) d: DeviceBuffer,
    pub(super) dt_bias: DeviceBuffer,
    pub(super) norm: Option<DeviceBuffer>,
    pub(super) conv_state: DeviceBuffer,
    pub(super) ssm_state: DeviceBuffer,
    pub(super) inner: usize,
    pub(super) head_count: usize,
    pub(super) head_dim: usize,
    pub(super) d_state: usize,
    pub(super) groups: usize,
    pub(super) group_size: usize,
    pub(super) conv_channels: usize,
    pub(super) conv_klen: usize,
    pub(super) d_in_proj: usize,
    pub(super) controls: mantle_engine::runtime::MixerControls,
}

/// Per-layer resident parameters.
pub(super) struct DeviceLayer {
    pub(super) residual: DeviceResidual,
    pub(super) post_attn_norm: Option<DeviceBuffer>,
    pub(super) post_ffn_norm: Option<DeviceBuffer>,
    pub(super) attention: Option<DeviceAttention>,
    pub(super) short_conv: Option<DeviceShortConv>,
    pub(super) delta_net: Option<DeviceDeltaNet>,
    pub(super) mamba: Option<DeviceMamba>,
    pub(super) ngram_embed: Option<Box<DeviceNgramEmbedding>>,
    pub(super) ffn: DeviceFfn,
    pub(super) ffn_activation: FfnActivation,
    pub(super) round_bf16: bool,
    pub(super) layer_scale: f32,
    pub(super) ple: Option<DevicePleLayer>,
    pub(super) block: Option<Box<looped::DeviceBlockLayer>>,
}

impl DeviceLayer {
    pub(super) fn single_norms(&self) -> Result<(&DeviceBuffer, &DeviceBuffer), DeviceError> {
        match &self.residual {
            DeviceResidual::Single {
                attn_norm,
                ffn_norm,
            } => Ok((attn_norm, ffn_norm)),
            DeviceResidual::Streams { .. } => {
                Err(shape("residual", "expected single-stream layer norms"))
            }
        }
    }
}

/// A layer's feed-forward block.
pub(super) enum DeviceFfn {
    /// A gated FFN resident on the device.
    Dense(Box<DenseFfn>),
    /// A dense gated FFN kept in host memory when the full model exceeds
    /// device VRAM; single-token decode and small/fallback batches run on the
    /// CPU while batched prefill streams matrices over PCIe to GPU Tensor Cores.
    HostDense(Box<HostDenseFfn>),
    /// Routed experts left in host memory and run on the CPU. See
    /// [`HostRoutedFfn`].
    HostRouted(Box<HostRoutedFfn>),
    /// Routed experts resident on the device (`NVFP4`/`MXFP8` or level-table
    /// `nq4`/`tq`).
    DeviceRouted(Box<DeviceRoutedFfn>),
}

/// A dense gated FFN resident on the device.
pub(super) struct DenseFfn {
    pub(super) up: Resident,
    pub(super) gate: Resident,
    pub(super) down: Resident,
    pub(super) width: usize,
}

struct HostDenseBufs {
    pinned_in: PinnedBuffer,
    pinned_out: PinnedBuffer,
    d2h_event: StreamEvent,
    h2d_event: StreamEvent,
    h2d_pending: bool,
    host_in: Vec<f32>,
    host_out: Vec<f32>,
    scratch: mantle_engine::forward::DenseFfnHostScratch,
}

impl Drop for HostDenseBufs {
    fn drop(&mut self) {
        drop_pending_h2d(Some(&self.h2d_event), &mut self.h2d_pending);
    }
}

/// A dense gated FFN kept in host memory and evaluated on CPU threads.
pub(super) struct HostDenseFfn {
    pub(super) up: Weight,
    pub(super) gate: Weight,
    pub(super) down: Weight,
    pub(super) hidden: usize,
    bufs: std::cell::RefCell<HostDenseBufs>,
}

impl HostDenseFfn {
    pub(super) fn new(
        cuda: &Cuda,
        up: Weight,
        gate: Weight,
        down: Weight,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let width = up.rows();
        Ok(Self {
            up,
            gate,
            down,
            hidden,
            bufs: std::cell::RefCell::new(HostDenseBufs {
                pinned_in: cuda.alloc_pinned_f32(hidden)?,
                pinned_out: cuda.alloc_pinned_f32(hidden)?,
                d2h_event: StreamEvent::new(cuda)?,
                h2d_event: StreamEvent::new(cuda)?,
                h2d_pending: false,
                host_in: Vec::new(),
                host_out: Vec::new(),
                scratch: mantle_engine::forward::DenseFfnHostScratch::new(hidden, width),
            }),
        })
    }

    pub(super) fn weight_bytes(&self) -> usize {
        self.up
            .raw()
            .len()
            .saturating_add(self.gate.raw().len())
            .saturating_add(self.down.raw().len())
    }

    pub(super) fn run_single(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        activation: FfnActivation,
        round_bf16: bool,
    ) -> Result<(), DeviceError> {
        self.run_single_scaled(cuda, x_dev, y_dev, activation, round_bf16, 1.0, 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_single_scaled(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        activation: FfnActivation,
        round_bf16: bool,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let mut bufs = self.bufs.borrow_mut();
        let HostDenseBufs {
            pinned_in,
            pinned_out,
            d2h_event,
            h2d_event,
            h2d_pending,
            scratch,
            ..
        } = &mut *bufs;
        x_dev.download_f32_into_pinned(cuda, pinned_in, hidden)?;
        d2h_event.record(cuda)?;
        d2h_event.synchronize()?;
        if *h2d_pending {
            h2d_event.synchronize()?;
            *h2d_pending = false;
        }
        mantle_engine::forward::dense_ffn_host_scaled(
            &mut pinned_out.as_mut_slice()[..hidden],
            &self.up,
            &self.gate,
            &self.down,
            &pinned_in.as_slice()[..hidden],
            activation == FfnActivation::Gelu,
            round_bf16,
            mlp_gate_scale,
            mlp_down_scale,
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN: {err}")))?;
        y_dev.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
        h2d_event.record(cuda)?;
        *h2d_pending = true;
        Ok(())
    }

    /// Evaluates one prefetched host-dense FFN layer by running `up` on the GPU
    /// concurrently with `gate` on the CPU, then finishing activation + `down`
    /// on the CPU while `copy_stream` prefetches the next scheduled layer.
    ///
    /// Returns `Ok(true)` when auto-calibration determined that hybrid decode
    /// should be disabled (`stride == 0`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hybrid_up_on_gpu(
        &self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        layer_idx: usize,
        tail: &[DeviceLayer],
        activation: FfnActivation,
        round_bf16: bool,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        ffn_up_dev: &mut DeviceBuffer,
        bf16_act: &mut DeviceBuffer,
        x_quant: &mut DeviceBuffer,
        x_scale: &mut DeviceBuffer,
        prefetch: &mut HostDenseDecodePrefetch,
    ) -> Result<bool, DeviceError> {
        let in_flight = prefetch
            .in_flight
            .take()
            .ok_or_else(|| shape("host_dense_decode", "missing in-flight prefetch"))?;
        debug_assert_eq!(in_flight.layer_idx, layer_idx);
        let ev = in_flight.ev;
        debug_assert_eq!(in_flight.slot_idx, ev % prefetch.slots.len().max(1));
        let hidden = self.hidden;
        let width = self.up.rows();
        let mut bufs = self.bufs.borrow_mut();
        let HostDenseBufs {
            pinned_in,
            pinned_out,
            d2h_event,
            h2d_event,
            h2d_pending,
            scratch,
            ..
        } = &mut *bufs;

        let probe_start = if prefetch.full_gpu_calib.is_sampling() {
            let _ = cuda.synchronize();
            Some(Instant::now())
        } else {
            None
        };

        // Step 1: Queue `D2H(norm -> pinned_in)` before waiting on `h2d_done`
        // so the CPU can start `gate[L]` immediately.
        x_dev.download_f32_into_pinned(cuda, pinned_in, hidden)?;
        d2h_event.record(cuda)?;

        // Step 2: Wait for `up[L]` H2D on the compute stream, compute
        // `y_up = up[L] @ norm`, record `compute_done[ev]` (even on error so
        // `copy_stream` / `drain` stay ordered), and D2H `y_up` into `pinned_up`.
        if prefetch.h2d_pending[ev] {
            prefetch.h2d_done[ev].wait_on(cuda.stream)?;
        }
        let matvec_res = matvec_selected_ready(
            cuda,
            blas,
            mode,
            &in_flight.resident,
            ffn_up_dev,
            x_dev,
            bf16_act,
            x_quant,
            x_scale,
            None,
        );
        let compute_ev_res = prefetch.compute_done[ev].record(cuda.stream);
        if compute_ev_res.is_ok() {
            prefetch.compute_pending[ev] = true;
        }
        matvec_res?;
        compute_ev_res?;
        ffn_up_dev.download_f32_into_pinned(cuda, &mut prefetch.pinned_up, width)?;
        prefetch.d2h_up_done.record(cuda)?;
        prefetch.d2h_up_pending = true;

        // Step 3: Immediately queue `L_next` on `copy_stream` unless we are in
        // full-GPU auto-calibration (so we can switch to `gate[L_next]` cleanly
        // right after this probe layer completes).
        let next_candidate = find_next_eligible_host_dense(layer_idx, tail, prefetch.stride);
        let deferred_next = if probe_start.is_some() {
            None
        } else {
            match next_candidate {
                Some((l_next, next_host)) => {
                    if prefetch.slots.len() >= 2 {
                        let _ = prefetch.prefetch_layer_full(cuda, l_next, next_host)?;
                        None
                    } else if prefetch.try_prefetch_pinned_after_compute(l_next)? {
                        None
                    } else {
                        Some((l_next, next_host))
                    }
                }
                None => None,
            }
        };

        // Step 4: CPU waits for `pinned_in` and runs `gate[L]` in parallel with
        // GPU `up[L]` and `D2H(ffn_up)`.
        d2h_event.synchronize()?;
        let t_gate = (!prefetch.calibrated).then(Instant::now);
        mantle_engine::forward::dense_ffn_host_gate(
            &self.gate,
            &pinned_in.as_slice()[..hidden],
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN gate: {err}")))?;
        let gate_ms = t_gate.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

        // Step 5: Wait for `y_up` D2H, clear slot-`ev` pending flags, drop
        // `in_flight.resident`, read calibration DMA timing, launch any
        // deferred `L_next` prefetch, and ensure `pinned_out` is free.
        prefetch.d2h_up_done.synchronize()?;
        prefetch.d2h_up_pending = false;
        prefetch.h2d_pending[ev] = false;
        prefetch.compute_pending[ev] = false;
        drop(in_flight.resident);
        let pcie_ms = if in_flight.timed {
            prefetch
                .timing
                .as_ref()
                .and_then(|pair| pair[ev].elapsed_ms().ok())
        } else {
            None
        };
        if let Some((l_next, next_host)) = deferred_next {
            let _ = prefetch.prefetch_layer_full(cuda, l_next, next_host);
        }
        if *h2d_pending {
            h2d_event.synchronize()?;
            *h2d_pending = false;
        }

        // Step 6: Finish activation + `down[L]` on CPU and update calibration.
        let t_down = (!prefetch.calibrated).then(Instant::now);
        mantle_engine::forward::dense_ffn_host_finish_with_up(
            &mut pinned_out.as_mut_slice()[..hidden],
            &self.down,
            &mut prefetch.pinned_up.as_mut_slice()[..width],
            activation == FfnActivation::Gelu,
            round_bf16,
            mlp_gate_scale,
            mlp_down_scale,
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN finish: {err}")))?;
        let down_ms = t_down.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

        let mut should_disable = false;
        if prefetch.forced_stride.is_none()
            && !prefetch.calibrated
            && let Some(pcie_ms) = pcie_ms
        {
            prefetch.calib_samples += 1;
            prefetch.calib_pcie_ms += pcie_ms;
            prefetch.calib_cpu_ms += gate_ms + down_ms;
            prefetch.calib_stage_ms += in_flight.cpu_stage_ms;
            if prefetch.calib_samples >= prefetch.calib_target {
                let samples = prefetch.calib_samples as f64;
                let chosen = choose_stride(
                    prefetch.calib_pcie_ms / samples,
                    prefetch.calib_cpu_ms / samples,
                    prefetch.calib_stage_ms / samples,
                );
                prefetch.calibrated = true;
                if chosen == 0 {
                    // Defer disabling until after full-GPU auto-calibration has had
                    // a chance to measure whether 3-matrix GPU streaming wins.
                    if !prefetch.full_gpu_calib.is_sampling() {
                        should_disable = true;
                    }
                } else {
                    prefetch.stride = chosen;
                }
            }
        }

        // Step 7: Queue `H2D(pinned_out -> proj)` and record completion event.
        y_dev.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
        h2d_event.record(cuda)?;
        *h2d_pending = true;

        if let Some(t0) = probe_start {
            let _ = cuda.synchronize();
            let layer_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let transitioned = prefetch.full_gpu_calib.record_sample(layer_ms);
            if let Some((l_next, next_host)) =
                find_next_eligible_host_dense(layer_idx, tail, prefetch.stride.max(1))
            {
                if matches!(
                    transitioned,
                    Some(FullGpuCalibPhase::SamplingFullGpu { .. })
                ) {
                    let _ = prefetch.prefetch_gate_full_gpu(cuda, l_next, next_host, 0)?;
                } else {
                    let _ = prefetch.prefetch_layer_full(cuda, l_next, next_host)?;
                }
            }
        }
        Ok(should_disable)
    }

    /// Evaluates all three matrices (`gate -> up -> down`) of one host-dense
    /// FFN layer on the GPU by double-buffering across two matrix-sized
    /// `StagedWeightSlot`s on `copy_stream`. Eliminates all D2H/H2D activation
    /// copies and overlaps `L_next.gate` H2D with `L.down` and subsequent layers.
    #[allow(clippy::too_many_arguments)]
    fn run_full_gpu_pipelined(
        &self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        layer_idx: usize,
        tail: &[DeviceLayer],
        activation: FfnActivation,
        round_bf16: bool,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        ffn_up_dev: &mut DeviceBuffer,
        bf16_act: &mut DeviceBuffer,
        x_quant: &mut DeviceBuffer,
        x_scale: &mut DeviceBuffer,
        prefetch: &mut HostDenseDecodePrefetch,
    ) -> Result<(), DeviceError> {
        let in_flight_gate = prefetch
            .in_flight
            .take()
            .ok_or_else(|| shape("host_dense_decode", "missing in-flight gate prefetch"))?;
        debug_assert_eq!(in_flight_gate.layer_idx, layer_idx);
        debug_assert_eq!(in_flight_gate.kind, DenseMatrixKind::Gate);
        let ev_g = in_flight_gate.ev;
        let ev_u = ev_g ^ 1;
        let hidden = self.hidden;
        let width = self.up.rows();
        prefetch.ensure_full_gpu_scratch(cuda, width)?;

        let probe_start = if prefetch.full_gpu_calib.is_sampling() {
            let _ = cuda.synchronize();
            Some(Instant::now())
        } else {
            None
        };

        // 1. Enqueue `L.up` into `slot[ev_u]` on `copy_stream` (waiting `compute_done[ev_u]`).
        let in_flight_up = prefetch
            .enqueue_matrix(cuda, layer_idx, DenseMatrixKind::Up, self, ev_u, false)?
            .ok_or_else(|| shape("host_dense_decode", "failed to stage up matrix"))?;

        // 2. Wait `h2d_done[ev_g]` on `cuda.stream`, compute `L.gate -> gate_dev`,
        //    record `compute_done[ev_g]`, and release `gate` resident handle.
        if prefetch.h2d_pending[ev_g] {
            prefetch.h2d_done[ev_g].wait_on(cuda.stream)?;
        }
        let gate_res = {
            let gate_dev = prefetch.gate_dev.as_mut().expect("allocated");
            let mut r = matvec_selected_ready(
                cuda,
                blas,
                mode,
                &in_flight_gate.resident,
                gate_dev,
                x_dev,
                bf16_act,
                x_quant,
                x_scale,
                None,
            );
            if r.is_ok() && round_bf16 {
                r = round_bf16_n(cuda, gate_dev, width).map_err(DeviceError::from);
            }
            if r.is_ok() && mlp_gate_scale != 1.0 {
                r = scale_f32_in_place_n(cuda, gate_dev, mlp_gate_scale, width)
                    .map_err(DeviceError::from);
            }
            r
        };
        let c_res = prefetch.compute_done[ev_g].record(cuda.stream);
        if c_res.is_ok() {
            prefetch.compute_pending[ev_g] = true;
        }
        drop(in_flight_gate.resident);
        gate_res?;
        c_res?;

        // 3. Enqueue `L.down` into `slot[ev_g]` on `copy_stream` (waiting `compute_done[ev_g]`).
        let in_flight_down = prefetch
            .enqueue_matrix(cuda, layer_idx, DenseMatrixKind::Down, self, ev_g, false)?
            .ok_or_else(|| shape("host_dense_decode", "failed to stage down matrix"))?;

        // 4. Wait `h2d_done[ev_u]` on `cuda.stream`, compute `L.up -> ffn_up_dev`,
        //    run GPU activation (+ fused int8 quantise when eligible), record
        //    `compute_done[ev_u]`, and release `up` resident handle.
        if prefetch.h2d_pending[ev_u] {
            prefetch.h2d_done[ev_u].wait_on(cuda.stream)?;
        }
        let blocks = width.div_ceil(32);
        let fused_quant = (mode == Int8Decode::Fast
            && !round_bf16
            && x_quant.len >= blocks * 32
            && x_scale.len >= blocks
            && quantised_width(&in_flight_down.resident) == Some(width))
        .then_some(width);
        let up_res = matvec_selected_ready(
            cuda,
            blas,
            mode,
            &in_flight_up.resident,
            ffn_up_dev,
            x_dev,
            bf16_act,
            x_quant,
            x_scale,
            None,
        );
        let act_res = if up_res.is_ok() {
            if round_bf16 {
                round_bf16_n(cuda, ffn_up_dev, width)?;
            }
            let gate_dev = prefetch.gate_dev.as_ref().expect("allocated");
            let act_dev = prefetch.act_dev.as_mut().expect("allocated");
            if fused_quant.is_some() {
                act_mul_quantize(
                    cuda,
                    match activation {
                        FfnActivation::Silu => GatedActivation::Silu,
                        FfnActivation::Gelu => GatedActivation::Gelu,
                    },
                    act_dev,
                    gate_dev,
                    ffn_up_dev,
                    QuantTarget {
                        xq: x_quant,
                        xs: x_scale,
                        cols: width,
                    },
                    width,
                )
            } else {
                let r =
                    apply_activation_mul(cuda, activation, act_dev, gate_dev, ffn_up_dev, width);
                if r.is_ok() && round_bf16 {
                    round_bf16_n(cuda, act_dev, width)?;
                }
                r
            }
        } else {
            Ok(())
        };
        let cu_res = prefetch.compute_done[ev_u].record(cuda.stream);
        if cu_res.is_ok() {
            prefetch.compute_pending[ev_u] = true;
        }
        drop(in_flight_up.resident);
        up_res?;
        act_res?;
        cu_res?;

        // 5. Enqueue `L_next.gate` into `slot[ev_u]` on `copy_stream` (overlapping
        //    with `L.down` and subsequent layers) unless we are in auto-calibration.
        if probe_start.is_none()
            && let Some((l_next, next_host)) = find_next_eligible_host_dense(layer_idx, tail, 1)
            && let Some(next_gate) = prefetch.enqueue_matrix(
                cuda,
                l_next,
                DenseMatrixKind::Gate,
                next_host,
                ev_u,
                false,
            )?
        {
            prefetch.in_flight = Some(next_gate);
        }

        // 6. Wait `h2d_done[ev_g]` on `cuda.stream`, compute `L.down -> y_dev`,
        //    record `compute_done[ev_g]`, and release `down` resident handle.
        if prefetch.h2d_pending[ev_g] {
            prefetch.h2d_done[ev_g].wait_on(cuda.stream)?;
        }
        let down_res = {
            let act_dev = prefetch.act_dev.as_ref().expect("allocated");
            let mut r = matvec_selected_ready(
                cuda,
                blas,
                mode,
                &in_flight_down.resident,
                y_dev,
                act_dev,
                bf16_act,
                x_quant,
                x_scale,
                fused_quant,
            );
            if r.is_ok() && round_bf16 {
                r = round_bf16_n(cuda, y_dev, hidden).map_err(DeviceError::from);
            }
            if r.is_ok() && mlp_down_scale != 1.0 {
                r = scale_f32_in_place_n(cuda, y_dev, mlp_down_scale, hidden)
                    .map_err(DeviceError::from);
            }
            r
        };
        let cd_res = prefetch.compute_done[ev_g].record(cuda.stream);
        if cd_res.is_ok() {
            prefetch.compute_pending[ev_g] = true;
        }
        drop(in_flight_down.resident);
        down_res?;
        cd_res?;

        if let Some(t0) = probe_start {
            let _ = cuda.synchronize();
            let layer_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let transitioned = prefetch.full_gpu_calib.record_sample(layer_ms);
            if matches!(transitioned, Some(FullGpuCalibPhase::HybridLocked)) {
                prefetch.drop_full_gpu_caches();
            }
            if let Some((l_next, next_host)) = find_next_eligible_host_dense(layer_idx, tail, 1) {
                if prefetch.is_full_gpu_active() {
                    let _ = prefetch.prefetch_gate_full_gpu(cuda, l_next, next_host, ev_u)?;
                } else {
                    let _ = prefetch.prefetch_layer_full(cuda, l_next, next_host)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn run_batch(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        n: usize,
        activation: FfnActivation,
        round_bf16: bool,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            return self.run_single(cuda, x_dev, y_dev, activation, round_bf16);
        }
        let elems = n * self.hidden;
        let mut bufs = self.bufs.borrow_mut();
        if bufs.host_in.len() < elems {
            bufs.host_in.resize(elems, 0.0);
        }
        if bufs.host_out.len() < elems {
            bufs.host_out.resize(elems, 0.0);
        }
        let HostDenseBufs {
            host_in,
            host_out,
            scratch,
            ..
        } = &mut *bufs;
        x_dev.download_f32_prefix(cuda, &mut host_in[..elems])?;
        mantle_engine::prefill::dense_ffn_host_batch(
            &mut host_out[..elems],
            &self.up,
            &self.gate,
            &self.down,
            &host_in[..elems],
            n,
            activation == FfnActivation::Gelu,
            round_bf16,
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN batch: {err}")))?;
        y_dev.upload_f32_at(cuda, 0, &host_out[..elems])?;
        Ok(())
    }
}

impl DeviceFfn {
    pub(super) fn dense(&self) -> Option<&DenseFfn> {
        match self {
            Self::Dense(ffn) => Some(ffn),
            Self::HostDense(_) | Self::HostRouted(_) | Self::DeviceRouted(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::prefill::{
        Gemm, GemmScratch, HOST_DENSE_STREAM_MIN_N, HostDenseStreamState, QuantReuse,
        host_dense_stream_env_enabled, try_run_host_dense_streamed,
    };

    fn seeded_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn make_aq4_256_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let dtype = mcf::aq_dtype(mcf::AqForm::Offset);
        let raw = mcf::encode_aq_tensor(&vals, rows, cols, dtype).expect("encode aq4-256");
        let mat = Mat::from_owned_raw(rows, cols, dtype, raw).expect("aq4 mat");
        Weight::QuantRaw {
            name: name.to_string(),
            mat,
        }
    }

    fn make_nq4_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let (dtype, raw) = mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("encode nq4");
        let mat = Mat::from_owned_raw(rows, cols, dtype, raw).expect("nq4 mat");
        Weight::QuantRaw {
            name: name.to_string(),
            mat,
        }
    }

    fn make_f16_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            raw.extend_from_slice(&mcf::float32_to_fp16(v).to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F16, raw).expect("f16 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn make_gemm_scratch(cuda: &Cuda, n: usize, hidden: usize, width: usize) -> GemmScratch {
        let widest = hidden.max(width);
        let blocks = widest.div_ceil(32);
        GemmScratch {
            bf16: vec![
                cuda.alloc_bf16(n * hidden).expect("bf16 hidden"),
                cuda.alloc_bf16(n * width).expect("bf16 width"),
            ],
            xq: cuda.alloc_i8(n * blocks * 32).expect("xq"),
            xsc: cuda.alloc_f32(n * blocks).expect("xsc"),
            xq2: cuda.alloc_i8(n * blocks * 32).expect("xq2"),
            xsc2: cuda.alloc_f32(n * blocks).expect("xsc2"),
            reuse: QuantReuse::default(),
        }
    }

    #[test]
    fn host_dense_decode_env_switch_parses_disable_values() {
        assert!(host_dense_decode_env_enabled(None));
        assert!(host_dense_decode_env_enabled(Some("1")));
        assert!(host_dense_decode_env_enabled(Some("true")));
        assert!(!host_dense_decode_env_enabled(Some("0")));
        assert!(!host_dense_decode_env_enabled(Some("false")));
        assert!(!host_dense_decode_env_enabled(Some("OFF")));
        assert!(!host_dense_decode_env_enabled(Some("no")));
        assert_eq!(host_dense_decode_stride_env(None), None);
        assert_eq!(host_dense_decode_stride_env(Some("0")), None);
        assert_eq!(host_dense_decode_stride_env(Some("abc")), None);
        assert_eq!(host_dense_decode_stride_env(Some("1")), Some(1));
        assert_eq!(host_dense_decode_stride_env(Some("2")), Some(2));
        assert_eq!(
            host_dense_decode_stride_env(Some("99")),
            Some(MAX_HOST_DENSE_DECODE_STRIDE)
        );
    }

    #[test]
    fn choose_stride_selects_optimal_stride() {
        assert_eq!(choose_stride(0.0, 2.0, 0.0), 0);
        assert_eq!(choose_stride(2.0, 0.0, 0.0), 0);
        assert_eq!(choose_stride(-1.0, 2.0, 0.0), 0);
        assert_eq!(choose_stride(2.0, 2.0, -0.1), 0);
        assert_eq!(choose_stride(f64::NAN, 2.0, 0.0), 0);
        assert_eq!(choose_stride(f64::INFINITY, 2.0, 0.0), 0);
        // Unpinned staging >= 45% of CPU gate+down disables hybrid decode.
        assert_eq!(choose_stride(1.0, 2.0, 0.9), 0);
        // Unpinned staging < 45% stays enabled.
        assert_eq!(choose_stride(1.0, 2.0, 0.5), 1);
        // Carina-like PCIe <= 1.15 * CPU gate+down -> stride 1.
        assert_eq!(choose_stride(2.3, 2.0, 0.0), 1);
        // Helix-like PCIe ~ 2.5x CPU gate+down -> stride 2.
        assert_eq!(choose_stride(5.0, 2.0, 0.0), 2);
        // Slower bus -> stride 3, and capped at 8.
        assert_eq!(choose_stride(8.0, 2.0, 0.0), 3);
        assert_eq!(choose_stride(500.0, 1.0, 0.0), MAX_HOST_DENSE_DECODE_STRIDE);
    }

    fn make_host_dense_test_layer(
        cuda: &Cuda,
        host: HostDenseFfn,
        hidden: usize,
        activation: FfnActivation,
        round_bf16: bool,
    ) -> DeviceLayer {
        DeviceLayer {
            residual: DeviceResidual::Single {
                attn_norm: cuda.alloc_f32(hidden).expect("attn_norm"),
                ffn_norm: cuda.alloc_f32(hidden).expect("ffn_norm"),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            attention: None,
            short_conv: None,
            delta_net: None,
            mamba: None,
            ngram_embed: None,
            ffn: DeviceFfn::HostDense(Box::new(host)),
            ffn_activation: activation,
            round_bf16,
            layer_scale: 1.0,
            ple: None,
            block: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_stack_token(
        cuda: &Cuda,
        blas: &Blas,
        layers: &[DeviceLayer],
        state: &mut HostDenseDecodePrefetchState,
        x_init: &[f32],
        hidden: usize,
        width: usize,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
    ) -> Vec<f32> {
        let mut x_host = x_init.to_vec();
        let x_dev = cuda.alloc_f32(hidden).expect("x_dev");
        let mut y_dev = cuda.alloc_f32(hidden).expect("y_dev");
        let mut ffn_up_dev = cuda.alloc_f32(width).expect("ffn_up_dev");
        let mut bf16_act = cuda.alloc_bf16(hidden.max(width)).expect("bf16_act");
        let blocks = hidden.max(width).div_ceil(32);
        let mut x_quant = cuda.alloc_i8(blocks * 32).expect("x_quant");
        let mut x_scale = cuda.alloc_f32(blocks).expect("x_scale");

        state.begin_token(cuda, layers, 0).expect("begin_token");
        let mut layer_out = vec![0.0f32; hidden];
        for (idx, layer) in layers.iter().enumerate() {
            let DeviceFfn::HostDense(host) = &layer.ffn else {
                unreachable!("test layers are all HostDense");
            };
            x_dev.upload(cuda, &x_host).expect("upload x");
            state
                .run_layer(
                    cuda,
                    blas,
                    Int8Decode::Fast,
                    host,
                    idx,
                    &layers[idx + 1..],
                    layer.ffn_activation,
                    layer.round_bf16,
                    mlp_gate_scale,
                    mlp_down_scale,
                    &x_dev,
                    &mut y_dev,
                    &mut ffn_up_dev,
                    &mut bf16_act,
                    &mut x_quant,
                    &mut x_scale,
                )
                .expect("run_layer");
            y_dev.download(cuda, &mut layer_out).expect("download y");
            for (dst, &delta) in x_host.iter_mut().zip(layer_out.iter()) {
                *dst += 0.25 * delta;
            }
        }
        state.end_token();
        x_host
    }

    fn run_cpu_stack_token(
        layers: &[DeviceLayer],
        x_init: &[f32],
        hidden: usize,
        width: usize,
        mlp_gate_scale: f32,
        mlp_down_scale: f32,
    ) -> Vec<f32> {
        let mut x_host = x_init.to_vec();
        let mut scratch = mantle_engine::forward::DenseFfnHostScratch::new(hidden, width);
        let mut layer_out = vec![0.0f32; hidden];
        for layer in layers {
            let DeviceFfn::HostDense(host) = &layer.ffn else {
                unreachable!("test layers are all HostDense");
            };
            mantle_engine::forward::dense_ffn_host_scaled(
                &mut layer_out,
                &host.up,
                &host.gate,
                &host.down,
                &x_host,
                layer.ffn_activation == FfnActivation::Gelu,
                layer.round_bf16,
                mlp_gate_scale,
                mlp_down_scale,
                &mut scratch,
            )
            .expect("cpu stack layer");
            for (dst, &delta) in x_host.iter_mut().zip(layer_out.iter()) {
                *dst += 0.25 * delta;
            }
        }
        x_host
    }

    fn residual_metrics(got: &[f32], expected: &[f32]) -> (f32, f32, f32) {
        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            max_abs = max_abs.max((g - e).abs());
            max_ref = max_ref.max(e.abs());
            let d = f64::from(g - e);
            let r = f64::from(e);
            sq_err += d * d;
            sq_ref += r * r;
        }
        let rel_l2 = if sq_ref > 0.0 {
            (sq_err / sq_ref).sqrt() as f32
        } else {
            0.0
        };
        (max_abs, max_ref, rel_l2)
    }

    #[test]
    fn host_dense_decode_hybrid_matches_cpu_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = Blas::new(&cuda).expect("blas");
        let hidden = 256usize;
        let width = 512usize;

        let build_layers = |kind: &str, activation: FfnActivation, round_bf16: bool| {
            (0..5usize)
                .map(|i| {
                    let base = 100 + i as u64 * 100;
                    let (up, gate, down) = match kind {
                        "aq4-256" => (
                            make_aq4_256_weight(&format!("l{i}.up"), width, hidden, base + 1),
                            make_aq4_256_weight(&format!("l{i}.gate"), width, hidden, base + 2),
                            make_aq4_256_weight(&format!("l{i}.down"), hidden, width, base + 3),
                        ),
                        "nq4-32" => (
                            make_nq4_weight(&format!("l{i}.up"), width, hidden, base + 11),
                            make_nq4_weight(&format!("l{i}.gate"), width, hidden, base + 12),
                            make_nq4_weight(&format!("l{i}.down"), hidden, width, base + 13),
                        ),
                        "f16" => (
                            make_f16_weight(&format!("l{i}.up"), width, hidden, base + 21),
                            make_f16_weight(&format!("l{i}.gate"), width, hidden, base + 22),
                            make_f16_weight(&format!("l{i}.down"), hidden, width, base + 23),
                        ),
                        _ => unreachable!(),
                    };
                    let host = HostDenseFfn::new(&cuda, up, gate, down, hidden).expect("host ffn");
                    make_host_dense_test_layer(&cuda, host, hidden, activation, round_bf16)
                })
                .collect::<Vec<_>>()
        };

        struct HybridCase {
            kind: &'static str,
            activation: FfnActivation,
            round_bf16: bool,
            gate_scale: f32,
            down_scale: f32,
            forced_stride: Option<usize>,
            allow_pin: bool,
            max_abs_tol: f32,
            rel_l2_tol: f32,
        }

        let matrix = [
            HybridCase {
                kind: "aq4-256",
                activation: FfnActivation::Silu,
                round_bf16: false,
                gate_scale: 1.0,
                down_scale: 1.0,
                forced_stride: Some(1),
                allow_pin: true,
                max_abs_tol: 0.08,
                rel_l2_tol: 0.04,
            },
            HybridCase {
                kind: "aq4-256",
                activation: FfnActivation::Gelu,
                round_bf16: true,
                gate_scale: 1.2,
                down_scale: 0.8,
                forced_stride: Some(2),
                allow_pin: true,
                max_abs_tol: 0.08,
                rel_l2_tol: 0.04,
            },
            HybridCase {
                kind: "nq4-32",
                activation: FfnActivation::Silu,
                round_bf16: false,
                gate_scale: 1.2,
                down_scale: 0.8,
                forced_stride: None,
                allow_pin: true,
                max_abs_tol: 0.08,
                rel_l2_tol: 0.04,
            },
            HybridCase {
                kind: "nq4-32",
                activation: FfnActivation::Gelu,
                round_bf16: true,
                gate_scale: 1.0,
                down_scale: 1.0,
                forced_stride: Some(1),
                allow_pin: false,
                max_abs_tol: 0.08,
                rel_l2_tol: 0.04,
            },
            HybridCase {
                kind: "f16",
                activation: FfnActivation::Silu,
                round_bf16: false,
                gate_scale: 1.2,
                down_scale: 0.8,
                forced_stride: Some(1),
                allow_pin: true,
                max_abs_tol: 5e-3,
                rel_l2_tol: 5e-3,
            },
            HybridCase {
                kind: "f16",
                activation: FfnActivation::Gelu,
                round_bf16: true,
                gate_scale: 1.0,
                down_scale: 1.0,
                forced_stride: None,
                allow_pin: false,
                max_abs_tol: 1e-2,
                rel_l2_tol: 1e-2,
            },
        ];

        for HybridCase {
            kind,
            activation,
            round_bf16,
            gate_scale: g_scale,
            down_scale: d_scale,
            forced_stride,
            allow_pin,
            max_abs_tol,
            rel_l2_tol,
        } in matrix
        {
            let layers = build_layers(kind, activation, round_bf16);
            let mut state = HostDenseDecodePrefetchState::new_for_test(
                &cuda,
                &layers,
                forced_stride,
                allow_pin,
            );
            assert!(
                matches!(state, HostDenseDecodePrefetchState::Active(_)),
                "{kind}: expected active prefetch state"
            );

            let mut x_hybrid = seeded_values(hidden, 9001, 0.5);
            let mut x_cpu = x_hybrid.clone();
            let wrong_x: Vec<f32> = x_hybrid.iter().map(|&v| -v).collect();
            let wrong_ref = run_cpu_stack_token(&layers, &wrong_x, hidden, width, g_scale, d_scale);

            for step in 0..3usize {
                x_hybrid = run_hybrid_stack_token(
                    &cuda, &blas, &layers, &mut state, &x_hybrid, hidden, width, g_scale, d_scale,
                );
                x_cpu = run_cpu_stack_token(&layers, &x_cpu, hidden, width, g_scale, d_scale);

                assert!(
                    x_hybrid.iter().all(|v| v.is_finite()) && x_cpu.iter().all(|v| v.is_finite()),
                    "{kind} step={step}: non-finite output"
                );
                let (max_abs, max_ref, rel_l2) = residual_metrics(&x_hybrid, &x_cpu);
                let (wrong_abs, _, wrong_rel_l2) = residual_metrics(&wrong_ref, &x_cpu);
                assert!(
                    max_ref > 1e-2,
                    "{kind} step={step}: degenerate reference max={max_ref}"
                );
                assert!(
                    wrong_rel_l2 > 10.0 * rel_l2.max(1e-6),
                    "{kind} step={step}: weak test sensitivity residual_rel_l2={rel_l2} vs wrong_input_rel_l2={wrong_rel_l2}"
                );
                assert!(
                    max_abs <= max_abs_tol * max_ref.max(1.0) && rel_l2 <= rel_l2_tol,
                    "{kind} {activation:?} bf16={round_bf16} scales=({g_scale},{d_scale}) stride={forced_stride:?} pin={allow_pin} step={step}: \
                     max_abs={max_abs} (max_ref={max_ref}), rel_l2={rel_l2} [wrong_input_max_abs={wrong_abs}, wrong_input_rel_l2={wrong_rel_l2}]"
                );
            }
        }
    }

    #[test]
    fn host_dense_decode_release_slot_and_resume() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = Blas::new(&cuda).expect("blas");
        let hidden = 256usize;
        let width = 512usize;

        let layers: Vec<DeviceLayer> = (0..4usize)
            .map(|i| {
                let base = 500 + i as u64 * 100;
                let host = HostDenseFfn::new(
                    &cuda,
                    make_f16_weight(&format!("r{i}.up"), width, hidden, base + 1),
                    make_f16_weight(&format!("r{i}.gate"), width, hidden, base + 2),
                    make_f16_weight(&format!("r{i}.down"), hidden, width, base + 3),
                    hidden,
                )
                .expect("host ffn");
                make_host_dense_test_layer(&cuda, host, hidden, FfnActivation::Silu, false)
            })
            .collect();

        let mut state = HostDenseDecodePrefetchState::new_for_test(&cuda, &layers, None, true);
        let x0 = seeded_values(hidden, 4242, 0.5);
        let _ = run_hybrid_stack_token(
            &cuda, &blas, &layers, &mut state, &x0, hidden, width, 1.0, 1.0,
        );

        let (saved_stride, saved_pinned_count) = match &state {
            HostDenseDecodePrefetchState::Active(p) => {
                assert!(
                    p.has_allocated_slots(),
                    "slot(s) should be allocated after decode"
                );
                assert!(p.calibrated, "auto-calibration should complete on token 0");
                let pinned_count = p.pinned_ups.iter().filter(|entry| entry.is_some()).count();
                assert!(pinned_count > 0, "expected lazily pinned up weights");
                (p.stride, pinned_count)
            }
            _ => panic!("expected Active state after token 0"),
        };

        assert!(
            state.release_device_slot(),
            "release_device_slot must report freed VRAM slot"
        );
        assert!(
            !state.release_device_slot(),
            "second release_device_slot must be a no-op"
        );
        match &state {
            HostDenseDecodePrefetchState::Active(p) => {
                assert!(!p.has_allocated_slots(), "slot(s) must be released");
                assert!(p.calibrated, "calibration must survive slot release");
                assert_eq!(p.stride, saved_stride, "stride must survive slot release");
                assert_eq!(
                    p.pinned_ups.iter().filter(|entry| entry.is_some()).count(),
                    saved_pinned_count,
                    "pinned_ups must survive slot release"
                );
            }
            _ => panic!("release_device_slot must keep state Active"),
        }

        let x1 = seeded_values(hidden, 7777, 0.5);
        let got = run_hybrid_stack_token(
            &cuda, &blas, &layers, &mut state, &x1, hidden, width, 1.2, 0.8,
        );
        let expected = run_cpu_stack_token(&layers, &x1, hidden, width, 1.2, 0.8);
        let wrong = run_cpu_stack_token(
            &layers,
            &x1.iter().map(|&v| -v).collect::<Vec<_>>(),
            hidden,
            width,
            1.2,
            0.8,
        );
        match &state {
            HostDenseDecodePrefetchState::Active(p) => {
                assert!(p.has_allocated_slots(), "slot(s) must reallocate on resume");
                assert_eq!(p.stride, saved_stride, "stride must be preserved on resume");
            }
            _ => panic!("expected Active state after resume"),
        }
        let (max_abs, max_ref, rel_l2) = residual_metrics(&got, &expected);
        let (wrong_abs, _, wrong_rel_l2) = residual_metrics(&wrong, &expected);
        assert!(
            max_abs <= 5e-3 * max_ref.max(1.0) && rel_l2 <= 5e-3,
            "resume parity failed: max_abs={max_abs} (max_ref={max_ref}), rel_l2={rel_l2} \
             [wrong_input_max_abs={wrong_abs}, wrong_input_rel_l2={wrong_rel_l2}]"
        );
    }

    #[test]
    fn host_dense_stream_env_switch_parses_disable_values() {
        assert!(host_dense_stream_env_enabled(None));
        assert!(host_dense_stream_env_enabled(Some("1")));
        assert!(host_dense_stream_env_enabled(Some("true")));
        assert!(!host_dense_stream_env_enabled(Some("0")));
        assert!(!host_dense_stream_env_enabled(Some("false")));
        assert!(!host_dense_stream_env_enabled(Some("OFF")));
        assert!(!host_dense_stream_env_enabled(Some("no")));
    }

    #[test]
    fn host_dense_streamed_prefill_matches_cpu_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = Blas::new(&cuda).expect("blas");
        let gemm = Gemm::new(&cuda, &blas, MmaTerms::One);

        let hidden = 256usize;
        let width = 512usize;
        let max_n = 32usize;
        let mut gemm_scratch = make_gemm_scratch(&cuda, max_n, hidden, width);
        let mut stream_state = HostDenseStreamState::Uninitialized;

        let x_dev = cuda.alloc_f32(max_n * hidden).expect("x_dev");
        let mut up_buf = cuda.alloc_f32(max_n * width).expect("up_buf");
        let mut gate_buf = cuda.alloc_f32(max_n * width).expect("gate_buf");
        let mut act_buf = cuda.alloc_f32(max_n * width).expect("act_buf");
        let mut down_buf = cuda.alloc_f32(max_n * hidden).expect("down_buf");

        let cases: [(&str, HostDenseFfn, f32, f32); 3] = [
            (
                "aq4-256",
                HostDenseFfn::new(
                    &cuda,
                    make_aq4_256_weight("l0.ffn_up", width, hidden, 101),
                    make_aq4_256_weight("l0.ffn_gate", width, hidden, 202),
                    make_aq4_256_weight("l0.ffn_down", hidden, width, 303),
                    hidden,
                )
                .expect("aq4 host dense"),
                0.05,
                0.03,
            ),
            (
                "nq4-32",
                HostDenseFfn::new(
                    &cuda,
                    make_nq4_weight("l1.ffn_up", width, hidden, 404),
                    make_nq4_weight("l1.ffn_gate", width, hidden, 505),
                    make_nq4_weight("l1.ffn_down", hidden, width, 606),
                    hidden,
                )
                .expect("nq4 host dense"),
                0.05,
                0.03,
            ),
            (
                "f16",
                HostDenseFfn::new(
                    &cuda,
                    make_f16_weight("l2.ffn_up", width, hidden, 707),
                    make_f16_weight("l2.ffn_gate", width, hidden, 808),
                    make_f16_weight("l2.ffn_down", hidden, width, 909),
                    hidden,
                )
                .expect("f16 host dense"),
                1e-3,
                1e-3,
            ),
        ];

        // Below `HOST_DENSE_STREAM_MIN_N`, streaming declines so callers stay on
        // the CPU path.
        let small_n = HOST_DENSE_STREAM_MIN_N - 1;
        let declined = try_run_host_dense_streamed(
            &gemm,
            &mut gemm_scratch,
            &mut stream_state,
            &cases[0].1,
            &x_dev,
            &mut up_buf,
            &mut gate_buf,
            &mut act_buf,
            &mut down_buf,
            small_n,
            0,
            FfnActivation::Silu,
            false,
            1.0,
            1.0,
        )
        .expect("small-n gate");
        assert!(!declined, "n={small_n} must fall back to CPU");

        let mut cpu_scratch = mantle_engine::forward::DenseFfnHostScratch::new(hidden, width);

        for (layer_idx, (label, host, max_abs_tol, rel_l2_tol)) in cases.iter().enumerate() {
            for &n in &[8usize, 32usize] {
                let x_host =
                    seeded_values(n * hidden, 1000 + layer_idx as u64 * 37 + n as u64, 0.5);
                x_dev.upload_f32_at(&cuda, 0, &x_host).expect("upload x");
                cuda.synchronize().expect("sync x upload");

                for &activation in &[FfnActivation::Silu, FfnActivation::Gelu] {
                    let streamed = try_run_host_dense_streamed(
                        &gemm,
                        &mut gemm_scratch,
                        &mut stream_state,
                        host,
                        &x_dev,
                        &mut up_buf,
                        &mut gate_buf,
                        &mut act_buf,
                        &mut down_buf,
                        n,
                        layer_idx,
                        activation,
                        false,
                        1.0,
                        1.0,
                    )
                    .expect("streamed host dense FFN");
                    assert!(
                        streamed,
                        "{label} n={n} {activation:?}: expected GPU streamed path"
                    );

                    let mut got = vec![0.0f32; n * hidden];
                    down_buf
                        .download_f32_prefix(&cuda, &mut got)
                        .expect("download gpu output");

                    let mut expected = vec![0.0f32; n * hidden];
                    mantle_engine::prefill::dense_ffn_host_batch(
                        &mut expected,
                        &host.up,
                        &host.gate,
                        &host.down,
                        &x_host,
                        n,
                        activation == FfnActivation::Gelu,
                        false,
                        &mut cpu_scratch,
                    )
                    .expect("cpu reference");

                    let mut max_abs_err = 0.0f32;
                    let mut max_ref = 0.0f32;
                    let mut sq_err = 0.0f64;
                    let mut sq_ref = 0.0f64;
                    for (&g, &e) in got.iter().zip(expected.iter()) {
                        assert!(
                            g.is_finite() && e.is_finite(),
                            "{label} n={n} {activation:?}: non-finite value got={g} ref={e}"
                        );
                        max_abs_err = max_abs_err.max((g - e).abs());
                        max_ref = max_ref.max(e.abs());
                        let diff = f64::from(g - e);
                        let rv = f64::from(e);
                        sq_err += diff * diff;
                        sq_ref += rv * rv;
                    }
                    assert!(
                        max_ref > 1e-2,
                        "{label} n={n} {activation:?}: degenerate reference max={max_ref}"
                    );
                    let rel_l2 = (sq_err / sq_ref).sqrt() as f32;
                    assert!(
                        max_abs_err <= max_abs_tol * max_ref.max(1.0) && rel_l2 <= *rel_l2_tol,
                        "{label} n={n} {activation:?}: max_abs_err={max_abs_err} (max_ref={max_ref}), rel_l2={rel_l2}"
                    );
                }
            }
        }
    }
}
