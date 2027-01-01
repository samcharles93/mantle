//! Minimal bindings over the CUDA runtime and the preserved kernel launches.
//!
//! Only the calls this crate needs are declared. The kernel entry points are the
//! `extern "C"` launch wrappers compiled from `kernels/*.cu` by `build.rs`, which
//! is why no driver-API loading or module management is required.

use std::ffi::{CStr, c_char, c_void};

pub(crate) type CudaStream = *mut c_void;
pub(crate) type CudaGraph = *mut c_void;
pub(crate) type CudaGraphExec = *mut c_void;
pub(crate) type CudaEvent = *mut c_void;

pub(crate) const CUDA_SUCCESS: i32 = 0;
pub(crate) const CUDA_DEV_ATTR_CLOCK_RATE: i32 = 13;
pub(crate) const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: i32 = 16;
pub(crate) const CUDA_DEV_ATTR_MEMORY_CLOCK_RATE: i32 = 36;
pub(crate) const CUDA_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH: i32 = 37;
pub(crate) const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub(crate) const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub(crate) const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub(crate) const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub(crate) const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub(crate) const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
pub(crate) const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
pub(crate) const CUDA_ERROR_NOT_READY: i32 = 600;

/// FFI layout matching `AttnDecodeArgs` in `cuda/kernels/softmax.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AttnDecodeArgsC {
    pub(crate) q: *const f32,
    pub(crate) cache_k_f16: *const u16,
    pub(crate) cache_v_f16: *const u16,
    pub(crate) cache_k_q8: *const i8,
    pub(crate) cache_v_q8: *const i8,
    pub(crate) cache_k_scales: *const f32,
    pub(crate) cache_v_scales: *const f32,
    pub(crate) out: *mut f32,
    pub(crate) part_acc: *mut f32,
    pub(crate) part_m: *mut f32,
    pub(crate) part_l: *mut f32,
    pub(crate) pos: i32,
    pub(crate) start: i32,
    pub(crate) kv_stride: i32,
    pub(crate) head_dim: i32,
    pub(crate) n_head: i32,
    pub(crate) kv_heads: i32,
    pub(crate) cache_len: i32,
    pub(crate) scale: f32,
    pub(crate) softcap: f32,
    pub(crate) use_q8_k: i32,
    pub(crate) use_q8_v: i32,
    pub(crate) n_chunks: i32,
    pub(crate) gqa: i32,
    pub(crate) ring: i32,
    pub(crate) sinks: *const f32,
    pub(crate) rel_states: *const f32,
    pub(crate) rel_proj: *const f32,
    pub(crate) d_rel: i32,
    pub(crate) rel_extent: i32,
    pub(crate) pos_ptr: *const i32,
    pub(crate) window: i32,
    pub(crate) out_gate: *const f32,
    pub(crate) out_xq: *mut i8,
    pub(crate) out_xs: *mut f32,
    pub(crate) gate_per_head: i32,
    pub(crate) selected_pos: *const i32,
    pub(crate) key_valid: *const u8,
    pub(crate) selected_rows: i32,
    pub(crate) selected_stride: i32,
    // Sparse QSA graph mode: selection length = sel_len_base + (pos+1) % sel_mod.
    pub(crate) sel_len_base: i32,
    pub(crate) sel_mod: i32,
    pub(crate) cache_k_fp4: *const u8,
    pub(crate) cache_v_fp4: *const u8,
    pub(crate) cache_k_fp4_scales: *const u8,
    pub(crate) cache_v_fp4_scales: *const u8,
    pub(crate) kv_head_stride: usize,
}

/// FFI layout matching `InklingLocalQkvrArgs` in `cuda/kernels/shortconv.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct InklingLocalQkvrArgsC {
    pub(crate) q: *mut f32,
    pub(crate) q_clip_scale: *const f32,
    pub(crate) k: *mut f32,
    pub(crate) k_conv_w: *const f32,
    pub(crate) k_conv_state: *mut f32,
    pub(crate) v: *mut f32,
    pub(crate) v_conv_w: *const f32,
    pub(crate) v_conv_state: *mut f32,
    pub(crate) rel: *mut f32,
    pub(crate) rel_clip_scale: *const f32,
    pub(crate) k_q_cache: *mut i8,
    pub(crate) k_scales: *mut f32,
    pub(crate) v_q_cache: *mut i8,
    pub(crate) v_scales: *mut f32,
    pub(crate) pos_ptr: *const i32,
    pub(crate) cache_pos: i32,
    pub(crate) cache_len: i32,
    pub(crate) kv_stride: i32,
    pub(crate) blocks_per_row: i32,
    pub(crate) n_head: i32,
    pub(crate) kv_heads: i32,
    pub(crate) head_dim: i32,
    pub(crate) d_rel: i32,
    pub(crate) kernel: i32,
    pub(crate) qk_threshold: f32,
    pub(crate) rel_threshold: f32,
    pub(crate) eps: f32,
}

/// Per-expert slice descriptor for device-indexed level-table MoE kernels.
/// Matches `QuantTableExpertDesc` in `cuda/kernels/quant_decode.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuantTableExpertDesc {
    pub(crate) q_off: u64,
    pub(crate) scale_off: u64,
    pub(crate) groups_per_row: i32,
    pub(crate) gshift: i32,
    pub(crate) format: i32,
    pub(crate) pad: i32,
}

unsafe extern "C" {
    pub(crate) fn mantleCudaNvtxPush(label: *const c_char) -> i32;
    pub(crate) fn mantleCudaNvtxPop() -> i32;
    pub(crate) fn mantleCudaQuantReuseNext();
    pub(crate) fn mantleCudaProfileArmSplit(event: CudaEvent);
    pub(crate) fn mantleCudaProfileDisarmSplit() -> i32;
    pub(crate) fn cudaGetDeviceCount(count: *mut i32) -> i32;
    pub(crate) fn cudaGetDevice(device: *mut i32) -> i32;
    pub(crate) fn cudaDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    pub(crate) fn cudaEventCreate(event: *mut CudaEvent) -> i32;
    pub(crate) fn cudaEventCreateWithFlags(event: *mut CudaEvent, flags: u32) -> i32;
    pub(crate) fn cudaEventDestroy(event: CudaEvent) -> i32;
    pub(crate) fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> i32;
    pub(crate) fn cudaEventSynchronize(event: CudaEvent) -> i32;
    pub(crate) fn cudaEventQuery(event: CudaEvent) -> i32;
    pub(crate) fn cudaEventElapsedTime(ms: *mut f32, start: CudaEvent, end: CudaEvent) -> i32;
    pub(crate) fn cudaGetErrorString(code: i32) -> *const c_char;
    /// Returns and clears the runtime's last-error slot.
    pub(crate) fn cudaGetLastError() -> i32;
    pub(crate) fn cudaStreamCreateWithFlags(stream: *mut CudaStream, flags: u32) -> i32;
    pub(crate) fn cudaStreamDestroy(stream: CudaStream) -> i32;
    pub(crate) fn cudaStreamWaitEvent(stream: CudaStream, event: CudaEvent, flags: u32) -> i32;
    pub(crate) fn cudaStreamSynchronize(stream: CudaStream) -> i32;
    pub(crate) fn cudaStreamBeginCapture(stream: CudaStream, mode: i32) -> i32;
    pub(crate) fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> i32;
    pub(crate) fn cudaGraphInstantiateWithFlags(
        exec: *mut CudaGraphExec,
        graph: CudaGraph,
        flags: u64,
    ) -> i32;
    pub(crate) fn cudaGraphLaunch(exec: CudaGraphExec, stream: CudaStream) -> i32;
    pub(crate) fn cudaGraphDestroy(graph: CudaGraph) -> i32;
    pub(crate) fn cudaGraphExecDestroy(exec: CudaGraphExec) -> i32;
    pub(crate) fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    pub(crate) fn cudaFree(ptr: *mut c_void) -> i32;
    pub(crate) fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> i32;
    pub(crate) fn cudaFreeHost(ptr: *mut c_void) -> i32;
    pub(crate) fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantle_memcpy_batch_async(
        dsts: *const *mut c_void,
        srcs: *const *const c_void,
        sizes: *const usize,
        count: usize,
        is_h2d: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn cudaMemsetAsync(
        dst: *mut c_void,
        value: i32,
        count: usize,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;

    // cuBLAS. Dense projections use `cublasGemmEx`; the safe wrapper in
    // `blas` preserves that call shape for consistent GEMM accumulation.
    pub(crate) fn cublasCreate_v2(handle: *mut *mut c_void) -> i32;
    pub(crate) fn cublasDestroy_v2(handle: *mut c_void) -> i32;
    pub(crate) fn cublasSetStream_v2(handle: *mut c_void, stream: CudaStream) -> i32;
    pub(crate) fn cublasGemmEx(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        atype: i32,
        lda: i32,
        b: *const c_void,
        btype: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        ctype: i32,
        ldc: i32,
        compute_type: i32,
        algo: i32,
    ) -> i32;

    // Normalisation and elementwise kernels.
    pub(crate) fn mantleCudaRMSNormF32(
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        eps: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRMSNormBatchedF32(
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        eps: f32,
        head_dim: i32,
        n_heads: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRMSNormResidualF32(
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        eps: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRMSNormBatchedPairF32(
        out_q: *mut f32,
        x_q: *const f32,
        w_q: *const f32,
        out_k: *mut f32,
        x_k: *const f32,
        w_k: *const f32,
        eps: f32,
        head_dim: i32,
        n_heads_q: i32,
        n_heads_k: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaRMSNormGatedHeadsQuantF32(
        out: *mut f32,
        y: *const f32,
        z: *const f32,
        weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        eps: f32,
        head_dim: i32,
        n_heads: i32,
        norm_before_gate: i32,
        sigmoid_gate: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAddVectorsF32(
        dst: *mut f32,
        src: *const f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaScaleAddF32(
        dst: *mut f32,
        src: *const f32,
        scale: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRoundBF16InPlaceF32(data: *mut f32, n: i32, stream: CudaStream) -> i32;
    pub(crate) fn mantleCudaScaleRoundBF16InPlaceF32(
        data: *mut f32,
        scale: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRepeatStreamsF32(
        dst: *mut f32,
        src: *const f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaRMSNormGroupedQuantInjectF32(
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        inject_bf16: *const u16,
        partial_inj: *mut f32,
        eps: f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamWriteBackRmsNormGroupedQuantInjectF32(
        out: *mut f32,
        x: *mut f32,
        wb_out: *const f32,
        wb_inject: *const f32,
        weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        inject_bf16: *const u16,
        partial_inj: *mut f32,
        eps: f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamRmsNormGroupedQuantRht64F32(
        out: *mut f32,
        x: *mut f32,
        wb_out: *const f32,
        wb_inject: *const f32,
        weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        eps: f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        write_back: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixDownInjectTableDp4aF32(
        down_out: *mut f32,
        inject_out: *mut f32,
        down_q: *const u8,
        down_s: *const u16,
        inj_q: *const u8,
        inj_s: *const u16,
        normed_xq: *const i8,
        normed_xs: *const f32,
        format: i32,
        group: i32,
        rank: i32,
        width: i32,
        down_bpr: i32,
        streams: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixUpReduceQuantTableDp4aF32(
        mixed: *mut f32,
        out_xq: *mut i8,
        out_xs: *mut f32,
        low: *const f32,
        normed: *const f32,
        up_q: *const u8,
        up_s: *const u16,
        format: i32,
        group: i32,
        hidden: i32,
        rank: i32,
        up_bpr: i32,
        streams: i32,
        out_rht64: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixDownInjectDp4aF32(
        down_out: *mut f32,
        inject_out: *mut f32,
        down_q: *const i8,
        down_s: *const f32,
        inject_bf16: *const u16,
        normed: *const f32,
        normed_xq: *const i8,
        normed_xs: *const f32,
        rank: i32,
        width: i32,
        down_bpr: i32,
        streams: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixUpReduceQuantDp4aF32(
        mixed: *mut f32,
        out_xq: *mut i8,
        out_xs: *mut f32,
        low: *const f32,
        normed: *const f32,
        up_q: *const i8,
        up_s: *const f32,
        hidden: i32,
        rank: i32,
        up_bpr: i32,
        streams: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixDownInjectBatchMmaF32(
        down_out: *mut f32,
        low_xq: *mut i8,
        low_xsc: *mut f32,
        inject_out: *mut f32,
        scratch: *mut f32,
        down_q: *const i8,
        down_s: *const f32,
        inject_bf16: *const u16,
        normed: *const f32,
        normed_xq: *const i8,
        normed_xsc: *const f32,
        rank: i32,
        n: i32,
        width: i32,
        down_bpr: i32,
        streams: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixUpReduceBatchMmaF32(
        out: *mut f32,
        up_q: *const i8,
        up_s: *const f32,
        low_xq: *const i8,
        low_xsc: *const f32,
        normed: *const f32,
        hidden: i32,
        n: i32,
        rank: i32,
        up_bpr: i32,
        streams: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaStreamMixActivationQuantF32(
        down: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        rank: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStreamMixReduceQuantF32(
        mixed: *mut f32,
        up: *const f32,
        normed: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaStreamInjectWeightsF32(
        logits: *mut f32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaStreamWriteBackF32(
        state: *mut f32,
        out: *const f32,
        inject: *const f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNgramGateValueF32(
        gated: *mut f32,
        key_normed: *const f32,
        query_normed: *const f32,
        value: *const f32,
        hidden: i32,
        streams: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalConvDilatedStepF32(
        input: *const f32,
        weight: *const f32,
        state: *mut f32,
        out: *mut f32,
        channels: i32,
        klen: i32,
        dilation: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalConvDilatedStepSnapsF32(
        input: *const f32,
        weight: *const f32,
        state: *mut f32,
        out: *mut f32,
        state_snaps: *mut f32,
        channels: i32,
        klen: i32,
        dilation: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalConvDilatedStepPtrsF32(
        input: *const f32,
        weight: *const f32,
        state_ptrs: *const *mut f32,
        out: *mut f32,
        channels: i32,
        klen: i32,
        dilation: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaNgramResidualSiluAddF32(
        state: *mut f32,
        gated: *const f32,
        conv: *const f32,
        width: usize,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaGatherEngramRowsF32(
        out: *mut f32,
        cache_slots: *mut f32,
        miss_rows: *const f32,
        gather_idx: *const i32,
        miss_dest_slot: *const i32,
        n_rows: i32,
        n_misses: i32,
        cache_cap: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaCopyStridedRowsF32(
        dst: *mut f32,
        src: *const f32,
        rows: i32,
        width: i32,
        src_stride: i64,
        src_offset: i64,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaSiluF32InPlace(x: *mut f32, n: i32, stream: CudaStream) -> i32;
    pub(crate) fn mantleCudaSiluMulF32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaGeluMulF32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaScaleF32InPlace(
        x: *mut f32,
        n: i32,
        scale: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttnGateScaleQuantF32(
        attn: *mut f32,
        gate: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n_rows: i32,
        q_dim: i32,
        n_head: i32,
        head_dim: i32,
        per_head: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaTranspose3DF32(
        dst: *mut f32,
        src: *const f32,
        d0: i32,
        d1: i32,
        d2: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaConvertF32ToF16(
        input: *const f32,
        out: *mut u16,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaConvertF32ToBF16(
        input: *const f32,
        out: *mut u16,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaConvertBF16ToF32(
        input: *const u16,
        out: *mut f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaSoftmaxRowsF32(
        data: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaLogitSoftcapF32(
        data: *mut f32,
        softcap: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaArgMaxF32(
        x: *const f32,
        n: i32,
        out_idx: *mut i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaArgMaxRowsF32(
        x: *const f32,
        rows: i32,
        n: i32,
        stride: i32,
        out_idx: *mut i32,
        stream: CudaStream,
    ) -> i32;

    // Fused RMSNorm + matvec.
    pub(crate) fn launchFusedRMSNormMatVecBF16(
        out: *mut f32,
        w: *const u16,
        x: *const f32,
        norm_weight: *const f32,
        eps: f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn launchFusedRMSNormMatVecF32(
        out: *mut f32,
        w: *const f32,
        x: *const f32,
        norm_weight: *const f32,
        eps: f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;

    // Single-vector quantized matvec and dequantization.
    pub(crate) fn mantleCudaQuantMatVecInt8BlocksF32(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecInt8BlocksF32Legacy(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecInt8BlocksF32Multi(
        q0: *const i8,
        s0: *const f32,
        y0: *mut f32,
        rows0: i32,
        q1: *const i8,
        s1: *const f32,
        y1: *mut f32,
        rows1: i32,
        q2: *const i8,
        s2: *const f32,
        y2: *mut f32,
        rows2: i32,
        q3: *const i8,
        s3: *const f32,
        y3: *mut f32,
        rows3: i32,
        n_segs: i32,
        x_up: *const f32,
        x_gate: *const f32,
        act: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    // Fast cached-int8 decode path (ADR-010). The activation is quantized to
    // int8 blocks first, then dotted against the int8 weights with `__dp4a`.
    pub(crate) fn mantleCudaQuantDecodeQuantizeXBatch(
        x: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n_rows: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantDecodeQuantizeXRht64Batch(
        x: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n_rows: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeDp4a(
        q: *const i8,
        scales: *const f32,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeDp4aMulti(
        qs: *const *const i8,
        scales: *const *const f32,
        ys: *const *mut f32,
        y2s: *const *mut f32,
        rows: *const i32,
        split_head_dims: *const i32,
        n_segs: i32,
        xq: *const i8,
        xs: *const f32,
        cols: i32,
        blocks_per_row: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeK4Dp4a(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeK4Dp4aMulti(
        qs: *const *const u8,
        sups: *const *const u16,
        subs: *const *const u8,
        ys: *const *mut f32,
        y2s: *const *mut f32,
        rows: *const i32,
        split_head_dims: *const i32,
        n_segs: i32,
        xq: *const i8,
        xs: *const f32,
        cols: i32,
        blocks_per_row: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeK6Dp4a(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeK6Dp4aMulti(
        qs: *const *const u8,
        sups: *const *const u16,
        subs: *const *const u8,
        ys: *const *mut f32,
        y2s: *const *mut f32,
        rows: *const i32,
        split_head_dims: *const i32,
        n_segs: i32,
        xq: *const i8,
        xs: *const f32,
        cols: i32,
        blocks_per_row: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantDecodeTableDp4a(
        qs: *const *const u8,
        scales_bf16: *const *const u16,
        ys: *const *mut f32,
        y2s: *const *mut f32,
        rows: *const i32,
        split_head_dims: *const i32,
        formats: *const i32,
        groups: *const i32,
        n_segs: i32,
        xq: *const i8,
        xs: *const f32,
        cols: i32,
        blocks_per_row: i32,
        sm_count: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecTableF32(
        q_data: *const u8,
        scales_bf16: *const u16,
        format: i32,
        group: i32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableGateUpDp4a(
        q_gate: *const u8,
        scales_gate: *const u16,
        desc_gate: *const QuantTableExpertDesc,
        q_up: *const u8,
        scales_up: *const u16,
        desc_up: *const QuantTableExpertDesc,
        expert_ids: *const i32,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        top_k: i32,
        num_experts: i32,
        cols: i32,
        blocks_per_row: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableGateUpDp4aBatch(
        q_gate: *const u8,
        scales_gate: *const u16,
        desc_gate: *const QuantTableExpertDesc,
        q_up: *const u8,
        scales_up: *const u16,
        desc_up: *const QuantTableExpertDesc,
        expert_ids: *const i32,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        n_tokens: i32,
        top_k: i32,
        num_experts: i32,
        cols: i32,
        blocks_per_row: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableGateUpActQuantDp4a(
        q_gate: *const u8,
        scales_gate: *const u16,
        desc_gate: *const QuantTableExpertDesc,
        q_up: *const u8,
        scales_up: *const u16,
        desc_up: *const QuantTableExpertDesc,
        expert_ids: *const i32,
        xq: *const i8,
        xs: *const f32,
        act_xq: *mut i8,
        act_xs: *mut f32,
        width: i32,
        n_tokens: i32,
        top_k: i32,
        num_experts: i32,
        cols: i32,
        x_bpr: i32,
        act_bpr: i32,
        layout: i32,
        act_mode: i32,
        gate_cap: f32,
        up_cap: f32,
        rht64: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeActQuantize(
        gate_up: *const f32,
        act_xq: *mut i8,
        act_xs: *mut f32,
        width: i32,
        blocks_per_row: i32,
        top_k: i32,
        layout: i32,
        act_mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeActQuantizeRht64(
        gate_up: *const f32,
        act_xq: *mut i8,
        act_xs: *mut f32,
        width: i32,
        blocks_per_row: i32,
        top_k: i32,
        layout: i32,
        act_mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableDownAccumDp4a(
        q_down: *const u8,
        scales_down: *const u16,
        desc_down: *const QuantTableExpertDesc,
        expert_ids: *const i32,
        expert_weights: *const f32,
        act_xq: *const i8,
        act_xs: *const f32,
        out: *mut f32,
        accumulate: i32,
        rows: i32,
        cols: i32,
        blocks_per_row: i32,
        top_k: i32,
        num_experts: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableDownAccumDp4aBatch(
        q_down: *const u8,
        scales_down: *const u16,
        desc_down: *const QuantTableExpertDesc,
        expert_ids: *const i32,
        expert_weights: *const f32,
        act_xq: *const i8,
        act_xs: *const f32,
        out: *mut f32,
        accumulate: i32,
        rows: i32,
        cols: i32,
        blocks_per_row: i32,
        n_tokens: i32,
        top_k: i32,
        num_experts: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableGroupedDp4a(
        q_gate: *const u8,
        scales_gate: *const u16,
        desc_gate: *const QuantTableExpertDesc,
        q_up: *const u8,
        scales_up: *const u16,
        desc_up: *const QuantTableExpertDesc,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        num_tiles: i32,
        num_experts: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeTableGroupedMma(
        q_gate: *const u8,
        scales_gate: *const u16,
        desc_gate: *const QuantTableExpertDesc,
        q_up: *const u8,
        scales_up: *const u16,
        desc_up: *const QuantTableExpertDesc,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        xq: *const i8,
        xs: *const f32,
        y: *mut f32,
        rows: i32,
        num_tiles: i32,
        num_experts: i32,
        cols: i32,
        blocks_per_row: i32,
        format_hint: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecTableBatch(
        q_data: *const u8,
        scales_bf16: *const u16,
        format: i32,
        group: i32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecTableBatchMMAHilo(
        q_data: *const u8,
        scales_bf16: *const u16,
        format: i32,
        group: i32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecTableGateUpActBatchMMA(
        q_gate: *const u8,
        scales_gate: *const u16,
        q_up: *const u8,
        scales_up: *const u16,
        format: i32,
        group: i32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        out_xq: *mut i8,
        out_xsc: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        act: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecAq4BatchMMAHilo(
        codes: *const u8,
        scales_f16: *const u16,
        bias_f16: *const u16,
        group: i32,
        form: i32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecAq4GateUpActBatchMMA(
        codes_gate: *const u8,
        scales_gate: *const u16,
        bias_gate: *const u16,
        codes_up: *const u8,
        scales_up: *const u16,
        bias_up: *const u16,
        group: i32,
        form: i32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        out_xq: *mut i8,
        out_xsc: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        act: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecQ4F32(
        q_data: *const u8,
        scales_f16: *const u16,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaNvfp4MatVecF32(
        codes: *const u8,
        scales: *const u8,
        factor: f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMxfp8MatVecF32(
        codes: *const u8,
        scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMxfp4MatVecF32(
        codes: *const u8,
        scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4RoutedMatVecF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8RoutedMatVecF32(
        codes: *const u8,
        scales: *const u8,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4RoutedMatVecBatchF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8RoutedMatVecBatchF32(
        codes: *const u8,
        scales: *const u8,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4RoutedDownAccumF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        accumulate: i32,
        num_experts: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8RoutedDownAccumF32(
        codes: *const u8,
        scales: *const u8,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        accumulate: i32,
        num_experts: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4RoutedDownAccumBatchF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        accumulate: i32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8RoutedDownAccumBatchF32(
        codes: *const u8,
        scales: *const u8,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        out: *mut f32,
        accumulate: i32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        x_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4GroupedMatVecF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        num_tiles: i32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8GroupedMatVecF32(
        codes: *const u8,
        scales: *const u8,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const f32,
        y: *mut f32,
        num_experts: i32,
        num_tiles: i32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAqMatVecBatch(
        codes: *const u8,
        scales: *const u16,
        bias: *const u16,
        xq: *const i8,
        xs: *const f32,
        dst: *mut f32,
        rows: i32,
        n: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        cols: i32,
        group: i32,
        form: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAqMatVecMultiSplit(
        codes: *const *const u8,
        scales: *const *const u16,
        biases: *const *const u16,
        ys: *const *mut f32,
        y2s: *const *mut f32,
        rows: *const i32,
        split_head_dims: *const i32,
        n_segs: i32,
        xq: *const i8,
        xs: *const f32,
        cols: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        group: i32,
        form: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAqMatVecF32(
        codes: *const u8,
        scales: *const u16,
        bias: *const u16,
        x: *const f32,
        dst: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        cols: i32,
        group: i32,
        form: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAqDecodeRow(
        codes: *const u8,
        scales: *const u16,
        bias: *const u16,
        dst: *mut f32,
        rows: i32,
        row: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        cols: i32,
        group: i32,
        form: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaNativeMmaSupported() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4GroupedMmaBf16F32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const u16,
        y: *mut f32,
        num_experts: i32,
        num_tiles: i32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8GroupedMmaBf16F32(
        codes: *const u8,
        scales: *const u8,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const u16,
        y: *mut f32,
        num_experts: i32,
        num_tiles: i32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4GroupedGateUpActMmaBf16(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const u16,
        act_out: *mut u16,
        num_experts: i32,
        num_tiles: i32,
        width: i32,
        cols: i32,
        layout: i32,
        mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8GroupedGateUpActMmaBf16(
        codes: *const u8,
        scales: *const u8,
        tile_expert: *const i32,
        tile_offset: *const i32,
        tile_len: *const i32,
        in_indices: *const i32,
        out_indices: *const i32,
        x: *const u16,
        act_out: *mut u16,
        num_experts: i32,
        num_tiles: i32,
        width: i32,
        cols: i32,
        layout: i32,
        mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaNvfp4RoutedGateUpActF32(
        codes: *const u8,
        scales: *const u8,
        factors: *const f32,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        act_out: *mut f32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        width: i32,
        cols: i32,
        layout: i32,
        mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMxfp8RoutedGateUpActF32(
        codes: *const u8,
        scales: *const u8,
        indices: *const i32,
        weights: *const f32,
        x: *const f32,
        act_out: *mut f32,
        num_experts: i32,
        n_tokens: i32,
        top_k: i32,
        width: i32,
        cols: i32,
        layout: i32,
        mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoeSwigluF32(
        gate_up: *const f32,
        out: *mut f32,
        width: i32,
        n: i32,
        layout: i32,
        mode: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecK4F32(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQuantMatVecK6F32(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaDequantizeQ4ToF16(
        q_data: *const u8,
        scales_f16: *const u16,
        out_f16: *mut u16,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaDequantizeK4ToF16(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        out_f16: *mut u16,
        rows: i32,
        blocks_per_row: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;

    // Batched quantized matvec (GEMM), three weight layouts and four engines.
    pub(crate) fn mantleCudaQuantBatchMMASupported() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecCachedBatch(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecCachedBatchDp4a(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecCachedBatchMMA(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecCachedBatchMMAHilo(
        q: *const i8,
        scales: *const f32,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK4Batch(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK4BatchDp4a(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK4BatchMMA(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK4BatchMMAHilo(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK6Batch(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK6BatchDp4a(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK6BatchMMA(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK6BatchMMAHilo(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecK4GateUpActBatchMMA(
        q_gate: *const u8,
        super_gate: *const u16,
        sub_gate: *const u8,
        q_up: *const u8,
        super_up: *const u16,
        sub_up: *const u8,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        out_xq: *mut i8,
        out_xsc: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        act: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecQ4Batch(
        q_data: *const u8,
        scales_f16: *const u16,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecQ4BatchDp4a(
        q_data: *const u8,
        scales_f16: *const u16,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecQ4BatchMMA(
        q_data: *const u8,
        scales_f16: *const u16,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecQ4BatchMMAHilo(
        q_data: *const u8,
        scales_f16: *const u16,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        xq2: *mut i8,
        xsc2: *mut f32,
        y: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQuantMatVecQ4GateUpActBatchMMA(
        q_gate: *const u8,
        scales_gate: *const u16,
        q_up: *const u8,
        scales_up: *const u16,
        x: *const f32,
        xq: *mut i8,
        xsc: *mut f32,
        y: *mut f32,
        out_xq: *mut i8,
        out_xsc: *mut f32,
        rows: i32,
        n: i32,
        cols: i32,
        blocks_per_row: i32,
        act: i32,
        stream: CudaStream,
    ) -> i32;

    // Fused attention: RoPE and KV-cache stores.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaApplyRoPEInplaceF32(
        x: *mut f32,
        inv_freq: *const f64,
        pos: i32,
        attn_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaApplyRoPEPairF32(
        x_q: *mut f32,
        x_k: *mut f32,
        inv_freq: *const f64,
        pos: i32,
        attn_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads_q: i32,
        n_heads_k: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaStoreKVF16Row(
        cache: *mut u16,
        src: *const f32,
        cache_pos: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaStoreKVQ8RowBroadcast(
        q_cache: *mut i8,
        scales: *mut f32,
        src: *const f32,
        cache_pos: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsF16(
        k_cache: *mut u16,
        v_cache: *mut u16,
        k_src: *const f32,
        v_src: *const f32,
        cache_pos: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsF16Dev(
        k_cache: *mut u16,
        v_cache: *mut u16,
        k_src: *const f32,
        v_src: *const f32,
        pos_ptr: *const i32,
        cache_len: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsQ8RowBroadcast(
        k_q_cache: *mut i8,
        k_scales: *mut f32,
        v_q_cache: *mut i8,
        v_scales: *mut f32,
        k_src: *const f32,
        v_src: *const f32,
        cache_pos: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsQ8RowBroadcastDev(
        k_q_cache: *mut i8,
        k_scales: *mut f32,
        v_q_cache: *mut i8,
        v_scales: *mut f32,
        k_src: *const f32,
        v_src: *const f32,
        pos_ptr: *const i32,
        cache_len: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVQ8Rows(
        k_q_cache: *mut i8,
        k_scales: *mut f32,
        v_q_cache: *mut i8,
        v_scales: *mut f32,
        k: *const f32,
        v: *const f32,
        start_pos: i32,
        row0: i32,
        n_rows: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        modulo_len: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaHadamardHeadsF32(
        x: *mut f32,
        n_heads_total: i32,
        head_dim: i32,
        forward: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaHadamardOutEpilogueF32(
        attn: *mut f32,
        gate: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n_head: i32,
        head_dim: i32,
        gate_per_head: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsFp4(
        k_cache: *mut u8,
        k_scales: *mut u8,
        v_cache: *mut u8,
        v_scales: *mut u8,
        k_src: *const f32,
        v_src: *const f32,
        q_inplace: *mut f32,
        cache_pos: i32,
        kv_heads: i32,
        n_head_q: i32,
        head_dim: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVPairsFp4Dev(
        k_cache: *mut u8,
        k_scales: *mut u8,
        v_cache: *mut u8,
        v_scales: *mut u8,
        k_src: *const f32,
        v_src: *const f32,
        q_inplace: *mut f32,
        pos_ptr: *const i32,
        cache_len: i32,
        kv_heads: i32,
        n_head_q: i32,
        head_dim: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVFp4Rows(
        k_cache: *mut u8,
        k_scales: *mut u8,
        v_cache: *mut u8,
        v_scales: *mut u8,
        k_src: *const f32,
        v_src: *const f32,
        start_pos: i32,
        row0: i32,
        n_rows: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_stride: i32,
        modulo_len: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaSplitFusedQGateF32(
        q: *mut f32,
        gate: *mut f32,
        fused: *const f32,
        n_head: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;

    // Prefill attention.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaApplyRoPERowsF32(
        x: *mut f32,
        inv_freq: *const f64,
        start_pos: i32,
        attn_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaApplyRoPERowsF32Dev(
        x: *mut f32,
        inv_freq: *const f64,
        pos_ptr: *const i32,
        attn_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaApplyMRoPERowsF32(
        x: *mut f32,
        inv_freq: *const f64,
        pos_thw: *const i32,
        axis_map: *const i32,
        attn_scale: f32,
        head_dim: i32,
        half: i32,
        n_heads: i32,
        n_rows: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaStoreKVF16Rows(
        cache_k: *mut u16,
        cache_v: *mut u16,
        k: *const f32,
        v: *const f32,
        start_pos: i32,
        row0: i32,
        n_rows: i32,
        kv_stride: i32,
        modulo_len: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaExciseKVF16(
        k_cache: *mut u16,
        v_cache: *mut u16,
        inv_freq: *const f64,
        cut_start: i32,
        cut_end: i32,
        cur_len: i32,
        kv_heads: i32,
        head_dim: i32,
        half: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaExciseKVQ8(
        k_q: *mut i8,
        k_scales: *mut f32,
        v_q: *mut i8,
        v_scales: *mut f32,
        inv_freq: *const f64,
        cut_start: i32,
        cut_end: i32,
        cur_len: i32,
        kv_heads: i32,
        head_dim: i32,
        half: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionRangesF32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        ranges: *const i32,
        n: i32,
        n_head: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAttentionPrefillF16Supported(
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionPrefillF16(
        q: *const f32,
        k_new: *const f32,
        v_new: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        n: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        sinks: *const f32,
        rel_table: *const f32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionPrefillQ8(
        q: *const f32,
        k_new: *const f32,
        v_new: *const f32,
        cache_k: *const i8,
        cache_v: *const i8,
        k_scales: *const f32,
        v_scales: *const f32,
        out: *mut f32,
        n: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        blocks_per_row: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        sinks: *const f32,
        rel_table: *const f32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRelBiasTable(
        states: *const f32,
        proj: *const f32,
        table: *mut f32,
        rows: i32,
        d_rel: i32,
        extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDequantKVQ8Rows(
        k_q8: *const i8,
        k_scales: *const f32,
        v_q8: *const i8,
        v_scales: *const f32,
        k_out: *mut f32,
        v_out: *mut f32,
        n_rows: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionPrefillFp4(
        q: *const f32,
        k_new: *const f32,
        v_new: *const f32,
        cache_k: *const u8,
        cache_v: *const u8,
        k_scales: *const u8,
        v_scales: *const u8,
        out: *mut f32,
        n: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        sinks: *const f32,
        rel_table: *const f32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDequantKVFp4Rows(
        k_fp4: *const u8,
        k_scales: *const u8,
        v_fp4: *const u8,
        v_scales: *const u8,
        k_out: *mut f32,
        v_out: *mut f32,
        n_rows: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;

    // Decode attention over f16 and mixed f16/Q8 caches. `n_chunks` splits the
    // KV scan over blocks; `> 1` also fills the per-chunk partials and launches
    // the reduce pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionInnerF16CacheF32(
        q: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        part_acc: *mut f32,
        part_m: *mut f32,
        part_l: *mut f32,
        pos: i32,
        start: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        n_chunks: i32,
        scale: f32,
        softcap: f32,
        ring: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionInnerF16CacheF32Dev(
        q: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        part_acc: *mut f32,
        part_m: *mut f32,
        part_l: *mut f32,
        pos_ptr: *const i32,
        window: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        n_chunks: i32,
        scale: f32,
        softcap: f32,
        ring: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaSetU8At(buf: *mut u8, idx: i32, val: u8, stream: CudaStream) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionDecodeMixedBiasedMaskedF32(
        q: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_v_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        sinks: *const f32,
        rel_states: *const f32,
        rel_proj: *const f32,
        key_valid: *const u8,
        out: *mut f32,
        use_q8_k: i32,
        use_q8_v: i32,
        part_acc: *mut f32,
        part_m: *mut f32,
        part_l: *mut f32,
        pos: i32,
        start: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        n_chunks: i32,
        scale: f32,
        softcap: f32,
        ring: i32,
        d_rel: i32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionDecodeMixedBiasedF32(
        q: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_v_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        sinks: *const f32,
        rel_states: *const f32,
        rel_proj: *const f32,
        out: *mut f32,
        use_q8_k: i32,
        use_q8_v: i32,
        part_acc: *mut f32,
        part_m: *mut f32,
        part_l: *mut f32,
        pos: i32,
        start: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        n_chunks: i32,
        scale: f32,
        softcap: f32,
        ring: i32,
        d_rel: i32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionDecodeMixedBiasedF32Dev(
        q: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_v_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        sinks: *const f32,
        rel_states: *const f32,
        rel_proj: *const f32,
        out: *mut f32,
        use_q8_k: i32,
        use_q8_v: i32,
        part_acc: *mut f32,
        part_m: *mut f32,
        part_l: *mut f32,
        pos_ptr: *const i32,
        window: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        n_chunks: i32,
        scale: f32,
        softcap: f32,
        ring: i32,
        d_rel: i32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionDecodeMixedBiasedEpilogueF32(
        args: *const AttnDecodeArgsC,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionBatchMixedBiasedF32(
        q: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_v_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        sinks: *const f32,
        rel_states: *const f32,
        rel_proj: *const f32,
        out: *mut f32,
        use_q8_k: i32,
        use_q8_v: i32,
        n_tokens: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        ring: i32,
        d_rel: i32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionBatchFp4BiasedF32(
        q: *const f32,
        cache_k_fp4: *const u8,
        cache_v_fp4: *const u8,
        cache_k_scales: *const u8,
        cache_v_scales: *const u8,
        sinks: *const f32,
        rel_states: *const f32,
        rel_proj: *const f32,
        out: *mut f32,
        n_tokens: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        ring: i32,
        d_rel: i32,
        rel_extent: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionInnerF16CacheF32Batch(
        q: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        n_tokens: i32,
        start_pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        ring: i32,
        stream: CudaStream,
    ) -> i32;
    // Recurrent and MoE kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaShortConvDepthwiseQuant(
        proj: *const f32,
        conv_w: *const f32,
        state: *mut f32,
        out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        embd: i32,
        klen: i32,
        exact: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaShortConvDepthwiseBatch(
        proj: *const f32,
        conv_w: *const f32,
        state: *const f32,
        out: *mut f32,
        bx_all: *mut f32,
        n: i32,
        embd: i32,
        klen: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaShortConvStateRotate(
        state: *const f32,
        bx_all: *const f32,
        new_state: *mut f32,
        n: i32,
        embd: i32,
        klen: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaShortConvDepthwiseDecodeBatch(
        proj: *const f32,
        conv_w: *const f32,
        state_ptrs: *const *mut f32,
        out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        n: i32,
        embd: i32,
        klen: i32,
        exact: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaDepthwiseConv(
        input: *const f32,
        conv_w: *const f32,
        bias: *const f32,
        state: *mut f32,
        out: *mut f32,
        channels: i32,
        klen: i32,
        has_bias: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaSSMScan(
        x: *const f32,
        dt: *const f32,
        b: *const f32,
        c: *const f32,
        a_log: *const f32,
        d_vec: *const f32,
        state: *mut f32,
        out: *mut f32,
        head_count: i32,
        head_dim: i32,
        d_state: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMambaDtSoftplusClampF32(
        dt: *mut f32,
        bias: *const f32,
        n: i32,
        t_min: f32,
        t_max: f32,
        t_floor: f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMambaScaleProjRowsF32(
        proj: *mut f32,
        n_rows: i32,
        d_in_proj: i32,
        inner: i32,
        groups_dstate: i32,
        s0: f32,
        s1: f32,
        s2: f32,
        s3: f32,
        s4: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaConvSiluDtPrefill(
        proj: *const f32,
        conv_w: *const f32,
        conv_bias: *const f32,
        dt_bias: *const f32,
        conv_state: *mut f32,
        xbc_out: *mut f32,
        z_out: *mut f32,
        dt_out: *mut f32,
        n_rows: i32,
        d_in_proj: i32,
        inner: i32,
        conv_channels: i32,
        head_count: i32,
        klen: i32,
        has_bias: i32,
        t_min: f32,
        t_max: f32,
        t_floor: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaSSMScanPrefill(
        xbc: *const f32,
        dt: *const f32,
        a_log: *const f32,
        d_vec: *const f32,
        state: *mut f32,
        out: *mut f32,
        n_rows: i32,
        head_count: i32,
        head_dim: i32,
        d_state: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaConvSiluDtDecodeBatch(
        proj: *const f32,
        conv_w: *const f32,
        conv_bias: *const f32,
        dt_bias: *const f32,
        conv_state_ptrs: *const u64,
        xbc_out: *mut f32,
        z_out: *mut f32,
        dt_out: *mut f32,
        n_seqs: i32,
        d_in_proj: i32,
        inner: i32,
        conv_channels: i32,
        head_count: i32,
        klen: i32,
        has_bias: i32,
        t_min: f32,
        t_max: f32,
        t_floor: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMambaSSMScanDecodeBatch(
        xbc: *const f32,
        dt: *const f32,
        a_log: *const f32,
        d_vec: *const f32,
        state_ptrs: *const u64,
        out: *mut f32,
        n_seqs: i32,
        head_count: i32,
        head_dim: i32,
        d_state: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaDeltaNetL2NormF32(
        x: *mut f32,
        eps: f32,
        head_dim: i32,
        n_heads: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetRecurrentF32(
        state: *mut f32,
        q: *const f32,
        k_buf: *const f32,
        v: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        scale: f32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaDeltaNetConvSiLUBatchF32(
        input: *const f32,
        conv_w: *const f32,
        state: *mut f32,
        out: *mut f32,
        n: i32,
        channels: i32,
        klen: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetConvSiLUBatchSnapsF32(
        input: *const f32,
        conv_w: *const f32,
        state: *mut f32,
        out: *mut f32,
        state_snaps: *mut f32,
        n: i32,
        channels: i32,
        klen: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetPrefillF32(
        state: *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        scale: f32,
        n: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetPrefillSnapsF32(
        state: *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        state_snaps: *mut f32,
        scale: f32,
        n: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetStepGatedQuantF32(
        state: *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        z: *const f32,
        norm_weight: *const f32,
        out_f32: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        scale: f32,
        eps: f32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        norm_before_gate: i32,
        sigmoid_gate: i32,
        rht64: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetPrefillChunked128F32(
        state: *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        work_qkv: *mut f32,
        work_meta: *mut f32,
        out: *mut f32,
        scale: f32,
        n: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetConvSiLUDecodeBatchF32(
        input: *const f32,
        conv_w: *const f32,
        state_ptrs: *const *mut f32,
        out: *mut f32,
        n_seqs: i32,
        channels: i32,
        klen: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetDecodeBatchF32(
        state_ptrs: *const *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        scale: f32,
        n_seqs: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDeltaNetStepGatedQuantBatchF32(
        state_ptrs: *const *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        delta_a: *const f32,
        delta_b: *const f32,
        dt_bias: *const f32,
        z: *const f32,
        norm_weight: *const f32,
        out_f32: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        scale: f32,
        eps: f32,
        n_seqs: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        group_size: i32,
        norm_before_gate: i32,
        sigmoid_gate: i32,
        rht64: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoERouterBatchF32(
        raw: *mut f32,
        bias: *const f32,
        bias_len: i32,
        k: i32,
        route_scale: f32,
        norm_eps: f32,
        score_mode: i32,
        num_experts: i32,
        n_tokens: i32,
        idx_out: *mut i32,
        weights_out: *mut f32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMaskResidentWeights(
        indices: *mut i32,
        weights: *mut f32,
        resident_mask: *const u8,
        num_experts: i32,
        total_slots: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaBuildExpertGroupsTiled(
        indices: *const i32,
        n_tokens: i32,
        top_k: i32,
        num_experts: i32,
        tile_m: i32,
        max_tiles: i32,
        plan: *mut i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMoEAccumulateF32(
        accum: *mut f32,
        src: *const f32,
        w: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaScaleBySigmoidRowsF32(
        y: *mut f32,
        logits: *const f32,
        n_rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaDotSigmoidScaleF32(
        y: *mut f32,
        w: *const f32,
        x: *const f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    #[cfg(test)]
    pub(crate) fn mantleCudaMoEWeightedReduceF32(
        out: *mut f32,
        expert_out: *const f32,
        weights: *const f32,
        top_k: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMoEWeightedReduceBatchF32(
        out: *mut f32,
        expert_out: *const f32,
        indices: *const i32,
        weights: *const f32,
        n_tokens: i32,
        top_k: i32,
        num_experts: i32,
        hidden: i32,
        accumulate: i32,
        stream: CudaStream,
    ) -> i32;

    // Vision tower.
    pub(crate) fn mantleCudaVisionRoPEF32(
        x: *mut f32,
        cos_t: *const f32,
        sin_t: *const f32,
        n: i32,
        heads: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaVisionAttnSegmentsF32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        out: *mut f32,
        seg_start: *const i32,
        seg_len: *const i32,
        n_seg: i32,
        n: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaVisionConv2dGatedF32(
        input: *const f32,
        conv_w: *const f32,
        out: *mut f32,
        frame_start: *const i32,
        frame_h: *const i32,
        frame_w: *const i32,
        n_frames: i32,
        n: i32,
        max_frame_tokens: i32,
        channels: i32,
        k_size: i32,
        merge: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAudioStride2(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        height: i32,
        width: i32,
        channels: i32,
        first: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAudioFlatten(
        input: *const f32,
        out: *mut f32,
        height: i32,
        width: i32,
        channels: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLayerNormRowsF32(
        out: *mut f32,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        eps: f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaGeluExactBiasF32(
        x: *mut f32,
        bias: *const f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaGeluTanhBiasF32(
        x: *mut f32,
        bias: *const f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSplitQkvBiasF32(
        qkv: *const f32,
        bias: *const f32,
        q: *mut f32,
        k: *mut f32,
        v: *mut f32,
        n: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAddPosEmbedBilinearF32(
        x: *mut f32,
        pos_table: *const f32,
        indices: *const i32,
        weights: *const f32,
        n: i32,
        hidden: i32,
        table_rows: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAddBiasRowsF32(
        out: *mut f32,
        bias: *const f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;

    // Block-residual, clip, log-scale, rms0, gated blend, and causal short conv kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaBlockResidualMultiF32(
        stack: *const f32,
        cur: *const f32,
        queries: *const f32,
        outs: *mut f32,
        dst0: *mut f32,
        dst1: *mut f32,
        dst2: *mut f32,
        dst_count: i32,
        eps: f32,
        rows: i32,
        n_queries: i32,
        n_tokens: i32,
        hidden: i32,
        stack_row_stride: i64,
        out_query_stride: i64,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaL2ClipHeadwiseF32(
        dst: *mut f32,
        src: *const f32,
        scale: *const f32,
        head_dim: i32,
        heads_per_token: i32,
        total_heads: i32,
        threshold: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLogScalePositionsF32(
        dst: *mut f32,
        src: *const f32,
        width: i32,
        n_tokens: i32,
        start_pos: i32,
        alpha: f32,
        floor_pos: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLogScalePositionsF32Dev(
        dst: *mut f32,
        src: *const f32,
        width: i32,
        n_tokens: i32,
        pos_ptr: *const i32,
        alpha: f32,
        floor_pos: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRMS0HeadwiseF32(
        dst: *mut f32,
        src: *const f32,
        eps: f32,
        head_dim: i32,
        n_heads: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaL2ClipLogScaleHeadwiseF32(
        dst: *mut f32,
        src: *const f32,
        scale: *const f32,
        head_dim: i32,
        heads_per_token: i32,
        total_heads: i32,
        threshold: f32,
        start_pos: i32,
        alpha: f32,
        floor_pos: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaL2ClipLogScaleHeadwiseF32Dev(
        dst: *mut f32,
        src: *const f32,
        scale: *const f32,
        head_dim: i32,
        heads_per_token: i32,
        total_heads: i32,
        threshold: f32,
        pos_ptr: *const i32,
        alpha: f32,
        floor_pos: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaInklingLocalQkvrPrepStoreQ8(
        args: *const InklingLocalQkvrArgsC,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalShortConvStaticF32(
        dst: *mut f32,
        src: *const f32,
        weight: *const f32,
        state: *mut f32,
        n_tokens: i32,
        channels: i32,
        kernel: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalShortConvStaticResidualF32(
        dst: *mut f32,
        src: *const f32,
        weight: *const f32,
        state: *mut f32,
        residual_base: *const f32,
        boundary_dst: *mut f32,
        n_tokens: i32,
        channels: i32,
        kernel: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaCausalShortConvDynamicF32(
        dst: *mut f32,
        src: *const f32,
        static_weight: *const f32,
        dynamic: *const f32,
        state: *mut f32,
        n_tokens: i32,
        heads: i32,
        head_dim: i32,
        kernel: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaRMS0ConcatPairF32(
        dst: *mut f32,
        a: *const f32,
        b: *const f32,
        b_offset: i64,
        eps: f32,
        hidden: i32,
        n_tokens: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaTanhGatedBlendF32(
        dst: *mut f32,
        hidden: *const f32,
        message: *const f32,
        message_offset: i64,
        forget: *const f32,
        gain: *const f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMulSigmoidQuantF32(
        dst: *mut f32,
        gate: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateDownF32(
        out_rank: *mut f32,
        input: *const f32,
        message: *const f32,
        message_offset: i64,
        w_down: *const f32,
        eps: f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateDownBF16(
        out_rank: *mut f32,
        input: *const f32,
        message: *const f32,
        message_offset: i64,
        w_down: *const u16,
        eps: f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateUpBlendF32(
        input: *mut f32,
        message: *const f32,
        message_offset: i64,
        rank_in: *const f32,
        w_forget: *const f32,
        w_gain: *const f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateUpBlendBF16(
        input: *mut f32,
        message: *const f32,
        message_offset: i64,
        rank_in: *const f32,
        w_forget: *const u16,
        w_gain: *const u16,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateUpBlendRmsNormQuantF32(
        input: *mut f32,
        norm_out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        message_all: *const f32,
        message_offset: i32,
        rank_vec: *const f32,
        w_forget: *const f32,
        w_gain: *const f32,
        norm_w: *const f32,
        eps: f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateUpBlendRmsNormQuantBF16(
        input: *mut f32,
        norm_out: *mut f32,
        xq: *mut i8,
        xs: *mut f32,
        message_all: *const f32,
        message_offset: i32,
        rank_vec: *const f32,
        w_forget: *const u16,
        w_gain: *const u16,
        norm_w: *const f32,
        eps: f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaBlockResidualRmsNormQuantF32(
        stack: *const f32,
        cur: *const f32,
        query: *const f32,
        normed_out: *mut f32,
        raw_out: *mut f32,
        norm_weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        res_eps: f32,
        norm_eps: f32,
        rows: i32,
        hidden: i32,
        stack_row_stride: i64,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateDownBatch3(
        out_rank: *mut f32,
        in0: *mut f32,
        in1: *mut f32,
        in2: *mut f32,
        message: *const f32,
        wd0: *const c_void,
        wd1: *const c_void,
        wd2: *const c_void,
        eps: f32,
        hidden: i32,
        rank: i32,
        is_bf16: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMessageGateUpBlendBatch3(
        in0: *mut f32,
        in1: *mut f32,
        in2: *mut f32,
        message: *const f32,
        rank_in: *const f32,
        wf0: *const c_void,
        wf1: *const c_void,
        wf2: *const c_void,
        wg0: *const c_void,
        wg1: *const c_void,
        wg2: *const c_void,
        hidden: i32,
        rank: i32,
        is_bf16: i32,
        stream: CudaStream,
    ) -> i32;

    // QSA indexer scoring, TopK selection, and KV row gathering.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaStepTailCompressF32(
        tail: *mut f32,
        blocks_out: *mut f32,
        qk: *const f32,
        k_norm: *const f32,
        inv_freq: *const f64,
        pos_ptr: *const i32,
        pos_val: i32,
        heads: i32,
        head_dim: i32,
        ratio: i32,
        rope_half: i32,
        rope_scale: f32,
        eps: f32,
        max_blocks: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQsaAverageTailF32(
        out: *mut f32,
        tail: *const f32,
        ratio: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQsaScoreBlocksU64(
        keys_out: *mut u64,
        q: *const f32,
        blocks: *const f32,
        heads: i32,
        head_dim: i32,
        complete_blocks: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQsaSelectRows(
        keys: *mut u64,
        selected: *mut i32,
        q: *const f32,
        blocks: *const f32,
        rows: i32,
        start_pos: i32,
        heads: i32,
        head_dim: i32,
        keep: i32,
        ratio: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQsaPackScoresU64(
        keys_out: *mut u64,
        scores: *const f32,
        complete_blocks: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaQsaTopKTempBytes(
        max_blocks: i32,
        keep: i32,
        out_bytes: *mut usize,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaSelectPositions(
        temp_storage: *mut c_void,
        temp_bytes: usize,
        keys_in: *const u64,
        topk_keys: *mut u64,
        kept_unsorted: *mut i32,
        kept_sorted: *mut i32,
        selected_pos: *mut i32,
        complete_blocks: i32,
        keep: i32,
        ratio: i32,
        pos: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaScoreBlocksU64Dev(
        keys_out: *mut u64,
        q: *const f32,
        blocks: *const f32,
        heads: i32,
        head_dim: i32,
        cap_blocks: i32,
        ratio: i32,
        pos_ptr: *const i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaSelectPositionsDev(
        temp_storage: *mut c_void,
        temp_bytes: usize,
        keys_in: *const u64,
        topk_keys: *mut u64,
        kept_unsorted: *mut i32,
        kept_sorted: *mut i32,
        selected_pos: *mut i32,
        keep: i32,
        ratio: i32,
        cap_blocks: i32,
        pos_ptr: *const i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaGatherKvF16(
        dst_k: *mut u16,
        dst_v: *mut u16,
        src_k: *const u16,
        src_v: *const u16,
        selected_pos: *const i32,
        selected_len: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaGatherKvQ8(
        dst_k: *mut i8,
        dst_k_scales: *mut f32,
        dst_v: *mut i8,
        dst_v_scales: *mut f32,
        src_k: *const i8,
        src_k_scales: *const f32,
        src_v: *const i8,
        src_v_scales: *const f32,
        selected_pos: *const i32,
        selected_len: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaCompressBlocksBatchF32(
        blocks_out: *mut f32,
        qk_batch: *const f32,
        tail: *const f32,
        k_norm: *const f32,
        inv_freq: *const f64,
        start_pos: i32,
        n_rows: i32,
        heads: i32,
        head_dim: i32,
        ratio: i32,
        rope_half: i32,
        rope_scale: f32,
        eps: f32,
        max_blocks: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaSnapshotTailBatchF32(
        tail_snaps: *mut f32,
        tail: *const f32,
        qk_batch: *const f32,
        start_pos: i32,
        n_rows: i32,
        heads: i32,
        head_dim: i32,
        ratio: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaUpdateTailBatchF32(
        tail: *mut f32,
        qk_batch: *const f32,
        start_pos: i32,
        n_rows: i32,
        heads: i32,
        head_dim: i32,
        ratio: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaQsaPrepQueriesBatchF32(
        q_out: *mut f32,
        qk_batch: *const f32,
        q_norm: *const f32,
        inv_freq: *const f64,
        start_pos: i32,
        row_offset: i32,
        out_rows: i32,
        heads: i32,
        head_dim: i32,
        rope_half: i32,
        rope_scale: f32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSmallBf16MatVecF32(
        w: *const u16,
        w_elem_offset: usize,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSmallBf16MatVec2F32(
        w0: *const u16,
        y0: *mut f32,
        rows0: i32,
        w1: *const u16,
        y1: *mut f32,
        rows1: i32,
        x: *const f32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSmallBf16MatMul2F32(
        w0: *const u16,
        y0: *mut f32,
        rows0: i32,
        w1: *const u16,
        y1: *mut f32,
        rows1: i32,
        x: *const f32,
        n: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaSmallF32MatVecF32(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSmallF32MatVec2F32(
        w0: *const f32,
        y0: *mut f32,
        rows0: i32,
        w1: *const f32,
        y1: *mut f32,
        rows1: i32,
        x: *const f32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSmallF32MatMul2F32(
        w0: *const f32,
        y0: *mut f32,
        rows0: i32,
        w1: *const f32,
        y1: *mut f32,
        rows1: i32,
        x: *const f32,
        n: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;

    // Inkling MTP drafter kernels (`kernels/mtp.cu`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMtpMixTapsF32(
        out: *mut f32,
        taps: *const f32,
        alpha: *const f32,
        num_taps: i32,
        tap_cap: i32,
        n_rows: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionMtpBlockF16(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        block_len: i32,
        pos: i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        window: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAttentionMtpBlockF16Dev(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        cache_k: *const u16,
        cache_v: *const u16,
        out: *mut f32,
        block_len: i32,
        pos_ptr: *const i32,
        kv_stride: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        window: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMtpCopyFRnnDev(
        dst: *mut f32,
        ring: *const f32,
        pos_ptr: *const i32,
        ring_len: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMtpMarkovStepF32(
        joint: *const f32,
        bias: *const f32,
        state: *mut f32,
        markov: *mut f32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMtpAddHiddenF32(
        out: *mut f32,
        h_row: *const f32,
        delta_h: *const f32,
        bias: *const f32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;

    // Nemotron-Labs-Sigma diffusion kernels (`kernels/sigma.cu`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSigmaBlockAttentionF32(
        q: *const f32,
        k_blk: *const f32,
        v_blk: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_v_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_scales: *const f32,
        out: *mut f32,
        block_len: i32,
        prefix_len: i32,
        guided: i32,
        use_q8: i32,
        kv_stride: i32,
        blocks_per_row: i32,
        head_dim: i32,
        n_head: i32,
        kv_heads: i32,
        cache_len: i32,
        scale: f32,
        softcap: f32,
        window: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaScaleRowsLlama4F32(
        q: *mut f32,
        n_rows: i32,
        period: i32,
        q_dim: i32,
        start_pos: i32,
        pos_ptr: *const i32,
        beta: f64,
        original_max: i64,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSigmaAddPriorF32(
        logits: *mut f32,
        z: *const f64,
        e: *const f32,
        z_rows: i32,
        guided: i32,
        vocab: i32,
        vocab_stride: i32,
        embed_dim: i32,
        coef: f64,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSigmaSoftmaxEF64(
        logits: *const f32,
        e: *const f32,
        out: *mut f64,
        n_rows: i32,
        vocab: i32,
        vocab_stride: i32,
        embed_dim: i32,
        stream: CudaStream,
    ) -> i32;

    // SpeCache proxy quantization, scoring/Top-K, head-major scatter, gathered
    // decode attention, and chunked prefill tile merge (`kernels/specache.cu`).
    pub(crate) fn mantleCudaSpecacheCalibStatsF32(
        keys: *const f32,
        mean_out: *mut f32,
        rms_out: *mut f32,
        inv_rms_out: *mut f32,
        n_rows: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheQuantizeKeys(
        keys: *const f32,
        mean: *const f32,
        inv_rms: *const f32,
        proxy_out: *mut u8,
        start_pos: i32,
        n_rows: i32,
        kv_stride: i32,
        bits: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheScoreProxyTopK(
        q: *const f32,
        rms: *const f32,
        proxy: *const u8,
        out_pos: *mut i32,
        scratch: *mut u8,
        scratch_bytes: usize,
        middle_start: i32,
        middle_end: i32,
        top_k: i32,
        n_head: i32,
        kv_heads: i32,
        head_dim: i32,
        bits: i32,
        inv_sqrt_d: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheAppendKV(
        k_f32: *const f32,
        v_f32: *const f32,
        cache_k_f16: *mut u16,
        cache_v_f16: *mut u16,
        cache_k_q8: *mut i8,
        cache_k_scales: *mut f32,
        cache_v_q8: *mut i8,
        cache_v_scales: *mut f32,
        cache_k_fp4: *mut u8,
        cache_k_fp4_scales: *mut u8,
        cache_v_fp4: *mut u8,
        cache_v_fp4_scales: *mut u8,
        mirror_k_f16: *mut u16,
        mirror_v_f16: *mut u16,
        mirror_k_q8: *mut i8,
        mirror_k_scales: *mut f32,
        mirror_v_q8: *mut i8,
        mirror_v_scales: *mut f32,
        mirror_k_fp4: *mut u8,
        mirror_k_fp4_scales: *mut u8,
        mirror_v_fp4: *mut u8,
        mirror_v_fp4_scales: *mut u8,
        head_slots: *const i32,
        uniform_slot: i32,
        kv_heads: i32,
        total_slots: i32,
        head_dim: i32,
        kv_mode: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheAppendKVRows(
        k_f32: *const f32,
        v_f32: *const f32,
        cache_k_f16: *mut u16,
        cache_v_f16: *mut u16,
        cache_k_q8: *mut i8,
        cache_k_scales: *mut f32,
        cache_v_q8: *mut i8,
        cache_v_scales: *mut f32,
        cache_k_fp4: *mut u8,
        cache_k_fp4_scales: *mut u8,
        cache_v_fp4: *mut u8,
        cache_v_fp4_scales: *mut u8,
        mirror_k_f16: *mut u16,
        mirror_v_f16: *mut u16,
        mirror_k_q8: *mut i8,
        mirror_k_scales: *mut f32,
        mirror_v_q8: *mut i8,
        mirror_v_scales: *mut f32,
        mirror_k_fp4: *mut u8,
        mirror_k_fp4_scales: *mut u8,
        mirror_v_fp4: *mut u8,
        mirror_v_fp4_scales: *mut u8,
        head_slots: *const i32,
        uniform_slot: i32,
        n_rows: i32,
        kv_heads: i32,
        total_slots: i32,
        head_dim: i32,
        kv_mode: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheScatterMisses(
        src_k_f16: *const u16,
        src_v_f16: *const u16,
        src_k_q8: *const i8,
        src_k_scales: *const f32,
        src_v_q8: *const i8,
        src_v_scales: *const f32,
        src_k_fp4: *const u8,
        src_k_fp4_scales: *const u8,
        src_v_fp4: *const u8,
        src_v_fp4_scales: *const u8,
        cache_k_f16: *mut u16,
        cache_v_f16: *mut u16,
        cache_k_q8: *mut i8,
        cache_k_scales: *mut f32,
        cache_v_q8: *mut i8,
        cache_v_scales: *mut f32,
        cache_k_fp4: *mut u8,
        cache_k_fp4_scales: *mut u8,
        cache_v_fp4: *mut u8,
        cache_v_fp4_scales: *mut u8,
        miss_desc: *const i32,
        n_misses: i32,
        kv_heads: i32,
        total_slots: i32,
        head_dim: i32,
        kv_mode: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecacheAttendGatheredBatchF32(
        q: *const f32,
        cache_k_f16: *const u16,
        cache_v_f16: *const u16,
        cache_k_q8: *const i8,
        cache_k_scales: *const f32,
        cache_v_q8: *const i8,
        cache_v_scales: *const f32,
        cache_k_fp4: *const u8,
        cache_k_fp4_scales: *const u8,
        cache_v_fp4: *const u8,
        cache_v_fp4_scales: *const u8,
        slot_table: *const i32,
        head_lens: *const i32,
        out: *mut f32,
        n_head: i32,
        kv_heads: i32,
        head_dim: i32,
        total_slots: i32,
        slot_stride: i32,
        attended_len: i32,
        n_rows: i32,
        slot_mode: i32,
        kv_mode: i32,
        scale: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaSpecachePrefillTileMergeF32(
        q: *const f32,
        tile_k_f16: *const u16,
        tile_v_f16: *const u16,
        tile_k_q8: *const i8,
        tile_k_scales: *const f32,
        tile_v_q8: *const i8,
        tile_v_scales: *const f32,
        tile_k_fp4: *const u8,
        tile_k_fp4_scales: *const u8,
        tile_v_fp4: *const u8,
        tile_v_fp4_scales: *const u8,
        acc_out: *mut f32,
        row_max: *mut f32,
        row_sum: *mut f32,
        n_rows: i32,
        q_start_pos: i32,
        tile_start: i32,
        tile_len: i32,
        n_head: i32,
        kv_heads: i32,
        head_dim: i32,
        kv_mode: i32,
        is_first_tile: i32,
        is_last_tile: i32,
        scale: f32,
        softcap: f32,
        stream: CudaStream,
    ) -> i32;

    // Two-stage 2-bit LM head screening (pack and top-1 exact rescore).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackQ8(
        q: *const i8,
        scales: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackK4(
        q: *const u8,
        super_scales: *const u16,
        sub_scales: *const u8,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackK6(
        q: *const u8,
        super_scales: *const u16,
        sub_scales: *const u8,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackNq4(
        q: *const u8,
        scales: *const u16,
        n_rows: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        gshift: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackAq4(
        codes: *const u8,
        scales: *const u16,
        bias: *const u16,
        n_rows: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        group: i32,
        form: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenPackBf16(
        weights: *const u16,
        n_rows: i32,
        stride: i32,
        cols: i32,
        wq: *mut c_void,
        sc: *mut c_void,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1Q8(
        wq: *const c_void,
        sc: *const c_void,
        q: *const i8,
        scales: *const f32,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1K4(
        wq: *const c_void,
        sc: *const c_void,
        q: *const u8,
        super_scales: *const u16,
        sub_scales: *const u8,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1K6(
        wq: *const c_void,
        sc: *const c_void,
        q: *const u8,
        super_scales: *const u16,
        sub_scales: *const u8,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1Nq4(
        wq: *const c_void,
        sc: *const c_void,
        q: *const u8,
        scales: *const u16,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        gshift: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1Aq4(
        wq: *const c_void,
        sc: *const c_void,
        codes: *const u8,
        scales: *const u16,
        bias: *const u16,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        blocks_per_row: i32,
        groups_per_row: i32,
        group: i32,
        form: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLmHeadScreenTop1Bf16(
        wq: *const c_void,
        sc: *const c_void,
        weights: *const u16,
        x: *const f32,
        xq: *const i8,
        xs: *const f32,
        n_rows: i32,
        stride: i32,
        cols: i32,
        logit_scale: f32,
        softcap: f32,
        emit_topk: i32,
        cand_scratch: *mut c_void,
        out_id: *mut i32,
        stream: CudaStream,
    ) -> i32;
    // Latent-loop and Gated DeltaProduct (GDP) linear-attention kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaConcat3RowsF32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        c: *const f32,
        n_rows: i32,
        a_cols: i32,
        b_cols: i32,
        c_cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaGdpRecurrentF32(
        state: *mut f32,
        conv_out: *const f32,
        a_log: *const f32,
        a_in: *const f32,
        b_in: *const f32,
        dt_bias: *const f32,
        out: *mut f32,
        scale: f32,
        l2_eps: f32,
        decay_lower_bound: f32,
        n: i32,
        head_key_dim: i32,
        head_value_dim: i32,
        n_value_heads: i32,
        n_key_heads: i32,
        n_householder: i32,
        qkv_order: i32,
        head_major: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaGroupRmsNormGatedF32(
        out: *mut f32,
        o: *const f32,
        z: *const f32,
        weight: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        eps: f32,
        group_size: i32,
        n_groups: i32,
        n_rows: i32,
        norm_before_gate: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRelu2QuantF32(
        out: *mut f32,
        input: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        n_elems: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaAdapterUpAddQuantQ8Dp4aF32(
        y: *mut f32,
        adapter_mid: *const f32,
        adapter_gate: *const f32,
        w_q: *const i8,
        w_s: *const f32,
        xq: *mut i8,
        xs: *mut f32,
        hidden: i32,
        rank: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaMulBroadcastF32(
        x: *mut f32,
        vec: *const f32,
        n_rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaGatedResidualF32(
        x: *mut f32,
        branch: *const f32,
        gate: *const f32,
        n_rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaAdd2F32(
        out: *mut f32,
        a: *const f32,
        b: *const f32,
        n_elems: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaLoopStateUpdateExitF32(
        state: *mut f32,
        x: *const f32,
        proj_out: *const f32,
        proj_bias: *const f32,
        base_alpha_sp: *const f32,
        exit_gate: *const f32,
        n_rows: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaWideResidualReadF32(
        out: *mut f32,
        streams: *const f32,
        read_logit: *const f32,
        n_rows: i32,
        n_streams: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaWideResidualWriteF32(
        streams: *mut f32,
        update: *const f32,
        write_logit: *const f32,
        retention_logit: *const f32,
        max_forget: f32,
        n_rows: i32,
        n_streams: i32,
        hidden: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaClampedRelu2F32(
        data: *mut f32,
        n: i32,
        clamp_scale: f32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaDsaScoreSelectF32(
        packed_keys: *mut u64,
        out_indices: *mut i32,
        q: *const f32,
        k_cache: *const f32,
        weights: *const f32,
        n_rows: i32,
        start_pos: i32,
        heads: i32,
        head_dim: i32,
        topk: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaGatherKvFp4(
        dst_k: *mut u8,
        dst_k_scales: *mut u8,
        dst_v: *mut u8,
        dst_v_scales: *mut u8,
        src_k: *const u8,
        src_k_scales: *const u8,
        src_v: *const u8,
        src_v_scales: *const u8,
        indices: *const i32,
        count: i32,
        kv_stride: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaMistral5RouteTopkF32(
        out_indices: *mut i32,
        out_weights: *mut f32,
        logits: *const f32,
        biases: *const f32,
        n_rows: i32,
        num_experts: i32,
        top_k: i32,
        routed_scale: f32,
        bias_in_logit_space: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaWeightedAccumF32(
        dst: *mut f32,
        src: *const f32,
        weight: f32,
        n: i32,
        stream: CudaStream,
    ) -> i32;
    pub(crate) fn mantleCudaRht64RowsInPlaceF32(
        work: *mut f32,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaTcEncodeUnguidedF32(
        src: *const f32,
        block_imp: *const f32,
        scales: *mut u16,
        data: *mut u8,
        rows: i32,
        cols: i32,
        bits: i32,
        group: i32,
        stream: CudaStream,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mantleCudaTcEncodeGptqGroupF32(
        work: *const f32,
        u_mat: *const f32,
        block_imp: *const f32,
        scales: *mut u16,
        data: *mut u8,
        err: *mut f32,
        rows: i32,
        cols: i32,
        group_idx: i32,
        bits: i32,
        group: i32,
        stream: CudaStream,
    ) -> i32;
}

/// Copies the runtime's message for `code` into a `String`.
///
/// The pointer returned by `cudaGetErrorString` is a static string owned by the
/// runtime, so copying it here is always valid.
pub(crate) fn error_message(code: i32) -> String {
    if code == CUDA_SUCCESS {
        return "success".to_owned();
    }
    // SAFETY: the runtime maps every error code to a NUL-terminated static string.
    let pointer = unsafe { cudaGetErrorString(code) };
    if pointer.is_null() {
        return format!("unknown CUDA error {code}");
    }
    // SAFETY: non-null and NUL-terminated by the runtime contract above.
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}
