//! Batched Metal compute command buffer and encoder recorder.

use std::time::Instant;

use crate::context::MetalDevice;
use crate::error::MetalError;
use crate::memory::BufferSlice;
use crate::profile::MetalProfiler;

/// Records one or more compute dispatches into a single Metal command buffer
/// and synchronises on demand.
pub struct CommandRecorder {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    active_cmd: Option<metal::CommandBuffer>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    active_enc: Option<metal::ComputeCommandEncoder>,
    dispatch_count: usize,
    profiler: MetalProfiler,
}

impl CommandRecorder {
    pub fn new(profile: bool) -> Self {
        Self {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            active_cmd: None,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            active_enc: None,
            dispatch_count: 0,
            profiler: MetalProfiler::new(profile),
        }
    }

    pub fn profiler(&self) -> &MetalProfiler {
        &self.profiler
    }

    pub fn profiler_mut(&mut self) -> &mut MetalProfiler {
        &mut self.profiler
    }

    pub fn begin(&mut self, dev: &MetalDevice) -> Result<(), MetalError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if self.active_cmd.is_none() {
                let cmd = dev.queue().new_command_buffer().to_owned();
                let enc = cmd.new_compute_command_encoder().to_owned();
                self.active_cmd = Some(cmd);
                self.active_enc = Some(enc);
                self.dispatch_count = 0;
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = dev;
            Err(MetalError::Metal(
                "Metal backend is only available on macOS and iOS".into(),
            ))
        }
    }

    /// Encode a buffer memory barrier inside the active compute pass.
    pub fn barrier(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if let Some(enc) = &self.active_enc {
                enc.memory_barrier_with_scope(metal::MTLBarrierScope::Buffers);
            }
        }
    }

    /// Dispatch a compute kernel with buffer bindings `0..buffers.len()` and
    /// inline constant bytes at buffer index `buffers.len()`.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn dispatch(
        &mut self,
        dev: &MetalDevice,
        pipeline: &metal::ComputePipelineState,
        buffers: &[BufferSlice],
        params: &[u8],
        grid_groups: [u64; 3],
        threads_per_group: [u64; 3],
        label: Option<&str>,
    ) -> Result<(), MetalError> {
        self.begin(dev)?;
        let enc = self
            .active_enc
            .as_ref()
            .ok_or_else(|| MetalError::Metal("no active compute encoder".into()))?;
        enc.set_compute_pipeline_state(pipeline);
        for (idx, buf) in buffers.iter().enumerate() {
            enc.set_buffer(idx as u64, Some(buf.raw()), buf.offset);
        }
        if !params.is_empty() {
            enc.set_bytes(
                buffers.len() as u64,
                params.len() as u64,
                params.as_ptr().cast(),
            );
        }
        let tg = metal::MTLSize::new(
            threads_per_group[0].max(1),
            threads_per_group[1].max(1),
            threads_per_group[2].max(1),
        );
        let grid = metal::MTLSize::new(
            grid_groups[0].max(1),
            grid_groups[1].max(1),
            grid_groups[2].max(1),
        );
        enc.dispatch_thread_groups(grid, tg);
        self.dispatch_count += 1;
        if let Some(name) = label {
            self.profiler.record_dispatch(name);
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        _dev: &MetalDevice,
        _pipeline: &(),
        _buffers: &[BufferSlice],
        _params: &[u8],
        _grid_groups: [u64; 3],
        _threads_per_group: [u64; 3],
        _label: Option<&str>,
    ) -> Result<(), MetalError> {
        Err(MetalError::Metal(
            "Metal backend is only available on macOS and iOS".into(),
        ))
    }

    /// Finish the active compute pass, submit to the queue, and wait for completion.
    pub fn submit_and_wait(&mut self, _dev: &MetalDevice) -> Result<(), MetalError> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if let Some(enc) = self.active_enc.take() {
                enc.end_encoding();
            }
            if let Some(cmd) = self.active_cmd.take() {
                let start = self.profiler.is_enabled().then(Instant::now);
                cmd.commit();
                cmd.wait_until_completed();
                if let Some(t0) = start {
                    let ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    self.profiler.flush_batch(ns);
                }
                self.dispatch_count = 0;
            }
            Ok(())
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = Instant::now();
            Ok(())
        }
    }

    pub fn pending_dispatches(&self) -> usize {
        self.dispatch_count
    }
}
