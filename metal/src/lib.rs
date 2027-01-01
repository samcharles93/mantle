//! Metal compute backend for Mantle (targeted at Apple Silicon GPUs).
//!
//! Uses `metal` with `MTLResourceOptions::StorageModeShared` unified memory
//! and compiles MSL shaders from `metal/shaders/*.metal` into `mantle.metallib`
//! at build time on macOS/iOS hosts.

pub mod cmd;
pub mod context;
pub mod error;
pub mod memory;
pub mod model;
mod moe;
pub mod ops;
pub mod pipeline;
pub mod profile;

pub use context::{DeviceCaps, DeviceInfo, MetalDevice};
pub use error::MetalError;
pub use model::{MetalDeviceOptions, MetalKvType, MetalModel, MetalResidencyReport};

use std::cell::RefCell;
use std::mem::size_of;

use mantle_kernels::gemm::quant::BuiltPacked4BlockMajor;
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};

use cmd::CommandRecorder;
use memory::MetalBuffer;
use ops::matmul::{dispatch_k4_matvec, dispatch_matvec};
use pipeline::PipelineRegistry;

/// High-level Metal compute context for standalone kernel calls and parity tests.
pub struct MetalContext {
    device: MetalDevice,
    pipelines: RefCell<PipelineRegistry>,
    cmd: RefCell<CommandRecorder>,
}

/// A resident `k4` weight matrix: repacked block-major in unified memory.
pub struct K4Matrix {
    data: MetalBuffer,
    subs: MetalBuffer,
    supers: MetalBuffer,
    rows: usize,
    blocks: usize,
}

impl K4Matrix {
    /// Output rows of the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// 32-element blocks per row.
    pub fn blocks_per_row(&self) -> usize {
        self.blocks
    }
}

impl MetalContext {
    /// Initialise Metal, select the default GPU, and load `mantle.metallib`.
    pub fn new() -> Result<Self, String> {
        let device = MetalDevice::new().map_err(|e| e.to_string())?;
        let pipelines = PipelineRegistry::new(&device).map_err(|e| e.to_string())?;
        let cmd = CommandRecorder::new(false);
        Ok(Self {
            device,
            pipelines: RefCell::new(pipelines),
            cmd: RefCell::new(cmd),
        })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.device.info()
    }

    pub fn device_caps(&self) -> &DeviceCaps {
        self.device.caps()
    }

    /// `dst[r] = dot(w_row_r, x)` executed on the Metal compute queue.
    pub fn f32_matvec(
        &self,
        dst: &mut [f32],
        w: &[f32],
        stride: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<(), String> {
        assert!(x.len() >= cols, "activation shorter than cols");
        assert!(stride >= cols, "stride shorter than cols");
        let rows = dst.len();
        if rows == 0 || cols == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        assert!(
            w.len() >= (rows - 1) * stride + cols,
            "weight buffer too short"
        );
        let buf_w =
            MetalBuffer::from_bytes(&self.device, as_bytes(&w[..(rows - 1) * stride + cols]))
                .map_err(|e| e.to_string())?;
        let buf_x = MetalBuffer::from_bytes(&self.device, as_bytes(&x[..cols]))
            .map_err(|e| e.to_string())?;
        let buf_dst = MetalBuffer::new_shared(&self.device, (rows * size_of::<f32>()) as u64)
            .map_err(|e| e.to_string())?;

        let mut reg = self.pipelines.borrow_mut();
        let mut cmd = self.cmd.borrow_mut();
        dispatch_matvec(
            &self.device,
            &mut reg,
            &mut cmd,
            "f32_matvec",
            buf_w.as_slice(),
            buf_x.as_slice(),
            buf_dst.as_slice(),
            u32::try_from(rows).map_err(|_| "rows overflow u32")?,
            u32::try_from(cols).map_err(|_| "cols overflow u32")?,
            u32::try_from(stride).map_err(|_| "stride overflow u32")?,
        )
        .map_err(|e| e.to_string())?;
        cmd.submit_and_wait(&self.device)
            .map_err(|e| e.to_string())?;
        buf_dst.read_f32(0, dst).map_err(|e| e.to_string())
    }

    /// Repacks and uploads a `k4` matrix into unified-memory Metal buffers.
    pub fn upload_k4(&self, w: &BuiltPacked4BlockMajor) -> Result<K4Matrix, String> {
        let data = MetalBuffer::from_bytes(&self.device, &w.data).map_err(|e| e.to_string())?;
        let subs =
            MetalBuffer::from_bytes(&self.device, as_bytes(&w.subs)).map_err(|e| e.to_string())?;
        let supers = MetalBuffer::from_bytes(&self.device, as_bytes(&w.supers))
            .map_err(|e| e.to_string())?;
        Ok(K4Matrix {
            data,
            subs,
            supers,
            rows: w.rows,
            blocks: w.blocks_per_row,
        })
    }

    /// `dst[row] = sum over blocks of dot(w4_row_block, x_block) * scales`.
    pub fn k4_matvec(&self, dst: &mut [f32], w: &K4Matrix, x: &[f32]) -> Result<(), String> {
        let blocks = w.blocks;
        let rows = w.rows;
        if dst.len() < rows {
            return Err(format!("dst holds {} rows, matrix has {rows}", dst.len()));
        }
        if blocks == 0 || rows == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        if x.len() < blocks * 32 {
            return Err(format!(
                "activation holds {} values, {blocks} blocks need {}",
                x.len(),
                blocks * 32
            ));
        }
        let mut xq = vec![0i8; blocks * 32];
        let mut xscales = vec![0.0f32; blocks];
        quantize_activation_blocks(
            x,
            blocks,
            &mut xscales,
            QuantOutputs {
                q8_pair: Some(&mut xq),
                ..Default::default()
            },
        );
        let buf_xq =
            MetalBuffer::from_bytes(&self.device, as_bytes(&xq)).map_err(|e| e.to_string())?;
        let buf_xs =
            MetalBuffer::from_bytes(&self.device, as_bytes(&xscales)).map_err(|e| e.to_string())?;
        let buf_dst = MetalBuffer::new_shared(&self.device, (rows * size_of::<f32>()) as u64)
            .map_err(|e| e.to_string())?;

        let mut reg = self.pipelines.borrow_mut();
        let mut cmd = self.cmd.borrow_mut();
        dispatch_k4_matvec(
            &self.device,
            &mut reg,
            &mut cmd,
            w.data.as_slice(),
            w.subs.as_slice(),
            w.supers.as_slice(),
            buf_xq.as_slice(),
            buf_xs.as_slice(),
            buf_dst.as_slice(),
            u32::try_from(rows).map_err(|_| "rows overflow u32")?,
            u32::try_from(blocks).map_err(|_| "blocks overflow u32")?,
        )
        .map_err(|e| e.to_string())?;
        cmd.submit_and_wait(&self.device)
            .map_err(|e| e.to_string())?;
        buf_dst
            .read_f32(0, &mut dst[..rows])
            .map_err(|e| e.to_string())
    }
}

/// Bytes of a POD slice (`f32`, `i8`, `u8`, `u32`).
pub(crate) fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: callers pass plain-old-data element types.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Mutable bytes of a POD slice (`f32`, `u32`, `i8`, `u8`).
pub(crate) fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: callers pass plain-old-data element types.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

pub(crate) fn push_bytes<T>(params: &T) -> &[u8] {
    // SAFETY: `T` is a `#[repr(C)]` constant-buffer struct of plain integers/floats.
    unsafe { std::slice::from_raw_parts((params as *const T).cast::<u8>(), size_of::<T>()) }
}
