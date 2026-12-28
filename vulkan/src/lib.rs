//! Vulkan compute backend for Mantle (targeted at Pixel Tensor Mali-G715 /
//! PowerVR GPUs and desktop Vulkan devices).
//!
//! Uses `ash` with dynamic `libvulkan.so` loading, so no link-time Vulkan SDK
//! is required for host or `aarch64-linux-android` builds.

pub mod cmd;
pub mod context;
pub mod error;
pub mod memory;
pub mod model;
mod moe;
pub mod ops;
pub mod pipeline;
pub mod profile;

pub use model::{VulkanDeviceOptions, VulkanKvType, VulkanModel, VulkanResidencyReport};

use std::cell::RefCell;
use std::mem::size_of;

use ash::vk;
use mantle_kernels::gemm::quant::BuiltPacked4BlockMajor;
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};

use cmd::CommandRecorder;
pub use context::{CoopMatrixShape, DeviceCaps, DeviceInfo, VulkanDevice};
pub use error::VulkanError;
use memory::{BufferSlice, DEFAULT_STAGING_BYTES, DeviceArena, DeviceBuffer, StagingBuffer};
use pipeline::PipelineRegistry;

const F32_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f32_matvec.spv"));
const K4_MATVEC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k4_matvec.spv"));

/// Invocations per workgroup in the base `k4_matvec` shader.
const WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K4Params {
    rows: u32,
    blocks: u32,
    super_blocks: u32,
}

/// High-level Vulkan compute context for standalone kernel calls and tests.
pub struct VulkanContext {
    device: VulkanDevice,
    pipelines: PipelineRegistry,
    arena: RefCell<DeviceArena>,
    staging: StagingBuffer,
    cmd: RefCell<CommandRecorder>,
}

/// A resident `k4` weight matrix: repacked block-major and uploaded once.
pub struct K4Matrix<'a> {
    ctx: &'a VulkanContext,
    data: DeviceBuffer,
    subs: DeviceBuffer,
    supers: DeviceBuffer,
    rows: usize,
    blocks: usize,
}

impl Drop for K4Matrix<'_> {
    fn drop(&mut self) {
        self.data.destroy(&self.ctx.device);
        self.subs.destroy(&self.ctx.device);
        self.supers.destroy(&self.ctx.device);
    }
}

impl K4Matrix<'_> {
    /// Output rows of the matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// 32-element blocks per row.
    pub fn blocks_per_row(&self) -> usize {
        self.blocks
    }
}

impl VulkanContext {
    /// Initialise Vulkan, pick the best compute-capable GPU, and build the
    /// base compute pipelines.
    pub fn new() -> Result<Self, String> {
        let device = VulkanDevice::new().map_err(|e| e.to_string())?;
        let mut pipelines = PipelineRegistry::new();
        pipelines
            .register(
                &device,
                "f32_matvec",
                F32_MATVEC_SPV,
                3,
                size_of::<MatvecParams>(),
            )
            .map_err(|e| e.to_string())?;
        pipelines
            .register(
                &device,
                "k4_matvec",
                K4_MATVEC_SPV,
                6,
                size_of::<K4Params>(),
            )
            .map_err(|e| e.to_string())?;

        let arena = DeviceArena::new(&device);
        let staging =
            StagingBuffer::new(&device, DEFAULT_STAGING_BYTES).map_err(|e| e.to_string())?;
        let cmd = CommandRecorder::new(&device, false).map_err(|e| e.to_string())?;

        Ok(Self {
            device,
            pipelines,
            arena: RefCell::new(arena),
            staging,
            cmd: RefCell::new(cmd),
        })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.device.info()
    }

    pub fn device_caps(&self) -> &DeviceCaps {
        self.device.caps()
    }

    /// `dst[r] = dot(w_row_r, x)` executed on the Vulkan compute queue.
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

        let w_bytes = as_bytes(&w[..(rows - 1) * stride + cols]);
        let x_bytes = as_bytes(&x[..cols]);
        let dst_size = byte_len(dst);

        let mut buf_w = self.upload_device_bytes(w_bytes)?;
        let mut buf_x = self.upload_device_bytes(x_bytes)?;
        let mut buf_dst =
            DeviceBuffer::new_device_local(&self.device, dst_size).map_err(|e| e.to_string())?;

        let result = (|| -> Result<(), String> {
            let params = MatvecParams {
                rows: u32::try_from(rows).map_err(|_| "rows overflow u32")?,
                cols: u32::try_from(cols).map_err(|_| "cols overflow u32")?,
                stride: u32::try_from(stride).map_err(|_| "stride overflow u32")?,
            };
            let groups = u32::try_from(rows).map_err(|_| "rows overflow u32")?;
            let pipe = self
                .pipelines
                .get("f32_matvec")
                .map_err(|e| e.to_string())?;
            let mut cmd = self.cmd.borrow_mut();
            cmd.begin(&self.device).map_err(|e| e.to_string())?;
            cmd.dispatch(
                &self.device,
                pipe,
                &[buf_w.as_slice(), buf_x.as_slice(), buf_dst.as_slice()],
                push_bytes(&params),
                [groups, 1, 1],
                None,
            )
            .map_err(|e| e.to_string())?;
            cmd.submit_and_wait(&self.device)
                .map_err(|e| e.to_string())?;
            drop(cmd);

            self.download_f32(buf_dst.as_slice(), dst)
        })();

        buf_w.destroy(&self.device);
        buf_x.destroy(&self.device);
        buf_dst.destroy(&self.device);
        result
    }

    /// Repacks and uploads a `k4` matrix into resident device buffers.
    pub fn upload_k4(&self, w: &BuiltPacked4BlockMajor) -> Result<K4Matrix<'_>, String> {
        let data = self.upload_device_bytes(&w.data)?;
        let subs = self.upload_device_bytes(as_bytes(&w.subs))?;
        let supers = self.upload_device_bytes(as_bytes(&w.supers))?;
        Ok(K4Matrix {
            ctx: self,
            data,
            subs,
            supers,
            rows: w.rows,
            blocks: w.blocks_per_row,
        })
    }

    /// `dst[row] = sum over blocks of dot(w4_row_block, x_block) * scales`,
    /// bit-identical to the CPU `k4` matvec.
    pub fn k4_matvec(&self, dst: &mut [f32], w: &K4Matrix<'_>, x: &[f32]) -> Result<(), String> {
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

        let mut buf_xq = self.upload_device_bytes(as_bytes(&xq))?;
        let mut buf_xs = self.upload_device_bytes(as_bytes(&xscales))?;
        let mut buf_dst = DeviceBuffer::new_device_local(&self.device, byte_len(&dst[..rows]))
            .map_err(|e| e.to_string())?;

        let result = (|| -> Result<(), String> {
            let params = K4Params {
                rows: u32::try_from(rows).map_err(|_| "rows overflow u32")?,
                blocks: u32::try_from(blocks).map_err(|_| "blocks overflow u32")?,
                super_blocks: u32::try_from(blocks.div_ceil(8))
                    .map_err(|_| "super blocks overflow u32")?,
            };
            let groups = u32::try_from(rows.div_ceil(WORKGROUP as usize))
                .map_err(|_| "rows overflow u32")?;
            let pipe = self.pipelines.get("k4_matvec").map_err(|e| e.to_string())?;
            let mut cmd = self.cmd.borrow_mut();
            cmd.begin(&self.device).map_err(|e| e.to_string())?;
            cmd.dispatch(
                &self.device,
                pipe,
                &[
                    w.data.as_slice(),
                    w.subs.as_slice(),
                    w.supers.as_slice(),
                    buf_xq.as_slice(),
                    buf_xs.as_slice(),
                    buf_dst.as_slice(),
                ],
                push_bytes(&params),
                [groups, 1, 1],
                None,
            )
            .map_err(|e| e.to_string())?;
            cmd.submit_and_wait(&self.device)
                .map_err(|e| e.to_string())?;
            drop(cmd);

            self.download_f32(buf_dst.as_slice(), &mut dst[..rows])
        })();

        buf_xq.destroy(&self.device);
        buf_xs.destroy(&self.device);
        buf_dst.destroy(&self.device);
        result
    }

    fn upload_device_bytes(&self, data: &[u8]) -> Result<DeviceBuffer, String> {
        let buf = DeviceBuffer::new_device_local(&self.device, data.len() as vk::DeviceSize)
            .map_err(|e| e.to_string())?;
        let mut cmd = self.cmd.borrow_mut();
        self.staging
            .upload_bytes(&self.device, &mut cmd, buf.as_slice(), data)
            .map_err(|e| e.to_string())?;
        Ok(buf)
    }

    fn download_f32(&self, src: BufferSlice, dst: &mut [f32]) -> Result<(), String> {
        let bytes = as_bytes_mut(dst);
        let mut cmd = self.cmd.borrow_mut();
        self.staging
            .download_bytes(&self.device, &mut cmd, src, bytes)
            .map_err(|e| e.to_string())
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        self.cmd.borrow_mut().destroy(&self.device);
        self.staging.destroy(&self.device);
        self.arena.borrow_mut().destroy(&self.device);
        self.pipelines.destroy(&self.device);
    }
}

/// Bytes of a POD slice (`f32`, `i8`, `u8`).
pub(crate) fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: callers pass plain-old-data element types.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Mutable bytes of a POD slice (`f32`, `u32`, `i8`, `u8`).
pub(crate) fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: callers pass plain-old-data element types.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

pub(crate) fn byte_len<T>(v: &[T]) -> vk::DeviceSize {
    std::mem::size_of_val(v) as vk::DeviceSize
}

pub(crate) fn push_bytes<T>(params: &T) -> &[u8] {
    // SAFETY: `T` is a `#[repr(C)]` push-constant struct of plain integers/floats.
    unsafe { std::slice::from_raw_parts((params as *const T).cast::<u8>(), size_of::<T>()) }
}

#[cfg(test)]
fn k4_reference(dst: &mut [f32], w: &BuiltPacked4BlockMajor, xq: &[i8], xscales: &[f32]) {
    // MinGW's software fmaf can round twice. The fixture's small integer
    // dots and bounded scales fit the product and sum in f64 before the
    // single f32 rounding at each shader FMA.
    let fma = |a: f32, b: f32, c: f32| (f64::from(a) * f64::from(b) + f64::from(c)) as f32;
    let rows = w.rows;
    let blocks = w.blocks_per_row;
    let sbpr = blocks.div_ceil(8);
    for (row, out) in dst[..rows].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for sb in 0..sbpr {
            let b0 = sb * 8;
            let b_end = (b0 + 8).min(blocks);
            let mut s = 0.0f32;
            for b in b0..b_end {
                let base = (b * rows + row) * 16;
                let even = &xq[b * 32..b * 32 + 16];
                let odd = &xq[b * 32 + 16..b * 32 + 32];
                let mut dot = 0i32;
                for i in 0..16 {
                    let byte = w.data[base + i];
                    let lo = i32::from((byte << 4) as i8 >> 4);
                    let hi = i32::from(byte as i8 >> 4);
                    dot += lo * i32::from(even[i]) + hi * i32::from(odd[i]);
                }
                let u = w.subs[b * rows + row];
                s = fma(dot as f32 * u, xscales[b], s);
            }
            acc = fma(s, w.supers[sb * rows + row], acc);
        }
        *out = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_kernels::gemm::layout::quant_layout;
    use mantle_kernels::gemm::quant::{QuantMat, build_packed4_block_major, matvec_packed4};
    use memory::query_vram_info;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn arena_suballocates_with_alignment_and_multiple_slabs() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut arena = DeviceArena::new(&dev);
        let align = dev.caps().min_storage_buffer_offset_alignment.max(256);

        let a = arena.alloc(&dev, 1000).expect("alloc a");
        let b = arena.alloc(&dev, 333).expect("alloc b");
        assert_eq!(a.offset % align, 0);
        assert_eq!(b.offset % align, 0);
        assert!(b.offset >= a.offset + a.size);

        // Allocate > half slab (96 MiB) to force a dedicated allocation.
        let big = arena.alloc(&dev, 96 * 1024 * 1024).expect("alloc big");
        assert_eq!(big.offset, 0);
        assert_eq!(arena.slab_count(), 2);

        let vram = query_vram_info(&dev, arena.allocated_bytes());
        assert!(vram.total > 0);
        arena.destroy(&dev);
    }

    #[test]
    fn staging_roundtrips_larger_than_chunk_capacity() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut transfers = memory::ModelTransfers::new(&dev, 64 * 1024).expect("transfers");
        let staging = transfers.staging(&dev).expect("small staging");
        let mut cmd = CommandRecorder::new(&dev, false).expect("cmd");
        let total = 180 * 1024;
        let payload: Vec<u8> = (0..total).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        let mut dst_buf =
            DeviceBuffer::new_device_local(&dev, total as vk::DeviceSize).expect("buf");
        staging
            .upload_bytes(&dev, &mut cmd, dst_buf.as_slice(), &payload)
            .expect("upload");

        let mut got = vec![0u8; total];
        staging
            .download_bytes(&dev, &mut cmd, dst_buf.as_slice(), &mut got)
            .expect("download");
        assert_eq!(got, payload);

        // Cross staging boundaries both between rows and within one row.
        for (stride, width, count) in [(4097, 4091, 11), (20_000, 18_000, 2)] {
            let mut rows = vec![vec![0.0f32; width]; count];
            cmd.begin(&dev).unwrap();
            transfers
                .readback_logits(&dev, &mut cmd, &dst_buf, stride, &mut rows)
                .expect("strided readback");
            for (i, row) in rows.iter().enumerate() {
                let start = i * stride * size_of::<f32>();
                assert_eq!(
                    as_bytes(row),
                    &payload[start..start + width * size_of::<f32>()]
                );
            }
        }

        dst_buf.destroy(&dev);
        cmd.destroy(&dev);
        transfers.destroy(&dev);
    }

    #[test]
    fn profiler_collects_gpu_timestamps_across_batched_dispatches() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut pipes = PipelineRegistry::new();
        pipes
            .register(
                &dev,
                "f32_matvec",
                F32_MATVEC_SPV,
                3,
                size_of::<MatvecParams>(),
            )
            .expect("pipe");
        let mut staging = StagingBuffer::new(&dev, 1024 * 1024).expect("staging");
        let mut cmd = CommandRecorder::new(&dev, true).expect("cmd with profile");

        let rows = 16usize;
        let cols = 64usize;
        let w = vec![1.0f32; rows * cols];
        let x = vec![2.0f32; cols];
        let mut buf_w = DeviceBuffer::new_device_local(&dev, byte_len(&w)).expect("w");
        let mut buf_x = DeviceBuffer::new_device_local(&dev, byte_len(&x)).expect("x");
        let mut buf_dst = DeviceBuffer::new_device_local(&dev, (rows * 4) as u64).expect("dst");

        staging
            .upload_bytes(&dev, &mut cmd, buf_w.as_slice(), as_bytes(&w))
            .expect("up w");
        staging
            .upload_bytes(&dev, &mut cmd, buf_x.as_slice(), as_bytes(&x))
            .expect("up x");

        let params = MatvecParams {
            rows: rows as u32,
            cols: cols as u32,
            stride: cols as u32,
        };
        let pipe = pipes.get("f32_matvec").expect("get");
        cmd.begin(&dev).expect("begin");
        cmd.dispatch(
            &dev,
            pipe,
            &[buf_w.as_slice(), buf_x.as_slice(), buf_dst.as_slice()],
            push_bytes(&params),
            [rows as u32, 1, 1],
            Some("f32_matvec"),
        )
        .expect("dispatch 1");
        cmd.barrier(&dev);
        cmd.dispatch(
            &dev,
            pipe,
            &[buf_w.as_slice(), buf_x.as_slice(), buf_dst.as_slice()],
            push_bytes(&params),
            [rows as u32, 1, 1],
            Some("f32_matvec"),
        )
        .expect("dispatch 2");
        cmd.submit_and_wait(&dev).expect("submit");

        let report = cmd.profiler().report();
        if cmd.profiler().is_enabled() {
            assert!(report.contains("f32_matvec"), "{report}");
            assert!(report.contains("2"), "{report}");
        }

        buf_w.destroy(&dev);
        buf_x.destroy(&dev);
        buf_dst.destroy(&dev);
        cmd.destroy(&dev);
        staging.destroy(&dev);
        pipes.destroy(&dev);
    }

    #[test]
    fn f32_matvec_matches_scalar_when_vulkan_present() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = VulkanContext::new() else {
            return;
        };
        let rows = 17;
        let cols = 131;
        let stride = 136;
        let w: Vec<f32> = (0..rows * stride)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut got = vec![0.0f32; rows];
        ctx.f32_matvec(&mut got, &w, stride, cols, &x)
            .expect("vulkan f32_matvec");

        for (r, &g) in got.iter().enumerate() {
            let mut want = 0.0f32;
            for c in 0..cols {
                want += w[r * stride + c] * x[c];
            }
            assert!(
                (g - want).abs() < 1e-4,
                "row {r}: got {g}, want {want} (device {:?})",
                ctx.device_info()
            );
        }
    }

    fn k4_fixture(rows: usize, cols: usize) -> Vec<u8> {
        let size = mcf::quant_payload_size(&[rows as u64, cols as u64], mcf::DType::K4)
            .expect("size") as usize;
        let layout = quant_layout(rows, cols, mcf::DType::K4, size).expect("layout");
        let mut raw = vec![0u8; size];
        for sb in 0..layout.scale_count {
            let off = layout.scale_off + sb * 2;
            let bits = 0x3800u16 + ((sb * 37) % 0x400) as u16;
            raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        }
        for b in 0..layout.sub_scale_count {
            raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
        }
        for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
            *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
        }
        raw
    }

    #[test]
    fn k4_reference_and_shader_match_the_cpu_matvec() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = VulkanContext::new() else {
            return;
        };
        let (rows, blocks) = (96usize, 9usize);
        let cols = blocks * 32;
        let raw = k4_fixture(rows, cols);
        let w = QuantMat {
            rows,
            cols,
            dtype: mcf::DType::K4,
            raw: &raw,
            cache: None,
            packed4x8: None,
        };
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();

        let mut want = vec![0.0f32; rows];
        matvec_packed4(&mut want, &w, &x).expect("cpu matvec");

        let repacked = build_packed4_block_major(&w).expect("repack");
        let mut xq = vec![0i8; blocks * 32];
        let mut xscales = vec![0.0f32; blocks];
        quantize_activation_blocks(
            &x,
            blocks,
            &mut xscales,
            QuantOutputs {
                q8_pair: Some(&mut xq),
                ..Default::default()
            },
        );
        let mut reference = vec![0.0f32; rows];
        k4_reference(&mut reference, &repacked, &xq, &xscales);

        let matrix = ctx.upload_k4(&repacked).expect("upload");
        let mut got = vec![0.0f32; rows];
        ctx.k4_matvec(&mut got, &matrix, &x).expect("vulkan k4");

        for r in 0..rows {
            let tol = 1e-5 * want[r].abs().max(1.0);
            assert!(
                (reference[r] - want[r]).abs() <= tol,
                "row {r}: block-major fold {} vs matvec_packed4 {}",
                reference[r],
                want[r]
            );
            assert_eq!(
                got[r].to_bits(),
                reference[r].to_bits(),
                "row {r}: the shader differs from its reference (device {:?})",
                ctx.device_info()
            );
        }
    }
}
