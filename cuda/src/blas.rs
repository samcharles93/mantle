//! cuBLAS handle and the dense BF16 matrix-vector product.
//!
//! The preserved `.cu` kernels deliberately contain no dense matvec; the
//! dense projection path calls `cublasGemmEx` for every dense projection, with
//! BF16 weights and a BF16 conversion of the f32 activation. This module wraps
//! exactly that call so the device decode path sees a single GEMM summation
//! order.

use std::ffi::c_void;

use crate::{Cuda, CudaError, DType, DeviceBuffer, check, dim, ffi};

/// `CUDA_R_16BF`.
const CUBLAS_DATA_BF16: i32 = 14;
/// `CUDA_R_32F`.
const CUBLAS_DATA_F32: i32 = 0;
/// `CUBLAS_COMPUTE_32F`.
const CUBLAS_COMPUTE_32F: i32 = 68;
/// `CUBLAS_OP_T`.
const CUBLAS_OP_T: i32 = 1;
/// `CUBLAS_OP_N`.
const CUBLAS_OP_N: i32 = 0;
/// `CUBLAS_GEMM_DEFAULT`.
const CUBLAS_GEMM_DEFAULT: i32 = -1;

fn status_message(code: i32) -> &'static str {
    match code {
        1 => "not initialized",
        3 => "allocation failed",
        4 => "internal error",
        5 => "invalid value",
        6 => "architecture mismatch",
        7 => "mapping error",
        8 => "execution failed",
        11 => "not supported",
        13 => "license error",
        _ => "cuBLAS error",
    }
}

/// A cuBLAS handle bound to one stream.
///
/// Dropping the handle releases it. Buffers are owned by their [`DeviceBuffer`]s;
/// this type owns no memory.
pub struct Blas {
    handle: *mut c_void,
}

impl Blas {
    /// Creates a handle and binds it to the stream of `cuda`.
    pub fn new(cuda: &Cuda) -> Result<Self, CudaError> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-parameter for cublasCreate_v2.
        let status = unsafe { ffi::cublasCreate_v2(&mut handle) };
        if status != 0 || handle.is_null() {
            return Err(cublas_error("cublasCreate_v2", status));
        }
        // SAFETY: the handle was just created and the stream is live.
        let status = unsafe { ffi::cublasSetStream_v2(handle, cuda.stream) };
        if status != 0 {
            // Release the handle before reporting; no other owner exists yet.
            // SAFETY: the handle came from cublasCreate_v2 and is destroyed once.
            unsafe {
                ffi::cublasDestroy_v2(handle);
            }
            return Err(cublas_error("cublasSetStream_v2", status));
        }
        Ok(Self { handle })
    }

    /// `out = W * x` with BF16 weights and a BF16 activation.
    ///
    /// `w` holds `rows * stride` BF16 elements; `x` holds `cols` BF16 elements;
    /// `out` holds at least `rows` f32 elements. The GEMM uses the transpose
    /// form `C[rows,1] = A[cols,rows]^T * B[cols,1]`, accumulated in f32.
    pub fn matvec_bf16(
        &self,
        out: &mut DeviceBuffer,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
        stride: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cublasGemmEx";
        if w.dtype() != DType::BF16 {
            return Err(CudaError::invalid(OP, "weights must be BF16"));
        }
        if x.dtype() != DType::BF16 {
            return Err(CudaError::invalid(OP, "activation must be BF16"));
        }
        if out.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "output must be F32"));
        }
        if stride < cols {
            return Err(CudaError::invalid(
                OP,
                format!("stride {stride} is shorter than {cols} columns"),
            ));
        }
        let weight_elems = rows
            .checked_mul(stride)
            .ok_or_else(|| CudaError::invalid(OP, "rows * stride overflows"))?;
        w.require_len(weight_elems, OP)?;
        x.require_len(cols, OP)?;
        out.require_len(rows, OP)?;

        let rows_cuda = dim(OP, "rows", rows)?;
        let cols_cuda = dim(OP, "cols", cols)?;
        let stride_cuda = dim(OP, "stride", stride)?;
        let one = 1.0f32;
        let zero = 0.0f32;
        let w_ptr = w.typed_ptr(DType::BF16, OP)?;
        let x_ptr = x.typed_ptr(DType::BF16, OP)?;
        let out_ptr = out.f32_ptr(OP)?;
        // SAFETY: all three buffers cover the documented shapes, the two
        // scalar pointers are live for the duration of the call, and the
        // stream is live. `cublasGemmEx` is asynchronous on that stream.
        let status = unsafe {
            ffi::cublasGemmEx(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows_cuda,
                1,
                cols_cuda,
                std::ptr::from_ref(&one).cast(),
                w_ptr.cast_const(),
                CUBLAS_DATA_BF16,
                stride_cuda,
                x_ptr.cast_const(),
                CUBLAS_DATA_BF16,
                cols_cuda,
                std::ptr::from_ref(&zero).cast(),
                out_ptr.cast(),
                CUBLAS_DATA_F32,
                rows_cuda,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check(status, OP)
    }
}

impl Blas {
    /// `out = W * x` with f32 weights and an f32 activation.
    ///
    /// The same transpose form as [`Blas::matvec_bf16`]: `C[rows,1] =
    /// A[cols,rows]^T * B[cols,1]`, accumulated in f32.
    pub fn matvec_f32(
        &self,
        out: &mut DeviceBuffer,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        rows: usize,
        cols: usize,
        stride: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cublasGemmEx";
        if w.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "weights must be F32"));
        }
        if x.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "activation must be F32"));
        }
        if out.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "output must be F32"));
        }
        if stride < cols {
            return Err(CudaError::invalid(
                OP,
                format!("stride {stride} is shorter than {cols} columns"),
            ));
        }
        let weight_elems = rows
            .checked_mul(stride)
            .ok_or_else(|| CudaError::invalid(OP, "rows * stride overflows"))?;
        w.require_len(weight_elems, OP)?;
        x.require_len(cols, OP)?;
        out.require_len(rows, OP)?;

        let rows_cuda = dim(OP, "rows", rows)?;
        let cols_cuda = dim(OP, "cols", cols)?;
        let stride_cuda = dim(OP, "stride", stride)?;
        let one = 1.0f32;
        let zero = 0.0f32;
        let w_ptr = w.typed_ptr(DType::F32, OP)?;
        let x_ptr = x.typed_ptr(DType::F32, OP)?;
        let out_ptr = out.f32_ptr(OP)?;
        // SAFETY: all three buffers cover the documented shapes, the scalar
        // pointers are live for the call, and the stream is live.
        let status = unsafe {
            ffi::cublasGemmEx(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows_cuda,
                1,
                cols_cuda,
                std::ptr::from_ref(&one).cast(),
                w_ptr.cast_const(),
                CUBLAS_DATA_F32,
                stride_cuda,
                x_ptr.cast_const(),
                CUBLAS_DATA_F32,
                cols_cuda,
                std::ptr::from_ref(&zero).cast(),
                out_ptr.cast(),
                CUBLAS_DATA_F32,
                rows_cuda,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check(status, OP)
    }
}

impl Blas {
    /// `out[n, rows] = x[n, cols] * W^T` with BF16 weights and activations.
    ///
    /// The batched form of [`Blas::matvec_bf16`]: the same transpose GEMM with
    /// `n` right-hand sides, `C[rows,n] = A[cols,rows]^T * B[cols,n]`, f32
    /// accumulation. `x` is `n` row-major rows of `cols`; `out` is `n` rows of
    /// `rows`. This is the call the reference's batched prefill makes.
    pub fn gemm_bf16(
        &self,
        out: &mut DeviceBuffer,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        shape: GemmShape,
    ) -> Result<(), CudaError> {
        self.gemm(out, w, x, shape, DType::BF16, CUBLAS_DATA_BF16)
    }

    /// `out[n, rows] = x[n, cols] * W^T` with f32 weights and activations.
    pub fn gemm_f32(
        &self,
        out: &mut DeviceBuffer,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        shape: GemmShape,
    ) -> Result<(), CudaError> {
        self.gemm(out, w, x, shape, DType::F32, CUBLAS_DATA_F32)
    }

    fn gemm(
        &self,
        out: &mut DeviceBuffer,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        shape: GemmShape,
        dtype: DType,
        cublas_type: i32,
    ) -> Result<(), CudaError> {
        const OP: &str = "cublasGemmEx";
        let GemmShape {
            rows,
            n,
            cols,
            stride,
        } = shape;
        if w.dtype() != dtype || x.dtype() != dtype {
            return Err(CudaError::invalid(
                OP,
                format!("weights and activation must both be {dtype:?}"),
            ));
        }
        if out.dtype() != DType::F32 {
            return Err(CudaError::invalid(OP, "output must be F32"));
        }
        if n == 0 || stride < cols {
            return Err(CudaError::invalid(
                OP,
                format!("n={n}, stride {stride} and {cols} columns do not form a GEMM"),
            ));
        }
        let weight_elems = rows
            .checked_mul(stride)
            .ok_or_else(|| CudaError::invalid(OP, "rows * stride overflows"))?;
        let x_elems = n
            .checked_mul(cols)
            .ok_or_else(|| CudaError::invalid(OP, "n * cols overflows"))?;
        let out_elems = n
            .checked_mul(rows)
            .ok_or_else(|| CudaError::invalid(OP, "n * rows overflows"))?;
        w.require_len(weight_elems, OP)?;
        x.require_len(x_elems, OP)?;
        out.require_len(out_elems, OP)?;

        let rows_cuda = dim(OP, "rows", rows)?;
        let n_cuda = dim(OP, "n", n)?;
        let cols_cuda = dim(OP, "cols", cols)?;
        let stride_cuda = dim(OP, "stride", stride)?;
        let one = 1.0f32;
        let zero = 0.0f32;
        let w_ptr = w.typed_ptr(dtype, OP)?;
        let x_ptr = x.typed_ptr(dtype, OP)?;
        let out_ptr = out.f32_ptr(OP)?;
        // SAFETY: the three buffers cover the shapes checked above, the two
        // scalar pointers are live for the call, and the stream is live.
        // `cublasGemmEx` is asynchronous on that stream.
        let status = unsafe {
            ffi::cublasGemmEx(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                rows_cuda,
                n_cuda,
                cols_cuda,
                std::ptr::from_ref(&one).cast(),
                w_ptr.cast_const(),
                cublas_type,
                stride_cuda,
                x_ptr.cast_const(),
                cublas_type,
                cols_cuda,
                std::ptr::from_ref(&zero).cast(),
                out_ptr.cast(),
                CUBLAS_DATA_F32,
                rows_cuda,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check(status, OP)
    }

    /// Trailing block-GPTQ update in row-major order:
    /// `work[0..rows, c1..cols] -= err[0..rows, 0..bw] @ u_mat[c0..c1, c1..cols]`,
    /// where `bw = c1 - c0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_sub_trailing_row_major(
        &self,
        work: &mut DeviceBuffer,
        err: &DeviceBuffer,
        u_mat: &DeviceBuffer,
        rows: usize,
        cols: usize,
        c0: usize,
        c1: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "cublasGemmEx (GPTQ trailing)";
        if rows == 0 || c1 >= cols {
            return Ok(());
        }
        if c0 >= c1 {
            return Err(CudaError::invalid(OP, "empty GPTQ column block"));
        }
        let bw = c1 - c0;
        let tail = cols - c1;
        work.require_len(
            rows.checked_mul(cols)
                .ok_or_else(|| CudaError::invalid(OP, "work len overflows"))?,
            OP,
        )?;
        err.require_len(
            rows.checked_mul(bw)
                .ok_or_else(|| CudaError::invalid(OP, "err len overflows"))?,
            OP,
        )?;
        u_mat.require_len(
            cols.checked_mul(cols)
                .ok_or_else(|| CudaError::invalid(OP, "u_mat len overflows"))?,
            OP,
        )?;

        let m_cuda = dim(OP, "tail", tail)?;
        let n_cuda = dim(OP, "rows", rows)?;
        let k_cuda = dim(OP, "bw", bw)?;
        let cols_cuda = dim(OP, "cols", cols)?;
        let bw_cuda = dim(OP, "bw", bw)?;
        let alpha = -1.0f32;
        let beta = 1.0f32;
        let u_ptr = u_mat.f32_const(OP)?;
        let err_ptr = err.f32_const(OP)?;
        let work_ptr = work.f32_ptr(OP)?;
        let u_off = c0
            .checked_mul(cols)
            .and_then(|v| v.checked_add(c1))
            .ok_or_else(|| CudaError::invalid(OP, "u_mat offset overflows"))?;
        // SAFETY: `work`, `err`, and `u_mat` bounds cover `[0..rows, c1..cols]`,
        // `[0..rows, 0..bw]`, and `[c0..c1, c1..cols]` respectively; `alpha` and
        // `beta` live for the call.
        let status = unsafe {
            ffi::cublasGemmEx(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                m_cuda,
                n_cuda,
                k_cuda,
                std::ptr::from_ref(&alpha).cast(),
                u_ptr.add(u_off).cast(),
                CUBLAS_DATA_F32,
                cols_cuda,
                err_ptr.cast(),
                CUBLAS_DATA_F32,
                bw_cuda,
                std::ptr::from_ref(&beta).cast(),
                work_ptr.add(c1).cast(),
                CUBLAS_DATA_F32,
                cols_cuda,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        check(status, OP)
    }
}

/// The dimensions of one batched projection.
#[derive(Clone, Copy, Debug)]
pub struct GemmShape {
    /// Output width: rows of the weight matrix.
    pub rows: usize,
    /// Activation rows.
    pub n: usize,
    /// Input width: columns of the weight matrix.
    pub cols: usize,
    /// Elements between weight rows (at least `cols`).
    pub stride: usize,
}

impl Drop for Blas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle came from cublasCreate_v2 and is destroyed once.
            unsafe {
                ffi::cublasDestroy_v2(self.handle);
            }
        }
    }
}

fn cublas_error(operation: &'static str, status: i32) -> CudaError {
    CudaError::external(
        operation,
        status,
        format!("{} ({status})", status_message(status)),
    )
}
