//! The index-width bound of the flat kernels `softmax.cu` hosts.
//!
//! `dim()` refuses a single launch argument above `INT_MAX`, so a flat kernel's
//! real guard is the element plane: `rows * cols` is computed in `size_t` and
//! the block count is refused before it narrows into `dim3`. Ten to the twelfth
//! elements is 3,906,250,000 blocks of 256, past `INT_MAX`, and every argument
//! is individually under `INT_MAX`, so `dim()` passes it. The two dequantize
//! launchers are the only `softmax.cu` entry points reached that way without
//! allocating anything: the refusal happens before the launch reads a pointer,
//! so the buffers below are dangling on purpose and a launcher that narrows the
//! block count instead of refusing it launches 3.9 billion blocks over them,
//! which the synchronise at the end reports as a fault.
//!
//! The device-side indices widened in the same file (`row *
//! super_blocks_per_row` in the k4 rows matvec, the `size_t` softmax and argmax
//! scans) need more than `2^31` real elements to leave their range, so they stay
//! covered by the numeric tests, which this change leaves bit-identical.
//!
//! Without a CUDA device the test prints why it skipped.

use mantle_cuda::Cuda;
use std::ffi::{c_int, c_void};
use std::ptr::{NonNull, null_mut};

/// `cudaErrorInvalidValue`, the launchers' own refusal code.
const INVALID_VALUE: c_int = 1;

/// `10^6 x 10^6` f16 elements, and its 32-element blocks per row.
const ROWS: c_int = 1_000_000;
const COLS: c_int = 1_000_000;
const BLOCKS_PER_ROW: c_int = COLS / 32;

// The launchers are `extern "C"` in `softmax.cu`. The safe wrappers in
// `matvec.rs` refuse a plane this size on buffer length before they reach them,
// so the bound is only observable from the exported symbol.
unsafe extern "C" {
    fn mantleCudaDequantizeQ4ToF16(
        q_data: *const u8,
        scales_f16: *const u16,
        out_f16: *mut u16,
        rows: c_int,
        blocks_per_row: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn mantleCudaDequantizeK4ToF16(
        q_data: *const u8,
        super_scales_f16: *const u16,
        sub_scales: *const u8,
        out_f16: *mut u16,
        rows: c_int,
        blocks_per_row: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            println!("skipping softmax index bound: {error}");
            None
        }
        Err(error) => panic!("cuda: {error}"),
    }
}

#[test]
fn plane_past_int_max_blocks_is_refused() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    // Never dereferenced: both launchers return before the launch when the
    // plane does not fit the grid.
    let q: *const u8 = NonNull::dangling().as_ptr();
    let scales: *const u16 = NonNull::dangling().as_ptr();
    let out: *mut u16 = NonNull::dangling().as_ptr();
    // The default stream, so no stream state is needed to reach the guard.
    let stream: *mut c_void = null_mut();

    let blocks = (ROWS as i64 * COLS as i64 + 255) / 256;
    let q4 =
        unsafe { mantleCudaDequantizeQ4ToF16(q, scales, out, ROWS, BLOCKS_PER_ROW, COLS, stream) };
    assert_eq!(
        q4, INVALID_VALUE,
        "q4 dequantize of {ROWS}x{COLS} launched instead of refusing the {blocks} blocks it needs"
    );

    let k4 = unsafe {
        mantleCudaDequantizeK4ToF16(q, scales, q, out, ROWS, BLOCKS_PER_ROW, COLS, stream)
    };
    assert_eq!(
        k4, INVALID_VALUE,
        "k4 dequantize of {ROWS}x{COLS} launched instead of refusing the {blocks} blocks it needs"
    );

    // A refused launch leaves nothing pending; a wrapped one would surface here.
    cuda.synchronize()
        .expect("no kernel may run over the refusing pointers");
}
