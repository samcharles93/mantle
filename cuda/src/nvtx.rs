//! NVTX ranges around the device work, for `nsys` and `ncu`.
//!
//! A range is a host-side marker: it never synchronises or touches the stream,
//! so it does not change what the GPU does. Labels carry the layer, the
//! operation and the shape, and are only formatted when a profiler is attached,
//! because the formatting would otherwise cost more than the markers do.
//!
//! These are separate from the engine's phase timers, which synchronise.

use std::cell::Cell;
use std::ffi::CString;
use std::sync::OnceLock;

use crate::ffi;

/// Whether a tool that consumes NVTX is attached.
///
/// NVTX has no query for this. `nsys` and `ncu` load their injection library
/// through `NVTX_INJECTION64_PATH`, so the variable is the signal, read once.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NVTX_INJECTION64_PATH").is_some())
}

thread_local! {
    static LAYER: Cell<usize> = const { Cell::new(0) };
}

/// Records the layer the decode path is in, so the shared per-block helpers
/// can name their ranges without every one of them taking an index.
pub(crate) fn set_layer(layer: usize) {
    LAYER.with(|cell| cell.set(layer));
}

/// The layer last passed to [`set_layer`] on this thread.
pub(crate) fn layer() -> usize {
    LAYER.with(Cell::get)
}

/// A range that ends when it is dropped.
pub(crate) struct Range {
    open: bool,
}

impl Range {
    /// Opens a range named by `label`, which is only called when profiling.
    pub(crate) fn new(label: impl FnOnce() -> String) -> Self {
        if !enabled() {
            return Self { open: false };
        }
        // A label never contains a NUL; an unrepresentable one is dropped
        // rather than failing the run it describes. The return value of the
        // push is not a success flag (profilers answer -1 for a recorded
        // range), so every range that was pushed is popped.
        let open = match CString::new(label()) {
            Ok(label) => {
                // SAFETY: the pointer is a live NUL-terminated string for the call.
                unsafe { ffi::mantleCudaNvtxPush(label.as_ptr()) };
                true
            }
            Err(_) => false,
        };
        Self { open }
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        if self.open {
            // SAFETY: pairs the push made in `new` on this thread.
            unsafe { ffi::mantleCudaNvtxPop() };
        }
    }
}

/// `let _range = nvtx_range!("L{layer} rope");` opens a range until the end of
/// the scope. The arguments are formatted only when a profiler is attached.
macro_rules! nvtx_range {
    ($($arg:tt)*) => {
        $crate::nvtx::Range::new(|| format!($($arg)*))
    };
}
pub(crate) use nvtx_range;
