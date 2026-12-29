//! Routed (mixture-of-experts) FFN on the device.
//!
//! The router matvec, the deterministic top-k, the selected experts' gate/up
//! and down matvecs read straight from native `NVFP4`/`MXFP8` payloads, the
//! gated activation and the weighted accumulation all run on the device. The
//! host sees the block's output rows only.

#![allow(clippy::too_many_arguments)]

mod arena;
mod batch;
mod common;
mod native;
mod native_batch;
mod pool;
mod pooled;
mod router;
mod table;
mod table_batch;
mod table_decode;
#[cfg(test)]
mod tests;

pub use self::arena::*;
pub use self::batch::*;
pub use self::common::*;
pub use self::native::*;
pub use self::native_batch::*;
pub use self::pool::*;
pub use self::pooled::*;
pub(crate) use self::router::*;
pub use self::table::*;
pub use self::table_batch::*;
pub use self::table_decode::*;
