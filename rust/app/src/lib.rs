//! The library half of the `mantle` binary.
//!
//! Only the parts that need testing from outside the binary live here. The
//! subcommands are in `main.rs`; chat-template rendering is here because its
//! fixture tests drive it as a library.

pub mod template;
