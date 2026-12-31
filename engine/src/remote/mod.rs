//! Remote inference, multi-node pipeline planning, and on-demand MCF tensor sharing.
//!
//! Pure `std::net` explicit little-endian binary protocol (`MNTL` v1) with
//! zero external dependencies so a low-VRAM laptop (e.g. RTX 3050 4 GiB) can
//! pair with a LAN GPU host (e.g. Carina RTX 3060 12 GiB) over TCP.

pub mod client;
pub mod planner;
pub mod protocol;
pub mod tensor_share;
pub mod worker;
