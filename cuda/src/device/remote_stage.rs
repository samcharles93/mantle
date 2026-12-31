//! GPU-to-TCP activation stage bridge for multi-GPU pipeline sharding.
//!
//! Moves one hidden-state row (or one Mistral 5 multi-stream wide residual,
//! `S * hidden` elements) per token between device memory and the F16 wire
//! encoding. Buffers are allocated once in `new`, so steady-state hops do not
//! allocate.

use mantle_engine::remote::protocol::{f16_bytes_to_f32, f32_to_f16_bytes};

use super::DeviceError;

/// Reusable host-side staging buffers for one pipeline stage hop.
///
/// The owned vectors keep their capacity across tokens; every transfer clears
/// and refills them in place.
pub struct RemoteStageBridge {
    width: usize,
    host_f32: Vec<f32>,
    wire_f16: Vec<u8>,
}

impl RemoteStageBridge {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            host_f32: vec![0.0; width],
            wire_f16: Vec::with_capacity(width.saturating_mul(2)),
        }
    }

    fn check_wire_len(&self, wire: &[u8]) -> Result<(), DeviceError> {
        let expected = self.width.saturating_mul(2);
        if wire.len() != expected {
            return Err(DeviceError::Shape {
                tensor: "remote_stage".to_string(),
                message: format!(
                    "wire F16 payload has {} bytes, expected {expected} for width {}",
                    wire.len(),
                    self.width
                ),
            });
        }
        Ok(())
    }

    /// Downloads the first `width` device f32 values and encodes them as
    /// packed little-endian F16 bytes.
    pub fn download_to_wire_f16(
        &mut self,
        cuda: &crate::Cuda,
        buf: &crate::DeviceBuffer,
    ) -> Result<&[u8], DeviceError> {
        if self.host_f32.len() != self.width {
            self.host_f32.resize(self.width, 0.0);
        }
        buf.download_f32_prefix(cuda, &mut self.host_f32)?;
        self.wire_f16.clear();
        f32_to_f16_bytes(&self.host_f32, &mut self.wire_f16);
        Ok(&self.wire_f16)
    }

    /// Decodes packed little-endian F16 bytes into host f32 values and queues
    /// them into the first `width` device slots on the active stream.
    pub fn upload_from_wire_f16(
        &mut self,
        cuda: &crate::Cuda,
        wire: &[u8],
        buf: &mut crate::DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.check_wire_len(wire)?;
        self.host_f32.clear();
        f16_bytes_to_f32(wire, &mut self.host_f32).map_err(|err| DeviceError::Shape {
            tensor: "remote_stage".to_string(),
            message: format!("invalid F16 wire payload: {err}"),
        })?;
        buf.upload_f32_at(cuda, 0, &self.host_f32)?;
        Ok(())
    }

    /// Sends the stage activation at `pos` and receives the remote stage's
    /// reply, replacing `buf` with the decoded result.
    pub fn send_and_recv(
        &mut self,
        cuda: &crate::Cuda,
        client: &mut mantle_engine::remote::client::RemoteStageClient,
        pos: usize,
        buf: &mut crate::DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let pos = u32::try_from(pos).map_err(|_| {
            DeviceError::Unsupported(format!("remote stage position {pos} does not fit in u32"))
        })?;
        self.download_to_wire_f16(cuda, buf)?;
        let reply = client
            .forward_hidden_f16(pos, &self.wire_f16)
            .map_err(|err| {
                DeviceError::Unsupported(format!("remote stage forward_hidden: {err}"))
            })?;
        self.upload_from_wire_f16(cuda, &reply, buf)
    }
}

/// Estimates one bridge hop in microseconds: a forward F16 activation, the
/// round-trip latency, and the returned F16 activation.
///
/// `elems` is the number of f32 values in the payload (hidden width, or
/// `streams * hidden` for wide residuals); each crosses the wire at two bytes
/// per value in each direction.
pub fn estimate_pipeline_hop_us(elems: usize, link_gbps: f64, rtt_us: f64) -> f64 {
    if !link_gbps.is_finite() || link_gbps <= 0.0 || !rtt_us.is_finite() {
        return f64::INFINITY;
    }
    let wire_bytes = elems as f64 * 2.0;
    // Gbps -> bits per microsecond is link_gbps * 1000.
    let one_way_us = wire_bytes * 8.0 / (link_gbps * 1000.0);
    (2.0 * one_way_us) + rtt_us.max(0.0)
}
