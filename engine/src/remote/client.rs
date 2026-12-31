//! TCP client for Mantle remote inference workers.
//!
//! Speaks the framed `MNTL` byte protocol from [`super::protocol`]. One
//! connection carries one remote session; every request is answered by exactly
//! one reply frame, or an `Error` frame that is surfaced as an `io::Error`.

use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::generate::Model;

use super::protocol::{
    ForwardHiddenReq, LoadAck, LoadModelReq, NodeInfo, OpCode, f16_bytes_to_f32, f32_to_f16_bytes,
    read_frame, write_frame,
};

/// Timeout for accepting the TCP connection and for the `Hello` exchange.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Timeout for loading a model, which reads weights from disk on the worker.
const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// Timeout for one forward request and its reply.
const IO_TIMEOUT: Duration = Duration::from_secs(300);

/// A `Duration::ZERO` timeout means no timeout, matching the usual socket
/// convention; `connect_timeout` and `set_read_timeout` reject zero outright.
fn open_stream(addr: &str, timeout: Duration) -> io::Result<TcpStream> {
    let mut last_err = None;
    for sock in addr.to_socket_addrs()? {
        let stream = if timeout.is_zero() {
            TcpStream::connect(sock)
        } else {
            TcpStream::connect_timeout(&sock, timeout)
        };
        match stream {
            Ok(stream) => {
                stream.set_nodelay(true)?;
                if !timeout.is_zero() {
                    stream.set_read_timeout(Some(timeout))?;
                    stream.set_write_timeout(Some(timeout))?;
                }
                return Ok(stream);
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("address {addr:?} resolved to no socket addresses"),
        )
    }))
}

fn set_timeouts(stream: &TcpStream, timeout: Duration) -> io::Result<()> {
    if timeout.is_zero() {
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;
    } else {
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
    }
    Ok(())
}

/// Decode an `Error` frame payload. Workers may send the message either as a
/// length-prefixed string (the protocol's string encoding) or as raw UTF-8
/// bytes, so accept both and fall back to a lossy conversion.
fn decode_error(payload: &[u8]) -> io::Error {
    let text = if payload.len() >= 4 {
        let len = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        if len == payload.len() - 4 {
            String::from_utf8_lossy(&payload[4..]).into_owned()
        } else {
            String::from_utf8_lossy(payload).into_owned()
        }
    } else {
        String::from_utf8_lossy(payload).into_owned()
    };
    io::Error::other(format!("remote error: {text}"))
}

use super::protocol::invalid;

/// Read the next frame and require it to carry `expected`, turning an `Error`
/// frame into the corresponding `io::Error`.
fn read_reply(stream: &mut TcpStream, expected: OpCode) -> io::Result<Vec<u8>> {
    let (op, payload) = read_frame(stream)?;
    if op == expected {
        return Ok(payload);
    }
    if op == OpCode::Error {
        return Err(decode_error(&payload));
    }
    Err(invalid(format!("expected {expected:?} frame, got {op:?}")))
}

fn decode_f32_vec(payload: &[u8], what: &str) -> io::Result<Vec<f32>> {
    if !payload.len().is_multiple_of(4) {
        return Err(invalid(format!(
            "{what} payload length {} is not a whole number of f32 values",
            payload.len()
        )));
    }
    let mut out = Vec::with_capacity(payload.len() / 4);
    for chunk in payload.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn decode_ack(payload: &[u8]) -> io::Result<bool> {
    match payload {
        [0] => Ok(false),
        [1] => Ok(true),
        [other] => Err(invalid(format!("invalid Ack byte {other}"))),
        [] => Err(invalid("empty Ack payload")),
        _ => Err(invalid(format!(
            "Ack payload length {} is not 1",
            payload.len()
        ))),
    }
}

/// Perform the `Hello` / `HelloAck` exchange and return the worker's
/// [`NodeInfo`].
fn handshake(stream: &mut TcpStream) -> io::Result<NodeInfo> {
    write_frame(stream, OpCode::Hello, &[])?;
    stream.flush()?;
    let payload = read_reply(stream, OpCode::HelloAck)?;
    NodeInfo::decode(&payload)
}

/// Connect to a worker at `addr` (`host:port`), set `TCP_NODELAY` plus
/// `timeout` on the read and write halves, and return its [`NodeInfo`].
pub fn probe_node(addr: &str, timeout: Duration) -> io::Result<NodeInfo> {
    let mut stream = open_stream(addr, timeout)?;
    handshake(&mut stream)
}

/// A remote model driven through [`crate::generate::Model`].
///
/// The worker owns the weights, KV cache and position counter; the client
/// sends one token per [`Model::forward_token`] call and receives the full
/// vocabulary logits over the wire.
pub struct RemoteModel {
    stream: TcpStream,
    node: NodeInfo,
    vocab_size: usize,
    max_context: usize,
    hidden_size: usize,
    num_layers: usize,
}

impl RemoteModel {
    /// Connect to `addr`, read the node's greeting, request a model load with
    /// `req`, and return a session ready to forward tokens.
    pub fn connect_and_load(addr: &str, req: &LoadModelReq) -> io::Result<Self> {
        let mut stream = open_stream(addr, CONNECT_TIMEOUT)?;
        set_timeouts(&stream, LOAD_TIMEOUT)?;
        let node = handshake(&mut stream)?;
        write_frame(&mut stream, OpCode::LoadModel, &req.encode())?;
        stream.flush()?;
        let payload = read_reply(&mut stream, OpCode::LoadAck)?;
        let ack = LoadAck::decode(&payload)?;
        set_timeouts(&stream, IO_TIMEOUT)?;
        Ok(Self {
            stream,
            node,
            vocab_size: ack.vocab_size as usize,
            max_context: ack.max_context as usize,
            hidden_size: ack.hidden_size as usize,
            num_layers: ack.num_layers as usize,
        })
    }

    /// Capabilities reported by the worker during the handshake.
    pub fn node_info(&self) -> &NodeInfo {
        &self.node
    }

    /// Vocabulary size the worker reported in its [`LoadAck`].
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Context length the worker reported in its [`LoadAck`].
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Hidden width the worker reported in its [`LoadAck`].
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Layer count the worker reported in its [`LoadAck`].
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn forward_remote(&mut self, token: u32) -> io::Result<Vec<f32>> {
        write_frame(&mut self.stream, OpCode::ForwardToken, &token.to_le_bytes())?;
        self.stream.flush()?;
        let payload = read_reply(&mut self.stream, OpCode::ForwardLogits)?;
        decode_f32_vec(&payload, "ForwardLogits")
    }

    fn rewind_remote(&mut self, pos: usize) -> io::Result<bool> {
        // Wire positions are u64; usize fits on every supported target.
        let pos = pos as u64;
        write_frame(&mut self.stream, OpCode::Rewind, &pos.to_le_bytes())?;
        self.stream.flush()?;
        let payload = read_reply(&mut self.stream, OpCode::Ack)?;
        decode_ack(&payload)
    }
}

impl Model for RemoteModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        let token = u32::try_from(id).map_err(|_| format!("token id {id} is negative"))?;
        self.forward_remote(token).map_err(|err| err.to_string())
    }

    fn reset(&mut self) {
        // `Model::reset` has no error channel. A failed write surfaces on the
        // next request, which reads from the same broken stream.
        let _ =
            write_frame(&mut self.stream, OpCode::Reset, &[]).and_then(|()| self.stream.flush());
    }

    fn rewind(&mut self, pos: usize) -> bool {
        // `Model::rewind` reports `false` when the driver cannot restore `pos`,
        // so a transport failure is reported the same way and surfaces on the
        // next call.
        self.rewind_remote(pos).unwrap_or(false)
    }
}

/// Client for a pipeline stage worker that consumes hidden states instead of
/// token ids.
pub struct RemoteStageClient {
    stream: TcpStream,
    node: NodeInfo,
}

impl RemoteStageClient {
    /// Connect to `addr` and perform the greeting so the worker's [`NodeInfo`]
    /// is known before hidden states are sent.
    pub fn connect(addr: &str) -> io::Result<Self> {
        let mut stream = open_stream(addr, CONNECT_TIMEOUT)?;
        let node = handshake(&mut stream)?;
        set_timeouts(&stream, IO_TIMEOUT)?;
        Ok(Self { stream, node })
    }

    /// Capabilities reported by the worker during the handshake.
    pub fn node_info(&self) -> &NodeInfo {
        &self.node
    }

    /// Send pre-encoded IEEE 754 binary16 hidden bytes at `pos` and return the
    /// raw binary16 reply bytes without redundant host-side conversions.
    pub fn forward_hidden_f16(&mut self, pos: u32, hidden_f16: &[u8]) -> io::Result<Vec<u8>> {
        let req = ForwardHiddenReq {
            pos,
            hidden_f16: hidden_f16.to_vec(),
        };
        write_frame(&mut self.stream, OpCode::ForwardHidden, &req.encode())?;
        self.stream.flush()?;
        read_reply(&mut self.stream, OpCode::HiddenReply)
    }

    /// Send the f32 hidden state at `pos` to the stage and return the reply
    /// hidden state. Values cross the wire as IEEE 754 binary16.
    pub fn forward_hidden(&mut self, pos: usize, hidden: &[f32]) -> io::Result<Vec<f32>> {
        let pos = u32::try_from(pos).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("position {pos} exceeds u32"),
            )
        })?;
        let mut hidden_f16 = Vec::new();
        f32_to_f16_bytes(hidden, &mut hidden_f16);
        let payload = self.forward_hidden_f16(pos, &hidden_f16)?;
        let mut out = Vec::new();
        f16_bytes_to_f32(&payload, &mut out)?;
        Ok(out)
    }
}
