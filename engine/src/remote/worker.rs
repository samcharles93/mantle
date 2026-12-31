//! TCP worker server for remote inference and on-demand MCF tensor sharing.
//!
//! The server owns a pluggable [`WorkerBackend`] (CPU runner, CUDA device
//! model, or a pipeline stage) plus a [`TensorShareRegistry`]. A backend lives
//! in the app crate, so the server never depends on model or device crates and
//! cannot form a circular dependency with them.
//!
//! Each connection is served sequentially: frames are read in order, backend
//! failures are reported as `OpCode::Error` with a UTF-8 message, and a clean
//! peer close (`UnexpectedEof`) ends the connection without an error.

use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};

use super::protocol::{
    ForwardHiddenReq, LoadAck, LoadModelReq, NodeInfo, OpCode, f16_bytes_to_f32, f32_to_f16_bytes,
    read_frame, write_frame,
};
use super::tensor_share::{TensorShareRegistry, handle_get_tensor_range, handle_stat_tensor};

/// Execution backend plugged into a [`WorkerServer`].
///
/// Positions are tracked by the backend so the wire protocol stays stateless:
/// the worker only relays requests and replies.
pub trait WorkerBackend {
    fn node_info(&self) -> NodeInfo;
    fn load_model(&mut self, req: &LoadModelReq) -> Result<LoadAck, String>;
    fn forward_token(&mut self, token_id: i32) -> Result<Vec<f32>, String>;
    fn forward_hidden(&mut self, pos: usize, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let _ = (pos, hidden);
        Err("pipeline hidden stage not loaded".to_string())
    }
    fn reset(&mut self) -> Result<(), String>;
    fn rewind(&mut self, pos: usize) -> Result<bool, String>;
}

/// Remote inference and tensor-sharing server bound to one backend.
pub struct WorkerServer<B: WorkerBackend> {
    backend: B,
    tensors: TensorShareRegistry,
}

impl<B: WorkerBackend> WorkerServer<B> {
    pub fn new(backend: B, tensors: TensorShareRegistry) -> Self {
        Self { backend, tensors }
    }

    /// Serve one accepted connection until the peer closes or the stream fails.
    pub fn serve_connection(&mut self, stream: &mut TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        loop {
            let (op, payload) = match read_frame(stream) {
                Ok(frame) => frame,
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(err) => return Err(err),
            };
            self.dispatch(stream, op, &payload)?;
        }
    }

    /// Bind `bind_addr` and serve connections forever.
    pub fn listen_and_serve(&mut self, bind_addr: &str) -> io::Result<()> {
        let listener = TcpListener::bind(bind_addr)?;
        loop {
            let (mut stream, _peer) = listener.accept()?;
            self.serve_connection(&mut stream)?;
        }
    }

    fn dispatch(&mut self, stream: &mut TcpStream, op: OpCode, payload: &[u8]) -> io::Result<()> {
        match op {
            OpCode::Hello => {
                let info = self.backend.node_info();
                write_frame(stream, OpCode::HelloAck, &info.encode())?;
            }
            OpCode::LoadModel => match LoadModelReq::decode(payload) {
                Ok(req) => match self.backend.load_model(&req) {
                    Ok(ack) => write_frame(stream, OpCode::LoadAck, &ack.encode())?,
                    Err(msg) => send_error(stream, &msg)?,
                },
                Err(err) => send_error(stream, &err.to_string())?,
            },
            OpCode::ForwardToken => {
                let token_id = match decode_token(payload) {
                    Ok(id) => id,
                    Err(msg) => return send_error(stream, &msg),
                };
                match self.backend.forward_token(token_id) {
                    Ok(logits) => {
                        write_frame(stream, OpCode::ForwardLogits, &encode_f32_vec(&logits))?;
                    }
                    Err(msg) => send_error(stream, &msg)?,
                }
            }
            OpCode::ForwardHidden => match ForwardHiddenReq::decode(payload) {
                Ok(req) => {
                    let mut hidden = Vec::new();
                    match f16_bytes_to_f32(&req.hidden_f16, &mut hidden) {
                        Ok(()) => match self.backend.forward_hidden(req.pos as usize, &hidden) {
                            Ok(out) => {
                                let mut body = Vec::new();
                                f32_to_f16_bytes(&out, &mut body);
                                write_frame(stream, OpCode::HiddenReply, &body)?;
                            }
                            Err(msg) => send_error(stream, &msg)?,
                        },
                        Err(err) => send_error(stream, &err.to_string())?,
                    }
                }
                Err(err) => send_error(stream, &err.to_string())?,
            },
            OpCode::Reset => {
                if let Err(msg) = self.backend.reset() {
                    send_error(stream, &msg)?;
                }
                // The client's reset has no error channel and reads no reply.
            }
            OpCode::Rewind => {
                if payload.len() != 8 {
                    return send_error(
                        stream,
                        &format!("Rewind payload length {} is not 8", payload.len()),
                    );
                }
                let payload_bytes = [
                    payload[0], payload[1], payload[2], payload[3], payload[4], payload[5],
                    payload[6], payload[7],
                ];
                let pos = u64::from_le_bytes(payload_bytes) as usize;
                match self.backend.rewind(pos) {
                    Ok(ok) => write_frame(stream, OpCode::Ack, &[u8::from(ok)])?,
                    Err(msg) => send_error(stream, &msg)?,
                }
            }
            OpCode::StatTensor => {
                let (reply_op, body) = handle_stat_tensor(&self.tensors, payload)?;
                write_frame(stream, reply_op, &body)?;
            }
            OpCode::GetTensorRange => {
                let (reply_op, body) = handle_get_tensor_range(&self.tensors, payload)?;
                write_frame(stream, reply_op, &body)?;
            }
            other => {
                send_error(stream, &format!("unsupported request opcode {other:?}"))?;
            }
        }
        stream.flush()
    }
}

fn send_error(stream: &mut TcpStream, msg: &str) -> io::Result<()> {
    write_frame(stream, OpCode::Error, msg.as_bytes())
}

fn decode_token(payload: &[u8]) -> Result<i32, String> {
    if payload.len() != 4 {
        return Err(format!(
            "ForwardToken payload length {} is not 4",
            payload.len()
        ));
    }
    let raw = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    i32::try_from(raw).map_err(|_| format!("token id {raw} exceeds i32"))
}

fn encode_f32_vec(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
