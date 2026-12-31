//! On-demand remote tensor-range server, client, and bounded LRU chunk cache.
//!
//! A sharing node registers named byte ranges inside local files (raw MCF
//! containers or any external tensor offset map). Clients request metadata with
//! `StatTensor` and stream arbitrary ranges with `GetTensorRange`, bounded to
//! `MAX_TENSOR_CHUNK_BYTES` per frame. Repeated reads of a chunk are served
//! from a bounded LRU byte cache keyed by (model_id, name, offset, len).
//!
//! Wire payloads reuse `TensorRangeReq` for both stat (offset and len zero)
//! and range requests. Stat replies (`OpCode::StatTensorAck`) carry a single
//! status byte (`0` absent, `1` present) followed by the u64 little-endian
//! byte length; range replies (`OpCode::TensorData`) carry the raw tensor
//! bytes. Failures return `OpCode::Error` with a UTF-8 message.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::net::TcpStream;
use std::path::PathBuf;

use super::protocol::{OpCode, TensorRangeReq, read_frame, write_frame};

/// Hard cap on bytes served or requested in a single tensor-range frame.
pub const MAX_TENSOR_CHUNK_BYTES: u64 = 16 << 20;

/// Metadata describing a tensor's byte range within a backing file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub file_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: u64,
}

/// Map of (model_id, tensor_name) to backing file byte ranges.
#[derive(Debug, Default)]
pub struct TensorShareRegistry {
    entries: BTreeMap<(String, String), TensorEntry>,
}

impl TensorShareRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        model_id: impl Into<String>,
        name: impl Into<String>,
        entry: TensorEntry,
    ) {
        self.entries.insert((model_id.into(), name.into()), entry);
    }

    pub fn stat(&self, model_id: &str, name: &str) -> Option<u64> {
        self.entries
            .get(&(model_id.to_string(), name.to_string()))
            .map(|entry| entry.byte_len)
    }

    /// Read `len` bytes starting at `offset` within the named tensor.
    ///
    /// Bounds and overflow checks are performed before touching the file. The
    /// requested range must lie fully inside the tensor and must not exceed
    /// `MAX_TENSOR_CHUNK_BYTES`.
    pub fn read_range(
        &self,
        model_id: &str,
        name: &str,
        offset: u64,
        len: u64,
    ) -> io::Result<Vec<u8>> {
        let entry = self
            .entries
            .get(&(model_id.to_string(), name.to_string()))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("unknown tensor {model_id}/{name}"),
                )
            })?;

        if len > MAX_TENSOR_CHUNK_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tensor range length {len} exceeds chunk cap {MAX_TENSOR_CHUNK_BYTES}"),
            ));
        }

        let end = offset.checked_add(len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "tensor range offset overflow")
        })?;
        if end > entry.byte_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "tensor range {offset}..{end} exceeds tensor length {}",
                    entry.byte_len
                ),
            ));
        }

        let abs = entry.file_offset.checked_add(offset).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "tensor file offset overflow")
        })?;

        let len_usize = usize::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "tensor range length too large")
        })?;
        let mut buf = vec![0u8; len_usize];
        if len_usize == 0 {
            return Ok(buf);
        }

        let mut file = File::open(&entry.file_path)?;
        file.seek(SeekFrom::Start(abs))?;
        file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

fn decode_request(payload: &[u8]) -> io::Result<TensorRangeReq> {
    TensorRangeReq::decode(payload)
}

fn encode_request(req: &TensorRangeReq) -> Vec<u8> {
    req.encode()
}

/// Handle a `StatTensor` request payload, returning the reply opcode and body.
pub fn handle_stat_tensor(
    reg: &TensorShareRegistry,
    payload: &[u8],
) -> io::Result<(OpCode, Vec<u8>)> {
    let req = match decode_request(payload) {
        Ok(req) => req,
        Err(err) => return Ok(error_reply(err)),
    };
    let mut body = Vec::with_capacity(9);
    match reg.stat(&req.model_id, &req.tensor_name) {
        Some(len) => {
            body.push(1);
            body.extend_from_slice(&len.to_le_bytes());
        }
        None => body.push(0),
    }
    Ok((OpCode::StatTensorAck, body))
}

/// Handle a `GetTensorRange` request payload, returning the reply opcode and
/// raw tensor bytes on success or an error reply when the range is rejected.
pub fn handle_get_tensor_range(
    reg: &TensorShareRegistry,
    payload: &[u8],
) -> io::Result<(OpCode, Vec<u8>)> {
    let req = match decode_request(payload) {
        Ok(req) => req,
        Err(err) => return Ok(error_reply(err)),
    };
    match reg.read_range(&req.model_id, &req.tensor_name, req.offset, req.len) {
        Ok(bytes) => Ok((OpCode::TensorData, bytes)),
        Err(err) => Ok(error_reply(err)),
    }
}

fn error_reply(err: io::Error) -> (OpCode, Vec<u8>) {
    (OpCode::Error, err.to_string().into_bytes())
}

/// Bounded LRU byte cache keyed by (model_id, tensor_name, offset, len).
#[derive(Debug)]
pub struct TensorChunkCache {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: BTreeMap<(String, String, u64, u64), CacheSlot>,
    hits: u64,
    misses: u64,
}

#[derive(Debug)]
struct CacheSlot {
    data: Vec<u8>,
    last_used: u64,
    seq: u64,
}

impl TensorChunkCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            clock: 0,
            entries: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn get(&mut self, key: &(String, String, u64, u64)) -> Option<&[u8]> {
        if !self.entries.contains_key(key) {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        let slot = self.entries.get_mut(key).expect("key checked above");
        slot.last_used = clock;
        self.hits = self.hits.saturating_add(1);
        Some(&slot.data)
    }

    pub fn insert(&mut self, key: (String, String, u64, u64), data: Vec<u8>) {
        let data_len = data.len();
        if data_len > self.max_bytes {
            // Oversized chunks are served once and never cached.
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.data.len());
        }
        while self.used_bytes + data_len > self.max_bytes {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(k, slot)| (slot.last_used, slot.seq, *k))
                .map(|(k, _)| k.clone());
            match victim {
                Some(victim) => {
                    if let Some(old) = self.entries.remove(&victim) {
                        self.used_bytes = self.used_bytes.saturating_sub(old.data.len());
                    }
                }
                None => break,
            }
        }
        // `seq` breaks ties when two entries were created at the same tick.
        let seq = self.entries.len() as u64;
        self.entries.insert(
            key,
            CacheSlot {
                data,
                last_used: clock,
                seq,
            },
        );
        self.used_bytes += data_len;
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn len_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

/// Blocking TCP client for a remote tensor-sharing server.
#[derive(Debug)]
pub struct RemoteTensorClient {
    stream: TcpStream,
    cache: TensorChunkCache,
}

impl RemoteTensorClient {
    pub fn connect(addr: &str, cache_bytes: usize) -> io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        Self::from_stream(stream, cache_bytes)
    }

    pub fn from_stream(stream: TcpStream, cache_bytes: usize) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            cache: TensorChunkCache::new(cache_bytes),
        })
    }

    /// Query the advertised byte length of a tensor, or `None` when absent.
    pub fn stat_tensor(&mut self, model_id: &str, name: &str) -> io::Result<Option<u64>> {
        let req = TensorRangeReq {
            model_id: model_id.to_string(),
            tensor_name: name.to_string(),
            offset: 0,
            len: 0,
        };
        let payload = encode_request(&req);
        write_frame(&mut self.stream, OpCode::StatTensor, &payload)?;
        let (op, body) = read_frame(&mut self.stream)?;
        match op {
            OpCode::StatTensorAck => {
                if body.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated stat reply",
                    ));
                }
                match body[0] {
                    0 if body.len() == 1 => Ok(None),
                    1 if body.len() == 9 => {
                        let mut raw = [0u8; 8];
                        raw.copy_from_slice(&body[1..9]);
                        Ok(Some(u64::from_le_bytes(raw)))
                    }
                    _ => Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "malformed stat reply",
                    )),
                }
            }
            OpCode::Error => Err(io::Error::other(
                String::from_utf8_lossy(&body).into_owned(),
            )),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected opcode {other:?} for stat"),
            )),
        }
    }

    /// Fetch `len` bytes at `offset` within a tensor, splitting requests into
    /// frames no larger than `MAX_TENSOR_CHUNK_BYTES` and serving cached
    /// chunks without touching the network.
    pub fn fetch_range(
        &mut self,
        model_id: &str,
        name: &str,
        offset: u64,
        len: u64,
    ) -> io::Result<Vec<u8>> {
        let total = usize::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "requested range too large")
        })?;
        let mut out = Vec::new();
        if total > 0 {
            out.reserve(total.min(MAX_TENSOR_CHUNK_BYTES as usize));
        }
        let mut pos = offset;
        let mut remaining = len;
        while remaining > 0 {
            let chunk = remaining.min(MAX_TENSOR_CHUNK_BYTES);
            let key = (model_id.to_string(), name.to_string(), pos, chunk);
            if let Some(data) = self.cache.get(&key) {
                out.extend_from_slice(data);
            } else {
                let req = TensorRangeReq {
                    model_id: model_id.to_string(),
                    tensor_name: name.to_string(),
                    offset: pos,
                    len: chunk,
                };
                let payload = encode_request(&req);
                write_frame(&mut self.stream, OpCode::GetTensorRange, &payload)?;
                let (op, body) = read_frame(&mut self.stream)?;
                match op {
                    OpCode::TensorData => {
                        if body.len() as u64 != chunk {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "tensor range reply was {} bytes, expected {chunk}",
                                    body.len()
                                ),
                            ));
                        }
                        self.cache.insert(key, body.clone());
                        out.extend_from_slice(&body);
                    }
                    OpCode::Error => {
                        return Err(io::Error::other(
                            String::from_utf8_lossy(&body).into_owned(),
                        ));
                    }
                    other => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("unexpected opcode {other:?} for range"),
                        ));
                    }
                }
            }
            pos = pos.checked_add(chunk).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "range offset overflow")
            })?;
            remaining -= chunk;
        }
        Ok(out)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        self.cache.stats()
    }

    pub fn cache_len_bytes(&self) -> usize {
        self.cache.len_bytes()
    }
}
