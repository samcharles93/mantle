//! Explicit little-endian binary wire protocol for Mantle remote inference and
//! on-demand MCF tensor sharing.
//!
//! Every message is length-framed as
//! `[4B magic][2B version LE][1B opcode][1B flags][4B payload_len LE][payload]`.
//! Fields are written and read byte-by-byte; no struct layout is ever assumed
//! to match the wire format.

use std::io::{self, Read, Write};

/// Frame magic: "MNTL".
pub const MAGIC: [u8; 4] = *b"MNTL";
/// Wire protocol version.
pub const PROTOCOL_VERSION: u16 = 1;
/// Upper bound on a single frame payload (64 MiB).
pub const MAX_FRAME_BYTES: usize = 64 << 20;

const HEADER_BYTES: usize = 12;
const MAX_STRING_BYTES: usize = 1 << 16;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpCode {
    Hello = 1,
    HelloAck = 2,
    LoadModel = 3,
    LoadAck = 4,
    ForwardToken = 5,
    ForwardLogits = 6,
    ForwardHidden = 7,
    HiddenReply = 8,
    StatTensor = 9,
    StatTensorAck = 10,
    GetTensorRange = 11,
    TensorData = 12,
    Reset = 13,
    Rewind = 14,
    Ack = 15,
    Error = 255,
}

impl OpCode {
    pub fn from_u8(v: u8) -> io::Result<Self> {
        Ok(match v {
            1 => OpCode::Hello,
            2 => OpCode::HelloAck,
            3 => OpCode::LoadModel,
            4 => OpCode::LoadAck,
            5 => OpCode::ForwardToken,
            6 => OpCode::ForwardLogits,
            7 => OpCode::ForwardHidden,
            8 => OpCode::HiddenReply,
            9 => OpCode::StatTensor,
            10 => OpCode::StatTensorAck,
            11 => OpCode::GetTensorRange,
            12 => OpCode::TensorData,
            13 => OpCode::Reset,
            14 => OpCode::Rewind,
            15 => OpCode::Ack,
            255 => OpCode::Error,
            other => {
                return Err(invalid(format!("unknown opcode {other}")));
            }
        })
    }
}

pub(super) fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn unexpected_eof(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, format!("truncated {what}"))
}

/// Write one frame containing `op` and `payload`.
///
/// Reserved flags are always written as zero.
pub fn write_frame(w: &mut impl Write, op: OpCode, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "payload {} exceeds MAX_FRAME_BYTES {}",
                payload.len(),
                MAX_FRAME_BYTES
            ),
        ));
    }
    let mut header = [0u8; HEADER_BYTES];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..6].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    header[6] = op as u8;
    header[7] = 0;
    header[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    w.write_all(&header)?;
    w.write_all(payload)?;
    Ok(())
}

/// Read and validate one frame.
///
/// Rejects bad magic, unsupported version, unknown opcode, non-zero reserved
/// flags, oversized payloads, and truncated streams.
pub fn read_frame(r: &mut impl Read) -> io::Result<(OpCode, Vec<u8>)> {
    let mut header = [0u8; HEADER_BYTES];
    r.read_exact(&mut header).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            unexpected_eof("frame header")
        } else {
            e
        }
    })?;
    if header[0..4] != MAGIC {
        return Err(invalid("bad frame magic"));
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != PROTOCOL_VERSION {
        return Err(invalid(format!(
            "unsupported protocol version {version}, expected {PROTOCOL_VERSION}"
        )));
    }
    let op = OpCode::from_u8(header[6])?;
    if header[7] != 0 {
        return Err(invalid(format!(
            "unsupported frame flags {:#04x}",
            header[7]
        )));
    }
    let payload_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    if payload_len > MAX_FRAME_BYTES {
        return Err(invalid(format!(
            "payload length {payload_len} exceeds MAX_FRAME_BYTES {MAX_FRAME_BYTES}"
        )));
    }
    let mut payload = vec![0u8; payload_len];
    r.read_exact(&mut payload).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            unexpected_eof("frame payload")
        } else {
            e
        }
    })?;
    Ok((op, payload))
}

// -- encoding helpers -------------------------------------------------------

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    push_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_bytes(buf, s.as_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> io::Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(unexpected_eof(what));
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u8(&mut self, what: &str) -> io::Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    fn u32(&mut self, what: &str) -> io::Result<u32> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self, what: &str) -> io::Result<u64> {
        let b = self.take(8, what)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn bool(&mut self, what: &str) -> io::Result<bool> {
        match self.u8(what)? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(invalid(format!("invalid bool value {other} in {what}"))),
        }
    }

    fn bytes(&mut self, what: &str) -> io::Result<Vec<u8>> {
        let len = self.u32(what)? as usize;
        self.take(len, what).map(|b| b.to_vec())
    }

    fn string(&mut self, what: &str) -> io::Result<String> {
        let len = self.u32(what)? as usize;
        if len > MAX_STRING_BYTES {
            return Err(invalid(format!(
                "{what} length {len} exceeds MAX_STRING_BYTES {MAX_STRING_BYTES}"
            )));
        }
        let bytes = self.take(len, what)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid(format!("{what} is not valid UTF-8")))
    }

    fn finish(&self, what: &str) -> io::Result<()> {
        if self.remaining() != 0 {
            return Err(invalid(format!(
                "{what} has {} trailing bytes",
                self.remaining()
            )));
        }
        Ok(())
    }
}

// -- messages ---------------------------------------------------------------

/// Node capabilities returned in a `Hello` exchange.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeInfo {
    pub hostname: String,
    pub gpu_name: String,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub ram_free_bytes: u64,
    pub has_cuda: bool,
}

impl NodeInfo {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        push_str(&mut buf, &self.hostname);
        push_str(&mut buf, &self.gpu_name);
        push_u64(&mut buf, self.vram_total_bytes);
        push_u64(&mut buf, self.vram_free_bytes);
        push_u64(&mut buf, self.ram_free_bytes);
        buf.push(if self.has_cuda { 1 } else { 0 });
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(buf);
        let hostname = r.string("NodeInfo.hostname")?;
        let gpu_name = r.string("NodeInfo.gpu_name")?;
        let vram_total_bytes = r.u64("NodeInfo.vram_total_bytes")?;
        let vram_free_bytes = r.u64("NodeInfo.vram_free_bytes")?;
        let ram_free_bytes = r.u64("NodeInfo.ram_free_bytes")?;
        let has_cuda = r.bool("NodeInfo.has_cuda")?;
        r.finish("NodeInfo")?;
        Ok(Self {
            hostname,
            gpu_name,
            vram_total_bytes,
            vram_free_bytes,
            ram_free_bytes,
            has_cuda,
        })
    }
}

/// Request a model load (or a layer shard of one) on a worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadModelReq {
    pub model_id: String,
    pub max_context: u32,
    pub cache_type: String,
    pub layer_start: u32,
    pub layer_end: u32,
}

impl LoadModelReq {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        push_str(&mut buf, &self.model_id);
        push_u32(&mut buf, self.max_context);
        push_str(&mut buf, &self.cache_type);
        push_u32(&mut buf, self.layer_start);
        push_u32(&mut buf, self.layer_end);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(buf);
        let model_id = r.string("LoadModelReq.model_id")?;
        let max_context = r.u32("LoadModelReq.max_context")?;
        let cache_type = r.string("LoadModelReq.cache_type")?;
        let layer_start = r.u32("LoadModelReq.layer_start")?;
        let layer_end = r.u32("LoadModelReq.layer_end")?;
        r.finish("LoadModelReq")?;
        Ok(Self {
            model_id,
            max_context,
            cache_type,
            layer_start,
            layer_end,
        })
    }
}

/// Model geometry acknowledged after a successful load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadAck {
    pub vocab_size: u32,
    pub max_context: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
}

impl LoadAck {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        push_u32(&mut buf, self.vocab_size);
        push_u32(&mut buf, self.max_context);
        push_u32(&mut buf, self.hidden_size);
        push_u32(&mut buf, self.num_layers);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(buf);
        let vocab_size = r.u32("LoadAck.vocab_size")?;
        let max_context = r.u32("LoadAck.max_context")?;
        let hidden_size = r.u32("LoadAck.hidden_size")?;
        let num_layers = r.u32("LoadAck.num_layers")?;
        r.finish("LoadAck")?;
        Ok(Self {
            vocab_size,
            max_context,
            hidden_size,
            num_layers,
        })
    }
}

/// Request a byte range of a named tensor from a worker's mapped MCF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorRangeReq {
    pub model_id: String,
    pub tensor_name: String,
    pub offset: u64,
    pub len: u64,
}

impl TensorRangeReq {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        push_str(&mut buf, &self.model_id);
        push_str(&mut buf, &self.tensor_name);
        push_u64(&mut buf, self.offset);
        push_u64(&mut buf, self.len);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(buf);
        let model_id = r.string("TensorRangeReq.model_id")?;
        let tensor_name = r.string("TensorRangeReq.tensor_name")?;
        let offset = r.u64("TensorRangeReq.offset")?;
        let len = r.u64("TensorRangeReq.len")?;
        r.finish("TensorRangeReq")?;
        Ok(Self {
            model_id,
            tensor_name,
            offset,
            len,
        })
    }
}

/// Forward a hidden state (F16 little-endian pairs) at `pos`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardHiddenReq {
    pub pos: u32,
    pub hidden_f16: Vec<u8>,
}

impl ForwardHiddenReq {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        push_u32(&mut buf, self.pos);
        push_bytes(&mut buf, &self.hidden_f16);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(buf);
        let pos = r.u32("ForwardHiddenReq.pos")?;
        let hidden_f16 = r.bytes("ForwardHiddenReq.hidden_f16")?;
        if hidden_f16.len() % 2 != 0 {
            return Err(invalid(format!(
                "ForwardHiddenReq.hidden_f16 length {} is not a whole number of F16 values",
                hidden_f16.len()
            )));
        }
        r.finish("ForwardHiddenReq")?;
        Ok(Self { pos, hidden_f16 })
    }
}

// -- IEEE 754 half precision -------------------------------------------------

/// Convert an f32 to IEEE 754 binary16 bits with round-to-nearest-even.
///
/// Handles signed zero, subnormals, normals, infinities and NaNs (NaN payloads
/// are folded to a quiet NaN).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf stays Inf; any NaN becomes a quiet NaN.
        let nan = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan;
    }

    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            // Halfway or below the smallest subnormal rounds to zero.
            return sign;
        }
        // Re-bias with the implicit bit so shifting loses only rounding bits.
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut out = m >> shift;
        if rem > half || (rem == half && (out & 1) != 0) {
            out += 1;
        }
        // `out == 0x400` encodes as the smallest normal, which is the correct
        // bit pattern for sign | 0x0400.
        return sign | out as u16;
    }

    let mut e = e as u32;
    let rem = mant & 0x1fff;
    let half = 0x1000u32;
    let mut m = mant >> 13;
    if rem > half || (rem == half && (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
            if e >= 0x1f {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// Convert IEEE 754 binary16 bits to f32.
///
/// Subnormals are normalised, infinities preserved, and NaN payloads widened
/// with the quiet bit set.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Normalise the subnormal: value = mant * 2^-24.
            let mut m = mant;
            let mut shift = 0u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                shift += 1;
            }
            let exp32 = 113 - shift;
            (sign << 31) | (exp32 << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            (sign << 31) | (0xff << 23)
        } else {
            (sign << 31) | (0xff << 23) | (mant << 13) | 0x0040_0000
        }
    } else {
        let exp32 = exp + (127 - 15);
        (sign << 31) | (exp32 << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Convert f32 samples to packed little-endian F16 bytes appended to `dst`.
pub fn f32_to_f16_bytes(src: &[f32], dst: &mut Vec<u8>) {
    dst.reserve(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

/// Decode packed little-endian F16 bytes into f32 values appended to `dst`.
///
/// Fails if `src` is not a whole number of F16 values.
pub fn f16_bytes_to_f32(src: &[u8], dst: &mut Vec<f32>) -> io::Result<()> {
    if !src.len().is_multiple_of(2) {
        return Err(invalid(format!(
            "F16 byte length {} is not a whole number of values",
            src.len()
        )));
    }
    dst.reserve(src.len() / 2);
    for pair in src.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*pair);
        dst.push(f16_bits_to_f32(bits));
    }
    Ok(())
}
