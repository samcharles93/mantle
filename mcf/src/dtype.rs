//! Tensor element dtypes.

use std::fmt;

/// Tensor element encoding (`TensorDType` in the Go reference).
///
/// The primitive values are the Go `iota` sequence starting at
/// `DTypeUnknown = 0`. Quantization dtypes keep their registry values and fit
/// in a `u8`, matching `QuantRecord.Method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DType(pub u16);

impl DType {
    pub const UNKNOWN: Self = Self(0x0000);
    pub const F32: Self = Self(0x0001);
    pub const F16: Self = Self(0x0002);
    pub const BF16: Self = Self(0x0003);
    pub const F64: Self = Self(0x0004);
    pub const I8: Self = Self(0x0005);
    pub const U8: Self = Self(0x0006);
    pub const I16: Self = Self(0x0007);
    pub const U16: Self = Self(0x0008);
    pub const I32: Self = Self(0x0009);
    pub const U32: Self = Self(0x000A);
    pub const I64: Self = Self(0x000B);
    pub const U64: Self = Self(0x000C);

    pub const INT8: Self = Self(0x0010);
    pub const INT4: Self = Self(0x0011);

    pub const Q8: Self = Self(0x0020);
    pub const Q4: Self = Self(0x0021);

    pub const K6: Self = Self(0x0030);
    pub const K4: Self = Self(0x0031);
    pub const K3: Self = Self(0x0032);
    pub const K2: Self = Self(0x0033);

    pub const UQ2: Self = Self(0x0040);
    pub const UQ3: Self = Self(0x0041);
    pub const UQ4: Self = Self(0x0042);
    pub const UQ5: Self = Self(0x0043);
    pub const UQ6: Self = Self(0x0044);
    pub const UQ7: Self = Self(0x0045);
    pub const UQ8: Self = Self(0x0046);

    /// Native NVFP4 expert payload (v1.3); compound regions.
    pub const NVFP4: Self = Self(0x0080);
    /// Native MXFP8 expert payload (v1.3); compound regions.
    pub const MXFP8: Self = Self(0x0081);

    pub fn is_uq(self) -> bool {
        crate::uq::is_uq_dtype(self)
    }

    pub fn is_gq(self) -> bool {
        crate::gq::is_gq_dtype(self)
    }

    /// Fixed element width in bytes for unquantized dtypes, or `None` for
    /// block-encoded / quantized payloads.
    pub fn element_size(self) -> Option<usize> {
        match self {
            Self::F64 | Self::I64 | Self::U64 => Some(8),
            Self::F32 | Self::I32 | Self::U32 => Some(4),
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => Some(2),
            Self::I8 | Self::U8 => Some(1),
            _ => None,
        }
    }

    /// Whether a quantized payload of this dtype uses 64-byte internal
    /// sub-region alignment.
    pub fn requires_aligned64(self) -> bool {
        matches!(
            self,
            Self::Q8
                | Self::Q4
                | Self::K6
                | Self::K4
                | Self::K3
                | Self::K2
                | Self::UQ2
                | Self::UQ3
                | Self::UQ4
                | Self::UQ5
                | Self::UQ6
                | Self::UQ7
                | Self::UQ8
                | Self::NVFP4
                | Self::MXFP8
        ) || self.is_gq()
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some((bits, group)) = crate::gq::gq_params(*self) {
            return write!(f, "gq{bits}-{group}");
        }
        match *self {
            Self::UNKNOWN => f.write_str("unknown"),
            Self::F32 => f.write_str("f32"),
            Self::F16 => f.write_str("f16"),
            Self::BF16 => f.write_str("bf16"),
            Self::F64 => f.write_str("f64"),
            Self::I8 => f.write_str("i8"),
            Self::U8 => f.write_str("u8"),
            Self::I16 => f.write_str("i16"),
            Self::U16 => f.write_str("u16"),
            Self::I32 => f.write_str("i32"),
            Self::U32 => f.write_str("u32"),
            Self::I64 => f.write_str("i64"),
            Self::U64 => f.write_str("u64"),
            Self::INT8 => f.write_str("int8"),
            Self::INT4 => f.write_str("int4"),
            Self::Q8 => f.write_str("q8"),
            Self::Q4 => f.write_str("q4"),
            Self::K6 => f.write_str("k6"),
            Self::K4 => f.write_str("k4"),
            Self::K3 => f.write_str("k3"),
            Self::K2 => f.write_str("k2"),
            Self::UQ2 => f.write_str("uq2"),
            Self::UQ3 => f.write_str("uq3"),
            Self::UQ4 => f.write_str("uq4"),
            Self::UQ5 => f.write_str("uq5"),
            Self::UQ6 => f.write_str("uq6"),
            Self::UQ7 => f.write_str("uq7"),
            Self::UQ8 => f.write_str("uq8"),
            Self::NVFP4 => f.write_str("nvfp4"),
            Self::MXFP8 => f.write_str("mxfp8"),
            other => write!(f, "dtype(0x{:04X})", other.0),
        }
    }
}
