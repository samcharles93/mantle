//! Operation and branch identifiers, mirroring `internal/graph/op.go` and
//! `internal/graph/node.go`.

use std::fmt;

/// Operation type. Discriminants match the Go constants exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum OpType {
    None = 0,
    AttentionBlock = 1,
    FfnBlock = 2,
    MoeBlock = 3,
    MambaBlock = 4,
    DeltaNetBlock = 5,
    Embed = 6,
    Output = 7,
    Add = 8,
    FusedFfn = 9,
    FusedAttention = 10,
    FusedNormResidual = 11,
    FusedMoe = 12,
}

impl OpType {
    pub const ALL: [Self; 13] = [
        Self::None,
        Self::AttentionBlock,
        Self::FfnBlock,
        Self::MoeBlock,
        Self::MambaBlock,
        Self::DeltaNetBlock,
        Self::Embed,
        Self::Output,
        Self::Add,
        Self::FusedFfn,
        Self::FusedAttention,
        Self::FusedNormResidual,
        Self::FusedMoe,
    ];

    /// The Go `String()` value.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "OpNone",
            Self::AttentionBlock => "OpAttentionBlock",
            Self::FfnBlock => "OpFFNBlock",
            Self::MoeBlock => "OpMoEBlock",
            Self::MambaBlock => "OpMambaBlock",
            Self::DeltaNetBlock => "OpDeltaNetBlock",
            Self::Embed => "OpEmbed",
            Self::Output => "OpOutput",
            Self::Add => "OpAdd",
            Self::FusedFfn => "OpFusedFFN",
            Self::FusedAttention => "OpFusedAttention",
            Self::FusedNormResidual => "OpFusedNormResidual",
            Self::FusedMoe => "OpFusedMoE",
        }
    }

    /// Reverses [`OpType::name`]; `None` for unknown names.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    /// Reverses the Go numeric value; `None` outside the defined range.
    pub fn from_i32(value: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|op| *op as i32 == value)
    }
}

impl fmt::Display for OpType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// High-level dispatch branch, mirroring `NodeBranch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum NodeBranch {
    Attention = 0,
    Ffn = 1,
    Mamba = 2,
    DeltaNet = 3,
    Embed = 4,
    Output = 5,
}

impl NodeBranch {
    pub const ALL: [Self; 6] = [
        Self::Attention,
        Self::Ffn,
        Self::Mamba,
        Self::DeltaNet,
        Self::Embed,
        Self::Output,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Attention => "Attention",
            Self::Ffn => "FFN",
            Self::Mamba => "Mamba",
            Self::DeltaNet => "DeltaNet",
            Self::Embed => "Embed",
            Self::Output => "Output",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|branch| branch.name() == name)
    }
}

impl fmt::Display for NodeBranch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Tensor element types named by the graph layer (not MCF dtypes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q8 = 3,
    K4 = 4,
}

impl DType {
    pub const ALL: [Self; 5] = [Self::F32, Self::F16, Self::BF16, Self::Q8, Self::K4];

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q8 => "Q8",
            Self::K4 => "K4",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Role of a tensor in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum TensorRole {
    Input = 0,
    Weight = 1,
    KvState = 2,
    Activation = 3,
    Output = 4,
}

impl TensorRole {
    pub const ALL: [Self; 5] = [
        Self::Input,
        Self::Weight,
        Self::KvState,
        Self::Activation,
        Self::Output,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::Weight => "Weight",
            Self::KvState => "KVState",
            Self::Activation => "Activation",
            Self::Output => "Output",
        }
    }
}

impl fmt::Display for TensorRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_type_string_matches_go() {
        let cases = [
            (OpType::None, "OpNone"),
            (OpType::AttentionBlock, "OpAttentionBlock"),
            (OpType::FfnBlock, "OpFFNBlock"),
            (OpType::MoeBlock, "OpMoEBlock"),
            (OpType::MambaBlock, "OpMambaBlock"),
            (OpType::DeltaNetBlock, "OpDeltaNetBlock"),
            (OpType::Embed, "OpEmbed"),
            (OpType::Output, "OpOutput"),
            (OpType::Add, "OpAdd"),
            (OpType::FusedFfn, "OpFusedFFN"),
            (OpType::FusedAttention, "OpFusedAttention"),
            (OpType::FusedNormResidual, "OpFusedNormResidual"),
            (OpType::FusedMoe, "OpFusedMoE"),
        ];
        for (op, want) in cases {
            assert_eq!(op.to_string(), want);
            assert_eq!(OpType::from_name(want), Some(op));
        }
    }

    #[test]
    fn op_type_count_and_none_is_zero() {
        assert_eq!(OpType::None as i32, 0);
        let ops = [
            OpType::AttentionBlock,
            OpType::FfnBlock,
            OpType::MoeBlock,
            OpType::MambaBlock,
            OpType::DeltaNetBlock,
            OpType::Embed,
            OpType::Output,
            OpType::Add,
            OpType::FusedFfn,
            OpType::FusedAttention,
            OpType::FusedNormResidual,
            OpType::FusedMoe,
        ];
        assert_eq!(ops.len(), 12);
        for op in ops {
            assert_ne!(op as i32, 0);
        }
    }

    #[test]
    fn dtype_string_matches_go() {
        let cases = [
            (DType::F32, "F32"),
            (DType::F16, "F16"),
            (DType::BF16, "BF16"),
            (DType::Q8, "Q8"),
            (DType::K4, "K4"),
        ];
        for (dtype, want) in cases {
            assert_eq!(dtype.to_string(), want);
        }
    }

    #[test]
    fn tensor_role_string_matches_go() {
        let cases = [
            (TensorRole::Input, "Input"),
            (TensorRole::Weight, "Weight"),
            (TensorRole::KvState, "KVState"),
            (TensorRole::Activation, "Activation"),
            (TensorRole::Output, "Output"),
        ];
        for (role, want) in cases {
            assert_eq!(role.to_string(), want);
        }
    }
}
