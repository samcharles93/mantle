//! Node parameters, mirroring `internal/graph/params.go`.
//!
//! Go models these as an interface with seven concrete structs. Rust uses one
//! enum so the type tag is part of the value and exhaustive matches replace
//! the Go type switch.

use crate::error::GraphError;
use crate::op::NodeBranch;

/// Parameters for an attention block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttentionParams {
    pub nhead_kv: i64,
    pub head_dim: i64,
    pub kv_stride: i64,
    pub sliding_win: i64,
    pub layer_index: i64,
    pub inv_freq: Vec<f64>,
    pub attn_scale: f32,
    pub attn_logit_softcap: f32,
}

/// Parameters for a dense FFN block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FfnParams {
    pub activation: String,
    pub has_bias: bool,
}

/// Parameters for a mixture-of-experts block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MoeParams {
    pub top_k: i64,
    pub num_experts: i64,
    pub shared_expert: bool,
}

/// Parameters for an embedding node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmbedParams {
    pub vocab_size: i64,
    pub emb_dim: i64,
}

/// Parameters for the output head.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputParams {
    pub softcap: f32,
}

/// One of the Go `NodeParams` implementations.
#[derive(Clone, Debug, PartialEq)]
pub enum Params {
    Attention(AttentionParams),
    Ffn(FfnParams),
    Moe(MoeParams),
    Mamba,
    DeltaNet,
    Embed(EmbedParams),
    Output(OutputParams),
}

impl Params {
    /// The parameter kind name used by fixtures and validation diagnostics.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Attention(_) => "Attention",
            Self::Ffn(_) => "FFN",
            Self::Moe(_) => "MoE",
            Self::Mamba => "Mamba",
            Self::DeltaNet => "DeltaNet",
            Self::Embed(_) => "Embed",
            Self::Output(_) => "Output",
        }
    }

    /// Checks the Go `Node.Validate` params/branch pairing rule.
    pub fn validate_branch(&self, branch: NodeBranch, name: &str) -> Result<(), GraphError> {
        let ok = match branch {
            NodeBranch::Attention => matches!(self, Self::Attention(_)),
            NodeBranch::Ffn => matches!(self, Self::Ffn(_) | Self::Moe(_)),
            NodeBranch::Mamba => matches!(self, Self::Mamba),
            NodeBranch::DeltaNet => matches!(self, Self::DeltaNet),
            NodeBranch::Embed => matches!(self, Self::Embed(_)),
            NodeBranch::Output => matches!(self, Self::Output(_)),
        };
        if ok {
            Ok(())
        } else {
            let expected = match branch {
                NodeBranch::Attention => "AttentionParams",
                NodeBranch::Ffn => "FFNParams or MoEParams",
                NodeBranch::Mamba => "MambaParams",
                NodeBranch::DeltaNet => "DeltaNetParams",
                NodeBranch::Embed => "EmbedParams",
                NodeBranch::Output => "OutputParams",
            };
            Err(GraphError::ParamsBranchMismatch {
                name: name.to_owned(),
                branch: branch.name().to_owned(),
                expected,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_param_kinds_are_distinct() {
        let kinds = [
            Params::Attention(AttentionParams::default()),
            Params::Ffn(FfnParams::default()),
            Params::Moe(MoeParams::default()),
            Params::Mamba,
            Params::DeltaNet,
            Params::Embed(EmbedParams::default()),
            Params::Output(OutputParams::default()),
        ];
        let mut names: Vec<&str> = kinds.iter().map(Params::kind).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), kinds.len());
    }
}
