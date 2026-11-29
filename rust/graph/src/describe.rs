//! Deterministic, serializable description of a built graph.
//!
//! The fixture generator in the Go reference tree writes this shape, and the
//! Rust parity test reconstructs it from an MCF config. Every float is stored
//! as `f64`: `f32` values are widened exactly, so Go (which widens before
//! marshalling) and Rust compare bit-for-bit without a tolerance.

use serde::{Deserialize, Serialize};

use crate::graph::Graph;
use crate::instance::{Config, Instance, Layer};
use crate::op::{NodeBranch, OpType};
use crate::params::Params;
use crate::rope::RopeScaling;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphDescription {
    pub file: String,
    pub arch: String,
    pub builder: String,
    pub layer_count: usize,
    pub config: ConfigDescription,
    pub max_kv_stride: i64,
    pub layers: Vec<LayerDescription>,
    pub nodes: Vec<NodeDescription>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfigDescription {
    pub block_count: usize,
    pub embedding_length: i64,
    pub ffn_length: i64,
    pub head_count: i64,
    pub head_dim: i64,
    pub rotary_dim: i64,
    pub rms_epsilon: f64,
    pub rope_freq_base: f64,
    pub rope_freq_base_local: f64,
    pub rope_scaling: Option<RopeScalingDescription>,
    pub context_length: i64,
    pub vocab_size: i64,
    pub num_dense_layers: i64,
    pub moe_intermediate_size: i64,
    pub num_experts: i64,
    pub num_experts_per_tok: i64,
    pub num_shared_experts: i64,
    pub route_scale: f64,
    pub sliding_window: i64,
    pub attn_logit_softcap: f64,
    pub final_logit_softcap: f64,
    pub attention_bias: bool,
    pub hidden_act: String,
    pub layer_types: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RopeScalingDescription {
    pub r#type: String,
    pub factor: f64,
    pub orig_max_ctx: i64,
    pub low_factor: f64,
    pub high_factor: f64,
    pub attention_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    pub truncate: bool,
    pub has_truncate: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerDescription {
    pub index: usize,
    pub head_kv: i64,
    pub head_dim: i64,
    pub attn_window: i64,
    pub attn_scale: f64,
    pub is_recurrent: bool,
    pub ffn_activation: String,
    pub has_delta_net: bool,
    pub has_moe: bool,
    pub rope_inv_freq: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeDescription {
    pub op: String,
    pub branch: String,
    pub name: String,
    pub input: Vec<i64>,
    pub output: i64,
    pub params: ParamsDescription,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum ParamsDescription {
    Attention {
        nhead_kv: i64,
        head_dim: i64,
        kv_stride: i64,
        sliding_win: i64,
        layer_index: i64,
        inv_freq: Vec<f64>,
        attn_scale: f64,
        attn_logit_softcap: f64,
    },
    #[serde(rename = "FFN")]
    Ffn {
        activation: String,
        has_bias: bool,
    },
    #[serde(rename = "MoE")]
    Moe {
        top_k: i64,
        num_experts: i64,
        shared_expert: bool,
    },
    Mamba,
    DeltaNet,
    Embed {
        vocab_size: i64,
        emb_dim: i64,
    },
    Output {
        softcap: f64,
    },
}

fn rope_scaling_description(rs: &RopeScaling) -> RopeScalingDescription {
    RopeScalingDescription {
        r#type: rs.r#type.clone(),
        factor: rs.factor,
        orig_max_ctx: rs.orig_max_ctx,
        low_factor: rs.low_factor,
        high_factor: rs.high_factor,
        attention_factor: rs.attention_factor,
        beta_fast: rs.beta_fast,
        beta_slow: rs.beta_slow,
        mscale: rs.mscale,
        mscale_all_dim: rs.mscale_all_dim,
        truncate: rs.truncate,
        has_truncate: rs.has_truncate,
    }
}

fn config_description(cfg: &Config) -> ConfigDescription {
    ConfigDescription {
        block_count: cfg.block_count,
        embedding_length: cfg.embedding_length,
        ffn_length: cfg.ffn_length,
        head_count: cfg.head_count,
        head_dim: cfg.head_dim,
        rotary_dim: cfg.rotary_dim,
        rms_epsilon: cfg.rms_epsilon,
        rope_freq_base: cfg.rope_freq_base,
        rope_freq_base_local: cfg.rope_freq_base_local,
        rope_scaling: cfg.rope_scaling.as_ref().map(rope_scaling_description),
        context_length: cfg.context_length,
        vocab_size: cfg.vocab_size,
        num_dense_layers: cfg.num_dense_layers,
        moe_intermediate_size: cfg.moe_intermediate_size,
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        num_shared_experts: cfg.num_shared_experts,
        route_scale: cfg.route_scale,
        sliding_window: cfg.sliding_window,
        attn_logit_softcap: f64::from(cfg.attn_logit_softcap),
        final_logit_softcap: f64::from(cfg.final_logit_softcap),
        attention_bias: cfg.attention_bias,
        hidden_act: cfg.hidden_act.clone(),
        layer_types: cfg.layer_types.clone(),
    }
}

fn layer_description(index: usize, layer: &Layer) -> LayerDescription {
    LayerDescription {
        index,
        head_kv: layer.head_kv,
        head_dim: layer.head_dim,
        attn_window: layer.attn_window,
        attn_scale: f64::from(layer.attn_scale),
        is_recurrent: layer.is_recurrent,
        ffn_activation: layer.ffn_activation.clone(),
        has_delta_net: layer.has_delta_net,
        has_moe: layer.has_moe,
        rope_inv_freq: layer.rope_inv_freq.clone(),
    }
}

fn params_description(params: &Params) -> ParamsDescription {
    match params {
        Params::Attention(p) => ParamsDescription::Attention {
            nhead_kv: p.nhead_kv,
            head_dim: p.head_dim,
            kv_stride: p.kv_stride,
            sliding_win: p.sliding_win,
            layer_index: p.layer_index,
            inv_freq: p.inv_freq.clone(),
            attn_scale: f64::from(p.attn_scale),
            attn_logit_softcap: f64::from(p.attn_logit_softcap),
        },
        Params::Ffn(p) => ParamsDescription::Ffn {
            activation: p.activation.clone(),
            has_bias: p.has_bias,
        },
        Params::Moe(p) => ParamsDescription::Moe {
            top_k: p.top_k,
            num_experts: p.num_experts,
            shared_expert: p.shared_expert,
        },
        Params::Mamba => ParamsDescription::Mamba,
        Params::DeltaNet => ParamsDescription::DeltaNet,
        Params::Embed(p) => ParamsDescription::Embed {
            vocab_size: p.vocab_size,
            emb_dim: p.emb_dim,
        },
        Params::Output(p) => ParamsDescription::Output {
            softcap: f64::from(p.softcap),
        },
    }
}

/// Builds the deterministic description used by the Go fixture generator.
pub fn describe_graph(
    file: &str,
    arch: &str,
    builder: &str,
    inst: &Instance,
    graph: &Graph,
) -> GraphDescription {
    GraphDescription {
        file: file.to_owned(),
        arch: arch.to_owned(),
        builder: builder.to_owned(),
        layer_count: inst.config.config.block_count,
        config: config_description(&inst.config.config),
        max_kv_stride: inst.max_kv_stride,
        layers: inst
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| layer_description(index, layer))
            .collect(),
        nodes: graph
            .nodes
            .iter()
            .map(|node| NodeDescription {
                op: node.op.name().to_owned(),
                branch: node.branch.name().to_owned(),
                name: node.name.clone(),
                input: node.input.clone(),
                output: node.output,
                params: params_description(&node.params),
            })
            .collect(),
    }
}

/// Convenience used by tests: descriptions of two nodes must name their
/// branch/op the same way the Go fixture does.
pub fn node_branch_name(branch: NodeBranch) -> &'static str {
    branch.name()
}

/// Convenience used by tests: op names.
pub fn node_op_name(op: OpType) -> &'static str {
    op.name()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archs::{ArchBuilder, test_instance};

    #[test]
    fn description_round_trips_through_json() {
        let inst = test_instance(2, 2, 8, 0, "silu", &[]);
        let cfg = inst.config.config.clone();
        let graph = ArchBuilder::Llama.build_graph(&cfg, &inst).expect("build");
        let desc = describe_graph("m.mcf", "llama", "llama", &inst, &graph);
        let json = serde_json::to_string(&desc).expect("serialize");
        let back: GraphDescription = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(desc, back);
        assert_eq!(desc.nodes.len(), graph.nodes.len());
        assert_eq!(desc.nodes[0].op, "OpEmbed");
        assert_eq!(desc.nodes[0].branch, "Embed");
    }
}
