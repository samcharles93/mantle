//! Architecture-specific graph builders, mirroring `internal/graph/archs`.
//!
//! Each builder is a separate module, as in Go. The generic `graph` module
//! knows nothing about any particular architecture.

use crate::error::GraphError;
use crate::graph::Graph;
use crate::instance::{Config, Instance};

pub mod deltanet;
pub mod llama;
pub mod mamba;
pub mod mistral;
pub mod qwen3;

/// Builds a static forward-pass graph for one model.
pub trait Builder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError>;
}

impl Builder for llama::LlamaBuilder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        llama::LlamaBuilder::build_graph(self, cfg, inst)
    }
}

impl Builder for mistral::MistralBuilder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        mistral::MistralBuilder::build_graph(self, cfg, inst)
    }
}

impl Builder for qwen3::Qwen3Builder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        qwen3::Qwen3Builder::build_graph(self, cfg, inst)
    }
}

impl Builder for mamba::MambaBuilder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        mamba::MambaBuilder::build_graph(self, cfg, inst)
    }
}

impl Builder for deltanet::DeltaNetBuilder {
    fn build_graph(&self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        deltanet::DeltaNetBuilder::build_graph(self, cfg, inst)
    }
}

/// The builder selected by the Go engine's architecture switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchBuilder {
    Llama,
    Mistral,
    Qwen3,
    Mamba,
    DeltaNet,
}

impl ArchBuilder {
    /// Maps a detected architecture name to a builder, matching
    /// `setupGraphExecution` in `internal/inference/engine_impl.go`.
    ///
    /// Note that `mamba` and `deltanet` are builder names, but no
    /// `DetectArch` rule currently emits them; they remain reachable only when
    /// a caller selects the builder explicitly, exactly as in Go.
    pub fn for_arch(arch: &str) -> Option<Self> {
        match arch {
            "llama" => Some(Self::Llama),
            "qwen2" | "qwen3" => Some(Self::Qwen3),
            "mistral" => Some(Self::Mistral),
            "mamba" => Some(Self::Mamba),
            "deltanet" => Some(Self::DeltaNet),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Mistral => "mistral",
            Self::Qwen3 => "qwen3",
            Self::Mamba => "mamba",
            Self::DeltaNet => "deltanet",
        }
    }

    pub fn build_graph(self, cfg: &Config, inst: &Instance) -> Result<Graph, GraphError> {
        match self {
            Self::Llama => llama::LlamaBuilder.build_graph(cfg, inst),
            Self::Mistral => mistral::MistralBuilder.build_graph(cfg, inst),
            Self::Qwen3 => qwen3::Qwen3Builder.build_graph(cfg, inst),
            Self::Mamba => mamba::MambaBuilder.build_graph(cfg, inst),
            Self::DeltaNet => deltanet::DeltaNetBuilder.build_graph(cfg, inst),
        }
    }
}

/// Builds a graph for a detected architecture name.
pub fn build_graph_for_arch(
    arch: &str,
    cfg: &Config,
    inst: &Instance,
) -> Result<Graph, GraphError> {
    let Some(builder) = ArchBuilder::for_arch(arch) else {
        return Err(GraphError::UnsupportedArchitecture(arch.to_owned()));
    };
    builder.build_graph(cfg, inst)
}

/// Checks that every layer the builder will touch exists.
pub(crate) fn require_layers(cfg: &Config, inst: &Instance) -> Result<(), GraphError> {
    if inst.layers.len() < cfg.block_count {
        return Err(GraphError::InvalidConfig(format!(
            "instance has {} layers but config wants {}",
            inst.layers.len(),
            cfg.block_count
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_instance(
    block_count: usize,
    head_kv: i64,
    head_dim: i64,
    attn_window: i64,
    activation: &str,
    moe_layers: &[usize],
) -> Instance {
    let config = Config {
        block_count,
        embedding_length: 16,
        ffn_length: 32,
        head_count: 4,
        head_dim,
        rotary_dim: head_dim,
        rms_epsilon: 1e-5,
        rope_freq_base: 10_000.0,
        rope_freq_base_local: 10_000.0,
        rope_scaling: None,
        context_length: 128,
        vocab_size: 100,
        num_dense_layers: 0,
        moe_intermediate_size: 0,
        num_experts: 0,
        num_experts_per_tok: 0,
        num_shared_experts: 0,
        route_scale: 1.0,
        sliding_window: attn_window,
        layer_types: Vec::new(),
        attn_logit_softcap: 0.0,
        final_logit_softcap: 30.0,
        attention_bias: false,
        hidden_act: activation.to_owned(),
    };
    let layers = (0..block_count)
        .map(|i| crate::instance::Layer {
            is_recurrent: head_kv == 0,
            head_kv,
            head_dim,
            attn_window,
            attn_scale: if head_kv == 0 {
                0.0
            } else {
                (1.0 / (head_dim as f64).sqrt()) as f32
            },
            rope_inv_freq: Vec::new(),
            ffn_activation: activation.to_owned(),
            has_delta_net: head_kv == 0 && !activation.is_empty() && head_dim == 0,
            has_moe: moe_layers.contains(&i),
        })
        .collect();
    Instance {
        config: crate::instance::ModelConfig {
            arch: String::new(),
            config,
        },
        layers,
        max_kv_stride: head_kv * head_dim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_architectures_table() {
        struct Case {
            name: &'static str,
            builder: ArchBuilder,
            inst: Instance,
            expected: usize,
            first: crate::op::OpType,
            last: crate::op::OpType,
        }

        let cases = [
            Case {
                name: "llama",
                builder: ArchBuilder::Llama,
                inst: test_instance(4, 2, 8, 0, "silu", &[]),
                expected: 26,
                first: crate::op::OpType::Embed,
                last: crate::op::OpType::Output,
            },
            Case {
                name: "qwen3",
                builder: ArchBuilder::Qwen3,
                inst: test_instance(4, 2, 8, 0, "silu", &[2, 3]),
                expected: 26,
                first: crate::op::OpType::Embed,
                last: crate::op::OpType::Output,
            },
            Case {
                name: "mistral",
                builder: ArchBuilder::Mistral,
                inst: test_instance(4, 2, 8, 2, "silu", &[]),
                expected: 26,
                first: crate::op::OpType::Embed,
                last: crate::op::OpType::Output,
            },
            Case {
                name: "mamba",
                builder: ArchBuilder::Mamba,
                inst: test_instance(4, 0, 0, 0, "", &[]),
                expected: 10,
                first: crate::op::OpType::Embed,
                last: crate::op::OpType::Output,
            },
            Case {
                name: "deltanet",
                builder: ArchBuilder::DeltaNet,
                inst: test_instance(4, 0, 0, 0, "silu", &[]),
                expected: 22,
                first: crate::op::OpType::Embed,
                last: crate::op::OpType::Output,
            },
        ];

        for case in cases {
            let cfg = case.inst.config.config.clone();
            let graph = case
                .builder
                .build_graph(&cfg, &case.inst)
                .unwrap_or_else(|err| panic!("{}: {err}", case.name));
            assert_eq!(graph.nodes.len(), case.expected, "{}", case.name);
            graph
                .validate()
                .unwrap_or_else(|err| panic!("{}: {err}", case.name));
            assert_eq!(graph.nodes[0].op, case.first, "{}", case.name);
            assert_eq!(
                graph.nodes[graph.nodes.len() - 1].op,
                case.last,
                "{}",
                case.name
            );
        }
    }

    #[test]
    fn deterministic_builder() {
        let inst = test_instance(4, 2, 8, 0, "silu", &[]);
        let cfg = inst.config.config.clone();
        let first = ArchBuilder::Llama
            .build_graph(&cfg, &inst)
            .expect("first build");
        for i in 0..100 {
            let graph = ArchBuilder::Llama.build_graph(&cfg, &inst).expect("build");
            assert_eq!(graph.nodes.len(), first.nodes.len(), "iteration {i}");
            for (a, b) in graph.nodes.iter().zip(&first.nodes) {
                assert_eq!(a.op, b.op, "iteration {i}");
            }
        }
    }

    #[test]
    fn unknown_arch_is_typed_error() {
        let inst = test_instance(1, 2, 8, 0, "silu", &[]);
        let cfg = inst.config.config.clone();
        assert_eq!(
            build_graph_for_arch("gemma", &cfg, &inst),
            Err(GraphError::UnsupportedArchitecture("gemma".to_owned()))
        );
    }

    #[test]
    fn short_instance_is_typed_error() {
        let mut inst = test_instance(4, 2, 8, 0, "silu", &[]);
        inst.layers.pop();
        let cfg = inst.config.config.clone();
        assert!(ArchBuilder::Llama.build_graph(&cfg, &inst).is_err());
    }
}
