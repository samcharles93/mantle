//! Attention relabeling fusion, mirroring `internal/graph/fuser_attn.go`.

use crate::graph::Graph;
use crate::op::OpType;

/// Relabels every `OpAttentionBlock` node to `OpFusedAttention`.
///
/// All node fields are preserved. Returns whether any node changed.
pub fn fuse_attention(g: &mut Graph) -> bool {
    let mut changed = false;
    for node in &mut g.nodes {
        if node.op == OpType::AttentionBlock {
            node.op = OpType::FusedAttention;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;
    use crate::op::NodeBranch;
    use crate::params::{AttentionParams, EmbedParams, FfnParams, OutputParams, Params};

    fn node(
        op: OpType,
        branch: NodeBranch,
        name: &str,
        input: Vec<i64>,
        output: i64,
        params: Params,
    ) -> Node {
        Node {
            op,
            branch,
            name: name.to_owned(),
            input,
            output,
            params,
        }
    }

    fn attn_params() -> AttentionParams {
        AttentionParams {
            nhead_kv: 8,
            head_dim: 128,
            kv_stride: 128,
            sliding_win: 0,
            layer_index: 0,
            inv_freq: vec![1.0, 0.5],
            attn_scale: 0.088,
            attn_logit_softcap: 50.0,
        }
    }

    #[test]
    fn fuse_attention_preserves_fields() {
        let mut g = Graph::new();
        g.nodes = vec![
            node(
                OpType::Embed,
                NodeBranch::Embed,
                "embed",
                vec![0],
                1,
                Params::Embed(EmbedParams {
                    vocab_size: 100,
                    emb_dim: 1024,
                }),
            ),
            node(
                OpType::AttentionBlock,
                NodeBranch::Attention,
                "layer0.attention",
                vec![1],
                2,
                Params::Attention(attn_params()),
            ),
            node(
                OpType::FfnBlock,
                NodeBranch::Ffn,
                "layer0.ffn",
                vec![2],
                3,
                Params::Ffn(FfnParams {
                    activation: "silu".to_owned(),
                    has_bias: false,
                }),
            ),
            node(
                OpType::Output,
                NodeBranch::Output,
                "output",
                vec![3],
                4,
                Params::Output(OutputParams { softcap: 30.0 }),
            ),
        ];
        assert!(fuse_attention(&mut g));
        assert_eq!(g.nodes[0].op, OpType::Embed);
        assert_eq!(g.nodes[1].op, OpType::FusedAttention);
        assert_eq!(g.nodes[1].branch, NodeBranch::Attention);
        assert_eq!(g.nodes[1].name, "layer0.attention");
        assert_eq!(g.nodes[1].input, vec![1]);
        assert_eq!(g.nodes[1].output, 2);
        match &g.nodes[1].params {
            Params::Attention(p) => {
                assert_eq!(p.nhead_kv, 8);
                assert_eq!(p.head_dim, 128);
                assert_eq!(p.kv_stride, 128);
                assert_eq!(p.layer_index, 0);
                assert_eq!(p.attn_scale, 0.088);
                assert_eq!(p.attn_logit_softcap, 50.0);
                assert_eq!(p.inv_freq, vec![1.0, 0.5]);
            }
            other => panic!("expected attention params, got {other:?}"),
        }
        assert!(g.validate().is_ok());
    }

    #[test]
    fn fuse_attention_multiple_layers() {
        let mut g = Graph::new();
        g.nodes = vec![
            node(
                OpType::Embed,
                NodeBranch::Embed,
                "embed",
                vec![0],
                1,
                Params::Embed(EmbedParams {
                    vocab_size: 100,
                    emb_dim: 1024,
                }),
            ),
            node(
                OpType::AttentionBlock,
                NodeBranch::Attention,
                "layer0.attention",
                vec![1],
                2,
                Params::Attention(AttentionParams {
                    layer_index: 0,
                    nhead_kv: 8,
                    head_dim: 128,
                    ..AttentionParams::default()
                }),
            ),
            node(
                OpType::FfnBlock,
                NodeBranch::Ffn,
                "layer0.ffn",
                vec![2],
                3,
                Params::Ffn(FfnParams::default()),
            ),
            node(
                OpType::AttentionBlock,
                NodeBranch::Attention,
                "layer1.attention",
                vec![3],
                4,
                Params::Attention(AttentionParams {
                    layer_index: 1,
                    nhead_kv: 8,
                    head_dim: 128,
                    ..AttentionParams::default()
                }),
            ),
            node(
                OpType::FfnBlock,
                NodeBranch::Ffn,
                "layer1.ffn",
                vec![4],
                5,
                Params::Ffn(FfnParams::default()),
            ),
            node(
                OpType::Output,
                NodeBranch::Output,
                "output",
                vec![5],
                6,
                Params::Output(OutputParams::default()),
            ),
        ];
        assert!(fuse_attention(&mut g));
        let want = [
            OpType::Embed,
            OpType::FusedAttention,
            OpType::FfnBlock,
            OpType::FusedAttention,
            OpType::FfnBlock,
            OpType::Output,
        ];
        for (node, expected) in g.nodes.iter().zip(want) {
            assert_eq!(node.op, expected);
        }
    }

    #[test]
    fn fuse_attention_no_change() {
        let mut g = Graph::new();
        g.nodes = vec![
            node(
                OpType::Embed,
                NodeBranch::Embed,
                "embed",
                vec![0],
                1,
                Params::Embed(EmbedParams {
                    vocab_size: 100,
                    emb_dim: 1024,
                }),
            ),
            node(
                OpType::Output,
                NodeBranch::Output,
                "output",
                vec![1],
                2,
                Params::Output(OutputParams::default()),
            ),
        ];
        assert!(!fuse_attention(&mut g));
    }

    #[test]
    fn fuse_attention_already_fused() {
        let mut g = Graph::new();
        g.nodes = vec![
            node(
                OpType::Embed,
                NodeBranch::Embed,
                "embed",
                vec![0],
                1,
                Params::Embed(EmbedParams {
                    vocab_size: 100,
                    emb_dim: 1024,
                }),
            ),
            node(
                OpType::FusedAttention,
                NodeBranch::Attention,
                "layer0.attention",
                vec![1],
                2,
                Params::Attention(AttentionParams::default()),
            ),
            node(
                OpType::Output,
                NodeBranch::Output,
                "output",
                vec![2],
                3,
                Params::Output(OutputParams::default()),
            ),
        ];
        assert!(!fuse_attention(&mut g));
        assert_eq!(g.nodes[1].op, OpType::FusedAttention);
    }

    #[test]
    fn fuse_attention_empty_graph() {
        let mut g = Graph::new();
        assert!(!fuse_attention(&mut g));
    }
}
