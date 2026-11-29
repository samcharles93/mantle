//! MoE relabeling fusion, mirroring `internal/graph/fuser_moe.go`.

use crate::graph::Graph;
use crate::op::OpType;

/// Relabels every `OpMoEBlock` node to `OpFusedMoE`.
pub fn fuse_moe(g: &mut Graph) -> bool {
    let mut changed = false;
    for node in &mut g.nodes {
        if node.op == OpType::MoeBlock {
            node.op = OpType::FusedMoe;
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
    use crate::params::{AttentionParams, EmbedParams, MoeParams, OutputParams, Params};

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

    #[test]
    fn fuse_moe_relabels_and_preserves() {
        let moe = MoeParams {
            top_k: 8,
            num_experts: 64,
            shared_expert: true,
        };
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
                OpType::MoeBlock,
                NodeBranch::Ffn,
                "layer0.moe",
                vec![1],
                2,
                Params::Moe(moe.clone()),
            ),
            node(
                OpType::Output,
                NodeBranch::Output,
                "output",
                vec![2],
                3,
                Params::Output(OutputParams { softcap: 30.0 }),
            ),
        ];
        assert!(fuse_moe(&mut g));
        assert_eq!(g.nodes[0].op, OpType::Embed);
        assert_eq!(g.nodes[1].op, OpType::FusedMoe);
        assert_eq!(g.nodes[1].branch, NodeBranch::Ffn);
        assert_eq!(g.nodes[1].name, "layer0.moe");
        assert_eq!(g.nodes[1].input, vec![1]);
        assert_eq!(g.nodes[1].output, 2);
        assert_eq!(g.nodes[1].params, Params::Moe(moe));
        assert_eq!(g.nodes[2].op, OpType::Output);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn fuse_moe_no_change() {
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
                    nhead_kv: 8,
                    head_dim: 128,
                    ..AttentionParams::default()
                }),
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
        assert!(!fuse_moe(&mut g));
        assert_eq!(g.nodes[1].op, OpType::AttentionBlock);
    }

    #[test]
    fn fuse_moe_already_fused() {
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
                OpType::FusedMoe,
                NodeBranch::Ffn,
                "layer0.moe",
                vec![1],
                2,
                Params::Moe(MoeParams {
                    top_k: 8,
                    num_experts: 64,
                    shared_expert: false,
                }),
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
        assert!(!fuse_moe(&mut g));
        assert_eq!(g.nodes[1].op, OpType::FusedMoe);
    }

    #[test]
    fn fuse_moe_empty_graph() {
        let mut g = Graph::new();
        assert!(!fuse_moe(&mut g));
    }
}
