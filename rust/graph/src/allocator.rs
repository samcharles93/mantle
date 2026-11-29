//! Tensor liveness and scratch-slot planning, mirroring
//! `internal/graph/allocator.go`.
//!
//! Maps are `BTreeMap`/`BTreeSet` here. Go's maps have no iteration-order
//! contract; the only observable outputs (allocations and liveness sets) are
//! order-independent, so the port is deterministic by construction.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::Graph;
use crate::tensor::TensorId;

/// A pre-allocated scratch buffer slot available for tensor memory reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum ScratchSlot {
    X = 0,
    Tmp = 1,
    Tmp2 = 2,
    Q = 3,
    K = 4,
    V = 5,
    AttnOut = 6,
    FfnGate = 7,
    FfnUp = 8,
    FfnAct = 9,
}

impl ScratchSlot {
    pub const ALL: [Self; 10] = [
        Self::X,
        Self::Tmp,
        Self::Tmp2,
        Self::Q,
        Self::K,
        Self::V,
        Self::AttnOut,
        Self::FfnGate,
        Self::FfnUp,
        Self::FfnAct,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::X => "SlotX",
            Self::Tmp => "SlotTmp",
            Self::Tmp2 => "SlotTmp2",
            Self::Q => "SlotQ",
            Self::K => "SlotK",
            Self::V => "SlotV",
            Self::AttnOut => "SlotAttnOut",
            Self::FfnGate => "SlotFfnGate",
            Self::FfnUp => "SlotFfnUp",
            Self::FfnAct => "SlotFfnAct",
        }
    }
}

/// Which tensors are live immediately before each node executes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorLiveness {
    pub live_at: BTreeMap<usize, BTreeSet<TensorId>>,
}

/// Result of memory planning: tensor ID to scratch slot, with reuse tracking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryPlan {
    pub allocations: BTreeMap<TensorId, ScratchSlot>,
    pub reuse_count: usize,
    pub in_place_reuse: bool,
}

impl MemoryPlan {
    /// Returns the scratch slot assigned to `tid`, or `SlotX` if unassigned.
    pub fn get_slot(&self, tid: TensorId) -> ScratchSlot {
        self.allocations
            .get(&tid)
            .copied()
            .unwrap_or(ScratchSlot::X)
    }
}

/// Performs tensor lifetime analysis. Tensor ID 0 (weights) is excluded.
pub fn analyze_liveness(g: &Graph) -> TensorLiveness {
    if g.nodes.is_empty() {
        return TensorLiveness::default();
    }

    let mut use_count: BTreeMap<TensorId, usize> = BTreeMap::new();
    for node in &g.nodes {
        for &tid in &node.input {
            if tid != 0 {
                *use_count.entry(tid).or_insert(0) += 1;
            }
        }
    }

    let mut live_at: BTreeMap<usize, BTreeSet<TensorId>> = BTreeMap::new();
    let mut live: BTreeSet<TensorId> = BTreeSet::new();

    for (index, node) in g.nodes.iter().enumerate() {
        live_at.insert(index, live.clone());

        for &tid in &node.input {
            if tid == 0 {
                continue;
            }
            if let Some(count) = use_count.get_mut(&tid) {
                *count -= 1;
                if *count == 0 {
                    live.remove(&tid);
                }
            }
        }

        live.insert(node.output);
    }

    TensorLiveness { live_at }
}

impl TensorLiveness {
    /// Maximum number of simultaneously live tensors at any point.
    pub fn max_live_tensors(&self) -> usize {
        self.live_at.values().map(BTreeSet::len).max().unwrap_or(0)
    }

    /// Whether `tid` is live immediately before node `node_idx`.
    pub fn is_live(&self, node_idx: usize, tid: TensorId) -> bool {
        self.live_at
            .get(&node_idx)
            .is_some_and(|set| set.contains(&tid))
    }

    /// Assigns each tensor to a scratch slot using the Go two-phase algorithm.
    pub fn plan_memory(&self, g: &Graph, slots: &[ScratchSlot]) -> MemoryPlan {
        if g.nodes.is_empty() {
            return MemoryPlan::default();
        }

        let mut use_count: BTreeMap<TensorId, usize> = BTreeMap::new();
        for node in &g.nodes {
            for &tid in &node.input {
                if tid != 0 {
                    *use_count.entry(tid).or_insert(0) += 1;
                }
            }
        }

        let mut single_use: BTreeSet<TensorId> = BTreeSet::new();
        for node in &g.nodes {
            if node.output != 0 && use_count.get(&node.output).copied() == Some(1) {
                single_use.insert(node.output);
            }
        }

        let mut allocations: BTreeMap<TensorId, ScratchSlot> = BTreeMap::new();
        let mut slot_free: Vec<bool> = vec![true; slots.len()];
        let mut slot_ever_used: Vec<bool> = vec![false; slots.len()];
        let mut free_count = slots.len();

        // Go's map assignment means the last occurrence of a duplicate slot wins.
        let mut slot_index: BTreeMap<ScratchSlot, usize> = BTreeMap::new();
        for (index, slot) in slots.iter().enumerate() {
            slot_index.insert(*slot, index);
        }

        let mut reused = 0usize;
        let mut in_place = false;

        for node in &g.nodes {
            let mut node_in_place = false;
            for &tid in &node.input {
                if tid == 0 {
                    continue;
                }
                let Some(&slot) = allocations.get(&tid) else {
                    continue;
                };
                let Some(&si) = slot_index.get(&slot) else {
                    continue;
                };
                if single_use.contains(&tid) && !slot_free[si] {
                    allocations.insert(node.output, slot);
                    node_in_place = true;
                    in_place = true;
                    if slot_ever_used[si] {
                        reused += 1;
                    } else {
                        slot_ever_used[si] = true;
                    }
                    break;
                }
            }

            for &tid in &node.input {
                if tid == 0 {
                    continue;
                }
                let Some(count) = use_count.get_mut(&tid) else {
                    continue;
                };
                *count -= 1;
                if *count != 0 {
                    continue;
                }
                let Some(&slot) = allocations.get(&tid) else {
                    continue;
                };
                let Some(&si) = slot_index.get(&slot) else {
                    continue;
                };
                if node_in_place
                    && node.output != 0
                    && allocations.get(&node.output).copied() == Some(slot)
                {
                    continue;
                }
                slot_free[si] = true;
                free_count += 1;
            }

            if allocations.contains_key(&node.output) {
                continue;
            }
            if free_count == 0 {
                continue;
            }

            for si in (0..slot_free.len()).rev() {
                if !slot_free[si] {
                    continue;
                }
                slot_free[si] = false;
                free_count -= 1;
                allocations.insert(node.output, slots[si]);
                if slot_ever_used[si] {
                    reused += 1;
                }
                slot_ever_used[si] = true;
                break;
            }
        }

        MemoryPlan {
            allocations,
            reuse_count: reused,
            in_place_reuse: in_place,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;
    use crate::op::{NodeBranch, OpType};
    use crate::params::{AttentionParams, EmbedParams, FfnParams, OutputParams, Params};

    fn node(
        op: OpType,
        branch: NodeBranch,
        name: &str,
        input: Vec<TensorId>,
        output: TensorId,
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

    fn linear_graph() -> (Graph, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let embed_out = g.new_tensor_id();
        let ffn_out = g.new_tensor_id();
        let output_out = g.new_tensor_id();
        g.add_node(node(
            OpType::Embed,
            NodeBranch::Embed,
            "embed",
            vec![0],
            embed_out,
            Params::Embed(EmbedParams {
                vocab_size: 100,
                emb_dim: 16,
            }),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "ffn",
            vec![embed_out],
            ffn_out,
            Params::Ffn(FfnParams {
                activation: "silu".to_owned(),
                has_bias: false,
            }),
        ));
        g.add_node(node(
            OpType::Output,
            NodeBranch::Output,
            "output",
            vec![ffn_out],
            output_out,
            Params::Output(OutputParams::default()),
        ));
        (g, embed_out, ffn_out, output_out)
    }

    fn dag_graph() -> (Graph, TensorId, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let shared = g.new_tensor_id();
        let gate_out = g.new_tensor_id();
        let up_out = g.new_tensor_id();
        let merged = g.new_tensor_id();
        g.add_node(node(
            OpType::AttentionBlock,
            NodeBranch::Attention,
            "norm",
            vec![0],
            shared,
            Params::Attention(AttentionParams {
                layer_index: 0,
                head_dim: 8,
                nhead_kv: 2,
                ..AttentionParams::default()
            }),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "gate",
            vec![shared],
            gate_out,
            Params::Ffn(FfnParams::default()),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "up",
            vec![shared],
            up_out,
            Params::Ffn(FfnParams::default()),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "merge",
            vec![gate_out, up_out],
            merged,
            Params::Ffn(FfnParams::default()),
        ));
        (g, shared, gate_out, up_out, merged)
    }

    #[test]
    fn plan_memory_linear() {
        let (g, embed_out, ffn_out, output_out) = linear_graph();
        let lv = analyze_liveness(&g);
        let plan = lv.plan_memory(&g, &[ScratchSlot::X]);
        for tid in [embed_out, ffn_out, output_out] {
            assert_eq!(plan.allocations.get(&tid), Some(&ScratchSlot::X));
        }
        assert!(plan.in_place_reuse);
        assert!(plan.reuse_count > 0);
    }

    #[test]
    fn plan_memory_dag() {
        let (g, shared, gate_out, up_out, merged) = dag_graph();
        let lv = analyze_liveness(&g);
        let plan = lv.plan_memory(&g, &[ScratchSlot::X, ScratchSlot::Tmp]);
        for tid in [shared, gate_out, up_out, merged] {
            assert!(plan.allocations.contains_key(&tid));
        }
        let distinct: BTreeSet<ScratchSlot> = plan.allocations.values().copied().collect();
        assert!(distinct.len() >= 2, "got {distinct:?}");
        assert_eq!(plan.get_slot(shared), plan.allocations[&shared]);
    }

    #[test]
    fn plan_memory_reuse_count() {
        let (g, _, _, _) = linear_graph();
        let lv = analyze_liveness(&g);
        let plan = lv.plan_memory(&g, &[ScratchSlot::X]);
        assert!(plan.reuse_count > 0);
    }

    #[test]
    fn in_place_reuse() {
        let (g, embed_out, ffn_out, output_out) = linear_graph();
        let lv = analyze_liveness(&g);
        let plan = lv.plan_memory(&g, &[ScratchSlot::X, ScratchSlot::Tmp]);
        assert!(plan.in_place_reuse);
        assert_eq!(plan.get_slot(ffn_out), plan.get_slot(embed_out));
        assert_eq!(plan.get_slot(output_out), plan.get_slot(ffn_out));
    }

    #[test]
    fn analyze_liveness_linear() {
        let (g, embed_out, ffn_out, _) = linear_graph();
        let lv = analyze_liveness(&g);
        assert_eq!(lv.live_at[&0].len(), 0);
        assert_eq!(lv.live_at[&1].len(), 1);
        assert!(lv.live_at[&1].contains(&embed_out));
        assert_eq!(lv.live_at[&2].len(), 1);
        assert!(lv.live_at[&2].contains(&ffn_out));
        assert!(lv.is_live(1, embed_out));
        assert!(!lv.is_live(0, embed_out));
        assert!(!lv.is_live(2, embed_out));
        assert!(lv.is_live(2, ffn_out));
        assert_eq!(lv.max_live_tensors(), 1);
        for set in lv.live_at.values() {
            assert!(!set.contains(&0));
        }
    }

    #[test]
    fn analyze_liveness_dag() {
        let (g, shared, gate_out, up_out, _) = dag_graph();
        let lv = analyze_liveness(&g);
        assert!(lv.is_live(1, shared));
        assert_eq!(lv.live_at[&1].len(), 1);
        assert!(lv.is_live(2, shared) && lv.is_live(2, gate_out));
        assert_eq!(lv.live_at[&2].len(), 2);
        assert!(!lv.is_live(3, shared));
        assert!(lv.is_live(3, gate_out) && lv.is_live(3, up_out));
        assert_eq!(lv.live_at[&3].len(), 2);
        assert_eq!(lv.max_live_tensors(), 2);
    }

    #[test]
    fn max_live_tensors_fan_out() {
        let mut g = Graph::new();
        let source = g.new_tensor_id();
        let a = g.new_tensor_id();
        let b = g.new_tensor_id();
        let c = g.new_tensor_id();
        g.add_node(node(
            OpType::Embed,
            NodeBranch::Embed,
            "source",
            vec![0],
            source,
            Params::Embed(EmbedParams {
                vocab_size: 100,
                emb_dim: 16,
            }),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "a",
            vec![source],
            a,
            Params::Ffn(FfnParams::default()),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "b",
            vec![source],
            b,
            Params::Ffn(FfnParams::default()),
        ));
        g.add_node(node(
            OpType::FfnBlock,
            NodeBranch::Ffn,
            "c",
            vec![source, a, b],
            c,
            Params::Ffn(FfnParams::default()),
        ));
        let lv = analyze_liveness(&g);
        assert_eq!(lv.max_live_tensors(), 3);
    }

    #[test]
    fn liveness_empty_graph() {
        let g = Graph::new();
        let lv = analyze_liveness(&g);
        assert!(lv.live_at.is_empty());
        assert_eq!(lv.max_live_tensors(), 0);
    }

    #[test]
    fn is_live_missing_node() {
        let (g, _, _, _) = linear_graph();
        let lv = analyze_liveness(&g);
        assert!(!lv.is_live(999, 1));
    }
}
