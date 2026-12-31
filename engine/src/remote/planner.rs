//! Deterministic multi-node pipeline stage and expert-shard planning.
//!
//! Planning is pure arithmetic over capacity reports so callers can inspect a
//! proposed split before moving any model bytes.

use std::fmt::Write as _;

/// A worker node together with its advertised capacity.
#[derive(Debug, Clone)]
pub struct ClusterNode {
    pub addr: String,
    pub info: super::protocol::NodeInfo,
}

/// One contiguous transformer-layer range assigned to a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageAssignment {
    pub node_addr: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub holds_embeddings: bool,
    pub holds_lm_head: bool,
    pub estimated_vram_bytes: u64,
}

/// Result of planning pipeline stages across the available nodes.
#[derive(Debug, Clone)]
pub struct ClusterPlan {
    pub stages: Vec<StageAssignment>,
    pub total_vram_bytes: u64,
    pub fits_fully_in_vram: bool,
}

/// One contiguous expert-ID range assigned to a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertShard {
    pub node_addr: String,
    pub expert_start: usize,
    pub expert_end: usize,
    pub estimated_bytes: u64,
}

fn usable_vram_bytes(node: &ClusterNode, headroom_bytes: u64) -> u64 {
    node.info.vram_free_bytes.saturating_sub(headroom_bytes)
}

/// Order nodes by ascending usable capacity (so the tail stage lands on the
/// largest-VRAM node, which takes embeddings and the LM head), with an address
/// tie-break so equal-capacity clusters stay deterministic.
fn pipeline_order(nodes: &[ClusterNode], headroom_bytes: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&a, &b| {
        let ua = usable_vram_bytes(&nodes[a], headroom_bytes);
        let ub = usable_vram_bytes(&nodes[b], headroom_bytes);
        ua.cmp(&ub).then_with(|| nodes[a].addr.cmp(&nodes[b].addr))
    });
    order
}

/// Plan contiguous pipeline stages proportional to usable VRAM.
///
/// Embeddings are placed on stage 0 and the LM head on the final (largest)
/// stage. Both reservations are deducted from that stage's capacity before
/// layer bytes are shared out, so on a two-node cluster such as helix (3.7 GiB)
/// plus carina (11.9 GiB) the LM head stays on carina.
pub fn plan_pipeline_stages(
    nodes: &[ClusterNode],
    layer_vram_bytes: &[u64],
    embed_bytes: u64,
    lm_head_bytes: u64,
    kv_per_layer_bytes: &[u64],
    headroom_bytes: u64,
) -> ClusterPlan {
    if nodes.is_empty() {
        return ClusterPlan {
            stages: Vec::new(),
            total_vram_bytes: 0,
            fits_fully_in_vram: layer_vram_bytes.is_empty()
                && embed_bytes == 0
                && lm_head_bytes == 0,
        };
    }

    let order = pipeline_order(nodes, headroom_bytes);
    let stage_count = order.len();
    let layer_count = layer_vram_bytes.len();

    let usable: Vec<u64> = order
        .iter()
        .map(|&idx| usable_vram_bytes(&nodes[idx], headroom_bytes))
        .collect();

    let mut reserved: Vec<u64> = vec![0; stage_count];
    reserved[0] = reserved[0].saturating_add(embed_bytes);
    let last = stage_count - 1;
    reserved[last] = reserved[last].saturating_add(lm_head_bytes);

    let mut remaining_capacity: Vec<u64> = (0..stage_count)
        .map(|i| usable[i].saturating_sub(reserved[i]))
        .collect();

    // Cost of each layer includes its KV cache slice when one is supplied.
    let layer_costs: Vec<u128> = (0..layer_count)
        .map(|i| {
            let weights = layer_vram_bytes[i] as u128;
            let kv = kv_per_layer_bytes.get(i).copied().unwrap_or(0) as u128;
            weights.saturating_add(kv)
        })
        .collect();

    let mut remaining_layer_bytes: u128 = layer_costs.iter().copied().sum();
    let mut remaining_total_capacity: u128 = remaining_capacity.iter().map(|&c| c as u128).sum();

    let mut stages = Vec::with_capacity(stage_count);
    let mut cursor = 0usize;
    let mut fits_fully_in_vram = true;

    for stage in 0..stage_count {
        let node_idx = order[stage];
        let start = cursor;
        let mut assigned_bytes: u128 = 0;

        if stage + 1 == stage_count {
            while cursor < layer_count {
                assigned_bytes = assigned_bytes.saturating_add(layer_costs[cursor]);
                cursor += 1;
            }
        } else {
            let capacity = remaining_capacity[stage] as u128;
            let target = remaining_layer_bytes
                .saturating_mul(capacity)
                .checked_div(remaining_total_capacity)
                .unwrap_or(0);
            while cursor < layer_count {
                let next = assigned_bytes.saturating_add(layer_costs[cursor]);
                if next > target {
                    break;
                }
                assigned_bytes = next;
                cursor += 1;
            }
        }

        let estimated = (reserved[stage] as u128)
            .saturating_add(assigned_bytes)
            .min(u64::MAX as u128) as u64;
        if estimated > usable[stage] {
            fits_fully_in_vram = false;
        }

        stages.push(StageAssignment {
            node_addr: nodes[node_idx].addr.clone(),
            layer_start: start,
            layer_end: cursor,
            holds_embeddings: stage == 0,
            holds_lm_head: stage + 1 == stage_count,
            estimated_vram_bytes: estimated,
        });

        remaining_capacity[stage] = 0;
        remaining_total_capacity = remaining_capacity.iter().map(|&c| c as u128).sum();
        remaining_layer_bytes = remaining_layer_bytes.saturating_sub(assigned_bytes);
    }

    let total_vram_bytes = stages.iter().fold(0u64, |acc, stage| {
        acc.saturating_add(stage.estimated_vram_bytes)
    });

    ClusterPlan {
        stages,
        total_vram_bytes,
        fits_fully_in_vram: fits_fully_in_vram && cursor == layer_count,
    }
}

/// Distribute expert IDs across nodes proportional to usable VRAM.
///
/// Nodes are ordered by descending usable capacity (largest first, address
/// tie-break). Floors are allocated first and the remainder is handed out by
/// largest fractional remainder, so the ranges always cover every expert ID
/// exactly once.
pub fn plan_expert_shards(
    nodes: &[ClusterNode],
    experts_per_layer: usize,
    bytes_per_expert: u64,
    headroom_bytes: u64,
) -> Vec<ExpertShard> {
    if nodes.is_empty() {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&a, &b| {
        let ua = usable_vram_bytes(&nodes[a], headroom_bytes);
        let ub = usable_vram_bytes(&nodes[b], headroom_bytes);
        ub.cmp(&ua).then_with(|| nodes[a].addr.cmp(&nodes[b].addr))
    });

    let usable: Vec<u64> = order
        .iter()
        .map(|&idx| usable_vram_bytes(&nodes[idx], headroom_bytes))
        .collect();
    let total_usable: u128 = usable.iter().map(|&u| u as u128).sum();

    let mut counts = vec![0usize; order.len()];
    if experts_per_layer > 0 {
        if let Some(denom) = std::num::NonZeroU128::new(total_usable) {
            let experts = experts_per_layer as u128;
            let mut remainders: Vec<(u128, usize)> = Vec::with_capacity(order.len());
            let mut assigned = 0usize;
            for (pos, &weight) in usable.iter().enumerate() {
                let numerator = experts.saturating_mul(weight as u128);
                let count = (numerator / denom) as usize;
                counts[pos] = count;
                assigned = assigned.saturating_add(count);
                remainders.push((numerator % denom, pos));
            }
            // Largest remainder wins; ties keep the descending-capacity order.
            remainders.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut leftover = experts_per_layer.saturating_sub(assigned);
            let mut idx = 0usize;
            while leftover > 0 && !remainders.is_empty() {
                let pos = remainders[idx % remainders.len()].1;
                if usable[pos] > 0 {
                    counts[pos] += 1;
                    leftover -= 1;
                }
                idx += 1;
                // Guard against a remainder list with no usable nodes.
                if idx > remainders.len() * order.len() + remainders.len() {
                    counts[0] += leftover;
                    leftover = 0;
                }
            }
        } else {
            counts[0] = experts_per_layer;
        }
    }

    let mut shards = Vec::with_capacity(order.len());
    let mut cursor = 0usize;
    for (pos, &node_idx) in order.iter().enumerate() {
        let count = counts[pos];
        let end = cursor + count;
        shards.push(ExpertShard {
            node_addr: nodes[node_idx].addr.clone(),
            expert_start: cursor,
            expert_end: end,
            estimated_bytes: (count as u64).saturating_mul(bytes_per_expert),
        });
        cursor = end;
    }
    shards
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GiB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.1} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Render a compact, deterministic human-readable plan summary.
pub fn format_cluster_summary(plan: &ClusterPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Cluster plan: {} stage(s), {} estimated, fits fully in VRAM: {}",
        plan.stages.len(),
        format_bytes(plan.total_vram_bytes),
        if plan.fits_fully_in_vram { "yes" } else { "no" }
    );
    for (index, stage) in plan.stages.iter().enumerate() {
        let mut roles = Vec::new();
        if stage.holds_embeddings {
            roles.push("embeddings");
        }
        if stage.holds_lm_head {
            roles.push("lm_head");
        }
        let roles = if roles.is_empty() {
            String::new()
        } else {
            format!(" [{}]", roles.join(", "))
        };
        let _ = writeln!(
            out,
            "  stage {index}: {} layers {}..{}{} ({})",
            stage.node_addr,
            stage.layer_start,
            stage.layer_end,
            roles,
            format_bytes(stage.estimated_vram_bytes)
        );
    }
    out
}
