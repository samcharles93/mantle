//! Attention over a stack of block states with learned queries.
//!
//! This is the reference's block attention residual: every row of the stack is
//! RMS-normalised once, each learned query scores the rows at
//! `1/sqrt(hidden)`, and the softmax weights mix the normalised rows into the
//! query's output. It is generic to any model that summarises a stack of
//! states this way; the Inkling block and MLP inputs, and its final input, all
//! use it.

use crate::norm::rms0;

/// The block attention residual for several queries over one stack.
///
/// `states` is row-major `rows * hidden`; it holds the block states plus the
/// current partial sum. Every row is normalised once into `normalised` (caller
/// scratch of the same length), then each query scores the rows at
/// `1/sqrt(hidden)`, softmaxes over them and mixes the **normalised** rows into
/// its output. A full layer passes three queries (q, k, v inputs) in one call,
/// matching the reference, which normalises once and runs one matmul per query.
///
/// `eps` is the block stack's epsilon; the Inkling reference constructs this
/// stack with the class default, a literal 1e-6, not the config's
/// `rms_norm_eps`.
pub fn block_attention_residual_multi(
    states: &[f32],
    rows: usize,
    queries: &[&[f32]],
    eps: f32,
    normalised: &mut [f32],
    outs: &mut [&mut [f32]],
) -> Result<(), String> {
    if rows == 0 || rows > 8 {
        return Err("ops: block residual supports 1 to 8 rows".into());
    }
    let hidden = states.len() / rows;
    if hidden == 0 || states.len() != rows * hidden || normalised.len() != states.len() {
        return Err("ops: block residual stack shape mismatch".into());
    }
    if queries.len() != outs.len() {
        return Err("ops: block residual query and output counts differ".into());
    }
    if queries.iter().any(|query| query.len() != hidden)
        || outs.iter().any(|out| out.len() != hidden)
    {
        return Err("ops: block residual query or output width mismatch".into());
    }
    for (index, row) in states.chunks_exact(hidden).enumerate() {
        rms0(
            &mut normalised[index * hidden..(index + 1) * hidden],
            row,
            eps,
        );
    }
    let scale = 1.0 / (hidden as f32).sqrt();
    let mut scores = [0.0f32; 8];
    for (query, out) in queries.iter().zip(outs.iter_mut()) {
        for index in 0..rows {
            let row = &normalised[index * hidden..(index + 1) * hidden];
            let dot: f32 = row.iter().zip(*query).map(|(a, b)| a * b).sum();
            scores[index] = dot * scale;
        }
        let max = scores[..rows]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for score in &mut scores[..rows] {
            *score = (*score - max).exp();
            total += *score;
        }
        out.fill(0.0);
        for index in 0..rows {
            let weight = scores[index] / total;
            let row = &normalised[index * hidden..(index + 1) * hidden];
            for (slot, value) in out.iter_mut().zip(row) {
                *slot += weight * value;
            }
        }
    }
    Ok(())
}

/// One-query convenience wrapper over [`block_attention_residual_multi`].
///
/// Allocates two buffers per call, so it is for tests and simple call sites:
/// the token loop must call the multi form with caller scratch.
pub fn block_attention_residual(
    states: &[&[f32]],
    query: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let rows = states.len();
    let hidden = states.first().map_or(0, |row| row.len());
    if states.iter().any(|row| row.len() != hidden) {
        return Err("ops: block residual rows differ in width".into());
    }
    let flat: Vec<f32> = states.iter().flat_map(|row| row.iter().copied()).collect();
    let mut normalised = vec![0.0f32; flat.len()];
    block_attention_residual_multi(&flat, rows, &[query], eps, &mut normalised, &mut [out])
}

/// The dot of one query head against one key head, at the caller's scaling.
fn scaled_dot(query: &[f32], key: &[f32], scaling: f32) -> f32 {
    crate::dot(query, key) * scaling
}

/// Softmax over one head's scores, in place.
///
/// `extra` is a logit that joins the denominator and carries no value: the
/// attention sink. Masked keys carry `-inf` so they receive weight `0.0`
/// whenever at least one finite score or sink is present.
fn attention_softmax(scores: &mut [f32], extra: Option<f32>) -> Result<(), String> {
    let mut max = extra.unwrap_or(f32::NEG_INFINITY);
    for &score in scores.iter() {
        max = max.max(score);
    }
    let mut denom = extra.map_or(0.0, |extra| (extra - max).exp());
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        denom += *score;
    }
    if denom == 0.0 || !denom.is_finite() {
        return Err("ops: attention softmax is not finite".into());
    }
    let inv = 1.0 / denom;
    for score in scores.iter_mut() {
        *score *= inv;
    }
    Ok(())
}

/// Which keys a cached query may attend to.
///
/// Both variants are causal. A model whose queries see a whole segment uses
/// [`encoder_attention`], not a mask here.
#[derive(Clone, Copy, Debug)]
pub enum AttentionMask {
    /// Every key up to the query position.
    Causal,
    /// Causal, with keys at or beyond `window` backward positions masked.
    CausalWindow(usize),
}

/// Geometry of one cached attention step.
#[derive(Clone, Copy, Debug)]
pub struct CachedAttentionGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The first query position; a single call uses `count = 1`.
    pub position: usize,
    pub count: usize,
    pub mask: AttentionMask,
    pub scaling: f32,
}

/// Runs one query position against a key/value cache.
///
/// `keys` and `values` are `[(position + 1) * kv_heads * head_dim]`, row-major
/// by key position. `sinks` is one optional logit per query head; it joins the
/// softmax denominator and contributes no value. `bias` supplies the per-head
/// relative state, the `[d_rel, extent]` projection table, and `d_rel`; the
/// table is read only for `distance < extent`. `scores` is caller scratch of
/// at least the number of keys the mask lets through: `position + 1` under
/// [`AttentionMask::Causal`], the window under [`AttentionMask::CausalWindow`].
#[derive(Clone, Copy)]
pub struct CachedAttentionInputs<'a> {
    pub query: &'a [f32],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    pub sinks: Option<&'a [f32]>,
    /// Per-head relative state, the `[d_rel, extent]` table, and `d_rel`.
    pub bias: Option<(&'a [f32], &'a [f32], usize)>,
}

pub fn cached_attention(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
) -> Result<(), String> {
    cached_attention_heads_inner(out, inputs, scores, geometry, 0..geometry.heads, None)
}

/// Like [`cached_attention`], masking out any key position `k` where
/// `key_valid` is `Some` and `key_valid[k]` is `false` or `k >= key_valid.len()`
/// (its score becomes `-inf`). Passing `None` matches [`cached_attention`].
pub fn cached_attention_masked(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
    key_valid: Option<&[bool]>,
) -> Result<(), String> {
    cached_attention_heads_inner(out, inputs, scores, geometry, 0..geometry.heads, key_valid)
}

/// The same step over `heads` only.
///
/// `out` holds that range's rows, `heads.len() * head_dim` floats, while
/// `inputs` and `geometry` stay whole-model: a caller that splits the heads
/// across threads hands each worker its own output rows, its own score row and
/// its own range, and every worker reads the same keys, values, sinks and bias.
/// A [`CausalWindow`](AttentionMask::CausalWindow) layer only walks the keys
/// the window admits, so a sliding layer costs `window` per position rather
/// than `position + 1`.
pub fn cached_attention_heads(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
    heads: core::ops::Range<usize>,
) -> Result<(), String> {
    cached_attention_heads_inner(out, inputs, scores, geometry, heads, None)
}

/// Like [`cached_attention_heads`], masking out any key position `k` where
/// `key_valid` is `Some` and `key_valid[k]` is `false` or `k >= key_valid.len()`.
/// Passing `None` matches [`cached_attention_heads`].
pub fn cached_attention_heads_masked(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
    heads: core::ops::Range<usize>,
    key_valid: Option<&[bool]>,
) -> Result<(), String> {
    cached_attention_heads_inner(out, inputs, scores, geometry, heads, key_valid)
}

fn cached_attention_heads_inner(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
    heads: core::ops::Range<usize>,
    key_valid: Option<&[bool]>,
) -> Result<(), String> {
    let CachedAttentionInputs {
        query,
        keys,
        values,
        sinks,
        bias,
    } = inputs;
    let CachedAttentionGeometry {
        heads: total_heads,
        kv_heads,
        head_dim,
        position,
        count: _,
        mask,
        scaling,
    } = geometry;
    let first_head = heads.start;
    let range_heads = heads.end.saturating_sub(first_head);
    let key_count = position + 1;
    let stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: attention kv width overflows".to_string())?;
    let q_width = total_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: attention query width overflows".to_string())?;
    // The keys this step may read. A windowed mask drops everything at or
    // beyond `window` backward positions, so those keys are never scored: the
    // loop below starts at the first key the window admits.
    let first_key = match mask {
        AttentionMask::Causal => 0,
        AttentionMask::CausalWindow(window) => key_count.saturating_sub(window),
    };
    let window = key_count - first_key;
    if total_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || range_heads == 0
        || heads.end > total_heads
        || !total_heads.is_multiple_of(kv_heads)
        || query.len() < q_width
        || out.len() < range_heads * head_dim
        || keys.len() < key_count * stride
        || values.len() < key_count * stride
        || scores.len() < window
        || sinks.is_some_and(|sinks| sinks.len() < total_heads)
        || matches!(mask, AttentionMask::CausalWindow(0))
    {
        return Err(format!(
            "ops: cached attention shape mismatch: heads {total_heads}, heads \
             {}..{}, kv_heads {kv_heads}, head_dim {head_dim}, position \
             {position}, query {}, keys {}, values {}, scores {} for {window} \
             keys",
            heads.start,
            heads.end,
            query.len(),
            keys.len(),
            values.len(),
            scores.len()
        ));
    }
    let extent = match bias {
        Some((states, proj, d_rel)) => {
            if d_rel == 0
                || states.len() < total_heads * d_rel
                || proj.is_empty()
                || !proj.len().is_multiple_of(d_rel)
            {
                return Err(format!(
                    "ops: cached attention bias shape mismatch: d_rel {d_rel}, \
                     states {}, table {}",
                    states.len(),
                    proj.len()
                ));
            }
            Some((states, proj, d_rel, proj.len() / d_rel))
        }
        None => None,
    };
    let groups = total_heads / kv_heads;
    let scores = &mut scores[..window];
    for head in first_head..heads.end {
        let slot = head - first_head;
        let kv_head = head / groups;
        let q_head = &query[head * head_dim..(head + 1) * head_dim];
        for (offset, score) in scores.iter_mut().enumerate() {
            let key = first_key + offset;
            if key_valid.is_some_and(|valid| !valid.get(key).copied().unwrap_or(false)) {
                *score = f32::NEG_INFINITY;
                continue;
            }
            let distance = position - key;
            let key_head =
                &keys[key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
            let mut value = scaled_dot(q_head, key_head, scaling);
            if let Some((states, proj, d_rel, extent)) = extent
                && distance < extent
            {
                let state = &states[head * d_rel..(head + 1) * d_rel];
                let bias: f32 = state
                    .iter()
                    .enumerate()
                    .map(|(row, state)| state * proj[row * extent + distance])
                    .sum();
                value += bias;
            }
            *score = value;
        }
        attention_softmax(scores, sinks.map(|sinks| sinks[head]))?;
        let out_head = &mut out[slot * head_dim..(slot + 1) * head_dim];
        out_head.fill(0.0);
        for (offset, &weight) in scores.iter().enumerate() {
            if weight == 0.0 {
                continue;
            }
            let key = first_key + offset;
            let value_head =
                &values[key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
            // The mixture is an elementwise `out += weight * v` with no
            // reduction, so packing the lanes keeps every element's rounding.
            crate::add_scaled(out_head, value_head, weight);
        }
    }
    Ok(())
}

/// A batch of contiguous queries against one cache, positions `start..start+count`.
pub struct CachedAttentionBatch<'a> {
    /// `[count, heads * head_dim]`.
    pub queries: &'a [f32],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    /// `[count, heads]`.
    pub sinks: Option<&'a [f32]>,
    /// `[count, heads * d_rel]` states, the `[d_rel, extent]` table, and `d_rel`.
    pub bias: Option<(&'a [f32], &'a [f32], usize)>,
}

/// Runs `count` contiguous queries against one cache by reusing
/// [`cached_attention`] for each; every query's mask and bias are evaluated at
/// its own position.
pub fn cached_attention_multi(
    out: &mut [f32],
    batch: CachedAttentionBatch<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
) -> Result<(), String> {
    let CachedAttentionBatch {
        queries,
        keys,
        values,
        sinks,
        bias,
    } = batch;
    let count = geometry.count;
    let width = geometry
        .heads
        .checked_mul(geometry.head_dim)
        .ok_or_else(|| "ops: attention query width overflows".to_string())?;
    if count == 0
        || queries.len() < count * width
        || out.len() < count * width
        || sinks.is_some_and(|sinks| sinks.len() < count * geometry.heads)
        || bias.is_some_and(|(states, _, d_rel)| states.len() < count * geometry.heads * d_rel)
    {
        return Err(format!(
            "ops: cached attention batch shape mismatch: count {count}, width {width}, \
             queries {}, outputs {}, sinks {}",
            queries.len(),
            out.len(),
            sinks.map_or(0, |sinks| sinks.len())
        ));
    }
    for query in 0..count {
        let per_query = CachedAttentionGeometry {
            heads: geometry.heads,
            kv_heads: geometry.kv_heads,
            head_dim: geometry.head_dim,
            position: geometry.position + query,
            count: 1,
            mask: geometry.mask,
            scaling: geometry.scaling,
        };
        let sink_slice = sinks.map(|sinks| {
            let begin = query * geometry.heads;
            &sinks[begin..begin + geometry.heads]
        });
        let bias_slice = bias.map(|(states, table, d_rel)| {
            let begin = query * geometry.heads * d_rel;
            (&states[begin..begin + geometry.heads * d_rel], table, d_rel)
        });
        cached_attention(
            &mut out[query * width..(query + 1) * width],
            CachedAttentionInputs {
                query: &queries[query * width..(query + 1) * width],
                keys,
                values,
                sinks: sink_slice,
                bias: bias_slice,
            },
            scores,
            per_query,
        )?;
    }
    Ok(())
}

/// Geometry of one encoder attention pass.
#[derive(Clone, Copy, Debug)]
pub struct EncoderAttentionGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scaling: f32,
}

/// Queries, keys and values of one encoder attention segment.
pub struct EncoderAttentionInputs<'a> {
    /// `queries * heads * head_dim`, row-major by query position.
    pub query: &'a [f32],
    /// `keys * kv_heads * head_dim`, row-major by key position.
    pub keys: &'a [f32],
    /// Same shape and order as `keys`.
    pub values: &'a [f32],
}

/// Runs every query of one segment against every key of that segment.
///
/// This is the bidirectional encoder form: a query scores the whole segment in
/// both directions, and the segment boundary is the slice it is handed, so a
/// caller that keeps its queries and keys in one buffer splits them into
/// segments and calls this once per segment. `out` and `query` share their
/// shape; `scores` is caller scratch of at least `keys.len() / (kv_heads *
/// head_dim)` floats.
pub fn encoder_attention(
    out: &mut [f32],
    inputs: EncoderAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: EncoderAttentionGeometry,
) -> Result<(), String> {
    let EncoderAttentionInputs {
        query,
        keys,
        values,
    } = inputs;
    let EncoderAttentionGeometry {
        heads,
        kv_heads,
        head_dim,
        scaling,
    } = geometry;
    let stride = kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: attention kv width overflows".to_string())?;
    let q_width = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "ops: attention query width overflows".to_string())?;
    if heads == 0
        || kv_heads == 0
        || head_dim == 0
        || !heads.is_multiple_of(kv_heads)
        || query.is_empty()
        || !query.len().is_multiple_of(q_width)
        || out.len() < query.len()
        || keys.is_empty()
        || !keys.len().is_multiple_of(stride)
        || values.len() != keys.len()
        || scores.len() < keys.len() / stride
    {
        return Err(format!(
            "ops: encoder attention shape mismatch: heads {heads}, kv_heads \
             {kv_heads}, head_dim {head_dim}, query {}, keys {}, values {}, \
             scores {}",
            query.len(),
            keys.len(),
            values.len(),
            scores.len()
        ));
    }
    let key_count = keys.len() / stride;
    let query_count = query.len() / q_width;
    let groups = heads / kv_heads;
    let scores = &mut scores[..key_count];
    for head in 0..heads {
        let kv_head = head / groups;
        for query_index in 0..query_count {
            let q_base = query_index * q_width + head * head_dim;
            let q_head = &query[q_base..q_base + head_dim];
            for (key, score) in scores.iter_mut().enumerate() {
                let k_base = key * stride + kv_head * head_dim;
                *score = scaled_dot(q_head, &keys[k_base..k_base + head_dim], scaling);
            }
            attention_softmax(scores, None)?;
            let out_base = query_index * q_width + head * head_dim;
            let out_head = &mut out[out_base..out_base + head_dim];
            out_head.fill(0.0);
            for (key, &weight) in scores.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                let v_base = key * stride + kv_head * head_dim;
                for (slot, value) in out_head.iter_mut().zip(&values[v_base..v_base + head_dim]) {
                    *slot += weight * value;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_query_matches_separate_single_query_calls() {
        let a = [1.0f32, 0.0];
        let b = [0.0f32, 0.1];
        let q0 = [1.0f32, 0.0];
        let q1 = [0.0f32, 1.0];
        let q2 = [1.0f32, 1.0];
        let flat: Vec<f32> = a.iter().chain(&b).copied().collect();
        let mut normalised = vec![0.0f32; flat.len()];
        let mut outs = [vec![0.0f32; 2], vec![0.0f32; 2], vec![0.0f32; 2]];
        {
            let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            block_attention_residual_multi(
                &flat,
                2,
                &[&q0, &q1, &q2],
                1e-6,
                &mut normalised,
                &mut views,
            )
            .expect("multi");
        }
        for (index, query) in [&q0, &q1, &q2].into_iter().enumerate() {
            let mut single = [0.0f32; 2];
            block_attention_residual(&[&a, &b], query, 1e-6, &mut single).expect("single");
            assert_eq!(
                outs[index].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "query {index}"
            );
        }
    }

    #[test]
    fn block_residual_mixes_with_softmax_weights() {
        let a = [1.0f32, 0.0];
        let b = [0.0f32, 0.1];
        let query = [1.0f32, 0.0];
        let mut out = [0.0f32; 2];
        block_attention_residual(&[&a, &b], &query, 1e-6, &mut out).expect("residual");
        // The literals come from this code path with eps 1e-6: rms0([1,0]) and
        // rms0([0,0.1]) are sqrt(2)/sqrt(1+1e-6) rather than exactly sqrt(2),
        // which moves the score to 0.9999985. The idealised eps-free values
        // would be sqrt(2)*e/(e+1) = 1.034026 and sqrt(2)/(e+1) = 0.380396;
        // do not "correct" the literals to those, they break the test. These
        // numbers pin the 1/sqrt(hidden) scale, the softmax and the weighting.
        assert!((out[0] - 1.033_872).abs() < 1e-5, "{out:?}");
        assert!((out[1] - 0.380_303).abs() < 1e-5, "{out:?}");
    }

    fn one_head(position: usize, mask: AttentionMask) -> CachedAttentionGeometry {
        CachedAttentionGeometry {
            heads: 1,
            kv_heads: 1,
            head_dim: 1,
            position,
            count: 1,
            mask,
            scaling: 1.0,
        }
    }

    #[test]
    fn cached_attention_counts_the_sink_without_a_value() {
        let mut out = [0.0f32; 1];
        let mut scores = [0.0f32; 1];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &[0.0],
                values: &[2.0],
                sinks: Some(&[0.0]),
                bias: None,
            },
            &mut scores,
            one_head(0, AttentionMask::Causal),
        )
        .expect("attention");
        assert!((out[0] - 1.0).abs() < 1e-6, "{out:?}");
        let mut out = [0.0f32; 1];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &[0.0],
                values: &[2.0],
                sinks: None,
                bias: None,
            },
            &mut scores,
            one_head(0, AttentionMask::Causal),
        )
        .expect("attention");
        assert!((out[0] - 2.0).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn cached_attention_reads_the_bias_only_inside_the_extent() {
        // Two keys, distances 1 and 0; the table's second slot is read for
        // distance 0 only.
        let mut out = [0.0f32; 1];
        let mut scores = [0.0f32; 2];
        let states = [1.0f32];
        let proj = [20.0f32, 10.0];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &[0.0, 0.0],
                values: &[1.0, 100.0],
                sinks: None,
                bias: Some((&states, &proj, 1)),
            },
            &mut scores,
            one_head(1, AttentionMask::Causal),
        )
        .expect("attention");
        // Key 0 sits at distance 1 and carries value 1; key 1 at distance 0
        // carries value 100.
        let total = 10.0f32.exp() + 20.0f32.exp();
        let want = (10.0f32.exp() * 1.0 + 20.0f32.exp() * 100.0) / total;
        assert!((out[0] - want).abs() < 1e-4, "{out:?} want {want}");
        // A distance at the extent gets no bias.
        let short = [20.0f32];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &[0.0, 0.0],
                values: &[1.0, 100.0],
                sinks: None,
                bias: Some((&states, &short, 1)),
            },
            &mut scores,
            one_head(1, AttentionMask::Causal),
        )
        .expect("attention");
        let want = (short[0].exp() * 100.0 + 1.0) / (short[0].exp() + 1.0);
        assert!((out[0] - want).abs() < 1e-4, "{out:?} want {want}");
    }

    #[test]
    fn cached_attention_masks_keys_outside_the_window() {
        // Window 2 at position 3: only keys 2 and 3 contribute.
        let mut out = [0.0f32; 1];
        let mut scores = [0.0f32; 4];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &[0.0; 4],
                values: &[1.0, 10.0, 100.0, 1000.0],
                sinks: None,
                bias: None,
            },
            &mut scores,
            one_head(3, AttentionMask::CausalWindow(2)),
        )
        .expect("attention");
        assert!((out[0] - 550.0).abs() < 1e-4, "{out:?}");
    }

    /// A windowed step at `position >> window` reads `window` keys and no
    /// more: it succeeds with a score row exactly `window` long, and keys
    /// outside the window cannot reach the output.
    ///
    /// The count is the load-bearing assertion. The old loop walked
    /// `0..=position` and masked the surplus with `NEG_INFINITY`, so it needed
    /// a `position + 1` row and read every key.
    #[test]
    fn cached_attention_walks_only_the_window_at_long_context() {
        const POSITION: usize = 4096;
        const WINDOW: usize = 64;
        // Every key outside the window carries a value the window cannot
        // produce; the ones inside carry one it can.
        let out_of_window = f32::NAN;
        let values: Vec<f32> = (0..=POSITION)
            .map(|key| {
                if key + WINDOW > POSITION {
                    (key - (POSITION + 1 - WINDOW)) as f32
                } else {
                    out_of_window
                }
            })
            .collect();
        let mean_of_window = (0..WINDOW).sum::<usize>() as f32 / WINDOW as f32;
        let keys = vec![0.0f32; POSITION + 1];
        // Exactly the window's worth of score row, so a wider walk would have
        // nowhere to write.
        let mut scores = [0.0f32; WINDOW];
        let mut out = [0.0f32; 1];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &keys,
                values: &values,
                sinks: None,
                bias: None,
            },
            &mut scores,
            one_head(POSITION, AttentionMask::CausalWindow(WINDOW)),
        )
        .expect("windowed attention");
        assert!(
            (out[0] - mean_of_window).abs() < 1e-3,
            "{} want {mean_of_window}",
            out[0]
        );

        // The same cache under `Causal` reaches the NaN keys, so the test above
        // passes because they were skipped, not because they are unreachable.
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[0.0],
                keys: &keys,
                values: &values,
                sinks: None,
                bias: None,
            },
            &mut vec![0.0f32; POSITION + 1],
            one_head(POSITION, AttentionMask::Causal),
        )
        .expect("causal attention");
        assert!(out[0].is_nan(), "causal walk missed the NaN keys: {out:?}");
    }

    #[test]
    fn cached_attention_shares_keys_across_query_groups() {
        // Two query heads read one kv head; with a single key the softmax
        // weight is one, so both outputs are the shared value.
        let geometry = CachedAttentionGeometry {
            heads: 2,
            kv_heads: 1,
            head_dim: 1,
            position: 0,
            count: 1,
            mask: AttentionMask::Causal,
            scaling: 1.0,
        };
        let mut out = [0.0f32; 2];
        let mut scores = [0.0f32; 1];
        cached_attention(
            &mut out,
            CachedAttentionInputs {
                query: &[2.0, 3.0],
                keys: &[1.0],
                values: &[7.0],
                sinks: None,
                bias: None,
            },
            &mut scores,
            geometry,
        )
        .expect("attention");
        assert!((out[0] - 7.0).abs() < 1e-4, "{out:?}");
        assert!((out[1] - 7.0).abs() < 1e-4, "{out:?}");
    }

    #[test]
    fn cached_attention_multi_matches_individual_queries() {
        // Three queries over four keys, a window of three and a distance bias.
        let geometry = |position: usize, count: usize| CachedAttentionGeometry {
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            position,
            count,
            mask: AttentionMask::CausalWindow(3),
            scaling: 0.5,
        };
        let queries = [0.1f32, 0.2, 0.3, -0.1, -0.2, 0.4];
        let keys: Vec<f32> = (0..8).map(|index| index as f32 * 0.1 - 0.3).collect();
        let values: Vec<f32> = (0..8).map(|index| index as f32 * 0.2 + 0.1).collect();
        let sinks = [0.5f32, -0.2, 0.0];
        let states = [0.3f32, -0.4, 0.7];
        let table = [1.0f32, 2.0, 3.0, 4.0];
        let mut multi_out = [0.0f32; 6];
        let mut scores = [0.0f32; 8];
        cached_attention_multi(
            &mut multi_out,
            CachedAttentionBatch {
                queries: &queries,
                keys: &keys,
                values: &values,
                sinks: Some(&sinks),
                bias: Some((&states, &table, 1)),
            },
            &mut scores,
            geometry(0, 3),
        )
        .expect("multi");
        for query in 0..3 {
            let mut single = [0.0f32; 2];
            cached_attention(
                &mut single,
                CachedAttentionInputs {
                    query: &queries[query * 2..(query + 1) * 2],
                    keys: &keys,
                    values: &values,
                    sinks: Some(&sinks[query..query + 1]),
                    bias: Some((&states[query..query + 1], &table, 1)),
                },
                &mut scores,
                geometry(query, 1),
            )
            .expect("single");
            assert_eq!(&multi_out[query * 2..(query + 1) * 2], &single);
        }
    }

    fn one_segment(heads: usize, kv_heads: usize, head_dim: usize) -> EncoderAttentionGeometry {
        EncoderAttentionGeometry {
            heads,
            kv_heads,
            head_dim,
            scaling: 1.0 / (head_dim as f32).sqrt(),
        }
    }

    #[test]
    fn encoder_attention_scores_in_both_directions() {
        // One head of width one; the query and both keys score zero, so each
        // query mixes both values. A causal query at position 0 would keep only
        // the first.
        let mut out = [0.0f32; 2];
        let mut scores = [0.0f32; 2];
        encoder_attention(
            &mut out,
            EncoderAttentionInputs {
                query: &[0.0, 0.0],
                keys: &[0.0, 0.0],
                values: &[1.0, 3.0],
            },
            &mut scores,
            one_segment(1, 1, 1),
        )
        .expect("attention");
        assert!((out[0] - 2.0).abs() < 1e-6, "{out:?}");
        assert!((out[1] - 2.0).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn encoder_attention_matches_a_scalar_reference_over_one_segment() {
        // Two query heads read one kv head, three queries, three keys: the
        // reference below is the definition, with the head grouping, the scaled
        // dot, the softmax and the value mixing written out.
        const HEADS: usize = 2;
        const KV_HEADS: usize = 1;
        const HEAD_DIM: usize = 2;
        const ROWS: usize = 3;
        let stride = KV_HEADS * HEAD_DIM;
        let query: Vec<f32> = (0..ROWS * HEADS * HEAD_DIM)
            .map(|i| 0.3 * (i as f32) - 1.0)
            .collect();
        let keys: Vec<f32> = (0..ROWS * stride).map(|i| 0.7 - 0.2 * (i as f32)).collect();
        let values: Vec<f32> = (0..ROWS * stride).map(|i| 1.0 + i as f32).collect();
        let geometry = one_segment(HEADS, KV_HEADS, HEAD_DIM);
        let scaling = geometry.scaling;

        let mut out = vec![0.0f32; query.len()];
        let mut scores = [0.0f32; ROWS];
        encoder_attention(
            &mut out,
            EncoderAttentionInputs {
                query: &query,
                keys: &keys,
                values: &values,
            },
            &mut scores,
            geometry,
        )
        .expect("attention");

        let mut want = vec![0.0f32; query.len()];
        for row in 0..ROWS {
            for head in 0..HEADS {
                let kv_head = head * KV_HEADS / HEADS;
                let q_base = row * HEADS * HEAD_DIM + head * HEAD_DIM;
                let mut logits = [0.0f64; ROWS];
                for (key, logit) in logits.iter_mut().enumerate() {
                    let k_base = key * stride + kv_head * HEAD_DIM;
                    let dot: f64 = (0..HEAD_DIM)
                        .map(|d| query[q_base + d] as f64 * keys[k_base + d] as f64)
                        .sum();
                    *logit = dot * scaling as f64;
                }
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = logits.iter().map(|logit| (logit - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..HEAD_DIM {
                    let mixed: f64 = (0..ROWS)
                        .map(|key| {
                            weights[key] / total
                                * values[key * stride + kv_head * HEAD_DIM + d] as f64
                        })
                        .sum();
                    want[q_base + d] = mixed as f32;
                }
            }
        }
        let moved = out
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved < 1e-6,
            "max|diff| {moved:e}: got {out:?}, want {want:?}"
        );
    }

    #[test]
    fn cached_attention_masked_none_and_all_valid_match_unmasked() {
        let geometry = CachedAttentionGeometry {
            heads: 2,
            kv_heads: 1,
            head_dim: 2,
            position: 3,
            count: 1,
            mask: AttentionMask::Causal,
            scaling: 0.5,
        };
        let query = [0.2f32, -0.3, 0.4, 0.1];
        let keys = [0.1f32, 0.5, -0.4, 0.2, 0.3, -0.1, 0.6, 0.2];
        let values = [1.0f32, 2.0, -1.0, 0.5, 0.25, -0.75, 3.0, -2.0];
        let sinks = [0.2f32, -0.1];
        let inputs = CachedAttentionInputs {
            query: &query,
            keys: &keys,
            values: &values,
            sinks: Some(&sinks),
            bias: None,
        };
        let mut unmasked = [0.0f32; 4];
        let mut none_masked = [0.0f32; 4];
        let mut all_valid = [0.0f32; 4];
        let mut scores = [0.0f32; 4];

        cached_attention(&mut unmasked, inputs, &mut scores, geometry).expect("unmasked");
        cached_attention_masked(&mut none_masked, inputs, &mut scores, geometry, None)
            .expect("none");
        cached_attention_masked(
            &mut all_valid,
            inputs,
            &mut scores,
            geometry,
            Some(&[true, true, true, true]),
        )
        .expect("all valid");

        let unmasked_bits: Vec<u32> = unmasked.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            none_masked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            unmasked_bits
        );
        assert_eq!(
            all_valid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            unmasked_bits
        );
    }

    #[test]
    fn cached_attention_masked_excludes_invalid_keys_and_matches_head_split() {
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HEAD_DIM: usize = 2;
        const POSITION: usize = 4;
        const WINDOW: usize = 4; // admits keys 1..=4
        let stride = KV_HEADS * HEAD_DIM;
        let query: Vec<f32> = (0..HEADS * HEAD_DIM)
            .map(|i| 0.25 * i as f32 - 0.6)
            .collect();
        let keys: Vec<f32> = (0..(POSITION + 1) * stride)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();
        let values: Vec<f32> = (0..(POSITION + 1) * stride)
            .map(|i| (i as f32) * 0.15 - 1.0)
            .collect();
        let sinks = [0.1f32, -0.3, 0.4, -0.2];
        let states = [0.2f32, -0.1, 0.3, 0.5];
        let table = [0.1f32, -0.2, 0.3, -0.4, 0.5];
        let key_valid = [true, false, true, false, true];
        let geometry = CachedAttentionGeometry {
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            position: POSITION,
            count: 1,
            mask: AttentionMask::CausalWindow(WINDOW),
            scaling: 0.5,
        };
        let inputs = CachedAttentionInputs {
            query: &query,
            keys: &keys,
            values: &values,
            sinks: Some(&sinks),
            bias: Some((&states, &table, 1)),
        };

        let mut masked = [0.0f32; HEADS * HEAD_DIM];
        let mut unmasked = [0.0f32; HEADS * HEAD_DIM];
        let mut scores = [0.0f32; WINDOW];
        cached_attention_masked(&mut masked, inputs, &mut scores, geometry, Some(&key_valid))
            .expect("masked");
        cached_attention(&mut unmasked, inputs, &mut scores, geometry).expect("unmasked");

        // Scalar reference over only the valid keys inside the window (keys 2 and 4).
        let mut want = [0.0f32; HEADS * HEAD_DIM];
        let groups = HEADS / KV_HEADS;
        let valid_keys = [2usize, 4usize];
        for head in 0..HEADS {
            let kv_head = head / groups;
            let q = &query[head * HEAD_DIM..(head + 1) * HEAD_DIM];
            let mut logits = Vec::with_capacity(valid_keys.len());
            for &k in &valid_keys {
                let k_slice =
                    &keys[k * stride + kv_head * HEAD_DIM..k * stride + (kv_head + 1) * HEAD_DIM];
                let dot: f64 = q
                    .iter()
                    .zip(k_slice)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let dist = POSITION - k;
                let bias = states[head] as f64 * table[dist] as f64;
                logits.push(dot * geometry.scaling as f64 + bias);
            }
            let max = logits.iter().copied().fold(sinks[head] as f64, f64::max);
            let mut denom = (sinks[head] as f64 - max).exp();
            let weights: Vec<f64> = logits
                .iter()
                .map(|&l| {
                    let w = (l - max).exp();
                    denom += w;
                    w
                })
                .collect();
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for (&k, &w) in valid_keys.iter().zip(&weights) {
                    acc += (w / denom) * values[k * stride + kv_head * HEAD_DIM + d] as f64;
                }
                want[head * HEAD_DIM + d] = acc as f32;
            }
        }

        let max_err = masked
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let wrong_err = unmasked
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-6 && wrong_err > 1e-2,
            "masked residual {max_err:e}, unmasked error {wrong_err:e}"
        );

        // Head-sliced masked attention must match the full call bit-for-bit.
        let mut split = [0.0f32; HEADS * HEAD_DIM];
        cached_attention_heads_masked(
            &mut split[..2 * HEAD_DIM],
            inputs,
            &mut scores,
            geometry,
            0..2,
            Some(&key_valid),
        )
        .expect("heads 0..2");
        cached_attention_heads_masked(
            &mut split[2 * HEAD_DIM..],
            inputs,
            &mut scores,
            geometry,
            2..4,
            Some(&key_valid),
        )
        .expect("heads 2..4");
        assert_eq!(
            split.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            masked.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn cached_attention_masked_all_invalid_handles_sink_presence() {
        let geometry = CachedAttentionGeometry {
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            position: 1,
            count: 1,
            mask: AttentionMask::Causal,
            scaling: 0.5,
        };
        let query = [1.0f32, 0.0];
        let keys = [1.0f32, 0.0, 0.0, 1.0];
        let values = [3.0f32, 4.0, 5.0, 6.0];
        let mut out = [9.0f32; 2];
        let mut scores = [0.0f32; 2];

        // Without a sink, masking every key yields an empty denominator and errors.
        let err = cached_attention_masked(
            &mut out,
            CachedAttentionInputs {
                query: &query,
                keys: &keys,
                values: &values,
                sinks: None,
                bias: None,
            },
            &mut scores,
            geometry,
            Some(&[false, false]),
        );
        assert!(
            err.is_err(),
            "expected error when all keys are masked without sink"
        );

        // With a sink, all softmax mass goes to the sink and the value mixture is zero.
        let sinks = [0.0f32];
        cached_attention_masked(
            &mut out,
            CachedAttentionInputs {
                query: &query,
                keys: &keys,
                values: &values,
                sinks: Some(&sinks),
                bias: None,
            },
            &mut scores,
            geometry,
            Some(&[false, false]),
        )
        .expect("sink absorbs all mass");
        assert_eq!(out, [0.0, 0.0]);
    }
}
