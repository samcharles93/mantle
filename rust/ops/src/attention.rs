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

/// Which keys a query may attend to.
///
/// The vision tower's bidirectional per-frame segment mask is a further mode
/// on this enum when it moves onto this op; it is not an encoder mode today.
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
    /// The query position; the cache holds `position + 1` keys.
    pub position: usize,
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
/// at least `position + 1` floats.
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
    let CachedAttentionInputs {
        query,
        keys,
        values,
        sinks,
        bias,
    } = inputs;
    let CachedAttentionGeometry {
        heads,
        kv_heads,
        head_dim,
        position,
        mask,
        scaling,
    } = geometry;
    let key_count = position + 1;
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
        || query.len() < q_width
        || out.len() < q_width
        || keys.len() < key_count * stride
        || values.len() < key_count * stride
        || scores.len() < key_count
        || sinks.is_some_and(|sinks| sinks.len() < heads)
        || matches!(mask, AttentionMask::CausalWindow(0))
    {
        return Err(format!(
            "ops: cached attention shape mismatch: heads {heads}, kv_heads \
             {kv_heads}, head_dim {head_dim}, position {position}, query {}, \
             keys {}, values {}, scores {}",
            query.len(),
            keys.len(),
            values.len(),
            scores.len()
        ));
    }
    let extent = match bias {
        Some((states, proj, d_rel)) => {
            if d_rel == 0
                || states.len() < heads * d_rel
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
    let groups = heads / kv_heads;
    let scores = &mut scores[..key_count];
    for head in 0..heads {
        let kv_head = head / groups;
        let q_head = &query[head * head_dim..(head + 1) * head_dim];
        let sink = sinks.map(|sinks| sinks[head]);
        let mut max = sink.unwrap_or(f32::NEG_INFINITY);
        for (key, score) in scores.iter_mut().enumerate() {
            let distance = position - key;
            if let AttentionMask::CausalWindow(window) = mask
                && distance >= window
            {
                *score = f32::NEG_INFINITY;
                continue;
            }
            let key_head =
                &keys[key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
            let dot: f32 = q_head.iter().zip(key_head).map(|(a, b)| a * b).sum();
            let mut value = dot * scaling;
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
            max = max.max(value);
        }
        let mut denom = sink.map_or(0.0, |sink| (sink - max).exp());
        for &score in scores.iter() {
            denom += (score - max).exp();
        }
        if denom == 0.0 || !denom.is_finite() {
            return Err("ops: cached attention softmax is not finite".into());
        }
        let inv = 1.0 / denom;
        let out_head = &mut out[head * head_dim..(head + 1) * head_dim];
        out_head.fill(0.0);
        for (key, &score) in scores.iter().enumerate() {
            let weight = (score - max).exp() * inv;
            if weight == 0.0 {
                continue;
            }
            let value_head =
                &values[key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
            for (slot, value) in out_head.iter_mut().zip(value_head) {
                *slot += weight * value;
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

    #[test]
    fn cached_attention_shares_keys_across_query_groups() {
        // Two query heads read one kv head; with a single key the softmax
        // weight is one, so both outputs are the shared value.
        let geometry = CachedAttentionGeometry {
            heads: 2,
            kv_heads: 1,
            head_dim: 1,
            position: 0,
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
}
