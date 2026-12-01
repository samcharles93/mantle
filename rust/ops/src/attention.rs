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
}
