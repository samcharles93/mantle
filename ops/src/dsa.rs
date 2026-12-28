//! Weighted multi-query index selection over a causal prefix.

/// Score every index key by the signed, scaled sum of rectified head dots.
/// `queries` is `[heads, dim]`, `weights` is `[heads]`, and `keys` includes
/// the current position. The output slice's length is the top-k budget.
/// Returns the number of selected positions, in ascending cache order.
pub fn select(
    queries: &[f32],
    weights: &[f32],
    keys: &[f32],
    positions: &mut [usize],
    scratch: &mut [(f32, usize)],
) -> Result<usize, String> {
    let heads = weights.len();
    if heads == 0 || queries.is_empty() || !queries.len().is_multiple_of(heads) {
        return Err("ops: DSA query shape mismatch".into());
    }
    let dim = queries.len() / heads;
    if positions.is_empty() || keys.is_empty() || !keys.len().is_multiple_of(dim) {
        return Err("ops: DSA needs a nonzero budget and complete key rows".into());
    }
    let rows = keys.len() / dim;
    if rows <= positions.len() {
        for (i, pos) in positions[..rows].iter_mut().enumerate() {
            *pos = i;
        }
        return Ok(rows);
    }
    let scores = scratch
        .get_mut(..rows)
        .ok_or_else(|| "ops: DSA scratch shorter than the key prefix".to_string())?;
    let scale = (1.0 / (queries.len() as f64).sqrt()) as f32;
    for (pos, (key, entry)) in keys.chunks_exact(dim).zip(scores.iter_mut()).enumerate() {
        let mut score = 0.0;
        for (q, &weight) in queries.chunks_exact(dim).zip(weights) {
            score += crate::dot(q, key).max(0.0) * (weight * scale);
        }
        *entry = (score, pos);
    }
    // Resolve ties by position so selection is independent of the partition.
    scores.select_nth_unstable_by(positions.len(), |a, b| {
        b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
    });
    for (out, &(_, pos)) in positions.iter_mut().zip(scores.iter()) {
        *out = pos;
    }
    positions.sort_unstable();
    Ok(positions.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_weights_apply_after_rectification_and_the_current_key_can_lose() {
        let q = [1.0, 0.0, 0.0, 1.0];
        let keys = [2.0, -5.0, 1.0, 0.0, 3.0, 1.0, 3.0, 1.0, -1.0, 9.0];
        let mut pos = [0; 2];
        let mut scratch = [(0.0, 0); 5];
        select(&q, &[2.0, -1.0], &keys, &mut pos, &mut scratch).unwrap();
        assert_eq!(pos, [2, 3]);
        let expected = [2.0, 1.0, 2.5, 2.5, -4.5];
        let error = |scores: &[(f32, usize)]| {
            scores
                .iter()
                .map(|&(s, i)| (s - expected[i]).abs())
                .fold(0.0, f32::max)
        };
        let correct = error(&scratch);
        select(&q, &[2.0, 1.0], &keys, &mut pos, &mut scratch).unwrap();
        let wrong = error(&scratch);
        eprintln!("DSA: max score error {correct:e}, unsigned weights {wrong:e}");
        assert!(correct < 1e-6 && wrong > 1.0);
        assert_eq!(pos, [2, 4]);
    }

    #[test]
    fn dense_prefix_needs_no_scores_and_ragged_keys_are_refused() {
        let mut pos = [usize::MAX; 3];
        let q = [2.0, 3.0];
        assert_eq!(select(&q, &[1.0], &[0.0; 4], &mut pos, &mut []).unwrap(), 2);
        assert_eq!(pos, [0, 1, usize::MAX]);
        assert!(select(&q, &[1.0], &[0.0; 3], &mut pos, &mut []).is_err());
        assert!(select(&q, &[1.0], &[0.0; 8], &mut pos, &mut []).is_err());
    }
}
