//! Query-selected attention: an indexer picks which cached positions an
//! attention layer reads.
//!
//! Every position's raw indexer key joins a block of `compress_ratio`
//! tokens; a completed block is averaged, normalised, and rotated at its
//! first position into one compressed key. A query scores the complete
//! blocks by the sum over its heads of the positive part of the dot product,
//! keeps the `budget / compress_ratio` best, and also reads the tokens of
//! the incomplete block. While the budget covers every complete block, that
//! is every position and attention stays dense.

use super::{ForwardError, apply_rope_checked, head_norm, matvec, shape_error};
use crate::kv::AttnCache;
use crate::runtime::QsaIndexer;

/// Advances the indexer by position `pos`, whose attention input is `x`.
/// Returns `true` with `indexer.selection` filled and the selected rows of
/// `cache` gathered into `indexer.selected` when attention must read a
/// subset; `false`, with an empty selection, when it reads every position.
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    indexer: &mut QsaIndexer,
    cache: &AttnCache,
    x: &[f32],
    pos: usize,
    eps: f32,
    rope: (&[f64], f32),
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<bool, ForwardError> {
    let heads = indexer.heads;
    let dim = indexer.head_dim;
    let ratio = indexer.compress_ratio;
    let (inv_freq, rope_scale) = rope;
    let mut tmp = vec![0.0f32; dim];
    let mut qk = vec![0.0f32; (heads + 1) * dim];
    matvec(&mut qk, &indexer.qk_proj, x, quant_q16, quant_scales)?;
    let (q, k) = qk.split_at_mut(heads * dim);
    head_norm(q, &indexer.q_norm, dim, heads, eps, &mut tmp)?;
    if !inv_freq.is_empty() {
        apply_rope_checked(q, heads, dim, pos, inv_freq, rope_scale)?;
    }

    let slot = pos % ratio;
    indexer.tail[slot * dim..(slot + 1) * dim].copy_from_slice(k);
    if slot + 1 == ratio {
        let mut key = vec![0.0f32; dim];
        for row in indexer.tail.chunks_exact(dim) {
            for (sum, &value) in key.iter_mut().zip(row) {
                *sum += value;
            }
        }
        for value in &mut key {
            *value /= ratio as f32;
        }
        head_norm(&mut key, &indexer.k_norm, dim, 1, eps, &mut tmp)?;
        if !inv_freq.is_empty() {
            apply_rope_checked(&mut key, 1, dim, pos + 1 - ratio, inv_freq, rope_scale)?;
        }
        indexer.blocks.extend_from_slice(&key);
    }

    indexer.selection.clear();
    let complete = (pos + 1) / ratio;
    let keep = indexer.budget / ratio;
    if complete <= keep {
        return Ok(false);
    }
    let norm = (dim as f32).sqrt();
    let mut scored: Vec<(f32, usize)> = indexer
        .blocks
        .chunks_exact(dim)
        .take(complete)
        .enumerate()
        .map(|(block, key)| {
            let score: f32 = q
                .chunks_exact(dim)
                .map(|head| {
                    let dot: f32 = head.iter().zip(key).map(|(a, b)| a * b).sum();
                    dot.max(0.0)
                })
                .sum();
            (score / norm, block)
        })
        .collect();
    // Ties go to the earlier block, so the choice is deterministic.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut kept: Vec<usize> = scored[..keep].iter().map(|&(_, block)| block).collect();
    kept.sort_unstable();
    for block in kept {
        indexer.selection.extend(block * ratio..(block + 1) * ratio);
    }
    indexer.selection.extend(complete * ratio..=pos);

    let cache_len = cache.cache_len();
    if pos >= cache_len {
        return Err(shape_error(
            "qsa selection",
            format!(
                "position {pos} is past a cache of {cache_len}; selected rows were overwritten"
            ),
        ));
    }
    let capacity = keep * ratio + ratio - 1;
    let fits = indexer.selected.as_ref().is_some_and(|selected| {
        selected.dtype() == cache.dtype()
            && selected.kv_stride() == cache.kv_stride()
            && selected.cache_len() >= capacity
    });
    if !fits {
        indexer.selected = Some(AttnCache::new(cache.dtype(), cache.kv_stride(), capacity));
    }
    let selected = indexer.selected.as_mut().expect("created when missing");
    cache
        .gather(&indexer.selection, selected)
        .map_err(|message| shape_error("qsa selection", message))?;
    Ok(true)
}
