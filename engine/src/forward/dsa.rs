//! Single-token sparse MQA over a full-prefix KV cache. The indexer uses its
//! own projected keys, independent of the keys used for attention.

use super::{ForwardError, matvec, run_attention, shape_error};
use crate::kv::AttnCache;
use crate::runtime::Weight;
use mantle_ops::{dsa, layer_norm};

/// Logical index projections. Query LayerNorm precedes its projection, key
/// LayerNorm follows it, and the head weights see the unmodified mixer input.
pub struct Indexer<'a> {
    pub q_proj: &'a Weight,
    pub k_proj: &'a Weight,
    pub weights_proj: &'a Weight,
    pub q_norm: (&'a [f32], &'a [f32]),
    pub k_norm: (&'a [f32], &'a [f32]),
    pub eps: f32,
    pub top_k: usize,
}

/// Per-layer index keys in f32, plus reusable projection and gather buffers.
#[derive(Default)]
pub struct IndexState {
    keys: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    weights: Vec<f32>,
    ranks: Vec<(f32, usize)>,
    positions: Vec<usize>,
    selected: Option<AttnCache>,
    scores: Vec<f32>,
    q16: Vec<i16>,
    scales: Vec<f32>,
}

impl Indexer<'_> {
    /// Index position `pos` after the caller has stored its attention K/V.
    /// `query` contains all the main projection's query heads. Replaying a
    /// position truncates the index history; skipping a position is an error.
    pub fn attend(
        &self,
        state: &mut IndexState,
        pos: usize,
        input: &[f32],
        query: &[f32],
        cache: &AttnCache,
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        let hidden = input.len();
        let heads = self.weights_proj.rows();
        let dim = self.k_proj.rows();
        let width = cache.kv_stride();
        if hidden == 0
            || dim == 0
            || heads == 0
            || self.top_k == 0
            || width == 0
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || self.q_proj.cols() != hidden
            || self.k_proj.cols() != hidden
            || self.weights_proj.cols() != hidden
            || heads.checked_mul(dim) != Some(self.q_proj.rows())
            || self.q_norm.0.len() != hidden
            || self.q_norm.1.len() != hidden
            || self.k_norm.0.len() != dim
            || self.k_norm.1.len() != dim
            || query.is_empty()
            || !query.len().is_multiple_of(width)
            || out.len() != query.len()
            || pos >= cache.cap()
            || pos >= cache.cache_len()
            || pos > state.keys.len() / dim
        {
            return Err(shape_error(
                "DSA",
                "invalid projections, query width or cache position",
            ));
        }
        let rows = pos + 1;
        let end = rows
            .checked_mul(dim)
            .ok_or_else(|| shape_error("DSA", "key size overflow"))?;
        let blocks = hidden.div_ceil(32);
        state.q16.resize(blocks * 32, 0);
        state.scales.resize(blocks, 0.0);
        state.k.resize(dim, 0.0);
        matvec(
            &mut state.k,
            self.k_proj,
            input,
            &mut state.q16,
            &mut state.scales,
        )?;
        state.keys.resize(end, 0.0);
        layer_norm(
            &state.k,
            &mut state.keys[end - dim..],
            self.k_norm.0,
            self.k_norm.1,
            self.eps,
        );

        let count = rows.min(self.top_k);
        let selected = if count == rows {
            cache
        } else {
            state.normed.resize(hidden, 0.0);
            state.q.resize(self.q_proj.rows(), 0.0);
            state.weights.resize(heads, 0.0);
            layer_norm(
                input,
                &mut state.normed,
                self.q_norm.0,
                self.q_norm.1,
                self.eps,
            );
            matvec(
                &mut state.q,
                self.q_proj,
                &state.normed,
                &mut state.q16,
                &mut state.scales,
            )?;
            matvec(
                &mut state.weights,
                self.weights_proj,
                input,
                &mut state.q16,
                &mut state.scales,
            )?;
            state.positions.resize(count, 0);
            state.ranks.resize(rows, (0.0, 0));
            dsa::select(
                &state.q,
                &state.weights,
                &state.keys,
                &mut state.positions,
                &mut state.ranks,
            )
            .map_err(|e| shape_error("DSA selection", e))?;
            let gathered = state
                .selected
                .get_or_insert_with(|| AttnCache::new(cache.dtype(), width, count));
            cache
                .gather(&state.positions, gathered)
                .map_err(|e| shape_error("DSA gather", e))?;
            gathered
        };
        state.scores.resize(count, 0.0);
        run_attention(
            selected,
            query,
            out,
            &mut state.scores,
            count - 1,
            0,
            width,
            query.len() / width,
            1,
            (1.0 / (width as f64).sqrt()) as f32,
            0.0,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::KvDtype;
    use crate::model::Mat;
    use mantle_testkit::max_abs_diff;

    #[test]
    fn indexer_uses_dense_prefix_then_gathers_only_selected_keys_and_values() {
        let matrix = |values: &[f32]| Weight::Dense {
            name: "indexer".into(),
            mat: Mat::from_owned(
                values.len() / 2,
                2,
                mcf::DType::F32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .unwrap(),
        };
        let mut indexer = Indexer {
            q_proj: &matrix(&[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0]),
            k_proj: &matrix(&[1.0, 0.0, 0.0, 1.0]),
            weights_proj: &matrix(&[0.0, 1.0, 0.0, -1.0]),
            q_norm: (&[1.0; 2], &[3.0, 0.0]),
            k_norm: (&[1.0; 2], &[0.0; 2]),
            eps: 1e-6,
            top_k: 2,
        };
        let mut cache = AttnCache::new(KvDtype::F32, 2, 3);
        cache.ensure_pos(2);
        cache.store(0, &[0.0; 2], &[2.0, 0.0]);
        cache.store(1, &[3.0f32.ln() * 2.0f32.sqrt(), 0.0], &[0.0, 2.0]);
        cache.store(2, &[4.0; 2], &[9.0; 2]);
        let mut state = IndexState::default();
        let mut out = [0.0; 4];
        let q = [0.0, 0.0, 1.0, 0.0];
        assert!(
            indexer
                .attend(&mut state, 1, &[1.0; 2], &q, &cache, &mut out)
                .is_err()
        );
        let expected = [1.0, 1.0, 0.5, 1.5];
        for (pos, x) in [[1.0, -1.0], [2.0, 0.0], [0.0, 1.0]]
            .into_iter()
            .enumerate()
        {
            indexer
                .attend(&mut state, pos, &x, &q, &cache, &mut out)
                .unwrap();
            if pos == 1 {
                assert!(max_abs_diff(&out, &expected) < 1e-5);
            }
        }
        assert_eq!(state.positions, [0, 1]);
        let error = max_abs_diff(&out, &expected);
        indexer.q_norm.1 = &[0.0; 2];
        indexer
            .attend(&mut state, 2, &[0.0, 1.0], &q, &cache, &mut out)
            .unwrap();
        let wrong = max_abs_diff(&out, &expected);
        eprintln!("sparse MQA: max error {error:e}, no query norm bias {wrong:e}");
        assert!(error < 1e-5 && wrong > 1.0);
    }
}
