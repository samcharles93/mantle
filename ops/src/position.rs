//! Positional scaling and the hidden-states-conditioned relative-position bias.
//!
//! `log_scale_positions` is the reference's `Inkling2LogScale`
//! (`modeling_inkling2.py:163-178`): a per-position factor that stays at 1
//! until the position reaches `floor`, then grows logarithmically.
//! `relative_position_bias` is `Inkling2RelativePositionBias`
//! (`modeling_inkling2.py:197-228`): each head's state vector contracts with a
//! `[d_rel, extent]` table at the key's backward distance, with out-of-range
//! distances zeroed. Both are generic to attention stacks with relative bias.

/// Per-position log scaling: `x * (1 + alpha * ln(max((position + 1) / floor, 1)))`.
///
/// `positions` holds the absolute position id of each `width`-wide row.
pub fn log_scale_positions(
    dst: &mut [f32],
    src: &[f32],
    width: usize,
    positions: &[usize],
    alpha: f32,
    floor: usize,
) -> Result<(), String> {
    if width == 0 || src.len() != dst.len() || floor == 0 || src.len() != width * positions.len() {
        return Err(format!(
            "ops: log scale shape mismatch: {} values into {}, width {width}, \
             {} positions, floor {floor}",
            src.len(),
            dst.len(),
            positions.len()
        ));
    }
    for ((row, position), src_row) in dst
        .chunks_exact_mut(width)
        .zip(positions)
        .zip(src.chunks_exact(width))
    {
        let ratio = ((position + 1) as f32 / floor as f32).max(1.0);
        let scale = 1.0 + alpha * ratio.ln();
        for (slot, value) in row.iter_mut().zip(src_row) {
            *slot = value * scale;
        }
    }
    Ok(())
}

/// Shape of one relative-bias contraction, grouped so the primitive keeps a
/// readable argument list.
#[derive(Clone, Copy, Debug)]
pub struct RelativeBiasGeometry {
    pub heads: usize,
    pub seq: usize,
    pub kv_len: usize,
    pub d_rel: usize,
}

/// The hidden-states-conditioned relative-position bias.
///
/// `states` is flat `[seq, heads, d_rel]`, `proj` is the `[d_rel, extent]`
/// table flattened, and `distances` is flat `[seq, kv_len]` holding
/// `query position - key position`. The table width is `proj.len() / d_rel`.
/// Entries whose distance is negative or at least the extent are exactly zero
/// and are never used to index the table; `dst` is `[heads, seq, kv_len]`.
pub fn relative_position_bias(
    dst: &mut [f32],
    states: &[f32],
    proj: &[f32],
    geometry: RelativeBiasGeometry,
    distances: &[i64],
) -> Result<(), String> {
    let RelativeBiasGeometry {
        heads,
        seq,
        kv_len,
        d_rel,
    } = geometry;
    if d_rel == 0 || !proj.len().is_multiple_of(d_rel) {
        return Err(format!(
            "ops: relative bias table has {} values for d_rel {d_rel}",
            proj.len()
        ));
    }
    let extent = proj.len() / d_rel;
    if heads == 0
        || states.len() != seq * heads * d_rel
        || distances.len() != seq * kv_len
        || dst.len() != heads * seq * kv_len
    {
        return Err(format!(
            "ops: relative bias shape mismatch: states {}, table {} values, \
             {} distances, {} outputs",
            states.len(),
            proj.len(),
            distances.len(),
            dst.len()
        ));
    }
    for head in 0..heads {
        for query in 0..seq {
            let state = &states[(query * heads + head) * d_rel..][..d_rel];
            for key in 0..kv_len {
                let distance = distances[query * kv_len + key];
                let slot = (head * seq + query) * kv_len + key;
                dst[slot] = if distance < 0 || distance as usize >= extent {
                    0.0
                } else {
                    let column = distance as usize;
                    state
                        .iter()
                        .enumerate()
                        .map(|(row, value)| value * proj[row * extent + column])
                        .sum()
                };
            }
        }
    }
    Ok(())
}

/// Sinusoidal scalar embedding: `freqs[j] = exp(-ln(base) * j / half)`,
/// `args[j] = value * freqs[j] * base`, `out = [cos(args), sin(args)]`
/// (cosine half first, sine half second).
pub fn sinusoidal_scalar_embedding(value: f32, dim: usize, base: f32, out: &mut [f32]) {
    assert!(
        dim > 0 && dim.is_multiple_of(2) && out.len() >= dim,
        "ops: sinusoidal_scalar_embedding requires positive even dim <= out.len()"
    );
    let half = dim / 2;
    let ln_base = base.ln();
    for j in 0..half {
        let freq = (-ln_base * (j as f32) / (half as f32)).exp();
        let arg = value * freq * base;
        out[j] = arg.cos();
        out[half + j] = arg.sin();
    }
}

/// Conditioning budget ratio `min(passes, max_loops) / max_loops`.
#[inline]
pub fn loop_budget(passes: usize, max_loops: usize) -> f32 {
    (passes.min(max_loops) as f32) / (max_loops as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_scale_is_the_identity_below_the_floor() {
        let src = [2.0f32; 4];
        let mut out = [0.0f32; 4];
        log_scale_positions(&mut out, &src, 2, &[0, 7], 0.1, 8).expect("log scale");
        assert_eq!(out, src, "positions below the floor clamp to a unit scale");

        let mut one = [0.0f32; 2];
        log_scale_positions(&mut one, &[1.0f32; 2], 2, &[8], 0.1, 8).expect("log scale");
        let want = 1.0 + 0.1 * (9.0f32 / 8.0).ln();
        assert!((one[0] - want).abs() < 1e-7);
        assert!(log_scale_positions(&mut out, &src, 2, &[0], 0.1, 8).is_err());
    }

    #[test]
    fn relative_bias_zeroes_distances_outside_the_table() {
        // proj [2, 3]: distance 0 -> [1, 0], 1 -> [0, 1], 2 -> [1, 1].
        let proj = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
        let states = [1.0f32, 0.0, 0.0, 1.0];
        let distances = [0i64, 1, 2, 3, -1, 0, 1, 5];
        let mut out = [9.0f32; 8];
        let geometry = RelativeBiasGeometry {
            heads: 1,
            seq: 2,
            kv_len: 4,
            d_rel: 2,
        };
        relative_position_bias(&mut out, &states, &proj, geometry, &distances)
            .expect("relative bias");
        assert_eq!(out, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn sinusoidal_scalar_embedding_and_loop_budget() {
        let mut out = [0.0f32; 4];
        sinusoidal_scalar_embedding(0.0, 4, 100.0, &mut out);
        assert_eq!(out, [1.0, 1.0, 0.0, 0.0]);

        sinusoidal_scalar_embedding(0.5, 4, 100.0, &mut out);
        let a0 = 50.0f32;
        let a1 = 0.5 * (-100.0f32.ln() * 0.5).exp() * 100.0;
        assert!((out[0] - a0.cos()).abs() < 1e-6);
        assert!((out[1] - a1.cos()).abs() < 1e-6);
        assert!((out[2] - a0.sin()).abs() < 1e-6);
        assert!((out[3] - a1.sin()).abs() < 1e-6);

        assert_eq!(loop_budget(2, 4), 0.5);
        assert_eq!(loop_budget(4, 4), 1.0);
        assert_eq!(loop_budget(8, 4), 1.0);
    }
}
