//! Hyper-connection arithmetic over parallel residual streams.
//!
//! A layer with `streams` residual copies of width `hidden` reads each
//! sublayer's input as a learned mix of the normalised streams and writes the
//! sublayer's output back into every stream with a learned weight. The three
//! projections (`down`, `up`, `inject`) are matvecs the caller runs on its own
//! weights; these functions are the elementwise steps between them, in the
//! reference's order:
//!
//! ```text
//! n      = grouped_rms_norm(h)                        [streams * hidden]
//! a      = silu(down(n) / streams)                    stream_mix_activation
//! mixed  = mean_s(sigmoid(up(a))[s] * n[s])           stream_mix_reduce
//! inject = 2 * sigmoid(inject(n) / streams)           stream_inject_weights
//! h[s]  += inject[s] * sublayer(mixed)                stream_write_back
//! ```
//!
//! The sigmoids and SiLU are the exact exponentials, as the float32 reference.

use crate::activations::{exact_sigmoid, exact_silu};

/// `a = silu(a / streams)` in place, on the low-rank `down` projection.
pub fn stream_mix_activation(down: &mut [f32], streams: usize) {
    let divisor = streams as f32;
    for value in down {
        *value = exact_silu(*value / divisor);
    }
}

/// The sublayer input: `mixed[i] = mean_s(sigmoid(up[s, i]) * normed[s, i])`.
///
/// `up` and `normed` are `[streams * hidden]`; `mixed` is `[hidden]`.
pub fn stream_mix_reduce(
    mixed: &mut [f32],
    up: &[f32],
    normed: &[f32],
    streams: usize,
) -> Result<(), String> {
    let hidden = mixed.len();
    if streams == 0 || hidden == 0 || up.len() != streams * hidden || normed.len() != up.len() {
        return Err(format!(
            "ops: stream mix shape mismatch: mixed {hidden}, up {}, normed {}, streams {streams}",
            up.len(),
            normed.len()
        ));
    }
    let divisor = streams as f32;
    for (i, out) in mixed.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for s in 0..streams {
            let at = s * hidden + i;
            sum += exact_sigmoid(up[at]) * normed[at];
        }
        *out = sum / divisor;
    }
    Ok(())
}

/// The write-back weights: `w[s] = 2 * sigmoid(logits[s] / streams)` in place,
/// one per stream.
pub fn stream_inject_weights(logits: &mut [f32]) {
    let divisor = logits.len() as f32;
    for value in logits {
        *value = 2.0 * exact_sigmoid(*value / divisor);
    }
}

/// `streams[s, i] += inject[s] * out[i]` for every stream.
pub fn stream_write_back(streams: &mut [f32], out: &[f32], inject: &[f32]) -> Result<(), String> {
    let hidden = out.len();
    if hidden == 0 || streams.len() != inject.len() * hidden {
        return Err(format!(
            "ops: stream write-back shape mismatch: streams {}, out {hidden}, inject {}",
            streams.len(),
            inject.len()
        ));
    }
    for (stream, &weight) in streams.chunks_exact_mut(hidden).zip(inject) {
        for (value, &delta) in stream.iter_mut().zip(out) {
            *value += delta * weight;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_is_the_mean_of_gated_streams() {
        let (streams, hidden) = (4, 3);
        let up: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 3.0).collect();
        let normed: Vec<f32> = (0..12).map(|i| (i as f32 - 6.0) * 0.25).collect();
        let mut mixed = vec![0.0f32; hidden];
        stream_mix_reduce(&mut mixed, &up, &normed, streams).expect("reduce");
        for i in 0..hidden {
            let want = (0..streams)
                .map(|s| exact_sigmoid(up[s * hidden + i]) * normed[s * hidden + i])
                .sum::<f32>()
                / streams as f32;
            assert!(
                (mixed[i] - want).abs() < 1e-7,
                "{i}: {} vs {want}",
                mixed[i]
            );
        }
        // A sum without the mean is `streams` times larger, and visibly so.
        let biggest = mixed.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            biggest * (streams as f32 - 1.0) > 1e-2,
            "the mean has to matter here"
        );
    }

    #[test]
    fn the_divisions_by_stream_count_are_inside_the_activations() {
        let mut down = [2.0f32, -1.0];
        stream_mix_activation(&mut down, 4);
        assert_eq!(down, [exact_silu(0.5), exact_silu(-0.25)]);

        let mut logits = [1.0f32, -2.0, 0.0, 4.0];
        stream_inject_weights(&mut logits);
        let want = [
            2.0 * exact_sigmoid(0.25),
            2.0 * exact_sigmoid(-0.5),
            1.0,
            2.0 * exact_sigmoid(1.0),
        ];
        assert_eq!(logits, want);
        // Without the division the first weight would be 2 * sigmoid(1).
        assert!((logits[0] - 2.0 * exact_sigmoid(1.0)).abs() > 0.1);
    }

    #[test]
    fn write_back_scales_the_output_per_stream() {
        let mut streams = vec![1.0f32; 6];
        stream_write_back(&mut streams, &[1.0, -2.0], &[0.5, 0.0, 2.0]).expect("write back");
        assert_eq!(streams, [1.5, 0.0, 1.0, 1.0, 3.0, -3.0]);
        assert!(stream_write_back(&mut streams, &[1.0], &[1.0, 1.0]).is_err());
    }
}
