//! Static per-stream gates over `[streams, hidden]` residuals. Unlike the
//! input-dependent hyper-connections in `streams`, the reader sums raw
//! residuals before normalisation and the writer discounts each old stream.

use crate::activations::exact_sigmoid;

/// Mix the streams into a hidden-width row, without normalising the gates.
pub fn read(out: &mut [f32], streams: &[f32], read_logits: &[f32]) -> Result<(), String> {
    let hidden = out.len();
    if hidden == 0
        || read_logits.is_empty()
        || hidden.checked_mul(read_logits.len()) != Some(streams.len())
    {
        return Err("ops: wide residual read shape mismatch".into());
    }
    out.fill(0.0);
    for (row, &logit) in streams.chunks_exact(hidden).zip(read_logits) {
        let factor = exact_sigmoid(logit);
        for (dst, &x) in out.iter_mut().zip(row) {
            *dst += factor * x;
        }
    }
    Ok(())
}

/// Retain part of each stream and broadcast a separately gated update to it.
pub fn write(
    streams: &mut [f32],
    update: &[f32],
    write_logits: &[f32],
    retention_logits: &[f32],
    max_forget: f32,
) -> Result<(), String> {
    let hidden = update.len();
    if hidden == 0
        || write_logits.is_empty()
        || write_logits.len() != retention_logits.len()
        || hidden.checked_mul(write_logits.len()) != Some(streams.len())
    {
        return Err("ops: wide residual write shape mismatch".into());
    }
    if !(0.0..=1.0).contains(&max_forget) {
        return Err("ops: wide residual max_forget must be in [0, 1]".into());
    }
    for ((row, &write), &retention) in streams
        .chunks_exact_mut(hidden)
        .zip(write_logits)
        .zip(retention_logits)
    {
        let gain = 2.0 * exact_sigmoid(write);
        let keep = (-max_forget).mul_add(exact_sigmoid(-retention), 1.0);
        for (x, &delta) in row.iter_mut().zip(update) {
            *x = delta.mul_add(gain, *x * keep);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discount_precedes_injection_and_reads_are_sums() {
        // sigmoid(±ln 3) gives 3/4 and 1/4, so the resulting stream
        // coefficients can be checked independently by hand.
        let l = 3.0f32.ln();
        let mut streams = [2.0, -4.0, 4.0, 2.0, -2.0, 6.0];
        let mut mixed = [0.0; 2];
        read(&mut mixed, &streams, &[l, 0.0, -l]).unwrap();
        assert!((mixed[0] - 3.0).abs().max((mixed[1] + 0.5).abs()) < 1e-6);
        let mut apply = |x: &mut [f32], max_forget| {
            write(x, &[1.0, -2.0], &[0.0, l, -l], &[-l, l, 0.0], max_forget).unwrap();
            read(&mut mixed, x, &[l, 0.0, -l]).unwrap();
            (mixed[0] - 3.9375).abs().max((mixed[1] + 3.125).abs())
        };
        let mut undiscounted = streams;
        let wrong = apply(&mut undiscounted, 0.0);
        let error = apply(&mut streams, 0.5);
        eprintln!("wide residual: max error {error:e}, without discount {wrong:e}");
        assert!(error < 1e-6 && wrong > 0.1);
        let expected = [2.25, -4.5, 5.0, -1.25, -1.0, 3.5];
        for (got, want) in streams.into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn malformed_gates_do_not_partially_update_the_streams() {
        let mut streams = [3.0, 7.0];
        assert!(write(&mut streams, &[1.0], &[0.0; 2], &[0.0], 0.1).is_err());
        assert!(write(&mut streams, &[1.0], &[0.0; 2], &[0.0; 2], f32::NAN).is_err());
        assert!(read(&mut streams, &[0.0; 3], &[1.0; 2]).is_err());
        assert_eq!(streams, [3.0, 7.0]);
    }
}
