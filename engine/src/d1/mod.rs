//! Native System One / D1 decision model runtime (`LiquidAI/d1-*`).
//!
//! Unlike generative chat prompts, a D1 checkpoint evaluates one state and a
//! packed set of typed questions in a single forward pass with no autoregressive
//! decoding:
//! - Full-attention layers use a checkpoint-selected [`DecisionMask`]
//!   (`causal`, `state`, `prompt`, or `set`), while convolution and
//!   sliding-window layers stay causal across the packed sequence.
//! - Code-slot answers (`noul`, `choice`, `multiple`, `score`, `estimate`)
//!   project only the answer slot hidden states `[S, D]` through `lm_head`.
//! - Pointer answers (`text`, `number`, `date`) score post-norm slot hidden
//!   states against post-norm state hidden states without extra weights.

pub mod calibration;
pub mod parsing;
pub mod pointer;
pub mod prompt;

/// Full-attention visibility mask for a single-pass decision forward.
///
/// Only `full_attention` layers apply this mask; `sliding_attention`,
/// `short_conv`, and `delta_net` layers remain causal over the packed sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionMask<'a> {
    /// Standard causal attention (`kv <= q`).
    Causal,
    /// Bidirectional within `[0, state_len)` and causal thereafter.
    /// Setting `state_len == seq_len` gives fully bidirectional `prompt` mode.
    State { state_len: usize },
    /// Packed question set `[state][q1]...[qN]`: state tokens (`q < state_len`)
    /// attend to every token `[0, seq_len)`, and question tokens attend to
    /// `[0, state_len)` plus their own question group (`question[q] == question[kv]`).
    Set {
        state_len: usize,
        question: &'a [i32],
    },
}

/// Output of a single-pass decision slot forward (`forward_slots`).
#[derive(Clone, Debug)]
pub struct SlotReadout {
    /// Raw vocabulary logits `[code_slots.len()][vocab_size]` for each requested
    /// code slot, projected through `output_norm` and `lm_head`.
    pub code_logits: Vec<Vec<f32>>,
    /// Post-`output_norm` hidden states `[pointer_slots.len() * hidden_size]`
    /// for parameter-free pointer readouts. Empty when no pointer slots were requested.
    pub pointer_hidden: Vec<f32>,
    /// Post-`output_norm` hidden states `[state_width * hidden_size]` covering
    /// state positions `0..state_width`. Empty when `state_width == 0`.
    pub state_hidden: Vec<f32>,
    /// Hidden dimension `D` of `pointer_hidden` and `state_hidden`.
    pub hidden_size: usize,
}

/// Computes up to two disjoint half-open key ranges `[(r0_lo, r0_hi), (r1_lo, r1_hi)]`
/// visible to each query row `q` in `0..seq_len` under `mask`.
///
/// For `Set`, question groups are assumed to be contiguous runs (as produced by
/// `pack_set`). Returns an error if `Set.question.len() != seq_len` or if a
/// question group id reappears non-contiguously.
pub fn visible_key_ranges(
    mask: &DecisionMask<'_>,
    seq_len: usize,
) -> Result<Vec<[(usize, usize); 2]>, String> {
    let mut out = Vec::with_capacity(seq_len);
    match mask {
        DecisionMask::Causal => {
            for q in 0..seq_len {
                out.push([(0, q + 1), (0, 0)]);
            }
        }
        DecisionMask::State { state_len } => {
            let s = (*state_len).min(seq_len);
            for q in 0..seq_len {
                let hi = if q < s { s } else { q + 1 };
                out.push([(0, hi), (0, 0)]);
            }
        }
        DecisionMask::Set {
            state_len,
            question,
        } => {
            if question.len() != seq_len {
                return Err(format!(
                    "decision set mask length {} != sequence length {seq_len}",
                    question.len()
                ));
            }
            let s = (*state_len).min(seq_len);
            // Locate the contiguous run [run_lo, run_hi) for each position >= s.
            let mut run_bounds = vec![(0usize, 0usize); seq_len];
            let mut seen_groups: Vec<i32> = Vec::new();
            let mut i = s;
            while i < seq_len {
                let g = question[i];
                let start = i;
                while i < seq_len && question[i] == g {
                    i += 1;
                }
                if seen_groups.contains(&g) {
                    return Err(format!(
                        "decision set mask group {g} is not contiguous (reappeared at {start})"
                    ));
                }
                seen_groups.push(g);
                for slot in &mut run_bounds[start..i] {
                    *slot = (start, i);
                }
            }
            for (q, &(g_lo, g_hi)) in run_bounds.iter().enumerate().take(seq_len) {
                if q < s {
                    out.push([(0, seq_len), (0, 0)]);
                } else if g_lo == s {
                    out.push([(0, g_hi), (0, 0)]);
                } else {
                    out.push([(0, s), (g_lo, g_hi)]);
                }
            }
        }
    }
    Ok(out)
}

/// Packs [`visible_key_ranges`] into a flat `4 * seq_len` `i32` buffer
/// `[r0_lo, r0_hi, r1_lo, r1_hi, ...]` for GPU kernel upload.
pub fn pack_visible_ranges_i32(
    mask: &DecisionMask<'_>,
    seq_len: usize,
) -> Result<Vec<i32>, String> {
    let ranges = visible_key_ranges(mask, seq_len)?;
    let mut flat = Vec::with_capacity(seq_len * 4);
    for [(a0, a1), (b0, b1)] in ranges {
        flat.push(i32::try_from(a0).map_err(|_| "range start overflows i32")?);
        flat.push(i32::try_from(a1).map_err(|_| "range end overflows i32")?);
        flat.push(i32::try_from(b0).map_err(|_| "range start overflows i32")?);
        flat.push(i32::try_from(b1).map_err(|_| "range end overflows i32")?);
    }
    Ok(flat)
}
