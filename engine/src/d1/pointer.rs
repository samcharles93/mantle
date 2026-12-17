//! Parameter-free pointer readouts over state token positions (`pointer.py`).

use super::parsing::{JsonStringSpan, json_text};

/// Maximum extracted span length in tokens, matching `pointer.py:SPAN_CAPS`.
pub fn span_cap(kind: &str) -> usize {
    match kind {
        "number" | "date" => 32,
        _ => 512,
    }
}

/// Token positions mapped back to the caller's rendered state text.
#[derive(Clone, Debug)]
pub struct StatePositions {
    pub text: String,
    /// Per-token `(char_start, char_end)` in `text` (byte offsets into `text`
    /// are stored alongside char indices; `span` returned in the API uses char
    /// offsets matching Python's `str` indexing!).
    pub offsets: Vec<Option<(usize, usize)>>,
    /// Rendered JSON string spans (in byte offsets into `text`), empty for non-JSON states.
    pub paths: Vec<JsonStringSpan>,
}

/// Output of one pointer span read (`pointer.py:StatePositions.read`).
#[derive(Clone, Debug, PartialEq)]
pub struct PointerRead {
    pub text: Option<String>,
    pub span: Option<[usize; 2]>,
    pub path: Option<String>,
    pub found: f64,
}

impl StatePositions {
    /// Boolean mask of valid pointer keys: position `0` (`BOS0` = nothing) plus
    /// every token mapped inside the state text, trimmed to the last valid token.
    pub fn pointer_mask(&self) -> Vec<bool> {
        let valid: Vec<bool> = self
            .offsets
            .iter()
            .enumerate()
            .map(|(i, span)| i == 0 || span.is_some())
            .collect();
        let last_valid = valid.iter().rposition(|&v| v).unwrap_or(0);
        valid[..=last_valid].to_vec()
    }

    /// Resolves `(first, last)` token indices back to the state text, trimming
    /// outer whitespace and clipping to a single JSON string when applicable.
    pub fn read(
        &self,
        first: usize,
        last: usize,
        max_tokens: usize,
        found: f64,
    ) -> Result<PointerRead, String> {
        if first == 0 && last == 0 {
            return Ok(PointerRead {
                text: None,
                span: None,
                path: None,
                found,
            });
        }
        if first == 0 || first > last || last >= self.offsets.len() || last - first >= max_tokens {
            return Err(format!(
                "invalid pointer endpoints ({first}, {last}) for len {}",
                self.offsets.len()
            ));
        }
        let Some((a0, _)) = self.offsets[first] else {
            return Err("pointer start leaves state text".to_string());
        };
        let Some((_, b1)) = self.offsets[last] else {
            return Err("pointer end leaves state text".to_string());
        };
        let mut lo = a0;
        let mut hi = b1;
        while lo < hi {
            let ch = self.text[lo..hi].chars().next().unwrap();
            if ch.is_whitespace() {
                lo += ch.len_utf8();
            } else {
                break;
            }
        }
        while hi > lo {
            let ch = self.text[lo..hi].chars().next_back().unwrap();
            if ch.is_whitespace() {
                hi -= ch.len_utf8();
            } else {
                break;
            }
        }
        let held: Vec<&JsonStringSpan> = self
            .paths
            .iter()
            .filter(|s| s.start < hi && lo < s.end)
            .collect();
        if held.len() == 1 {
            let s = held[0];
            lo = lo.max(s.start);
            hi = hi.min(s.end);
            let char_lo = self.text[..lo].chars().count();
            let char_hi = self.text[..hi].chars().count();
            return Ok(PointerRead {
                text: Some(json_text(&self.text[lo..hi])),
                span: Some([char_lo, char_hi]),
                path: Some(s.path.clone()),
                found,
            });
        }
        let char_lo = self.text[..lo].chars().count();
        let char_hi = self.text[..hi].chars().count();
        Ok(PointerRead {
            text: Some(self.text[lo..hi].to_string()),
            span: Some([char_lo, char_hi]),
            path: None,
            found,
        })
    }
}

/// Computes scaled dot-product logits `query @ state^T / sqrt(D)` for one
/// `(start_query, end_query)` pair over `0..valid.len()`, masking invalid
/// positions to `-inf`, and selects the highest-scoring span within `max_tokens`.
///
/// Matches `pointer.py:position_logits` and `pointer.py:spans`.
pub fn decode_pointer_span(
    start_query: &[f32],
    end_query: &[f32],
    state_hidden: &[f32],
    hidden_size: usize,
    valid: &[bool],
    max_tokens: usize,
) -> (usize, usize, f64) {
    let width = valid.len();
    let inv_sqrt_d = (hidden_size as f64).sqrt().recip();

    let score_row = |query: &[f32]| -> Vec<f64> {
        let mut logits = vec![f64::NEG_INFINITY; width];
        for (t, &ok) in valid.iter().enumerate() {
            if !ok {
                continue;
            }
            let row = &state_hidden[t * hidden_size..(t + 1) * hidden_size];
            let mut sum = 0.0f64;
            for d in 0..hidden_size {
                sum += f64::from(query[d]) * f64::from(row[d]);
            }
            logits[t] = sum * inv_sqrt_d;
        }
        log_softmax_f64(&logits)
    };

    let start_logp = score_row(start_query);
    let end_logp = score_row(end_query);
    let found = -(start_logp[0].exp_m1());
    if width <= 1 || found < 0.5 {
        return (0, 0, found);
    }

    let cap = max_tokens.min(width - 1);
    let mut best_score = f64::NEG_INFINITY;
    let mut best_first = 0usize;
    let mut best_last = 0usize;
    for (first, &s) in start_logp.iter().enumerate().take(width).skip(1) {
        if !s.is_finite() {
            continue;
        }
        let hi = (first + cap).min(width);
        let mut best_end_lp = f64::NEG_INFINITY;
        let mut best_end_idx = first;
        for (last, &e) in end_logp.iter().enumerate().take(hi).skip(first) {
            if e > best_end_lp {
                best_end_lp = e;
                best_end_idx = last;
            }
        }
        let total = s + best_end_lp;
        if total > best_score {
            best_score = total;
            best_first = first;
            best_last = best_end_idx;
        }
    }
    if best_first == 0 {
        (0, 0, found)
    } else {
        (best_first, best_last, found)
    }
}

fn log_softmax_f64(logits: &[f64]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return vec![f64::NEG_INFINITY; logits.len()];
    }
    let sum: f64 = logits
        .iter()
        .map(|&z| {
            if z.is_finite() {
                (z - max_v).exp()
            } else {
                0.0
            }
        })
        .sum();
    let lse = max_v + sum.ln();
    logits
        .iter()
        .map(|&z| {
            if z.is_finite() {
                z - lse
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect()
}
