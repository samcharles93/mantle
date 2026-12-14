//! Prompt-lookup drafting: propose a continuation by copying what followed
//! the most recent earlier occurrence of the context's last few tokens.
//!
//! Needs no weights. It pays off where output repeats its context (code
//! edits, quoted tool output, retrieved text) and proposes nothing on fresh
//! prose, where the generator falls back to a plain step.

/// Lookup settings. `max_draft` is the longest proposal; the n-gram bounds
/// set how much of the context's tail must match before copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLookup {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft: usize,
}

impl PromptLookup {
    /// Lookup with the default n-gram bounds (2..=4 tokens) and `max_draft`
    /// proposed tokens per round.
    pub fn new(max_draft: usize) -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 4,
            max_draft,
        }
    }

    /// Fill `out` with `max_draft` tokens that followed the most recent
    /// earlier match of the longest matching suffix of `ctx`. Longer suffixes
    /// are tried first because they predict better; among equal lengths the
    /// most recent match wins, which keeps the result deterministic and
    /// favours text the model is most likely to be copying. Leaves `out`
    /// empty when nothing matches.
    pub fn propose(&self, ctx: &[i32], out: &mut Vec<i32>) {
        out.clear();
        if self.max_draft == 0 || self.min_ngram == 0 {
            return;
        }
        for n in (self.min_ngram..=self.max_ngram).rev() {
            if ctx.len() <= n {
                continue;
            }
            let suffix = &ctx[ctx.len() - n..];
            // A match must end before the suffix itself starts, so at least
            // one token follows it.
            if let Some(start) = (0..ctx.len() - n).rev().find(|&i| &ctx[i..i + n] == suffix) {
                // Copying runs on into the proposal itself once it reaches
                // the end of the context, so a span repeating with period
                // `p` proposes a full draft rather than `p` tokens.
                let from = start + n;
                for j in 0..self.max_draft {
                    let at = from + j;
                    let tok = if at < ctx.len() {
                        ctx[at]
                    } else {
                        out[at - ctx.len()]
                    };
                    out.push(tok);
                }
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn propose(lookup: PromptLookup, ctx: &[i32]) -> Vec<i32> {
        let mut out = vec![99];
        lookup.propose(ctx, &mut out);
        out
    }

    #[test]
    fn copies_what_followed_the_match() {
        let ctx = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3];
        assert_eq!(propose(PromptLookup::new(3), &ctx), vec![4, 5, 6]);
    }

    #[test]
    fn longest_suffix_wins_over_a_more_recent_shorter_match() {
        // Suffix [7, 2, 3]: the 3-gram matches at 0 (followed by 10), the
        // 2-gram [2, 3] also matches later at 5 (followed by 20).
        let ctx = [7, 2, 3, 10, 0, 2, 3, 20, 7, 2, 3];
        assert_eq!(propose(PromptLookup::new(1), &ctx), vec![10]);
    }

    #[test]
    fn most_recent_match_wins_among_equal_lengths() {
        let lookup = PromptLookup {
            min_ngram: 2,
            max_ngram: 2,
            max_draft: 1,
        };
        let ctx = [2, 3, 10, 2, 3, 20, 2, 3];
        assert_eq!(propose(lookup, &ctx), vec![20]);
    }

    #[test]
    fn a_copy_that_reaches_the_end_continues_the_repeat() {
        // [3, 4] last occurred two tokens back, so the copy reaches the end
        // after two tokens and continues with the period-3 cycle.
        let ctx = [9, 3, 4, 5, 3, 4];
        assert_eq!(
            propose(PromptLookup::new(7), &ctx),
            vec![5, 3, 4, 5, 3, 4, 5]
        );
    }

    #[test]
    fn no_match_and_short_contexts_propose_nothing() {
        assert_eq!(
            propose(PromptLookup::new(4), &[1, 2, 3, 4, 5]),
            Vec::<i32>::new()
        );
        assert_eq!(propose(PromptLookup::new(4), &[1, 1]), Vec::<i32>::new());
        assert_eq!(propose(PromptLookup::new(4), &[]), Vec::<i32>::new());
        assert_eq!(
            propose(PromptLookup::new(0), &[1, 2, 1, 2]),
            Vec::<i32>::new()
        );
    }
}
