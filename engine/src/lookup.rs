//! Prompt-lookup drafting: propose a continuation by copying what followed
//! the most recent earlier occurrence of the context's last few tokens.
//!
//! Needs no weights. It pays off where output repeats its context (code
//! edits, quoted tool output, retrieved text). On fresh prose most proposals
//! are wrong, and a wrong one costs more than a plain step, so
//! [`LookupDrafter`] shortens drafts and demands longer matches while they
//! miss, and relaxes again once they hit.

use std::collections::HashMap;
use std::sync::Arc;

const DEFAULT_MAX_TOKENS: usize = 512 * 1024;
const INDEX_MAX_NGRAM: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct NgramKey {
    len: u8,
    tokens: [i32; INDEX_MAX_NGRAM],
}

impl NgramKey {
    fn from_slice(tokens: &[i32]) -> Self {
        let mut padded = [0; INDEX_MAX_NGRAM];
        padded[..tokens.len()].copy_from_slice(tokens);
        Self {
            len: tokens.len() as u8,
            tokens: padded,
        }
    }
}

/// A bounded, pre-tokenized corpus of documents for prompt-lookup drafting.
///
/// Each document is indexed separately so a proposal never crosses from one
/// document into the next, and a later document overwrites an earlier one for
/// the same n-gram.
#[derive(Debug)]
pub struct LookupIndex {
    max_tokens: usize,
    tokens_len: usize,
    docs: Vec<Vec<i32>>,
    grams: HashMap<NgramKey, (usize, usize)>,
}

impl Default for LookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupIndex {
    /// An empty index holding up to 512K tokens.
    pub fn new() -> Self {
        Self::with_max_tokens(DEFAULT_MAX_TOKENS)
    }

    /// An empty index that refuses tokens once it holds `max_tokens`.
    pub fn with_max_tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            tokens_len: 0,
            docs: Vec::new(),
            grams: HashMap::new(),
        }
    }

    /// Add one document, returning how many of its tokens fit.
    pub fn add_tokens(&mut self, tokens: &[i32]) -> usize {
        let take = tokens
            .len()
            .min(self.max_tokens.saturating_sub(self.tokens_len));
        if take == 0 {
            return 0;
        }
        let doc = tokens[..take].to_vec();
        let doc_index = self.docs.len();
        for n in 2..=INDEX_MAX_NGRAM.min(doc.len()) {
            // `pos` is the position after the n-gram, so only positions with
            // at least one continuation token are indexed.
            for pos in n..doc.len() {
                self.grams
                    .insert(NgramKey::from_slice(&doc[pos - n..pos]), (doc_index, pos));
            }
        }
        self.tokens_len += take;
        self.docs.push(doc);
        take
    }

    pub fn tokens_len(&self) -> usize {
        self.tokens_len
    }

    pub fn is_empty(&self) -> bool {
        self.tokens_len == 0
    }
}

/// Lookup settings. `max_draft` is the longest proposal; the n-gram bounds
/// set how much of the context's tail must match before copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLookup {
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_draft: usize,
}

impl PromptLookup {
    /// Lookup with the default n-gram bounds (2..=4 tokens) and up to
    /// `max_draft` proposed tokens per round.
    pub fn new(max_draft: usize) -> Self {
        Self {
            min_ngram: 2,
            max_ngram: 4,
            max_draft,
        }
    }
}

/// Lookup with a draft length and match floor that follow the outcomes.
///
/// A draft rejected at its first token halves the length and raises the
/// shortest match accepted, up to `max_ngram`. A fully accepted draft doubles
/// the length, up to `max_draft`, and lowers the floor back to `min_ngram`.
/// A partial acceptance leaves both alone: the source was right for a while,
/// so neither signal is clear.
#[derive(Clone, Debug)]
pub struct LookupDrafter {
    lookup: PromptLookup,
    len: usize,
    floor: usize,
    min_len: usize,
    index: Option<Arc<LookupIndex>>,
}

impl LookupDrafter {
    /// Start at full length and the loosest match, so a reply that copies
    /// from the start pays off at once.
    pub fn new(lookup: PromptLookup) -> Self {
        Self {
            lookup,
            len: lookup.max_draft,
            floor: lookup.min_ngram,
            min_len: 1,
            index: None,
        }
    }

    /// Start with an optional workspace index to consult when the context
    /// itself has no match.
    pub fn with_index(lookup: PromptLookup, index: Option<Arc<LookupIndex>>) -> Self {
        Self {
            index,
            ..Self::new(lookup)
        }
    }

    pub fn set_index(&mut self, index: Option<Arc<LookupIndex>>) {
        self.index = index;
    }

    /// Never shrink a draft below `min_len` tokens (nor past `max_draft`),
    /// for a driver whose batched verify costs more than it saves on short
    /// blocks.
    pub fn set_min_len(&mut self, min_len: usize) {
        self.min_len = min_len.clamp(1, self.lookup.max_draft.max(1));
        self.len = self.len.max(self.min_len);
    }

    /// Fill `out` with the current draft length of tokens that followed the
    /// most recent earlier match of the longest matching suffix of `ctx`, no
    /// shorter than the current floor. Longer suffixes are tried first
    /// because they predict better; among equal lengths the most recent match
    /// wins, which keeps the result deterministic and favours text the model
    /// is most likely to be copying. Leaves `out` empty when nothing matches.
    pub fn propose(&self, ctx: &[i32], out: &mut Vec<i32>) {
        out.clear();
        if self.len == 0 || self.floor == 0 {
            return;
        }
        for n in (self.floor..=self.lookup.max_ngram).rev() {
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
                for j in 0..self.len {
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
        let Some(index) = &self.index else {
            return;
        };
        let max_ngram = self.lookup.max_ngram.min(INDEX_MAX_NGRAM);
        for n in (self.floor..=max_ngram).rev() {
            if ctx.len() < n {
                continue;
            }
            let suffix = &ctx[ctx.len() - n..];
            if let Some(&(doc_index, pos)) = index.grams.get(&NgramKey::from_slice(suffix)) {
                let doc = &index.docs[doc_index];
                let end = pos.saturating_add(self.len).min(doc.len());
                out.extend_from_slice(&doc[pos..end]);
                return;
            }
        }
    }

    /// Adapt to how many of `drafted` proposed tokens the target accepted.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if accepted == 0 {
            self.len = (self.len / 2).max(self.min_len);
            self.floor = (self.floor + 1).min(self.lookup.max_ngram);
        } else if accepted == drafted {
            self.len = (self.len * 2).min(self.lookup.max_draft);
            self.floor = self.lookup.min_ngram;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn propose(lookup: PromptLookup, ctx: &[i32]) -> Vec<i32> {
        let mut out = vec![99];
        LookupDrafter::new(lookup).propose(ctx, &mut out);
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

    #[test]
    fn misses_shorten_drafts_and_demand_longer_matches() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        // [2, 3] recurs; [1, 2, 3] does not.
        let ctx = [2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 3];
        assert_eq!(propose_with(&drafter, &ctx).len(), 8);

        drafter.record(8, 0);
        // Floor 3: [1, 2, 3] has no earlier match, so nothing is proposed.
        assert_eq!(propose_with(&drafter, &ctx), Vec::<i32>::new());
        assert_eq!((drafter.len, drafter.floor), (4, 3));

        drafter.record(4, 0);
        drafter.record(2, 0);
        drafter.record(1, 0);
        assert_eq!(
            (drafter.len, drafter.floor),
            (1, 4),
            "bounded below and above"
        );
    }

    #[test]
    fn hits_restore_length_and_floor_and_partials_hold() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        drafter.record(8, 0);
        drafter.record(4, 0);
        assert_eq!((drafter.len, drafter.floor), (2, 4));

        drafter.record(2, 1);
        assert_eq!((drafter.len, drafter.floor), (2, 4), "partial holds");

        drafter.record(2, 2);
        assert_eq!((drafter.len, drafter.floor), (4, 2));
        drafter.record(4, 4);
        drafter.record(8, 8);
        assert_eq!((drafter.len, drafter.floor), (8, 2), "bounded by max_draft");
    }

    fn propose_with(drafter: &LookupDrafter, ctx: &[i32]) -> Vec<i32> {
        let mut out = Vec::new();
        drafter.propose(ctx, &mut out);
        out
    }

    #[test]
    fn a_minimum_length_bounds_the_halving() {
        let mut drafter = LookupDrafter::new(PromptLookup::new(8));
        drafter.set_min_len(3);
        drafter.record(8, 0);
        drafter.record(4, 0);
        assert_eq!(drafter.len, 3);

        let mut short = LookupDrafter::new(PromptLookup::new(2));
        short.set_min_len(3);
        assert_eq!(short.len, 2, "clamped to max_draft");
    }

    fn with_docs(lookup: PromptLookup, docs: &[&[i32]]) -> LookupDrafter {
        let mut index = LookupIndex::new();
        for doc in docs {
            index.add_tokens(doc);
        }
        LookupDrafter::with_index(lookup, Some(Arc::new(index)))
    }

    #[test]
    fn index_proposes_when_the_context_has_no_match() {
        let drafter = with_docs(PromptLookup::new(2), &[&[8, 3, 10, 9, 6]]);
        assert_eq!(propose_with(&drafter, &[8, 3]), vec![10, 9]);
    }

    #[test]
    fn context_match_wins_over_an_index_match() {
        let lookup = PromptLookup {
            min_ngram: 2,
            max_ngram: 2,
            max_draft: 1,
        };
        let drafter = with_docs(lookup, &[&[2, 3, 20]]);
        let ctx = [2, 3, 10, 2, 3];
        assert_eq!(propose_with(&drafter, &ctx), vec![10]);
    }

    #[test]
    fn index_proposals_stop_at_the_document_boundary() {
        let drafter = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
        assert_eq!(propose_with(&drafter, &[1, 2]), vec![3, 4]);
    }

    #[test]
    fn later_documents_overwrite_earlier_ones() {
        let drafter = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4], &[9, 9, 1, 2, 7, 8]]);
        assert_eq!(propose_with(&drafter, &[1, 2]), vec![7, 8]);
    }

    #[test]
    fn corpus_cap_refuses_further_tokens() {
        let mut index = LookupIndex::with_max_tokens(4);
        assert!(index.is_empty());
        assert_eq!(index.add_tokens(&[1, 2, 3]), 3);
        assert_eq!(index.tokens_len(), 3);
        assert!(!index.is_empty());
        assert_eq!(index.add_tokens(&[4, 5, 6]), 1);
        assert_eq!(index.tokens_len(), 4);
        assert_eq!(index.add_tokens(&[7, 8]), 0);
        assert_eq!(index.tokens_len(), 4);

        let drafter = LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(index)));
        assert_eq!(propose_with(&drafter, &[1, 2]), vec![3]);
        assert_eq!(propose_with(&drafter, &[3, 4]), Vec::<i32>::new());

        let mut empty = LookupIndex::with_max_tokens(0);
        assert!(empty.is_empty());
        assert_eq!(empty.add_tokens(&[1, 2, 3]), 0);
    }

    #[test]
    fn drafter_adapts_on_index_hits_and_misses() {
        let mut drafter = with_docs(
            PromptLookup::new(8),
            &[&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
        );
        assert_eq!(propose_with(&drafter, &[1, 2]).len(), 8);

        drafter.record(8, 0);
        assert_eq!((drafter.len, drafter.floor), (4, 3));
        assert_eq!(propose_with(&drafter, &[1, 2]), Vec::<i32>::new());
        assert_eq!(propose_with(&drafter, &[1, 2, 3]), vec![4, 5, 6, 7]);

        drafter.record(4, 4);
        assert_eq!((drafter.len, drafter.floor), (8, 2));
        assert_eq!(propose_with(&drafter, &[1, 2]).len(), 8);
    }

    #[test]
    fn empty_and_disabled_indexes_propose_nothing() {
        let empty =
            LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::new(LookupIndex::new())));
        assert_eq!(propose_with(&empty, &[1, 2]), Vec::<i32>::new());

        let short = with_docs(PromptLookup::new(4), &[&[1, 2]]);
        assert_eq!(propose_with(&short, &[1, 2]), Vec::<i32>::new());

        let off = with_docs(PromptLookup::new(0), &[&[1, 2, 3, 4]]);
        assert_eq!(propose_with(&off, &[1, 2]), Vec::<i32>::new());

        let mut cleared = with_docs(PromptLookup::new(4), &[&[1, 2, 3, 4]]);
        assert_eq!(propose_with(&cleared, &[1, 2]), vec![3, 4]);
        cleared.set_index(None);
        assert_eq!(propose_with(&cleared, &[1, 2]), Vec::<i32>::new());
    }
}
