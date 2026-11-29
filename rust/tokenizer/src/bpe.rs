//! Byte-pair encoding (`HFTokenizer.bpe`).
//!
//! The reference computes the pair set as a Go map and repeatedly merges the
//! pair with the lowest rank. Ranks are assigned in merge-file order and are
//! unique per pair, so scanning adjacent pairs in word order and keeping the
//! strictly lowest rank selects the same pair. No map iteration order reaches
//! the output.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A pair of BPE tokens and its merge rank.
pub struct BpeRanks {
    ranks: HashMap<String, HashMap<String, u32>>,
}

impl BpeRanks {
    pub fn new() -> Self {
        Self {
            ranks: HashMap::new(),
        }
    }

    /// Inserts a pair if unseen. Duplicates do not consume a rank, matching the
    /// reference's `if _, ok := bpeRanks[p]; !ok` check.
    pub fn insert(&mut self, first: &str, second: &str, rank: u32) -> bool {
        let inner = self.ranks.entry(first.to_string()).or_default();
        if inner.contains_key(second) {
            return false;
        }
        inner.insert(second.to_string(), rank);
        true
    }

    pub fn rank(&self, first: &str, second: &str) -> Option<u32> {
        self.ranks
            .get(first)
            .and_then(|inner| inner.get(second))
            .copied()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.ranks.values().map(HashMap::len).sum()
    }
}

impl Default for BpeRanks {
    fn default() -> Self {
        Self::new()
    }
}

/// The BPE engine: merge ranks plus the per-token result cache.
pub struct BpeModel {
    ranks: BpeRanks,
    cache: Mutex<HashMap<String, Arc<[String]>>>,
}

impl BpeModel {
    pub fn new(ranks: BpeRanks) -> Self {
        Self {
            ranks,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Applies merges to one pre-token.
    ///
    /// `known` mirrors the `ignore_merges` fast path: when the whole token is
    /// already in the vocabulary, the reference returns it without merging.
    pub fn encode(&self, token: &str, known: bool) -> Arc<[String]> {
        if let Ok(cache) = self.cache.lock()
            && let Some(hit) = cache.get(token)
        {
            return Arc::clone(hit);
        }
        let result: Arc<[String]> = if known {
            Arc::from([token.to_string()])
        } else {
            Arc::from(merge_word(token, &self.ranks))
        };
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(token.to_string(), Arc::clone(&result));
        }
        result
    }
}

fn merge_word(token: &str, ranks: &BpeRanks) -> Vec<String> {
    let mut word: Vec<String> = token.chars().map(String::from).collect();
    while word.len() > 1 {
        let mut best: Option<(usize, u32)> = None;
        for i in 0..word.len() - 1 {
            let Some(rank) = ranks.rank(&word[i], &word[i + 1]) else {
                continue;
            };
            if best.is_none_or(|(_, best_rank)| rank < best_rank) {
                best = Some((i, rank));
            }
        }
        let Some((index, _)) = best else {
            break;
        };
        // The pair is identified by the adjacent strings at `index`. Repeated
        // occurrences merge in the same pass, as in `mergePair`.
        let first = word[index].clone();
        let second = word[index + 1].clone();
        word = merge_pair(&word, &first, &second);
    }
    word
}

fn merge_pair(word: &[String], first: &str, second: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(word.len());
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
            let mut merged = String::with_capacity(first.len() + second.len());
            merged.push_str(first);
            merged.push_str(second);
            out.push(merged);
            i += 2;
        } else {
            out.push(word[i].clone());
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(pairs: &[(&str, &str)]) -> BpeRanks {
        let mut ranks = BpeRanks::new();
        for (i, (a, b)) in pairs.iter().enumerate() {
            assert!(ranks.insert(a, b, i as u32));
        }
        ranks
    }

    #[test]
    fn merges_lowest_rank_first() {
        // a b (rank 0) and b c (rank 1): "abc" -> "ab" + "c".
        let model = BpeModel::new(ranks(&[("a", "b"), ("b", "c"), ("ab", "c")]));
        let out = model.encode("abc", false);
        assert_eq!(&*out, &["abc".to_string()]);
    }

    #[test]
    fn merges_all_occurrences_in_one_pass() {
        let model = BpeModel::new(ranks(&[("a", "a"), ("aa", "a")]));
        let out = model.encode("aaaa", false);
        assert_eq!(&*out, &["aa".to_string(), "aa".to_string()]);
    }

    #[test]
    fn no_matching_pair_leaves_runes() {
        let model = BpeModel::new(ranks(&[("x", "y")]));
        let out = model.encode("abc", false);
        assert_eq!(&*out, &["a".to_string(), "b".to_string(), "c".to_string()]);
    }

    #[test]
    fn ignore_merges_returns_known_token_whole() {
        let model = BpeModel::new(ranks(&[("a", "b")]));
        let out = model.encode("ab", true);
        assert_eq!(&*out, &["ab".to_string()]);
    }

    #[test]
    fn duplicate_ranks_do_not_consume_a_rank() {
        let mut ranks = BpeRanks::new();
        assert!(ranks.insert("a", "b", 0));
        assert!(!ranks.insert("a", "b", 1));
        assert!(ranks.insert("b", "c", 1));
        assert_eq!(ranks.len(), 2);
        assert_eq!(ranks.rank("b", "c"), Some(1));
    }

    #[test]
    fn cache_returns_the_same_result() {
        let model = BpeModel::new(ranks(&[("a", "b")]));
        let first = model.encode("ab", false);
        let second = model.encode("ab", false);
        assert!(Arc::ptr_eq(&first, &second));
    }
}
