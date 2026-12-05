//! Special-token splitting.
//!
//! `splitSpecials` runs before BPE. The Go implementation scans bytes left to
//! right and, at each position, tests specials sorted by descending byte
//! length, so a match is leftmost-longest. This module keeps that ordering with
//! a byte trie instead of a linear scan over (in Gemma's case) 6,500 tokens.
//!
//! The earlier Go bug that short-circuited on `<|` is not reproduced: Gemma's
//! `<end_of_turn>` style tokens are split the same way as ChatML's `<|im_end|>`.

use std::collections::HashMap;

/// A trie of special-token byte strings.
#[derive(Default)]
pub struct SpecialTrie {
    nodes: Vec<Node>,
}

#[derive(Default)]
struct Node {
    children: HashMap<u8, usize>,
    terminal: bool,
}

impl SpecialTrie {
    pub fn new(tokens: &[Vec<u8>]) -> Self {
        let mut trie = Self {
            nodes: vec![Node::default()],
        };
        for token in tokens {
            if token.is_empty() {
                continue;
            }
            let mut node = 0;
            for &byte in token {
                let next = match trie.nodes[node].children.get(&byte) {
                    Some(&next) => next,
                    None => {
                        let next = trie.nodes.len();
                        trie.nodes.push(Node::default());
                        trie.nodes[node].children.insert(byte, next);
                        next
                    }
                };
                node = next;
            }
            trie.nodes[node].terminal = true;
        }
        trie
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.len() == 1
    }

    /// Length of the longest special token that prefixes `bytes`.
    pub fn longest_match(&self, bytes: &[u8]) -> Option<usize> {
        let mut node = 0;
        let mut best = None;
        for (i, &byte) in bytes.iter().enumerate() {
            let next = match self.nodes[node].children.get(&byte) {
                Some(&next) => next,
                None => break,
            };
            node = next;
            if self.nodes[node].terminal {
                best = Some(i + 1);
            }
        }
        best
    }
}

/// One piece of text after special-token splitting.
pub struct Part<'a> {
    pub text: &'a [u8],
    pub is_special: bool,
}

/// Port of `splitSpecials`.
///
/// With no specials the whole input is one non-special part, including an empty
/// input. With specials, empty input produces no parts and unmatched runs are
/// returned as non-special parts.
pub fn split_specials<'a>(text: &'a [u8], specials: &SpecialTrie) -> Vec<Part<'a>> {
    if specials.is_empty() {
        return vec![Part {
            text,
            is_special: false,
        }];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < text.len() {
        match specials.longest_match(&text[i..]) {
            Some(len) => {
                if i > start {
                    parts.push(Part {
                        text: &text[start..i],
                        is_special: false,
                    });
                }
                parts.push(Part {
                    text: &text[i..i + len],
                    is_special: true,
                });
                i += len;
                start = i;
            }
            None => i += 1,
        }
    }
    if start < text.len() {
        parts.push(Part {
            text: &text[start..],
            is_special: false,
        });
    }
    parts
}

/// `isSpecialToken`: at least three bytes, opening `<` and closing `>`.
pub fn is_special_shape(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == b'<' && bytes[bytes.len() - 1] == b'>'
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trie(tokens: &[&str]) -> SpecialTrie {
        let owned: Vec<Vec<u8>> = tokens.iter().map(|t| t.as_bytes().to_vec()).collect();
        SpecialTrie::new(&owned)
    }

    fn render(parts: &[Part<'_>]) -> Vec<(String, bool)> {
        parts
            .iter()
            .map(|p| {
                (
                    String::from_utf8(p.text.to_vec()).expect("test input is UTF-8"),
                    p.is_special,
                )
            })
            .collect()
    }

    #[test]
    fn gemma_style_tokens_split_without_pipe_prefix() {
        // Regression guard for the Go `<|` short-circuit bug.
        let specials = trie(&["<start_of_turn>", "<end_of_turn>"]);
        let parts = split_specials(b"<start_of_turn>user\nHi<end_of_turn>", &specials);
        let got = render(&parts);
        assert_eq!(
            got,
            vec![
                ("<start_of_turn>".to_string(), true),
                ("user\nHi".to_string(), false),
                ("<end_of_turn>".to_string(), true),
            ]
        );
    }

    #[test]
    fn chatml_tokens_split() {
        let specials = trie(&["<|im_start|>", "<|im_end|>"]);
        let parts = split_specials(b"<|im_start|>user<|im_end|>", &specials);
        assert_eq!(
            render(&parts),
            vec![
                ("<|im_start|>".to_string(), true),
                ("user".to_string(), false),
                ("<|im_end|>".to_string(), true),
            ]
        );
    }

    #[test]
    fn longest_match_wins() {
        let specials = trie(&["<s>", "<start_of_turn>"]);
        let parts = split_specials(b"<start_of_turn>x", &specials);
        assert_eq!(parts[0].text, b"<start_of_turn>");
        assert!(parts[0].is_special);
    }

    #[test]
    fn ties_and_prefixes_are_leftmost_longest() {
        let specials = trie(&["ab", "abc", "b"]);
        let parts = split_specials(b"zabcz", &specials);
        assert_eq!(
            render(&parts),
            vec![
                ("z".to_string(), false),
                ("abc".to_string(), true),
                ("z".to_string(), false),
            ]
        );
    }

    #[test]
    fn empty_and_unmatched_inputs() {
        let empty = trie(&[]);
        let parts = split_specials(b"plain text", &empty);
        assert_eq!(parts.len(), 1);
        assert!(!parts[0].is_special);

        let specials = trie(&["<x>"]);
        let parts = split_specials(b"plain text", &specials);
        assert_eq!(render(&parts), vec![("plain text".to_string(), false)]);

        let parts = split_specials(b"", &specials);
        assert!(parts.is_empty());
    }

    #[test]
    fn specials_are_matched_at_byte_positions_inside_utf8() {
        // Go scans byte offsets, so a special token can begin mid-sequence in
        // an invalid string. This is preserved even though it looks odd.
        let specials = trie(&["<x>"]);
        let text = b"a\xFF<x>b";
        let parts = split_specials(text, &specials);
        let specials_seen: Vec<bool> = parts.iter().map(|p| p.is_special).collect();
        assert_eq!(specials_seen, vec![false, true, false]);
    }

    #[test]
    fn special_shape_is_byte_based() {
        assert!(is_special_shape(b"<s>"));
        assert!(is_special_shape(b"<0x41>"));
        assert!(!is_special_shape(b"<>"));
        assert!(!is_special_shape(b"<ab"));
        assert!(!is_special_shape(b"ab>"));
    }
}
