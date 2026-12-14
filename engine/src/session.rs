//! Multi-turn generation session with BPE-safe incremental prompt encoding.
//!
//! Wraps [`Generator`] so a multi-turn conversation (interactive chat, server,
//! or library caller) reuses the model's KV cache across turns without
//! re-encoding previously generated text. On a follow-up turn whose rendered
//! prompt starts with `last_prompt + last_gen_text`, only the new suffix is
//! encoded and appended to the cached context; if a full re-encode disagrees
//! with the cached token prefix (for example, a BPE merge crossing the
//! boundary between generated text and template markup), the session falls
//! back to the full tokenization. The generator then keeps the cache up to the
//! first token that differs, when the model can rewind, and prefills the rest.

use std::sync::atomic::AtomicBool;

use mantle_decoding::sampler::Sampler;

use crate::generate::{Decoder, Generator, Model, Stats};
use crate::lookup::PromptLookup;

/// Text encoder paired with [`Decoder`] for multi-turn [`Session`] runs.
pub trait Encoder {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String>;
}

/// Output of one generation turn.
#[derive(Clone, Debug)]
pub struct TurnResult {
    /// Complete context token sequence after the turn (prompt + generated).
    pub tokens: Vec<i32>,
    /// Raw decoded text emitted during this turn (empty when `steps == 0`).
    pub generated_text: String,
    /// Prompt, decode, and cancellation statistics.
    pub stats: Stats,
}

/// Reusable multi-turn generation session over a [`Model`] and codec.
pub struct Session<M, C> {
    generator: Generator<M, C>,
    last_prompt: String,
    last_gen_text: String,
}

impl<M: Model, C: Encoder + Decoder> Session<M, C> {
    pub fn new(model: M, sampler: Sampler, codec: C, stop_tokens: Vec<i32>) -> Self {
        Self {
            generator: Generator::new(model, sampler, codec, stop_tokens),
            last_prompt: String::new(),
            last_gen_text: String::new(),
        }
    }

    pub fn context(&self) -> &[i32] {
        self.generator.context()
    }

    pub fn model(&self) -> &M {
        self.generator.model()
    }

    pub fn model_mut(&mut self) -> &mut M {
        self.generator.model_mut()
    }

    /// Draft by prompt lookup on later turns; `None` turns it off.
    pub fn set_lookup(&mut self, lookup: Option<PromptLookup>) {
        self.generator.set_lookup(lookup);
    }

    /// Replace sampling parameters for subsequent turns without dropping KV state.
    pub fn set_sampler(&mut self, sampler: Sampler) {
        self.generator.set_sampler(sampler);
    }

    /// Clear model KV state and tracked conversation prefix.
    pub fn reset(&mut self) {
        self.generator.reset();
        self.last_prompt.clear();
        self.last_gen_text.clear();
    }

    /// Prefill `tokens` (reusing any matching KV prefix via `rewind`) and
    /// return the final position's raw logits plus the count of newly prefilled
    /// tokens. Clears tracked text prefix so subsequent text turns re-encode
    /// safely against the updated token context.
    pub fn prefill_logits(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        self.last_prompt.clear();
        self.last_gen_text.clear();
        self.generator.prefill_logits(tokens)
    }

    /// Encode `prompt`, reusing cached context tokens when `prompt` extends
    /// `last_prompt + last_gen_text` without altering the token prefix.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<i32>, String> {
        let cached = self.generator.context();
        let mut incremental = None;
        if !self.last_prompt.is_empty()
            && let Some(after_prompt) = prompt.strip_prefix(self.last_prompt.as_str())
            && let Some(new_content) = after_prompt.strip_prefix(self.last_gen_text.as_str())
        {
            if new_content.is_empty() {
                incremental = Some(cached.to_vec());
            } else if let Ok(new_ids) = self.generator.decoder().encode(new_content) {
                let mut combined = Vec::with_capacity(cached.len() + new_ids.len());
                combined.extend_from_slice(cached);
                combined.extend_from_slice(&new_ids);
                incremental = Some(combined);
            }
        }

        if let Some(ids) = incremental
            && ids.len() >= cached.len()
        {
            if let Ok(full_ids) = self.generator.decoder().encode(prompt)
                && full_ids.len() >= cached.len()
                && !full_ids.starts_with(cached)
            {
                return Ok(full_ids);
            }
            return Ok(ids);
        }

        self.generator.decoder().encode(prompt)
    }

    /// Run one text turn, reusing the KV cache across turns when possible.
    pub fn generate(
        &mut self,
        prompt: &str,
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        let ids = self.encode_prompt(prompt)?;
        self.run_encoded(prompt, &ids, None, steps, cancel, stream)
    }

    /// Run one text turn from tokens the caller already encoded with
    /// [`Self::encode_prompt`], so it can check them against the context
    /// limit before any work starts.
    pub fn generate_tokens(
        &mut self,
        prompt: &str,
        tokens: &[i32],
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        self.run_encoded(prompt, tokens, None, steps, cancel, stream)
    }

    /// Run one turn with pre-expanded tokens and optional per-position media
    /// embedding overrides.
    pub fn generate_with_embeds(
        &mut self,
        prompt: &str,
        tokens: &[i32],
        embeds: &[Option<Vec<f32>>],
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        self.run_encoded(prompt, tokens, Some(embeds), steps, cancel, stream)
    }

    fn run_encoded(
        &mut self,
        prompt: &str,
        tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        steps: i64,
        cancel: Option<&AtomicBool>,
        mut stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        let mut generated_text = String::new();
        let (all_tokens, stats) = {
            let mut capture = |chunk: &str| {
                generated_text.push_str(chunk);
                if let Some(cb) = stream.as_mut() {
                    (**cb)(chunk);
                }
            };
            self.generator
                .run_cancellable(tokens, embeds, steps, cancel, Some(&mut capture))?
        };
        if !stats.cancelled || stats.prompt_tokens > 0 || stats.tokens_generated > 0 {
            self.last_prompt.clear();
            self.last_prompt.push_str(prompt);
            self.last_gen_text.clear();
            self.last_gen_text.push_str(&generated_text);
        }
        Ok(TurnResult {
            tokens: all_tokens,
            generated_text,
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use mantle_decoding::sampler::{Sampler, SamplerConfig};

    use super::*;

    /// One-byte-per-token codec for deterministic multi-turn tests, with an
    /// optional bigram merge (`ab` -> 200) to exercise BPE boundary mismatches.
    struct MockCodec {
        merge_ab: bool,
    }

    impl Encoder for MockCodec {
        fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
            let bytes = text.as_bytes();
            let mut out = Vec::with_capacity(bytes.len());
            let mut i = 0;
            while i < bytes.len() {
                if self.merge_ab && i + 1 < bytes.len() && bytes[i] == b'a' && bytes[i + 1] == b'b'
                {
                    out.push(200);
                    i += 2;
                } else {
                    out.push(i32::from(bytes[i]));
                    i += 1;
                }
            }
            Ok(out)
        }
    }

    impl Decoder for MockCodec {
        fn decode(&self, ids: &[i32]) -> Result<String, String> {
            let mut bytes = Vec::with_capacity(ids.len());
            for &id in ids {
                if id == 200 {
                    bytes.extend_from_slice(b"ab");
                } else if (0..=127).contains(&id) {
                    bytes.push(id as u8);
                }
            }
            String::from_utf8(bytes).map_err(|e| e.to_string())
        }
    }

    fn one_hot(vocab: usize, target: i32) -> Vec<f32> {
        let mut v = vec![-1.0f32; vocab];
        v[target as usize] = 10.0;
        v
    }

    struct ScriptedModel {
        outputs: Vec<i32>,
        cursor: usize,
        resets: usize,
        forwarded: Vec<i32>,
    }

    impl ScriptedModel {
        fn new(outputs: Vec<i32>) -> Self {
            Self {
                outputs,
                cursor: 0,
                resets: 0,
                forwarded: Vec::new(),
            }
        }
    }

    impl Model for ScriptedModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.forwarded.push(id);
            let next = self
                .outputs
                .get(self.cursor)
                .copied()
                .unwrap_or(i32::from(b'!'));
            self.cursor += 1;
            Ok(one_hot(256, next))
        }

        fn reset(&mut self) {
            self.resets += 1;
            self.cursor = 0;
            self.forwarded.clear();
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        })
    }

    #[test]
    fn multi_turn_reuses_kv_cache_and_encodes_only_new_suffix() {
        // Turn 1 prompt: "hi" (2 tokens) -> generates "a", then stop '!'
        // Turn 2 prompt: "hi" + "a" + "yo" -> only "yo" (2 tokens) should prefill.
        let outputs = vec![
            0,               // prompt 'h'
            i32::from(b'a'), // prompt 'i' -> samples 'a'
            i32::from(b'!'), // gen 'a' -> samples stop '!'
            0,               // turn 2 suffix 'y'
            i32::from(b'z'), // turn 2 suffix 'o' -> samples 'z'
            i32::from(b'!'), // gen 'z' -> samples stop '!'
        ];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );

        let t1 = session.generate("hi", 8, None, None).unwrap();
        assert_eq!(t1.generated_text, "a");
        assert_eq!(t1.stats.prompt_tokens, 2);
        assert_eq!(session.model().resets, 0);

        let t2 = session.generate("hiayo", 8, None, None).unwrap();
        assert_eq!(t2.generated_text, "z");
        assert_eq!(t2.stats.prompt_tokens, 2);
        assert_eq!(session.model().resets, 0);
    }

    #[test]
    fn bpe_boundary_divergence_triggers_clean_reencode_and_reset() {
        // Turn 1 prompt "x" -> generates "a", then stop '!'. Cached context is [x, a].
        // Turn 2 prompt "xab": full re-encode merges "ab" -> [x, 200], which does not
        // start with [x, a]. Session falls back to full_ids and resets cleanly.
        let outputs = vec![
            i32::from(b'a'), // prompt 'x' -> 'a'
            i32::from(b'!'), // gen 'a' -> stop
        ];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: true },
            vec![i32::from(b'!')],
        );
        let t1 = session.generate("x", 4, None, None).unwrap();
        assert_eq!(t1.generated_text, "a");
        assert_eq!(session.context(), &[i32::from(b'x'), i32::from(b'a')]);

        let ids = session.encode_prompt("xab").unwrap();
        assert_eq!(ids, vec![i32::from(b'x'), 200]);

        let t2 = session.generate("xab", 0, None, None).unwrap();
        assert_eq!(session.model().resets, 1);
        assert_eq!(t2.stats.prompt_tokens, 2);
    }

    #[test]
    fn reset_clears_kv_and_prefix_state() {
        let outputs = vec![i32::from(b'a'), i32::from(b'!')];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        session.generate("x", 4, None, None).unwrap();
        session.reset();
        assert!(session.context().is_empty());
        assert_eq!(session.model().resets, 1);
    }

    #[test]
    fn cancellation_preserves_partial_text_and_allows_followup_turn() {
        let outputs = vec![
            i32::from(b'a'),
            i32::from(b'b'),
            i32::from(b'c'),
            i32::from(b'!'),
        ];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        let cancel = AtomicBool::new(false);
        let mut seen = String::new();
        let mut cb = |s: &str| {
            seen.push_str(s);
            if seen.len() == 1 {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let t1 = session
            .generate("x", 8, Some(&cancel), Some(&mut cb))
            .unwrap();
        assert!(t1.stats.cancelled);
        assert_eq!(t1.generated_text, "a");
        assert_eq!(seen, "a");

        // Follow-up turn continues from "xa" without resetting KV state.
        session.set_sampler(greedy());
        let t2 = session.generate("xay", 0, None, None).unwrap();
        assert_eq!(t2.stats.prompt_tokens, 1);
        assert_eq!(session.model().resets, 0);
    }

    #[test]
    fn prefill_logits_updates_context_and_invalidates_text_prefix() {
        let outputs = vec![
            i32::from(b'a'),
            i32::from(b'b'),
            i32::from(b'c'),
            i32::from(b'!'),
        ];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        let (logits, n) = session.prefill_logits(&[10, 20]).unwrap();
        assert_eq!(n, 2);
        assert_eq!(logits.len(), 256);
        assert_eq!(session.context(), &[10, 20]);
    }
}
