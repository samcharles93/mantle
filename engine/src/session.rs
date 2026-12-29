use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use mantle_decoding::sampler::Sampler;
use mantle_decoding::think_budget::LogitProcessor;

use crate::generate::{CascadeStats, Decoder, Generator, LookupAdvance, Model, Stats};
use crate::lookup::{LookupIndex, PromptLookup};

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
}

impl<M: Model, C: Encoder + Decoder> Session<M, C> {
    pub fn new(model: M, sampler: Sampler, codec: C, stop_tokens: Vec<i32>) -> Self {
        Self {
            generator: Generator::new(model, sampler, codec, stop_tokens),
        }
    }

    pub fn context(&self) -> &[i32] {
        self.generator.context()
    }

    /// Replaces the tracked context token history after restoring driver state
    /// directly into the live model.
    pub fn set_context(&mut self, tokens: Vec<i32>) {
        self.generator.set_context(tokens);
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

    /// Attach a workspace token index to the prompt-lookup drafter. Does
    /// nothing when lookup drafting is disabled.
    pub fn set_lookup_index(&mut self, index: Option<Arc<LookupIndex>>) {
        self.generator.set_lookup_index(index);
    }

    /// Replace sampling parameters for subsequent turns without dropping KV state.
    pub fn set_sampler(&mut self, sampler: Sampler) {
        self.generator.set_sampler(sampler);
    }

    /// Enables or disables automatic turn-boundary prefix checkpointing during
    /// prefill. One-shot callers can pass `false` to keep every prompt in one
    /// prefill pass.
    pub fn set_checkpoint_prefix(&mut self, enabled: bool) {
        self.generator.set_checkpoint_prefix(enabled);
    }

    /// Returns whether automatic turn-boundary prefix checkpointing is enabled.
    pub fn checkpoint_prefix(&self) -> bool {
        self.generator.checkpoint_prefix()
    }

    /// Sets the minimum newly prefilled prefix length (before the tail margin)
    /// required to split prefill into two passes for an automatic checkpoint.
    pub fn set_min_checkpoint_prefix(&mut self, min_tokens: usize) {
        self.generator.set_min_checkpoint_prefix(min_tokens);
    }

    /// Returns the minimum newly prefilled prefix length for automatic
    /// turn-boundary checkpoints.
    pub fn min_checkpoint_prefix(&self) -> usize {
        self.generator.min_checkpoint_prefix()
    }

    /// Clear model KV state and tracked conversation prefix.
    pub fn reset(&mut self) {
        self.generator.reset();
    }

    /// Excise token span `[cut_start, cut_end)` from both the tracked context
    /// and the model's KV cache via RoPE-shifted splicing, without re-prefilling
    /// the surviving tail. Returns `false` (leaving state untouched) when
    /// unsupported or out of bounds.
    pub fn excise_range(&mut self, cut_start: usize, cut_end: usize) -> bool {
        self.generator.excise_range(cut_start, cut_end)
    }

    pub fn prefill_logits(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        self.generator.prefill_logits(tokens)
    }

    pub fn forward_slots(
        &mut self,
        tokens: &[i32],
        mask: &crate::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        self.generator
            .forward_slots(tokens, mask, code_slots, pointer_slots, state_width)
    }

    pub fn advance(&mut self, token: i32) -> Result<Vec<f32>, String> {
        self.generator.advance(token)
    }

    pub fn advance_sampled(
        &mut self,
        token: i32,
        sampler: &mut Sampler,
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> Result<i32, String> {
        self.generator
            .advance_sampled(token, sampler, recent, exclude_penalty)
    }

    pub fn advance_lookup(
        &mut self,
        anchor: i32,
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<Option<LookupAdvance>, String> {
        self.generator.advance_lookup(anchor, max_draft, sampler)
    }

    pub fn cascade_stats(&self) -> CascadeStats {
        self.generator.cascade_stats()
    }

    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<i32>, String> {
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
        self.run_encoded(&ids, None, steps, cancel, None, stream)
    }

    /// Run one text turn from tokens the caller already encoded with
    /// [`Self::encode_prompt`], so it can check them against the context
    /// limit before any work starts.
    pub fn generate_tokens(
        &mut self,
        _prompt: &str,
        tokens: &[i32],
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        self.run_encoded(tokens, None, steps, cancel, None, stream)
    }

    /// Run one text turn from tokens with an optional pre-sampling
    /// [`LogitProcessor`] hook.
    pub fn generate_tokens_with_processor(
        &mut self,
        _prompt: &str,
        tokens: &[i32],
        steps: i64,
        cancel: Option<&AtomicBool>,
        processor: Option<&mut dyn LogitProcessor>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        self.run_encoded(tokens, None, steps, cancel, processor, stream)
    }

    /// Run one turn with pre-expanded tokens and optional per-position media
    /// embedding overrides.
    pub fn generate_with_embeds(
        &mut self,
        _prompt: &str,
        tokens: &[i32],
        embeds: &[Option<Vec<f32>>],
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<TurnResult, String> {
        self.run_encoded(tokens, Some(embeds), steps, cancel, None, stream)
    }

    /// Run one turn with a pre-expanded multimodal prompt, preserving 3D MRoPE
    /// positions, `rope_delta`, and image attention metadata.
    pub fn generate_with_expanded(
        &mut self,
        _prompt: &str,
        expanded: &crate::multimodal::ExpandedPrompt,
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
                .run_expanded(expanded, steps, cancel, Some(&mut capture))?
        };
        Ok(TurnResult {
            tokens: all_tokens,
            generated_text,
            stats,
        })
    }

    fn run_encoded(
        &mut self,
        tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        steps: i64,
        cancel: Option<&AtomicBool>,
        processor: Option<&mut dyn LogitProcessor>,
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
            self.generator.run_with_processor(
                tokens,
                embeds,
                steps,
                cancel,
                processor,
                Some(&mut capture),
            )?
        };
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
    fn multi_turn_reuses_kv_cache_and_prefills_only_new_suffix() {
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
    fn continuation_does_not_add_an_extra_bos() {
        struct WithBos;
        impl Encoder for WithBos {
            fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
                Ok(std::iter::once(1)
                    .chain(text.bytes().map(i32::from))
                    .collect())
            }
        }
        impl Decoder for WithBos {
            fn decode(&self, ids: &[i32]) -> Result<String, String> {
                MockCodec { merge_ab: false }.decode(ids)
            }
        }
        let mut session =
            Session::new(ScriptedModel::new(vec![0, 0, 0]), greedy(), WithBos, vec![]);
        session.generate("a", 0, None, None).unwrap();
        let next = session.generate("ab", 0, None, None).unwrap();
        assert_eq!(next.tokens, [1, 97, 98]);
        assert_eq!(next.stats.prompt_tokens, 1);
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
        assert_eq!(
            session.model().forwarded,
            vec![i32::from(b'x'), i32::from(b'a'), i32::from(b'y')]
        );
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

    struct ExcisableModel {
        inner: ScriptedModel,
        excisions: Vec<(usize, usize)>,
        allow: bool,
    }

    impl Model for ExcisableModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.inner.forward_token(id)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }

        fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> bool {
            if !self.allow {
                return false;
            }
            self.excisions.push((cut_start, cut_end));
            true
        }
    }

    #[test]
    fn excise_range_compacts_context_and_avoids_tail_reprefill() {
        // Turn 1 prompt: "sinkMIDtail" (11 bytes) -> generates '!' (stop)
        let mut session = Session::new(
            ExcisableModel {
                inner: ScriptedModel::new(vec![i32::from(b'!')]),
                excisions: Vec::new(),
                allow: true,
            },
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        let t1 = session.generate("sinkMIDtail", 4, None, None).unwrap();
        assert_eq!(t1.stats.prompt_tokens, 11);

        // Sink guard refuses cutting into positions 0..4 without touching state.
        assert!(!session.excise_range(0, 4));
        assert!(!session.excise_range(3, 7));
        assert_eq!(session.context().len(), 11);

        // Excising "MID" [4..7) leaves "sinktail" (8 tokens) cached.
        assert!(session.excise_range(4, 7));
        assert_eq!(session.model().excisions, vec![(4, 7)]);
        assert_eq!(session.context().len(), 8);

        // Next turn appends "NEW" -> only those 3 new tokens are prefilled.
        session.model_mut().inner.cursor = 0;
        let t2 = session.generate("sinktailNEW", 0, None, None).unwrap();
        assert_eq!(t2.stats.prompt_tokens, 3);
        assert_eq!(session.model().inner.resets, 0);
    }

    #[test]
    fn excise_range_leaves_context_intact_when_driver_refuses() {
        let mut session = Session::new(
            ExcisableModel {
                inner: ScriptedModel::new(vec![i32::from(b'!')]),
                excisions: Vec::new(),
                allow: false,
            },
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        session.generate("sinkMIDtail", 0, None, None).unwrap();
        let before = session.context().to_vec();
        assert!(!session.excise_range(4, 7));
        assert_eq!(session.context(), before.as_slice());
    }

    #[test]
    fn generate_tokens_with_logit_processor_enforces_think_budget() {
        use mantle_decoding::think_budget::{
            CloseReason, ThinkBudgetConfig, ThinkBudgetController, ThinkBudgetPolicy,
        };

        let open = i32::from(b'<');
        let close = i32::from(b'>');
        let outputs = vec![
            open,
            i32::from(b'a'),
            i32::from(b'b'),
            i32::from(b'c'),
            i32::from(b'X'),
            i32::from(b'!'),
        ];
        let mut session = Session::new(
            ScriptedModel::new(outputs),
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![open],
            close_tokens: vec![close],
            boundary_tokens: vec![],
            starts_inside_thinking: false,
            suppress_reopen: false,
            policy: ThinkBudgetPolicy::HardCutoff { budget: 2 },
        });
        let prompt = session.encode_prompt("p").unwrap();
        let turn = session
            .generate_tokens_with_processor("p", &prompt, 6, None, Some(&mut ctrl), None)
            .unwrap();
        assert_eq!(turn.generated_text, "<ab>X");
        assert_eq!(ctrl.stats().think_tokens, 2);
        assert_eq!(ctrl.stats().answer_tokens, 1);
        assert_eq!(ctrl.stats().close_reason, CloseReason::HardCap);
    }

    struct CheckpointingSessionModel {
        inner: ScriptedModel,
        prefill_lens: Vec<usize>,
        checkpoints: usize,
    }

    impl Model for CheckpointingSessionModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.inner.forward_token(id)
        }

        fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
            self.prefill_lens.push(ids.len());
            let mut logits = Vec::new();
            for &id in ids {
                logits = self.inner.forward_token(id)?;
            }
            Ok(logits)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }

        fn needs_checkpoint(&self) -> bool {
            true
        }

        fn checkpoint(&mut self) {
            self.checkpoints += 1;
        }
    }

    #[test]
    fn session_checkpoint_prefix_knobs_control_prefill_splits() {
        let mut session = Session::new(
            CheckpointingSessionModel {
                inner: ScriptedModel::new(vec![]),
                prefill_lens: Vec::new(),
                checkpoints: 0,
            },
            greedy(),
            MockCodec { merge_ab: false },
            vec![i32::from(b'!')],
        );
        let prompt = "a".repeat(38);

        assert!(session.checkpoint_prefix());
        session.set_checkpoint_prefix(false);
        assert!(!session.checkpoint_prefix());
        let t1 = session.generate(&prompt, 0, None, None).unwrap();
        assert_eq!(t1.stats.prompt_tokens, 38);
        assert_eq!(session.model().checkpoints, 0);
        assert_eq!(session.model().prefill_lens, vec![38]);

        session.reset();
        session.model_mut().prefill_lens.clear();
        session.set_checkpoint_prefix(true);
        session.set_min_checkpoint_prefix(64);
        assert_eq!(session.min_checkpoint_prefix(), 64);
        let t2 = session.generate(&prompt, 0, None, None).unwrap();
        assert_eq!(t2.stats.prompt_tokens, 38);
        assert_eq!(session.model().checkpoints, 0);
        assert_eq!(session.model().prefill_lens, vec![38]);
    }
}
