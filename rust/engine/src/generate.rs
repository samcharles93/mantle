//! Token generation loop.
//!
//! Port of `Generator.generatePlain` and `commitGenerated`
//! (`internal/inference/speculative.go:129`) plus the stop-token set
//! (`engine.go:398`).
//!
//! Two details are deliberately preserved:
//!
//! - After the last committed token the Go loop still runs one forward pass and
//!   one sample before the loop condition fails. That advances the model state
//!   and consumes one RNG draw, so a following `run` continues from the same
//!   place. This loop keeps doing both.
//! - Streaming is emitted per token here. Go batches tokens by count, decoded
//!   length and a 40 ms latency window; concatenated output is identical, only
//!   chunk boundaries differ, and the boundaries are wall-clock dependent.

use std::collections::BTreeSet;

use mantle_decoding::sampler::Sampler;

/// The model surface the loop needs. Batched prefill is a runtime concern; the
/// default falls back to one token at a time.
pub trait Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String>;
    fn reset(&mut self);
}

/// Token decoding for stream output.
pub trait Decoder {
    fn decode(&self, ids: &[i32]) -> Result<String, String>;
    /// Vocabulary size when the tokenizer exposes one. Go uses it to size the
    /// stop-token bitmap; without it the stop set is a map of ids.
    fn vocab_size(&self) -> Option<usize> {
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub tokens_generated: usize,
    pub prompt_duration: std::time::Duration,
    pub generation_duration: std::time::Duration,
}

enum StopSet {
    Bitmap(Vec<bool>),
    Set(BTreeSet<i32>),
}

impl StopSet {
    fn new(ids: &[i32], vocab: Option<usize>) -> Self {
        match vocab {
            Some(n) if n > 0 => {
                let mut bitmap = vec![false; n];
                for &id in ids {
                    if id >= 0 && (id as usize) < n {
                        bitmap[id as usize] = true;
                    }
                }
                Self::Bitmap(bitmap)
            }
            _ => Self::Set(ids.iter().copied().filter(|&id| id >= 0).collect()),
        }
    }

    fn contains(&self, id: i32) -> bool {
        match self {
            Self::Bitmap(bitmap) => id >= 0 && (id as usize) < bitmap.len() && bitmap[id as usize],
            Self::Set(set) => set.contains(&id),
        }
    }
}

/// A generation session over a model and sampler.
pub struct Generator<M, D> {
    model: M,
    sampler: Sampler,
    decoder: D,
    context: Vec<i32>,
    stop_ids: Vec<i32>,
    stop: StopSet,
}

impl<M: Model, D: Decoder> Generator<M, D> {
    pub fn new(model: M, sampler: Sampler, decoder: D, stop_tokens: Vec<i32>) -> Self {
        let stop = StopSet::new(&stop_tokens, decoder.vocab_size());
        Self {
            model,
            sampler,
            decoder,
            context: Vec::new(),
            stop_ids: stop_tokens,
            stop,
        }
    }

    pub fn context(&self) -> &[i32] {
        &self.context
    }

    /// The wrapped model, for inspection by callers and tests.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Drop model and context state.
    pub fn reset(&mut self) {
        self.model.reset();
        self.context.clear();
    }

    /// Generate up to `steps` tokens after `all_tokens`.
    ///
    /// `steps < 0` means unbounded (Go uses a million-token cap); `steps == 0`
    /// processes the prompt and returns without generating.
    pub fn run(
        &mut self,
        all_tokens: &[i32],
        steps: i64,
        mut stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        let mut stats = Stats::default();

        let mismatch = self.context.len() > all_tokens.len()
            || all_tokens.iter().zip(&self.context).any(|(a, b)| a != b);
        if mismatch {
            self.model.reset();
            self.context.clear();
        }

        let prompt_started = std::time::Instant::now();
        let start = self.context.len();
        let new_tokens = &all_tokens[start..];
        let mut logits = Vec::new();
        for &id in new_tokens {
            logits = self.model.forward_token(id)?;
        }
        stats.prompt_tokens = new_tokens.len();
        stats.prompt_duration = prompt_started.elapsed();
        self.context.extend_from_slice(new_tokens);

        let limit: usize = if steps < 0 { 1_000_000 } else { steps as usize };
        if limit == 0 {
            return Ok((self.context.clone(), stats));
        }

        let generation_started = std::time::Instant::now();
        let mut next = self
            .sampler
            .sample(&mut logits, &self.context, &self.stop_ids);
        while stats.tokens_generated < limit {
            // Sampler indices are token ids; a vocabulary never exceeds i32.
            let tok = next as i32;
            if self.stop.contains(tok) {
                break;
            }
            self.context.push(tok);
            stats.tokens_generated += 1;
            if let Some(callback) = stream.as_mut()
                && let Ok(text) = self.decoder.decode(&[tok])
                && !text.is_empty()
            {
                (*callback)(&text);
            }
            // Go forwards and samples once more even when the limit is reached;
            // the model state and RNG position depend on it.
            logits = self.model.forward_token(tok)?;
            next = self
                .sampler
                .sample(&mut logits, &self.context, &self.stop_ids);
        }

        stats.generation_duration = generation_started.elapsed();
        Ok((self.context.clone(), stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_decoding::sampler::{SamplerConfig, SplitMix64};

    struct FakeModel {
        seq: Vec<Vec<f32>>,
        i: usize,
        resets: usize,
    }

    impl FakeModel {
        fn new(seq: Vec<Vec<f32>>) -> Self {
            Self {
                seq,
                i: 0,
                resets: 0,
            }
        }
    }

    impl Model for FakeModel {
        fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
            let out = self
                .seq
                .get(self.i)
                .cloned()
                .ok_or_else(|| "exhausted".to_string())?;
            self.i += 1;
            Ok(out)
        }

        fn reset(&mut self) {
            self.i = 0;
            self.resets += 1;
        }
    }

    struct FakeDecoder;

    impl Decoder for FakeDecoder {
        fn decode(&self, ids: &[i32]) -> Result<String, String> {
            Ok(format!("<{}>", ids[0]))
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        })
    }

    fn logits(picks: &[usize]) -> Vec<Vec<f32>> {
        picks
            .iter()
            .map(|&p| {
                let mut v = vec![0.0f32; 8];
                v[p] = 10.0;
                v
            })
            .collect()
    }

    #[test]
    fn greedy_generates_until_stop() {
        // Prompt one token consumes seq[0]; then tokens 3, 5, 2 are sampled.
        let model = FakeModel::new(logits(&[3, 5, 2, 7]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![2]);
        let (out, stats) = g.run(&[0], 10, None).unwrap();
        assert_eq!(out, vec![0, 3, 5]);
        assert_eq!(stats.tokens_generated, 2);
        assert_eq!(stats.prompt_tokens, 1);
    }

    #[test]
    fn steps_zero_only_prefills() {
        // Both prompt tokens are forwarded even though no token is generated.
        let model = FakeModel::new(logits(&[3, 4]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let (out, stats) = g.run(&[0, 1], 0, None).unwrap();
        assert_eq!(out, vec![0, 1]);
        assert_eq!(stats.tokens_generated, 0);
    }

    #[test]
    fn steps_caps_generation() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6, 7]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let (out, stats) = g.run(&[0], 2, None).unwrap();
        assert_eq!(out, vec![0, 3, 4]);
        assert_eq!(stats.tokens_generated, 2);
    }

    #[test]
    fn changed_prompt_resets_model_and_context() {
        let model = FakeModel::new(logits(&[3, 4, 3, 4]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let _ = g.run(&[0], 1, None).unwrap();
        let (out, _) = g.run(&[9, 9], 1, None).unwrap();
        // Reset happened, so the second run starts from the new prompt.
        assert_eq!(out, vec![9, 9, 4]);
    }

    #[test]
    fn extended_prompt_reuses_context() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let _ = g.run(&[0], 1, None).unwrap();
        // The new prompt extends the previous context, so no reset happens and
        // the model continues from its existing state.
        let (out, _) = g.run(&[0, 3, 1], 1, None).unwrap();
        assert_eq!(out, vec![0, 3, 1, 5]);
    }

    #[test]
    fn streams_decoded_tokens() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![5]);
        let mut text = String::new();
        let _ = g
            .run(&[0], 10, Some(&mut |s: &str| text.push_str(s)))
            .unwrap();
        assert_eq!(text, "<3><4>");
    }

    #[test]
    fn stop_id_outside_vocab_is_not_a_stop() {
        struct VocabDecoder;
        impl Decoder for VocabDecoder {
            fn decode(&self, ids: &[i32]) -> Result<String, String> {
                Ok(format!("<{}>", ids[0]))
            }
            fn vocab_size(&self) -> Option<usize> {
                Some(8)
            }
        }
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), VocabDecoder, vec![100]);
        let (out, stats) = g.run(&[0], 2, None).unwrap();
        assert_eq!(out, vec![0, 3, 4]);
        assert_eq!(stats.tokens_generated, 2);
    }

    #[test]
    fn seeded_generator_is_deterministic() {
        let cfg = SamplerConfig {
            seed: 7,
            temperature: 0.8,
            top_k: 8,
            top_p: 1.0,
            ..Default::default()
        };
        let seq: Vec<Vec<f32>> = (0..16)
            .map(|i| (0..8).map(|j| ((i * 8 + j) % 5) as f32).collect())
            .collect();
        let mut a = Generator::new(
            FakeModel::new(seq.clone()),
            Sampler::with_rng(cfg, Box::new(SplitMix64::new(7))),
            FakeDecoder,
            vec![],
        );
        let mut b = Generator::new(
            FakeModel::new(seq),
            Sampler::with_rng(cfg, Box::new(SplitMix64::new(7))),
            FakeDecoder,
            vec![],
        );
        let (oa, _) = a.run(&[0], 5, None).unwrap();
        let (ob, _) = b.run(&[0], 5, None).unwrap();
        assert_eq!(oa, ob);
    }
}
