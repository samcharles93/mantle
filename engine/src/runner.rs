//! The model runner behind the generation loop.
//!
//! One construction point chooses the architecture-specific driver; callers
//! above it use the [`generate::Model`] trait and never branch on the model.

use crate::forward::{ForwardConfig, ForwardError, Model as DenseModel};
use crate::generate::{Model, SpeculativeDraft};
use crate::inkling::InklingModel;
use crate::kv::KvDtype;
use crate::runtime::Instance;

/// A loaded model the generation loop can drive.
pub enum Runner {
    Dense(Box<DenseModel>),
    Inkling(Box<InklingModel>),
}

impl Runner {
    /// Build the driver for an instance's architecture using its default loop
    /// count (the configured latent-loop count when present, or one pass for
    /// block-residual looped models).
    pub fn load(instance: Instance) -> Result<Self, ForwardError> {
        let passes = if instance.config.latent_loop.is_some() {
            instance.config.default_loop_passes()
        } else {
            1
        };
        Self::load_with_passes(instance, passes)
    }

    /// Build the driver with an explicit loop pass count, validated against
    /// the checkpoint's maximum for looped architectures.
    pub fn load_with_passes(instance: Instance, passes: usize) -> Result<Self, ForwardError> {
        if instance.config.arch == "inkling2_loop" {
            let cache = instance.config.cache_type;
            if cache != KvDtype::F32 {
                let name = match cache {
                    KvDtype::F32 => "f32",
                    KvDtype::F16 => "f16",
                    KvDtype::Q8 => "q8",
                };
                return Err(ForwardError::Unsupported {
                    tensor: "inkling2_loop".to_string(),
                    message: format!("cache type {name} is not supported by this driver; use f32"),
                });
            }
            InklingModel::new(instance, passes)
                .map(|model| Self::Inkling(Box::new(model)))
                .map_err(|message| ForwardError::Unsupported {
                    tensor: "inkling".to_string(),
                    message,
                })
        } else {
            let mut config = ForwardConfig::from_instance(&instance);
            if instance.config.latent_loop.is_some() {
                config.loop_passes = Some(passes);
            }
            DenseModel::with_config(instance, config).map(|model| Self::Dense(Box::new(model)))
        }
    }

    pub fn instance(&self) -> &Instance {
        match self {
            Self::Dense(model) => model.instance(),
            Self::Inkling(model) => model.instance(),
        }
    }

    /// Gives the instance back. To run with changed weights, swap them on the
    /// instance (see [`Instance::weight_slots`]) and load a new runner over it,
    /// so scratch sized from the weights is rebuilt the way a load builds it.
    pub fn into_instance(self) -> Instance {
        match self {
            Self::Dense(model) => model.into_instance(),
            Self::Inkling(model) => model.into_instance(),
        }
    }

    /// Bytes of KV cache the model holds once `context` positions are stored,
    /// from whichever caches this architecture's driver owns.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        match self {
            Self::Dense(model) => model.kv_cache_bytes(context),
            Self::Inkling(model) => model.kv_cache_bytes(context),
        }
    }

    /// Lowers the context limit before generation; never raises it.
    pub fn limit_context(&mut self, context: usize) {
        match self {
            Self::Dense(model) => model.limit_context(context),
            Self::Inkling(model) => model.limit_context(context),
        }
    }

    /// The shared forward decoder, for per-token trace and batching.
    pub fn dense_mut(&mut self) -> Option<&mut DenseModel> {
        match self {
            Self::Dense(model) => Some(model.as_mut()),
            Self::Inkling(_) => None,
        }
    }

    /// Whether SpeCache proxy-guided sparse attention is supported on this driver.
    pub fn supports_specache(&self) -> bool {
        match self {
            Self::Dense(model) => model.supports_specache(),
            Self::Inkling(_) => false,
        }
    }

    /// Whether prompt-lookup draft-and-verify is supported on this driver.
    pub fn supports_lookup(&self) -> bool {
        match self {
            Self::Dense(model) => model.supports_lookup(),
            Self::Inkling(_) => false,
        }
    }
}

impl Model for Runner {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model.forward_token(id).map_err(|err| err.to_string()),
            Self::Inkling(model) => model.forward_token(id),
        }
    }

    fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
        self.dense_mut()?.forward_token_greedy(id)
    }

    fn forward_token_into(&mut self, id: i32, logits: &mut Vec<f32>) -> Result<(), String> {
        match self {
            Self::Dense(model) => model.forward_token_into(id, logits),
            Self::Inkling(model) => model.forward_token_into(id, logits),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Dense(model) => model.reset(),
            Self::Inkling(model) => model.reset(),
        }
    }

    fn rewind(&mut self, pos: usize) -> bool {
        match self {
            Self::Dense(model) => model.rewind(pos),
            Self::Inkling(model) => model.rewind(pos),
        }
    }

    fn needs_checkpoint(&self) -> bool {
        match self {
            Self::Dense(model) => model.needs_checkpoint(),
            Self::Inkling(_) => true,
        }
    }

    fn checkpoint(&mut self) {
        match self {
            Self::Dense(model) => model.checkpoint(),
            Self::Inkling(model) => model.checkpoint(),
        }
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        match self {
            Self::Dense(model) => model.rewind_to(pos),
            Self::Inkling(model) => model.rewind_to(pos),
        }
    }

    fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> bool {
        match self {
            Self::Dense(model) => model.excise_kv(cut_start, cut_end).is_ok(),
            Self::Inkling(_) => false,
        }
    }

    fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &crate::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        match self {
            Self::Dense(model) => crate::prefill::forward_slots(
                model,
                ids,
                mask,
                code_slots,
                pointer_slots,
                state_width,
            )
            .map_err(|err| err.to_string()),
            Self::Inkling(_) => {
                Err("looped Inkling driver does not support decision slot forward".to_string())
            }
        }
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model.prefill(ids).map_err(|err| err.to_string()),
            Self::Inkling(model) => model.prefill(ids),
        }
    }

    fn prefill_fallback(&self) -> Option<String> {
        match self {
            Self::Dense(model) => model.prefill_stats().fallback_reason.clone(),
            // The looped decoder runs its own pass and does not record the
            // batching decision yet.
            Self::Inkling(_) => None,
        }
    }

    fn prefill_embeds(
        &mut self,
        ids: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model
                .prefill_embeds(ids, embeds)
                .map_err(|err| err.to_string()),
            Self::Inkling(_) => Err(
                "inkling2_loop: no media splice; this driver does not accept input \
                 embedding overrides"
                    .to_string(),
            ),
        }
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Dense(model) => model
                .prefill_multimodal(prompt)
                .map_err(|err| err.to_string()),
            Self::Inkling(_) => Err(
                "inkling2_loop: no media splice; this driver does not accept multimodal prompts"
                    .to_string(),
            ),
        }
    }

    fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        match self {
            Self::Dense(model) => Model::forward_block(model.as_mut(), ids),
            Self::Inkling(_) => None,
        }
    }

    fn commit_block(&mut self, keep: usize) -> Result<(), String> {
        match self {
            Self::Dense(model) => Model::commit_block(model.as_mut(), keep),
            Self::Inkling(_) => Err("inkling2_loop does not run verify blocks".to_string()),
        }
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        match self {
            Self::Dense(model) => model.speculative_draft(),
            Self::Inkling(_) => None,
        }
    }

    fn prefetch_tokens(&mut self, ids: &[i32]) {
        if let Self::Dense(model) = self {
            Model::prefetch_tokens(model.as_mut(), ids);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::{LoadOptions, load_model};
    use std::path::Path;

    #[test]
    fn inkling_refuses_a_non_f32_cache() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        let options = LoadOptions {
            cache_type: KvDtype::F16,
            ..LoadOptions::default()
        };
        let instance = load_model(&path, 0, &options).expect("load tiny");
        let error = match Runner::load(instance) {
            Ok(_) => panic!("a non-f32 cache must be refused"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("inkling2_loop"), "{error}");
        assert!(error.contains("f16"), "{error}");
        assert!(error.contains("use f32"), "{error}");
    }
}
