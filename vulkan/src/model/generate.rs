//! `mantle_engine::generate::Model` implementation for `VulkanModel`.

use mantle_engine::generate::{Model, token_id};

use super::VulkanModel;
use crate::error::VulkanError;

impl Model for VulkanModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        VulkanModel::forward_token(self, token_id(id)?).map_err(|e: VulkanError| e.to_string())
    }

    fn forward_token_into(&mut self, id: i32, logits: &mut Vec<f32>) -> Result<(), String> {
        self.decode_logits_into(token_id(id)?, logits)
            .map_err(|e| e.to_string())
    }

    fn reset(&mut self) {
        VulkanModel::reset(self);
    }

    fn rewind(&mut self, pos: usize) -> bool {
        VulkanModel::rewind(self, pos)
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let tokens = ids
            .iter()
            .copied()
            .map(token_id)
            .collect::<Result<Vec<u32>, String>>()?;
        VulkanModel::prefill(self, &tokens).map_err(|e: VulkanError| e.to_string())
    }

    fn prefill_embeds(
        &mut self,
        ids: &[i32],
        rows: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        self.prefill_media(ids, rows, None, 0)
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &mantle_engine::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        if prompt.bidirectional_image_attn {
            return Err("Vulkan does not support bidirectional decoder image attention".into());
        }
        self.prefill_media(
            &prompt.tokens,
            &prompt.embeds,
            prompt.positions_3d.as_deref(),
            prompt.rope_delta,
        )
    }

    fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        let mut tokens = Vec::with_capacity(ids.len());
        for &id in ids {
            match token_id(id) {
                Ok(t) => tokens.push(t),
                Err(e) => return Some(Err(e)),
            }
        }
        VulkanModel::forward_block(self, &tokens)
    }

    fn commit_block(&mut self, keep: usize) -> Result<(), String> {
        VulkanModel::commit_block(self, keep).map_err(|e: VulkanError| e.to_string())
    }

    fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
        let tok = match token_id(id) {
            Ok(t) => t,
            Err(e) => return Some(Err(e)),
        };
        Some(
            VulkanModel::forward_token_greedy(self, tok)
                .map(|id| id as i32)
                .map_err(|e: VulkanError| e.to_string()),
        )
    }
}
