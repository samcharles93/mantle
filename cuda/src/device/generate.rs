//! The engine's token-generation interface over the device model, so the
//! sampler, stop sets and streaming in `engine::generate` drive CUDA exactly as
//! they drive the CPU forward.

use mantle_engine::generate::{
    Model, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator, accept_block,
};

use super::{DeviceError, DeviceModel};

fn token_id(id: i32) -> Result<u32, String> {
    u32::try_from(id).map_err(|_| format!("token id {id} is negative"))
}

struct DraftSetup {
    pos: usize,
    n: usize,
    batch_i32: Vec<i32>,
    batch_u32: Vec<u32>,
}

impl DeviceModel {
    fn take_reset_error(&mut self) -> Result<(), String> {
        match self.reset_error.take() {
            Some(error) => Err(format!("device reset failed: {error}")),
            None => Ok(()),
        }
    }

    fn run_mtp_draft(
        &mut self,
        anchor: i32,
        mut n: usize,
        sample_draft: Option<super::mtp::DraftSampler<'_>>,
    ) -> Result<DraftSetup, String> {
        self.take_reset_error()?;
        let anchor_u32 = token_id(anchor)?;
        let pos = self.pos;
        let room = self.room();
        let Some(mut mtp) = self.mtp.take() else {
            return Err("cuda mtp: no drafter loaded".to_string());
        };
        let max_draft = mtp.config().block_size.saturating_sub(1);
        n = n.min(max_draft).min(room);
        if n == 0 {
            self.mtp = Some(mtp);
            return Err("cuda mtp: no room for a speculative round".to_string());
        }
        if mtp.position() != pos {
            let draft_pos = mtp.position();
            self.mtp = Some(mtp);
            return Err(format!(
                "cuda mtp: draft holds {draft_pos} positions, target holds {pos}"
            ));
        }

        let keep_vocab = self.output_vocab_len();
        let embed_norm = self
            .looped
            .as_deref()
            .and_then(super::looped::DeviceLooped::embedding_norm_buf);
        let draft_res = mtp.draft_block(
            &self.cuda,
            &self.blas,
            self.mma_terms,
            self.int8_decode,
            anchor_u32,
            n,
            &self.embedding,
            self.resident_embedding.as_ref(),
            embed_norm,
            self.rms_epsilon,
            self.embedding_multiplier,
            self.mu_p_scale,
            &self.output,
            self.lm_head_multiplier,
            self.final_logit_softcap,
            keep_vocab,
            &mut self.scratch.logits,
            &mut self.scratch.argmax_idx,
            &mut self.scratch.host_logits,
            false,
            sample_draft,
        );
        self.mtp = Some(mtp);
        let (drafted, _) = draft_res.map_err(|e| e.to_string())?;

        let mut batch_i32 = Vec::with_capacity(n + 1);
        let mut batch_u32 = Vec::with_capacity(n + 1);
        batch_i32.push(anchor);
        batch_u32.push(anchor_u32);
        for &tok in &drafted {
            batch_i32.push(tok);
            batch_u32.push(token_id(tok)?);
        }
        Ok(DraftSetup {
            pos,
            n,
            batch_i32,
            batch_u32,
        })
    }
}

impl Model for DeviceModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        DeviceModel::forward_token(self, token_id(id)?).map_err(|e| e.to_string())
    }

    fn reset(&mut self) {
        self.reset_error = DeviceModel::reset(self).err();
    }

    /// A pending reset error refuses, so the reset path that follows reports it.
    fn rewind(&mut self, pos: usize) -> bool {
        self.reset_error.is_none() && DeviceModel::rewind(self, pos)
    }

    fn needs_checkpoint(&self) -> bool {
        DeviceModel::needs_checkpoint(self)
    }

    fn checkpoint(&mut self) {
        if self.reset_error.is_none()
            && let Err(err) = DeviceModel::checkpoint(self)
        {
            self.reset_error = Some(err);
        }
    }

    fn adaptive_loop_summary(&self) -> Option<String> {
        self.adaptive_loop_stats()
            .map(mantle_engine::inkling::AdaptiveLoopStats::format_summary)
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if self.reset_error.is_some() {
            return None;
        }
        DeviceModel::rewind_to(self, pos)
    }

    fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> bool {
        if self.reset_error.is_some() {
            return false;
        }
        DeviceModel::excise_kv(self, cut_start, cut_end).is_ok()
    }

    fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &mantle_engine::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<mantle_engine::d1::SlotReadout, String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .copied()
            .map(token_id)
            .collect::<Result<Vec<u32>, String>>()?;
        DeviceModel::forward_slots(self, &tokens, mask, code_slots, pointer_slots, state_width)
            .map_err(|e| e.to_string())
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .map(|&id| token_id(id))
            .collect::<Result<Vec<u32>, String>>()?;
        DeviceModel::prefill(self, &tokens).map_err(|e: DeviceError| e.to_string())
    }

    fn prefill_embeds(
        &mut self,
        ids: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .copied()
            .map(token_id)
            .collect::<Result<Vec<_>, _>>()?;
        self.prefill_rows(&tokens, Some(embeds))
            .map_err(|e| e.to_string())
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &mantle_engine::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        DeviceModel::prefill_multimodal(self, prompt).map_err(|e| e.to_string())
    }

    fn prefill_fallback(&self) -> Option<String> {
        self.last_prefill().fallback_reason.clone()
    }

    fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        if let Err(err) = self.take_reset_error() {
            return Some(Err(err));
        }
        let tokens = match ids
            .iter()
            .map(|&id| token_id(id))
            .collect::<Result<Vec<u32>, String>>()
        {
            Ok(tokens) => tokens,
            Err(err) => return Some(Err(err)),
        };
        DeviceModel::forward_block(self, &tokens).map(|res| res.map_err(|e| e.to_string()))
    }

    fn commit_block(&mut self, keep: usize) -> Result<(), String> {
        DeviceModel::commit_block(self, keep).map_err(|e| e.to_string())
    }

    fn min_verify_block(&self) -> usize {
        super::prefill::QUANT_MMA_MIN_ROWS
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        if self.mtp.as_deref().is_some_and(|m| m.is_enabled()) {
            Some(self)
        } else {
            None
        }
    }

    fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
        Some((|| {
            self.take_reset_error()?;
            let next = DeviceModel::forward_token_argmax(self, token_id(id)?)
                .map_err(|e| e.to_string())?;
            i32::try_from(next).map_err(|_| format!("argmax token id {next} overflows i32"))
        })())
    }

    fn screened_candidates_cap(&self) -> usize {
        if self.has_lm_head_screen() {
            crate::LM_HEAD_SCREEN_MAX_CAND
        } else {
            0
        }
    }

    fn forward_token_candidates(&mut self, id: i32) -> Option<Result<Vec<(usize, f32)>, String>> {
        if !self.has_lm_head_screen() {
            return None;
        }
        let step = (|| {
            self.take_reset_error()?;
            DeviceModel::forward_token_screened_topk(self, token_id(id)?).map_err(|e| e.to_string())
        })();
        match step {
            Ok(Some(cands)) => Some(Ok(cands)),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }

    fn prefetch_tokens(&mut self, ids: &[i32]) {
        if !self.has_engram_layers() || ids.is_empty() {
            return;
        }
        let tokens: Vec<u32> = ids
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        if !tokens.is_empty() {
            let _ = self.prefetch_engram_tokens(&tokens);
        }
    }
}

impl SpeculativeDraft for DeviceModel {
    fn speculator(&self) -> Speculator {
        let tokens = self
            .mtp
            .as_deref()
            .map_or(0, super::mtp::DeviceTapDrafter::draft_tokens);
        Speculator {
            tokens,
            confidence: 0.0,
        }
    }

    fn room(&self) -> usize {
        self.dims
            .max_context
            .saturating_sub(self.pos)
            .saturating_sub(1)
    }

    fn truncate(&mut self, pos: usize) {
        if pos == 0 {
            self.reset_error = DeviceModel::reset(self).err();
            return;
        }
        if pos < self.pos {
            if self.looped.is_some() {
                if let Err(err) = self.truncate_verify_looped(pos) {
                    self.reset_error = Some(err);
                }
            } else if !self.has_non_kv_state() && !self.has_wrapped_cache() {
                self.rewind_kv_only(pos);
            }
            self.checkpoints.retain(|c| c.pos <= pos);
        }
        if let Some(mtp) = self.mtp.as_deref_mut() {
            mtp.truncate(pos);
        }
    }

    fn speculate(
        &mut self,
        anchor: i32,
        n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String> {
        let setup = if oracle.needs_draft_logits() {
            let mut sampler = |logits: &mut [f32]| oracle.sample_draft(logits);
            self.run_mtp_draft(anchor, n, Some(&mut sampler))?
        } else {
            self.run_mtp_draft(anchor, n, None)?
        };
        let rows = self
            .verify_tokens_looped(&setup.batch_u32)
            .map_err(|e| e.to_string())?;
        if rows.len() != setup.n + 1 {
            return Err(format!(
                "cuda mtp: verify returned {} rows, want {}",
                rows.len(),
                setup.n + 1
            ));
        }

        let (k, next) = accept_block(&rows, &setup.batch_i32[1..=setup.n], &[], oracle);
        let accepted_count = k + 1;
        self.rollback_verify_looped(accepted_count)
            .map_err(|e| e.to_string())?;
        self.inject_mtp_taps_if_active(setup.pos, accepted_count)
            .map_err(|e| e.to_string())?;

        Ok((setup.batch_i32[..accepted_count].to_vec(), next))
    }

    fn speculate_greedy(
        &mut self,
        anchor: i32,
        n: usize,
    ) -> Option<Result<(Vec<i32>, i32), String>> {
        self.mtp.as_ref()?;
        Some((|| {
            let setup = self.run_mtp_draft(anchor, n, None)?;
            let target_argmax = self
                .verify_tokens_looped_argmax(&setup.batch_u32)
                .map_err(|e| e.to_string())?;
            if target_argmax.len() != setup.n + 1 {
                return Err(format!(
                    "cuda mtp: verify argmax returned {} ids, want {}",
                    target_argmax.len(),
                    setup.n + 1
                ));
            }
            let mut k = 0usize;
            while k < setup.n {
                if target_argmax[k] != setup.batch_i32[k + 1] {
                    break;
                }
                k += 1;
            }
            let accepted_count = k + 1;
            let next_tok = target_argmax[k];
            self.rollback_verify_looped(accepted_count)
                .map_err(|e| e.to_string())?;
            self.inject_mtp_taps_if_active(setup.pos, accepted_count)
                .map_err(|e| e.to_string())?;
            Ok((setup.batch_i32[..accepted_count].to_vec(), next_tok))
        })())
    }
}
