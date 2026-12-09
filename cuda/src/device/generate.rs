//! The engine's token-generation interface over the device model, so the
//! sampler, stop sets and streaming in `engine::generate` drive CUDA exactly as
//! they drive the CPU forward.

use mantle_engine::generate::{Model, SpeculativeDraft, Speculator};

use super::{DeviceError, DeviceModel};

fn token_id(id: i32) -> Result<u32, String> {
    u32::try_from(id).map_err(|_| format!("token id {id} is negative"))
}

impl DeviceModel {
    fn take_reset_error(&mut self) -> Result<(), String> {
        match self.reset_error.take() {
            Some(error) => Err(format!("device reset failed: {error}")),
            None => Ok(()),
        }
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

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .map(|&id| token_id(id))
            .collect::<Result<Vec<u32>, String>>()?;
        DeviceModel::prefill(self, &tokens).map_err(|e: DeviceError| e.to_string())
    }

    fn prefill_fallback(&self) -> Option<String> {
        self.last_prefill().fallback_reason.clone()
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
}

impl SpeculativeDraft for DeviceModel {
    fn speculator(&self) -> Speculator {
        let tokens = self
            .mtp
            .as_deref()
            .map_or(0, super::mtp::DeviceInklingMtp::draft_tokens);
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
        if let Some(mtp) = self.mtp.as_deref_mut() {
            mtp.truncate(pos);
        }
    }

    fn speculate(
        &mut self,
        anchor: i32,
        mut n: usize,
        disagree: &mut dyn FnMut(&mut [f32], i32, f32) -> bool,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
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

        let rows = self
            .verify_tokens_looped(&batch_u32)
            .map_err(|e| e.to_string())?;
        if rows.len() != n + 1 {
            return Err(format!(
                "cuda mtp: verify returned {} rows, want {}",
                rows.len(),
                n + 1
            ));
        }

        let mut k = 0usize;
        while k < n {
            let mut row = rows[k].clone();
            if disagree(&mut row, drafted[k], 0.0) {
                break;
            }
            k += 1;
        }
        let accepted_count = k + 1;
        self.rollback_verify_looped(accepted_count)
            .map_err(|e| e.to_string())?;
        self.inject_mtp_taps_if_active(pos, accepted_count)
            .map_err(|e| e.to_string())?;

        Ok((batch_i32[..accepted_count].to_vec(), rows[k].clone()))
    }
}
