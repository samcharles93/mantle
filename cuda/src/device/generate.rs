//! The engine's token-generation interface over the device model, so the
//! sampler, stop sets and streaming in `engine::generate` drive CUDA exactly as
//! they drive the CPU forward.

use mantle_engine::generate::{
    Model, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator, accept_block, token_id,
};

use super::{DeviceError, DeviceModel};
use crate::profile::{Stage, StageGuard};

/// Default draft-token cap when the target has host-offloaded routed MoE layers
/// and the caller did not specify `--draft-tokens`. Verify-batch host-MoE work
/// scales with block length, so capping auto drafts at 3 avoids verifying
/// low-probability tail tokens while leaving all-GPU targets and explicit
/// overrides untouched.
const HOST_MOE_DEFAULT_SIDECAR_DRAFT_TOKENS: usize = 3;

fn resolve_sidecar_draft_tokens(
    configured: Option<usize>,
    max_draft: usize,
    host_expert_layers: usize,
) -> usize {
    match configured {
        Some(n) => n.min(max_draft),
        None if host_expert_layers > 0 => HOST_MOE_DEFAULT_SIDECAR_DRAFT_TOKENS.min(max_draft),
        None => max_draft,
    }
}

struct DraftSetup {
    pos: usize,
    n: usize,
    batch_i32: Vec<i32>,
    batch_u32: Vec<u32>,
    saved_qsa_tail: bool,
}

fn count_greedy_matches(
    target_argmax: &[i32],
    drafted: &[i32],
    kind: &str,
) -> Result<usize, String> {
    let want = drafted.len() + 1;
    if target_argmax.len() != want {
        return Err(format!(
            "cuda {kind}: verify argmax returned {} ids, want {want}",
            target_argmax.len(),
        ));
    }
    let mut k = 0usize;
    while k < drafted.len() {
        if target_argmax[k] != drafted[k] {
            break;
        }
        k += 1;
    }
    Ok(k)
}

struct SidecarDraftRound {
    batch_i32: Vec<i32>,
    batch_u32: Vec<u32>,
    actual_n: usize,
    conf: Vec<f32>,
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
        let embed_norm = self.embedding_norm.as_ref().or_else(|| {
            self.looped
                .as_deref()
                .and_then(super::looped::DeviceLooped::embedding_norm_buf)
        });
        let draft_res = mtp.draft_block(
            &self.cuda,
            &self.blas,
            self.mma_terms,
            self.int8_decode,
            &self.step_meta,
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
            saved_qsa_tail: false,
        })
    }

    fn run_nextn_draft(
        &mut self,
        anchor: i32,
        mut n: usize,
        sample_draft: Option<super::nextn_mtp::NextnDraftSampler<'_>>,
    ) -> Result<DraftSetup, String> {
        self.take_reset_error()?;
        let anchor_u32 = token_id(anchor)?;
        let pos = self.pos;
        let room = self.room();
        let Some(mut nextn) = self.nextn_mtp.take() else {
            return Err("cuda nextn_mtp: no drafter loaded".to_string());
        };
        n = n.min(nextn.draft_tokens()).min(room);
        if n == 0 {
            self.nextn_mtp = Some(nextn);
            return Err("cuda nextn_mtp: no room for a speculative round".to_string());
        }
        if !nextn.has_last_h() || nextn.position() + 1 != pos {
            let draft_pos = nextn.position();
            let has_h = nextn.has_last_h();
            self.nextn_mtp = Some(nextn);
            return Err(format!(
                "cuda nextn_mtp: draft at pos {draft_pos} (has_h={has_h}), target at pos {pos}"
            ));
        }
        let keep_vocab = self.output_vocab_len();
        let draft_res = nextn.draft_chain(
            &self.cuda,
            &self.blas,
            &mut self.scratch,
            anchor_u32,
            n,
            keep_vocab,
            &self.embedding,
            self.resident_embedding.as_ref(),
            self.embedding_multiplier,
            self.mu_p_scale,
            self.rms_epsilon,
            self.attn_logit_softcap,
            self.int8_decode,
            &self.output,
            self.lm_head_screen.as_ref(),
            self.lm_head_multiplier,
            self.final_logit_softcap,
            sample_draft,
        );
        self.nextn_mtp = Some(nextn);
        let (drafted, saved_qsa_tail) = draft_res.map_err(|e| e.to_string())?;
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
            saved_qsa_tail,
        })
    }

    fn sync_nextn_after_verify(&mut self, setup: &DraftSetup, k: usize) -> Result<(), String> {
        let Some(mut nextn) = self.nextn_mtp.take() else {
            return Ok(());
        };
        let res = (|| -> Result<(), DeviceError> {
            if setup.n > 1 {
                nextn.truncate(&self.cuda, setup.pos, setup.saved_qsa_tail)?;
            }
            for j in 0..k {
                nextn.step_from_verify_row(
                    &self.cuda,
                    &self.blas,
                    &mut self.scratch,
                    j,
                    setup.batch_u32[j + 1],
                    &self.embedding,
                    self.resident_embedding.as_ref(),
                    self.embedding_multiplier,
                    self.mu_p_scale,
                    self.rms_epsilon,
                    self.attn_logit_softcap,
                    self.int8_decode,
                    &self.output,
                    self.lm_head_multiplier,
                    self.final_logit_softcap,
                )?;
            }
            nextn.save_h_prev_from_verify_row(&self.cuda, k)
        })();
        self.nextn_mtp = Some(nextn);
        res.map_err(|e| e.to_string())
    }

    fn run_sidecar_draft(
        &mut self,
        anchor: i32,
        n: usize,
        sample_candidates: Option<&mut super::sidecar::SampleCandidateFn<'_>>,
    ) -> Result<SidecarDraftRound, String> {
        self.take_reset_error()?;
        let anchor_u32 = token_id(anchor)?;
        let pos = self.pos;
        let room = self.room();
        let unpadded_vocab_size = self.output_vocab_len();
        let (Some(mut sidecar), Some(capture)) = (self.sidecar.take(), self.sidecar_capture.take())
        else {
            return Err("sidecar draft model not initialized".into());
        };
        let max_draft = sidecar.max_draft_tokens();
        let draft_limit = resolve_sidecar_draft_tokens(
            self.sidecar_draft_tokens,
            max_draft,
            self.residency.host_expert_layers,
        );
        let req_n = n.min(room).min(draft_limit);
        if req_n == 0 {
            self.sidecar = Some(sidecar);
            self.sidecar_capture = Some(capture);
            return Err("insufficient context room for sidecar draft".into());
        }
        let drafted_res = {
            let DeviceModel {
                cuda,
                blas,
                mma_terms,
                int8_decode,
                embedding,
                resident_embedding,
                embedding_norm,
                looped,
                output,
                lm_head_screen,
                dims,
                embedding_multiplier,
                mu_p_scale,
                lm_head_multiplier,
                final_logit_softcap,
                rms_epsilon,
                kv,
                layers,
                scratch,
                ..
            } = self;
            let (gdn_states, gdn_boundaries, _) = Self::collect_sidecar_gdn_refs(layers, &capture);
            let ctx = super::sidecar::SidecarTargetCtx {
                cuda,
                blas,
                mma_terms: *mma_terms,
                int8_decode: *int8_decode,
                embedding,
                resident_embedding: resident_embedding.as_ref(),
                embedding_norm: embedding_norm
                    .as_ref()
                    .or_else(|| looped.as_deref().and_then(|l| l.embedding_norm_buf())),
                output,
                lm_head_screen: lm_head_screen.as_ref(),
                target_hidden: dims.hidden,
                embedding_multiplier: *embedding_multiplier,
                mu_p_scale: *mu_p_scale,
                lm_head_multiplier: *lm_head_multiplier,
                final_logit_softcap: *final_logit_softcap,
                rms_epsilon: *rms_epsilon,
                unpadded_vocab_size,
                kv_cache: kv,
                gdn_states: &gdn_states,
                gdn_boundaries: &gdn_boundaries,
                target_pos: pos,
            };
            if let Some(sampler) = sample_candidates {
                sidecar.draft_stochastic(&ctx, scratch, anchor_u32, req_n, sampler)
            } else {
                sidecar.draft_greedy(&ctx, scratch, anchor_u32, req_n)
            }
        };
        let conf = sidecar.last_draft_confidences().to_vec();
        self.sidecar = Some(sidecar);
        self.sidecar_capture = Some(capture);
        let drafted = drafted_res.map_err(|e| e.to_string())?;
        let actual_n = drafted.len();
        let mut batch_i32 = Vec::with_capacity(actual_n + 1);
        batch_i32.push(anchor);
        batch_i32.extend_from_slice(&drafted);
        let batch_u32 = batch_i32
            .iter()
            .copied()
            .map(token_id)
            .collect::<Result<Vec<u32>, String>>()?;
        self.last_sidecar_drafted = Some(actual_n);
        Ok(SidecarDraftRound {
            batch_i32,
            batch_u32,
            actual_n,
            conf,
        })
    }

    fn truncate_sidecar_hybrid(&mut self, pos: usize) -> Result<(), DeviceError> {
        let commit = self.last_sidecar_commit.take();
        if let Some(commit) = commit
            && self.pos == commit.end
            && pos >= commit.start
            && pos < commit.end
        {
            let keep_len = pos - commit.start;
            let replay_ok = if let Some(ckpt) = commit.host_ckpt.as_ref() {
                self.restore_snapshot(ckpt)?;
                true
            } else if commit.has_vds
                && self
                    .verify_device_state
                    .as_ref()
                    .is_some_and(|s| s.pos == commit.start)
            {
                if let Some(state) = self.verify_device_state.as_mut() {
                    state.valid = true;
                }
                self.restore_verify_device_state(None)?;
                let hidden = self.dims.hidden;
                if let Some(cap) = self.sidecar_capture.as_mut() {
                    for ring in &mut cap.gdn_boundaries {
                        ring.restore_prev(&self.cuda, hidden)?;
                    }
                }
                if let Some(sc) = self.sidecar.as_deref_mut() {
                    if commit.start == 0 {
                        sc.reset(&self.cuda)?;
                    } else {
                        sc.truncate(&self.cuda, commit.start)?;
                    }
                }
                true
            } else {
                false
            };
            if replay_ok {
                if keep_len == 1 {
                    self.forward_token(commit.tokens[0])?;
                } else if keep_len > 1 {
                    self.prefill(&commit.tokens[..keep_len])?;
                }
                return Ok(());
            }
        }
        if self.rewind_to(pos) != Some(pos) {
            return Err(super::unsupported(format!(
                "sidecar truncate to {pos} failed"
            )));
        }
        Ok(())
    }
}

impl Model for DeviceModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.take_reset_error()?;
        DeviceModel::forward_token(self, token_id(id)?).map_err(|e| e.to_string())
    }

    fn forward_token_into(&mut self, id: i32, logits: &mut Vec<f32>) -> Result<(), String> {
        self.take_reset_error()?;
        self.decode_logits_into(token_id(id)?, logits)
            .map_err(|e| e.to_string())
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

    fn prefill_no_logits(&mut self, ids: &[i32]) -> Result<(), String> {
        self.take_reset_error()?;
        let tokens = ids
            .iter()
            .map(|&id| token_id(id))
            .collect::<Result<Vec<u32>, String>>()?;
        self.prefill_no_logits_impl(&tokens)
            .map_err(|e: DeviceError| e.to_string())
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
        super::prefill::VERIFY_MIN_BLOCK
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        if self.has_sidecar()
            || self.mtp.as_deref().is_some_and(|m| m.is_enabled())
            || self.nextn_mtp.as_deref().is_some_and(|m| m.is_enabled())
        {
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
            .sidecar
            .as_deref()
            .map(|sc| {
                resolve_sidecar_draft_tokens(
                    self.sidecar_draft_tokens,
                    sc.max_draft_tokens(),
                    self.residency.host_expert_layers,
                )
            })
            .or_else(|| {
                self.mtp
                    .as_deref()
                    .map(super::mtp::DeviceTapDrafter::draft_tokens)
            })
            .or_else(|| {
                self.nextn_mtp
                    .as_deref()
                    .map(super::nextn_mtp::DeviceNextnMtp::draft_tokens)
            })
            .unwrap_or(0);
        let confidence = self
            .sidecar
            .as_deref()
            .map_or(0.0, super::sidecar::DeviceSidecarDrafter::confidence);
        Speculator { tokens, confidence }
    }

    fn min_draft_tokens(&self) -> usize {
        if self.has_sidecar() || self.nextn_mtp.is_some() {
            1
        } else {
            2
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
            } else if self.has_sidecar()
                && let Err(err) = self.truncate_sidecar_hybrid(pos)
            {
                self.reset_error = self.reset_error.take().or(Some(err));
            }
            self.checkpoints.retain(|c| c.pos <= pos);
        }
        if let Some(mtp) = self.mtp.as_deref_mut() {
            mtp.truncate(pos);
        }
        if let Some(nextn) = self.nextn_mtp.as_deref_mut() {
            let _ = nextn.truncate(&self.cuda, pos.saturating_sub(1), false);
        }
        if let Some(sc) = self.sidecar.as_deref_mut()
            && self.reset_error.is_none()
            && let Err(err) = sc.truncate(&self.cuda, pos)
        {
            self.reset_error = Some(err);
        }
        self.last_sidecar_drafted = None;
    }

    fn last_round_drafted(&self) -> Option<usize> {
        self.last_sidecar_drafted
    }

    fn speculate(
        &mut self,
        anchor: i32,
        n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String> {
        let stage = StageGuard::new(&self.cuda, Stage::Decode, 0);
        if self.has_sidecar() {
            let round = if oracle.needs_draft_logits() {
                let mut sampler = |cands: &[(usize, f32)]| oracle.sample_draft_candidates(cands);
                self.run_sidecar_draft(anchor, n, Some(&mut sampler))?
            } else {
                self.run_sidecar_draft(anchor, n, None)?
            };
            if round.actual_n == 0 {
                let logits = DeviceModel::forward_token(self, token_id(anchor)?)
                    .map_err(|e| e.to_string())?;
                stage.set_tokens(1);
                return Ok((vec![anchor], SpeculateNext::Logits(logits)));
            }
            let rows = self
                .run_verify_block(&round.batch_u32)
                .map_err(|e| e.to_string())?;
            if rows.len() != round.actual_n + 1 {
                return Err(format!(
                    "cuda sidecar: verify returned {} rows, want {}",
                    rows.len(),
                    round.actual_n + 1
                ));
            }
            let (k, next) = accept_block(
                &rows,
                &round.batch_i32[1..=round.actual_n],
                &round.conf,
                oracle,
            );
            let accepted_count = k + 1;
            self.commit_block(accepted_count)
                .map_err(|e| e.to_string())?;
            if let Some(sc) = self.sidecar.as_deref_mut() {
                sc.on_round_accepted(k);
            }
            stage.set_tokens(accepted_count);
            return Ok((round.batch_i32[..accepted_count].to_vec(), next));
        }
        if self.nextn_mtp.is_some() {
            let setup = if oracle.needs_draft_logits() {
                let mut sampler = |logits: &mut [f32]| oracle.sample_draft(logits);
                self.run_nextn_draft(anchor, n, Some(&mut sampler))?
            } else {
                self.run_nextn_draft(anchor, n, None)?
            };
            let rows = self
                .run_verify_block_capturing_streams(&setup.batch_u32)
                .map_err(|e| e.to_string())?;
            if rows.len() != setup.n + 1 {
                return Err(format!(
                    "cuda nextn_mtp: verify returned {} rows, want {}",
                    rows.len(),
                    setup.n + 1
                ));
            }
            let (k, next) = accept_block(&rows, &setup.batch_i32[1..=setup.n], &[], oracle);
            let accepted_count = k + 1;
            self.commit_block(accepted_count)
                .map_err(|e| e.to_string())?;
            self.sync_nextn_after_verify(&setup, k)?;
            stage.set_tokens(accepted_count);
            return Ok((setup.batch_i32[..accepted_count].to_vec(), next));
        }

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
        stage.set_tokens(accepted_count);

        Ok((setup.batch_i32[..accepted_count].to_vec(), next))
    }

    fn speculate_greedy(
        &mut self,
        anchor: i32,
        n: usize,
    ) -> Option<Result<(Vec<i32>, i32), String>> {
        if self.has_sidecar() {
            return Some((|| {
                let stage = StageGuard::new(&self.cuda, Stage::Decode, 0);
                let round = self.run_sidecar_draft(anchor, n, None)?;
                if round.actual_n == 0 {
                    let next_tok = DeviceModel::forward_token_argmax(self, token_id(anchor)?)
                        .map_err(|e| e.to_string())?;
                    let next_i32 = i32::try_from(next_tok)
                        .map_err(|_| format!("argmax token id {next_tok} overflows i32"))?;
                    stage.set_tokens(1);
                    return Ok((vec![anchor], next_i32));
                }
                let target_argmax = self
                    .run_verify_block_argmax(&round.batch_u32)
                    .map_err(|e| e.to_string())?;
                let k = count_greedy_matches(
                    &target_argmax,
                    &round.batch_i32[1..=round.actual_n],
                    "sidecar",
                )?;
                let accepted_count = k + 1;
                let next_tok = target_argmax[k];
                self.commit_block(accepted_count)
                    .map_err(|e| e.to_string())?;
                if let Some(sc) = self.sidecar.as_deref_mut() {
                    sc.on_round_accepted(k);
                }
                stage.set_tokens(accepted_count);
                Ok((round.batch_i32[..accepted_count].to_vec(), next_tok))
            })());
        }
        if self.nextn_mtp.is_some() {
            return Some((|| {
                let stage = StageGuard::new(&self.cuda, Stage::Decode, 0);
                let setup = self.run_nextn_draft(anchor, n, None)?;
                let target_argmax = self
                    .run_verify_block_capturing_streams_argmax(&setup.batch_u32)
                    .map_err(|e| e.to_string())?;
                let k = count_greedy_matches(
                    &target_argmax,
                    &setup.batch_i32[1..=setup.n],
                    "nextn_mtp",
                )?;
                let accepted_count = k + 1;
                let next_tok = target_argmax[k];
                self.commit_block(accepted_count)
                    .map_err(|e| e.to_string())?;
                self.sync_nextn_after_verify(&setup, k)?;
                stage.set_tokens(accepted_count);
                Ok((setup.batch_i32[..accepted_count].to_vec(), next_tok))
            })());
        }
        self.mtp.as_ref()?;
        Some((|| {
            let stage = StageGuard::new(&self.cuda, Stage::Decode, 0);
            let setup = self.run_mtp_draft(anchor, n, None)?;
            let target_argmax = self
                .verify_tokens_looped_argmax(&setup.batch_u32)
                .map_err(|e| e.to_string())?;
            let k = count_greedy_matches(&target_argmax, &setup.batch_i32[1..=setup.n], "mtp")?;
            let accepted_count = k + 1;
            let next_tok = target_argmax[k];
            self.rollback_verify_looped(accepted_count)
                .map_err(|e| e.to_string())?;
            self.inject_mtp_taps_if_active(setup.pos, accepted_count)
                .map_err(|e| e.to_string())?;
            stage.set_tokens(accepted_count);
            Ok((setup.batch_i32[..accepted_count].to_vec(), next_tok))
        })())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_draft_tokens_auto_caps_only_for_host_offloaded_moe() {
        assert_eq!(resolve_sidecar_draft_tokens(None, 7, 0), 7);
        assert_eq!(resolve_sidecar_draft_tokens(None, 7, 23), 3);
        assert_eq!(resolve_sidecar_draft_tokens(None, 2, 23), 2);
        assert_eq!(resolve_sidecar_draft_tokens(Some(7), 7, 23), 7);
        assert_eq!(resolve_sidecar_draft_tokens(Some(2), 7, 23), 2);
        assert_eq!(resolve_sidecar_draft_tokens(Some(9), 7, 0), 7);
    }
}
