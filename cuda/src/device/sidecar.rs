//! Shared interface between [`DeviceModel`] and sidecar speculative drafters
//! (`DFlash 2` and `DSpine2`).

use super::*;

/// Where DFlash 2's large `[vocab, selector_rank]` selector codebooks live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftCodebookPlacement {
    /// Keep codebooks on host RAM unless free VRAM comfortably covers them.
    #[default]
    Auto,
    /// Pin codebooks to host RAM and copy only `1 + top_k` rows per slot.
    Host,
    /// Keep codebooks resident on GPU in their stored format.
    Device,
}

/// Declares which target layers and state views a sidecar drafter requires
/// during target prefill, single-token decode, and verify blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SidecarTapSpec {
    /// Sorted unique target layer indices whose post-layer residual hidden
    /// state `[seq_len, target_hidden]` must be captured.
    pub(super) hidden_layers: Vec<usize>,
    /// Sorted unique target layer indices whose normalized mixer input
    /// `[seq_len, target_hidden]` must be captured at layer entry
    /// (DSpine2 `aux_prev`: `target_layer_ids + 1`).
    pub(super) aux_prev_layers: Vec<usize>,
    /// Target QSA layer indices whose selected sparse indices and prefix KV are read.
    pub(super) qsa_layers: Vec<usize>,
    /// Unique sorted target GDN layer indices whose pre-mixer input history
    /// (`c_{-3:-1}`) and recurrent state `S` are read.
    pub(super) gdn_layers: Vec<usize>,
    /// Whether final target hidden states `[seq_len, target_hidden]` are needed.
    pub(super) needs_final_hidden: bool,
}

/// Read-only view of one target Gated DeltaNet layer's state.
#[allow(dead_code)]
pub(super) struct TargetGdnView<'a> {
    pub(super) layer: usize,
    /// Recurrent state `[v_heads, v_head_dim, k_head_dim]` F32 at `start_pos`.
    pub(super) rec_state: &'a DeviceBuffer,
    /// Last 3 same-sequence mixer inputs `[3, hidden]` F32 ending before `start_pos`.
    pub(super) boundary_x: &'a DeviceBuffer,
    /// Validity flags for the 3 boundary rows `[oldest, mid, newest]`.
    pub(super) boundary_valid: [bool; 3],
}

/// Target model weights and runtime helpers exposed to a sidecar drafter.
#[allow(dead_code)]
pub(super) struct SidecarTargetCtx<'a> {
    pub(super) cuda: &'a Cuda,
    pub(super) blas: &'a Blas,
    pub(super) mma_terms: MmaTerms,
    pub(super) int8_decode: Int8Decode,
    pub(super) embedding: &'a Weight,
    pub(super) resident_embedding: Option<&'a Resident>,
    pub(super) embedding_norm: Option<&'a DeviceBuffer>,
    pub(super) output: &'a Resident,
    pub(super) lm_head_screen: Option<&'a LmHeadScreen>,
    pub(super) target_hidden: usize,
    pub(super) embedding_multiplier: f32,
    pub(super) mu_p_scale: f32,
    pub(super) lm_head_multiplier: f32,
    pub(super) final_logit_softcap: f32,
    pub(super) rms_epsilon: f32,
    pub(super) unpadded_vocab_size: usize,
    pub(super) kv_cache: &'a [Option<DeviceKv>],
    /// Live target GDN recurrent states `(layer_idx, rec_state)` read-only at `target_pos`.
    pub(super) gdn_states: &'a [(usize, &'a DeviceBuffer)],
    /// Live committed GDN boundary inputs `(layer_idx, [3, target_hidden] F32, valid)` at `target_pos`.
    pub(super) gdn_boundaries: &'a [(usize, &'a DeviceBuffer, [bool; 3])],
    pub(super) target_pos: usize,
}

/// Taps recorded during a target prefill, decode, or verify forward.
#[allow(dead_code)]
pub(super) struct SidecarCapturedTaps<'a> {
    /// Target sequence position of row `0` in this batch.
    pub(super) start_pos: usize,
    /// Number of rows processed in this batch (`>= 1`).
    pub(super) seq_len: usize,
    /// `(layer_idx, buf)` where `buf` holds `[seq_len * target_hidden]` F32.
    pub(super) hidden_taps: &'a [(usize, DeviceBuffer)],
    /// `(layer_idx, buf)` where `buf` holds `[seq_len * target_hidden]` F32.
    pub(super) aux_prev_taps: &'a [(usize, DeviceBuffer)],
    /// Target final pre-head hidden states `[seq_len * target_hidden]` F32.
    pub(super) final_hidden: Option<&'a DeviceBuffer>,
    /// Target GDN state views for `SidecarTapSpec::gdn_layers`.
    pub(super) gdn_views: &'a [TargetGdnView<'a>],
    /// `(layer_idx, indices_i32, row_lens, row_stride)` for target QSA layers when sparse selection ran.
    pub(super) qsa_indices: &'a [(usize, DeviceBuffer, Vec<usize>, usize)],
}

pub(super) type SampleCandidateFn<'a> = dyn FnMut(&[(usize, f32)]) -> i32 + 'a;

/// Snapshot of mutable sidecar drafter state stored inside [`DeviceCheckpoint`].
pub(super) enum SidecarCheckpoint {
    /// DFlash 2 ring KV caches and committed/valid window bounds.
    DFlash2 {
        pos: usize,
        max_written_pos: usize,
        valid_start: usize,
        kv: Vec<DeviceKvSnapshot>,
    },
}

/// Contract implemented by DFlash 2 and DSpine2 sidecar drafters on CUDA.
#[allow(dead_code)]
pub(super) trait DeviceSidecarDrafter {
    /// Human-readable kind tag (`"dflash2"` / `"dspine2"`).
    fn kind_name(&self) -> &'static str;

    /// Block size of the drafter (`8`).
    fn block_size(&self) -> usize;

    /// Maximum draft tokens proposed per round (`block_size - 1`, i.e., `7`).
    fn max_draft_tokens(&self) -> usize;

    /// Current committed position tracked by the drafter.
    fn position(&self) -> usize;

    /// Resident VRAM footprint in bytes (weights + KV/scratch).
    fn vram_bytes(&self) -> usize;

    /// Declares which target layers and states must be captured.
    fn tap_spec(&self) -> &SidecarTapSpec;

    /// Ingests taps from a target prefill or single-token forward (`start_pos .. start_pos + seq_len`).
    fn on_target_commit(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError>;

    /// Records verify-block taps from `start_pos .. start_pos + seq_len` before accept count is known.
    fn on_verify_taps(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        taps: &SidecarCapturedTaps<'_>,
    ) -> Result<(), DeviceError>;

    /// Commits `accepted_count` rows (`1..=verify_len`) from the last verify block,
    /// discarding rejected rows.
    fn on_commit_block(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        accepted_count: usize,
    ) -> Result<(), DeviceError>;

    /// Proposes up to `n` draft tokens greedily after `anchor` on device.
    fn draft_greedy(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        scratch: &mut Scratch,
        anchor: u32,
        n: usize,
    ) -> Result<Vec<i32>, DeviceError>;

    /// Proposes up to `n` draft tokens stochastically, invoking `sample_candidates(&[(tok, logit)])`
    /// to record filtered draft distributions inside the caller's oracle.
    fn draft_stochastic(
        &mut self,
        ctx: &SidecarTargetCtx<'_>,
        scratch: &mut Scratch,
        anchor: u32,
        n: usize,
        sample_candidates: &mut SampleCandidateFn<'_>,
    ) -> Result<Vec<i32>, DeviceError>;

    /// Rewinds drafter state to committed sequence position `pos`.
    fn truncate(&mut self, cuda: &Cuda, pos: usize) -> Result<(), DeviceError>;

    /// Clears all mutable drafter state back to position `0`.
    fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError>;

    /// True when this sidecar owns a ring KV cache that benefits from
    /// turn-boundary checkpoints for exact post-wrap restoration.
    fn has_ring_kv(&self) -> bool {
        false
    }

    /// True when this sidecar's ring KV cache has wrapped past its capacity.
    fn has_wrapped_kv(&self) -> bool {
        false
    }

    /// Captures an asynchronous snapshot of mutable drafter KV/position state.
    /// Stateless drafters return `Ok(None)`.
    fn checkpoint_async(&self, _cuda: &Cuda) -> Result<Option<SidecarCheckpoint>, DeviceError> {
        Ok(None)
    }

    /// Restores a previously captured [`SidecarCheckpoint`] asynchronously.
    /// The caller synchronizes the stream after issuing all checkpoint uploads.
    fn restore_checkpoint_async(
        &mut self,
        _cuda: &Cuda,
        _ckpt: &SidecarCheckpoint,
    ) -> Result<(), DeviceError> {
        Ok(())
    }
}
