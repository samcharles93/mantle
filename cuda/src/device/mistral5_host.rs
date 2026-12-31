//! Host-resident Mistral 5 dense FFNs and MoE shared experts.
//!
//! Keeps these FFN weights mapped in host memory rather than resident in VRAM
//! so 4 GiB devices can hold the attention and latent-expert weights. One
//! input row is moved to the host per token and one output row back, exactly
//! like the generic routed-expert host path.

use mantle_engine::forward::{run_mistral5_host_dense_ffn, run_mistral5_host_shared_ffn};
use mantle_engine::runtime::Weight;

use super::DeviceError;

fn host_error(err: impl std::fmt::Display) -> DeviceError {
    DeviceError::Unsupported(format!("mistral5 host FFN: {err}"))
}

fn check_len(len: usize, need: usize, what: &str) -> Result<(), DeviceError> {
    if len < need {
        return Err(DeviceError::Unsupported(format!(
            "mistral5 host FFN: {what} length {len} shorter than {need}"
        )));
    }
    Ok(())
}

fn quant_scratch_blocks(columns: usize) -> usize {
    columns.div_ceil(32).max(1)
}

/// Host-resident dense clamped-ReLU2 FFN (`w1 -> relu2 -> w2`).
pub(super) struct Mistral5HostDenseFfn {
    pub(super) w1: Weight,
    pub(super) w2: Weight,
    pub(super) inter: usize,
}

impl Mistral5HostDenseFfn {
    pub(super) fn new(w1: Weight, w2: Weight) -> Self {
        let inter = w1.rows();
        Self { w1, w2, inter }
    }

    pub(super) fn host_weight_bytes(&self) -> usize {
        self.w1.raw().len() + self.w2.raw().len()
    }

    pub(super) fn run_single(
        &self,
        input: &[f32],
        out: &mut [f32],
        act: &mut [f32],
        clamp_scale: f32,
        q_i16: &mut [i16],
        q_scales: &mut [f32],
    ) -> Result<(), DeviceError> {
        let hidden = self.w1.cols();
        if self.w2.rows() != hidden {
            return Err(DeviceError::Unsupported(format!(
                "mistral5 host dense FFN: w1 has {hidden} columns, w2 has {} rows",
                self.w2.rows()
            )));
        }
        check_len(input.len(), hidden, "dense FFN input")?;
        check_len(out.len(), hidden, "dense FFN output")?;
        check_len(act.len(), self.inter, "dense FFN activation")?;

        run_mistral5_host_dense_ffn(
            &self.w1,
            &self.w2,
            input,
            out,
            act,
            clamp_scale,
            q_i16,
            q_scales,
        )
        .map_err(host_error)?;
        Ok(())
    }

    pub(super) fn run_batch(
        &self,
        inputs: &[f32],
        rows: usize,
        hidden: usize,
        out: &mut [f32],
        clamp_scale: f32,
    ) -> Result<(), DeviceError> {
        if self.w1.cols() != hidden || self.w2.rows() != hidden {
            return Err(DeviceError::Unsupported(format!(
                "mistral5 host dense FFN: batch hidden {hidden} does not match w1 cols {} / w2 rows {}",
                self.w1.cols(),
                self.w2.rows()
            )));
        }
        let total = rows.checked_mul(hidden).ok_or_else(|| {
            DeviceError::Unsupported("mistral5 host dense FFN: batch shape overflow".to_string())
        })?;
        check_len(inputs.len(), total, "dense FFN batch input")?;
        check_len(out.len(), total, "dense FFN batch output")?;

        let mut act = vec![0.0f32; self.inter];
        let blocks = quant_scratch_blocks(hidden.max(self.inter));
        let mut q_i16 = vec![0i16; blocks * 32];
        let mut q_scales = vec![0.0f32; blocks];
        for row in 0..rows {
            let start = row * hidden;
            let end = start + hidden;
            self.run_single(
                &inputs[start..end],
                &mut out[start..end],
                &mut act,
                clamp_scale,
                &mut q_i16,
                &mut q_scales,
            )?;
        }
        Ok(())
    }
}

/// Host-resident MoE shared expert, with its pre-FFN RMSNorm folded in and an
/// additive output so it accumulates into the routed expert result.
pub(super) struct Mistral5HostSharedFfn {
    pub(super) ffn_norm: Vec<f32>,
    pub(super) w1: Weight,
    pub(super) w2: Weight,
    pub(super) width: usize,
}

impl Mistral5HostSharedFfn {
    pub(super) fn new(ffn_norm: Vec<f32>, w1: Weight, w2: Weight) -> Self {
        let width = w1.rows();
        Self {
            ffn_norm,
            w1,
            w2,
            width,
        }
    }

    pub(super) fn host_weight_bytes(&self) -> usize {
        self.w1.raw().len() + self.w2.raw().len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_single_add(
        &self,
        input: &[f32],
        out: &mut [f32],
        act: &mut [f32],
        norm_tmp: &mut [f32],
        rms_eps: f32,
        clamp_scale: f32,
        q_i16: &mut [i16],
        q_scales: &mut [f32],
    ) -> Result<(), DeviceError> {
        let hidden = self.ffn_norm.len();
        if self.w1.cols() != hidden || self.w2.rows() != hidden {
            return Err(DeviceError::Unsupported(format!(
                "mistral5 host shared FFN: norm width {hidden} does not match w1 cols {} / w2 rows {}",
                self.w1.cols(),
                self.w2.rows()
            )));
        }
        check_len(input.len(), hidden, "shared FFN input")?;
        check_len(out.len(), hidden, "shared FFN output")?;
        check_len(act.len(), self.width, "shared FFN activation")?;
        check_len(norm_tmp.len(), hidden, "shared FFN norm scratch")?;

        run_mistral5_host_shared_ffn(
            &self.ffn_norm,
            &self.w1,
            &self.w2,
            input,
            out,
            act,
            norm_tmp,
            rms_eps,
            clamp_scale,
            q_i16,
            q_scales,
        )
        .map_err(host_error)?;
        Ok(())
    }

    pub(super) fn run_batch_add(
        &self,
        inputs: &[f32],
        rows: usize,
        hidden: usize,
        out: &mut [f32],
        rms_eps: f32,
        clamp_scale: f32,
    ) -> Result<(), DeviceError> {
        if self.ffn_norm.len() != hidden || self.w1.cols() != hidden || self.w2.rows() != hidden {
            return Err(DeviceError::Unsupported(format!(
                "mistral5 host shared FFN: batch hidden {hidden} does not match norm width {} / w1 cols {} / w2 rows {}",
                self.ffn_norm.len(),
                self.w1.cols(),
                self.w2.rows()
            )));
        }
        let total = rows.checked_mul(hidden).ok_or_else(|| {
            DeviceError::Unsupported("mistral5 host shared FFN: batch shape overflow".to_string())
        })?;
        check_len(inputs.len(), total, "shared FFN batch input")?;
        check_len(out.len(), total, "shared FFN batch output")?;

        let mut act = vec![0.0f32; self.width];
        let mut norm_tmp = vec![0.0f32; hidden];
        let blocks = quant_scratch_blocks(hidden.max(self.width));
        let mut q_i16 = vec![0i16; blocks * 32];
        let mut q_scales = vec![0.0f32; blocks];
        for row in 0..rows {
            let start = row * hidden;
            let end = start + hidden;
            self.run_single_add(
                &inputs[start..end],
                &mut out[start..end],
                &mut act,
                &mut norm_tmp,
                rms_eps,
                clamp_scale,
                &mut q_i16,
                &mut q_scales,
            )?;
        }
        Ok(())
    }
}
