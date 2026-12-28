//! Ungated routed experts in a lower-dimensional space. The router and
//! bottleneck take a pre-mixer shortcut, not the shared expert's FFN input.

use crate::forward::{ForwardError, matvec, relu2_ffn_into, shape_error};
use crate::runtime::Weight;
use mantle_ops::norm::rms_norm_grouped_in_place;
pub use mantle_ops::routing::SelectionBias;
use mantle_ops::routing::{MAX_TOP_K, RouterScore, select_with_bias};
use mantle_ops::wide_residual;

/// A two-matrix, non-gated feed-forward projection.
pub struct Relu2Expert {
    pub up: Weight,
    pub down: Weight,
}

/// Borrowed weights for a single shortcut block. All matrices are logical
/// projections; raw packed checkpoint bytes are not `Weight` matrices.
pub struct LatentMoe<'a> {
    pub shortcut_read: &'a [f32],
    pub shortcut_norm: &'a [f32],
    pub router: &'a Weight,
    pub bias: SelectionBias<'a>,
    pub top_k: usize,
    pub route_scale: f32,
    pub latent_down: &'a Weight,
    pub latent_norm: &'a [f32],
    pub latent_up: &'a Weight,
    pub experts: &'a [Relu2Expert],
    pub shared: &'a Relu2Expert,
    pub clamp_scale: f32,
    pub rms_eps: f32,
}

/// Reused by all layers in the token loop. The shortcut must survive the
/// intervening mixer write to the wide residual.
#[derive(Default)]
pub struct LatentMoeScratch {
    shortcut: Vec<f32>,
    logits: Vec<f32>,
    input: Vec<f32>,
    mixed: Vec<f32>,
    act: Vec<f32>,
    projected: Vec<f32>,
    q16: Vec<i16>,
    scales: Vec<f32>,
}

impl LatentMoe<'_> {
    /// Snapshot and normalise the independent routed branch before mixing.
    pub fn read_shortcut(
        &self,
        streams: &[f32],
        scratch: &mut LatentMoeScratch,
    ) -> Result<(), ForwardError> {
        scratch.shortcut.clear();
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(shape_error("shortcut", "invalid norm epsilon"));
        }
        scratch.shortcut.resize(self.shortcut_norm.len(), 0.0);
        wide_residual::read(&mut scratch.shortcut, streams, self.shortcut_read).map_err(|e| {
            scratch.shortcut.clear();
            shape_error("shortcut", e)
        })?;
        rms_norm_grouped_in_place(
            &mut scratch.shortcut,
            self.shortcut_norm,
            self.shortcut_norm.len(),
            self.rms_eps,
        );
        Ok(())
    }

    /// Apply the routed projection to the saved shortcut and the shared
    /// projection to the post-mixer FFN input. Return their sum in `out`.
    pub fn forward(
        &self,
        ffn_input: &[f32],
        out: &mut [f32],
        scratch: &mut LatentMoeScratch,
    ) -> Result<(), ForwardError> {
        let hidden = ffn_input.len();
        let latent = self.latent_norm.len();
        let n = self.experts.len();
        if !self.route_scale.is_finite() || !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(shape_error(
                "latent moe",
                "invalid route scale or norm epsilon",
            ));
        }
        if hidden == 0
            || latent == 0
            || out.len() != hidden
            || scratch.shortcut.len() != hidden
            || self.router.rows() != n
            || self.router.cols() != hidden
            || self.latent_down.rows() != latent
            || self.latent_down.cols() != hidden
            || self.latent_up.rows() != hidden
            || self.latent_up.cols() != latent
        {
            return Err(shape_error(
                "latent moe",
                "missing shortcut or incompatible projections",
            ));
        }
        let LatentMoeScratch {
            shortcut,
            logits,
            input,
            mixed,
            act,
            projected,
            q16,
            scales,
        } = scratch;
        logits.resize(n, 0.0);
        input.resize(latent, 0.0);
        mixed.resize(latent, 0.0);
        mixed.fill(0.0);
        projected.resize(hidden.max(latent), 0.0);
        let width = self.shared.up.rows();
        act.resize(width, 0.0);
        let blocks = width.max(hidden).max(latent).div_ceil(32);
        q16.resize(blocks * 32, 0);
        scales.resize(blocks, 0.0);
        matvec(logits, self.router, shortcut, q16, scales)?;
        let mut ids = [0; MAX_TOP_K];
        let mut weights = [0.0; MAX_TOP_K];
        select_with_bias(
            logits,
            self.bias,
            self.top_k,
            self.route_scale,
            0.0,
            RouterScore::ExactSigmoid,
            &mut ids,
            &mut weights,
        )
        .map_err(|e| shape_error("latent router", e))?;
        matvec(input, self.latent_down, shortcut, q16, scales)?;
        for slot in 0..self.top_k {
            let expert = self
                .experts
                .get(ids[slot])
                .ok_or_else(|| shape_error("latent router", "invalid expert selection"))?;
            relu2_ffn_into(
                &expert.up,
                &expert.down,
                input,
                projected,
                act,
                Some(self.clamp_scale),
                (q16, scales),
            )?;
            for (dst, &value) in mixed.iter_mut().zip(projected.iter()) {
                *dst += weights[slot] * value;
            }
        }
        rms_norm_grouped_in_place(mixed, self.latent_norm, latent, self.rms_eps);
        matvec(out, self.latent_up, mixed, q16, scales)?;
        relu2_ffn_into(
            &self.shared.up,
            &self.shared.down,
            ffn_input,
            projected,
            act,
            Some(self.clamp_scale),
            (q16, scales),
        )?;
        for (dst, &shared) in out.iter_mut().zip(projected.iter()) {
            *dst += shared;
        }
        shortcut.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Mat;
    use mantle_testkit::max_abs_diff;

    fn matrix<const N: usize>(values: &[[f32; N]]) -> Weight {
        let data = values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        Weight::Dense {
            name: "projection".into(),
            mat: Mat::from_owned(values.len(), N, mcf::DType::F32, data).unwrap(),
        }
    }

    #[test]
    fn shortcut_and_shared_read_different_inputs_and_norm_follows_routed_sum() {
        let experts = [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.25, 0.5], [1.0, -0.5]],
            [[1.0, -1.0], [-1.0, 0.25]],
        ]
        .map(|down| Relu2Expert {
            up: matrix(&[[1.0, 0.0], [0.0, 1.0]]),
            down: matrix(&down),
        });
        let bias = [0.0, 0.0, 0.5];
        let mut block = LatentMoe {
            shortcut_read: &[3.0f32.ln(), 0.0],
            shortcut_norm: &[1.0, 0.5, 2.0],
            router: &matrix(&[[1.0, 0.0, 0.25], [0.0; 3], [0.0, 0.0, 1.5]]),
            bias: SelectionBias::Score(&bias),
            top_k: 2,
            route_scale: 2.0,
            latent_down: &matrix(&[[0.5, 0.0, -1.0], [1.0, -0.5, 0.25]]),
            latent_norm: &[1.25, 0.75],
            latent_up: &matrix(&[[0.5, 0.0], [1.0, -0.5], [0.0, 1.0]]),
            experts: &experts,
            shared: &Relu2Expert {
                up: matrix(&[[0.0, 0.5, 1.0], [-1.0, 1.0, 0.25]]),
                down: matrix(&[[1.0, 0.0], [0.0, 0.5], [-1.0, 1.0]]),
            },
            clamp_scale: 1.5,
            rms_eps: 0.05,
        };
        let mut scratch = LatentMoeScratch::default();
        let mut out = [0.0; 3];
        let shared = [-0.75, 0.5, 1.25];
        let streams = [1.0, 2.0, -1.0, 3.0, -2.0, 1.0];
        assert!(block.forward(&shared, &mut out, &mut scratch).is_err());
        let mut run = |block: &LatentMoe<'_>, x: &[f32]| {
            block.read_shortcut(x, &mut scratch).unwrap();
            block.forward(&shared, &mut out, &mut scratch).unwrap();
            assert!(out.iter().all(|x| x.is_finite()));
            out
        };
        // Float64 reference, selecting [2, 0] in score space, [0, 1] in logit space.
        let expected = [1.878427, 1.4354389, 0.84513974];
        let score_error = max_abs_diff(&run(&block, &streams), &expected);
        let wrong = max_abs_diff(&run(&block, &[0.0; 6]), &expected);
        block.bias = SelectionBias::Logit(&bias);
        let logit_error = max_abs_diff(&run(&block, &streams), &[1.932766, 1.5692388, 0.79489577]);
        eprintln!(
            "latent MoE: score {score_error:e}, logit {logit_error:e}, no shortcut {wrong:e}"
        );
        assert!(score_error.max(logit_error) < 1e-5 && wrong > 0.5);
    }
}
