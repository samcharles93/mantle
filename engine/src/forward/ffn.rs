//! Dense gated FFN evaluation on the host.

use super::{
    ForwardError, Scratch, exact_gelu_tanh_f64, exact_silu_f64, gdp_step, matvec, matvec_group,
    relu2_ffn_into, round_bf16, round_bf16_in_place, shape_error,
};

use mantle_ops::activations::{silu, softcapped_swiglu};
use mantle_ops::fastmath::{gelu_vec, silu_vec};
use rayon::prelude::*;

use crate::profile::{self, Phase};
use crate::runtime::{Instance, MoEActivation, Weight};

/// Reusable host scratch for evaluating a host-resident dense FFN layer
/// (used by CUDA dense-FFN offload to avoid per-token heap allocations).
pub struct DenseFfnHostScratch {
    pub(crate) up: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) act: Vec<f32>,
    pub(crate) quant_q16: Vec<i16>,
    pub(crate) quant_scales: Vec<f32>,
}

impl DenseFfnHostScratch {
    pub fn new(hidden: usize, intermediate: usize) -> Self {
        let blocks = hidden.max(intermediate).div_ceil(32).max(1);
        Self {
            up: vec![0.0; intermediate],
            gate: vec![0.0; intermediate],
            act: vec![0.0; intermediate],
            quant_q16: vec![0; blocks * 32],
            quant_scales: vec![0.0; blocks],
        }
    }

    pub(crate) fn ensure_rows(&mut self, rows: usize, hidden: usize, intermediate: usize) {
        let need = rows * intermediate;
        if self.up.len() < need {
            self.up.resize(need, 0.0);
        }
        if self.gate.len() < need {
            self.gate.resize(need, 0.0);
        }
        if self.act.len() < need {
            self.act.resize(need, 0.0);
        }
        let blocks = hidden.max(intermediate).div_ceil(32).max(1);
        if self.quant_q16.len() < blocks * 32 {
            self.quant_q16.resize(blocks * 32, 0);
        }
        if self.quant_scales.len() < blocks {
            self.quant_scales.resize(blocks, 0.0);
        }
    }
}

/// Minimum element count before [`apply_gated_activation`] fans out across
/// Rayon threads. Single-token decode stays serial with zero pool overhead.
const GATED_ACT_PAR_MIN_ELEMS: usize = 131_072;
/// Chunk width for parallel gated activation; a multiple of 8 so AVX2/NEON
/// SIMD lanes and any scalar tail match the serial pass bit-for-bit.
const GATED_ACT_CHUNK_ELEMS: usize = 16_384;

fn apply_gated_activation_prerounded_chunk(
    act: &mut [f32],
    gate: &[f32],
    up: &[f32],
    use_gelu: bool,
    round_bf16_act: bool,
) {
    if round_bf16_act {
        for i in 0..act.len() {
            let a = if use_gelu {
                exact_gelu_tanh_f64(gate[i])
            } else {
                exact_silu_f64(gate[i])
            };
            act[i] = round_bf16(round_bf16(a) * up[i]);
        }
    } else {
        if use_gelu {
            gelu_vec(act, gate);
        } else {
            silu_vec(act, gate);
        }
        for i in 0..act.len() {
            act[i] *= up[i];
        }
    }
}

fn apply_gated_activation_chunk(
    act: &mut [f32],
    gate: &mut [f32],
    up: &mut [f32],
    use_gelu: bool,
    round_bf16_act: bool,
) {
    if round_bf16_act {
        round_bf16_in_place(up);
        round_bf16_in_place(gate);
    }
    apply_gated_activation_prerounded_chunk(act, gate, up, use_gelu, round_bf16_act);
}

fn apply_gated_activation_prerounded(
    act: &mut [f32],
    gate: &[f32],
    up: &[f32],
    use_gelu: bool,
    round_bf16_act: bool,
) {
    if act.len() < GATED_ACT_PAR_MIN_ELEMS {
        apply_gated_activation_prerounded_chunk(act, gate, up, use_gelu, round_bf16_act);
        return;
    }
    mantle_kernels::parallel::init();
    act.par_chunks_mut(GATED_ACT_CHUNK_ELEMS)
        .zip(gate.par_chunks(GATED_ACT_CHUNK_ELEMS))
        .zip(up.par_chunks(GATED_ACT_CHUNK_ELEMS))
        .for_each(|((act_c, gate_c), up_c)| {
            apply_gated_activation_prerounded_chunk(act_c, gate_c, up_c, use_gelu, round_bf16_act);
        });
}

pub(crate) fn apply_gated_activation(
    act: &mut [f32],
    gate: &mut [f32],
    up: &mut [f32],
    use_gelu: bool,
    round_bf16_act: bool,
) {
    assert_eq!(act.len(), gate.len(), "gated activation length mismatch");
    assert_eq!(act.len(), up.len(), "gated activation length mismatch");
    if act.len() < GATED_ACT_PAR_MIN_ELEMS {
        apply_gated_activation_chunk(act, gate, up, use_gelu, round_bf16_act);
        return;
    }
    mantle_kernels::parallel::init();
    act.par_chunks_mut(GATED_ACT_CHUNK_ELEMS)
        .zip(gate.par_chunks_mut(GATED_ACT_CHUNK_ELEMS))
        .zip(up.par_chunks_mut(GATED_ACT_CHUNK_ELEMS))
        .for_each(|((act_c, gate_c), up_c)| {
            apply_gated_activation_chunk(act_c, gate_c, up_c, use_gelu, round_bf16_act);
        });
}

#[allow(clippy::too_many_arguments)]
fn finish_gated_down(
    out: &mut [f32],
    down_w: &Weight,
    up: &mut [f32],
    gate: &mut [f32],
    act: &mut [f32],
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
    use_gelu: bool,
    round_bf16_act: bool,
    mlp_gate_scale: f32,
    mlp_down_scale: f32,
) -> Result<(), ForwardError> {
    if mlp_gate_scale == 1.0 {
        apply_gated_activation(act, gate, up, use_gelu, round_bf16_act);
    } else {
        if round_bf16_act {
            round_bf16_in_place(up);
            round_bf16_in_place(gate);
        }
        for value in gate.iter_mut() {
            *value *= mlp_gate_scale;
        }
        apply_gated_activation_prerounded(act, gate, up, use_gelu, round_bf16_act);
    }
    matvec(out, down_w, act, quant_q16, quant_scales)?;
    let out_len = down_w.rows();
    if round_bf16_act {
        round_bf16_in_place(&mut out[..out_len]);
    }
    if mlp_down_scale != 1.0 {
        for value in &mut out[..out_len] {
            *value *= mlp_down_scale;
        }
    }
    Ok(())
}

/// Evaluates only the gate projection (`scratch.gate[..width] = gate @ x`) for
/// one host-resident dense FFN layer so the GPU can evaluate `up` concurrently.
pub fn dense_ffn_host_gate(
    gate_w: &Weight,
    x: &[f32],
    scratch: &mut DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    let ffn_len = gate_w.rows();
    scratch.ensure_rows(1, x.len(), ffn_len);
    matvec(
        &mut scratch.gate[..ffn_len],
        gate_w,
        x,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    )
}

/// Finishes one host-resident dense FFN layer after `scratch.gate` has been
/// filled by [`dense_ffn_host_gate`] and `up` has been supplied externally
/// (for example, computed on the GPU).
#[allow(clippy::too_many_arguments)]
pub fn dense_ffn_host_finish_with_up(
    out: &mut [f32],
    down_w: &Weight,
    up: &mut [f32],
    use_gelu: bool,
    round_bf16_act: bool,
    mlp_gate_scale: f32,
    mlp_down_scale: f32,
    scratch: &mut DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    let ffn_len = down_w.cols();
    if up.len() < ffn_len {
        return Err(shape_error(
            down_w.name(),
            "up projection shorter than down projection columns",
        ));
    }
    if scratch.gate.len() < ffn_len {
        return Err(shape_error(
            down_w.name(),
            "gate scratch shorter than down projection columns",
        ));
    }
    scratch.ensure_rows(1, out.len(), ffn_len);
    let DenseFfnHostScratch {
        gate,
        act,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    finish_gated_down(
        out,
        down_w,
        &mut up[..ffn_len],
        &mut gate[..ffn_len],
        &mut act[..ffn_len],
        quant_q16,
        quant_scales,
        use_gelu,
        round_bf16_act,
        mlp_gate_scale,
        mlp_down_scale,
    )
}

/// Evaluates one host-resident dense gated FFN (`up`, `gate`, activation, `down`)
/// with optional Mamba gate/down output multipliers for a single `[hidden]` vector.
#[allow(clippy::too_many_arguments)]
pub fn dense_ffn_host_scaled(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    use_gelu: bool,
    round_bf16_act: bool,
    mlp_gate_scale: f32,
    mlp_down_scale: f32,
    scratch: &mut DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    let ffn_len = up_w.rows();
    scratch.ensure_rows(1, x.len().max(out.len()), ffn_len);
    let DenseFfnHostScratch {
        up,
        gate,
        act,
        quant_q16,
        quant_scales,
    } = scratch;
    matvec_group(
        [&mut up[..ffn_len], &mut gate[..ffn_len]],
        [up_w, gate_w],
        x,
        quant_q16,
        quant_scales,
    )?;
    finish_gated_down(
        out,
        down_w,
        &mut up[..ffn_len],
        &mut gate[..ffn_len],
        &mut act[..ffn_len],
        quant_q16,
        quant_scales,
        use_gelu,
        round_bf16_act,
        mlp_gate_scale,
        mlp_down_scale,
    )
}

/// Evaluates one host-resident dense gated FFN (`up`, `gate`, activation, `down`)
/// for a single `[hidden]` input vector.
#[allow(clippy::too_many_arguments)]
pub fn dense_ffn_host(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    use_gelu: bool,
    round_bf16_act: bool,
    scratch: &mut DenseFfnHostScratch,
) -> Result<(), ForwardError> {
    dense_ffn_host_scaled(
        out,
        up_w,
        gate_w,
        down_w,
        x,
        use_gelu,
        round_bf16_act,
        1.0,
        1.0,
        scratch,
    )
}

/// The routed-expert activation for one gate/up pair.
#[inline]
pub(super) fn activated(gate: f32, up: f32, activation: MoEActivation) -> f32 {
    match activation {
        MoEActivation::Silu => silu(gate) * up,
        MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } => {
            softcapped_swiglu(gate, up, gate_cap, up_cap)
        }
    }
}

/// Up and gate projections, the block's activation, then down.
#[allow(clippy::too_many_arguments)]
pub(super) fn ffn_project(
    out: &mut [f32],
    up_w: &Weight,
    gate_w: &Weight,
    down_w: &Weight,
    x: &[f32],
    up: &mut [f32],
    gate: &mut [f32],
    act: &mut [f32],
    activation: MoEActivation,
    quant_q16: &mut [i16],
    quant_scales: &mut [f32],
) -> Result<(), ForwardError> {
    let intermediate = up_w.rows();
    if intermediate == 0
        || intermediate > up.len()
        || intermediate > gate.len()
        || intermediate > act.len()
    {
        return Err(shape_error(
            up_w.name(),
            "FFN scratch shorter than the projection",
        ));
    }
    matvec(&mut up[..intermediate], up_w, x, quant_q16, quant_scales)?;
    matvec(
        &mut gate[..intermediate],
        gate_w,
        x,
        quant_q16,
        quant_scales,
    )?;
    for i in 0..intermediate {
        act[i] = activated(gate[i], up[i], activation);
    }
    matvec(out, down_w, &act[..intermediate], quant_q16, quant_scales)?;
    Ok(())
}

pub(super) fn gdp_layer(
    instance: &mut Instance,
    scratch: &mut Scratch,
    index: usize,
    eps: f32,
) -> Result<(), ForwardError> {
    let hidden = instance.config.embedding_length;
    let gdp = instance.layers[index]
        .gdp
        .as_deref_mut()
        .ok_or_else(|| shape_error(&format!("layer {index} gdp"), "missing GDP block"))?;
    let mut conv_state = std::mem::take(&mut gdp.conv_state);
    let mut recurrent_state = std::mem::take(&mut gdp.recurrent_state);
    let res = gdp_step(
        gdp,
        &scratch.norm[..hidden],
        &mut scratch.attn_proj[..hidden],
        &mut conv_state,
        &mut recurrent_state,
        eps,
        &mut scratch.gdp,
        &mut scratch.quant_q16,
        &mut scratch.quant_scales,
    );
    gdp.conv_state = conv_state;
    gdp.recurrent_state = recurrent_state;
    res
}

pub(super) fn ffn(
    instance: &Instance,
    scratch: &mut Scratch,
    index: usize,
) -> Result<(), ForwardError> {
    let layer = &instance.layers[index];
    let hidden = instance.config.embedding_length;
    if layer.ffn_gate.is_none()
        && (layer.ffn_activation.eq_ignore_ascii_case("relu2") || layer.single_sublayer)
    {
        let (Some(up_weight), Some(down_weight)) = (&layer.ffn_up, &layer.ffn_down) else {
            return Err(shape_error(
                &format!("layer {index} ffn"),
                "missing ReLU^2 FFN weights",
            ));
        };
        let Scratch {
            norm,
            norm2,
            ffn_up,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        return relu2_ffn_into(
            up_weight,
            down_weight,
            &norm[..hidden],
            &mut norm2[..hidden],
            ffn_up,
            None,
            (quant_q16, quant_scales),
        );
    }
    let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
        (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
    else {
        return Err(shape_error(
            &format!("layer {index} ffn"),
            "missing dense FFN",
        ));
    };
    let ffn_len = up_weight.rows();

    let Scratch {
        norm,
        norm2,
        ffn_up,
        ffn_gate,
        ffn_act,
        quant_q16,
        quant_scales,
        ..
    } = scratch;
    if ffn_len > ffn_up.len() || ffn_len > ffn_gate.len() || ffn_len > ffn_act.len() {
        return Err(shape_error(
            up_weight.name(),
            "FFN scratch shorter than the layer width",
        ));
    }
    let x = &norm[..hidden];
    let gate_timer = profile::scope(Phase::GateUp);
    matvec_group(
        [&mut ffn_up[..ffn_len], &mut ffn_gate[..ffn_len]],
        [up_weight, gate_weight],
        x,
        quant_q16,
        quant_scales,
    )?;
    drop(gate_timer);

    let act_timer = profile::scope(Phase::FfnAct);
    if let Some(mixer) = &layer.mamba
        && mixer.controls.mlp_gate != 1.0
    {
        for value in &mut ffn_gate[..ffn_len] {
            *value *= mixer.controls.mlp_gate;
        }
    }
    let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");
    if use_gelu {
        gelu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    } else {
        silu_vec(&mut ffn_act[..ffn_len], &ffn_gate[..ffn_len]);
    }
    for i in 0..ffn_len {
        ffn_act[i] *= ffn_up[i];
    }
    drop(act_timer);

    let _down = profile::scope(Phase::Down);
    matvec(
        &mut norm2[..hidden],
        down_weight,
        &ffn_act[..ffn_len],
        quant_q16,
        quant_scales,
    )?;
    if let Some(mixer) = &layer.mamba
        && mixer.controls.mlp_down != 1.0
    {
        for value in &mut norm2[..hidden] {
            *value *= mixer.controls.mlp_down;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_gated_activation_parallel_matches_serial_bit_for_bit() {
        for &len in &[123usize, GATED_ACT_PAR_MIN_ELEMS + 17_003] {
            let base_gate: Vec<f32> = (0..len)
                .map(|i| (((i * 29 + 7) % 199) as f32 / 99.0 - 1.0) * 3.5)
                .collect();
            let base_up: Vec<f32> = (0..len)
                .map(|i| (((i * 41 + 13) % 193) as f32 / 96.0 - 1.0) * 2.5)
                .collect();

            for (use_gelu, round_bf16_act) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut got_act = vec![0.0f32; len];
                let mut got_gate = base_gate.clone();
                let mut got_up = base_up.clone();
                apply_gated_activation(
                    &mut got_act,
                    &mut got_gate,
                    &mut got_up,
                    use_gelu,
                    round_bf16_act,
                );

                let mut want_act = vec![0.0f32; len];
                let mut want_gate = base_gate.clone();
                let mut want_up = base_up.clone();
                apply_gated_activation_chunk(
                    &mut want_act,
                    &mut want_gate,
                    &mut want_up,
                    use_gelu,
                    round_bf16_act,
                );

                assert!(
                    got_act.iter().any(|&v| v != 0.0),
                    "expected non-zero outputs len={len} gelu={use_gelu} bf16={round_bf16_act}"
                );
                assert_eq!(
                    got_act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "act mismatch len={len} gelu={use_gelu} bf16={round_bf16_act}"
                );
                assert_eq!(
                    got_gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_gate.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "gate mismatch len={len} gelu={use_gelu} bf16={round_bf16_act}"
                );
                assert_eq!(
                    got_up.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_up.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "up mismatch len={len} gelu={use_gelu} bf16={round_bf16_act}"
                );
            }
        }
    }

    #[test]
    fn dense_ffn_host_split_matches_dense_ffn_host_bit_for_bit() {
        let hidden = 64usize;
        let width = 128usize;

        let make_weight = |name: &str, rows: usize, cols: usize, seed: usize| -> Weight {
            let mut raw = Vec::with_capacity(rows * cols * 4);
            for i in 0..(rows * cols) {
                let v = (((i * 37 + seed * 19 + 11) % 251) as f32 / 125.0 - 1.0) * 0.25;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let mat = crate::model::Mat::from_owned(rows, cols, mcf::DType::F32, raw)
                .expect("dense f32 mat");
            Weight::Dense {
                name: name.to_string(),
                mat,
            }
        };

        let up_w = make_weight("ffn_up", width, hidden, 1);
        let gate_w = make_weight("ffn_gate", width, hidden, 2);
        let down_w = make_weight("ffn_down", hidden, width, 3);
        let x: Vec<f32> = (0..hidden)
            .map(|i| (((i * 53 + 7) % 197) as f32 / 98.0 - 1.0) * 1.5)
            .collect();

        let mut ref_scratch = DenseFfnHostScratch::new(hidden, width);
        let mut split_scratch = DenseFfnHostScratch::new(hidden, width);
        let mut up_scratch = DenseFfnHostScratch::new(hidden, width);

        for (use_gelu, round_bf16_act) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            for (gate_scale, down_scale) in [(1.0f32, 1.0f32), (1.2f32, 0.8f32)] {
                let mut ref_out = vec![0.0f32; hidden];
                dense_ffn_host_scaled(
                    &mut ref_out,
                    &up_w,
                    &gate_w,
                    &down_w,
                    &x,
                    use_gelu,
                    round_bf16_act,
                    gate_scale,
                    down_scale,
                    &mut ref_scratch,
                )
                .expect("dense_ffn_host_scaled");

                if gate_scale == 1.0 && down_scale == 1.0 {
                    let mut unscaled_out = vec![0.0f32; hidden];
                    dense_ffn_host(
                        &mut unscaled_out,
                        &up_w,
                        &gate_w,
                        &down_w,
                        &x,
                        use_gelu,
                        round_bf16_act,
                        &mut ref_scratch,
                    )
                    .expect("dense_ffn_host");
                    assert_eq!(
                        unscaled_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "unscaled delegation mismatch gelu={use_gelu} bf16={round_bf16_act}"
                    );
                }

                let mut up_vec = vec![0.0f32; width];
                matvec(
                    &mut up_vec,
                    &up_w,
                    &x,
                    &mut up_scratch.quant_q16,
                    &mut up_scratch.quant_scales,
                )
                .expect("up matvec");

                dense_ffn_host_gate(&gate_w, &x, &mut split_scratch).expect("dense_ffn_host_gate");
                let mut split_out = vec![0.0f32; hidden];
                dense_ffn_host_finish_with_up(
                    &mut split_out,
                    &down_w,
                    &mut up_vec,
                    use_gelu,
                    round_bf16_act,
                    gate_scale,
                    down_scale,
                    &mut split_scratch,
                )
                .expect("dense_ffn_host_finish_with_up");

                assert!(
                    ref_out.iter().any(|&v| v != 0.0),
                    "expected non-zero reference gelu={use_gelu} bf16={round_bf16_act}"
                );
                assert_eq!(
                    split_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "split mismatch gelu={use_gelu} bf16={round_bf16_act} scales=({gate_scale}, {down_scale})"
                );
            }
        }
    }
}
