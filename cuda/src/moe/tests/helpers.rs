use super::*;

/// Rates under which one streamed expert of `bytes` costs one second and
/// each routed host row costs `row_secs`, with free host reads, so the
/// split's arithmetic is easy to state.
pub(super) fn unit_rates(bytes: usize, row_secs: f64, fixed: f64) -> SplitRates {
    SplitRates {
        stream_bytes_per_sec: bytes as f64,
        host_expert_bytes_per_sec: f64::INFINITY,
        host_slot_macs_per_sec: 1.0 / row_secs,
        host_fixed_secs: fixed,
    }
}

pub(super) fn synthetic_f32(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|index| ((index % 29) as f32 * 0.05 - 0.7).sin() * 0.3)
        .collect()
}

pub(super) fn make_table_mat(rows: usize, cols: usize, seed: usize, tq: bool) -> Mat {
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| (((i + 1) * (seed * 17 + 3)) % 97) as f32 * 0.03 - 1.4)
        .collect();
    let (dtype, payload) = if tq {
        mcf::encode_tq_tensor(&values, rows, cols, 64).expect("encode tq")
    } else {
        mcf::encode_nq_tensor(&values, rows, cols, 32).expect("encode nq4")
    };
    Mat::from_owned_raw(rows, cols, dtype, payload).expect("table mat")
}

pub(super) fn run_cpu_moe(block: &MoELayer, hidden: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let experts = block.experts.len();
    let top_k = block.top_k;
    let width = match &block.experts {
        MoEExperts::Separate(list) => list[0].up.rows(),
        MoEExperts::Stacked(stacked) => stacked.intermediate,
    };
    let blocks = hidden.max(width).div_ceil(32).max(1);
    let mut quant_q16: Vec<i16> = vec![0; blocks * 32];
    let mut quant_scales: Vec<f32> = vec![0.0; blocks];
    let mut logits = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let mut out = vec![0.0f32; hidden];
    let mut gate_up = vec![0.0f32; 2 * width];
    let mut act = vec![0.0f32; width];
    let mut expert_out = vec![0.0f32; hidden];
    let mut up = vec![0.0f32; width];
    let mut gate = vec![0.0f32; width];
    let mut scratch = MoeScratch {
        logits: &mut logits,
        indices: &mut indices,
        weights: &mut weights,
        out: &mut out,
        gate_up: &mut gate_up,
        act: &mut act,
        expert_out: &mut expert_out,
        up: &mut up,
        gate: &mut gate,
    };
    moe_block(
        block,
        hidden,
        x,
        &mut quant_q16,
        &mut quant_scales,
        &mut scratch,
    )
    .expect("cpu moe_block");
    (indices, out)
}

pub(super) fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    let diff = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    diff / scale
}
