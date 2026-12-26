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

pub(super) fn make_table_mats(
    rows: usize,
    cols: usize,
    experts: usize,
    seed_base: usize,
    tq: impl Fn(usize) -> bool,
) -> Vec<Mat> {
    (0..experts)
        .map(|expert| make_table_mat(rows, cols, expert + seed_base, tq(expert)))
        .collect()
}

pub(super) fn separate_table_matrix(cuda: &Cuda, mats: &[Mat]) -> TableExpertMatrix {
    let refs: Vec<&Mat> = mats.iter().collect();
    TableExpertMatrix::from_separate(cuda, &refs).expect("separate table matrix")
}

pub(super) struct SeparateTableFixture {
    pub(super) gates: Vec<Mat>,
    pub(super) ups: Vec<Mat>,
    pub(super) downs: Vec<Mat>,
    pub(super) layout: TableExpertLayout,
}

impl SeparateTableFixture {
    pub(super) fn cpu_experts(&self) -> MoEExperts {
        MoEExperts::Separate(
            (0..self.gates.len())
                .map(|expert| MoEExpert {
                    gate: Weight::QuantRaw {
                        name: format!("g{expert}"),
                        mat: self.gates[expert].clone(),
                    },
                    up: Weight::QuantRaw {
                        name: format!("u{expert}"),
                        mat: self.ups[expert].clone(),
                    },
                    down: Weight::QuantRaw {
                        name: format!("d{expert}"),
                        mat: self.downs[expert].clone(),
                    },
                })
                .collect(),
        )
    }
}

pub(super) fn separate_table_fixture(
    cuda: &Cuda,
    experts: usize,
    hidden: usize,
    width: usize,
    gate_seed: usize,
    up_seed: usize,
    down_seed: usize,
    gate_tq: impl Fn(usize) -> bool,
    down_tq: impl Fn(usize) -> bool,
) -> SeparateTableFixture {
    let gates = make_table_mats(width, hidden, experts, gate_seed, gate_tq);
    let ups = make_table_mats(width, hidden, experts, up_seed, |_| false);
    let downs = make_table_mats(hidden, width, experts, down_seed, down_tq);
    let layout = TableExpertLayout::Separate {
        gate: separate_table_matrix(cuda, &gates),
        up: separate_table_matrix(cuda, &ups),
        down: separate_table_matrix(cuda, &downs),
    };
    SeparateTableFixture {
        gates,
        ups,
        downs,
        layout,
    }
}

pub(super) struct StackedTableFixture {
    pub(super) gate_up: Mat,
    pub(super) down: Mat,
    pub(super) layout: TableExpertLayout,
}

impl StackedTableFixture {
    pub(super) fn cpu_experts(
        &self,
        experts: usize,
        width: usize,
        rows: StackedRows,
    ) -> MoEExperts {
        stacked_cpu_experts(
            StackedMat::Quant(self.gate_up.clone()),
            StackedMat::Quant(self.down.clone()),
            experts,
            width,
            rows,
        )
    }
}

pub(super) fn stacked_table_fixture(
    cuda: &Cuda,
    experts: usize,
    hidden: usize,
    width: usize,
    gate_up_seed: usize,
    down_seed: usize,
    tq: bool,
    layout: TableGateUpLayout,
) -> StackedTableFixture {
    let gate_up = make_table_mat(experts * 2 * width, hidden, gate_up_seed, tq);
    let down = make_table_mat(experts * hidden, width, down_seed, tq);
    let device_layout = TableExpertLayout::Stacked {
        gate_up: TableExpertMatrix::from_stacked(cuda, &gate_up, experts, 2 * width)
            .expect("stacked gate_up"),
        down: TableExpertMatrix::from_stacked(cuda, &down, experts, hidden).expect("stacked down"),
        layout,
    };
    StackedTableFixture {
        gate_up,
        down,
        layout: device_layout,
    }
}

pub(super) fn table_gate_up_layout(rows: StackedRows) -> TableGateUpLayout {
    match rows {
        StackedRows::Interleaved => TableGateUpLayout::Interleaved,
        StackedRows::Halves => TableGateUpLayout::Halves,
    }
}

pub(super) fn stacked_cpu_experts(
    gate_up: StackedMat,
    down: StackedMat,
    experts: usize,
    width: usize,
    rows: StackedRows,
) -> MoEExperts {
    MoEExperts::Stacked(Box::new(StackedExperts {
        gate_up,
        down,
        experts,
        intermediate: width,
        rows,
        gate_up_name: String::new(),
        down_name: String::new(),
    }))
}

pub(super) struct CpuMoeBlockSpec<'a> {
    pub(super) experts: MoEExperts,
    pub(super) hidden: usize,
    pub(super) router: &'a [f32],
    pub(super) bias: &'a [f32],
    pub(super) activation: MoEActivation,
    pub(super) router_score: RouterScore,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
}

pub(super) fn cpu_moe_block(spec: CpuMoeBlockSpec<'_>) -> MoELayer {
    let experts = spec.experts.len();
    let router_bytes: Vec<u8> = spec
        .router
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    MoELayer {
        router: Weight::Dense {
            name: "router".to_string(),
            mat: Mat::from_owned(experts, spec.hidden, ModelDType::F32, router_bytes)
                .expect("cpu router"),
        },
        expert_bias: LoadedVec {
            name: "bias".to_string(),
            dtype: ModelDType::F32,
            values: spec.bias.to_vec(),
        },
        shared: None,
        experts: spec.experts,
        activation: spec.activation,
        router_score: spec.router_score,
        top_k: spec.top_k,
        route_scale: spec.route_scale,
        norm_eps: spec.norm_eps,
    }
}

pub(super) fn native_expert_payload(
    format: ExpertFormat,
    experts: usize,
    rows: usize,
    cols: usize,
    codes: &[u8],
    scales: &[u8],
    factors: Option<&[f32]>,
) -> Vec<u8> {
    mcf::encode_native_experts(
        format,
        &[experts as u64, rows as u64, cols as u64],
        codes,
        scales,
        factors,
    )
    .expect("encode native experts")
}

pub(super) fn device_native_experts(
    cuda: &Cuda,
    format: ExpertFormat,
    experts: usize,
    rows: usize,
    cols: usize,
    payload: &[u8],
) -> NativeExpertWeights {
    NativeExpertWeights::from_payload(cuda, format, [experts, rows, cols], payload)
        .expect("device native experts")
}

pub(super) fn device_native_pair(
    cuda: &Cuda,
    format: ExpertFormat,
    experts: usize,
    hidden: usize,
    width: usize,
    gate_up_payload: &[u8],
    down_payload: &[u8],
) -> (NativeExpertWeights, NativeExpertWeights) {
    (
        device_native_experts(cuda, format, experts, 2 * width, hidden, gate_up_payload),
        device_native_experts(cuda, format, experts, hidden, width, down_payload),
    )
}

pub(super) struct NativeCpuBlockSpec<'a> {
    pub(super) experts: usize,
    pub(super) hidden: usize,
    pub(super) width: usize,
    pub(super) dtype: ModelDType,
    pub(super) gate_up_payload: &'a [u8],
    pub(super) down_payload: &'a [u8],
    pub(super) rows: StackedRows,
    pub(super) router: &'a [f32],
    pub(super) bias: &'a [f32],
    pub(super) activation: MoEActivation,
    pub(super) router_score: RouterScore,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
}

pub(super) fn native_cpu_block(spec: NativeCpuBlockSpec<'_>) -> MoELayer {
    let gate_up = NativeExpertMat::from_owned(
        spec.dtype,
        [spec.experts, 2 * spec.width, spec.hidden],
        spec.gate_up_payload.to_vec(),
    )
    .expect("cpu native gate_up");
    let down = NativeExpertMat::from_owned(
        spec.dtype,
        [spec.experts, spec.hidden, spec.width],
        spec.down_payload.to_vec(),
    )
    .expect("cpu native down");
    cpu_moe_block(CpuMoeBlockSpec {
        experts: stacked_cpu_experts(
            StackedMat::Native(gate_up),
            StackedMat::Native(down),
            spec.experts,
            spec.width,
            spec.rows,
        ),
        hidden: spec.hidden,
        router: spec.router,
        bias: spec.bias,
        activation: spec.activation,
        router_score: spec.router_score,
        top_k: spec.top_k,
        route_scale: spec.route_scale,
        norm_eps: spec.norm_eps,
    })
}

pub(super) fn nvfp4_batch_experts(
    cuda: &Cuda,
    experts: usize,
    hidden: usize,
    width: usize,
) -> (NativeExpertWeights, NativeExpertWeights) {
    let gate_up_codes: Vec<u8> = (0..experts * 2 * width * hidden / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(13) ^ 5) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(29) ^ (i >> 4).wrapping_mul(17) ^ 9) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let gate_up_scales: Vec<u8> = (0..experts * 2 * width * hidden / 16)
        .map(|i| 0x30 + ((i * 7) % 12) as u8)
        .collect();
    let gate_up_factors: Vec<f32> = (0..experts).map(|e| 1.0 - 0.1 * e as f32).collect();
    let gate_up_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        2 * width,
        hidden,
        &gate_up_codes,
        &gate_up_scales,
        Some(&gate_up_factors),
    );
    let down_codes: Vec<u8> = (0..experts * hidden * width / 2)
        .map(|i| {
            let hi = ((i.wrapping_mul(41) ^ (i >> 3).wrapping_mul(19) ^ 3) & 0x0F) as u8;
            let lo = ((i.wrapping_mul(31) ^ (i >> 4).wrapping_mul(23) ^ 7) & 0x0F) as u8;
            (hi << 4) | lo
        })
        .collect();
    let down_scales: Vec<u8> = (0..experts * hidden * width / 16)
        .map(|i| 0x2C + ((i * 5) % 12) as u8)
        .collect();
    let down_factors: Vec<f32> = (0..experts).map(|e| 0.75 + 0.05 * e as f32).collect();
    let down_payload = native_expert_payload(
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &down_codes,
        &down_scales,
        Some(&down_factors),
    );
    device_native_pair(
        cuda,
        ExpertFormat::NvFp4,
        experts,
        hidden,
        width,
        &gate_up_payload,
        &down_payload,
    )
}

pub(super) fn collect_single_token_rows(
    n: usize,
    hidden: usize,
    mut run: impl FnMut(usize, &mut [f32]),
) -> Vec<f32> {
    let mut rows = vec![0.0f32; n * hidden];
    for tok in 0..n {
        run(tok, &mut rows[tok * hidden..(tok + 1) * hidden]);
    }
    rows
}

pub(super) fn batch_row_residuals(
    got_batch: &[f32],
    want_rows: &[f32],
    n: usize,
    hidden: usize,
) -> (f32, f32) {
    let mut worst = 0.0f32;
    let mut wrong_row = f32::INFINITY;
    for tok in 0..n {
        let got_row = &got_batch[tok * hidden..(tok + 1) * hidden];
        let want_row = &want_rows[tok * hidden..(tok + 1) * hidden];
        let other_tok = (tok + 1) % n;
        let other_row = &want_rows[other_tok * hidden..(other_tok + 1) * hidden];
        worst = worst.max(relative(got_row, want_row));
        wrong_row = wrong_row.min(relative(got_row, other_row));
    }
    (worst, wrong_row)
}

pub(super) fn assert_batch_rows_match_single(
    got_batch: &[f32],
    tokens: impl IntoIterator<Item = usize>,
    hidden: usize,
    tolerance: f32,
    label: &str,
    mut single_row: impl FnMut(usize) -> Vec<f32>,
) {
    for tok in tokens {
        let want = single_row(tok);
        let rel = relative(&got_batch[tok * hidden..(tok + 1) * hidden], &want);
        assert!(rel < tolerance, "{label} tok={tok}: residual {rel:.2e}");
    }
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
