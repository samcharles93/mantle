//! The arithmetic behind the `--profile` table: roofline estimates, the
//! per-operation aggregate and its text rendering.
//!
//! Nothing here touches the device, so every number can be checked against
//! crafted inputs. The recorder in the parent module feeds it.

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// The two phases the table reports separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// A prompt pass.
    Prefill,
    /// One token of generation.
    Decode,
}

impl Stage {
    fn index(self) -> usize {
        self as usize
    }

    fn title(self) -> &'static str {
        match self {
            Stage::Prefill => "Prefill",
            Stage::Decode => "Decode",
        }
    }
}

/// The kinds of operation the table has a row for. One label is used for the
/// NVTX range and the table row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op {
    /// Token embedding lookup and upload.
    Embed,
    /// Per-layer input table (Gemma 4) and its projections.
    PerLayerInputs,
    /// Block-level RMSNorm.
    RmsNorm,
    /// Activation quantisation ahead of an integer GEMM or matvec.
    QuantizeActivations,
    /// Q, K, V and attention-gate projections.
    QkvProj,
    /// Projection bias, per-head Q/K norms and RoPE.
    QkNormRope,
    /// KV store, attention and the attention output gate.
    Attention,
    /// Attention output projection.
    OProj,
    /// A short-conv or DeltaNet block apart from its projections.
    Recurrent,
    /// The projections inside a short-conv or DeltaNet block.
    RecurrentProj,
    /// Residual add, with its post-norm when the layer has one.
    Residual,
    /// Residual add fused with the RMSNorm that follows it, and the activation
    /// quantise when the next matvec reads one.
    ResidualNorm,
    /// Block-attention residual of a looped decoder.
    BlockResidual,
    /// Cross-pass message-gate controllers of a looped decoder.
    MessageGate,
    /// Hyper-connection stream read/write mixers.
    StreamMix,
    /// Gate and up projections.
    GateUp,
    /// The gated activation between gate/up and down.
    Activation,
    /// The gated activation fused with the activation quantise ahead of down.
    ActivationQuant,
    /// Down projection.
    Down,
    /// Routed (mixture-of-experts) FFN.
    RoutedFfn,
    /// MoE router logits and top-k expert selection.
    MoeRoute,
    /// Splitting MoE tokens between device-resident and host-offloaded experts.
    MoeHostSplit,
    /// Streaming and computing pooled/offloaded MoE experts.
    MoeStream,
    /// Merging host-computed MoE outputs back into the device activation buffer.
    MoeHostMerge,
    /// Output projection to the vocabulary, with logit scaling.
    LmHead,
    /// Sidecar speculative drafter forward and candidate selection.
    SidecarDraft,
}

impl Op {
    /// The row label, also the NVTX range name.
    pub fn label(self) -> &'static str {
        match self {
            Op::Embed => "embed",
            Op::PerLayerInputs => "per-layer inputs",
            Op::RmsNorm => "rmsnorm",
            Op::QuantizeActivations => "quantise activations",
            Op::QkvProj => "q/k/v proj",
            Op::QkNormRope => "bias, qk norm, rope",
            Op::Attention => "attention",
            Op::OProj => "o proj",
            Op::Recurrent => "recurrent block",
            Op::RecurrentProj => "recurrent proj",
            Op::Residual => "residual add",
            Op::ResidualNorm => "residual add + rmsnorm",
            Op::BlockResidual => "block residual",
            Op::MessageGate => "message gate",
            Op::StreamMix => "stream mix",
            Op::GateUp => "gate/up proj",
            Op::Activation => "activation",
            Op::ActivationQuant => "activation + quantise",
            Op::Down => "down proj",
            Op::RoutedFfn => "routed ffn",
            Op::MoeRoute => "moe route",
            Op::MoeHostSplit => "moe host split",
            Op::MoeStream => "moe stream/compute",
            Op::MoeHostMerge => "moe host merge",
            Op::LmHead => "lm_head",
            Op::SidecarDraft => "sidecar draft",
        }
    }
}

/// The execution unit a kernel's arithmetic runs on, which picks the compute
/// roof. `Memory` marks an operation with no arithmetic worth bounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compute {
    Memory,
    Fp32,
    /// `__dp4a` integer dot products, the decode matvec.
    Dp4a,
    /// Half-precision tensor cores with f32 accumulation.
    TensorF16,
    /// Int8 tensor cores, the quantised prefill GEMM.
    TensorI8,
}

/// What an operation must move and compute at least once, from its shapes and
/// weight format. A lower bound: caches and re-reads only add to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub bytes: u64,
    pub flops: u64,
    pub compute: Compute,
}

impl Cost {
    /// An operation bounded by its traffic alone.
    pub fn traffic(bytes: usize) -> Self {
        Self {
            bytes: bytes as u64,
            flops: 0,
            compute: Compute::Memory,
        }
    }

    /// Writing `rows` activation vectors of `cols` values as int8 blocks of 32
    /// with one f32 scale each.
    pub fn quantize_activations(rows: usize, cols: usize) -> Self {
        Self::traffic(rows * cols * 4 + rows * cols + rows * cols.div_ceil(32) * 4)
    }

    /// Two operations timed as one: the sum of their traffic and arithmetic,
    /// on the unit that has arithmetic (the first one's when both do).
    pub fn plus(self, other: Self) -> Self {
        Self {
            bytes: self.bytes + other.bytes,
            flops: self.flops + other.flops,
            compute: if self.flops > 0 || other.flops == 0 {
                self.compute
            } else {
                other.compute
            },
        }
    }

    /// An operation with arithmetic on `compute`.
    pub fn work(bytes: usize, flops: usize, compute: Compute) -> Self {
        Self {
            bytes: bytes as u64,
            flops: flops as u64,
            compute,
        }
    }
}

/// The device attributes the peaks are derived from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attributes {
    pub sm_count: i32,
    /// Peak SM clock, kHz.
    pub sm_clock_khz: i32,
    /// Peak memory clock, kHz.
    pub memory_clock_khz: i32,
    pub bus_width_bits: i32,
    pub major: i32,
    pub minor: i32,
}

/// Arithmetic per SM per clock for the compute classes, by architecture.
struct Rates {
    fp32: f64,
    dp4a: f64,
    tensor_f16: f64,
    tensor_i8: Option<f64>,
}

/// CUDA reports no per-SM throughput, so it comes from the architecture:
/// the published per-SM rates for each compute capability, as operations
/// (a multiply-add counts as two) per SM per clock. The f16 tensor rate is
/// the f32-accumulate one, which is half the f16-accumulate rate on GeForce
/// parts. A capability not listed has no compute roof.
fn rates(major: i32, minor: i32) -> Option<Rates> {
    let rates = match (major, minor) {
        (7, 0) => Rates {
            fp32: 128.0,
            dp4a: 512.0,
            tensor_f16: 1024.0,
            tensor_i8: None,
        },
        (7, 5) => Rates {
            fp32: 128.0,
            dp4a: 512.0,
            tensor_f16: 1024.0,
            tensor_i8: Some(2048.0),
        },
        (8, 0) => Rates {
            fp32: 128.0,
            dp4a: 512.0,
            tensor_f16: 2048.0,
            tensor_i8: Some(4096.0),
        },
        (8, 6) | (8, 9) | (12, 0) | (12, 1) => Rates {
            fp32: 256.0,
            dp4a: 512.0,
            tensor_f16: 512.0,
            tensor_i8: Some(2048.0),
        },
        (9, 0) => Rates {
            fp32: 256.0,
            dp4a: 512.0,
            tensor_f16: 4096.0,
            tensor_i8: Some(8192.0),
        },
        _ => return None,
    };
    Some(rates)
}

/// Theoretical peaks of the device the run is on.
///
/// Memory bandwidth is `2 * memory clock * bus width / 8`: the memory moves
/// two words per clock. Compute peaks are `SMs * SM clock * rate per SM per
/// clock`. Both use the peak clocks the driver reports, so they are ceilings:
/// a laptop part under its power limit runs below them and no kernel reaches
/// the memory figure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceLimits {
    pub attributes: Attributes,
    /// Bytes per second.
    pub bandwidth: f64,
    /// Operations per second, `None` where the architecture has no entry.
    pub fp32: Option<f64>,
    pub dp4a: Option<f64>,
    pub tensor_f16: Option<f64>,
    pub tensor_i8: Option<f64>,
}

impl DeviceLimits {
    /// Derives the peaks from the device attributes.
    pub fn from_attributes(attributes: Attributes) -> Self {
        let a = attributes;
        let bandwidth =
            2.0 * f64::from(a.memory_clock_khz) * 1e3 * f64::from(a.bus_width_bits) / 8.0;
        let sm_clocks = f64::from(a.sm_count) * f64::from(a.sm_clock_khz) * 1e3;
        let table = rates(a.major, a.minor);
        Self {
            attributes,
            bandwidth,
            fp32: table.as_ref().map(|r| sm_clocks * r.fp32),
            dp4a: table.as_ref().map(|r| sm_clocks * r.dp4a),
            tensor_f16: table.as_ref().map(|r| sm_clocks * r.tensor_f16),
            tensor_i8: table
                .as_ref()
                .and_then(|r| r.tensor_i8)
                .map(|rate| sm_clocks * rate),
        }
    }

    /// The compute peak for `class`, if the architecture has one.
    pub fn peak(&self, class: Compute) -> Option<f64> {
        match class {
            Compute::Memory => None,
            Compute::Fp32 => self.fp32,
            Compute::Dp4a => self.dp4a,
            Compute::TensorF16 => self.tensor_f16,
            Compute::TensorI8 => self.tensor_i8,
        }
    }
}

/// The fastest a call could run: its traffic at peak bandwidth against its
/// arithmetic at the peak of its unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roof {
    pub memory_seconds: f64,
    pub compute_seconds: f64,
}

impl Roof {
    pub fn of(cost: &Cost, limits: &DeviceLimits) -> Self {
        let memory_seconds = if limits.bandwidth > 0.0 {
            cost.bytes as f64 / limits.bandwidth
        } else {
            0.0
        };
        let compute_seconds = match limits.peak(cost.compute) {
            Some(peak) if cost.flops > 0 && peak > 0.0 => cost.flops as f64 / peak,
            _ => 0.0,
        };
        Self {
            memory_seconds,
            compute_seconds,
        }
    }

    pub fn seconds(&self) -> f64 {
        self.memory_seconds.max(self.compute_seconds)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Entry {
    calls: u64,
    seconds: f64,
    bytes: u64,
    flops: u64,
    memory_seconds: f64,
    compute_seconds: f64,
    roof_seconds: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StageTotals {
    passes: u64,
    tokens: u64,
    wall_seconds: f64,
}

/// Everything recorded so far, by phase and operation.
#[derive(Clone, Debug)]
pub struct Aggregate {
    limits: DeviceLimits,
    graph_replay_suppressed: bool,
    stages: [StageTotals; 2],
    entries: BTreeMap<(Stage, Op), Entry>,
}

impl Aggregate {
    pub fn new(limits: DeviceLimits) -> Self {
        Self {
            limits,
            graph_replay_suppressed: false,
            stages: [StageTotals::default(); 2],
            entries: BTreeMap::new(),
        }
    }

    /// Marks whether CUDA graph replay was requested but suppressed by profiling.
    pub fn set_graph_replay_suppressed(&mut self, suppressed: bool) {
        self.graph_replay_suppressed = suppressed;
    }

    /// Whether CUDA graph replay was requested but suppressed by profiling.
    pub fn graph_replay_suppressed(&self) -> bool {
        self.graph_replay_suppressed
    }

    /// Clears accumulated stage totals and per-operation entries while preserving
    /// device limits and the graph-replay suppression flag.
    pub fn reset(&mut self) {
        self.stages = [StageTotals::default(); 2];
        self.entries.clear();
    }

    /// Adds one call of `op` that took `seconds` of device time, excluding any
    /// operation nested inside it.
    pub fn record(&mut self, stage: Stage, op: Op, seconds: f64, cost: Cost) {
        let roof = Roof::of(&cost, &self.limits);
        let entry = self.entries.entry((stage, op)).or_default();
        entry.calls += 1;
        entry.seconds += seconds;
        entry.bytes += cost.bytes;
        entry.flops += cost.flops;
        entry.memory_seconds += roof.memory_seconds;
        entry.compute_seconds += roof.compute_seconds;
        entry.roof_seconds += roof.seconds();
    }

    /// Closes one pass of `stage`: its wall-clock time and the tokens it ran.
    pub fn finish_stage(&mut self, stage: Stage, wall_seconds: f64, tokens: usize) {
        let totals = &mut self.stages[stage.index()];
        totals.passes += 1;
        totals.tokens += tokens as u64;
        totals.wall_seconds += wall_seconds;
    }

    /// The device peaks the roofs are computed against.
    pub fn limits(&self) -> &DeviceLimits {
        &self.limits
    }

    /// Whether nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.stages.iter().all(|totals| totals.passes == 0)
    }

    /// Calls recorded for `op` in `stage`.
    pub fn calls(&self, stage: Stage, op: Op) -> u64 {
        self.entries
            .get(&(stage, op))
            .map_or(0, |entry| entry.calls)
    }

    /// Device seconds recorded for `op` in `stage`.
    pub fn seconds(&self, stage: Stage, op: Op) -> f64 {
        self.entries
            .get(&(stage, op))
            .map_or(0.0, |entry| entry.seconds)
    }

    /// Device seconds recorded across the operations of `stage`.
    pub fn timed_seconds(&self, stage: Stage) -> f64 {
        self.entries
            .iter()
            .filter(|((s, _), _)| *s == stage)
            .map(|(_, entry)| entry.seconds)
            .sum()
    }

    /// Wall-clock seconds of `stage`.
    pub fn wall_seconds(&self, stage: Stage) -> f64 {
        self.stages[stage.index()].wall_seconds
    }

    /// The table, one block per phase that ran.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let a = &self.limits.attributes;
        let _ = writeln!(
            out,
            "Device peaks from attributes: {:.1} GB/s memory, {} SMs at {} MHz, compute capability {}.{}",
            self.limits.bandwidth / 1e9,
            a.sm_count,
            a.sm_clock_khz / 1000,
            a.major,
            a.minor
        );
        let _ = writeln!(
            out,
            "  fp32 {}, dp4a {}, f16 tensor {}, int8 tensor {}",
            tera(self.limits.fp32),
            tera(self.limits.dp4a),
            tera(self.limits.tensor_f16),
            tera(self.limits.tensor_i8)
        );
        if self.graph_replay_suppressed {
            let _ = writeln!(
                out,
                "Note: CUDA graph replay (and aux-stream shared-expert fork) was disabled for per-op timing; wall tok/s reflects ungraphed launches."
            );
        }
        for stage in [Stage::Prefill, Stage::Decode] {
            let totals = self.stages[stage.index()];
            if totals.passes == 0 {
                continue;
            }
            out.push('\n');
            self.render_stage(&mut out, stage, totals);
        }
        out
    }

    fn render_stage(&self, out: &mut String, stage: Stage, totals: StageTotals) {
        let wall = totals.wall_seconds;
        let rate = if wall > 0.0 {
            totals.tokens as f64 / wall
        } else {
            0.0
        };
        let unit = match stage {
            Stage::Prefill => "prompt tokens",
            Stage::Decode => "tokens",
        };
        let _ = writeln!(
            out,
            "{}: {} {}, {} {}, {:.1} {}/s",
            stage.title(),
            totals.passes,
            if totals.passes == 1 { "pass" } else { "passes" },
            totals.tokens,
            unit,
            rate,
            unit
        );
        let _ = writeln!(
            out,
            "{:<22} {:>7} {:>10} {:>7} {:>10} {:>8} {:>8} {:>7} {:>7}",
            "operation",
            "calls",
            "total ms",
            "% phase",
            "mean us",
            "GB/s",
            "TFLOP/s",
            "bound",
            "% roof"
        );
        let mut rows: Vec<(Op, &Entry)> = self
            .entries
            .iter()
            .filter(|((s, _), _)| *s == stage)
            .map(|((_, op), entry)| (*op, entry))
            .collect();
        rows.sort_by(|a, b| {
            b.1.seconds
                .total_cmp(&a.1.seconds)
                .then_with(|| a.0.cmp(&b.0))
        });
        let timed: f64 = rows.iter().map(|(_, entry)| entry.seconds).sum();
        for (op, entry) in rows {
            let _ = writeln!(out, "{}", self.row(op, entry, wall));
        }
        let gap = wall - timed;
        let _ = writeln!(
            out,
            "{:<22} {:>7} {:>10.2} {:>6.1}%",
            "timed total",
            "",
            timed * 1e3,
            percent(timed, wall)
        );
        let _ = writeln!(
            out,
            "{:<22} {:>7} {:>10.2} {:>6.1}%",
            "untimed gap",
            "",
            gap * 1e3,
            percent(gap, wall)
        );
        let _ = writeln!(
            out,
            "{:<22} {:>7} {:>10.2} {:>6.1}%",
            "wall clock",
            "",
            wall * 1e3,
            100.0
        );
    }

    fn row(&self, op: Op, entry: &Entry, wall: f64) -> String {
        let mean_us = entry.seconds / entry.calls.max(1) as f64 * 1e6;
        let gbps = if entry.bytes > 0 && entry.seconds > 0.0 {
            format!("{:.1}", entry.bytes as f64 / entry.seconds / 1e9)
        } else {
            "-".to_string()
        };
        let tflops = if entry.flops > 0 && entry.seconds > 0.0 {
            format!("{:.2}", entry.flops as f64 / entry.seconds / 1e12)
        } else {
            "-".to_string()
        };
        let (bound, roof) = if entry.roof_seconds > 0.0 && entry.seconds > 0.0 {
            let bound = if entry.compute_seconds > entry.memory_seconds {
                "compute"
            } else {
                "memory"
            };
            (
                bound,
                format!("{:.1}", entry.roof_seconds / entry.seconds * 100.0),
            )
        } else {
            ("-", "-".to_string())
        };
        format!(
            "{:<22} {:>7} {:>10.2} {:>6.1}% {:>10.1} {:>8} {:>8} {:>7} {:>7}",
            op.label(),
            entry.calls,
            entry.seconds * 1e3,
            percent(entry.seconds, wall),
            mean_us,
            gbps,
            tflops,
            bound,
            roof
        )
    }
}

fn percent(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        part / whole * 100.0
    } else {
        0.0
    }
}

fn tera(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{:.1} T", v / 1e12),
        None => "n/a".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with round numbers: 100 GB/s, 1 Tera-op/s on every unit.
    fn limits() -> DeviceLimits {
        DeviceLimits {
            attributes: Attributes {
                sm_count: 10,
                sm_clock_khz: 1_000_000,
                memory_clock_khz: 1_000_000,
                bus_width_bits: 400,
                major: 8,
                minor: 6,
            },
            bandwidth: 100e9,
            fp32: Some(1e12),
            dp4a: Some(1e12),
            tensor_f16: Some(1e12),
            tensor_i8: Some(2e12),
        }
    }

    #[test]
    fn peaks_come_from_the_attributes() {
        // The RTX 3050 Laptop: 16 SMs at 2100 MHz, 6001 MHz memory on 128 bits.
        let limits = DeviceLimits::from_attributes(Attributes {
            sm_count: 16,
            sm_clock_khz: 2_100_000,
            memory_clock_khz: 6_001_000,
            bus_width_bits: 128,
            major: 8,
            minor: 6,
        });
        assert!((limits.bandwidth - 192.032e9).abs() < 1e3);
        assert!((limits.fp32.unwrap() - 16.0 * 2.1e9 * 256.0).abs() < 1.0);
        assert!((limits.tensor_i8.unwrap() - 16.0 * 2.1e9 * 2048.0).abs() < 1.0);
        assert!((limits.tensor_f16.unwrap() - 16.0 * 2.1e9 * 512.0).abs() < 1.0);
    }

    #[test]
    fn blackwell_sm120_peaks_match_published_rates() {
        // RTX 5090 (GB202, sm_120): 170 SMs at 2407 MHz, 14001 MHz memory on 512 bits.
        let limits = DeviceLimits::from_attributes(Attributes {
            sm_count: 170,
            sm_clock_khz: 2_407_000,
            memory_clock_khz: 14_001_000,
            bus_width_bits: 512,
            major: 12,
            minor: 0,
        });
        let sm_clocks = 170.0 * 2.407e9;
        assert!((limits.fp32.unwrap() - sm_clocks * 256.0).abs() < 1.0);
        assert!((limits.dp4a.unwrap() - sm_clocks * 512.0).abs() < 1.0);
        assert!((limits.tensor_f16.unwrap() - sm_clocks * 512.0).abs() < 1.0);
        assert!((limits.tensor_i8.unwrap() - sm_clocks * 2048.0).abs() < 1.0);
    }

    #[test]
    fn unknown_architecture_has_no_compute_roof() {
        let limits = DeviceLimits::from_attributes(Attributes {
            sm_count: 16,
            sm_clock_khz: 2_000_000,
            memory_clock_khz: 5_000_000,
            bus_width_bits: 128,
            major: 99,
            minor: 0,
        });
        assert!(limits.bandwidth > 0.0);
        assert_eq!(limits.peak(Compute::TensorI8), None);
        let roof = Roof::of(&Cost::work(1000, 1_000_000, Compute::TensorI8), &limits);
        assert_eq!(roof.compute_seconds, 0.0);
        assert!(roof.memory_seconds > 0.0);
    }

    #[test]
    fn roof_is_the_larger_of_traffic_and_arithmetic() {
        let limits = limits();
        // 1 GB at 100 GB/s is 10 ms; 5 Gflop at 1 Tflop/s is 5 ms.
        let memory = Roof::of(
            &Cost::work(1_000_000_000, 5_000_000_000, Compute::Fp32),
            &limits,
        );
        assert!((memory.seconds() - 0.010).abs() < 1e-12);
        // 1 MB is 10 us; 1 Gflop on the int8 units at 2 Tflop/s is 500 us.
        let compute = Roof::of(
            &Cost::work(1_000_000, 1_000_000_000, Compute::TensorI8),
            &limits,
        );
        assert!((compute.seconds() - 500e-6).abs() < 1e-12);
        assert!(compute.compute_seconds > compute.memory_seconds);
        // Traffic only: no compute side whatever the flops field says.
        let traffic = Roof::of(&Cost::traffic(2_000_000), &limits);
        assert_eq!(traffic.compute_seconds, 0.0);
        assert!((traffic.seconds() - 20e-6).abs() < 1e-12);
    }

    #[test]
    fn aggregate_sums_calls_and_reconciles_with_the_wall() {
        let mut agg = Aggregate::new(limits());
        // Two matvecs of 1 MB in 20 us each: memory bound at half the roof.
        for _ in 0..2 {
            agg.record(
                Stage::Decode,
                Op::Down,
                20e-6,
                Cost::work(1_000_000, 4_000_000, Compute::Dp4a),
            );
        }
        agg.record(Stage::Decode, Op::RmsNorm, 5e-6, Cost::traffic(100_000));
        agg.finish_stage(Stage::Decode, 60e-6, 1);
        assert_eq!(agg.calls(Stage::Decode, Op::Down), 2);
        assert_eq!(agg.calls(Stage::Prefill, Op::Down), 0);
        assert!((agg.timed_seconds(Stage::Decode) - 45e-6).abs() < 1e-15);
        assert!((agg.wall_seconds(Stage::Decode) - 60e-6).abs() < 1e-15);

        let text = agg.render();
        let down = text.lines().find(|l| l.starts_with("down proj")).unwrap();
        let cols: Vec<&str> = down.split_whitespace().collect();
        // down proj, calls, total ms, % phase, mean us, GB/s, TFLOP/s, bound, % roof
        let numbers: Vec<&str> = cols[2..].to_vec();
        assert_eq!(numbers[0], "2");
        assert_eq!(numbers[1], "0.04");
        assert_eq!(numbers[2], "66.7%");
        assert_eq!(numbers[3], "20.0");
        assert_eq!(numbers[4], "50.0");
        assert_eq!(numbers[5], "0.20");
        assert_eq!(numbers[6], "memory");
        assert_eq!(numbers[7], "50.0");
        let gap = text.lines().find(|l| l.starts_with("untimed gap")).unwrap();
        assert!(gap.contains("0.01"), "{gap}");
        assert!(gap.contains("25.0%"), "{gap}");
        let wall = text.lines().find(|l| l.starts_with("wall clock")).unwrap();
        assert!(wall.contains("0.06") && wall.contains("100.0%"), "{wall}");
    }

    #[test]
    fn compute_bound_rows_are_labelled_and_rows_sort_by_time() {
        let mut agg = Aggregate::new(limits());
        agg.record(Stage::Prefill, Op::RmsNorm, 1e-3, Cost::traffic(1_000_000));
        agg.record(
            Stage::Prefill,
            Op::GateUp,
            4e-3,
            Cost::work(1_000_000, 4_000_000_000, Compute::TensorI8),
        );
        agg.finish_stage(Stage::Prefill, 5.5e-3, 128);
        let text = agg.render();
        let order: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("gate/up") || l.starts_with("rmsnorm"))
            .collect();
        assert!(order[0].starts_with("gate/up"), "slowest first: {order:?}");
        assert!(order[0].contains("compute"), "{}", order[0]);
        assert!(order[1].contains("memory"), "{}", order[1]);
        assert!(
            text.contains("Prefill: 1 pass, 128 prompt tokens"),
            "{text}"
        );
        assert!(
            !text.contains("Decode:"),
            "a stage that did not run is omitted"
        );
    }

    #[test]
    fn summed_costs_add_traffic_and_arithmetic() {
        let a = Cost::work(100, 1000, Compute::Dp4a);
        let b = Cost::work(50, 500, Compute::Dp4a);
        assert_eq!(a.plus(b), Cost::work(150, 1500, Compute::Dp4a));
        let norm = Cost::traffic(10);
        assert_eq!(norm.plus(a).compute, Compute::Dp4a);
        assert_eq!(a.plus(norm).compute, Compute::Dp4a);
    }

    #[test]
    fn rows_without_a_cost_show_dashes() {
        let mut agg = Aggregate::new(limits());
        agg.record(
            Stage::Decode,
            Op::Embed,
            10e-6,
            Cost {
                bytes: 0,
                flops: 0,
                compute: Compute::Memory,
            },
        );
        agg.finish_stage(Stage::Decode, 10e-6, 1);
        let text = agg.render();
        let row = text.lines().find(|l| l.starts_with("embed")).unwrap();
        assert!(row.trim_end().ends_with('-'), "{row}");
        assert!(!agg.is_empty());
        assert!(Aggregate::new(limits()).is_empty());
    }

    #[test]
    fn graph_replay_suppressed_banner_only_appears_when_suppressed() {
        let mut agg = Aggregate::new(limits());
        agg.record(Stage::Decode, Op::RmsNorm, 5e-6, Cost::traffic(100_000));
        agg.finish_stage(Stage::Decode, 10e-6, 1);
        assert!(
            !agg.render().contains("CUDA graph replay"),
            "banner must not appear when graph replay was not suppressed"
        );

        agg.set_graph_replay_suppressed(true);
        let text = agg.render();
        assert!(
            text.contains("CUDA graph replay") && text.contains("ungraphed launches"),
            "expected suppressed-graph banner in:\n{text}"
        );

        agg.set_graph_replay_suppressed(false);
        assert!(
            !agg.render().contains("CUDA graph replay"),
            "banner must clear when flag is false"
        );
    }

    #[test]
    fn moe_substep_ops_have_expected_labels() {
        assert_eq!(Op::MoeRoute.label(), "moe route");
        assert_eq!(Op::MoeHostSplit.label(), "moe host split");
        assert_eq!(Op::MoeStream.label(), "moe stream/compute");
        assert_eq!(Op::MoeHostMerge.label(), "moe host merge");
        assert_eq!(Op::SidecarDraft.label(), "sidecar draft");
    }

    #[test]
    fn sidecar_draft_row_renders_in_decode_table() {
        let mut agg = Aggregate::new(limits());
        agg.record(
            Stage::Decode,
            Op::SidecarDraft,
            1.5e-3,
            Cost::work(1_000_000, 2_000_000, Compute::Dp4a),
        );
        agg.finish_stage(Stage::Decode, 2.0e-3, 4);
        let text = agg.render();
        assert!(text.contains("Decode: 1 pass, 4 tokens"), "{text}");
        assert!(
            text.lines().any(|l| l.starts_with("sidecar draft")),
            "{text}"
        );
    }

    #[test]
    fn aggregate_reset_clears_samples_and_preserves_limits_and_graph_flag() {
        let mut agg = Aggregate::new(limits());
        agg.set_graph_replay_suppressed(true);
        agg.record(Stage::Prefill, Op::MoeRoute, 1e-3, Cost::traffic(4096));
        agg.finish_stage(Stage::Prefill, 1.5e-3, 16);
        agg.record(Stage::Decode, Op::MoeStream, 2e-3, Cost::traffic(8192));
        agg.finish_stage(Stage::Decode, 2.5e-3, 1);

        assert!(!agg.is_empty());
        assert_eq!(agg.calls(Stage::Prefill, Op::MoeRoute), 1);
        assert_eq!(agg.calls(Stage::Decode, Op::MoeStream), 1);

        agg.reset();

        assert!(agg.is_empty());
        assert_eq!(agg.calls(Stage::Prefill, Op::MoeRoute), 0);
        assert_eq!(agg.calls(Stage::Decode, Op::MoeStream), 0);
        assert_eq!(agg.wall_seconds(Stage::Prefill), 0.0);
        assert_eq!(agg.wall_seconds(Stage::Decode), 0.0);
        assert_eq!(*agg.limits(), limits());
        assert!(agg.graph_replay_suppressed());
    }
}
