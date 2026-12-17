//! S2 gate: DDIM + CFG against the HF reference, replayed from its own noise.
//!
//! DDIM with guidance adds no sampling noise after the initial `z`, so a whole
//! run is reproducible from the prompt ids and one `z` per block.
//! `oracle/sigma/ddim.py` dumps exactly that on the instruct checkpoint (the one
//! whose contract is DDIM-32 CFG-3 temperature-0.3; the distilled checkpoint is
//! trained for exactly 2 NFE, so it refuses that grid), plus the gamma grid, per-NFE
//! conditional-logit checksums, `x_cond`/`x_guided` summaries and the committed
//! tokens. Rust consumes the same `z` through `InjectedNoise` and must commit the
//! same tokens.
//!
//! Gated behind `full-parity`: it loads an 8.5 GB container and runs 132
//! denoiser calls.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::diffusion::{
    Denoise, GammaBounds, InjectedNoise, LastStep, SampleConfig, Sampler, Sigma, StepObserver,
    TimeSchedule,
};
use serde::Deserialize;

const MODEL: &str = "Nemotron-Labs-Sigma-3B-instruct";
/// Measured per-NFE drift against the f32 reference: every readout argmax
/// agrees and the `x_guided` sums, taken over 512 values and divided by the
/// largest of them, sit within 3.1e-2. A wrong mask, position, schedule or a
/// leaked self-conditioning signal moves the same number by 5 or more (the
/// self-conditioning carry bug measured 5.013 before it was fixed), so this
/// bound keeps 3x headroom over the noise and 50x margin below a real fault.
const X_GUIDED_RELATIVE: f64 = 1e-1;

/// Two ranks that a top-5 comparison may swap: the gap between the two logits
/// must be within this fraction of the row's largest logit. The measured swaps
/// sit at 3e-5 relative.
const TOP_RANK_TIE: f32 = 1e-3;

#[derive(Deserialize)]
struct RowStats {
    argmax: i32,
    top5: Vec<i32>,
    sum: f64,
    max: f32,
    /// Not in the fixture: the six largest logits, kept to show that a top-5
    /// difference is a near tie at the rank boundary.
    #[serde(default)]
    top6_ids: Vec<i32>,
    #[serde(default)]
    top6_values: Vec<f32>,
}

#[derive(Deserialize)]
struct Estimate {
    sum: f64,
    absmax: f64,
}

#[derive(Deserialize)]
struct Step {
    i: usize,
    gamma: f64,
    x_cond: Estimate,
    x_guided: Estimate,
    #[serde(default)]
    logits: Option<Vec<RowStats>>,
}

#[derive(Deserialize)]
struct Block {
    index: usize,
    z0: Vec<Vec<f64>>,
    steps: Vec<Step>,
    tokens: Vec<i32>,
}

#[derive(Deserialize)]
struct Fixture {
    prompt_ids: Vec<i32>,
    steps: usize,
    block_length: usize,
    cfg: f64,
    score_temp: f64,
    embed_dim: usize,
    gamma_bounds: [f64; 2],
    grid: Vec<f64>,
    blocks: Vec<Block>,
    committed: Vec<i32>,
}

struct Seen {
    block: usize,
    step: usize,
    gamma: f64,
    cond: Estimate,
    guided: Estimate,
    rows: Option<Vec<RowStats>>,
}

/// Records what the driver saw at each NFE, so the fixture can be compared
/// without holding 32 rows of 131072 logits per step.
struct Recorder {
    seen: Vec<Seen>,
    vocab: usize,
}

fn estimate(values: &[f64]) -> Estimate {
    Estimate {
        sum: values.iter().sum(),
        absmax: values.iter().fold(0.0f64, |m, v| m.max(v.abs())),
    }
}

impl StepObserver for Recorder {
    fn on_step(&mut self, block: usize, step: usize, gamma: f64, out: &Denoise, _z: &[f64]) {
        let rows = (self.vocab > 0 && block == 0).then(|| {
            out.logits
                .chunks(self.vocab)
                .map(|row| {
                    let mut order: Vec<i32> = (0..row.len() as i32).collect();
                    order.sort_by(|&a, &b| {
                        row[b as usize]
                            .partial_cmp(&row[a as usize])
                            .expect("logit")
                    });
                    RowStats {
                        argmax: order[0],
                        top5: order[..5].to_vec(),
                        top6_ids: order[..6.min(order.len())].to_vec(),
                        top6_values: order[..6.min(order.len())]
                            .iter()
                            .map(|&i| row[i as usize])
                            .collect(),
                        sum: row.iter().map(|v| f64::from(*v)).sum(),
                        max: row[order[0] as usize],
                    }
                })
                .collect()
        });
        self.seen.push(Seen {
            block,
            step,
            gamma,
            cond: estimate(&out.x_cond),
            guided: estimate(&out.x_guided),
            rows,
        });
    }
}

#[test]
fn ddim_with_cfg_reproduces_the_reference_run() {
    let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string());
    let model = PathBuf::from(dir).join(format!("{MODEL}.mcf"));
    let fixture_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/ddim_fixture.json");
    let Ok(raw) = std::fs::read(&fixture_path) else {
        eprintln!(
            "skip: {} absent; see oracle/sigma/ddim.py",
            fixture_path.display()
        );
        return;
    };
    let fixture: Fixture = serde_json::from_slice(&raw).expect("fixture json");
    if !model.exists() {
        eprintln!("skip: {} absent", model.display());
        return;
    }

    let mut sigma = Sigma::load(&model, 0).expect("load sigma");
    assert_eq!(sigma.embed_dim(), fixture.embed_dim);
    assert_eq!(sigma.gamma_bounds, fixture.gamma_bounds);
    let total: usize = fixture.blocks.iter().map(|block| block.tokens.len()).sum();
    assert_eq!(total, fixture.committed.len());

    // One recorded z per block, consumed in block order.
    let mut stream = Vec::new();
    for block in &fixture.blocks {
        for row in &block.z0 {
            stream.extend_from_slice(row);
        }
    }
    let mut noise = InjectedNoise::new(stream);
    let mut recorder = Recorder {
        seen: Vec::new(),
        vocab: sigma.vocab(),
    };
    let config = SampleConfig {
        steps: fixture.steps,
        block_length: fixture.block_length,
        sampler: Sampler::Ddim,
        time_schedule: TimeSchedule::LogSnr,
        cfg: fixture.cfg,
        score_temp: fixture.score_temp,
        last_step: LastStep::Argmax,
        gamma_bounds: GammaBounds::Checkpoint,
        time_rho: 7.0,
        self_conditioning: None,
    };
    let mut blocks: Vec<Vec<i32>> = Vec::new();
    let (tokens, stats) = sigma
        .generate_with_observer(
            &fixture.prompt_ids,
            fixture.committed.len(),
            &config,
            &mut noise,
            &mut |block| {
                blocks.push(block.to_vec());
                true
            },
            &mut recorder,
        )
        .expect("generate");

    println!(
        "{} tokens, {} blocks, {} NFE ({:.1} per block), denoise {:.1}s commit {:.1}s",
        tokens.len(),
        stats.blocks,
        stats.nfe,
        stats.nfe as f64 / stats.blocks.max(1) as f64,
        stats.denoise.as_secs_f64(),
        stats.commit.as_secs_f64()
    );

    // The gate: identical committed tokens, block by block.
    assert_eq!(tokens, fixture.committed, "committed tokens diverged");
    for (index, expected) in fixture.blocks.iter().enumerate() {
        assert_eq!(
            blocks[index], expected.tokens,
            "block {} tokens diverged",
            expected.index
        );
    }
    assert_eq!(
        noise.remaining(),
        0,
        "recorded noise was not fully consumed"
    );

    // The grid must be the same walk, not just the same endpoints.
    let (gamma_0, gamma_1) = sigma.gamma_endpoints(GammaBounds::Checkpoint);
    let grid = TimeSchedule::LogSnr.grid(fixture.steps, gamma_0, gamma_1, 7.0);
    assert_eq!(grid.len(), fixture.grid.len());
    for (got, want) in grid.iter().zip(&fixture.grid) {
        assert!((got - want).abs() < 1e-12, "grid {got} vs {want}");
    }

    // Per-NFE agreement, so a drift that happens not to flip a token still shows
    // up. Every NFE of every block is compared.
    let mut worst_guided = 0.0f64;
    let mut worst_cond = 0.0f64;
    let mut argmax_misses = 0usize;
    let mut top5_misses = 0usize;
    let mut worst_logit_sum = 0.0f64;
    for expected in &fixture.blocks {
        for step in &expected.steps {
            let seen = recorder
                .seen
                .iter()
                .find(|seen| seen.block == expected.index && seen.step == step.i)
                .unwrap_or_else(|| {
                    panic!("block {} step {} was not evaluated", expected.index, step.i)
                });
            assert!(
                (seen.gamma - step.gamma).abs() < 1e-12,
                "block {} step {}: gamma {} vs {}",
                expected.index,
                step.i,
                seen.gamma,
                step.gamma
            );
            let cond_rel = (seen.cond.sum - step.x_cond.sum).abs() / step.x_cond.absmax;
            let guided_rel = (seen.guided.sum - step.x_guided.sum).abs() / step.x_guided.absmax;
            if guided_rel > 0.01 || cond_rel > 0.01 {
                eprintln!(
                    "block {} step {}: cond got {:.6} want {:.6} absmax {:.6} | guided got {:.6} want {:.6} absmax {:.6}",
                    expected.index,
                    step.i,
                    seen.cond.sum,
                    step.x_cond.sum,
                    step.x_cond.absmax,
                    seen.guided.sum,
                    step.x_guided.sum,
                    step.x_guided.absmax
                );
            }
            worst_cond = worst_cond.max(cond_rel);
            worst_guided = worst_guided.max(guided_rel);
            if let (Some(got), Some(want)) = (&seen.rows, &step.logits) {
                for (r, (got, want)) in got.iter().zip(want).enumerate() {
                    if got.argmax != want.argmax {
                        argmax_misses += 1;
                    }
                    if got.top5 != want.top5 {
                        top5_misses += 1;
                        // Only a near tie can reorder ranks under a
                        // reduction-order change. Every rank that moved must
                        // sit within TOP_RANK_TIE of the row's largest logit:
                        // a pure reorder compares the moved ids' own logits, a
                        // swap at the fifth rank compares ranks five and six.
                        let bound = TOP_RANK_TIE * want.max.abs().max(1.0);
                        let value_of = |id: i32| -> Option<f32> {
                            got.top6_ids
                                .iter()
                                .position(|&seen| seen == id)
                                .map(|at| got.top6_values[at])
                        };
                        for (rank, &id) in want.top5.iter().enumerate() {
                            if got.top5.get(rank) == Some(&id) {
                                continue;
                            }
                            match value_of(id) {
                                // The id kept its place in the top six but moved:
                                // its logit against the logit it swapped with.
                                Some(value) => {
                                    let other = got.top5[rank];
                                    let other_value =
                                        value_of(other).expect("a top-five id has a value");
                                    let gap = (value - other_value).abs();
                                    assert!(
                                        gap <= bound,
                                        "block {} step {} row {r}: {id} and {other} swapped \
                                         ranks by {gap} (bound {bound})",
                                        expected.index,
                                        step.i,
                                    );
                                }
                                // Boundary swap: the reference's fifth token is
                                // this model's sixth, so ranks five and six tie.
                                None => {
                                    assert!(
                                        got.top6_ids.len() == 6 && got.top6_ids[5] == id,
                                        "block {} step {} row {r}: {id} fell out of the top six",
                                        expected.index,
                                        step.i,
                                    );
                                    let gap = got.top6_values[4] - got.top6_values[5];
                                    assert!(
                                        gap <= bound,
                                        "block {} step {} row {r}: {id} swapped at the fifth \
                                         rank by {gap} (bound {bound})",
                                        expected.index,
                                        step.i,
                                    );
                                }
                            }
                        }
                        eprintln!(
                            "block {} step {} row {r}: near-tie top-5 swap: got {:?} want {:?}",
                            expected.index, step.i, got.top5, want.top5
                        );
                    }
                    worst_logit_sum =
                        worst_logit_sum.max((got.sum - want.sum).abs() / want.sum.abs().max(1.0));
                    assert!(
                        (got.max - want.max).abs() <= 1e-2 * want.max.abs().max(1.0),
                        "block {} step {} row {r}: max logit {} vs {}",
                        expected.index,
                        step.i,
                        got.max,
                        want.max
                    );
                }
            }
        }
    }
    println!(
        "per-NFE: x_cond {worst_cond:.3e}, x_guided {worst_guided:.3e}, logit sum \
         {worst_logit_sum:.3e}, argmax misses {argmax_misses}, top5 misses {top5_misses}"
    );
    assert_eq!(argmax_misses, 0, "readout argmax drifted");
    // Every top-5 difference above was checked to be a near tie; count them so
    // a future change that turns them into real reorderings fails the bound.
    assert!(
        top5_misses <= 8,
        "readout top five drifted in {top5_misses} rows, more than near ties explain"
    );
    assert!(
        worst_guided < X_GUIDED_RELATIVE,
        "x_guided drifted by {worst_guided:.3e} relative"
    );
}
