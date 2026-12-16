//! Standalone timing of the single-row residual + RMSNorm decode kernels.
//!
//! The `--profile` table times a span between two stream events with decode
//! graphs off, so a kernel shorter than a host launch also carries the idle gap
//! before the next launch. These tests time the same kernels three ways at the
//! shapes a real container declares: back to back from the host, replayed from
//! a captured graph, and at one eighth of the width (what one block would do if
//! the row were split over eight SMs). A no-op-sized add gives the launch floor
//! each figure should be read against.
//!
//! Ignored: they need a GPU and print numbers rather than assert. Shapes come
//! from each container's HF config section; where the container is too large
//! to copy to the GPU host, `<prefix>.config.json` in the model directory
//! (that section's bytes, extracted) stands in for it.
//!
//! ```sh
//! cargo test --release --manifest-path cuda/Cargo.toml residual_timing -- --ignored --nocapture --test-threads=1
//! ```

use std::path::PathBuf;
use std::time::Instant;

use mantle_model::arch::load_hf_config_bytes;
use mcf::SectionType;

use crate::graph::capture_graph;
use crate::{
    Cuda, CudaError, DeviceBuffer, QuantTarget, ResidualRmsNorm, add_vectors_n,
    block_residual_multi, block_residual_rmsnorm_quant,
};

/// Launches per graph and per host-launched round.
const LAUNCHES: usize = 100;
/// Graph replays (and host rounds) per measurement; the best round is kept.
const ROUNDS: usize = 10;

/// The shapes a container declares, read from its config.
struct Shape {
    name: String,
    hidden: usize,
    /// Most rows a block residual reads: every completed block plus the
    /// running one.
    max_rows: usize,
    eps: f32,
}

/// The HF config of the model named by `prefix`, and where it came from: the
/// smallest container whose name starts with `prefix` (quantisations of one
/// model share a config), else `<prefix>.config.json`.
fn config(prefix: &str) -> Option<(String, Vec<u8>)> {
    let dir = mantle_testkit::model_dir();
    let smallest = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.starts_with(prefix) && name.ends_with(".mcf")
        })
        .filter_map(|e| Some((e.metadata().ok()?.len(), e.path())))
        .min()
        .map(|(_, path)| path);
    if let Some(path) = smallest {
        let file = mcf::File::map(&path).expect("map container");
        let section = file
            .section(SectionType::HF_CONFIG_JSON)
            .expect("HF config section");
        let limit = mcf::section_size_limit(SectionType::HF_CONFIG_JSON).unwrap_or(16 << 20);
        let bytes = file
            .section_data_bounded(section, limit)
            .expect("config bytes")
            .to_vec();
        return Some((path.file_name()?.to_string_lossy().into_owned(), bytes));
    }
    let extracted: PathBuf = dir.join(format!("{prefix}.config.json"));
    let bytes = std::fs::read(&extracted).ok()?;
    Some((extracted.file_name()?.to_string_lossy().into_owned(), bytes))
}

fn shape(prefix: &str) -> Option<Shape> {
    let Some((name, bytes)) = config(prefix) else {
        mantle_testkit::skip!("skipping {prefix} timing: no container or config in model dir");
        return None;
    };
    let cfg = load_hf_config_bytes(&bytes).expect("parse config");
    let layers = usize::try_from(cfg.num_hidden_layers).expect("layers");
    let block = usize::try_from(cfg.n_layers_per_attn_res_block.max(1)).expect("block");
    Some(Shape {
        name,
        hidden: usize::try_from(cfg.hidden_size).expect("hidden"),
        max_rows: layers.div_ceil(block) + 1,
        eps: cfg.rms_norm_eps as f32,
    })
}

fn device() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping residual timing: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

/// Microseconds per launch: host-launched back to back, and replayed from a
/// graph of [`LAUNCHES`] launches. Both keep the best of [`ROUNDS`].
fn time<F>(cuda: &Cuda, mut launch: F) -> (f64, f64)
where
    F: FnMut(&Cuda) -> Result<(), CudaError>,
{
    let mut host = f64::MAX;
    for _ in 0..ROUNDS {
        cuda.synchronize().expect("sync");
        let started = Instant::now();
        for _ in 0..LAUNCHES {
            launch(cuda).expect("launch");
        }
        cuda.synchronize().expect("sync");
        host = host.min(started.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
    }
    let mut sequence = |c: &Cuda| -> Result<(), CudaError> {
        for _ in 0..LAUNCHES {
            launch(c)?;
        }
        Ok(())
    };
    let exec = capture_graph(cuda, &mut sequence).expect("capture");
    let mut graphed = f64::MAX;
    for _ in 0..ROUNDS {
        cuda.synchronize().expect("sync");
        let started = Instant::now();
        exec.launch(cuda).expect("graph launch");
        cuda.synchronize().expect("sync");
        graphed = graphed.min(started.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
    }
    (host, graphed)
}

/// Device buffers for one row of `hidden` and a stack of `rows - 1` more.
struct Buffers {
    stack: DeviceBuffer,
    cur: DeviceBuffer,
    query: DeviceBuffer,
    weight: DeviceBuffer,
    out: DeviceBuffer,
    outs: DeviceBuffer,
    xq: DeviceBuffer,
    xs: DeviceBuffer,
}

impl Buffers {
    fn new(cuda: &Cuda, hidden: usize, max_rows: usize) -> Self {
        let ramp = |n: usize, k: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * k).sin() + 1.1) * 0.5).collect()
        };
        Self {
            stack: cuda
                .alloc_from(&ramp(max_rows * hidden, 0.37))
                .expect("stack"),
            cur: cuda.alloc_from(&ramp(hidden, 0.11)).expect("cur"),
            query: cuda.alloc_from(&ramp(4 * hidden, 0.07)).expect("query"),
            weight: cuda.alloc_from(&ramp(hidden, 0.05)).expect("weight"),
            out: cuda.alloc_f32(hidden).expect("out"),
            outs: cuda.alloc_f32(4 * hidden).expect("outs"),
            xq: cuda.alloc_i8(hidden).expect("xq"),
            xs: cuda.alloc_f32(hidden.div_ceil(32)).expect("xs"),
        }
    }
}

fn floor(cuda: &Cuda) -> (f64, f64) {
    let mut dst = cuda.alloc_f32(32).expect("dst");
    let src = cuda.alloc_f32(32).expect("src");
    time(cuda, |c| add_vectors_n(c, &mut dst, &src, 32))
}

fn row(label: &str, width: usize, bytes: usize, (host, graphed): (f64, f64)) {
    println!(
        "{label:<34} {width:>6} {host:>9.2} {graphed:>9.2} {:>9.1}",
        bytes as f64 / (graphed * 1e-6) / 1e9
    );
}

fn header(shape: &Shape, cuda: &Cuda) {
    let (major, minor) = cuda.compute_cap();
    println!(
        "\n{} (hidden {}, rows up to {}), sm_{major}{minor}, {} SMs",
        shape.name,
        shape.hidden,
        shape.max_rows,
        cuda.sm_count()
    );
    println!(
        "{:<34} {:>6} {:>9} {:>9} {:>9}",
        "kernel", "width", "host us", "graph us", "GB/s"
    );
    row("floor: add 32", 32, 3 * 32 * 4, floor(cuda));
}

/// The widths to time: the real row and the slice one of eight blocks would
/// own, kept a whole number of 32-element quant blocks.
fn widths(hidden: usize) -> [usize; 2] {
    [hidden, (hidden / 8).div_ceil(32) * 32]
}

#[test]
#[ignore = "timing: needs the model corpus and a GPU, prints rather than asserts"]
fn block_residual_kernels_at_inkling_shapes() {
    let _gpu = mantle_testkit::gpu_lock();
    let Some(shape) = shape("Inkling-2-Mini") else {
        return;
    };
    let Some(cuda) = device() else { return };
    header(&shape, &cuda);
    let mut b = Buffers::new(&cuda, shape.hidden, shape.max_rows);
    for width in widths(shape.hidden) {
        for rows in [1, shape.max_rows] {
            // Rows read once each, plus the normed output and its int8 blocks.
            let bytes = (rows * width + 2 * width) * 4 + width + width / 32 * 4;
            let t = time(&cuda, |c| {
                block_residual_rmsnorm_quant(
                    c,
                    (rows > 1).then_some(&b.stack),
                    &b.cur,
                    &b.query,
                    &mut b.out,
                    None,
                    &b.weight,
                    1e-6,
                    shape.eps,
                    rows,
                    width,
                    width,
                    Some(QuantTarget {
                        xq: &mut b.xq,
                        xs: &mut b.xs,
                        cols: width,
                    }),
                )
            });
            row(&format!("residual+norm+quant rows {rows}"), width, bytes, t);
            for queries in [1, 3] {
                let bytes = (rows * width + queries * width * 2) * 4;
                let t = time(&cuda, |c| {
                    block_residual_multi(
                        c,
                        (rows > 1).then_some(&b.stack),
                        &b.cur,
                        &b.query,
                        &mut b.outs,
                        1e-6,
                        rows,
                        queries,
                        1,
                        width,
                        width,
                        width,
                    )
                });
                row(
                    &format!("multi rows {rows} queries {queries}"),
                    width,
                    bytes,
                    t,
                );
            }
        }
    }
}

#[test]
#[ignore = "timing: needs the model corpus and a GPU, prints rather than asserts"]
fn residual_rmsnorm_kernel_at_minicpm5_shapes() {
    let _gpu = mantle_testkit::gpu_lock();
    let Some(shape) = shape("MiniCPM5-15B-A2.5B") else {
        return;
    };
    let Some(cuda) = device() else { return };
    header(&shape, &cuda);
    let mut b = Buffers::new(&cuda, shape.hidden, 1);
    // A zero branch keeps `x` fixed across thousands of launches.
    let branch = cuda.alloc_from(&vec![0.0; shape.hidden]).expect("branch");
    for width in widths(shape.hidden) {
        for quant in [false, true] {
            // Read x, branch and the weight; write x and the normed output.
            let bytes = 5 * width * 4 + if quant { width + width / 32 * 4 } else { 0 };
            let t = time(&cuda, |c| {
                ResidualRmsNorm {
                    x: &mut b.cur,
                    branch: Some(&branch),
                    post_weight: None,
                    scale: 1.0,
                    norm_weight: &b.weight,
                    out: &mut b.out,
                    quant: quant.then_some(QuantTarget {
                        xq: &mut b.xq,
                        xs: &mut b.xs,
                        cols: width,
                    }),
                    eps: shape.eps,
                    n: width,
                    round_x: false,
                    round_norm: false,
                }
                .run(c)
            });
            let label = if quant {
                "residual+norm+quant"
            } else {
                "residual+norm"
            };
            row(label, width, bytes, t);
        }
    }
}
