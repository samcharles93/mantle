//! Where does the packed-4 decode matvec spend its time?
//!
//! Three measurements against a real MCF file, no profiler and no source
//! changes: a size scan (isolates fixed per-call cost from per-byte cost), a
//! cache-resident tensor (pure compute) against the 78 MB LM head (DRAM
//! streaming), and a full sweep of every 4-bit weight in the model, which is
//! exactly the matvec work of one decode step.

use std::time::Instant;

use mantle_gemm::layout::quant_layout;
use mantle_gemm::quant::{Packed4x8Ref, QuantMat, build_packed4x8, matvec_packed4};
use mcf::{DType, File, SectionType, TensorIndex};

fn main() {
    let path = std::env::args().nth(1).expect("usage: <model.mcf>");
    let file = File::map(&path).expect("map");
    let data = file.data().expect("mapped file");
    let index_bytes = file
        .read_section(file.section(SectionType::TENSOR_INDEX).expect("index"))
        .expect("read index");
    let index = TensorIndex::parse(&index_bytes).expect("parse index");

    println!(
        "model={path} rayon_threads={}",
        rayon::current_num_threads()
    );

    // 1. Size scan at fixed cols, all genuinely in the file.
    println!("\n-- size scan (cols=1024) --");
    for name in [
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "lm_head.weight",
    ] {
        if let Some(m) = build(&index, data, name) {
            run(&name, &m, 0);
        }
    }

    // 2. Every 4-bit weight matrix in the model, one pass = one decode step's
    //    matvec work.
    println!("\n-- full sweep of all 4-bit matrices --");
    let mut mats = Vec::new();
    let mut total_weights = 0usize;
    let mut total_bytes = 0usize;
    for i in 0..index.count() {
        let Ok(entry) = index.entry(i) else { continue };
        if entry.dtype != DType::K4 {
            continue;
        }
        let shape = index.shape(i).expect("shape");
        if shape.len() != 2 || shape[0] < 8 || !shape[1].is_multiple_of(32) {
            continue;
        }
        let name = index.name(i).expect("name").to_string();
        if name.contains("embed_tokens") {
            continue;
        }
        if let Some(m) = build(&index, data, &name) {
            total_weights += m.rows * m.cols;
            total_bytes += m.bytes;
            mats.push(m);
        }
    }
    println!(
        "matrices={} weights={:.0}M streamed={:.1}MB",
        mats.len(),
        total_weights as f64 / 1e6,
        total_bytes as f64 / 1e6
    );
    let iters = 16;
    let mut best = f64::INFINITY;
    let mut dst_max = 0usize;
    for m in &mats {
        dst_max = dst_max.max(m.rows);
    }
    let mut dst = vec![0.0f32; dst_max];
    let mut x = vec![0.0f32; 4096];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i * 37 % 19) as f32 - 9.0) * 0.01;
    }
    for m in &mats {
        matvec_packed4(&mut dst[..m.rows], &m.mat, &x[..m.cols]).expect("warmup");
    }
    let mut total = 0.0;
    for _ in 0..iters {
        let t = Instant::now();
        for m in &mats {
            matvec_packed4(&mut dst[..m.rows], &m.mat, &x[..m.cols]).expect("matvec");
        }
        let secs = t.elapsed().as_secs_f64();
        best = best.min(secs);
        total += secs;
    }
    let mean = total / iters as f64;
    println!(
        "sweep best={:.3}ms mean={:.3}ms  {:.2}ns/w  {:.1}GB/s streamed  => {:.1} tok/s ceiling",
        best * 1e3,
        mean * 1e3,
        best * 1e9 / total_weights as f64,
        total_bytes as f64 / best / 1e9,
        1.0 / best
    );
}

struct Mat_ {
    rows: usize,
    cols: usize,
    bytes: usize,
    mat: QuantMat<'static>,
    packed: &'static [u8],
}

fn build<'a>(index: &TensorIndex<'_>, data: &'a [u8], name: &str) -> Option<Mat_> {
    let i = index.find(name)?;
    let entry = index.entry(i).ok()?;
    let shape = index.shape(i).ok()?;
    if shape.len() != 2 {
        return None;
    }
    let (rows, cols) = (shape[0] as usize, shape[1] as usize);
    let raw = &data[entry.data_off as usize..(entry.data_off + entry.data_size) as usize];
    let base = QuantMat {
        rows,
        cols,
        dtype: entry.dtype,
        raw,
        cache: None,
        packed4x8: None,
    };
    let layout = quant_layout(rows, cols, entry.dtype, raw.len()).ok()?;
    let packed = build_packed4x8(&base).ok()?;
    let scales = layout.scale_count * 2 + layout.sub_scale_count;
    let bytes = packed.data.len() + scales;
    // SAFETY: the repacked buffer is leaked so the borrowed view can outlive
    // this frame; the process is short-lived and reads it once.
    let leaked: &'static [u8] = Box::leak(packed.data.into_boxed_slice());
    let mat = QuantMat {
        packed4x8: Some(Packed4x8Ref {
            data: leaked,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
        ..base
    };
    // SAFETY: `raw`, `leaked` and the name reference the mapped file or leaked
    // buffers that live for the whole process.
    let mat: QuantMat<'static> = unsafe { std::mem::transmute(mat) };
    Some(Mat_ {
        rows,
        cols,
        bytes,
        mat,
        packed: leaked,
    })
}

fn run(label: &str, m: &Mat_, _unused: usize) {
    let mut x = vec![0.0f32; m.cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i * 37 % 19) as f32 - 9.0) * 0.01;
    }
    let mut dst = vec![0.0f32; m.rows];
    matvec_packed4(&mut dst, &m.mat, &x).expect("warmup");
    let iters = 256;
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        matvec_packed4(&mut dst, &m.mat, &x).expect("matvec");
        best = best.min(t.elapsed().as_secs_f64());
    }
    let weights = (m.rows * m.cols) as f64;
    println!(
        "{:48} {:>6}x{:<6} {:>6.1}MB best={:>9.3}ms {:>6.2}ns/w {:>6.1}GB/s",
        label,
        m.rows,
        m.cols,
        m.bytes as f64 / 1e6,
        best * 1e3,
        best * 1e9 / weights,
        m.bytes as f64 / best / 1e9
    );
    let _ = m.packed;
}
