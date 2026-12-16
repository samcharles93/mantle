//! The single-row fused residual + RMSNorm + int8 quantise decode kernels
//! against the CPU ops, across the block sizes the launchers pick.
//!
//! Both kernels hold the row in registers, `K` elements per thread, and run one
//! warp-wide quant block per element a thread holds. The widths here cover a
//! block smaller than its 256-thread floor, each doubling up to 1024 threads,
//! and `K` from 1 to 8, with widths that end mid-stride.
//!
//! Without a CUDA device each test prints why it skipped.

use mantle_cuda::{Cuda, QuantTarget, ResidualRmsNorm, block_residual_rmsnorm_quant};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_ops::{block_attention_residual_multi, rms_norm};

fn det_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i + 1) * (seed * 31 + 17)) % 97;
            (x as f32 - 48.0) * 0.03
        })
        .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "values") / scale
}

fn device() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping residual norm test: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

/// The int8 blocks of `x` as the CPU quantiser writes them.
fn cpu_quant(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let blocks = x.len().div_ceil(32);
    let mut q = vec![0i8; blocks * 32];
    let mut s = vec![0.0f32; blocks];
    quantize_activation_blocks(
        x,
        blocks,
        &mut s,
        QuantOutputs {
            q8: Some(&mut q),
            ..Default::default()
        },
    );
    q.truncate(x.len());
    (q, s)
}

/// The quantised outputs agree when every scale matches to `1e-5` relative
/// and no value is more than one step off (a value at a rounding tie can land
/// either side when the normed input differs in its last bit).
fn assert_quant(got_q: &[i8], got_s: &[f32], want_q: &[i8], want_s: &[f32], what: &str) {
    let scale_rel = relative(got_s, want_s);
    let steps = got_q
        .iter()
        .zip(want_q)
        .map(|(a, b)| (i16::from(*a) - i16::from(*b)).abs())
        .max()
        .unwrap_or(0);
    assert!(scale_rel < 1e-5, "{what}: scale rel {scale_rel:.3e}");
    assert!(steps <= 1, "{what}: int8 off by {steps}");
}

/// Widths for one row: under the 256-thread floor, at each doubling, the
/// 1024-thread cap with up to eight elements per thread, and the model widths
/// in between (MiniCPM5's 2048, Inkling's 2304). All are whole quant blocks.
const WIDTHS: [usize; 8] = [96, 512, 1024, 2048, 2304, 4096, 5120, 8192];

#[test]
fn residual_rmsnorm_quant_row_matches_cpu() {
    let Some(cuda) = device() else { return };
    let _gpu = mantle_testkit::gpu_lock();
    let eps = 1e-6;
    let mut worst = 0.0f32;
    let mut wrong_best = f32::MAX;
    for n in WIDTHS {
        for post in [false, true] {
            let x0 = det_vec(n, 3);
            let branch = det_vec(n, 5);
            let post_w = det_vec(n, 7);
            let norm_w = det_vec(n, 11);

            let mut b = branch.clone();
            if post {
                let mut normed = vec![0.0f32; n];
                rms_norm(&mut normed, &branch, &post_w, eps);
                b = normed;
            }
            let x1: Vec<f32> = x0.iter().zip(&b).map(|(x, b)| x + b).collect();
            let mut want = vec![0.0f32; n];
            rms_norm(&mut want, &x1, &norm_w, eps);
            let (want_q, want_s) = cpu_quant(&want);

            let mut d_x = cuda.alloc_from(&x0).expect("x");
            let d_branch = cuda.alloc_from(&branch).expect("branch");
            let d_post = cuda.alloc_from(&post_w).expect("post");
            let d_norm = cuda.alloc_from(&norm_w).expect("norm");
            let mut d_out = cuda.alloc_f32(n).expect("out");
            let mut d_xq = cuda.alloc_i8(n).expect("xq");
            let mut d_xs = cuda.alloc_f32(n / 32).expect("xs");
            ResidualRmsNorm {
                x: &mut d_x,
                branch: Some(&d_branch),
                post_weight: post.then_some(&d_post),
                scale: 1.0,
                norm_weight: &d_norm,
                out: &mut d_out,
                quant: Some(QuantTarget {
                    xq: &mut d_xq,
                    xs: &mut d_xs,
                    cols: n,
                }),
                eps,
                n,
                round_x: false,
                round_norm: false,
            }
            .run(&cuda)
            .expect("residual rmsnorm");

            let mut got_x = vec![0.0f32; n];
            let mut got = vec![0.0f32; n];
            let mut got_s = vec![0.0f32; n / 32];
            d_x.download(&cuda, &mut got_x).expect("download x");
            d_out.download(&cuda, &mut got).expect("download out");
            d_xs.download(&cuda, &mut got_s).expect("download xs");
            let mut got_q = vec![0i8; n];
            d_xq.download_i8(&cuda, &mut got_q).expect("download xq");

            worst = worst.max(relative(&got_x, &x1)).max(relative(&got, &want));
            wrong_best = wrong_best.min(relative(&got, &x1));
            assert_quant(
                &got_q,
                &got_s,
                &want_q,
                &want_s,
                &format!("n {n} post {post}"),
            );
        }
    }
    eprintln!("residual rmsnorm: worst rel {worst:.3e}, un-normed output {wrong_best:.3e}");
    assert!(worst < 1e-5, "worst rel {worst:.3e}");
    assert!(wrong_best > 100.0 * worst);
}

#[test]
fn block_residual_rmsnorm_quant_row_matches_cpu() {
    let Some(cuda) = device() else { return };
    let _gpu = mantle_testkit::gpu_lock();
    let (res_eps, norm_eps) = (1e-6, 1e-5);
    let mut worst = 0.0f32;
    let mut wrong_best = f32::MAX;
    for n in WIDTHS {
        for rows in [1usize, 3, 8] {
            let flat = det_vec(rows * n, rows + 2);
            let query = det_vec(n, 13);
            let norm_w = det_vec(n, 17);
            let mut normed_rows = vec![0.0f32; rows * n];
            let mut mixed = vec![0.0f32; n];
            block_attention_residual_multi(
                &flat,
                rows,
                &[&query],
                res_eps,
                &mut normed_rows,
                &mut [&mut mixed],
            )
            .expect("cpu block residual");
            let mut want = vec![0.0f32; n];
            rms_norm(&mut want, &mixed, &norm_w, norm_eps);
            let (want_q, want_s) = cpu_quant(&want);

            let d_stack = cuda
                .alloc_from(&flat[..(rows.max(2) - 1) * n])
                .expect("stack");
            let d_cur = cuda.alloc_from(&flat[(rows - 1) * n..]).expect("cur");
            let d_query = cuda.alloc_from(&query).expect("query");
            let d_norm = cuda.alloc_from(&norm_w).expect("norm");
            let mut d_out = cuda.alloc_f32(n).expect("out");
            let mut d_raw = cuda.alloc_f32(n).expect("raw");
            let mut d_xq = cuda.alloc_i8(n).expect("xq");
            let mut d_xs = cuda.alloc_f32(n / 32).expect("xs");
            block_residual_rmsnorm_quant(
                &cuda,
                (rows > 1).then_some(&d_stack),
                &d_cur,
                &d_query,
                &mut d_out,
                Some(&mut d_raw),
                &d_norm,
                res_eps,
                norm_eps,
                rows,
                n,
                n,
                Some(QuantTarget {
                    xq: &mut d_xq,
                    xs: &mut d_xs,
                    cols: n,
                }),
            )
            .expect("block residual rmsnorm");

            let mut got = vec![0.0f32; n];
            let mut got_raw = vec![0.0f32; n];
            let mut got_s = vec![0.0f32; n / 32];
            let mut got_q = vec![0i8; n];
            d_out.download(&cuda, &mut got).expect("download out");
            d_raw.download(&cuda, &mut got_raw).expect("download raw");
            d_xs.download(&cuda, &mut got_s).expect("download xs");
            d_xq.download_i8(&cuda, &mut got_q).expect("download xq");

            worst = worst
                .max(relative(&got_raw, &mixed))
                .max(relative(&got, &want));
            wrong_best = wrong_best.min(relative(&got, &mixed));
            assert_quant(
                &got_q,
                &got_s,
                &want_q,
                &want_s,
                &format!("n {n} rows {rows}"),
            );
        }
    }
    eprintln!("block residual rmsnorm: worst rel {worst:.3e}, un-normed output {wrong_best:.3e}");
    assert!(worst < 3e-5, "worst rel {worst:.3e}");
    assert!(wrong_best > 100.0 * worst);
}
