//! Bit-for-bit parity against the Go reference outputs.
//!
//! Fixtures are produced by `tools/gemm-fixtures` in the frozen Go tree:
//!
//! ```sh
//! From the repository root:
//! rust/oracle/run.sh gemm
//! cd rust && cargo test --release -p mantle-kernels --test gemm_parity
//! ```

use mantle_kernels::gemm::bf16::{self, Bf16Mat};
use mantle_kernels::gemm::gemm::{GemmConfig, MatMut, MatRef, WeightRef, gemm_par, gemm_par_wt};
use mantle_kernels::gemm::quant::{
    self, BuiltPacked4x8, BuiltQuantCache, Packed4x8Ref, QuantCacheRef, QuantMat, build_packed4x8,
    build_quant_cache, can_batch_quant,
};
use mcf::DType;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Meta {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    kind: String,
    #[serde(default)]
    rows: usize,
    #[serde(default)]
    cols: usize,
    #[serde(default)]
    stride: usize,
    #[serde(default)]
    n: usize,
    #[serde(default)]
    dtype: u16,
    #[serde(default)]
    encoding: String,
    #[serde(default)]
    variant: String,
    #[serde(default)]
    raw: String,
    #[serde(default)]
    quant_q: String,
    #[serde(default)]
    quant_scales: String,
    #[serde(default)]
    packed4x8: String,
    #[serde(default)]
    weights: String,
    #[serde(default)]
    x: String,
    #[serde(default)]
    m: usize,
    #[serde(default)]
    k: usize,
    #[serde(default)]
    ncols: usize,
    #[serde(default)]
    alpha: f32,
    #[serde(default)]
    beta: f32,
    #[serde(default)]
    tile_m: usize,
    #[serde(default)]
    tile_n: usize,
    #[serde(default)]
    tile_k: usize,
    #[serde(default)]
    weight_kind: String,
    #[serde(default)]
    a: String,
    #[serde(default)]
    w: String,
    #[serde(default)]
    c_in: String,
    out: String,
    #[serde(default)]
    out_parallel: String,
    #[serde(default)]
    b: String,
}

fn fixture_dir() -> PathBuf {
    // `mantle-gemm` was folded into `mantle-kernels`; its fixtures live under
    // their own name so this gate cannot silently read another suite's meta.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("gemm")
}

fn read_bytes(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
    let bytes = read_bytes(dir, name);
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks
        .iter()
        .map(|c| f32::from_bits(u32::from_le_bytes(*c)))
        .collect()
}

fn read_i8(dir: &Path, name: &str) -> Vec<i8> {
    read_bytes(dir, name).into_iter().map(|b| b as i8).collect()
}

fn assert_bits(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{ctx}: element {i}: got {} ({:#010x}), want {} ({:#010x})",
            g,
            g.to_bits(),
            w,
            w.to_bits()
        );
    }
}

fn cfg_of(case: &Case) -> GemmConfig {
    GemmConfig {
        tile_m: case.tile_m,
        tile_n: case.tile_n,
        tile_k: case.tile_k,
        use_simd: true,
        use_packed_b: true,
        b_transposed: false,
    }
}

#[test]
fn every_fixture_matches_bit_for_bit() {
    let dir = fixture_dir();
    let meta_path = dir.join("meta.json");
    let Ok(bytes) = std::fs::read(&meta_path) else {
        eprintln!(
            "skip: {} absent; run: cd /work/apps/mantle-go && GOEXPERIMENT=simd \
             go run ./tools/gemm-fixtures -out {}",
            meta_path.display(),
            dir.display()
        );
        return;
    };
    let meta: Meta = serde_json::from_slice(&bytes).expect("parse meta.json");

    let mut bf16_cases = 0;
    let mut quant_cases = 0;
    let mut decode_cases = 0;
    let mut gemm_cases = 0;
    let mut gemm_wt_cases = 0;

    for case in &meta.cases {
        match case.kind.as_str() {
            "matmat_bf16" => {
                bf16_cases += 1;
                let raw = read_bytes(&dir, &case.weights);
                let x = read_f32(&dir, &case.x);
                let want = read_f32(&dir, &case.out);
                let w = Bf16Mat {
                    rows: case.rows,
                    cols: case.cols,
                    stride: case.stride,
                    raw: &raw,
                };
                let xr = &x[..case.n * case.cols];

                let mut serial = vec![0.0f32; case.n * case.rows];
                bf16::matmat_bf16_serial(&mut serial, &w, xr, case.n);
                assert_bits(&serial, &want, &format!("{} serial", case.name));

                let mut parallel = vec![0.0f32; case.n * case.rows];
                bf16::matmat_bf16(&mut parallel, &w, xr, case.n);
                assert_bits(&parallel, &want, &format!("{} parallel", case.name));
            }
            "matmat_quant" => {
                quant_cases += 1;
                let raw = read_bytes(&dir, &case.raw);
                let x = read_f32(&dir, &case.x);
                let want = read_f32(&dir, &case.out);
                let xr = &x[..case.n * case.cols];
                let dtype = DType(case.dtype);
                let mut w = QuantMat {
                    rows: case.rows,
                    cols: case.cols,
                    dtype,
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                // The cache lives in these outer bindings so `w` can borrow it.
                let dumped_q: Vec<i8>;
                let dumped_s: Vec<f32>;
                let mut rebuilt: Option<BuiltQuantCache> = None;
                if case.variant == "cached" {
                    if !case.quant_q.is_empty() {
                        dumped_q = read_i8(&dir, &case.quant_q);
                        dumped_s = read_f32(&dir, &case.quant_scales);
                        // The Rust rebuild must reproduce Go's bytes too.
                        let built = build_quant_cache(&w)
                            .unwrap_or_else(|e| panic!("{} build cache: {e}", case.name));
                        assert_eq!(built.q, dumped_q, "{} rebuilt cache q", case.name);
                        assert_eq!(
                            built.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            dumped_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{} rebuilt cache scales",
                            case.name
                        );
                        w.cache = Some(QuantCacheRef {
                            q: &dumped_q,
                            scales: &dumped_s,
                            blocks_per_row: case.cols / 32,
                        });
                    } else {
                        rebuilt = Some(
                            build_quant_cache(&w)
                                .unwrap_or_else(|e| panic!("{} build cache: {e}", case.name)),
                        );
                    }
                }
                if let Some(cache) = &rebuilt {
                    w.cache = Some(QuantCacheRef {
                        q: &cache.q,
                        scales: &cache.scales,
                        blocks_per_row: cache.blocks_per_row,
                    });
                }

                // The repacked variant runs Go's `BuildPacked4x8` layout. Build
                // it here and, where Go dumped the bytes, require an exact
                // match before the micro-kernels consume it.
                let built_packed: Option<BuiltPacked4x8> = if case.variant == "repacked" {
                    let packed = build_packed4x8(&w)
                        .unwrap_or_else(|e| panic!("{} build repack: {e}", case.name));
                    if !case.packed4x8.is_empty() {
                        let dumped = read_bytes(&dir, &case.packed4x8);
                        assert_eq!(packed.data, dumped, "{} repack bytes", case.name);
                    }
                    Some(packed)
                } else {
                    None
                };
                if let Some(packed) = &built_packed {
                    w.packed4x8 = Some(Packed4x8Ref {
                        data: &packed.data,
                        groups: packed.groups,
                        blocks_per_row: packed.blocks_per_row,
                    });
                }

                assert!(
                    can_batch_quant(&w),
                    "{} ({}): can_batch_quant",
                    case.name,
                    case.encoding
                );
                let mut serial = vec![0.0f32; case.n * case.rows];
                quant::matmat_quant_serial(&mut serial, &w, xr, case.n);
                assert_bits(&serial, &want, &format!("{} serial", case.name));

                let mut parallel = vec![0.0f32; case.n * case.rows];
                quant::matmat_quant(&mut parallel, &w, xr, case.n);
                assert_bits(&parallel, &want, &format!("{} parallel", case.name));
            }
            "matvec_packed4" => {
                decode_cases += 1;
                let raw = read_bytes(&dir, &case.raw);
                let x = read_f32(&dir, &case.x);
                let want = read_f32(&dir, &case.out);
                let mut w = QuantMat {
                    rows: case.rows,
                    cols: case.cols,
                    dtype: DType(case.dtype),
                    raw: &raw,
                    cache: None,
                    packed4x8: None,
                };
                let mut got = vec![f32::NAN; case.rows];
                quant::matvec_packed4_serial(&mut got, &w, &x).expect("packed decode");
                assert_bits(&got, &want, &case.name);
                got.fill(f32::NAN);
                quant::matvec_packed4(&mut got, &w, &x).expect("parallel packed decode");
                assert_bits(&got, &want, &case.name);
                if let Ok(packed) = build_packed4x8(&w) {
                    w.packed4x8 = Some(Packed4x8Ref {
                        data: &packed.data,
                        groups: packed.groups,
                        blocks_per_row: packed.blocks_per_row,
                    });
                    got.fill(f32::NAN);
                    quant::matvec_packed4(&mut got, &w, &x).expect("repacked decode");
                    assert_bits(&got, &want, &case.name);
                }
            }
            "gemm" => {
                gemm_cases += 1;
                let a = read_f32(&dir, &case.a);
                let b = read_f32(&dir, &case.b);
                let c_in = read_f32(&dir, &case.c_in);
                let want_serial = read_f32(&dir, &case.out);
                let want_parallel = read_f32(&dir, &case.out_parallel);
                let cfg = cfg_of(case);
                let av = MatRef {
                    rows: case.m,
                    cols: case.k,
                    stride: case.k,
                    data: &a,
                };
                let bv = MatRef {
                    rows: case.k,
                    cols: case.ncols,
                    stride: case.ncols,
                    data: &b,
                };

                let mut serial = c_in.clone();
                let mut cm = MatMut {
                    rows: case.m,
                    cols: case.ncols,
                    stride: case.ncols,
                    data: &mut serial,
                };
                gemm_par(cfg, &mut cm, &av, &bv, case.alpha, case.beta, 1);
                assert_bits(&serial, &want_serial, &format!("{} serial", case.name));

                let mut parallel = c_in.clone();
                let mut cm = MatMut {
                    rows: case.m,
                    cols: case.ncols,
                    stride: case.ncols,
                    data: &mut parallel,
                };
                let workers = case.m.min(4) as isize;
                gemm_par(cfg, &mut cm, &av, &bv, case.alpha, case.beta, workers);
                assert_bits(
                    &parallel,
                    &want_parallel,
                    &format!("{} parallel", case.name),
                );
            }
            "gemm_wt" => {
                gemm_wt_cases += 1;
                let a = read_f32(&dir, &case.a);
                let c_in = read_f32(&dir, &case.c_in);
                let want = read_f32(&dir, &case.out);
                let cfg = cfg_of(case);
                let av = MatRef {
                    rows: case.m,
                    cols: case.k,
                    stride: case.k,
                    data: &a,
                };
                let wraw;
                let wvec;
                let wref = match case.weight_kind.as_str() {
                    "f32" => {
                        wvec = read_f32(&dir, &case.w);
                        WeightRef::F32(MatRef {
                            rows: case.ncols,
                            cols: case.k,
                            stride: case.k,
                            data: &wvec,
                        })
                    }
                    "bf16" => {
                        wraw = read_bytes(&dir, &case.w);
                        WeightRef::Raw {
                            rows: case.ncols,
                            cols: case.k,
                            stride: case.k,
                            dtype: DType::BF16,
                            raw: &wraw,
                        }
                    }
                    "f16" => {
                        wraw = read_bytes(&dir, &case.w);
                        WeightRef::Raw {
                            rows: case.ncols,
                            cols: case.k,
                            stride: case.k,
                            dtype: DType::F16,
                            raw: &wraw,
                        }
                    }
                    other => panic!("{}: unknown weight kind {other}", case.name),
                };
                let mut got = c_in.clone();
                let mut cm = MatMut {
                    rows: case.m,
                    cols: case.ncols,
                    stride: case.ncols,
                    data: &mut got,
                };
                gemm_par_wt(cfg, &mut cm, &av, &wref, case.alpha, case.beta, 4);
                assert_bits(&got, &want, &format!("{} wt", case.name));
            }
            other => panic!("{}: unknown kind {other}", case.name),
        }
    }

    assert!(bf16_cases > 0, "no BF16 fixtures");
    assert!(quant_cases > 0, "no quant fixtures");
    assert!(decode_cases >= 9, "regenerate the packed-4 decode fixtures");
    assert!(gemm_cases > 0, "no GEMM fixtures");
    assert!(gemm_wt_cases > 0, "no GEMM-WT fixtures");
    eprintln!(
        "parity: {bf16_cases} bf16, {quant_cases} quant, {decode_cases} packed4 decode, {gemm_cases} gemm, {gemm_wt_cases} gemm_wt cases"
    );
}
