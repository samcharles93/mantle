//! Bit-for-bit parity against fixtures produced by the Go native layer.
//!
//! Regenerate with:
//!
//! ```sh
//! cd /work/apps/mantle-go
//! ./scripts/build_cuda.sh
//! GOEXPERIMENT=simd CGO_LDFLAGS="-L$CUDA_HOME/lib64" \
//!     go run -tags cuda ./tools/cuda-fixtures \
//!     -out /work/apps/mantle/rust/cuda/fixtures
//! ```
//!
//! Without fixtures or a CUDA device the tests print why they skipped.

use mantle_testkit::{read_bytes, read_f32, read_i8, read_i32, read_meta, read_u16};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mantle_cuda::{
    Cuda, DType, DeviceBuffer, add_vectors, dequantize_k4_to_f16, dequantize_q4_to_f16,
    fused_rmsnorm_matvec_bf16, fused_rmsnorm_matvec_f32, quant_batch_mma_supported,
    quant_matvec_cached_batch, quant_matvec_cached_batch_dp4a, quant_matvec_cached_batch_mma,
    quant_matvec_cached_batch_mma_hilo, quant_matvec_int8_blocks, quant_matvec_int8_blocks_legacy,
    quant_matvec_k4, quant_matvec_k4_batch, quant_matvec_k4_batch_dp4a, quant_matvec_k4_batch_mma,
    quant_matvec_k4_batch_mma_hilo, quant_matvec_q4, quant_matvec_q4_batch,
    quant_matvec_q4_batch_dp4a, quant_matvec_q4_batch_mma, quant_matvec_q4_batch_mma_hilo, rmsnorm,
    round_bf16,
};

fn fixtures_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping CUDA parity: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

struct Case {
    name: String,
    dir: PathBuf,
    meta: HashMap<String, String>,
}

impl Case {
    fn get(&self, key: &str) -> &str {
        self.meta
            .get(key)
            .unwrap_or_else(|| panic!("{} has no {key}", self.dir.display()))
    }

    fn usize(&self, key: &str) -> usize {
        self.get(key)
            .parse()
            .unwrap_or_else(|error| panic!("{}/{key}: {error}", self.dir.display()))
    }

    fn i32(&self, key: &str) -> i32 {
        self.usize(key) as i32
    }

    fn f32(&self, key: &str) -> f32 {
        self.get(key)
            .parse()
            .unwrap_or_else(|error| panic!("{}/{key}: {error}", self.dir.display()))
    }

    fn bool(&self, key: &str) -> bool {
        self.get(key) == "true" || self.get(key) == "1"
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

fn cases_or_skip(op: &str) -> Option<Vec<Case>> {
    let root = fixtures_root();
    if !root.is_dir() {
        mantle_testkit::skip!("skipping {op}: no fixtures at {}", root.display());
        return None;
    }
    let op_dir = root.join(op);
    let Ok(entries) = fs::read_dir(&op_dir) else {
        mantle_testkit::skip!("skipping {op}: no case directory at {}", op_dir.display());
        return None;
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    let mut cases = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let meta = read_meta(&dir.join("meta.txt"));
        cases.push(Case {
            name: dir
                .file_name()
                .expect("case directory has a name")
                .to_string_lossy()
                .into_owned(),
            dir,
            meta,
        });
    }
    if cases.is_empty() {
        mantle_testkit::skip!("skipping {op}: no cases");
        return None;
    }
    Some(cases)
}

fn assert_bit_equal_bits(case: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "case {case}: length mismatch");
    let mut mismatches = 0usize;
    let mut details = String::new();
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        if got != want {
            mismatches += 1;
            if mismatches <= 8 {
                details.push_str(&format!("\n  [{index}] got {got:#010x} want {want:#010x}"));
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "case {case}: {mismatches}/{} elements differ{details}",
        want.len()
    );
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn u16_bits(values: &[u16]) -> Vec<u32> {
    values.iter().map(|value| u32::from(*value)).collect()
}

fn i8_bits(values: &[i8]) -> Vec<u32> {
    values.iter().map(|value| *value as u8 as u32).collect()
}

fn alloc_and_upload(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    match cuda.alloc_from(values) {
        Ok(buffer) => buffer,
        Err(error) => panic!("upload failed: {error}"),
    }
}

fn alloc_typed(cuda: &Cuda, dtype: DType, len: usize) -> DeviceBuffer {
    match cuda.alloc_typed(dtype, len) {
        Ok(buffer) => buffer,
        Err(error) => panic!("alloc failed: {error}"),
    }
}

fn upload_u16(cuda: &Cuda, values: &[u16], dtype: DType) -> DeviceBuffer {
    let buffer = alloc_typed(cuda, dtype, values.len());
    buffer.upload_u16(cuda, values).expect("upload u16");
    buffer
}

fn upload_i8(cuda: &Cuda, values: &[i8]) -> DeviceBuffer {
    let buffer = alloc_typed(cuda, DType::I8, values.len());
    buffer.upload_i8(cuda, values).expect("upload i8");
    buffer
}

fn upload_u8(cuda: &Cuda, values: &[u8]) -> DeviceBuffer {
    let buffer = alloc_typed(cuda, DType::U8, values.len());
    buffer.upload_u8(cuda, values).expect("upload u8");
    buffer
}

fn download_f32(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0.0f32; len];
    buffer.download(cuda, &mut out).expect("download f32");
    out
}

fn download_u16(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<u16> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0u16; len];
    buffer.download_u16(cuda, &mut out).expect("download u16");
    out
}

fn download_i8(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<i8> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0i8; len];
    buffer.download_i8(cuda, &mut out).expect("download i8");
    out
}

fn download_i32(cuda: &Cuda, buffer: &DeviceBuffer, len: usize) -> Vec<i32> {
    cuda.synchronize().expect("sync");
    let mut out = vec![0i32; len];
    buffer.download_i32(cuda, &mut out).expect("download i32");
    out
}

// ---------------------------------------------------------------------------
// Phase 1
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("rmsnorm") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let n = case.usize("n");
        let x = read_f32(&case.path("x.bin"));
        let weight = read_f32(&case.path("weight.bin"));
        let want = read_f32(&case.path("out.bin"));
        assert_eq!(x.len(), n, "{}: x length", case.name);
        assert_eq!(weight.len(), n, "{}: weight length", case.name);
        assert_eq!(want.len(), n, "{}: out length", case.name);

        let x_device = alloc_and_upload(&cuda, &x);
        let weight_device = alloc_and_upload(&cuda, &weight);
        let mut out_device = alloc_typed(&cuda, DType::F32, n);
        rmsnorm(
            &cuda,
            &mut out_device,
            &x_device,
            &weight_device,
            case.f32("eps"),
        )
        .expect("rmsnorm launch");
        let got = download_f32(&cuda, &out_device, n);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("rmsnorm: {checked} cases bit-exact");
}

#[test]
fn add_vectors_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("add_vectors") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let n = case.usize("n");
        let dst = read_f32(&case.path("dst.bin"));
        let src = read_f32(&case.path("src.bin"));
        let want = read_f32(&case.path("out.bin"));
        let mut dst_device = alloc_and_upload(&cuda, &dst);
        let src_device = alloc_and_upload(&cuda, &src);
        add_vectors(&cuda, &mut dst_device, &src_device).expect("add_vectors launch");
        let got = download_f32(&cuda, &dst_device, n);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("add_vectors: {checked} cases bit-exact");
}

#[test]
fn round_bf16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("round_bf16") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let n = case.usize("n");
        let data = read_f32(&case.path("data.bin"));
        let want = read_f32(&case.path("out.bin"));
        let mut data_device = alloc_and_upload(&cuda, &data);
        round_bf16(&cuda, &mut data_device).expect("round_bf16 launch");
        let got = download_f32(&cuda, &data_device, n);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("round_bf16: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + matvec
// ---------------------------------------------------------------------------

#[test]
fn fused_rmsnorm_matvec_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("fused_rmsnorm_matvec") else {
        return;
    };
    let mut checked = 0usize;
    let mut cpu_checked = 0usize;
    let mut worst_cpu = 0.0f32;
    for case in cases {
        let rows = case.usize("rows");
        let cols = case.usize("cols");
        let eps = case.f32("eps");
        let x = read_f32(&case.path("x.bin"));
        let norm_weight = read_f32(&case.path("norm_weight.bin"));
        let x_device = alloc_and_upload(&cuda, &x);
        let norm_device = alloc_and_upload(&cuda, &norm_weight);
        let mut out_device = alloc_typed(&cuda, DType::F32, rows);
        let w_host = match case.get("weight") {
            "bf16" => {
                let w = read_u16(&case.path("w.bin"));
                let w_device = upload_u16(&cuda, &w, DType::BF16);
                fused_rmsnorm_matvec_bf16(
                    &cuda,
                    &mut out_device,
                    &w_device,
                    &x_device,
                    &norm_device,
                    eps,
                    rows,
                    cols,
                )
                .expect("fused bf16 launch");
                // bf16 to f32 is an exact left shift of the raw bits.
                w.iter()
                    .map(|bits| f32::from_bits(u32::from(*bits) << 16))
                    .collect::<Vec<f32>>()
            }
            "f32" => {
                let w = read_f32(&case.path("w.bin"));
                let w_device = alloc_and_upload(&cuda, &w);
                fused_rmsnorm_matvec_f32(
                    &cuda,
                    &mut out_device,
                    &w_device,
                    &x_device,
                    &norm_device,
                    eps,
                    rows,
                    cols,
                )
                .expect("fused f32 launch");
                w
            }
            other => panic!("{}: unknown weight kind {other}", case.name),
        };
        let got = download_f32(&cuda, &out_device, rows);
        if is_cpu_reference(&case) {
            let want = fused_rmsnorm_matvec_cpu(&x, &norm_weight, &w_host, eps, rows, cols);
            let max_diff = compare_f32_tolerance(&case.name, &got, &want);
            println!("{}: max |gpu - cpu| = {max_diff:e}", case.name);
            worst_cpu = worst_cpu.max(max_diff);
            cpu_checked += 1;
        } else {
            let want = read_f32(&case.path("out.bin"));
            assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
            checked += 1;
        }
    }
    println!(
        "fused_rmsnorm_matvec: {checked} Go fixtures bit-exact, \
         {cpu_checked} CPU-reference cases within tolerance \
         (worst |gpu - cpu| = {worst_cpu:e})"
    );
}

// ---------------------------------------------------------------------------
// Single-vector quantized matvec and dequantization
// ---------------------------------------------------------------------------

#[test]
fn quant_matvec_q8_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("quant_matvec_q8") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let bpr = case.usize("bpr");
        let cols = case.usize("cols");
        let q = read_i8(&case.path("q.bin"));
        let scales = read_f32(&case.path("scales.bin"));
        let x = read_f32(&case.path("x.bin"));
        let want = read_f32(&case.path("out.bin"));
        let q_device = upload_i8(&cuda, &q);
        let scales_device = alloc_and_upload(&cuda, &scales);
        let x_device = alloc_and_upload(&cuda, &x);
        let mut y_device = alloc_typed(&cuda, DType::F32, rows);
        if case.bool("legacy") {
            quant_matvec_int8_blocks_legacy(
                &cuda,
                &q_device,
                &scales_device,
                &x_device,
                &mut y_device,
                rows,
                bpr,
                cols,
            )
            .expect("legacy launch");
        } else {
            quant_matvec_int8_blocks(
                &cuda,
                &q_device,
                &scales_device,
                &x_device,
                &mut y_device,
                rows,
                bpr,
                cols,
            )
            .expect("q8 launch");
        }
        let got = download_f32(&cuda, &y_device, rows);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("quant_matvec_q8: {checked} cases bit-exact");
}

#[test]
fn quant_matvec_q4_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("quant_matvec_q4") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let bpr = case.usize("bpr");
        let cols = case.usize("cols");
        let q = read_bytes(&case.path("q.bin"));
        let scales = read_u16(&case.path("scales.bin"));
        let x = read_f32(&case.path("x.bin"));
        let want = read_f32(&case.path("out.bin"));
        let q_device = upload_u8(&cuda, &q);
        let scales_device = upload_u16(&cuda, &scales, DType::F16);
        let x_device = alloc_and_upload(&cuda, &x);
        let mut y_device = alloc_typed(&cuda, DType::F32, rows);
        quant_matvec_q4(
            &cuda,
            &q_device,
            &scales_device,
            &x_device,
            &mut y_device,
            rows,
            bpr,
            cols,
        )
        .expect("q4 launch");
        let got = download_f32(&cuda, &y_device, rows);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("quant_matvec_q4: {checked} cases bit-exact");
}

#[test]
fn quant_matvec_k4_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("quant_matvec_k4") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let bpr = case.usize("bpr");
        let cols = case.usize("cols");
        let q = read_bytes(&case.path("q.bin"));
        let super_scales = read_u16(&case.path("super.bin"));
        let sub_scales = read_bytes(&case.path("sub.bin"));
        let x = read_f32(&case.path("x.bin"));
        let want = read_f32(&case.path("out.bin"));
        let q_device = upload_u8(&cuda, &q);
        let super_device = upload_u16(&cuda, &super_scales, DType::F16);
        let sub_device = upload_u8(&cuda, &sub_scales);
        let x_device = alloc_and_upload(&cuda, &x);
        let mut y_device = alloc_typed(&cuda, DType::F32, rows);
        quant_matvec_k4(
            &cuda,
            &q_device,
            &super_device,
            &sub_device,
            &x_device,
            &mut y_device,
            rows,
            bpr,
            cols,
        )
        .expect("k4 launch");
        let got = download_f32(&cuda, &y_device, rows);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        checked += 1;
    }
    println!("quant_matvec_k4: {checked} cases bit-exact");
}

#[test]
fn dequant_q4_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("dequant_q4") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let bpr = case.usize("bpr");
        let cols = case.usize("cols");
        let q = read_bytes(&case.path("q.bin"));
        let scales = read_u16(&case.path("scales.bin"));
        let want = read_u16(&case.path("out.bin"));
        let q_device = upload_u8(&cuda, &q);
        let scales_device = upload_u16(&cuda, &scales, DType::F16);
        let mut out_device = alloc_typed(&cuda, DType::F16, rows * cols);
        dequantize_q4_to_f16(
            &cuda,
            &q_device,
            &scales_device,
            &mut out_device,
            rows,
            bpr,
            cols,
        )
        .expect("dequant q4 launch");
        let got = download_u16(&cuda, &out_device, rows * cols);
        assert_bit_equal_bits(&case.name, &u16_bits(&got), &u16_bits(&want));
        checked += 1;
    }
    println!("dequant_q4: {checked} cases bit-exact");
}

#[test]
fn dequant_k4_matches_go_bits() {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip("dequant_k4") else {
        return;
    };
    let mut checked = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let bpr = case.usize("bpr");
        let cols = case.usize("cols");
        let q = read_bytes(&case.path("q.bin"));
        let super_scales = read_u16(&case.path("super.bin"));
        let sub_scales = read_bytes(&case.path("sub.bin"));
        let want = read_u16(&case.path("out.bin"));
        let q_device = upload_u8(&cuda, &q);
        let super_device = upload_u16(&cuda, &super_scales, DType::F16);
        let sub_device = upload_u8(&cuda, &sub_scales);
        let mut out_device = alloc_typed(&cuda, DType::F16, rows * cols);
        dequantize_k4_to_f16(
            &cuda,
            &q_device,
            &super_device,
            &sub_device,
            &mut out_device,
            rows,
            bpr,
            cols,
        )
        .expect("dequant k4 launch");
        let got = download_u16(&cuda, &out_device, rows * cols);
        assert_bit_equal_bits(&case.name, &u16_bits(&got), &u16_bits(&want));
        checked += 1;
    }
    println!("dequant_k4: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Batched quantized matvec
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchLayout {
    Cached,
    K4,
    Q4,
}

impl BatchLayout {
    fn name(self) -> &'static str {
        match self {
            Self::Cached => "quant_batch_cached",
            Self::K4 => "quant_batch_k4",
            Self::Q4 => "quant_batch_q4",
        }
    }
}

struct BatchWeights {
    q: DeviceBuffer,
    scales: Option<DeviceBuffer>,
    super_scales: Option<DeviceBuffer>,
    sub_scales: Option<DeviceBuffer>,
}

fn load_batch_weights(cuda: &Cuda, case: &Case, layout: BatchLayout) -> BatchWeights {
    let q = if layout == BatchLayout::Cached {
        upload_i8(cuda, &read_i8(&case.path("q.bin")))
    } else {
        upload_u8(cuda, &read_bytes(&case.path("q.bin")))
    };
    let (scales, super_scales, sub_scales) = match layout {
        BatchLayout::Cached => (
            Some(alloc_and_upload(cuda, &read_f32(&case.path("scales.bin")))),
            None,
            None,
        ),
        BatchLayout::K4 => (
            None,
            Some(upload_u16(
                cuda,
                &read_u16(&case.path("super.bin")),
                DType::F16,
            )),
            Some(upload_u8(cuda, &read_bytes(&case.path("sub.bin")))),
        ),
        BatchLayout::Q4 => (
            Some(upload_u16(
                cuda,
                &read_u16(&case.path("scales.bin")),
                DType::F16,
            )),
            None,
            None,
        ),
    };
    BatchWeights {
        q,
        scales,
        super_scales,
        sub_scales,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_batch_case(
    cuda: &Cuda,
    case: &Case,
    layout: BatchLayout,
    rows: usize,
    n: usize,
    cols: usize,
    bpr: usize,
    engine: &str,
    x: &DeviceBuffer,
    y: &mut DeviceBuffer,
) -> (
    Option<DeviceBuffer>,
    Option<DeviceBuffer>,
    Option<DeviceBuffer>,
    Option<DeviceBuffer>,
) {
    let weights = load_batch_weights(cuda, case, layout);
    if engine == "f32" {
        match layout {
            BatchLayout::Cached => quant_matvec_cached_batch(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            BatchLayout::K4 => quant_matvec_k4_batch(
                cuda,
                &weights.q,
                weights.super_scales.as_ref().expect("super"),
                weights.sub_scales.as_ref().expect("sub"),
                x,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            BatchLayout::Q4 => quant_matvec_q4_batch(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
        }
        .expect("batch f32 launch");
        return (None, None, None, None);
    }
    if engine != "f32" {
        let mut xq = alloc_typed(cuda, DType::I8, n * cols);
        let mut xsc = alloc_typed(cuda, DType::F32, n * bpr);
        if engine == "mma_hilo" {
            let mut xq2 = alloc_typed(cuda, DType::I8, n * cols);
            let mut xsc2 = alloc_typed(cuda, DType::F32, n * bpr);
            match layout {
                BatchLayout::Cached => quant_matvec_cached_batch_mma_hilo(
                    cuda,
                    &weights.q,
                    weights.scales.as_ref().expect("scales"),
                    x,
                    &mut xq,
                    &mut xsc,
                    &mut xq2,
                    &mut xsc2,
                    y,
                    rows,
                    n,
                    cols,
                    bpr,
                ),
                BatchLayout::K4 => quant_matvec_k4_batch_mma_hilo(
                    cuda,
                    &weights.q,
                    weights.super_scales.as_ref().expect("super"),
                    weights.sub_scales.as_ref().expect("sub"),
                    x,
                    &mut xq,
                    &mut xsc,
                    &mut xq2,
                    &mut xsc2,
                    y,
                    rows,
                    n,
                    cols,
                    bpr,
                ),
                BatchLayout::Q4 => quant_matvec_q4_batch_mma_hilo(
                    cuda,
                    &weights.q,
                    weights.scales.as_ref().expect("scales"),
                    x,
                    &mut xq,
                    &mut xsc,
                    &mut xq2,
                    &mut xsc2,
                    y,
                    rows,
                    n,
                    cols,
                    bpr,
                ),
            }
            .expect("batch hilo launch");
            return (Some(xq), Some(xsc), Some(xq2), Some(xsc2));
        }
        match (engine, layout) {
            ("dp4a", BatchLayout::Cached) => quant_matvec_cached_batch_dp4a(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            ("dp4a", BatchLayout::K4) => quant_matvec_k4_batch_dp4a(
                cuda,
                &weights.q,
                weights.super_scales.as_ref().expect("super"),
                weights.sub_scales.as_ref().expect("sub"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            ("dp4a", BatchLayout::Q4) => quant_matvec_q4_batch_dp4a(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            ("mma", BatchLayout::Cached) => quant_matvec_cached_batch_mma(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            ("mma", BatchLayout::K4) => quant_matvec_k4_batch_mma(
                cuda,
                &weights.q,
                weights.super_scales.as_ref().expect("super"),
                weights.sub_scales.as_ref().expect("sub"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            ("mma", BatchLayout::Q4) => quant_matvec_q4_batch_mma(
                cuda,
                &weights.q,
                weights.scales.as_ref().expect("scales"),
                x,
                &mut xq,
                &mut xsc,
                y,
                rows,
                n,
                cols,
                bpr,
            ),
            _ => panic!("{}: unknown engine {engine}", case.name),
        }
        .expect("batch scratch launch");
        return (Some(xq), Some(xsc), None, None);
    }
    unreachable!()
}

fn batch_parity(layout: BatchLayout) {
    let Some(cuda) = device_or_skip() else {
        return;
    };
    let Some(cases) = cases_or_skip(layout.name()) else {
        return;
    };
    let mut checked = 0usize;
    let mut skipped_mma = 0usize;
    for case in cases {
        let rows = case.usize("rows");
        let n = case.usize("n");
        let cols = case.usize("cols");
        let bpr = case.usize("bpr");
        let engine = case.get("engine").to_owned();
        if (engine == "mma" || engine == "mma_hilo") && !quant_batch_mma_supported(&cuda) {
            skipped_mma += 1;
            continue;
        }
        let x_host = read_f32(&case.path("x.bin"));
        let want = read_f32(&case.path("out.bin"));
        let x = alloc_and_upload(&cuda, &x_host);
        let mut y = alloc_typed(&cuda, DType::F32, n * rows);
        let (xq, xsc, xq2, xsc2) = run_batch_case(
            &cuda, &case, layout, rows, n, cols, bpr, &engine, &x, &mut y,
        );
        let got = download_f32(&cuda, &y, n * rows);
        assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        if let Some(xq) = xq {
            let want = read_i8(&case.path("xq.bin"));
            let got = download_i8(&cuda, &xq, n * cols);
            assert_bit_equal_bits(&case.name, &i8_bits(&got), &i8_bits(&want));
        }
        if let Some(xsc) = xsc {
            let want = read_f32(&case.path("xsc.bin"));
            let got = download_f32(&cuda, &xsc, n * bpr);
            assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        }
        if let Some(xq2) = xq2 {
            let want = read_i8(&case.path("xq2.bin"));
            let got = download_i8(&cuda, &xq2, n * cols);
            assert_bit_equal_bits(&case.name, &i8_bits(&got), &i8_bits(&want));
        }
        if let Some(xsc2) = xsc2 {
            let want = read_f32(&case.path("xsc2.bin"));
            let got = download_f32(&cuda, &xsc2, n * bpr);
            assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
        }
        checked += 1;
    }
    println!(
        "{}: {checked} cases bit-exact ({skipped_mma} MMA cases skipped)",
        layout.name()
    );
}

#[test]
fn quant_batch_cached_matches_go_bits() {
    batch_parity(BatchLayout::Cached);
}

#[test]
fn quant_batch_k4_matches_go_bits() {
    batch_parity(BatchLayout::K4);
}

#[test]
fn quant_batch_q4_matches_go_bits() {
    batch_parity(BatchLayout::Q4);
}

// ---------------------------------------------------------------------------
// Shared helpers for the expanded kernel set
// ---------------------------------------------------------------------------

fn upload_f32_or_one(cuda: &Cuda, values: &[f32]) -> DeviceBuffer {
    if values.is_empty() {
        let buffer = alloc_typed(cuda, DType::F32, 1);
        buffer.upload(cuda, &[0.0]).expect("upload placeholder");
        buffer
    } else {
        alloc_and_upload(cuda, values)
    }
}

/// Compares decode-attention output against the Go fixture within
/// [`CPU_REFERENCE_ATOL`]/[`CPU_REFERENCE_RTOL`], treating a NaN on both sides
/// as a match. The `large` fixtures record the overflow the reference itself
/// produced at an unsaturating scale, so that is the value to reproduce. Returns
/// the largest finite absolute delta seen.
fn compare_decoded_f32(case: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "case {case}: length mismatch");
    let mut max_abs = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        if got.is_nan() && want.is_nan() {
            continue;
        }
        assert!(
            got.is_finite(),
            "case {case}: [{index}] got {got:?} want {want:?}"
        );
        let diff = (got - want).abs();
        let allowed = CPU_REFERENCE_ATOL + CPU_REFERENCE_RTOL * want.abs();
        assert!(
            diff <= allowed,
            "case {case}: [{index}] got {got:?} want {want:?} \
             (|diff| = {diff:e}, allowed {allowed:e})"
        );
        max_abs = max_abs.max(diff);
    }
    max_abs
}

fn compare_f32(case: &str, got: &[f32], want: &[f32]) {
    assert_bit_equal_bits(case, &f32_bits(got), &f32_bits(want));
}

fn compare_u16(case: &str, got: &[u16], want: &[u16]) {
    assert_bit_equal_bits(case, &u16_bits(got), &u16_bits(want));
}

/// True for cases whose expected output is computed by the CPU reference in
/// this file instead of a Go fixture. The previously undefined shapes (partial
/// final row blocks, column counts not a multiple of four) have no working Go
/// reference, so their metadata carries `reference=cpu`.
fn is_cpu_reference(case: &Case) -> bool {
    case.meta
        .get("reference")
        .is_some_and(|value| value == "cpu")
}

/// Tolerances for the CPU-reference cases. The kernels keep the formula and
/// the operation order of the reference but use a hardware `rsqrt.approx`,
/// the approximate `__expf`, and a tree sum across threads; bit equality is
/// not expected. Measured worst cases are printed by the tests and are well
/// inside these bounds (see the printed `max |gpu-cpu|`).
const CPU_REFERENCE_ATOL: f32 = 1e-6;
const CPU_REFERENCE_RTOL: f32 = 1e-5;

/// Compares within `atol + rtol * |want|` and returns the largest absolute
/// difference, so the test output records the measured GPUs-vs-CPU delta.
fn compare_f32_tolerance(case: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "case {case}: length mismatch");
    let mut max_abs = 0.0f32;
    for (index, (got, want)) in got.iter().zip(want).enumerate() {
        let diff = (got - want).abs();
        let allowed = CPU_REFERENCE_ATOL + CPU_REFERENCE_RTOL * want.abs();
        assert!(
            diff <= allowed,
            "case {case}: [{index}] got {got:?} want {want:?} \
             (|diff| = {diff:e}, allowed {allowed:e})"
        );
        max_abs = max_abs.max(diff);
    }
    max_abs
}

/// `fused_rmsnorm_matvec` on the CPU, mirroring the kernel's arithmetic and
/// operation order: 256 per-thread partial sums over `x` (thread `t` takes
/// `t, t+256, ...`), a 256-slot merge tree, then one sequential dot product per
/// row. `w` holds the row-major weights already widened to `f32` (exact for
/// bf16). Multiplies that the kernel contracts into FMAs use `mul_add`.
fn fused_rmsnorm_matvec_cpu(
    x: &[f32],
    norm_weight: &[f32],
    w: &[f32],
    eps: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let mut shmem = [0.0f32; 256];
    for (thread, slot) in shmem.iter_mut().enumerate() {
        let mut sum_sq = 0.0f32;
        let mut index = thread;
        while index < cols {
            let value = x[index];
            sum_sq = value.mul_add(value, sum_sq);
            index += 256;
        }
        *slot = sum_sq;
    }
    let mut stride = 128;
    while stride > 0 {
        for thread in 0..stride {
            shmem[thread] += shmem[thread + stride];
        }
        stride >>= 1;
    }
    let mean = shmem[0] / cols as f32;
    let rms_scale = 1.0f32 / (mean + eps).sqrt();

    let mut out = vec![0.0f32; rows];
    for (row, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for index in 0..cols {
            let x_normalized = x[index] * rms_scale * norm_weight[index];
            acc = w[row * cols + index].mul_add(x_normalized, acc);
        }
        *slot = acc;
    }
    out
}

/// Scalar CPU softmax mirroring `softmax_rows_optimized_kernel`: subtract the
/// row maximum, exponentiate, divide by `sum + FLT_EPSILON`.
fn softmax_rows_cpu(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = data.to_vec();
    for row in 0..rows {
        let values = &mut out[row * cols..(row + 1) * cols];
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for value in values.iter_mut() {
            let exp = (*value - max).exp();
            *value = exp;
            sum += exp;
        }
        let inv_sum = 1.0f32 / (sum + f32::EPSILON);
        for value in values.iter_mut() {
            *value *= inv_sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

#[test]
fn rmsnorm_batched_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rmsnorm_batched") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let head = case.usize("head_dim");
        let heads = case.usize("n_heads");
        let total = head * heads;
        let x = read_f32(&case.path("x.bin"));
        let w = read_f32(&case.path("weight.bin"));
        let want = read_f32(&case.path("out.bin"));
        let xd = alloc_and_upload(&cuda, &x);
        let wd = alloc_and_upload(&cuda, &w);
        let mut od = alloc_typed(&cuda, DType::F32, total);
        mantle_cuda::rmsnorm_batched(&cuda, &mut od, &xd, &wd, case.f32("eps"), head, heads)
            .expect("rmsnorm_batched");
        compare_f32(&case.name, &download_f32(&cuda, &od, total), &want);
        checked += 1;
    }
    println!("rmsnorm_batched: {checked} cases bit-exact");
}

#[test]
fn rmsnorm_residual_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rmsnorm_residual") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let x = read_f32(&case.path("x.bin"));
        let w = read_f32(&case.path("weight.bin"));
        let out0 = read_f32(&case.path("out0.bin"));
        let want = read_f32(&case.path("out.bin"));
        let xd = alloc_and_upload(&cuda, &x);
        let wd = alloc_and_upload(&cuda, &w);
        let mut od = alloc_and_upload(&cuda, &out0);
        mantle_cuda::rmsnorm_residual(&cuda, &mut od, &xd, &wd, case.f32("eps")).expect("residual");
        compare_f32(&case.name, &download_f32(&cuda, &od, n), &want);
        checked += 1;
    }
    println!("rmsnorm_residual: {checked} cases bit-exact");
}

#[test]
fn rmsnorm_pair_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rmsnorm_pair") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let head = case.usize("head_dim");
        let nq = head * case.usize("n_heads_q");
        let nk = head * case.usize("n_heads_k");
        let xq = alloc_and_upload(&cuda, &read_f32(&case.path("xq.bin")));
        let wq = alloc_and_upload(&cuda, &read_f32(&case.path("wq.bin")));
        let xk = alloc_and_upload(&cuda, &read_f32(&case.path("xk.bin")));
        let wk = alloc_and_upload(&cuda, &read_f32(&case.path("wk.bin")));
        let mut oq = alloc_typed(&cuda, DType::F32, nq);
        let mut ok = alloc_typed(&cuda, DType::F32, nk);
        mantle_cuda::rmsnorm_batched_pair(
            &cuda,
            &mut oq,
            &xq,
            &wq,
            &mut ok,
            &xk,
            &wk,
            case.f32("eps"),
            head,
            case.usize("n_heads_q"),
            case.usize("n_heads_k"),
        )
        .expect("rmsnorm_pair");
        compare_f32(
            &format!("{} q", case.name),
            &download_f32(&cuda, &oq, nq),
            &read_f32(&case.path("outq.bin")),
        );
        compare_f32(
            &format!("{} k", case.name),
            &download_f32(&cuda, &ok, nk),
            &read_f32(&case.path("outk.bin")),
        );
        checked += 1;
    }
    println!("rmsnorm_pair: {checked} cases bit-exact");
}

#[test]
fn rmsnorm_gated_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rmsnorm_gated") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let y = alloc_and_upload(&cuda, &read_f32(&case.path("y.bin")));
        let z = alloc_and_upload(&cuda, &read_f32(&case.path("z.bin")));
        let w = alloc_and_upload(&cuda, &read_f32(&case.path("weight.bin")));
        let mut od = alloc_typed(&cuda, DType::F32, n);
        mantle_cuda::rmsnorm_gated(
            &cuda,
            &mut od,
            &y,
            &z,
            &w,
            case.f32("eps"),
            case.bool("norm_before_gate"),
        )
        .expect("rmsnorm_gated");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &od, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("rmsnorm_gated: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------

#[test]
fn scale_round_bf16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("scale_round_bf16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut d = alloc_and_upload(&cuda, &read_f32(&case.path("data.bin")));
        mantle_cuda::scale_round_bf16(&cuda, &mut d, case.f32("scale")).expect("scale_round_bf16");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &d, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("scale_round_bf16: {checked} cases bit-exact");
}

#[test]
fn silu_inplace_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("silu_inplace") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut d = alloc_and_upload(&cuda, &read_f32(&case.path("x.bin")));
        mantle_cuda::silu_f32_in_place(&cuda, &mut d).expect("silu");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &d, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("silu_inplace: {checked} cases bit-exact");
}

fn binary_mul(op: &str) -> bool {
    let Some(cuda) = device_or_skip() else {
        return false;
    };
    let Some(cases) = cases_or_skip(op) else {
        return false;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let gate = alloc_and_upload(&cuda, &read_f32(&case.path("gate.bin")));
        let up = alloc_and_upload(&cuda, &read_f32(&case.path("up.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, n);
        let result = if op == "silu_mul" {
            mantle_cuda::silu_mul(&cuda, &mut out, &gate, &up)
        } else {
            mantle_cuda::gelu_mul(&cuda, &mut out, &gate, &up)
        };
        result.expect(op);
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("{op}: {checked} cases bit-exact");
    true
}

#[test]
fn silu_mul_matches_go_bits() {
    binary_mul("silu_mul");
}

#[test]
fn gelu_mul_matches_go_bits() {
    binary_mul("gelu_mul");
}

#[test]
fn scale_inplace_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("scale_inplace") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut d = alloc_and_upload(&cuda, &read_f32(&case.path("x.bin")));
        mantle_cuda::scale_f32_in_place(&cuda, &mut d, case.f32("scale")).expect("scale");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &d, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("scale_inplace: {checked} cases bit-exact");
}

#[test]
fn scale_add_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("scale_add") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut dst = alloc_and_upload(&cuda, &read_f32(&case.path("dst.bin")));
        let src = alloc_and_upload(&cuda, &read_f32(&case.path("src.bin")));
        mantle_cuda::scale_add(&cuda, &mut dst, &src, case.f32("scale")).expect("scale_add");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &dst, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("scale_add: {checked} cases bit-exact");
}

#[test]
fn attn_gate_scale_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attn_gate_scale") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let rows = case.usize("n_rows");
        let q_dim = case.usize("q_dim");
        let total = rows * q_dim;
        let mut attn = alloc_and_upload(&cuda, &read_f32(&case.path("attn.bin")));
        let gate = alloc_and_upload(&cuda, &read_f32(&case.path("gate.bin")));
        mantle_cuda::attn_gate_scale(
            &cuda,
            &mut attn,
            &gate,
            rows,
            q_dim,
            case.usize("n_head"),
            case.usize("head_dim"),
            case.bool("per_head"),
        )
        .expect("attn_gate_scale");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &attn, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("attn_gate_scale: {checked} cases bit-exact");
}

#[test]
fn transpose3d_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("transpose3d") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let d0 = case.usize("d0");
        let d1 = case.usize("d1");
        let d2 = case.usize("d2");
        let total = d0 * d1 * d2;
        let src = alloc_and_upload(&cuda, &read_f32(&case.path("src.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, total);
        mantle_cuda::transpose_3d(&cuda, &mut out, &src, d0, d1, d2).expect("transpose");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("transpose3d: {checked} cases bit-exact");
}

#[test]
fn convert_f16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("convert_f16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let input = alloc_and_upload(&cuda, &read_f32(&case.path("data.bin")));
        let mut out = alloc_typed(&cuda, DType::F16, n);
        mantle_cuda::convert_f32_to_f16(&cuda, &mut out, &input).expect("convert f16");
        compare_u16(
            &case.name,
            &download_u16(&cuda, &out, n),
            &read_u16(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("convert_f16: {checked} cases bit-exact");
}

#[test]
fn convert_bf16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("convert_bf16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let input = alloc_and_upload(&cuda, &read_f32(&case.path("data.bin")));
        let mut out = alloc_typed(&cuda, DType::BF16, n);
        mantle_cuda::convert_f32_to_bf16(&cuda, &mut out, &input).expect("convert bf16");
        compare_u16(
            &case.name,
            &download_u16(&cuda, &out, n),
            &read_u16(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("convert_bf16: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Softmax, softcap, argmax
// ---------------------------------------------------------------------------

#[test]
fn softmax_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("softmax") else {
        return;
    };
    let mut checked = 0usize;
    let mut cpu_checked = 0usize;
    let mut worst_cpu = 0.0f32;
    for case in cases {
        let rows = case.usize("rows");
        let cols = case.usize("cols");
        let total = rows * cols;
        let data = read_f32(&case.path("data.bin"));
        let mut d = alloc_and_upload(&cuda, &data);
        mantle_cuda::softmax_rows(&cuda, &mut d, rows, cols).expect("softmax");
        let got = download_f32(&cuda, &d, total);
        if is_cpu_reference(&case) {
            let want = softmax_rows_cpu(&data, rows, cols);
            let max_diff = compare_f32_tolerance(&case.name, &got, &want);
            println!("{}: max |gpu - cpu| = {max_diff:e}", case.name);
            worst_cpu = worst_cpu.max(max_diff);
            cpu_checked += 1;
        } else {
            let want = read_f32(&case.path("out.bin"));
            assert_bit_equal_bits(&case.name, &f32_bits(&got), &f32_bits(&want));
            checked += 1;
        }
    }
    println!(
        "softmax: {checked} Go fixtures bit-exact, \
         {cpu_checked} CPU-reference cases within tolerance \
         (worst |gpu - cpu| = {worst_cpu:e})"
    );
}

#[test]
fn logit_softcap_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("logit_softcap") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut d = alloc_and_upload(&cuda, &read_f32(&case.path("data.bin")));
        mantle_cuda::logit_softcap(&cuda, &mut d, case.f32("softcap")).expect("softcap");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &d, n),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("logit_softcap: {checked} cases bit-exact");
}

#[test]
fn argmax_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("argmax") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let input = alloc_and_upload(&cuda, &read_f32(&case.path("data.bin")));
        assert_eq!(input.len(), n, "{}: data length", case.name);
        let mut idx = alloc_typed(&cuda, DType::I32, 1);
        mantle_cuda::argmax_into(&cuda, &input, &mut idx).expect("argmax");
        let got = download_i32(&cuda, &idx, 1);
        let want = read_i32(&case.path("out.bin"));
        assert_eq!(got, want, "case {}", case.name);
        checked += 1;
    }
    println!("argmax: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// RoPE and KV stores
// ---------------------------------------------------------------------------

#[test]
fn rope_inplace_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rope_inplace") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let total = case.usize("n_heads") * case.usize("head_dim");
        let mut x = alloc_and_upload(&cuda, &read_f32(&case.path("x0.bin")));
        let freq = alloc_and_upload(&cuda, &read_f32(&case.path("inv_freq.bin")));
        mantle_cuda::apply_rope_inplace(
            &cuda,
            &mut x,
            &freq,
            case.i32("pos"),
            case.f32("attn_scale"),
            case.usize("head_dim"),
            case.usize("half"),
            case.usize("n_heads"),
        )
        .expect("rope inplace");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &x, total),
            &read_f32(&case.path("x.bin")),
        );
        checked += 1;
    }
    println!("rope_inplace: {checked} cases bit-exact");
}

#[test]
fn rope_pair_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rope_pair") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let nq = case.usize("n_heads_q") * case.usize("head_dim");
        let nk = case.usize("n_heads_k") * case.usize("head_dim");
        let mut q = alloc_and_upload(&cuda, &read_f32(&case.path("q0.bin")));
        let mut k = alloc_and_upload(&cuda, &read_f32(&case.path("k0.bin")));
        let freq = alloc_and_upload(&cuda, &read_f32(&case.path("inv_freq.bin")));
        mantle_cuda::apply_rope_pair(
            &cuda,
            &mut q,
            &mut k,
            &freq,
            case.i32("pos"),
            case.f32("attn_scale"),
            case.usize("head_dim"),
            case.usize("half"),
            case.usize("n_heads_q"),
            case.usize("n_heads_k"),
        )
        .expect("rope pair");
        compare_f32(
            &format!("{} q", case.name),
            &download_f32(&cuda, &q, nq),
            &read_f32(&case.path("q.bin")),
        );
        compare_f32(
            &format!("{} k", case.name),
            &download_f32(&cuda, &k, nk),
            &read_f32(&case.path("k.bin")),
        );
        checked += 1;
    }
    println!("rope_pair: {checked} cases bit-exact");
}

#[test]
fn rope_rows_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("rope_rows") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let total = case.usize("n_heads") * case.usize("head_dim") * case.usize("n_rows");
        let mut x = alloc_and_upload(&cuda, &read_f32(&case.path("x0.bin")));
        let freq = alloc_and_upload(&cuda, &read_f32(&case.path("inv_freq.bin")));
        mantle_cuda::apply_rope_rows(
            &cuda,
            &mut x,
            &freq,
            case.i32("start_pos"),
            case.f32("attn_scale"),
            case.usize("head_dim"),
            case.usize("half"),
            case.usize("n_heads"),
            case.usize("n_rows"),
        )
        .expect("rope rows");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &x, total),
            &read_f32(&case.path("x.bin")),
        );
        checked += 1;
    }
    println!("rope_rows: {checked} cases bit-exact");
}

#[test]
fn kv_store_f16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("kv_store_f16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let kv = case.usize("kv_stride");
        let len = case.usize("cache_len");
        let src = alloc_and_upload(&cuda, &read_f32(&case.path("src.bin")));
        let mut cache = upload_u16(&cuda, &read_u16(&case.path("cache0.bin")), DType::F16);
        mantle_cuda::store_kv_f16_row(&cuda, &mut cache, &src, case.usize("cache_pos"), kv)
            .expect("kv f16");
        compare_u16(
            &case.name,
            &download_u16(&cuda, &cache, len * kv),
            &read_u16(&case.path("cache.bin")),
        );
        checked += 1;
    }
    println!("kv_store_f16: {checked} cases bit-exact");
}

#[test]
fn kv_store_q8_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("kv_store_q8") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let kv = case.usize("kv_stride");
        let len = case.usize("cache_len");
        let bpr = case.usize("bpr");
        let src = alloc_and_upload(&cuda, &read_f32(&case.path("src.bin")));
        let mut q = upload_i8(&cuda, &read_i8(&case.path("q0.bin")));
        let mut scales = alloc_and_upload(&cuda, &read_f32(&case.path("scales0.bin")));
        mantle_cuda::store_kv_q8_row_broadcast(
            &cuda,
            &mut q,
            &mut scales,
            &src,
            case.usize("cache_pos"),
            kv,
            bpr,
        )
        .expect("kv q8");
        compare_f32(
            &format!("{} scales", case.name),
            &download_f32(&cuda, &scales, len * bpr),
            &read_f32(&case.path("scales.bin")),
        );
        assert_eq!(
            download_i8(&cuda, &q, len * kv),
            read_i8(&case.path("q.bin")),
            "case {} q",
            case.name
        );
        checked += 1;
    }
    println!("kv_store_q8: {checked} cases bit-exact");
}

#[test]
fn kv_pairs_f16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("kv_pairs_f16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let kv = case.usize("kv_stride");
        let len = case.usize("cache_len");
        let ksrc = alloc_and_upload(&cuda, &read_f32(&case.path("k_src.bin")));
        let vsrc = alloc_and_upload(&cuda, &read_f32(&case.path("v_src.bin")));
        let mut kc = upload_u16(&cuda, &read_u16(&case.path("k0.bin")), DType::F16);
        let mut vc = upload_u16(&cuda, &read_u16(&case.path("v0.bin")), DType::F16);
        mantle_cuda::store_kv_pairs_f16(
            &cuda,
            &mut kc,
            &mut vc,
            &ksrc,
            &vsrc,
            case.usize("cache_pos"),
            kv,
        )
        .expect("kv pairs f16");
        compare_u16(
            &format!("{} k", case.name),
            &download_u16(&cuda, &kc, len * kv),
            &read_u16(&case.path("k.bin")),
        );
        compare_u16(
            &format!("{} v", case.name),
            &download_u16(&cuda, &vc, len * kv),
            &read_u16(&case.path("v.bin")),
        );
        checked += 1;
    }
    println!("kv_pairs_f16: {checked} cases bit-exact");
}

#[test]
fn kv_pairs_q8_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("kv_pairs_q8") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let kv = case.usize("kv_stride");
        let len = case.usize("cache_len");
        let bpr = case.usize("bpr");
        let ksrc = alloc_and_upload(&cuda, &read_f32(&case.path("k_src.bin")));
        let vsrc = alloc_and_upload(&cuda, &read_f32(&case.path("v_src.bin")));
        let mut kq = upload_i8(&cuda, &read_i8(&case.path("kq0.bin")));
        let mut vq = upload_i8(&cuda, &read_i8(&case.path("vq0.bin")));
        let mut ksc = alloc_and_upload(&cuda, &read_f32(&case.path("kscales0.bin")));
        let mut vsc = alloc_and_upload(&cuda, &read_f32(&case.path("vscales0.bin")));
        mantle_cuda::store_kv_pairs_q8_row_broadcast(
            &cuda,
            &mut kq,
            &mut ksc,
            &mut vq,
            &mut vsc,
            &ksrc,
            &vsrc,
            case.usize("cache_pos"),
            kv,
            bpr,
        )
        .expect("kv pairs q8");
        let got_kq = download_i8(&cuda, &kq, len * kv);
        let got_vq = download_i8(&cuda, &vq, len * kv);
        assert_eq!(
            got_kq,
            read_i8(&case.path("kq.bin")),
            "case {} kq",
            case.name
        );
        assert_eq!(
            got_vq,
            read_i8(&case.path("vq.bin")),
            "case {} vq",
            case.name
        );
        compare_f32(
            &format!("{} kscales", case.name),
            &download_f32(&cuda, &ksc, len * bpr),
            &read_f32(&case.path("kscales.bin")),
        );
        compare_f32(
            &format!("{} vscales", case.name),
            &download_f32(&cuda, &vsc, len * bpr),
            &read_f32(&case.path("vscales.bin")),
        );
        checked += 1;
    }
    println!("kv_pairs_q8: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Decode attention and prefill
// ---------------------------------------------------------------------------

#[test]
fn attention_inner_f16_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attention_inner_f16") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let q_dim = case.usize("n_head") * case.usize("head_dim");
        let cache_len = case.usize("cache_len");
        let kv = case.usize("kv_stride");
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let ck = upload_u16(&cuda, &read_u16(&case.path("cache_k.bin")), DType::F16);
        let cv = upload_u16(&cuda, &read_u16(&case.path("cache_v.bin")), DType::F16);
        let mut out = alloc_typed(&cuda, DType::F32, q_dim);
        let mut splits = mantle_cuda::AttentionSplits::new(&cuda, q_dim, case.usize("n_head"))
            .expect("attention splits");
        mantle_cuda::attention_inner_f16_cache(
            &cuda,
            &q,
            &ck,
            &cv,
            &mut out,
            &mut splits,
            case.usize("pos"),
            case.usize("start"),
            kv,
            case.usize("head_dim"),
            case.usize("n_head"),
            case.usize("kv_heads"),
            cache_len,
            case.f32("scale"),
            case.f32("softcap"),
        )
        .expect("attention inner f16");
        // Not bit-exact since decode attention splits its KV scan over blocks:
        // the per-chunk partials are merged in chunk order, so the softmax
        // recurrence sums the same terms in a different order. The fixture
        // stays as the baseline for the value, within the reduction's error.
        let delta = compare_decoded_f32(
            &case.name,
            &download_f32(&cuda, &out, q_dim),
            &read_f32(&case.path("out.bin")),
        );
        println!("  {} max |delta| {delta:e}", case.name);
        checked += 1;
    }
    println!("attention_inner_f16: {checked} cases within tolerance");
}

#[test]
fn attention_inner_mixed_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attention_inner_mixed") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let q_dim = case.usize("n_head") * case.usize("head_dim");
        let cache_len = case.usize("cache_len");
        let kv = case.usize("kv_stride");
        let bpr = case.usize("bpr");
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let kf16 = upload_u16(&cuda, &read_u16(&case.path("cache_k_f16.bin")), DType::F16);
        let vf16 = upload_u16(&cuda, &read_u16(&case.path("cache_v_f16.bin")), DType::F16);
        let kq8 = upload_i8(&cuda, &read_i8(&case.path("cache_k_q8.bin")));
        let vq8 = upload_i8(&cuda, &read_i8(&case.path("cache_v_q8.bin")));
        let ksc = alloc_and_upload(&cuda, &read_f32(&case.path("cache_k_scales.bin")));
        let vsc = alloc_and_upload(&cuda, &read_f32(&case.path("cache_v_scales.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, q_dim);
        let mut splits = mantle_cuda::AttentionSplits::new(&cuda, q_dim, case.usize("n_head"))
            .expect("attention splits");
        mantle_cuda::attention_inner_mixed_cache(
            &cuda,
            &q,
            &mut out,
            &mut splits,
            Some(&kf16),
            Some(&vf16),
            Some(&kq8),
            Some(&vq8),
            Some(&ksc),
            Some(&vsc),
            case.bool("use_q8_k"),
            case.bool("use_q8_v"),
            case.usize("pos"),
            case.usize("start"),
            kv,
            case.usize("head_dim"),
            case.usize("n_head"),
            case.usize("kv_heads"),
            cache_len,
            bpr,
            case.f32("scale"),
            case.f32("softcap"),
        )
        .expect("attention inner mixed");
        // Same reordering as the f16 case above: within tolerance, not
        // bit-exact.
        let delta = compare_decoded_f32(
            &case.name,
            &download_f32(&cuda, &out, q_dim),
            &read_f32(&case.path("out.bin")),
        );
        println!("  {} max |delta| {delta:e}", case.name);
        checked += 1;
    }
    println!("attention_inner_mixed: {checked} cases within tolerance");
}

#[test]
fn attention_inner_f16_batch_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attention_inner_f16_batch") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let q_dim = case.usize("n_head") * case.usize("head_dim");
        let total = case.usize("n_tokens") * q_dim;
        let kv = case.usize("kv_stride");
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let ck = upload_u16(&cuda, &read_u16(&case.path("cache_k.bin")), DType::F16);
        let cv = upload_u16(&cuda, &read_u16(&case.path("cache_v.bin")), DType::F16);
        let mut out = alloc_typed(&cuda, DType::F32, total);
        mantle_cuda::attention_inner_f16_cache_batch(
            &cuda,
            &q,
            &ck,
            &cv,
            &mut out,
            case.usize("n_tokens"),
            case.usize("start_pos"),
            kv,
            case.usize("head_dim"),
            case.usize("n_head"),
            case.usize("kv_heads"),
            case.usize("cache_len"),
            case.f32("scale"),
            case.f32("softcap"),
            case.usize("window"),
        )
        .expect("attention inner f16 batch");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("attention_inner_f16_batch: {checked} cases bit-exact");
}

#[test]
fn attention_inner_mixed_batch_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attention_inner_mixed_batch") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let q_dim = case.usize("n_head") * case.usize("head_dim");
        let total = case.usize("n_tokens") * q_dim;
        let kv = case.usize("kv_stride");
        let bpr = case.usize("bpr");
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let kf16 = upload_u16(&cuda, &read_u16(&case.path("cache_k_f16.bin")), DType::F16);
        let vf16 = upload_u16(&cuda, &read_u16(&case.path("cache_v_f16.bin")), DType::F16);
        let kq8 = upload_i8(&cuda, &read_i8(&case.path("cache_k_q8.bin")));
        let vq8 = upload_i8(&cuda, &read_i8(&case.path("cache_v_q8.bin")));
        let ksc = alloc_and_upload(&cuda, &read_f32(&case.path("cache_k_scales.bin")));
        let vsc = alloc_and_upload(&cuda, &read_f32(&case.path("cache_v_scales.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, total);
        mantle_cuda::attention_inner_mixed_cache_batch(
            &cuda,
            &q,
            &mut out,
            Some(&kf16),
            Some(&vf16),
            Some(&kq8),
            Some(&vq8),
            Some(&ksc),
            Some(&vsc),
            case.bool("use_q8_k"),
            case.bool("use_q8_v"),
            case.usize("n_tokens"),
            case.usize("start_pos"),
            kv,
            case.usize("head_dim"),
            case.usize("n_head"),
            case.usize("kv_heads"),
            case.usize("cache_len"),
            bpr,
            case.f32("scale"),
            case.f32("softcap"),
            case.usize("window"),
        )
        .expect("attention inner mixed batch");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("attention_inner_mixed_batch: {checked} cases bit-exact");
}

/// The tiled prefill launch refuses a chunk the ring cannot hold, and accepts
/// the two shapes the reference host accepts: a chunk that ends inside the ring
/// and a sliding window that fits it. Nothing is launched for the refusal, so
/// the check runs on the smallest legal buffers.
#[test]
fn attention_prefill_rejects_a_chunk_the_ring_cannot_hold() {
    let Some(cuda) = device_or_skip() else { return };
    let (head_dim, n_head, kv_heads) = (64, 8, 8);
    let kv = kv_heads * head_dim;
    let q_dim = n_head * head_dim;
    let n = 4usize;
    let q = alloc_and_upload(&cuda, &vec![0.0f32; n * q_dim]);
    let knew = alloc_and_upload(&cuda, &vec![0.0f32; n * kv]);
    let vnew = alloc_and_upload(&cuda, &vec![0.0f32; n * kv]);
    let cache_len = 16usize;
    let ck = alloc_typed(&cuda, DType::F16, cache_len * kv);
    let cv = alloc_typed(&cuda, DType::F16, cache_len * kv);
    let mut out = alloc_typed(&cuda, DType::F32, n * q_dim);

    let run = |cuda: &Cuda, start_pos: usize, window: usize, out: &mut DeviceBuffer| {
        mantle_cuda::attention_prefill_f16(
            cuda,
            &q,
            Some(&knew),
            Some(&vnew),
            &ck,
            &cv,
            out,
            n,
            start_pos,
            kv,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            0.125,
            0.0,
            window,
        )
    };

    // start_pos + n = 18 > cache_len 16, no window: refused before any launch.
    let err = run(&cuda, 14, 0, &mut out).expect_err("wrapping chunk must be refused");
    assert!(
        err.to_string().contains("does not fit cache_len"),
        "unexpected error: {err}"
    );

    // The same chunk with a window inside the ring is accepted.
    run(&cuda, 14, 8, &mut out).expect("a window inside the ring is legal");

    // And a chunk that ends inside the ring needs no window at all.
    run(&cuda, 4, 0, &mut out).expect("a chunk inside the ring is legal");
}

#[test]
fn attention_prefill_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("attention_prefill") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let q_dim = n * case.usize("n_head") * case.usize("head_dim");
        let kv = case.usize("kv_stride");
        let head_dim = case.usize("head_dim");
        let n_head = case.usize("n_head");
        let kv_heads = case.usize("kv_heads");
        if !mantle_cuda::attention_prefill_f16_supported(&cuda, head_dim, n_head, kv_heads)
            .expect("prefill supported")
        {
            panic!("{}: prefill layout unsupported by the Rust path", case.name);
        }
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let ck = upload_u16(&cuda, &read_u16(&case.path("cache_k.bin")), DType::F16);
        let cv = upload_u16(&cuda, &read_u16(&case.path("cache_v.bin")), DType::F16);
        let has_new = case.bool("has_new");
        let knew = if has_new {
            Some(alloc_and_upload(&cuda, &read_f32(&case.path("k_new.bin"))))
        } else {
            None
        };
        let vnew = if has_new {
            Some(alloc_and_upload(&cuda, &read_f32(&case.path("v_new.bin"))))
        } else {
            None
        };
        let mut out = alloc_typed(&cuda, DType::F32, q_dim);
        mantle_cuda::attention_prefill_f16(
            &cuda,
            &q,
            knew.as_ref(),
            vnew.as_ref(),
            &ck,
            &cv,
            &mut out,
            n,
            case.usize("start_pos"),
            kv,
            head_dim,
            n_head,
            kv_heads,
            case.usize("cache_len"),
            case.f32("scale"),
            case.f32("softcap"),
            case.usize("window"),
        )
        .expect("attention prefill");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, q_dim),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("attention_prefill: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// ShortConv, Mamba, DeltaNet, MoE
// ---------------------------------------------------------------------------

#[test]
fn shortconv_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("shortconv") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let embd = case.usize("embd");
        let klen = case.usize("klen");
        let state_len = case.usize("state_len");
        let proj = alloc_and_upload(&cuda, &read_f32(&case.path("proj.bin")));
        let conv_w = alloc_and_upload(&cuda, &read_f32(&case.path("conv_w.bin")));
        let mut state = upload_f32_or_one(&cuda, &read_f32(&case.path("state0.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, embd);
        mantle_cuda::shortconv_depthwise(&cuda, &proj, &conv_w, &mut state, &mut out, embd, klen)
            .expect("shortconv");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, embd),
            &read_f32(&case.path("out.bin")),
        );
        if state_len > 0 {
            compare_f32(
                &format!("{} state", case.name),
                &download_f32(&cuda, &state, state_len),
                &read_f32(&case.path("state.bin")),
            );
        }
        checked += 1;
    }
    println!("shortconv: {checked} cases bit-exact");
}

#[test]
fn shortconv_batch_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("shortconv_batch") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let embd = case.usize("embd");
        let klen = case.usize("klen");
        let state_len = case.usize("state_len");
        let proj = alloc_and_upload(&cuda, &read_f32(&case.path("proj.bin")));
        let conv_w = alloc_and_upload(&cuda, &read_f32(&case.path("conv_w.bin")));
        let state = upload_f32_or_one(&cuda, &read_f32(&case.path("state0.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, n * embd);
        let mut bx = alloc_typed(&cuda, DType::F32, n * embd);
        mantle_cuda::shortconv_depthwise_batch(
            &cuda,
            &proj,
            &conv_w,
            &state,
            &mut out,
            Some(&mut bx),
            n,
            embd,
            klen,
        )
        .expect("shortconv batch");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, n * embd),
            &read_f32(&case.path("out.bin")),
        );
        compare_f32(
            &format!("{} bx", case.name),
            &download_f32(&cuda, &bx, n * embd),
            &read_f32(&case.path("bx_all.bin")),
        );
        if state_len > 0 {
            compare_f32(
                &format!("{} state", case.name),
                &download_f32(&cuda, &state, state_len),
                &read_f32(&case.path("state.bin")),
            );
        }
        checked += 1;
    }
    println!("shortconv_batch: {checked} cases bit-exact");
}

#[test]
fn shortconv_rotate_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("shortconv_rotate") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let state_len = case.usize("state_len");
        let state = alloc_and_upload(&cuda, &read_f32(&case.path("state.bin")));
        let bx = alloc_and_upload(&cuda, &read_f32(&case.path("bx_all.bin")));
        let mut new_state = alloc_typed(&cuda, DType::F32, state_len);
        mantle_cuda::shortconv_state_rotate(
            &cuda,
            &state,
            &bx,
            &mut new_state,
            case.usize("n"),
            case.usize("embd"),
            case.usize("klen"),
        )
        .expect("shortconv rotate");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &new_state, state_len),
            &read_f32(&case.path("new_state.bin")),
        );
        checked += 1;
    }
    println!("shortconv_rotate: {checked} cases bit-exact");
}

#[test]
fn mamba_conv_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("mamba_conv") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let channels = case.usize("channels");
        let klen = case.usize("klen");
        let state_len = case.usize("state_len");
        let input = alloc_and_upload(&cuda, &read_f32(&case.path("in.bin")));
        let conv_w = alloc_and_upload(&cuda, &read_f32(&case.path("conv_w.bin")));
        let bias = alloc_and_upload(&cuda, &read_f32(&case.path("bias.bin")));
        let mut state = upload_f32_or_one(&cuda, &read_f32(&case.path("state0.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, channels);
        let bias_arg = if case.bool("has_bias") {
            Some(&bias)
        } else {
            None
        };
        mantle_cuda::mamba_depthwise_conv(
            &cuda, &input, &conv_w, bias_arg, &mut state, &mut out, channels, klen,
        )
        .expect("mamba conv");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, channels),
            &read_f32(&case.path("out.bin")),
        );
        if state_len > 0 {
            compare_f32(
                &format!("{} state", case.name),
                &download_f32(&cuda, &state, state_len),
                &read_f32(&case.path("state.bin")),
            );
        }
        checked += 1;
    }
    println!("mamba_conv: {checked} cases bit-exact");
}

#[test]
fn mamba_ssm_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("mamba_ssm") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let hc = case.usize("head_count");
        let hd = case.usize("head_dim");
        let ds = case.usize("d_state");
        let x = alloc_and_upload(&cuda, &read_f32(&case.path("x.bin")));
        let dt = alloc_and_upload(&cuda, &read_f32(&case.path("dt.bin")));
        let b = alloc_and_upload(&cuda, &read_f32(&case.path("b.bin")));
        let c = alloc_and_upload(&cuda, &read_f32(&case.path("c.bin")));
        let a = alloc_and_upload(&cuda, &read_f32(&case.path("a_log.bin")));
        let d = alloc_and_upload(&cuda, &read_f32(&case.path("d_vec.bin")));
        let mut state = alloc_and_upload(&cuda, &read_f32(&case.path("state0.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, hc * hd);
        mantle_cuda::mamba_ssm_scan(
            &cuda,
            &x,
            &dt,
            &b,
            &c,
            &a,
            &d,
            &mut state,
            &mut out,
            hc,
            hd,
            ds,
            case.usize("group_size"),
        )
        .expect("mamba ssm");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, hc * hd),
            &read_f32(&case.path("out.bin")),
        );
        compare_f32(
            &format!("{} state", case.name),
            &download_f32(&cuda, &state, hc * hd * ds),
            &read_f32(&case.path("state.bin")),
        );
        checked += 1;
    }
    println!("mamba_ssm: {checked} cases bit-exact");
}

#[test]
fn mamba_dt_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("mamba_dt") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let mut dt = alloc_and_upload(&cuda, &read_f32(&case.path("dt0.bin")));
        let bias = alloc_and_upload(&cuda, &read_f32(&case.path("bias.bin")));
        mantle_cuda::mamba_dt_softplus_clamp(
            &cuda,
            &mut dt,
            &bias,
            case.f32("t_min"),
            case.f32("t_max"),
            case.f32("t_floor"),
        )
        .expect("mamba dt");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &dt, n),
            &read_f32(&case.path("dt.bin")),
        );
        checked += 1;
    }
    println!("mamba_dt: {checked} cases bit-exact");
}

#[test]
fn deltanet_l2_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("deltanet_l2") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let total = case.usize("head_dim") * case.usize("n_heads");
        let mut x = alloc_and_upload(&cuda, &read_f32(&case.path("x0.bin")));
        mantle_cuda::deltanet_l2norm(
            &cuda,
            &mut x,
            case.f32("eps"),
            case.usize("head_dim"),
            case.usize("n_heads"),
        )
        .expect("deltanet l2");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &x, total),
            &read_f32(&case.path("x.bin")),
        );
        checked += 1;
    }
    println!("deltanet_l2: {checked} cases bit-exact");
}

#[test]
fn deltanet_recurrent_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("deltanet_rec") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let hkd = case.usize("head_key_dim");
        let hvd = case.usize("head_value_dim");
        let nvh = case.usize("n_value_heads");
        let nkh = case.usize("n_key_heads");
        let mut state = alloc_and_upload(&cuda, &read_f32(&case.path("state0.bin")));
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let k = alloc_and_upload(&cuda, &read_f32(&case.path("k.bin")));
        let v = alloc_and_upload(&cuda, &read_f32(&case.path("v.bin")));
        let a = alloc_and_upload(&cuda, &read_f32(&case.path("a_log.bin")));
        let da = alloc_and_upload(&cuda, &read_f32(&case.path("delta_a.bin")));
        let db = alloc_and_upload(&cuda, &read_f32(&case.path("delta_b.bin")));
        let dtb = alloc_and_upload(&cuda, &read_f32(&case.path("dt_bias.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, nvh * hvd);
        mantle_cuda::deltanet_recurrent(
            &cuda,
            &mut state,
            &q,
            &k,
            &v,
            &a,
            &da,
            &db,
            &dtb,
            &mut out,
            case.f32("scale"),
            hkd,
            hvd,
            nvh,
            nkh,
            case.usize("group_size"),
        )
        .expect("deltanet recurrent");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, nvh * hvd),
            &read_f32(&case.path("out.bin")),
        );
        compare_f32(
            &format!("{} state", case.name),
            &download_f32(&cuda, &state, nvh * hkd * hvd),
            &read_f32(&case.path("state.bin")),
        );
        checked += 1;
    }
    println!("deltanet_rec: {checked} cases bit-exact");
}

#[test]
fn moe_router_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("moe_router") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let experts = case.usize("num_experts");
        let k = case.usize("k");
        let bias_len = case.usize("bias_len");
        let mut raw = alloc_and_upload(&cuda, &read_f32(&case.path("raw0.bin")));
        let bias = upload_f32_or_one(&cuda, &read_f32(&case.path("bias.bin")));
        let mut idx = alloc_typed(&cuda, DType::I32, k);
        let mut weights = alloc_typed(&cuda, DType::F32, k);
        let bias_arg = if bias_len > 0 { Some(&bias) } else { None };
        mantle_cuda::moe_router(
            &cuda,
            &mut raw,
            bias_arg,
            bias_len,
            k,
            case.f32("route_scale"),
            mantle_cuda::MOE_ROUTER_FAST_SIGMOID,
            experts,
            &mut idx,
            &mut weights,
        )
        .expect("moe router");
        compare_f32(
            &format!("{} raw", case.name),
            &download_f32(&cuda, &raw, experts),
            &read_f32(&case.path("raw.bin")),
        );
        assert_eq!(
            download_i32(&cuda, &idx, k),
            read_i32(&case.path("idx.bin")),
            "case {} idx",
            case.name
        );
        compare_f32(
            &format!("{} weights", case.name),
            &download_f32(&cuda, &weights, k),
            &read_f32(&case.path("weights.bin")),
        );
        checked += 1;
    }
    println!("moe_router: {checked} cases bit-exact");
}

#[test]
fn moe_accumulate_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("moe_accumulate") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let len = n.max(1);
        let mut accum = alloc_and_upload(&cuda, &read_f32(&case.path("accum0.bin")));
        let src = alloc_and_upload(&cuda, &read_f32(&case.path("src.bin")));
        mantle_cuda::moe_accumulate(&cuda, &mut accum, &src, case.f32("w"), n)
            .expect("moe accumulate");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &accum, len),
            &read_f32(&case.path("accum.bin")),
        );
        checked += 1;
    }
    println!("moe_accumulate: {checked} cases bit-exact");
}

// ---------------------------------------------------------------------------
// Vision
// ---------------------------------------------------------------------------

#[test]
fn vision_rope_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("vision_rope") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let heads = case.usize("heads");
        let head_dim = case.usize("head_dim");
        let total = n * heads * head_dim;
        let mut x = alloc_and_upload(&cuda, &read_f32(&case.path("x0.bin")));
        let cos = alloc_and_upload(&cuda, &read_f32(&case.path("cos.bin")));
        let sin = alloc_and_upload(&cuda, &read_f32(&case.path("sin.bin")));
        mantle_cuda::vision_rope(&cuda, &mut x, &cos, &sin, n, heads, head_dim)
            .expect("vision rope");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &x, total),
            &read_f32(&case.path("x.bin")),
        );
        checked += 1;
    }
    println!("vision_rope: {checked} cases bit-exact");
}

#[test]
fn vision_attn_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("vision_attn") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let heads = case.usize("heads");
        let kv_heads = case.usize("kv_heads");
        let head_dim = case.usize("head_dim");
        let total = n * heads * head_dim;
        let q = alloc_and_upload(&cuda, &read_f32(&case.path("q.bin")));
        let k = alloc_and_upload(&cuda, &read_f32(&case.path("k.bin")));
        let v = alloc_and_upload(&cuda, &read_f32(&case.path("v.bin")));
        let start = upload_i32(&cuda, &read_i32(&case.path("seg_start.bin")));
        let len = upload_i32(&cuda, &read_i32(&case.path("seg_len.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, total);
        mantle_cuda::vision_attn_segments(
            &cuda,
            &q,
            &k,
            &v,
            &mut out,
            &start,
            &len,
            case.usize("n_seg"),
            n,
            heads,
            kv_heads,
            head_dim,
            case.f32("scale"),
        )
        .expect("vision attn");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("vision_attn: {checked} cases bit-exact");
}

fn upload_i32(cuda: &Cuda, values: &[i32]) -> DeviceBuffer {
    let buffer = alloc_typed(cuda, DType::I32, values.len());
    buffer.upload_i32(cuda, values).expect("upload i32");
    buffer
}

#[test]
fn vision_conv_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("vision_conv") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let n = case.usize("n");
        let channels = case.usize("channels");
        let input = alloc_and_upload(&cuda, &read_f32(&case.path("in.bin")));
        let conv_w = alloc_and_upload(&cuda, &read_f32(&case.path("conv_w.bin")));
        let start = upload_i32(&cuda, &read_i32(&case.path("frame_start.bin")));
        let h = upload_i32(&cuda, &read_i32(&case.path("frame_h.bin")));
        let w = upload_i32(&cuda, &read_i32(&case.path("frame_w.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, n * channels);
        mantle_cuda::vision_conv2d_gated(
            &cuda,
            &input,
            &conv_w,
            &mut out,
            &start,
            &h,
            &w,
            case.usize("n_frames"),
            n,
            case.usize("max_frame_tokens"),
            channels,
            case.usize("k_size"),
            case.usize("merge"),
        )
        .expect("vision conv");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, n * channels),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("vision_conv: {checked} cases bit-exact");
}

#[test]
fn layernorm_rows_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("layernorm_rows") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let rows = case.usize("rows");
        let cols = case.usize("cols");
        let total = rows * cols;
        let x = alloc_and_upload(&cuda, &read_f32(&case.path("x.bin")));
        let weight = alloc_and_upload(&cuda, &read_f32(&case.path("weight.bin")));
        let bias = upload_f32_or_one(&cuda, &read_f32(&case.path("bias.bin")));
        let mut out = alloc_typed(&cuda, DType::F32, total);
        let bias_arg = if case.bool("has_bias") {
            Some(&bias)
        } else {
            None
        };
        mantle_cuda::layer_norm_rows(
            &cuda,
            &mut out,
            &x,
            &weight,
            bias_arg,
            case.f32("eps"),
            rows,
            cols,
        )
        .expect("layernorm");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("layernorm_rows: {checked} cases bit-exact");
}

#[test]
fn gelu_exact_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("gelu_exact") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let rows = case.usize("rows");
        let cols = case.usize("cols");
        let total = rows * cols;
        let mut x = alloc_and_upload(&cuda, &read_f32(&case.path("x0.bin")));
        let bias = upload_f32_or_one(&cuda, &read_f32(&case.path("bias.bin")));
        let bias_arg = if case.bool("has_bias") {
            Some(&bias)
        } else {
            None
        };
        mantle_cuda::gelu_exact_bias(&cuda, &mut x, bias_arg, rows, cols).expect("gelu exact");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &x, total),
            &read_f32(&case.path("x.bin")),
        );
        checked += 1;
    }
    println!("gelu_exact: {checked} cases bit-exact");
}

#[test]
fn add_bias_rows_matches_go_bits() {
    let Some(cuda) = device_or_skip() else { return };
    let Some(cases) = cases_or_skip("add_bias_rows") else {
        return;
    };
    let mut checked = 0;
    for case in cases {
        let rows = case.usize("rows");
        let cols = case.usize("cols");
        let total = rows * cols;
        let mut out = alloc_and_upload(&cuda, &read_f32(&case.path("out0.bin")));
        let bias = alloc_and_upload(&cuda, &read_f32(&case.path("bias.bin")));
        mantle_cuda::add_bias_rows(&cuda, &mut out, &bias, rows, cols).expect("add bias rows");
        compare_f32(
            &case.name,
            &download_f32(&cuda, &out, total),
            &read_f32(&case.path("out.bin")),
        );
        checked += 1;
    }
    println!("add_bias_rows: {checked} cases bit-exact");
}
