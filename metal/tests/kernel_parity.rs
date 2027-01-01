//! Standalone Metal kernel parity tests against CPU references.
//!
//! Run on macOS with:
//! `cargo test --release --manifest-path metal/Cargo.toml -- --test-threads=1`

use mantle_kernels::gemm::layout::quant_layout;
use mantle_kernels::gemm::quant::{QuantMat, build_packed4_block_major, matvec_packed4};
use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_metal::{MetalContext, MetalDevice, memory::MetalArena};

fn k4_reference(
    dst: &mut [f32],
    w: &mantle_kernels::gemm::quant::BuiltPacked4BlockMajor,
    xq: &[i8],
    xscales: &[f32],
) {
    let fma = |a: f32, b: f32, c: f32| (f64::from(a) * f64::from(b) + f64::from(c)) as f32;
    let rows = w.rows;
    let blocks = w.blocks_per_row;
    let sbpr = blocks.div_ceil(8);
    for (row, out) in dst[..rows].iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for sb in 0..sbpr {
            let b0 = sb * 8;
            let b_end = (b0 + 8).min(blocks);
            let mut s = 0.0f32;
            for b in b0..b_end {
                let base = (b * rows + row) * 16;
                let even = &xq[b * 32..b * 32 + 16];
                let odd = &xq[b * 32 + 16..b * 32 + 32];
                let mut dot = 0i32;
                for i in 0..16 {
                    let byte = w.data[base + i];
                    let lo = i32::from((byte << 4) as i8 >> 4);
                    let hi = i32::from(byte as i8 >> 4);
                    dot += lo * i32::from(even[i]) + hi * i32::from(odd[i]);
                }
                let u = w.subs[b * rows + row];
                s = fma(dot as f32 * u, xscales[b], s);
            }
            acc = fma(s, w.supers[sb * rows + row], acc);
        }
        *out = acc;
    }
}

fn k4_fixture(rows: usize, cols: usize) -> Vec<u8> {
    let size = mcf::quant_payload_size(&[rows as u64, cols as u64], mcf::DType::K4).expect("size")
        as usize;
    let layout = quant_layout(rows, cols, mcf::DType::K4, size).expect("layout");
    let mut raw = vec![0u8; size];
    for sb in 0..layout.scale_count {
        let off = layout.scale_off + sb * 2;
        let bits = 0x3800u16 + ((sb * 37) % 0x400) as u16;
        raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
    }
    for b in 0..layout.sub_scale_count {
        raw[layout.sub_scale_off + b] = 1 + (b * 29 % 63) as u8;
    }
    for (i, byte) in raw[layout.data_off..].iter_mut().enumerate() {
        *byte = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[3];
    }
    raw
}

#[test]
fn arena_suballocates_with_256_byte_alignment() {
    let Ok(dev) = MetalDevice::new() else {
        return;
    };
    let mut arena = MetalArena::new(&dev);
    let align = arena.align();
    let a = arena.alloc(&dev, 1000).expect("alloc a");
    let b = arena.alloc(&dev, 333).expect("alloc b");
    assert_eq!(a.offset % align, 0);
    assert_eq!(b.offset % align, 0);
    assert!(b.offset >= a.offset + a.size);
    let big = arena.alloc(&dev, 96 * 1024 * 1024).expect("alloc big");
    assert_eq!(big.offset, 0);
    assert_eq!(arena.slab_count(), 2);
}

#[test]
fn f32_matvec_matches_scalar_when_metal_present() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let rows = 17;
    let cols = 131;
    let stride = 136;
    let w: Vec<f32> = (0..rows * stride)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
    let mut got = vec![0.0f32; rows];
    ctx.f32_matvec(&mut got, &w, stride, cols, &x)
        .expect("metal f32_matvec");
    for (r, &g) in got.iter().enumerate() {
        let mut want = 0.0f32;
        for c in 0..cols {
            want += w[r * stride + c] * x[c];
        }
        assert!(
            (g - want).abs() < 1e-4,
            "row {r}: got {g}, want {want} (device {:?})",
            ctx.device_info()
        );
    }
}

#[test]
fn k4_matvec_matches_cpu_reference() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let (rows, blocks) = (96usize, 9usize);
    let cols = blocks * 32;
    let raw = k4_fixture(rows, cols);
    let w = QuantMat {
        rows,
        cols,
        dtype: mcf::DType::K4,
        raw: &raw,
        cache: None,
        packed4x8: None,
    };
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
        .collect();
    let mut want = vec![0.0f32; rows];
    matvec_packed4(&mut want, &w, &x).expect("cpu matvec");

    let repacked = build_packed4_block_major(&w).expect("repack");
    let mut xq = vec![0i8; blocks * 32];
    let mut xscales = vec![0.0f32; blocks];
    quantize_activation_blocks(
        &x,
        blocks,
        &mut xscales,
        QuantOutputs {
            q8_pair: Some(&mut xq),
            ..Default::default()
        },
    );
    let mut reference = vec![0.0f32; rows];
    k4_reference(&mut reference, &repacked, &xq, &xscales);

    let matrix = ctx.upload_k4(&repacked).expect("upload");
    let mut got = vec![0.0f32; rows];
    ctx.k4_matvec(&mut got, &matrix, &x).expect("metal k4");
    for r in 0..rows {
        let tol = 1e-5 * want[r].abs().max(1.0);
        assert!(
            (reference[r] - want[r]).abs() <= tol,
            "row {r}: block-major fold {} vs matvec_packed4 {}",
            reference[r],
            want[r]
        );
        assert_eq!(
            got[r].to_bits(),
            reference[r].to_bits(),
            "row {r}: Metal k4 shader differs from reference"
        );
    }
}
