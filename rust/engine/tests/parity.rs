//! KV cache parity against the Go implementation.
//!
//! Fixtures come from `tools/kv-fixtures` in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/kv-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures
//! ```

use mantle_engine::kv::{AttnCache, KvDtype};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct KvFile {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    dtype: String,
    stride: usize,
    cache_len: usize,
    stores: Vec<Store>,
    cap: usize,
    #[serde(default)]
    k_f32: Vec<u32>,
    #[serde(default)]
    v_f32: Vec<u32>,
    #[serde(default)]
    k_f16: Vec<u16>,
    #[serde(default)]
    v_f16: Vec<u16>,
    #[serde(default)]
    k_q8: Vec<i32>,
    #[serde(default)]
    v_q8: Vec<i32>,
    #[serde(default)]
    k_q8_scales: Vec<u32>,
    #[serde(default)]
    v_q8_scales: Vec<u32>,
}

#[derive(Deserialize)]
struct Store {
    pos: usize,
    k: Vec<u32>,
    v: Vec<u32>,
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn f32s(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}

fn assert_bits(name: &str, what: &str, got: &[f32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{name}: {what} length");
    for (i, (g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w,
            "{name}: {what}[{i}] rust {} ({:08x}) go {} ({:08x})",
            g,
            g.to_bits(),
            f32::from_bits(w),
            w
        );
    }
}

#[test]
fn kv_store_matches_go() {
    let dir = fixture_dir();
    let path = dir.join("kv_cases.json");
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; generate with: cd /work/apps/mantle-go && \
             GOEXPERIMENT=simd go run ./tools/kv-fixtures -out {}",
            path.display(),
            dir.display()
        );
        return;
    };
    let file: KvFile = serde_json::from_slice(&data).expect("parse kv_cases.json");
    assert!(!file.cases.is_empty(), "no kv cases");

    for case in file.cases {
        let dtype = match case.dtype.as_str() {
            "f32" => KvDtype::F32,
            "f16" => KvDtype::F16,
            "q8" => KvDtype::Q8,
            other => panic!("unknown dtype {other}"),
        };
        let mut cache = AttnCache::new(dtype, case.stride, case.cache_len);
        for store in &case.stores {
            cache.ensure_pos(store.pos);
            cache.store(store.pos, &f32s(&store.k), &f32s(&store.v));
        }
        assert_eq!(cache.cap(), case.cap, "{}: cap", case.name);

        match dtype {
            KvDtype::F32 => {
                assert_bits(&case.name, "k", cache.k_f32().unwrap(), &case.k_f32);
                assert_bits(&case.name, "v", cache.v_f32().unwrap(), &case.v_f32);
            }
            KvDtype::F16 => {
                assert_eq!(cache.k_f16().unwrap(), case.k_f16, "{}: k16", case.name);
                assert_eq!(cache.v_f16().unwrap(), case.v_f16, "{}: v16", case.name);
            }
            KvDtype::Q8 => {
                let (k, ks) = cache.k_q8().unwrap();
                let (v, vs) = cache.v_q8().unwrap();
                let got_k: Vec<i32> = k.iter().map(|&x| i32::from(x)).collect();
                let got_v: Vec<i32> = v.iter().map(|&x| i32::from(x)).collect();
                assert_eq!(got_k, case.k_q8, "{}: kq8", case.name);
                assert_eq!(got_v, case.v_q8, "{}: vq8", case.name);
                assert_bits(&case.name, "k scales", ks, &case.k_q8_scales);
                assert_bits(&case.name, "v scales", vs, &case.v_q8_scales);
            }
        }
    }
}
