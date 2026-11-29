//! Parity test driven by the Go fixture generator.
//!
//! Regenerate fixtures with:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/graph-fixtures \
//!     -out /work/apps/mantle/rust/graph/fixtures
//! ```
//!
//! For every valid MCF in the report, the test re-reads the HF config section
//! through the `mcf` crate, reruns detection and instance derivation, rebuilds
//! the graph, and compares the full deterministic description with the Go dump.
//! Models whose architecture has no builder are checked for detection parity
//! only, and invalid-magic files are checked to fail container validation.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mantle_graph::archs::ArchBuilder;
use mantle_graph::describe::{GraphDescription, describe_graph};
use mantle_graph::detect::{detect_arch, has_moe};
use mantle_graph::error::DetectError;
use mantle_graph::hf_config::load_hf_config_bytes;
use mantle_graph::instance::load_instance;
use mantle_graph::mcf_config::read_hf_config_json;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Report {
    models_dir: String,
    entries: Vec<ReportEntry>,
}

#[derive(Debug, Deserialize)]
struct ReportEntry {
    file: String,
    status: String,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    builder: Option<String>,
    #[serde(default)]
    fixture: Option<String>,
    #[serde(default)]
    detect_error: Option<String>,
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn models_dir(report: &Report) -> PathBuf {
    std::env::var_os("MANTLE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&report.models_dir))
}

#[test]
fn go_fixtures_match_rust_descriptions() {
    let report_path = fixtures_dir().join("report.json");
    let Ok(report_bytes) = std::fs::read(&report_path) else {
        eprintln!(
            "skip: {} absent; generate with tools/graph-fixtures in the Go reference",
            report_path.display()
        );
        return;
    };
    let report: Report = serde_json::from_slice(&report_bytes).expect("parse report.json");

    let models = models_dir(&report);
    if !models.is_dir() {
        eprintln!(
            "skipping fixture parity: model directory {} is absent (set MANTLE_MODEL_DIR to override)",
            models.display()
        );
        return;
    }

    let mut built = 0usize;
    let mut skipped = 0usize;
    let mut detect_errors = 0usize;
    let mut invalid_magic = 0usize;
    let mut seen = BTreeSet::new();

    for entry in &report.entries {
        assert!(
            seen.insert(entry.file.clone()),
            "duplicate entry {}",
            entry.file
        );
        let model_path = models.join(&entry.file);

        if entry.status == "invalid_magic" {
            invalid_magic += 1;
            let err = mcf::File::open(&model_path)
                .err()
                .unwrap_or_else(|| panic!("{}: expected invalid container", entry.file));
            let _ = err;
            continue;
        }

        let config_json =
            read_hf_config_json(&model_path).unwrap_or_else(|err| panic!("{}: {err}", entry.file));
        let cfg = load_hf_config_bytes(&config_json)
            .unwrap_or_else(|err| panic!("{}: {err}", entry.file));
        let detection = detect_arch(&cfg);

        match entry.status.as_str() {
            "detect_error" => {
                detect_errors += 1;
                let err = detection
                    .err()
                    .unwrap_or_else(|| panic!("{}: Rust detected a model Go rejected", entry.file));
                assert_eq!(
                    err.kind(),
                    entry.detect_error.as_deref().unwrap_or(""),
                    "{}: detect error kind",
                    entry.file
                );
                if has_moe(&cfg) {
                    assert_eq!(err.kind(), "moe_unsupported", "{}", entry.file);
                }
            }
            "skipped" => {
                skipped += 1;
                let spec = detection.unwrap_or_else(|err| panic!("{}: {err}", entry.file));
                assert_eq!(
                    Some(spec.name.as_str()),
                    entry.arch.as_deref(),
                    "{}: detected architecture",
                    entry.file
                );
                assert!(
                    ArchBuilder::for_arch(&spec.name).is_none(),
                    "{}: Rust has a builder Go did not use",
                    entry.file
                );
                assert!(entry.builder.is_none(), "{}", entry.file);
            }
            "built" => {
                built += 1;
                let arch = entry.arch.as_deref().expect("arch");
                let builder_name = entry.builder.as_deref().expect("builder");
                let fixture_name = entry.fixture.as_deref().expect("fixture");

                let (spec, inst) = load_instance(&config_json)
                    .unwrap_or_else(|err| panic!("{}: {err}", entry.file));
                assert_eq!(spec.name, arch, "{}", entry.file);
                assert_eq!(builder_name, spec.name, "{}", entry.file);

                let builder = ArchBuilder::for_arch(arch)
                    .unwrap_or_else(|| panic!("{}: no builder for {arch}", entry.file));
                let graph = builder
                    .build_graph(&inst.config.config, &inst)
                    .unwrap_or_else(|err| panic!("{}: {err}", entry.file));
                graph
                    .validate()
                    .unwrap_or_else(|err| panic!("{}: {err}", entry.file));

                let rust_desc = describe_graph(&entry.file, arch, builder_name, &inst, &graph);
                let fixture_path = fixtures_dir().join(fixture_name);
                let fixture_bytes = std::fs::read(&fixture_path)
                    .unwrap_or_else(|err| panic!("read {}: {err}", fixture_path.display()));
                let go_desc: GraphDescription = serde_json::from_slice(&fixture_bytes)
                    .unwrap_or_else(|err| panic!("parse {}: {err}", fixture_path.display()));

                assert_eq!(
                    rust_desc, go_desc,
                    "{}: graph description differs from Go fixture",
                    entry.file
                );
            }
            other => panic!("{}: unknown report status {other}", entry.file),
        }
    }

    // The checked-in report currently covers 34 files: 6 built, 25 skipped,
    // 2 detect errors and 1 invalid magic file. Keep the invariant loose enough
    // to tolerate new models, but prove the suite is not vacuous.
    assert!(
        built >= 6,
        "expected at least 6 built fixtures, got {built}"
    );
    assert!(skipped > 0, "expected skipped architectures");
    assert!(detect_errors >= 2, "expected DSpark detect errors");
    assert_eq!(invalid_magic, 1, "expected one invalid-magic file");
}

/// Reports the detection name for every valid file, so a Rust-only run still
/// exercises all architectures even if the fixture report changes.
#[test]
fn detection_is_stable_across_all_valid_models() {
    let report_path = fixtures_dir().join("report.json");
    let Ok(report_bytes) = std::fs::read(&report_path) else {
        eprintln!(
            "skip: {} absent; generate with tools/graph-fixtures in the Go reference",
            report_path.display()
        );
        return;
    };
    let report: Report = serde_json::from_slice(&report_bytes).expect("parse report");
    let models = models_dir(&report);
    if !models.is_dir() {
        eprintln!(
            "skipping detection sweep: model directory {} is absent",
            models.display()
        );
        return;
    }
    for entry in &report.entries {
        if entry.status == "invalid_magic" {
            continue;
        }
        let path = models.join(&entry.file);
        let config_json =
            read_hf_config_json(&path).unwrap_or_else(|err| panic!("{}: {err}", entry.file));
        let cfg = load_hf_config_bytes(&config_json)
            .unwrap_or_else(|err| panic!("{}: {err}", entry.file));
        match detect_arch(&cfg) {
            Ok(spec) => {
                if let Some(arch) = &entry.arch {
                    assert_eq!(&spec.name, arch, "{}", entry.file);
                }
            }
            Err(err) => {
                assert_eq!(
                    err.kind(),
                    entry.detect_error.as_deref().unwrap_or(""),
                    "{}",
                    entry.file
                );
                assert!(matches!(
                    err,
                    DetectError::Dspark | DetectError::MoeUnsupported
                ));
            }
        }
    }
}
