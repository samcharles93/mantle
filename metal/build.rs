use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::thread;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let metallib_out = out_dir.join("mantle.metallib");

    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    println!("cargo:rerun-if-env-changed=MANTLE_METAL_SDK");

    if target_os != "macos" && target_os != "ios" {
        // Non-Apple hosts do not ship `xcrun metal`. Write an empty placeholder
        // so `cargo metadata` / formatting checks work cleanly outside macOS.
        fs::write(&metallib_out, []).expect("write placeholder metallib");
        return;
    }

    let sdk = env::var("MANTLE_METAL_SDK").unwrap_or_else(|_| {
        if target_os == "ios" {
            "iphoneos".to_string()
        } else {
            "macosx".to_string()
        }
    });

    let mut all_entries: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("failed to read shaders/")
        .map(|e| e.expect("failed to read shader directory entry").path())
        .collect();
    all_entries.sort();

    let mut sources = Vec::new();
    for path in &all_entries {
        match path.extension().and_then(|e| e.to_str()) {
            Some("h") => {
                println!("cargo:rerun-if-changed={}", path.display());
            }
            Some("metal") => {
                println!("cargo:rerun-if-changed={}", path.display());
                sources.push(path.clone());
            }
            _ => {}
        }
    }

    assert!(!sources.is_empty(), "no .metal shaders found in shaders/");

    let air_dir = out_dir.join("air");
    fs::create_dir_all(&air_dir).expect("create air output directory");

    let air_paths: Vec<PathBuf> = sources
        .iter()
        .map(|src| {
            let stem = src
                .file_stem()
                .and_then(|s| s.to_str())
                .expect("valid utf8 shader filename");
            air_dir.join(format!("{stem}.air"))
        })
        .collect();

    let workers = env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 8);

    let jobs: Vec<(&Path, &Path)> = sources
        .iter()
        .zip(air_paths.iter())
        .map(|(s, a)| (s.as_path(), a.as_path()))
        .collect();

    let mut results: Vec<Option<std::io::Result<Output>>> = (0..jobs.len()).map(|_| None).collect();
    let pending = Mutex::new(jobs.iter().zip(&mut results));
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let Some((&(src, air), slot)) = pending.lock().unwrap().next() else {
                        break;
                    };
                    *slot = Some(compile_air(&sdk, &shader_dir, src, air));
                }
            });
        }
    });

    for ((src, _), result) in jobs.iter().zip(results) {
        let output = result.unwrap().unwrap_or_else(|e| {
            panic!(
                "failed to invoke `xcrun -sdk {sdk} metal` for {}: {e} (install Xcode Command Line Tools)",
                src.display()
            )
        });
        eprint!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success(),
            "Metal shader compilation failed for {} with {}",
            src.display(),
            output.status
        );
    }

    let mut link = Command::new("xcrun");
    link.args(["-sdk", &sdk, "metallib"]);
    for air in &air_paths {
        link.arg(air);
    }
    link.arg("-o").arg(&metallib_out);

    let link_out = link
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke `xcrun -sdk {sdk} metallib`: {e}"));
    eprint!(
        "{}{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );
    assert!(
        link_out.status.success(),
        "metallib link failed with {}",
        link_out.status
    );
}

fn compile_air(sdk: &str, include_dir: &Path, src: &Path, out: &Path) -> std::io::Result<Output> {
    Command::new("xcrun")
        .args([
            "-sdk",
            sdk,
            "metal",
            "-O3",
            "-std=metal3.0",
            "-fno-fast-math",
            "-I",
        ])
        .arg(include_dir)
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(out)
        .output()
}
