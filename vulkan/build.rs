use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::Mutex;
use std::thread;

/// Subgroup sizes for which subgroup-dependent shader variants are compiled.
const SG_VARIANTS: &[u32] = &[8, 16, 32, 64];
/// Head dimensions with register-resident decode attention variants.
const ATTN_HEAD_DIMS: &[u32] = &[32, 64, 128, 256];

fn needs_vulkan12(source: &str, dp4a: bool) -> bool {
    (dp4a && source.contains("MANTLE_DOT_PRODUCT"))
        || (source.contains("GL_EXT_integer_dot_product")
            && (!source.contains("MANTLE_DOT_PRODUCT") || dp4a))
        || source.contains("GL_KHR_cooperative_matrix")
        || source.contains("GL_KHR_shader_subgroup")
        || source.contains("GL_EXT_shader_explicit_arithmetic_types")
        || source.contains("GL_EXT_shader_16bit_storage")
        || source.contains("GL_EXT_shader_8bit_storage")
        || source.contains("target-env: vulkan1.2")
}

struct Job {
    stem: String,
    src: PathBuf,
    out: PathBuf,
    defines: Vec<String>,
    target_env: &'static str,
}

fn main() {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let compiler = env::var_os("VULKAN_SDK")
        .map(PathBuf::from)
        .map(|sdk| {
            sdk.join(if cfg!(windows) { "Bin" } else { "bin" })
                .join(format!("glslc{}", env::consts::EXE_SUFFIX))
        })
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("glslc"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());

    let mut all_entries: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("failed to read shaders/")
        .map(|e| e.expect("failed to read shader directory entry").path())
        .collect();
    all_entries.sort();
    for path in &all_entries {
        if path.extension().is_some_and(|ext| ext == "glsl") {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    let entries: Vec<PathBuf> = all_entries
        .into_iter()
        .filter(|p| p.extension().is_some_and(|ext| ext == "comp"))
        .collect();

    let mut jobs: Vec<Job> = Vec::new();
    for shader_src in entries {
        println!("cargo:rerun-if-changed={}", shader_src.display());
        let stem = shader_src
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid utf8 shader filename")
            .to_string();
        let source = fs::read_to_string(&shader_src).expect("read shader source");
        let target_env = shader_target(&source, false);
        let mut add = |name: String, defines, target_env| {
            jobs.push(Job {
                out: out_dir.join(format!("{name}.spv")),
                stem: name,
                src: shader_src.clone(),
                defines,
                target_env,
            });
        };

        if stem.starts_with("attn_decode_reg_") {
            for &head_dim in ATTN_HEAD_DIMS {
                for &sg in SG_VARIANTS {
                    add(
                        format!("{stem}_d{head_dim}_sg{sg}"),
                        vec![format!("HEAD_DIM={head_dim}"), format!("SG_SIZE={sg}")],
                        target_env,
                    );
                }
            }
            continue;
        }

        if source.contains("#ifndef SG_SIZE") {
            for &sg in SG_VARIANTS {
                add(
                    format!("{stem}_sg{sg}"),
                    vec![format!("SG_SIZE={sg}")],
                    target_env,
                );
            }
            continue;
        }

        add(stem.clone(), Vec::new(), target_env);
        if matches!(stem.as_str(), "tc_matmul" | "aq_tq_matmul") {
            add(
                format!("{stem}_batch4"),
                vec!["MANTLE_BATCH4=1".into()],
                target_env,
            );
            add(
                format!("{stem}_tile"),
                vec!["MANTLE_TILE=1".into()],
                target_env,
            );
            for (suffix, mut defines) in [("", vec![]), ("_gate", vec!["MANTLE_GATE_UP=1".into()])]
            {
                if !defines.is_empty() {
                    add(format!("{stem}{suffix}"), defines.clone(), target_env);
                }
                defines.push("MANTLE_SG=1".into());
                add(
                    format!("{stem}{suffix}_sg"),
                    defines,
                    "--target-env=vulkan1.2",
                );
            }
        }
        if stem == "nq4_matvec" {
            add(
                "nq4_gate_up_act".into(),
                vec!["MANTLE_GATE_UP=1".into()],
                target_env,
            );
            add(
                "nq4_gate_up_act_dp4a".into(),
                vec!["MANTLE_GATE_UP=1".into(), "MANTLE_DOT_PRODUCT=1".into()],
                shader_target(&source, true),
            );
        }
        if source.contains("MANTLE_DOT_PRODUCT") {
            add(
                format!("{stem}_dp4a"),
                vec!["MANTLE_DOT_PRODUCT=1".into()],
                shader_target(&source, true),
            );
        }
    }

    let mut outputs = HashSet::new();
    for job in &jobs {
        assert!(
            outputs.insert(&job.out),
            "duplicate shader output: {}",
            job.out.display()
        );
    }
    let workers = env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 4);
    // Pull work dynamically, but replay diagnostics in source and variant order.
    let mut results: Vec<_> = jobs.iter().map(|_| None).collect();
    let pending = Mutex::new(jobs.iter().zip(&mut results));
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let Some((job, result)) = pending.lock().unwrap().next() else {
                        break;
                    };
                    *result = Some(compile(job, &compiler));
                }
            });
        }
    });
    for (job, result) in jobs.iter().zip(results) {
        let output = result.unwrap().unwrap_or_else(|e| {
            panic!("failed to invoke glslc for {}; install shaderc / glslc to build mantle-vulkan: {e}", job.stem)
        });
        eprint!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success(),
            "shader compiler failed on {} with {}",
            job.stem,
            output.status
        );
    }
}

fn shader_target(source: &str, dp4a: bool) -> &'static str {
    if source.contains("GL_KHR_cooperative_matrix") {
        "--target-env=vulkan1.3"
    } else if needs_vulkan12(source, dp4a) {
        "--target-env=vulkan1.2"
    } else {
        "--target-env=vulkan1.1"
    }
}

fn compile(job: &Job, compiler: &std::path::Path) -> std::io::Result<Output> {
    let mut cmd = Command::new(compiler);
    cmd.arg(job.target_env).arg("-O");
    for define in &job.defines {
        cmd.arg(format!("-D{define}"));
    }
    cmd.arg(&job.src);
    cmd.arg("-o");
    cmd.arg(&job.out);
    cmd.output()
}
