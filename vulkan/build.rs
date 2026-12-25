use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Subgroup sizes for which subgroup-dependent shader variants are compiled.
const SG_VARIANTS: &[u32] = &[8, 16, 32, 64];
/// Head dimensions with register-resident decode attention variants.
const ATTN_HEAD_DIMS: &[u32] = &[64, 128, 256];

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
    dp4a: bool,
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());

    let mut entries: Vec<PathBuf> = fs::read_dir(&shader_dir)
        .expect("failed to read shaders/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "comp"))
        .collect();
    entries.sort();

    let mut jobs: Vec<Job> = Vec::new();
    for shader_src in entries {
        println!("cargo:rerun-if-changed={}", shader_src.display());
        let stem = shader_src
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid utf8 shader filename")
            .to_string();
        let source = fs::read_to_string(&shader_src).expect("read shader source");

        if stem.starts_with("attn_decode_reg_") {
            for &head_dim in ATTN_HEAD_DIMS {
                for &sg in SG_VARIANTS {
                    let out_stem = format!("{stem}_d{head_dim}_sg{sg}");
                    jobs.push(Job {
                        stem: out_stem.clone(),
                        src: shader_src.clone(),
                        out: out_dir.join(format!("{out_stem}.spv")),
                        defines: vec![format!("HEAD_DIM={head_dim}"), format!("SG_SIZE={sg}")],
                        dp4a: false,
                    });
                }
            }
            continue;
        }

        if source.contains("#ifndef SG_SIZE") {
            for &sg in SG_VARIANTS {
                let out_stem = format!("{stem}_sg{sg}");
                jobs.push(Job {
                    stem: out_stem.clone(),
                    src: shader_src.clone(),
                    out: out_dir.join(format!("{out_stem}.spv")),
                    defines: vec![format!("SG_SIZE={sg}")],
                    dp4a: false,
                });
            }
            continue;
        }

        jobs.push(Job {
            stem: stem.clone(),
            src: shader_src.clone(),
            out: out_dir.join(format!("{stem}.spv")),
            defines: Vec::new(),
            dp4a: false,
        });
        if source.contains("MANTLE_DOT_PRODUCT") {
            let out_stem = format!("{stem}_dp4a");
            jobs.push(Job {
                stem: out_stem.clone(),
                src: shader_src.clone(),
                out: out_dir.join(format!("{out_stem}.spv")),
                defines: vec!["MANTLE_DOT_PRODUCT=1".into()],
                dp4a: true,
            });
        }
    }

    for job in jobs {
        compile(&job);
    }
}

fn compile(job: &Job) {
    let source = fs::read_to_string(&job.src).expect("read shader source");
    let coop = source.contains("GL_KHR_cooperative_matrix");
    let target_env = if coop {
        "--target-env=vulkan1.3"
    } else if needs_vulkan12(&source, job.dp4a) {
        "--target-env=vulkan1.2"
    } else {
        "--target-env=vulkan1.1"
    };
    let mut cmd = Command::new("glslc");
    cmd.arg(target_env).arg("-O");
    for define in &job.defines {
        cmd.arg(format!("-D{define}"));
    }
    cmd.arg(&job.src);
    cmd.arg("-o");
    cmd.arg(&job.out);
    let status = cmd
        .status()
        .expect("failed to invoke glslc; install shaderc / glslc to build mantle-vulkan");
    assert!(
        status.success(),
        "shader compiler failed on {} with {status}",
        job.stem
    );
}
