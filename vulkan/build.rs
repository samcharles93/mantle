use std::env;
use std::path::PathBuf;
use std::process::Command;

/// Shaders compiled to SPIR-V and included by `src/lib.rs`.
const SHADERS: [&str; 2] = ["f32_matvec", "k4_matvec"];

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    for name in SHADERS {
        let shader_src = PathBuf::from(format!("shaders/{name}.comp"));
        println!("cargo:rerun-if-changed={}", shader_src.display());
        let spv_out = out_dir.join(format!("{name}.spv"));
        let status = Command::new("glslc")
            .args([
                "--target-env=vulkan1.1",
                "-O",
                shader_src.to_str().expect("valid utf8 shader path"),
                "-o",
                spv_out.to_str().expect("valid utf8 output path"),
            ])
            .status()
            .expect("failed to invoke glslc; install shaderc / glslc to build mantle-vulkan");
        assert!(status.success(), "glslc failed on {name} with {status}");
    }
}
