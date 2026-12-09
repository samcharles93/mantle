use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shader_src = PathBuf::from("shaders/f32_matvec.comp");
    println!("cargo:rerun-if-changed={}", shader_src.display());

    let spv_out = out_dir.join("f32_matvec.spv");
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
    assert!(status.success(), "glslc failed with status {status}");
}
