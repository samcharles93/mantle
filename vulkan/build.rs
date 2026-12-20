use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn needs_vulkan12(source: &str) -> bool {
    source.contains("GL_EXT_integer_dot_product")
        || source.contains("GL_KHR_cooperative_matrix")
        || source.contains("GL_KHR_shader_subgroup")
        || source.contains("GL_EXT_shader_explicit_arithmetic_types")
        || source.contains("GL_EXT_shader_16bit_storage")
        || source.contains("GL_EXT_shader_8bit_storage")
        || source.contains("target-env: vulkan1.2")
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

    for shader_src in entries {
        println!("cargo:rerun-if-changed={}", shader_src.display());
        let stem = shader_src
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid utf8 shader filename");
        let source = fs::read_to_string(&shader_src).expect("read shader source");
        let spv_out = out_dir.join(format!("{stem}.spv"));
        let status = if source.contains("GL_KHR_cooperative_matrix") {
            let st = Command::new("glslangValidator")
                .args([
                    "-V",
                    "--target-env",
                    "vulkan1.3",
                    shader_src.to_str().expect("valid utf8 shader path"),
                    "-o",
                    spv_out.to_str().expect("valid utf8 output path"),
                ])
                .status()
                .expect("failed to invoke glslangValidator; install glslang-tools to build mantle-vulkan");
            assert!(st.success(), "glslangValidator failed on {stem} with {st}");
            Command::new("spirv-opt")
                .args([
                    "-O",
                    spv_out.to_str().expect("valid utf8 output path"),
                    "-o",
                    spv_out.to_str().expect("valid utf8 output path"),
                ])
                .status()
                .expect("failed to invoke spirv-opt; install spirv-tools to build mantle-vulkan")
        } else {
            let target_env = if needs_vulkan12(&source) {
                "--target-env=vulkan1.2"
            } else {
                "--target-env=vulkan1.1"
            };
            Command::new("glslc")
                .args([
                    target_env,
                    "-O",
                    shader_src.to_str().expect("valid utf8 shader path"),
                    "-o",
                    spv_out.to_str().expect("valid utf8 output path"),
                ])
                .status()
                .expect("failed to invoke glslc; install shaderc / glslc to build mantle-vulkan")
        };
        assert!(
            status.success(),
            "shader compiler failed on {stem} with {status}"
        );
    }
}
