use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_glslc() -> PathBuf {
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let cand = PathBuf::from(&sdk)
            .join("Bin")
            .join(if cfg!(windows) { "glslc.exe" } else { "glslc" });
        if cand.exists() {
            return cand;
        }
    }
    if cfg!(windows) {
        for base in [r"E:\VulkanSDK\Bin\glslc.exe", r"C:\VulkanSDK\Bin\glslc.exe"] {
            let p = Path::new(base);
            if p.exists() {
                return p.to_path_buf();
            }
        }
    }
    PathBuf::from("glslc")
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let glslc = find_glslc();
    for name in ["hw_rt_bench", "hw_rt_wavefront"] {
        let src = PathBuf::from(format!("shaders/{name}.comp"));
        println!("cargo:rerun-if-changed={}", src.display());
        let spv = out_dir.join(format!("{name}.spv"));

        let status = Command::new(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-o")
            .arg(&spv)
            .arg(&src)
            .status()
            .unwrap_or_else(|e| panic!("Failed invoking glslc ({glslc:?}): {e}"));
        if !status.success() {
            panic!("glslc SPIR-V compile failed for {} (exit={status})", src.display());
        }
    }
}
