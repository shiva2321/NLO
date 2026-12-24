use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        let cand = PathBuf::from(&p).join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
        if cand.exists() {
            return cand;
        }
    }
    if cfg!(windows) {
        let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
            vers.sort();
            if let Some(latest) = vers.pop() {
                let cand = latest.join("bin").join("nvcc.exe");
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from("nvcc")
}

fn find_vs_cl_dir() -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    let msvc_base = Path::new(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC");
    if let Ok(entries) = std::fs::read_dir(msvc_base) {
        let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        vers.sort();
        if let Some(latest) = vers.pop() {
            let host_x64 = latest.join("bin").join("Hostx64").join("x64");
            if host_x64.join("cl.exe").exists() {
                return Some(host_x64);
            }
        }
    }
    None
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = find_nvcc();
    let cl_dir = find_vs_cl_dir();
    let arch = env::var("NLO_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());

    for name in [
        "ray_sweep",
        "krylov",
        "ufno",
        "ray_sweep_3d",
        "ufno_3d",
        "mc_pt_3d",
        "nrc_3d",
        "inverse_3d",
        "bvh_trace",
        "hash_nrc",
        "svgf",
        "tlas_trace",
        "hash_nrc_wmma",
        "hash_nbsrf",
        "hash_nbsrf_v3",
        "hash_nbsrf_v4",
        "hash_nbsrf_v5",
        "hash_nbsrf_v6",
        "hash_nrc_muller",
        "hash_neural_field",
        "neural_recon_unet",
        "neural_recon_wmma",
        "svgf_dual",
        "online_kpn_reblur",
        "kpcn_wmma",
        "nedo_flux",
        "hash_nvc",
    ] {
        let cu_path = PathBuf::from("kernels").join(format!("{name}.cu"));
        println!("cargo:rerun-if-changed={}", cu_path.display());
        if name == "tlas_trace" || name == "hash_nvc" {
            println!("cargo:rerun-if-changed=kernels/hash_nvc_common.cuh");
        }

        let cubin_path = out_dir.join(format!("{name}.cubin"));
        if let (Ok(cu_m), Ok(cb_m)) = (std::fs::metadata(&cu_path), std::fs::metadata(&cubin_path)) {
            if let (Ok(t_cu), Ok(t_cb)) = (cu_m.modified(), cb_m.modified()) {
                if t_cb >= t_cu && cb_m.len() > 0 {
                    continue;
                }
            }
        }
        let mut cmd = Command::new(&nvcc);
        if let Some(ref cdir) = cl_dir {
            cmd.arg("-ccbin").arg(cdir);
            cmd.arg("-Xcompiler").arg("/Zc:preprocessor");
        }
        cmd.arg("--cubin")
            .arg("-arch")
            .arg(&arch)
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-o")
            .arg(&cubin_path)
            .arg(&cu_path);

        let status = cmd.status().unwrap_or_else(|e| panic!("Failed invoking nvcc ({nvcc:?}): {e}"));
        if !status.success() {
            panic!("nvcc CUBIN compile failed for {name}.cu (exit={status})");
        }
    }
}
