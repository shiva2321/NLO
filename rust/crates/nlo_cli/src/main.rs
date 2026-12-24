//! Standalone native Rust CPU & CUDA CLI benchmark + PPM renderer.

mod render_3d;

use nlo_core::nlom::UfnoWeights;
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{solve_bicgstab, solve_fgmres_cpu};
use nlo_core::transport_cpu::CpuTransport;
use nlo_cuda::{
    CudaEngine, CudaKrylovWorkspace, CudaSceneCache, CudaUfnoCache, CudaUfnoWeights, CudaUfnoWorkspace,
};
use std::env;
use std::fs::File;
use std::io::Write;
use std::path::Path;

fn render_hdr_rgb(engine: &CpuTransport, rad: &[f32], sc: &SceneFields) -> Vec<f32> {
    let hw = sc.height * sc.width;
    let phi = engine.fluence(rad, 3);
    let mut wall_rad = vec![0.0f32; 3 * hw];
    let mut vol_tmp = vec![0.0f32; if sc.phase_g.abs() < 1e-6 { 3 * hw } else { engine.num_dirs * 3 * hw }];
    engine.compute_sources(rad, sc, &mut wall_rad, &mut vol_tmp);

    let mut hdr = vec![0.0f32; hw * 3];
    for p in 0..hw {
        let sol = sc.solid[p];
        for c in 0..3 {
            let idx = c * hw + p;
            let air_h = phi[idx] * (1.0 - sol);
            let wall_h = wall_rad[idx] * sol + (sc.albedo[idx] * 0.06 + 0.04) * sol;
            hdr[p * 3 + c] = air_h + wall_h;
        }
    }
    hdr
}

fn tonemap_and_upscale(hdr: &[f32], w: usize, h: usize, exposure: f32, out_w: usize, out_h: usize) -> Vec<u8> {
    let mut base = vec![0.0f32; w * h * 3];
    for i in 0..(w * h * 3) {
        let v = hdr[i] * exposure;
        base[i] = (v / (1.0 + v)).clamp(0.0, 1.0).powf(1.0 / 2.2);
    }
    if out_w == w && out_h == h {
        return base.into_iter().map(|v| (v * 255.0).round() as u8).collect();
    }
    let mut out = vec![0u8; out_w * out_h * 3];
    for oy in 0..out_h {
        let sy = (((oy as f32) + 0.5) * (h as f32) / (out_h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let dy = sy - (y0 as f32);
        for ox in 0..out_w {
            let sx = (((ox as f32) + 0.5) * (w as f32) / (out_w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let dx = sx - (x0 as f32);
            for c in 0..3 {
                let v00 = base[(y0 * w + x0) * 3 + c];
                let v01 = base[(y0 * w + x1) * 3 + c];
                let v10 = base[(y1 * w + x0) * 3 + c];
                let v11 = base[(y1 * w + x1) * 3 + c];
                let val = (v00 * (1.0 - dx) + v01 * dx) * (1.0 - dy) + (v10 * (1.0 - dx) + v11 * dx) * dy;
                out[(oy * out_w + ox) * 3 + c] = (val.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    out
}

fn crc32_ieee(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(tag, data).to_be_bytes());
}

fn write_png_rgb24(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h {
        raw.push(0u8); // filter type 0 (None)
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }

    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78u8, 0x01u8]);
    let mut pos = 0usize;
    while pos < raw.len() {
        let chunk_len = (raw.len() - pos).min(65535);
        let bfinal = if pos + chunk_len == raw.len() { 1u8 } else { 0u8 };
        let l16 = chunk_len as u16;
        zlib.push(bfinal);
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
    }
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in &raw {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8u8, 2u8, 0u8, 0u8, 0u8]);
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    File::create(path)?.write_all(&png)
}

fn write_image(path: &Path, hdr: &[f32], w: usize, h: usize, exposure: f32) -> std::io::Result<()> {
    let is_png = path.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("png"));
    let scale = if is_png { (512 / h.max(1)).max(1) } else { 1 };
    let (ow, oh) = (w * scale, h * scale);
    let rgb = tonemap_and_upscale(hdr, w, h, exposure, ow, oh);
    if is_png {
        write_png_rgb24(path, ow, oh, &rgb)
    } else {
        let mut f = File::create(path)?;
        writeln!(f, "P6\n{ow} {oh}\n255")?;
        f.write_all(&rgb)
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--vk-live") {
        let scene = args.get(2).map(|s| s.as_str()).unwrap_or("SkinnedArena");
        let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1280);
        let height: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(720);
        let preset_id: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        println!("=== Neural Light Optimizer Zero-Copy CUDA->Vulkan Live Swapchain Viewer ===");
        println!("Keys: 1=PathA_u18  2=PathA_u19  3=PathA_T9  4=PathB_NVC  5=ReBLUR_m17  6=BlindZero  7=NVC_HashOnly | P=PSR G=GGX R=Reset Space=Pause WASD/QE/Arrows");
        render_3d::run_cli_vk_live(scene, width, height, preset_id);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--aaa") {
        let scene = args.get(2).map(|s| s.as_str()).unwrap_or("InstancedColonnade1M");
        let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1280);
        let height: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(720);
        let gi_mode: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);
        let out_png = args.get(6).map(|s| s.as_str());
        println!("=== Neural Light Optimizer AAA TLAS/PBR/WMMA/SplitLobe + Vulkan HW RT CLI ===");
        render_3d::run_cli_aaa(scene, width, height, gi_mode, out_png, write_png_rgb24);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--game") {
        let scene = args.get(2).map(|s| s.as_str()).unwrap_or("ArchVilla");
        let width: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1280);
        let height: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(720);
        let gi_mode: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
        let out_png = args.get(6).map(|s| s.as_str());
        println!("=== Neural Light Optimizer Game-Scale BVH + Hash-NRC + ReSTIR + SVGF CLI ===");
        render_3d::run_cli_game(scene, width, height, gi_mode, out_png, write_png_rgb24);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--mc") {
        let res: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
        let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
        let spp: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
        let out_png = args.get(5).map(|s| s.as_str());
        println!("=== Neural Light Optimizer Native Rust Continuous 3D MC + Online NRC CLI ===");
        render_3d::run_cli_mc(res, steps, spp, out_png, write_png_rgb24);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--3d") {
        let grid: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
        let dirs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(26);
        let nlom3 = args.get(4).map(|s| s.as_str()).filter(|p| Path::new(p).exists());
        let out_png = args.get(5).map(|s| s.as_str());
        println!("=== Neural Light Optimizer Native Rust 3D CLI ===");
        render_3d::run_cli_3d(grid, dirs, nlom3, out_png, write_png_rgb24);
        return;
    }
    let nlom_path = args.get(1).map(|s| s.as_str()).unwrap_or("results/exp_007_ufno_plus/ufno_plus.nlom");
    let preset = args.get(2).map(|s| s.as_str()).unwrap_or("Cornell Box + Fog");
    let h: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let d: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);

    let sc = SceneFields::preset(preset, h, h).expect("Invalid preset");
    let weights = if Path::new(nlom_path).exists() {
        Some(UfnoWeights::from_file(nlom_path).expect("Invalid .nlom"))
    } else {
        None
    };

    println!("=== Neural Light Optimizer Native Rust CLI ===");
    println!("Preset: {preset} ({h}x{h}, D={d}, g={:.2}) | Weights: {:?}", sc.phase_g, weights.as_ref().map(|w| w.num_params()));

    if let Ok(cu) = CudaEngine::new(0) {
        let cu_sc = CudaSceneCache::upload(&cu, &sc, d, 1.0, 0.0).unwrap();
        let mut kw = CudaKrylovWorkspace::new(&cu, d, 3, h, h, 30).unwrap();

        // Warmup
        let _ = kw.solve_fgmres(&cu, &cu_sc, None, 10, Some(1e-3), false).unwrap();

        let r_si = kw.solve_source_iter(&cu, &cu_sc, 100, Some(1e-3)).unwrap();
        let r_aa = kw.solve_anderson(&cu, &cu_sc, 5, 100, Some(1e-3)).unwrap();
        let r_bi = kw.solve_bicgstab(&cu, &cu_sc, 100, Some(1e-3)).unwrap();
        let r_gm = kw.solve_fgmres(&cu, &cu_sc, None, 100, Some(1e-3), false).unwrap();

        println!("[CUDA] SourceIter : {} sw | {:.3} ms | rel={:.2e}", r_si.sweeps, r_si.elapsed_ms, r_si.rel_residual);
        println!("[CUDA] Anderson5  : {} sw | {:.3} ms | rel={:.2e}", r_aa.sweeps, r_aa.elapsed_ms, r_aa.rel_residual);
        println!("[CUDA] BiCGSTAB   : {} sw | {:.3} ms | rel={:.2e}", r_bi.sweeps, r_bi.elapsed_ms, r_bi.rel_residual);
        println!("[CUDA] GMRES      : {} sw | {:.3} ms | rel={:.2e}", r_gm.sweeps, r_gm.elapsed_ms, r_gm.rel_residual);

        let mut final_rad = r_gm.radiance.clone();
        if let Some(ref wts) = weights {
            let cu_wts = CudaUfnoWeights::upload(&cu, wts).unwrap();
            let cu_uc = CudaUfnoCache::prepare(&cu, &cu_sc, &cu_wts).unwrap();
            let mut u_ws = CudaUfnoWorkspace::new(&cu, h, h, 3, &cu_wts).unwrap();
            let _ = kw.solve_fgmres(&cu, &cu_sc, Some((&cu_wts, &cu_uc, &mut u_ws)), 10, Some(1e-3), false).unwrap();
            let r_fg = kw.solve_fgmres(&cu, &cu_sc, Some((&cu_wts, &cu_uc, &mut u_ws)), 100, Some(1e-3), false).unwrap();
            println!("[CUDA] U-FNO+FGMRES: {} sw | {:.3} ms | rel={:.2e}", r_fg.sweeps, r_fg.elapsed_ms, r_fg.rel_residual);
            final_rad = r_fg.radiance;
        }
        if let Some(out_img) = args.get(5) {
            let n_aa = 8usize;
            let mut hdr_acc = vec![0.0f32; h * h * 3];
            let cu_wts_opt = weights.as_ref().map(|w| CudaUfnoWeights::upload(&cu, w).unwrap());
            let mut u_ws_opt = cu_wts_opt.as_ref().map(|cw| CudaUfnoWorkspace::new(&cu, h, h, 3, cw).unwrap());
            for k in 0..n_aa {
                let phase = ((k as f32) * 0.6180339887).fract() * (core::f32::consts::TAU / (d as f32));
                let sc_k = CudaSceneCache::upload(&cu, &sc, d, 1.0, phase).unwrap();
                let sol = if let (Some(cw), Some(uws)) = (cu_wts_opt.as_ref(), u_ws_opt.as_mut()) {
                    let uc = CudaUfnoCache::prepare(&cu, &sc_k, cw).unwrap();
                    kw.solve_fgmres(&cu, &sc_k, Some((cw, &uc, uws)), 100, Some(1e-3), false).unwrap()
                } else {
                    kw.solve_fgmres(&cu, &sc_k, None, 100, Some(1e-3), false).unwrap()
                };
                let mut cpu_k = CpuTransport::new(h, h, d, 1.0);
                cpu_k.set_angle_offset(phase);
                let hk = render_hdr_rgb(&cpu_k, &sol.radiance, &sc);
                for (a, &v) in hdr_acc.iter_mut().zip(hk.iter()) {
                    *a += v / (n_aa as f32);
                }
            }
            let _ = &final_rad;
            write_image(Path::new(out_img), &hdr_acc, h, h, 1.2).expect("Image write failed");
            println!("Wrote spoke-free upscaled image render to {out_img}");
        }
    } else {
        let cpu_eng = CpuTransport::new(h, h, d, 1.0);
        let r_bi = solve_bicgstab(&cpu_eng, &sc, 100, Some(1e-3));
        let r_fg = solve_fgmres_cpu(&cpu_eng, &sc, weights.as_ref(), 100, Some(1e-3), 30);
        println!("[CPU] BiCGSTAB    : {} sw | {:.3} ms | rel={:.2e}", r_bi.sweeps, r_bi.elapsed_ms, r_bi.rel_residual);
        println!("[CPU] FGMRES/UFNO : {} sw | {:.3} ms | rel={:.2e}", r_fg.sweeps, r_fg.elapsed_ms, r_fg.rel_residual);
    }
}
