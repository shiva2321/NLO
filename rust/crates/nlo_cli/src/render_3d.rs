//! 3D Global Illumination multi-slice + volumetric camera PNG renderer for `nlo_cli --3d`.

use nlo_core::nlom3::Ufno3dWeights;
use nlo_core::transport_3d::{CpuTransport3D, SceneFields3D};
use nlo_core::ufno_3d_cpu::solve_fgmres_3d_cpu;
use nlo_cuda::cuda_3d::{
    Cuda3dKernels, CudaKrylov3dWorkspace, CudaScene3dCache, CudaUfno3dCache, CudaUfno3dWeights,
    CudaUfno3dWorkspace,
};
use nlo_cuda::CudaEngine;
use std::path::Path;

fn sample_trilinear_c(vol: &[f32], c: usize, dz: usize, h: usize, w: usize, pz: f32, py: f32, px: f32) -> f32 {
    let vox = dz * h * w;
    let hw = h * w;
    let cz = pz.clamp(0.0, (dz - 1) as f32);
    let cy = py.clamp(0.0, (h - 1) as f32);
    let cx = px.clamp(0.0, (w - 1) as f32);
    let z0 = cz.floor() as usize;
    let y0 = cy.floor() as usize;
    let x0 = cx.floor() as usize;
    let z1 = (z0 + 1).min(dz - 1);
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let tz = cz - z0 as f32;
    let ty = cy - y0 as f32;
    let tx = cx - x0 as f32;
    let off = c * vox;
    let at = |zz: usize, yy: usize, xx: usize| vol[off + zz * hw + yy * w + xx];
    let c00 = at(z0, y0, x0) * (1.0 - tx) + at(z0, y0, x1) * tx;
    let c01 = at(z0, y1, x0) * (1.0 - tx) + at(z0, y1, x1) * tx;
    let c10 = at(z1, y0, x0) * (1.0 - tx) + at(z1, y0, x1) * tx;
    let c11 = at(z1, y1, x0) * (1.0 - tx) + at(z1, y1, x1) * tx;
    (c00 * (1.0 - ty) + c01 * ty) * (1.0 - tz) + (c10 * (1.0 - ty) + c11 * ty) * tz
}

fn tonemap_rgb(r: f32, g: f32, b: f32, exposure: f32) -> [u8; 3] {
    let map = |v: f32| -> u8 {
        let h = (v * exposure).max(0.0);
        let ldr = h / (1.0 + h);
        (ldr.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
    };
    [map(r), map(g), map(b)]
}

fn compute_hdr_voxel_colors(sc: &SceneFields3D, rad: &[f32], num_dirs: usize, theta_off: f32) -> (Vec<f32>, Vec<f32>) {
    let (dz, h, w, c_n) = (sc.depth, sc.height, sc.width, sc.channels);
    let vox = dz * h * w;
    let mut eng = CpuTransport3D::new(dz, h, w, num_dirs, 1.0);
    if theta_off.abs() > 0.0 {
        eng.set_angle_offset(theta_off);
    }
    let phi = eng.fluence(rad, c_n);
    let d_src = if sc.phase_g.abs() < 1e-6 { 1 } else { num_dirs };
    let mut wall_rad = vec![0.0f32; c_n * vox];
    let mut vol_src = vec![0.0f32; d_src * c_n * vox];
    eng.compute_sources(rad, sc, &mut wall_rad, &mut vol_src);

    let mut hdr_vox = vec![0.0f32; 3 * vox];
    for c in 0..3 {
        let src_c = c.min(c_n - 1);
        for p in 0..vox {
            let sol = sc.solid[p];
            let air = phi[src_c * vox + p] * (1.0 - sol);
            let wall = (wall_rad[src_c * vox + p] + (sc.albedo[src_c * vox + p] * 0.06 + 0.04)) * sol;
            hdr_vox[c * vox + p] = air + wall;
        }
    }
    (hdr_vox, phi)
}

pub fn run_cli_3d(
    grid: usize,
    num_dirs: usize,
    nlom3_path: Option<&str>,
    out_png: Option<&str>,
    write_png_fn: fn(&Path, usize, usize, &[u8]) -> std::io::Result<()>,
) {
    let sc = SceneFields3D::preset_cornell_3d(grid, grid, grid);
    let weights = nlom3_path.map(|p| Ufno3dWeights::from_file(p).expect("Failed reading .nlom3 weights"));
    println!("Loaded 3D scene: Cornell3D+Fog ({grid}^3 D={num_dirs})");
    if let Some(ref w) = weights {
        println!("Loaded .nlom3 model: bw={} modes={} params={}", w.base_width, w.modes, w.num_params());
    }

    let vox = sc.vox();
    let mut hdr_acc = vec![0.0f32; 3 * vox];
    let mut phi_acc = vec![0.0f32; 3 * vox];
    let n_aa = 4usize;

    if let Ok(cu) = CudaEngine::new(0) {
        let k3d = Cuda3dKernels::new(&cu).expect("Failed loading 3D CUBINs");
        let cu_wts_opt = weights.as_ref().map(|w| CudaUfno3dWeights::upload(&cu, w).unwrap());
        let mut kw = CudaKrylov3dWorkspace::new(&cu, num_dirs, 3, grid, grid, grid, 24).unwrap();
        let mut uws_opt = cu_wts_opt.as_ref().map(|cw| CudaUfno3dWorkspace::new(&cu, grid, grid, grid, 3, cw).unwrap());

        // Warmup & single-pass metrics on primary phase
        let sc0 = CudaScene3dCache::upload(&cu, &k3d, &sc, num_dirs, 1.0, 0.0).unwrap();
        let r_si = kw.solve_source_iter(&cu, &k3d, &sc0, 60, Some(1e-3)).unwrap();
        let r_bi = kw.solve_bicgstab_ext(&cu, &k3d, &sc0, 60, Some(1e-3), None).unwrap();
        let r_gm = kw.solve_fgmres_ext(&cu, &k3d, &sc0, None, None, 60, Some(1e-3), None).unwrap();
        println!("[CUDA 3D] SourceIter  : {} sw | {:.3} ms | rel={:.2e}", r_si.sweeps, r_si.elapsed_ms, r_si.rel_residual);
        println!("[CUDA 3D] BiCGSTAB    : {} sw | {:.3} ms | rel={:.2e}", r_bi.sweeps, r_bi.elapsed_ms, r_bi.rel_residual);
        println!("[CUDA 3D] GMRES       : {} sw | {:.3} ms | rel={:.2e}", r_gm.sweeps, r_gm.elapsed_ms, r_gm.rel_residual);
        if let (Some(cw), Some(uws)) = (cu_wts_opt.as_ref(), uws_opt.as_mut()) {
            let uc = CudaUfno3dCache::prepare(&cu, &k3d, &sc0, cw).unwrap();
            let _ = kw.solve_fgmres_ext(&cu, &k3d, &sc0, Some((cw, &uc, uws)), None, 10, Some(1e-3), None).unwrap();
            let r_fg = kw.solve_fgmres_ext(&cu, &k3d, &sc0, Some((cw, &uc, uws)), None, 60, Some(1e-3), None).unwrap();
            println!("[CUDA 3D] U-FNO+FGMRES: {} sw | {:.3} ms | rel={:.2e}", r_fg.sweeps, r_fg.elapsed_ms, r_fg.rel_residual);
            let r_os = kw.solve_fgmres_ext(&cu, &k3d, &sc0, Some((cw, &uc, uws)), Some(1), 60, Some(1e-3), None).unwrap();
            println!("[CUDA 3D] 1Shot+GMRES : {} sw | {:.3} ms | rel={:.2e}", r_os.sweeps, r_os.elapsed_ms, r_os.rel_residual);
        }

        if out_png.is_some() {
            for k in 0..n_aa {
                let phase = ((k as f32) * 0.6180339887).fract() * (core::f32::consts::TAU / (num_dirs as f32));
                let sc_k = CudaScene3dCache::upload(&cu, &k3d, &sc, num_dirs, 1.0, phase).unwrap();
                let sol = if let (Some(cw), Some(uws)) = (cu_wts_opt.as_ref(), uws_opt.as_mut()) {
                    let uc = CudaUfno3dCache::prepare(&cu, &k3d, &sc_k, cw).unwrap();
                    kw.solve_fgmres_ext(&cu, &k3d, &sc_k, Some((cw, &uc, uws)), None, 60, Some(1e-3), None).unwrap()
                } else {
                    kw.solve_fgmres_ext(&cu, &k3d, &sc_k, None, None, 60, Some(1e-3), None).unwrap()
                };
                let (hv, ph) = compute_hdr_voxel_colors(&sc, &sol.radiance, num_dirs, phase);
                for (a, &v) in hdr_acc.iter_mut().zip(hv.iter()) { *a += v / (n_aa as f32); }
                for (a, &v) in phi_acc.iter_mut().zip(ph.iter()) { *a += v / (n_aa as f32); }
            }
        }
    } else {
        let cpu = CpuTransport3D::new(grid, grid, grid, num_dirs, 1.0);
        let r_fg = solve_fgmres_3d_cpu(&cpu, &sc, weights.as_ref(), 40, Some(1e-3), 24);
        println!("[CPU 3D] FGMRES/UFNO: {} sw | {:.3} ms | rel={:.2e}", r_fg.sweeps, r_fg.elapsed_ms, r_fg.rel_residual);
        if out_png.is_some() {
            let (hv, ph) = compute_hdr_voxel_colors(&sc, &r_fg.radiance, num_dirs, 0.0);
            hdr_acc = hv;
            phi_acc = ph;
        }
    }

    if let Some(png_path) = out_png {
        // Render 512x512 2x2 showcase: 3 orthogonal slices (256x256 each) + 1 true 3D volumetric perspective view (256x256)
        let pan = 256usize;
        let full = pan * 2;
        let mut rgb = vec![0u8; full * full * 3];
        let exp = 1.25f32;
        let mid = grid / 2;
        let hw = grid * grid;

        let put_px = |buf: &mut [u8], py: usize, px: usize, col: [u8; 3]| {
            let idx = (py * full + px) * 3;
            buf[idx] = col[0];
            buf[idx + 1] = col[1];
            buf[idx + 2] = col[2];
        };

        // Sample bilinear orthogonal slice helper into a 256x256 panel
        let mut fill_slice = |oy: usize, ox: usize, mode: usize| {
            for py in 0..pan {
                let fy = ((py as f32 + 0.5) / pan as f32) * (grid as f32) - 0.5;
                for px in 0..pan {
                    let fx = ((px as f32 + 0.5) / pan as f32) * (grid as f32) - 0.5;
                    let (pz, ppy, ppx) = match mode {
                        0 => (mid as f32, fy, fx), // XY mid-Z
                        1 => (fx, fy, mid as f32), // ZY mid-X
                        _ => (fy, mid as f32, fx), // ZX mid-Y
                    };
                    let r = sample_trilinear_c(&hdr_acc, 0, grid, grid, grid, pz, ppy, ppx);
                    let g = sample_trilinear_c(&hdr_acc, 1, grid, grid, grid, pz, ppy, ppx);
                    let b = sample_trilinear_c(&hdr_acc, 2, grid, grid, grid, pz, ppy, ppx);
                    put_px(&mut rgb, oy + py, ox + px, tonemap_rgb(r, g, b, exp));
                }
            }
        };

        fill_slice(0, 0, 0);
        fill_slice(0, pan, 1);
        fill_slice(pan, 0, 2);

        // Bottom-Right Panel: True 3D perspective volumetric camera ray march into open Cornell 3D room
        let (cz0, cy0, cx0) = (2.15f32, grid as f32 * 0.44, grid as f32 * 0.5);
        for py in 0..pan {
            let ny = (py as f32 + 0.5) / (pan as f32) * 2.0 - 1.0;
            for px in 0..pan {
                let nx = (px as f32 + 0.5) / (pan as f32) * 2.0 - 1.0;
                let rx = nx * 0.78;
                let ry = ny * 0.78;
                let rz = 1.0f32;
                let inv_len = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
                let (dx, dy, dz) = (rx * inv_len, ry * inv_len, rz * inv_len);
                let mut tr = 1.0f32;
                let mut acc = [0.0f32; 3];
                let dt = 0.25f32;
                let steps = (grid * 6) as usize;
                for s in 1..=steps {
                    let t = (s as f32) * dt;
                    let qz = cz0 + t * dz;
                    let qy = cy0 + t * dy;
                    let qx = cx0 + t * dx;
                    if qx < 0.0 || qx >= grid as f32 || qy < 0.0 || qy >= grid as f32 || qz >= grid as f32 {
                        break;
                    }
                    let iz = qz as usize;
                    let iy = qy as usize;
                    let ix = qx as usize;
                    let p = iz * hw + iy * grid + ix;
                    if sc.solid[p] > 0.5 {
                        for c in 0..3 {
                            acc[c] += tr * sample_trilinear_c(&hdr_acc, c, grid, grid, grid, qz, qy, qx);
                        }
                        break;
                    } else {
                        let sig = sc.sigma_a[p] + sc.sigma_s[p];
                        let ext = 0.008 + 0.35 * sig;
                        let alpha = 1.0 - (-dt * ext).exp();
                        for c in 0..3 {
                            let phi_v = sample_trilinear_c(&phi_acc, c, grid, grid, grid, qz, qy, qx);
                            acc[c] += tr * phi_v * (0.25 + 1.8 * sig) * alpha;
                        }
                        tr *= 1.0 - alpha;
                        if tr < 1e-3 {
                            break;
                        }
                    }
                }
                put_px(&mut rgb, pan + py, pan + px, tonemap_rgb(acc[0], acc[1], acc[2], exp));
            }
        }

        // Crisp 2px dark divider crosshair between the 4 panels
        for i in 0..full {
            for k in [pan - 1, pan] {
                put_px(&mut rgb, k, i, [24, 24, 28]);
                put_px(&mut rgb, i, k, [24, 24, 28]);
            }
        }

        write_png_fn(Path::new(png_path), full, full, &rgb).expect("3D PNG write failed");
        println!("Wrote 512x512 3D multi-slice + volumetric camera PNG to {png_path}");
    }
}
