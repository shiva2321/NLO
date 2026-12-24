//! 3D Global Illumination multi-slice + volumetric camera PNG renderer for `nlo_cli --3d`.

use nlo_core::bvh_mesh::{generate_game_scene, GameMeshScene, GameSceneFamily};
use nlo_core::mc_3d::{render_mc_3d_cpu, McCamera3D, McScene3D};
use nlo_core::nlom3::Ufno3dWeights;
use nlo_core::transport_3d::{CpuTransport3D, SceneFields3D};
use nlo_core::ufno_3d_cpu::solve_fgmres_3d_cpu;
use nlo_cuda::cuda_3d::{
    Cuda3dKernels, CudaKrylov3dWorkspace, CudaScene3dCache, CudaUfno3dCache, CudaUfno3dWeights,
    CudaUfno3dWorkspace,
};
use nlo_cuda::cuda_game_gi::{CudaBvhScene, CudaGameGiKernels, CudaGameGiWorkspace, GameGiConfig};
use nlo_cuda::cuda_mc::{CudaMcNrcKernels, CudaMcScene, CudaNrcWorkspace};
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

fn sample_solid_radiance(hdr_vol: &[f32], solid: &[f32], dz: usize, h: usize, w: usize, pz: f32, py: f32, px: f32) -> [f32; 3] {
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
    let wz = [1.0 - (cz - z0 as f32), cz - z0 as f32];
    let wy = [1.0 - (cy - y0 as f32), cy - y0 as f32];
    let wx = [1.0 - (cx - x0 as f32), cx - x0 as f32];
    let zs = [z0, z1];
    let ys = [y0, y1];
    let xs = [x0, x1];

    let mut num = [0.0f32; 3];
    let mut den = 0.0f32;
    for dz_i in 0..2 {
        for dy_i in 0..2 {
            for dx_i in 0..2 {
                let w_ijk = wx[dx_i] * wy[dy_i] * wz[dz_i];
                let idx = zs[dz_i] * hw + ys[dy_i] * w + xs[dx_i];
                let sw = w_ijk * solid[idx];
                if sw > 0.0 {
                    den += sw;
                    for c in 0..3 {
                        num[c] += sw * hdr_vol[c * vox + idx];
                    }
                }
            }
        }
    }
    if den > 1e-6 {
        let inv = 1.0 / den;
        [num[0] * inv, num[1] * inv, num[2] * inv]
    } else {
        [
            sample_trilinear_c(hdr_vol, 0, dz, h, w, pz, py, px),
            sample_trilinear_c(hdr_vol, 1, dz, h, w, pz, py, px),
            sample_trilinear_c(hdr_vol, 2, dz, h, w, pz, py, px),
        ]
    }
}

fn tonemap_aces(r: f32, g: f32, b: f32, exposure: f32) -> [u8; 3] {
    let map = |v: f32| -> u8 {
        let x = (v * exposure).max(0.0);
        let num = x * (2.51 * x + 0.03);
        let den = (x * (2.43 * x + 0.59) + 0.14).max(1e-6);
        let aces = (num / den).clamp(0.0, 1.0);
        (aces.powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    };
    [map(r), map(g), map(b)]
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
        let r_bi = kw.solve_bicgstab_ext(&cu, &k3d, &sc0, None, 60, Some(1e-3), None).unwrap();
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

        // Bottom-Right Panel: Smooth trilinear + 2x2 supersampled volumetric camera raymarch with iso-surface refinement
        let (cz0, cy0, cx0) = (2.25f32, grid as f32 * 0.44, grid as f32 * 0.5);
        let jitters = [(-0.25f32, -0.25f32), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)];
        let dt = 0.22f32;
        let steps = (grid * 7) as usize;
        for py in 0..pan {
            for px in 0..pan {
                let mut acc_pix = [0.0f32; 3];
                for &(jy, jx) in &jitters {
                    let ny = (py as f32 + 0.5 + jy) / (pan as f32) * 2.0 - 1.0;
                    let nx = (px as f32 + 0.5 + jx) / (pan as f32) * 2.0 - 1.0;
                    let rx = nx * 0.78;
                    let ry = ny * 0.78;
                    let rz = 1.0f32;
                    let inv_len = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
                    let (dx, dy, dz) = (rx * inv_len, ry * inv_len, rz * inv_len);
                    let mut tr = 1.0f32;
                    let mut acc = [0.0f32; 3];
                    let mut t_prev = 0.0f32;
                    for s in 1..=steps {
                        let t = (s as f32) * dt;
                        let qz = cz0 + t * dz;
                        let qy = cy0 + t * dy;
                        let qx = cx0 + t * dx;
                        if qx < 0.0 || qx >= (grid - 1) as f32 || qy < 0.0 || qy >= (grid - 1) as f32 || qz >= (grid - 1) as f32 {
                            break;
                        }
                        let sol_val = sample_trilinear_c(&sc.solid, 0, grid, grid, grid, qz, qy, qx);
                        if sol_val >= 0.5 {
                            let (mut lo, mut hi) = (t_prev, t);
                            for _ in 0..6 {
                                let mid_t = 0.5 * (lo + hi);
                                let sm = sample_trilinear_c(
                                    &sc.solid,
                                    0,
                                    grid,
                                    grid,
                                    grid,
                                    cz0 + mid_t * dz,
                                    cy0 + mid_t * dy,
                                    cx0 + mid_t * dx,
                                );
                                if sm >= 0.5 {
                                    hi = mid_t;
                                } else {
                                    lo = mid_t;
                                }
                            }
                            let hz = cz0 + hi * dz;
                            let hy = cy0 + hi * dy;
                            let hx = cx0 + hi * dx;
                            let rad_s = sample_solid_radiance(&hdr_acc, &sc.solid, grid, grid, grid, hz, hy, hx);
                            for c in 0..3 {
                                acc[c] += tr * rad_s[c];
                            }
                            break;
                        } else {
                            let sig = sample_trilinear_c(&sc.sigma_a, 0, grid, grid, grid, qz, qy, qx)
                                + sample_trilinear_c(&sc.sigma_s, 0, grid, grid, grid, qz, qy, qx);
                            let ext = 0.006 + 0.35 * sig.max(0.0);
                            let alpha = 1.0 - (-dt * ext).exp();
                            for c in 0..3 {
                                let phi_v = sample_trilinear_c(&phi_acc, c, grid, grid, grid, qz, qy, qx);
                                acc[c] += tr * phi_v * (0.25 + 1.8 * sig.max(0.0)) * alpha;
                            }
                            tr *= 1.0 - alpha;
                            if tr < 1e-3 {
                                break;
                            }
                        }
                        t_prev = t;
                    }
                    for c in 0..3 {
                        acc_pix[c] += 0.25 * acc[c];
                    }
                }
                put_px(&mut rgb, pan + py, pan + px, tonemap_rgb(acc_pix[0], acc_pix[1], acc_pix[2], exp));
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
        println!("Wrote 512x512 3D multi-slice + smooth volumetric camera PNG to {png_path}");
    }
}

pub fn run_cli_mc(
    res: usize,
    online_steps: usize,
    spp: usize,
    out_png: Option<&str>,
    write_png_fn: fn(&Path, usize, usize, &[u8]) -> std::io::Result<()>,
) {
    let sc = McScene3D::cornell_continuous(true);
    let cam = McCamera3D {
        pos: [0.10, 0.01, -0.92],
        look_at: [0.0, -0.02, 0.25],
        ..McCamera3D::default_cornell()
    };
    let aspect = 1.0f32;
    let mse_of = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x as f64) - (y as f64);
                d * d
            })
            .sum::<f64>()
            / (a.len().max(1) as f64)
    };

    if let Ok(cu) = CudaEngine::new(0) {
        let kmc = CudaMcNrcKernels::new(&cu).unwrap();
        let cu_sc = CudaMcScene::upload(&cu, &sc).unwrap();
        let mut ws = CudaNrcWorkspace::new(&cu, 2048, res, res, 42).unwrap();
        let _ = ws.step_online_n(&cu, &kmc, &cu_sc, &cam, aspect, 4, 2048, 0.012, 0.005, 1e-4, 0.92, 1, false, true, true).unwrap();
        ws.reset(&cu, 101, -4.0).unwrap();

        let ref_res = ws.render_pure_mc(&cu, &kmc, &cu_sc, &cam, res, res, 256, 12, 9999).unwrap();
        let tr_ms = ws.step_online_n(&cu, &kmc, &cu_sc, &cam, aspect, online_steps, 2048, 0.014, 0.005, 1e-4, 0.92, 5000, false, true, true).unwrap();
        let nrc_res = ws.render_with_nrc(&cu, &kmc, &cu_sc, &cam, res, res, spp, 0, 777, false, true).unwrap();
        let mc_res = ws.render_pure_mc(&cu, &kmc, &cu_sc, &cam, res, res, spp, 12, 777).unwrap();

        let nrc_mse = mse_of(&nrc_res.hdr, &ref_res.hdr);
        let mc_mse = mse_of(&mc_res.hdr, &ref_res.hdr);
        println!(
            "[CUDA MC+NRC {res}x{res}] Online ({online_steps} steps = {tr_ms:.2} ms) + Render ({spp}spp = {:.2} ms) | MSE={nrc_mse:.5} vs PureMC {spp}spp ({:.2} ms) MSE={mc_mse:.5}",
            nrc_res.elapsed_ms, mc_res.elapsed_ms
        );

        if let Some(path) = out_png {
            let full_w = res * 3;
            let mut rgb = vec![0u8; full_w * res * 3];
            let panels = [&mc_res.hdr, &nrc_res.hdr, &ref_res.hdr];
            for (pi, phdr) in panels.iter().enumerate() {
                for y in 0..res {
                    for x in 0..res {
                        let sidx = (y * res + x) * 3;
                        let didx = (y * full_w + pi * res + x) * 3;
                        let col = tonemap_aces(phdr[sidx], phdr[sidx + 1], phdr[sidx + 2], 1.1);
                        rgb[didx] = col[0];
                        rgb[didx + 1] = col[1];
                        rgb[didx + 2] = col[2];
                    }
                }
            }
            write_png_fn(Path::new(path), full_w, res, &rgb).expect("MC PNG write failed");
            println!("Wrote 3-panel PureMC / Online NRC / Reference showcase PNG to {path}");
        }
    } else {
        let cpu_res = render_mc_3d_cpu(&sc, &cam, res.min(128), res.min(128), spp.max(4), 8, 42);
        println!("[CPU MC fallback {}x{}] {spp}spp in {:.2} ms", cpu_res.width, cpu_res.height, cpu_res.elapsed_ms);
    }
}

pub fn run_cli_game(
    scene_or_obj: &str,
    width: usize,
    height: usize,
    gi_mode: usize,
    out_png: Option<&str>,
    write_png_fn: fn(&Path, usize, usize, &[u8]) -> std::io::Result<()>,
) {
    let sc = if let Some(fam) = GameSceneFamily::from_name(scene_or_obj) {
        generate_game_scene(9500, fam)
    } else {
        GameMeshScene::from_obj_file(Path::new(scene_or_obj)).expect("Invalid scene preset or .obj path")
    };
    let cam_fin = McCamera3D {
        pos: [sc.default_cam_pos[0] + 0.14, sc.default_cam_pos[1], sc.default_cam_pos[2] + 0.08],
        look_at: sc.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: sc.default_fov_deg,
    };

    let cu = CudaEngine::new(0).expect("CUDA GPU required for nlo_cli --game");
    let k_gi = CudaGameGiKernels::new(&cu).unwrap();
    let k_mc = CudaMcNrcKernels::new(&cu).unwrap();
    let (cu_sc, _) = CudaBvhScene::from_scene(&cu, &sc).unwrap();
    let mut ws = CudaGameGiWorkspace::new(&cu, 2048, width.max(64), height.max(64), 42).unwrap();

    let cfg = GameGiConfig { gi_mode: gi_mode.min(1), train_steps: 3, profile_stages: false, ..GameGiConfig::default() };
    let mut gi_res = None;
    for f in 0..16 {
        let fr = (f as f32) / 15.0;
        let cf = McCamera3D {
            pos: [sc.default_cam_pos[0] + 0.14 * fr, sc.default_cam_pos[1], sc.default_cam_pos[2] + 0.08 * fr],
            ..cam_fin
        };
        gi_res = Some(ws.render_frame(&cu, &k_gi, &k_mc, &cu_sc, &cf, width, height, &cfg, 5000 + f as u64).unwrap());
    }
    let last_gi = gi_res.unwrap();
    let (mc1_hdr, mc1_ms) = ws.render_pure_mc(&cu, &k_gi, &cu_sc, &cam_fin, width, height, 1, 10, 777).unwrap();
    let (ref_hdr, ref_ms) = ws.render_pure_mc(&cu, &k_gi, &cu_sc, &cam_fin, width, height, 128, 10, 9999).unwrap();

    let mse_of = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| ((x as f64) - (y as f64)).powi(2)).sum::<f64>() / (a.len().max(1) as f64)
    };
    let gi_mse = mse_of(&last_gi.hdr, &ref_hdr);
    let mc_mse = mse_of(&mc1_hdr, &ref_hdr);
    let tag = if cfg.gi_mode == 0 { "ZeroInd" } else { "Hyb1B" };
    println!(
        "[CUDA GameGI {scene_or_obj} {} tris / {} emits | {width}x{height} {tag}] MSE={gi_mse:.5} ({:.2} ms/f, {:.1} FPS) vs PureMC 1spp MSE={mc_mse:.5} ({mc1_ms:.2} ms) | Ref128={ref_ms:.0}ms",
        sc.tris.len(), cu_sc.num_emissives, last_gi.total_ms, 1000.0 / last_gi.total_ms.max(0.1)
    );

    if let Some(path) = out_png {
        let full_w = width * 3;
        let mut rgb = vec![0u8; full_w * height * 3];
        for (pi, phdr) in [&mc1_hdr, &last_gi.hdr, &ref_hdr].iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let sidx = (y * width + x) * 3;
                    let didx = (y * full_w + pi * width + x) * 3;
                    let col = tonemap_aces(phdr[sidx], phdr[sidx + 1], phdr[sidx + 2], 1.0);
                    rgb[didx] = col[0];
                    rgb[didx + 1] = col[1];
                    rgb[didx + 2] = col[2];
                }
            }
        }
        write_png_fn(Path::new(path), full_w, height, &rgb).expect("GameGI PNG write failed");
        println!("Wrote 3-panel PureMC_1spp / GameGI_{tag} / Ref128 comparison PNG to {path}");
    }
}

pub fn run_cli_aaa(
    scene_name: &str,
    width: usize,
    height: usize,
    gi_mode: usize,
    out_png: Option<&str>,
    write_png_fn: fn(&Path, usize, usize, &[u8]) -> std::io::Result<()>,
) {
    use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
    use nlo_cuda::cuda_aaa_gi::{AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};

    let fam = AaaSceneFamily::from_name(scene_name).unwrap_or(AaaSceneFamily::InstancedColonnade1M);
    let mut sc = TlasScene::generate(fam, 11000);
    let cam = McCamera3D {
        pos: sc.default_cam_pos,
        look_at: sc.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: sc.default_fov_deg,
    };

    let cu = CudaEngine::new(0).expect("CUDA GPU required for nlo_cli --aaa");
    let kernels = CudaAaaGiKernels::new(&cu).unwrap();
    let mut ws = CudaAaaGiWorkspace::new(&cu, &kernels, &sc, width, height, 42).unwrap();

    let mut cfg = AaaGiConfig::default();
    cfg.gi_mode = gi_mode.min(19);
    cfg.profile_stages = true;

    let mut last = None;
    for f in 0..20 {
        if fam == AaaSceneFamily::SkinnedArena {
            sc.animate(f as f32 * 0.05);
            ws.upload_dynamic_scene(&cu, &sc).unwrap();
        }
        last = Some(ws.render_frame_ex(&cu, &kernels, &cam, cfg, 7000 + f, 0, f == 19).unwrap());
    }
    let r = last.unwrap();
    let (mc1, mc1_ms) = ws.render_pure_mc(&cu, &kernels, &cam, 1, 6, true, 777).unwrap();
    let (ref_hdr, ref_ms) = ws.render_pure_mc(&cu, &kernels, &cam, 128, 6, true, 9999).unwrap();

    let mse_tm = |a: &[f32], b: &[f32]| -> f64 {
        let tm = |v: f32| { let x = v.max(0.0) as f64; x / (1.0 + x) };
        a.iter().zip(b.iter()).map(|(&x, &y)| (tm(x) - tm(y)).powi(2)).sum::<f64>() / a.len().max(1) as f64
    };
    let tag = match cfg.gi_mode {
        0 => "ZeroInd",
        1 => "Hyb1B",
        2 => "SplitLobe",
        3 => "ReSTIR_GI",
        4 => "NbsrfAdaptive",
        5 => "NbsrfFullSpec",
        6 => "CvNbsrfPcss",
        7 => "NbsrfV3",
        8 => "NbsrfV4",
        9 => "NbsrfV35Hybrid",
        10 => "NbsrfV5NeuralFirst",
        11 => "MullerNRC_SVGF",
        12 => "PureNeural_Online",
        13 => "OfflineGen_ZeroShot",
        _ => "OfflineGen_OnlineAdapt",
    };
    println!(
        "[CUDA AAA {scene_name} | {} eff tris ({} uniq) / {} emits | {width}x{height} {tag}] tmMSE={:.5} ({:.2} ms/f, {:.1} FPS | gbuf={:.2} restir={:.2} train={:.2} eval={:.2} svgf={:.2}) vs PureMC1={:.5} ({mc1_ms:.2} ms) | Ref128={ref_ms:.0}ms",
        ws.effective_instanced_tris, ws.unique_blas_tris, ws.num_emissives,
        mse_tm(&r.hdr, &ref_hdr), r.total_ms, 1000.0 / r.total_ms.max(0.1),
        r.gbuf_ms, r.restir_ms, r.nrc_train_ms, r.nrc_eval_ms, r.svgf_ms, mse_tm(&mc1, &ref_hdr),
    );

    if let Ok(hw) = nlo_vk::bench_vk_hw_rt_scene(&sc, &cam, width, height, 8) {
        println!(
            "[Vulkan HW RT {} | {} eff tris] AS_build={:.2}ms | HW_prim={:.2}ms | HW_prim+shadow={:.2}ms",
            hw.gpu_name, hw.effective_instanced_tris, hw.as_build_ms, hw.primary_only_gpu_ms, hw.primary_plus_shadow_gpu_ms
        );
    }

    if let Some(path) = out_png {
        let full_w = width * 3;
        let mut rgb = vec![0u8; full_w * height * 3];
        for (pi, phdr) in [&mc1, &r.hdr, &ref_hdr].iter().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    let sidx = (y * width + x) * 3;
                    let didx = (y * full_w + pi * width + x) * 3;
                    let col = tonemap_aces(phdr[sidx], phdr[sidx + 1], phdr[sidx + 2], 1.0);
                    rgb[didx] = col[0];
                    rgb[didx + 1] = col[1];
                    rgb[didx + 2] = col[2];
                }
            }
        }
        write_png_fn(Path::new(path), full_w, height, &rgb).expect("AAA PNG write failed");
        println!("Wrote 3-panel PureMC_1spp / AAA_{tag} / Ref128 PNG to {path}");
    }
}

pub fn run_cli_vk_live(scene_name: &str, width: usize, height: usize, preset_id: usize) {
    use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
    let sc = if scene_name.to_ascii_lowercase().ends_with(".obj") {
        TlasScene::from_obj_file(std::path::Path::new(scene_name))
            .unwrap_or_else(|e| panic!("Failed loading OBJ {scene_name}: {e}"))
    } else {
        let fam = AaaSceneFamily::from_name(scene_name).unwrap_or(AaaSceneFamily::SkinnedArena);
        TlasScene::generate(fam, 11000)
    };
    nlo_vk::run_live_swapchain_viewer(sc, width, height, preset_id).expect("Vulkan live viewer failed");
}
