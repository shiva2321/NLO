//! From-scratch zero-allocation CPU 3D Spherical-Harmonic U-FNO (`Neural3DPreconditioner`) + 3D Krylov solvers.

use crate::complex::Complex32;
use crate::fft2d::{Fft3dPlan, Fft3dScratch};
use crate::nlom3::{sh_basis_3d, Ufno3dWeights, NUM_SH_BASIS};
use crate::solvers_cpu::{
    solve_bicgstab_op, solve_fgmres_op, vec_norm, SolveResult, TransportOp,
};
use crate::transport_3d::{CpuTransport3D, SceneFields3D};

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn odd_act(x: f32) -> f32 {
    0.3 * x + 0.7 * x.tanh()
}

/// 3x3x3 zero-padded convolution with optional bias: out[oc, z, y, x].
pub fn conv3x3x3(
    inp: &[f32],
    in_ch: usize,
    dz: usize,
    h: usize,
    w: usize,
    weight: &[f32], // (out_ch, in_ch, 27)
    bias: Option<&[f32]>,
    out: &mut [f32],
    out_ch: usize,
) {
    let hw = h * w;
    let vox = dz * hw;
    for oc in 0..out_ch {
        let bval = bias.map_or(0.0, |b| b[oc]);
        let dst = &mut out[oc * vox..(oc + 1) * vox];
        dst.fill(bval);
        let w_oc = &weight[oc * in_ch * 27..(oc + 1) * in_ch * 27];
        for ic in 0..in_ch {
            let src = &inp[ic * vox..(ic + 1) * vox];
            let k = &w_oc[ic * 27..(ic + 1) * 27];
            // Interior fast loop
            for z in 1..dz.saturating_sub(1) {
                let z0 = (z - 1) * hw;
                let z1 = z * hw;
                let z2 = (z + 1) * hw;
                for y in 1..h.saturating_sub(1) {
                    let ym = (y - 1) * w;
                    let y0 = y * w;
                    let yp = (y + 1) * w;
                    for x in 1..w.saturating_sub(1) {
                        let mut s = 0.0f32;
                        for (kz, z_off) in [(0usize, z0), (1usize, z1), (2usize, z2)] {
                            let ko = kz * 9;
                            s += k[ko] * src[z_off + ym + x - 1]
                                + k[ko + 1] * src[z_off + ym + x]
                                + k[ko + 2] * src[z_off + ym + x + 1]
                                + k[ko + 3] * src[z_off + y0 + x - 1]
                                + k[ko + 4] * src[z_off + y0 + x]
                                + k[ko + 5] * src[z_off + y0 + x + 1]
                                + k[ko + 6] * src[z_off + yp + x - 1]
                                + k[ko + 7] * src[z_off + yp + x]
                                + k[ko + 8] * src[z_off + yp + x + 1];
                        }
                        dst[z1 + y0 + x] += s;
                    }
                }
            }
            // Boundary faces
            for z in 0..dz {
                let z_edge = z == 0 || z + 1 == dz;
                for y in 0..h {
                    let y_edge = y == 0 || y + 1 == h;
                    for x in 0..w {
                        if !z_edge && !y_edge && x > 0 && x + 1 < w {
                            continue;
                        }
                        let mut s = 0.0f32;
                        for kz in 0..3isize {
                            let zz = z as isize + kz - 1;
                            if zz < 0 || zz >= dz as isize {
                                continue;
                            }
                            let zoff = (zz as usize) * hw;
                            for ky in 0..3isize {
                                let yy = y as isize + ky - 1;
                                if yy < 0 || yy >= h as isize {
                                    continue;
                                }
                                let yoff = zoff + (yy as usize) * w;
                                for kx in 0..3isize {
                                    let xx = x as isize + kx - 1;
                                    if xx < 0 || xx >= w as isize {
                                        continue;
                                    }
                                    s += k[(kz as usize) * 9 + (ky as usize) * 3 + (kx as usize)]
                                        * src[yoff + (xx as usize)];
                                }
                            }
                        }
                        dst[z * hw + y * w + x] += s;
                    }
                }
            }
        }
    }
}

pub fn avg_pool3d_2x2x2(
    inp: &[f32],
    ch: usize,
    dz: usize,
    h: usize,
    w: usize,
    out: &mut [f32],
) {
    let dz2 = dz / 2;
    let h2 = h / 2;
    let w2 = w / 2;
    let hw = h * w;
    let hw2 = h2 * w2;
    let vox = dz * hw;
    let vox2 = dz2 * hw2;
    for c in 0..ch {
        let s = &inp[c * vox..(c + 1) * vox];
        let d = &mut out[c * vox2..(c + 1) * vox2];
        for z in 0..dz2 {
            let z0 = (2 * z) * hw;
            let z1 = (2 * z + 1) * hw;
            for y in 0..h2 {
                let y0 = (2 * y) * w;
                let y1 = (2 * y + 1) * w;
                for x in 0..w2 {
                    let x2 = 2 * x;
                    let sum = s[z0 + y0 + x2]
                        + s[z0 + y0 + x2 + 1]
                        + s[z0 + y1 + x2]
                        + s[z0 + y1 + x2 + 1]
                        + s[z1 + y0 + x2]
                        + s[z1 + y0 + x2 + 1]
                        + s[z1 + y1 + x2]
                        + s[z1 + y1 + x2 + 1];
                    d[z * hw2 + y * w2 + x] = 0.125 * sum;
                }
            }
        }
    }
}

pub fn upsample_trilinear_align_false(
    inp: &[f32],
    ch: usize,
    dz_in: usize,
    h_in: usize,
    w_in: usize,
    dz_out: usize,
    h_out: usize,
    w_out: usize,
    out: &mut [f32],
) {
    let hw_in = h_in * w_in;
    let vox_in = dz_in * hw_in;
    let hw_out = h_out * w_out;
    let vox_out = dz_out * hw_out;

    let precompute_axis = |n_in: usize, n_out: usize| -> (Vec<usize>, Vec<usize>, Vec<f32>) {
        let scale = (n_in as f32) / (n_out as f32);
        let max_v = (n_in - 1) as f32;
        let mut i0s = Vec::with_capacity(n_out);
        let mut i1s = Vec::with_capacity(n_out);
        let mut ws = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let s = (((i as f32) + 0.5) * scale - 0.5).clamp(0.0, max_v);
            let i0 = s.floor() as usize;
            let i1 = (i0 + 1).min(n_in - 1);
            i0s.push(i0);
            i1s.push(i1);
            ws.push(s - (i0 as f32));
        }
        (i0s, i1s, ws)
    };

    let (z0s, z1s, wz) = precompute_axis(dz_in, dz_out);
    let (y0s, y1s, wy) = precompute_axis(h_in, h_out);
    let (x0s, x1s, wx) = precompute_axis(w_in, w_out);

    for c in 0..ch {
        let src = &inp[c * vox_in..(c + 1) * vox_in];
        let dst = &mut out[c * vox_out..(c + 1) * vox_out];
        for z in 0..dz_out {
            let za = z0s[z] * hw_in;
            let zb = z1s[z] * hw_in;
            let tz = wz[z];
            let itz = 1.0 - tz;
            for y in 0..h_out {
                let ya = y0s[y] * w_in;
                let yb = y1s[y] * w_in;
                let ty = wy[y];
                let ity = 1.0 - ty;
                let dst_row = &mut dst[z * hw_out + y * w_out..z * hw_out + (y + 1) * w_out];
                for x in 0..w_out {
                    let x0 = x0s[x];
                    let x1 = x1s[x];
                    let tx = wx[x];
                    let c00 = src[za + ya + x0] + (src[za + ya + x1] - src[za + ya + x0]) * tx;
                    let c01 = src[za + yb + x0] + (src[za + yb + x1] - src[za + yb + x0]) * tx;
                    let c0 = c00 * ity + c01 * ty;

                    let c10 = src[zb + ya + x0] + (src[zb + ya + x1] - src[zb + ya + x0]) * tx;
                    let c11 = src[zb + yb + x0] + (src[zb + yb + x1] - src[zb + yb + x0]) * tx;
                    let c1 = c10 * ity + c11 * ty;

                    dst_row[x] = c0 * itz + c1 * tz;
                }
            }
        }
    }
}

pub struct CpuUfno3dCache {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub num_dirs: usize,
    pub phase_g: f32,
    pub hemi_norm_w: Vec<f32>, // (C, D, V)
    pub sig_s_open: Vec<f32>,  // (C, V)
    pub basis: Vec<f32>,       // (9, D)
    pub g0: Vec<f32>,          // (C, w0, V)
    pub g1: Vec<f32>,          // (C, w1, V1)
    pub g2: Vec<f32>,          // (C, w2, V2)
    pub g_dir: Vec<f32>,       // (C, V)
    pub opt_pool: Vec<f32>,    // (C, w2)
}

impl CpuUfno3dCache {
    pub fn prepare(engine: &CpuTransport3D, scene: &SceneFields3D, weights: &Ufno3dWeights) -> Self {
        let (dz, h, w) = (scene.depth, scene.height, scene.width);
        let c_n = scene.channels;
        let d = engine.num_dirs;
        let vox = dz * h * w;
        let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
        let (dz1, h1, w_1) = (dz / 2, h / 2, w / 2);
        let vox1 = dz1 * h1 * w_1;
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let vox2 = dz2 * h2 * w_2;

        let exposed = engine.exposed_mask(&scene.solid);
        let w_dir = 1.0 / (d as f32);
        let mut hn = vec![0.0f32; vox];
        for p in 0..vox {
            let mut sum = 0.0f32;
            for di in 0..d {
                sum += w_dir * exposed[di * vox + p];
            }
            hn[p] = sum.max(1e-6);
        }

        let mut hemi_norm_w = vec![0.0f32; c_n * d * vox];
        let mut sig_s_open = vec![0.0f32; c_n * vox];
        let mut g0 = vec![0.0f32; c_n * w0 * vox];
        let mut g1 = vec![0.0f32; c_n * w1 * vox1];
        let mut g2 = vec![0.0f32; c_n * w2 * vox2];
        let mut g_dir = vec![0.0f32; c_n * vox];
        let mut opt_pool = vec![0.0f32; c_n * w2];

        let mut opt4 = vec![0.0f32; 4 * vox];
        let mut o0 = vec![0.0f32; w0 * vox];
        let mut p0 = vec![0.0f32; w0 * vox1];
        let mut o1 = vec![0.0f32; w1 * vox1];
        let mut p1 = vec![0.0f32; w1 * vox2];
        let mut o2 = vec![0.0f32; w2 * vox2];

        for c in 0..c_n {
            for p in 0..vox {
                let sol = scene.solid[p];
                let idx = c * vox + p;
                let alb = scene.albedo[idx] * sol;
                let ss = scene.sigma_s[idx] * (1.0 - sol);
                let sa = scene.sigma_a[idx] * (1.0 - sol);
                let st = ss + sa;
                sig_s_open[idx] = ss;
                opt4[p] = sol;
                opt4[vox + p] = alb;
                opt4[2 * vox + p] = 1.0 - (-st).exp();
                opt4[3 * vox + p] = (ss / (st + 1e-4)) * (1.0 - sol);
                for di in 0..d {
                    hemi_norm_w[(c * d + di) * vox + p] = (w_dir * exposed[di * vox + p] / hn[p]) * alb;
                }
            }

            conv3x3x3(&opt4, 4, dz, h, w, &weights.opt_e0_w, Some(&weights.opt_e0_b), &mut o0, w0);
            for v in &mut o0 {
                *v = silu(*v);
            }
            for k in 0..(w0 * vox) {
                g0[c * w0 * vox + k] = 2.0 * sigmoid(o0[k]);
            }
            for p in 0..vox {
                let mut acc = weights.opt_gdir_b;
                for k in 0..w0 {
                    acc += weights.opt_gdir_w[k] * o0[k * vox + p];
                }
                g_dir[c * vox + p] = 0.5 * acc.tanh();
            }

            avg_pool3d_2x2x2(&o0, w0, dz, h, w, &mut p0);
            conv3x3x3(&p0, w0, dz1, h1, w_1, &weights.opt_e1_w, Some(&weights.opt_e1_b), &mut o1, w1);
            for v in &mut o1 {
                *v = silu(*v);
            }
            for k in 0..(w1 * vox1) {
                g1[c * w1 * vox1 + k] = 2.0 * sigmoid(o1[k]);
            }

            avg_pool3d_2x2x2(&o1, w1, dz1, h1, w_1, &mut p1);
            conv3x3x3(&p1, w1, dz2, h2, w_2, &weights.opt_e2_w, Some(&weights.opt_e2_b), &mut o2, w2);
            for v in &mut o2 {
                *v = silu(*v);
            }
            for k in 0..(w2 * vox2) {
                g2[c * w2 * vox2 + k] = 2.0 * sigmoid(o2[k]);
            }
            let inv_v2 = 1.0 / (vox2 as f32);
            for k in 0..w2 {
                let sum: f32 = o2[k * vox2..(k + 1) * vox2].iter().sum();
                opt_pool[c * w2 + k] = sum * inv_v2;
            }
        }

        let basis = sh_basis_3d(&engine.dirs);
        Self {
            depth: dz,
            height: h,
            width: w,
            channels: c_n,
            num_dirs: d,
            phase_g: scene.phase_g,
            hemi_norm_w,
            sig_s_open,
            basis,
            g0,
            g1,
            g2,
            g_dir,
            opt_pool,
        }
    }
}

pub struct CpuUfno3dWorkspace {
    fft: Fft3dPlan,
    fft_scratch: Fft3dScratch,
    v_n: Vec<f32>,
    x_in: Vec<f32>,
    e0: Vec<f32>,
    p0: Vec<f32>,
    e1: Vec<f32>,
    p1: Vec<f32>,
    e2: Vec<f32>,
    b2: Vec<f32>,
    in_ft: Vec<Complex32>,
    out_ft: Vec<Complex32>,
    u1_cat: Vec<f32>,
    d1: Vec<f32>,
    u0_cat: Vec<f32>,
    u: Vec<f32>,
    out_harm: Vec<f32>,
}

impl CpuUfno3dWorkspace {
    pub fn new(depth: usize, height: usize, width: usize, num_dirs: usize, weights: &Ufno3dWeights) -> Self {
        let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
        let (dz1, h1, w_1) = (depth / 2, height / 2, width / 2);
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let vox = depth * height * width;
        let vox1 = dz1 * h1 * w_1;
        let vox2 = dz2 * h2 * w_2;
        let fft = Fft3dPlan::new(dz2, h2, w_2);
        let wh2 = fft.w_half;
        Self {
            fft_scratch: Fft3dScratch::new(dz2, h2, w_2),
            fft,
            v_n: vec![0.0; num_dirs * vox],
            x_in: vec![0.0; (NUM_SH_BASIS + 5) * vox],
            e0: vec![0.0; w0 * vox],
            p0: vec![0.0; w0 * vox1],
            e1: vec![0.0; w1 * vox1],
            p1: vec![0.0; w1 * vox2],
            e2: vec![0.0; w2 * vox2],
            b2: vec![0.0; w2 * vox2],
            in_ft: vec![Complex32::ZERO; w2 * dz2 * h2 * wh2],
            out_ft: vec![Complex32::ZERO; w2 * dz2 * h2 * wh2],
            u1_cat: vec![0.0; (w2 + w1) * vox1],
            d1: vec![0.0; w1 * vox1],
            u0_cat: vec![0.0; (w1 + w0) * vox],
            u: vec![0.0; w0 * vox],
            out_harm: vec![0.0; NUM_SH_BASIS * vox],
        }
    }
}

pub fn ufno3d_forward_cpu(
    weights: &Ufno3dWeights,
    v: &[f32], // (D, C, Z, Y, X)
    cache: &CpuUfno3dCache,
    ws: &mut CpuUfno3dWorkspace,
    out: &mut [f32], // (D, C, Z, Y, X)
) {
    let (dz, h, w) = (cache.depth, cache.height, cache.width);
    let vox = dz * h * w;
    let c_n = cache.channels;
    let d = cache.num_dirs;
    let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
    let (dz1, h1, w_1) = (dz / 2, h / 2, w / 2);
    let vox1 = dz1 * h1 * w_1;
    let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
    let vox2 = dz2 * h2 * w_2;
    let wh2 = ws.fft.w_half;
    let ft_vol = dz2 * h2 * wh2;
    let inv_d = 1.0 / (d as f32);
    let dvox = d * vox;

    for c in 0..c_n {
        let mut sq_sum = 0.0f64;
        for di in 0..d {
            let src = &v[(di * c_n + c) * vox..(di * c_n + c + 1) * vox];
            for &val in src {
                let x = val as f64;
                sq_sum += x * x;
            }
        }
        let rms = (sq_sum / (dvox as f64)).sqrt() as f32;
        if rms <= 1e-12 {
            for di in 0..d {
                out[(di * c_n + c) * vox..(di * c_n + c + 1) * vox].fill(0.0);
            }
            continue;
        }
        let inv_rms = 1.0 / rms;
        for di in 0..d {
            let src = &v[(di * c_n + c) * vox..(di * c_n + c + 1) * vox];
            let dst = &mut ws.v_n[di * vox..(di + 1) * vox];
            for p in 0..vox {
                dst[p] = src[p] * inv_rms;
            }
        }

        // SH projection (9) + wb (1) + vb_iso, vb_x, vb_y, vb_z (4) => 14 channels
        ws.x_in.fill(0.0);
        for m in 0..NUM_SH_BASIS {
            let dst = &mut ws.x_in[m * vox..(m + 1) * vox];
            for di in 0..d {
                let coef = cache.basis[m * d + di] * inv_d;
                let src = &ws.v_n[di * vox..(di + 1) * vox];
                for p in 0..vox {
                    dst[p] += coef * src[p];
                }
            }
        }
        let wb_off = NUM_SH_BASIS * vox;
        for di in 0..d {
            let hw_w = &cache.hemi_norm_w[(c * d + di) * vox..(c * d + di + 1) * vox];
            let src = &ws.v_n[di * vox..(di + 1) * vox];
            for p in 0..vox {
                ws.x_in[wb_off + p] += src[p] * hw_w[p];
            }
        }
        let ss = &cache.sig_s_open[c * vox..(c + 1) * vox];
        for p in 0..vox {
            let sig = ss[p];
            ws.x_in[(NUM_SH_BASIS + 1) * vox + p] = ws.x_in[p] * sig;
            ws.x_in[(NUM_SH_BASIS + 2) * vox + p] = cache.phase_g * ws.x_in[vox + p] * sig;
            ws.x_in[(NUM_SH_BASIS + 3) * vox + p] = cache.phase_g * ws.x_in[2 * vox + p] * sig;
            ws.x_in[(NUM_SH_BASIS + 4) * vox + p] = cache.phase_g * ws.x_in[3 * vox + p] * sig;
        }

        // 3D Encoder e0, e1, e2
        conv3x3x3(&ws.x_in, NUM_SH_BASIS + 5, dz, h, w, &weights.e0_w, None, &mut ws.e0, w0);
        let g0_c = &cache.g0[c * w0 * vox..(c + 1) * w0 * vox];
        for i in 0..(w0 * vox) {
            ws.e0[i] = odd_act(ws.e0[i] * g0_c[i]);
        }

        avg_pool3d_2x2x2(&ws.e0, w0, dz, h, w, &mut ws.p0);
        conv3x3x3(&ws.p0, w0, dz1, h1, w_1, &weights.e1_w, None, &mut ws.e1, w1);
        let g1_c = &cache.g1[c * w1 * vox1..(c + 1) * w1 * vox1];
        for i in 0..(w1 * vox1) {
            ws.e1[i] = odd_act(ws.e1[i] * g1_c[i]);
        }

        avg_pool3d_2x2x2(&ws.e1, w1, dz1, h1, w_1, &mut ws.p1);
        conv3x3x3(&ws.p1, w1, dz2, h2, w_2, &weights.e2_w, None, &mut ws.e2, w2);
        let g2_c = &cache.g2[c * w2 * vox2..(c + 1) * w2 * vox2];
        for i in 0..(w2 * vox2) {
            ws.e2[i] = odd_act(ws.e2[i] * g2_c[i]);
        }

        // SpectralConv3d(e2) + w_e2(e2)
        for ic in 0..w2 {
            ws.fft.rfft3_ortho(
                &ws.e2[ic * vox2..(ic + 1) * vox2],
                &mut ws.in_ft[ic * ft_vol..(ic + 1) * ft_vol],
                &mut ws.fft_scratch,
            );
        }
        ws.out_ft.fill(Complex32::ZERO);
        let m1 = weights.modes.min(dz2 / 2).max(1);
        let m2 = weights.modes.min(h2 / 2).max(1);
        let m3 = weights.modes.min(wh2).max(1);
        let m_orig = weights.modes;
        let stride_x = w2 * w2 * 2;
        let stride_y = m_orig * stride_x;
        let stride_z = m_orig * stride_y;
        let stride_blk = m_orig * stride_z;
        let zy_blocks = [
            (0usize, 0usize, 0usize),
            (1usize, dz2 - m1, 0usize),
            (2usize, 0usize, h2 - m2),
            (3usize, dz2 - m1, h2 - m2),
        ];
        for (blk, z_off, y_off) in zy_blocks {
            for kz in 0..m1 {
                let gz = z_off + kz;
                for ky in 0..m2 {
                    let gy = y_off + ky;
                    for kx in 0..m3 {
                        let w_base = blk * stride_blk + kz * stride_z + ky * stride_y + kx * stride_x;
                        let ft_idx = (gz * h2 + gy) * wh2 + kx;
                        for ic in 0..w2 {
                            let in_c = ws.in_ft[ic * ft_vol + ft_idx];
                            let w_row = w_base + ic * w2 * 2;
                            for oc in 0..w2 {
                                let wc = Complex32::new(weights.fno_w[w_row + oc * 2], weights.fno_w[w_row + oc * 2 + 1]);
                                let dst_idx = oc * ft_vol + ft_idx;
                                ws.out_ft[dst_idx] = in_c.mul_add(wc, ws.out_ft[dst_idx]);
                            }
                        }
                    }
                }
            }
        }
        for oc in 0..w2 {
            ws.fft.irfft3_ortho(
                &ws.out_ft[oc * ft_vol..(oc + 1) * ft_vol],
                &mut ws.b2[oc * vox2..(oc + 1) * vox2],
                &mut ws.fft_scratch,
            );
        }
        for oc in 0..w2 {
            for ic in 0..w2 {
                let wt = weights.w_e2_w[oc * w2 + ic];
                let src = &ws.e2[ic * vox2..(ic + 1) * vox2];
                let dst = &mut ws.b2[oc * vox2..(oc + 1) * vox2];
                for p in 0..vox2 {
                    dst[p] += wt * src[p];
                }
            }
            for p in 0..vox2 {
                let idx = oc * vox2 + p;
                ws.b2[idx] = odd_act(ws.b2[idx]);
            }
        }

        // 3D Decoder d1, d0
        upsample_trilinear_align_false(&ws.b2, w2, dz2, h2, w_2, dz1, h1, w_1, &mut ws.u1_cat[..w2 * vox1]);
        ws.u1_cat[w2 * vox1..(w2 + w1) * vox1].copy_from_slice(&ws.e1);
        conv3x3x3(&ws.u1_cat, w2 + w1, dz1, h1, w_1, &weights.d1_w, None, &mut ws.d1, w1);
        for v in &mut ws.d1 {
            *v = odd_act(*v);
        }

        upsample_trilinear_align_false(&ws.d1, w1, dz1, h1, w_1, dz, h, w, &mut ws.u0_cat[..w1 * vox]);
        ws.u0_cat[w1 * vox..(w1 + w0) * vox].copy_from_slice(&ws.e0);
        conv3x3x3(&ws.u0_cat, w1 + w0, dz, h, w, &weights.d0_w, None, &mut ws.u, w0);
        for v in &mut ws.u {
            *v = odd_act(*v);
        }

        // SH output + scale_mult
        ws.out_harm.fill(0.0);
        for m in 0..NUM_SH_BASIS {
            let dst = &mut ws.out_harm[m * vox..(m + 1) * vox];
            for k in 0..w0 {
                let wt = weights.harm_out_w[m * w0 + k];
                let src = &ws.u[k * vox..(k + 1) * vox];
                for p in 0..vox {
                    dst[p] += wt * src[p];
                }
            }
        }

        let inv_vox = 1.0 / (vox as f32);
        let opt_c = &cache.opt_pool[c * w2..(c + 1) * w2];
        let mut h16 = [0.0f32; 16];
        for j in 0..16 {
            let mut acc = weights.sc0_b[j];
            let w_row = &weights.sc0_w[j * (w2 + w0)..(j + 1) * (w2 + w0)];
            for k in 0..w2 {
                acc += w_row[k] * opt_c[k];
            }
            for k in 0..w0 {
                let u_k = &ws.u[k * vox..(k + 1) * vox];
                let e_k: f32 = u_k.iter().map(|&x| x * x).sum::<f32>() * inv_vox;
                acc += w_row[w2 + k] * e_k;
            }
            h16[j] = silu(acc);
        }
        let mut sc_val = weights.sc2_b;
        for j in 0..16 {
            sc_val += weights.sc2_w[j] * h16[j];
        }
        let scale_tot = (2.0 * (0.5 * sc_val).tanh()).exp() * rms;
        let gd_c = &cache.g_dir[c * vox..(c + 1) * vox];

        for di in 0..d {
            let vn_d = &ws.v_n[di * vox..(di + 1) * vox];
            let dst = &mut out[(di * c_n + c) * vox..(di * c_n + c + 1) * vox];
            dst.fill(0.0);
            for m in 0..NUM_SH_BASIS {
                let wt = cache.basis[m * d + di];
                let hm = &ws.out_harm[m * vox..(m + 1) * vox];
                for p in 0..vox {
                    dst[p] += wt * hm[p];
                }
            }
            for p in 0..vox {
                dst[p] = (dst[p] + gd_c[p] * vn_d[p]) * scale_tot;
            }
        }
    }
}

pub struct CpuTransportOp3D<'a> {
    pub engine: &'a CpuTransport3D,
    pub scene: &'a SceneFields3D,
    pub zero_scene: SceneFields3D,
}

impl<'a> CpuTransportOp3D<'a> {
    pub fn new(engine: &'a CpuTransport3D, scene: &'a SceneFields3D) -> Self {
        Self { engine, scene, zero_scene: scene.zero_emission_clone() }
    }
}

impl<'a> TransportOp for CpuTransportOp3D<'a> {
    fn vec_len(&self) -> usize {
        self.engine.num_dirs * self.scene.channels * self.scene.vox()
    }
    fn primary_emission(&self) -> Vec<f32> {
        self.engine.primary_emission(self.scene)
    }
    fn apply_t_zero(&self, x: &[f32], out: &mut [f32]) {
        self.engine.step_source_iteration(x, &self.zero_scene, out);
    }
    fn rel_residual_full(&self, rad: &[f32], q_norm: f32) -> f32 {
        let mut g = vec![0.0f32; rad.len()];
        self.engine.step_source_iteration(rad, self.scene, &mut g);
        let mut res = vec![0.0f32; rad.len()];
        for i in 0..rad.len() {
            res[i] = g[i] - rad[i];
        }
        vec_norm(&res) / q_norm.max(1e-8)
    }
}

pub fn solve_bicgstab_3d_cpu(
    engine: &CpuTransport3D,
    scene: &SceneFields3D,
    max_sweeps: usize,
    tol: Option<f32>,
) -> SolveResult {
    solve_bicgstab_op(&CpuTransportOp3D::new(engine, scene), max_sweeps, tol)
}

pub fn solve_gmres_3d_cpu(
    engine: &CpuTransport3D,
    scene: &SceneFields3D,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    solve_fgmres_op(&CpuTransportOp3D::new(engine, scene), None, None, max_sweeps, tol, restart)
}

pub fn solve_fgmres_3d_cpu(
    engine: &CpuTransport3D,
    scene: &SceneFields3D,
    precond: Option<&Ufno3dWeights>,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    solve_fgmres_3d_ext_cpu(engine, scene, precond, None, max_sweeps, tol, restart)
}

pub fn solve_oneshot_gmres_3d_cpu(
    engine: &CpuTransport3D,
    scene: &SceneFields3D,
    precond: Option<&Ufno3dWeights>,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    solve_fgmres_3d_ext_cpu(engine, scene, precond, Some(1), max_sweeps, tol, restart)
}

pub fn solve_fgmres_3d_ext_cpu(
    engine: &CpuTransport3D,
    scene: &SceneFields3D,
    precond: Option<&Ufno3dWeights>,
    precond_steps: Option<usize>,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    let op = CpuTransportOp3D::new(engine, scene);
    let mut cache_ws = precond.map(|w| {
        (
            w,
            CpuUfno3dCache::prepare(engine, scene, w),
            CpuUfno3dWorkspace::new(scene.depth, scene.height, scene.width, engine.num_dirs, w),
        )
    });
    let mut precond_fn = |v_in: &[f32], out: &mut [f32]| {
        if let Some((wts, ref c_ref, ref mut ws_ref)) = cache_ws {
            ufno3d_forward_cpu(wts, v_in, c_ref, ws_ref, out);
        }
    };
    let has_precond = precond.is_some();
    solve_fgmres_op(
        &op,
        if has_precond { Some(&mut precond_fn as &mut dyn FnMut(&[f32], &mut [f32])) } else { None },
        precond_steps,
        max_sweeps,
        tol,
        restart,
    )
}
