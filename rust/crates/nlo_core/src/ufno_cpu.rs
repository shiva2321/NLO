//! From-scratch zero-allocation CPU SpectralLightPreconditioner (U-FNO) matching PyTorch.

use crate::complex::Complex32;
use crate::fft2d::{Fft2dPlan, Fft2dScratch};
use crate::nlom::{NUM_HARMONICS, UfnoWeights};
use crate::scene::SceneFields;
use crate::transport_cpu::CpuTransport;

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

/// 3x3 zero-padded convolution with optional bias: out[oc, y, x].
pub fn conv3x3(
    inp: &[f32],
    in_ch: usize,
    h: usize,
    w: usize,
    weight: &[f32], // (out_ch, in_ch, 3, 3)
    bias: Option<&[f32]>,
    out: &mut [f32],
    out_ch: usize,
) {
    let hw = h * w;
    for oc in 0..out_ch {
        let bval = bias.map_or(0.0, |b| b[oc]);
        let dst = &mut out[oc * hw..(oc + 1) * hw];
        dst.fill(bval);
        let w_oc = &weight[oc * in_ch * 9..(oc + 1) * in_ch * 9];
        for ic in 0..in_ch {
            let src = &inp[ic * hw..(ic + 1) * hw];
            let k = &w_oc[ic * 9..(ic + 1) * 9];
            // Interior fast loop (no bounds checks)
            for y in 1..h.saturating_sub(1) {
                let r_m = (y - 1) * w;
                let r_0 = y * w;
                let r_p = (y + 1) * w;
                for x in 1..w.saturating_sub(1) {
                    let s =
                        k[0] * src[r_m + x - 1] + k[1] * src[r_m + x] + k[2] * src[r_m + x + 1] +
                        k[3] * src[r_0 + x - 1] + k[4] * src[r_0 + x] + k[5] * src[r_0 + x + 1] +
                        k[6] * src[r_p + x - 1] + k[7] * src[r_p + x] + k[8] * src[r_p + x + 1];
                    dst[r_0 + x] += s;
                }
            }
            // Boundary rows/cols
            for y in 0..h {
                let row_edge = y == 0 || y + 1 == h;
                for x in 0..w {
                    if !row_edge && x > 0 && x + 1 < w {
                        continue;
                    }
                    let mut s = 0.0f32;
                    for ky in 0..3isize {
                        let yy = y as isize + ky - 1;
                        if yy < 0 || yy >= h as isize {
                            continue;
                        }
                        for kx in 0..3isize {
                            let xx = x as isize + kx - 1;
                            if xx < 0 || xx >= w as isize {
                                continue;
                            }
                            s += k[(ky as usize) * 3 + (kx as usize)] * src[(yy as usize) * w + (xx as usize)];
                        }
                    }
                    dst[y * w + x] += s;
                }
            }
        }
    }
}

pub fn avg_pool2d_2x2(inp: &[f32], ch: usize, h: usize, w: usize, out: &mut [f32]) {
    let h2 = h / 2;
    let w2 = w / 2;
    let hw = h * w;
    let hw2 = h2 * w2;
    for c in 0..ch {
        let s = &inp[c * hw..(c + 1) * hw];
        let d = &mut out[c * hw2..(c + 1) * hw2];
        for y in 0..h2 {
            let r0 = (2 * y) * w;
            let r1 = (2 * y + 1) * w;
            for x in 0..w2 {
                let x2 = 2 * x;
                d[y * w2 + x] = 0.25 * (s[r0 + x2] + s[r0 + x2 + 1] + s[r1 + x2] + s[r1 + x2 + 1]);
            }
        }
    }
}

pub fn upsample_bilinear_align_false(
    inp: &[f32],
    ch: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    out: &mut [f32],
) {
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;
    let scale_y = (h_in as f32) / (h_out as f32);
    let scale_x = (w_in as f32) / (w_out as f32);
    let max_y = (h_in - 1) as f32;
    let max_x = (w_in - 1) as f32;

    let mut y0s = Vec::with_capacity(h_out);
    let mut y1s = Vec::with_capacity(h_out);
    let mut wy = Vec::with_capacity(h_out);
    for y in 0..h_out {
        let sy = (((y as f32) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h_in - 1);
        y0s.push(y0);
        y1s.push(y1);
        wy.push(sy - (y0 as f32));
    }
    let mut x0s = Vec::with_capacity(w_out);
    let mut x1s = Vec::with_capacity(w_out);
    let mut wx = Vec::with_capacity(w_out);
    for x in 0..w_out {
        let sx = (((x as f32) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(w_in - 1);
        x0s.push(x0);
        x1s.push(x1);
        wx.push(sx - (x0 as f32));
    }

    for c in 0..ch {
        let src = &inp[c * hw_in..(c + 1) * hw_in];
        let dst = &mut out[c * hw_out..(c + 1) * hw_out];
        for y in 0..h_out {
            let r0 = y0s[y] * w_in;
            let r1 = y1s[y] * w_in;
            let dy = wy[y];
            let idy = 1.0 - dy;
            for x in 0..w_out {
                let x0 = x0s[x];
                let x1 = x1s[x];
                let dx = wx[x];
                let v00 = src[r0 + x0];
                let v01 = src[r0 + x1];
                let v10 = src[r1 + x0];
                let v11 = src[r1 + x1];
                let top = v00 + (v01 - v00) * dx;
                let bot = v10 + (v11 - v10) * dx;
                dst[y * w_out + x] = top * idy + bot * dy;
            }
        }
    }
}

pub struct CpuUfnoCache {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub num_dirs: usize,
    pub phase_g: f32,
    pub hemi_norm_w: Vec<f32>, // (C, D, H, W)
    pub sig_s_open: Vec<f32>,  // (C, H, W)
    pub basis: Vec<f32>,       // (15, D)
    pub g0: Vec<f32>,          // (C, w0, H, W)
    pub g1: Vec<f32>,          // (C, w1, H/2, W/2)
    pub g2: Vec<f32>,          // (C, w2, H/4, W/4)
    pub g_dir: Vec<f32>,       // (C, H, W)
    pub opt_pool: Vec<f32>,    // (C, w2)
}

impl CpuUfnoCache {
    pub fn prepare(engine: &CpuTransport, scene: &SceneFields, weights: &UfnoWeights) -> Self {
        let h = scene.height;
        let w = scene.width;
        let c_n = scene.channels;
        let d = engine.num_dirs;
        let hw = h * w;
        let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
        let h1 = h / 2;
        let w_1 = w / 2;
        let hw1 = h1 * w_1;
        let h2 = h1 / 2;
        let w_2 = w_1 / 2;
        let hw2 = h2 * w_2;

        let exposed = engine.exposed_mask(&scene.solid);
        let w_dir = 1.0 / (d as f32);
        let mut hn = vec![0.0f32; hw];
        for p in 0..hw {
            let mut sum = 0.0f32;
            for di in 0..d {
                sum += w_dir * exposed[di * hw + p];
            }
            hn[p] = sum.max(1e-6);
        }

        let mut hemi_norm_w = vec![0.0f32; c_n * d * hw];
        let mut sig_s_open = vec![0.0f32; c_n * hw];
        let mut g0 = vec![0.0f32; c_n * w0 * hw];
        let mut g1 = vec![0.0f32; c_n * w1 * hw1];
        let mut g2 = vec![0.0f32; c_n * w2 * hw2];
        let mut g_dir = vec![0.0f32; c_n * hw];
        let mut opt_pool = vec![0.0f32; c_n * w2];

        let mut opt4 = vec![0.0f32; 4 * hw];
        let mut o0 = vec![0.0f32; w0 * hw];
        let mut p0 = vec![0.0f32; w0 * hw1];
        let mut o1 = vec![0.0f32; w1 * hw1];
        let mut p1 = vec![0.0f32; w1 * hw2];
        let mut o2 = vec![0.0f32; w2 * hw2];

        for c in 0..c_n {
            for p in 0..hw {
                let sol = scene.solid[p];
                let idx = c * hw + p;
                let alb = scene.albedo[idx] * sol;
                let ss = scene.sigma_s[idx] * (1.0 - sol);
                let sa = scene.sigma_a[idx] * (1.0 - sol);
                let st = ss + sa;
                sig_s_open[idx] = ss;
                opt4[p] = sol;
                opt4[hw + p] = alb;
                opt4[2 * hw + p] = 1.0 - (-st).exp();
                opt4[3 * hw + p] = (ss / (st + 1e-4)) * (1.0 - sol);
                for di in 0..d {
                    hemi_norm_w[(c * d + di) * hw + p] = (w_dir * exposed[di * hw + p] / hn[p]) * alb;
                }
            }

            conv3x3(&opt4, 4, h, w, &weights.opt_e0_w, Some(&weights.opt_e0_b), &mut o0, w0);
            for v in &mut o0 {
                *v = silu(*v);
            }
            for k in 0..(w0 * hw) {
                g0[c * w0 * hw + k] = 2.0 * sigmoid(o0[k]);
            }
            for p in 0..hw {
                let mut acc = weights.opt_gdir_b;
                for k in 0..w0 {
                    acc += weights.opt_gdir_w[k] * o0[k * hw + p];
                }
                g_dir[c * hw + p] = 0.5 * acc.tanh();
            }

            avg_pool2d_2x2(&o0, w0, h, w, &mut p0);
            conv3x3(&p0, w0, h1, w_1, &weights.opt_e1_w, Some(&weights.opt_e1_b), &mut o1, w1);
            for v in &mut o1 {
                *v = silu(*v);
            }
            for k in 0..(w1 * hw1) {
                g1[c * w1 * hw1 + k] = 2.0 * sigmoid(o1[k]);
            }

            avg_pool2d_2x2(&o1, w1, h1, w_1, &mut p1);
            conv3x3(&p1, w1, h2, w_2, &weights.opt_e2_w, Some(&weights.opt_e2_b), &mut o2, w2);
            for v in &mut o2 {
                *v = silu(*v);
            }
            for k in 0..(w2 * hw2) {
                g2[c * w2 * hw2 + k] = 2.0 * sigmoid(o2[k]);
            }
            let inv_hw2 = 1.0 / (hw2 as f32);
            for k in 0..w2 {
                let sum: f32 = o2[k * hw2..(k + 1) * hw2].iter().sum();
                opt_pool[c * w2 + k] = sum * inv_hw2;
            }
        }

        let mut basis = vec![0.0f32; NUM_HARMONICS * d];
        for (di, &a) in engine.angles.iter().enumerate() {
            basis[di] = 1.0;
            for m in 1..=7 {
                let (sa, ca) = ((m as f32) * a).sin_cos();
                basis[(2 * m - 1) * d + di] = ca;
                basis[(2 * m) * d + di] = sa;
            }
        }

        Self {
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

pub struct CpuUfnoWorkspace {
    fft: Fft2dPlan,
    fft_scratch: Fft2dScratch,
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

impl CpuUfnoWorkspace {
    pub fn new(h: usize, w: usize, num_dirs: usize, weights: &UfnoWeights) -> Self {
        let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
        let h1 = h / 2;
        let w_1 = w / 2;
        let h2 = h1 / 2;
        let w_2 = w_1 / 2;
        let fft = Fft2dPlan::new(h2, w_2);
        let wh2 = fft.w_half;
        Self {
            fft_scratch: Fft2dScratch::new(h2, w_2),
            fft,
            v_n: vec![0.0; num_dirs * h * w],
            x_in: vec![0.0; (NUM_HARMONICS + 4) * h * w],
            e0: vec![0.0; w0 * h * w],
            p0: vec![0.0; w0 * h1 * w_1],
            e1: vec![0.0; w1 * h1 * w_1],
            p1: vec![0.0; w1 * h2 * w_2],
            e2: vec![0.0; w2 * h2 * w_2],
            b2: vec![0.0; w2 * h2 * w_2],
            in_ft: vec![Complex32::ZERO; w2 * h2 * wh2],
            out_ft: vec![Complex32::ZERO; w2 * h2 * wh2],
            u1_cat: vec![0.0; (w2 + w1) * h1 * w_1],
            d1: vec![0.0; w1 * h1 * w_1],
            u0_cat: vec![0.0; (w1 + w0) * h * w],
            u: vec![0.0; w0 * h * w],
            out_harm: vec![0.0; NUM_HARMONICS * h * w],
        }
    }
}

pub fn ufno_forward_cpu(
    weights: &UfnoWeights,
    v: &[f32], // (D, C, H, W)
    cache: &CpuUfnoCache,
    ws: &mut CpuUfnoWorkspace,
    out: &mut [f32], // (D, C, H, W)
) {
    let h = cache.height;
    let w = cache.width;
    let hw = h * w;
    let c_n = cache.channels;
    let d = cache.num_dirs;
    let (w0, w1, w2) = (weights.w0, weights.w1, weights.w2);
    let h1 = h / 2;
    let w_1 = w / 2;
    let hw1 = h1 * w_1;
    let h2 = h1 / 2;
    let w_2 = w_1 / 2;
    let hw2 = h2 * w_2;
    let wh2 = ws.fft.w_half;
    let inv_d = 1.0 / (d as f32);
    let dhw = d * hw;

    for c in 0..c_n {
        let mut sq_sum = 0.0f64;
        for di in 0..d {
            let src = &v[(di * c_n + c) * hw..(di * c_n + c + 1) * hw];
            for &val in src {
                let x = val as f64;
                sq_sum += x * x;
            }
        }
        let rms = (sq_sum / (dhw as f64)).sqrt() as f32;
        if rms <= 1e-12 {
            for di in 0..d {
                out[(di * c_n + c) * hw..(di * c_n + c + 1) * hw].fill(0.0);
            }
            continue;
        }
        let inv_rms = 1.0 / rms;
        for di in 0..d {
            let src = &v[(di * c_n + c) * hw..(di * c_n + c + 1) * hw];
            let dst = &mut ws.v_n[di * hw..(di + 1) * hw];
            for p in 0..hw {
                dst[p] = src[p] * inv_rms;
            }
        }

        // Harmonic projection (15) + wb (1) + vb_iso, vb_x, vb_y (3)
        ws.x_in.fill(0.0);
        for m in 0..NUM_HARMONICS {
            let dst = &mut ws.x_in[m * hw..(m + 1) * hw];
            for di in 0..d {
                let coef = cache.basis[m * d + di] * inv_d;
                let src = &ws.v_n[di * hw..(di + 1) * hw];
                for p in 0..hw {
                    dst[p] += coef * src[p];
                }
            }
        }
        let wb_off = NUM_HARMONICS * hw;
        for di in 0..d {
            let hw_w = &cache.hemi_norm_w[(c * d + di) * hw..(c * d + di + 1) * hw];
            let src = &ws.v_n[di * hw..(di + 1) * hw];
            for p in 0..hw {
                ws.x_in[wb_off + p] += src[p] * hw_w[p];
            }
        }
        let ss = &cache.sig_s_open[c * hw..(c + 1) * hw];
        for p in 0..hw {
            let sig = ss[p];
            ws.x_in[(NUM_HARMONICS + 1) * hw + p] = ws.x_in[p] * sig;
            ws.x_in[(NUM_HARMONICS + 2) * hw + p] = cache.phase_g * ws.x_in[hw + p] * sig;
            ws.x_in[(NUM_HARMONICS + 3) * hw + p] = cache.phase_g * ws.x_in[2 * hw + p] * sig;
        }

        // Encoder e0, e1, e2
        conv3x3(&ws.x_in, NUM_HARMONICS + 4, h, w, &weights.e0_w, None, &mut ws.e0, w0);
        let g0_c = &cache.g0[c * w0 * hw..(c + 1) * w0 * hw];
        for i in 0..(w0 * hw) {
            ws.e0[i] = odd_act(ws.e0[i] * g0_c[i]);
        }

        avg_pool2d_2x2(&ws.e0, w0, h, w, &mut ws.p0);
        conv3x3(&ws.p0, w0, h1, w_1, &weights.e1_w, None, &mut ws.e1, w1);
        let g1_c = &cache.g1[c * w1 * hw1..(c + 1) * w1 * hw1];
        for i in 0..(w1 * hw1) {
            ws.e1[i] = odd_act(ws.e1[i] * g1_c[i]);
        }

        avg_pool2d_2x2(&ws.e1, w1, h1, w_1, &mut ws.p1);
        conv3x3(&ws.p1, w1, h2, w_2, &weights.e2_w, None, &mut ws.e2, w2);
        let g2_c = &cache.g2[c * w2 * hw2..(c + 1) * w2 * hw2];
        for i in 0..(w2 * hw2) {
            ws.e2[i] = odd_act(ws.e2[i] * g2_c[i]);
        }

        // SpectralConv2d(e2) + w_e2(e2)
        for ic in 0..w2 {
            ws.fft.rfft2_ortho(
                &ws.e2[ic * hw2..(ic + 1) * hw2],
                &mut ws.in_ft[ic * h2 * wh2..(ic + 1) * h2 * wh2],
                &mut ws.fft_scratch,
            );
        }
        ws.out_ft.fill(Complex32::ZERO);
        let m1 = weights.modes.min(h2 / 2).max(1);
        let m2 = weights.modes.min(wh2).max(1);
        let modes_orig = weights.modes;
        let stride_block = modes_orig * modes_orig * w2 * w2 * 2;
        let stride_y = modes_orig * w2 * w2 * 2;
        let stride_x = w2 * w2 * 2;
        for (blk, y_off_base) in [(0usize, 0usize), (1usize, h2 - m1)] {
            for ky in 0..m1 {
                let gy = y_off_base + ky;
                for kx in 0..m2 {
                    let w_base = blk * stride_block + ky * stride_y + kx * stride_x;
                    for ic in 0..w2 {
                        let in_c = ws.in_ft[ic * h2 * wh2 + gy * wh2 + kx];
                        let w_row = w_base + ic * w2 * 2;
                        for oc in 0..w2 {
                            let re = weights.fno_w[w_row + oc * 2];
                            let im = weights.fno_w[w_row + oc * 2 + 1];
                            let wc = Complex32::new(re, im);
                            let dst_idx = oc * h2 * wh2 + gy * wh2 + kx;
                            ws.out_ft[dst_idx] = in_c.mul_add(wc, ws.out_ft[dst_idx]);
                        }
                    }
                }
            }
        }
        for oc in 0..w2 {
            ws.fft.irfft2_ortho(
                &ws.out_ft[oc * h2 * wh2..(oc + 1) * h2 * wh2],
                &mut ws.b2[oc * hw2..(oc + 1) * hw2],
                &mut ws.fft_scratch,
            );
        }
        for oc in 0..w2 {
            for ic in 0..w2 {
                let wt = weights.w_e2_w[oc * w2 + ic];
                let src = &ws.e2[ic * hw2..(ic + 1) * hw2];
                let dst = &mut ws.b2[oc * hw2..(oc + 1) * hw2];
                for p in 0..hw2 {
                    dst[p] += wt * src[p];
                }
            }
            for p in 0..hw2 {
                let idx = oc * hw2 + p;
                ws.b2[idx] = odd_act(ws.b2[idx]);
            }
        }

        // Decoder d1, d0
        upsample_bilinear_align_false(&ws.b2, w2, h2, w_2, h1, w_1, &mut ws.u1_cat[..w2 * hw1]);
        ws.u1_cat[w2 * hw1..(w2 + w1) * hw1].copy_from_slice(&ws.e1);
        conv3x3(&ws.u1_cat, w2 + w1, h1, w_1, &weights.d1_w, None, &mut ws.d1, w1);
        for v in &mut ws.d1 {
            *v = odd_act(*v);
        }

        upsample_bilinear_align_false(&ws.d1, w1, h1, w_1, h, w, &mut ws.u0_cat[..w1 * hw]);
        ws.u0_cat[w1 * hw..(w1 + w0) * hw].copy_from_slice(&ws.e0);
        conv3x3(&ws.u0_cat, w1 + w0, h, w, &weights.d0_w, None, &mut ws.u, w0);
        for v in &mut ws.u {
            *v = odd_act(*v);
        }

        // Harmonics output + scale_mult
        ws.out_harm.fill(0.0);
        for m in 0..NUM_HARMONICS {
            let dst = &mut ws.out_harm[m * hw..(m + 1) * hw];
            for k in 0..w0 {
                let wt = weights.harm_out_w[m * w0 + k];
                let src = &ws.u[k * hw..(k + 1) * hw];
                for p in 0..hw {
                    dst[p] += wt * src[p];
                }
            }
        }

        let inv_hw = 1.0 / (hw as f32);
        let opt_c = &cache.opt_pool[c * w2..(c + 1) * w2];
        let mut h16 = [0.0f32; 16];
        for j in 0..16 {
            let mut acc = weights.sc0_b[j];
            let w_row = &weights.sc0_w[j * (w2 + w0)..(j + 1) * (w2 + w0)];
            for k in 0..w2 {
                acc += w_row[k] * opt_c[k];
            }
            for k in 0..w0 {
                let u_k = &ws.u[k * hw..(k + 1) * hw];
                let e_k: f32 = u_k.iter().map(|&x| x * x).sum::<f32>() * inv_hw;
                acc += w_row[w2 + k] * e_k;
            }
            h16[j] = silu(acc);
        }
        let mut sc_val = weights.sc2_b;
        for j in 0..16 {
            sc_val += weights.sc2_w[j] * h16[j];
        }
        let scale_tot = (2.0 * (0.5 * sc_val).tanh()).exp() * rms;
        let gd_c = &cache.g_dir[c * hw..(c + 1) * hw];

        for di in 0..d {
            let vn_d = &ws.v_n[di * hw..(di + 1) * hw];
            let dst = &mut out[(di * c_n + c) * hw..(di * c_n + c + 1) * hw];
            dst.fill(0.0);
            for m in 0..NUM_HARMONICS {
                let wt = cache.basis[m * d + di];
                let hm = &ws.out_harm[m * hw..(m + 1) * hw];
                for p in 0..hw {
                    dst[p] += wt * hm[p];
                }
            }
            for p in 0..hw {
                dst[p] = (dst[p] + gd_c[p] * vn_d[p]) * scale_tot;
            }
        }
    }
}
