//! From-scratch parallel CPU Beer-Lambert discrete-ordinates transport & exact adjoint.

use crate::scene::SceneFields;
use core::f32::consts::TAU;
use rayon::prelude::*;

pub struct CpuTransport {
    pub height: usize,
    pub width: usize,
    pub num_dirs: usize,
    pub step_size: f32,
    pub max_steps: usize,
    pub angles: Vec<f32>,
    pub dirs: Vec<[f32; 2]>,
    pub weights: Vec<f32>,
    pub step1_idx: Vec<usize>, // (D * H * W), H*W means OOB
}

impl CpuTransport {
    pub fn new(height: usize, width: usize, num_dirs: usize, step_size: f32) -> Self {
        let max_steps = ((height as f32).hypot(width as f32) / step_size).ceil() as usize + 1;
        let mut engine = Self {
            height,
            width,
            num_dirs,
            step_size,
            max_steps,
            angles: Vec::new(),
            dirs: Vec::new(),
            weights: vec![1.0 / (num_dirs as f32); num_dirs],
            step1_idx: vec![0; num_dirs * height * width],
        };
        engine.set_angle_offset(0.0);
        engine
    }

    pub fn set_angle_offset(&mut self, theta_offset: f32) {
        let d = self.num_dirs;
        let h = self.height;
        let w = self.width;
        let hw = h * w;
        self.angles.resize(d, 0.0);
        self.dirs.resize(d, [0.0, 0.0]);
        for i in 0..d {
            let a = (i as f32) * TAU / (d as f32) + theta_offset;
            self.angles[i] = a;
            let (sa, ca) = a.sin_cos();
            self.dirs[i] = [ca, sa];
            for y in 0..h {
                let sy = ((y as f32 + 0.5) - self.step_size * sa).floor() as isize;
                for x in 0..w {
                    let sx = ((x as f32 + 0.5) - self.step_size * ca).floor() as isize;
                    let idx = if sx >= 0 && sx < (w as isize) && sy >= 0 && sy < (h as isize) {
                        (sy as usize) * w + (sx as usize)
                    } else {
                        hw
                    };
                    self.step1_idx[i * hw + y * w + x] = idx;
                }
            }
        }
    }

    #[inline]
    pub fn exp_integrator(sigma_t: f32, ds: f32) -> (f32, f32) {
        let tau = sigma_t * ds;
        let trans = (-tau).exp();
        let beta = if tau < 1e-4 {
            ds * (1.0 - 0.5 * tau + (1.0 / 6.0) * tau * tau)
        } else {
            (1.0 - trans) / sigma_t
        };
        (trans, beta)
    }

    pub fn phase_matrix(&self, g: f32) -> Vec<f32> {
        let d = self.num_dirs;
        if g.abs() < 1e-6 {
            return vec![1.0f32; d * d];
        }
        let g2 = g * g;
        let mut p = vec![0.0f32; d * d];
        for i in 0..d {
            let mut sum = 0.0f32;
            for j in 0..d {
                let diff = self.angles[i] - self.angles[j];
                let val = (1.0 - g2) / (1.0 + g2 - 2.0 * g * diff.cos()).max(1e-6);
                p[i * d + j] = val;
                sum += val;
            }
            let norm = (sum / (d as f32)) + 1e-12;
            for j in 0..d {
                p[i * d + j] /= norm;
            }
        }
        p
    }

    /// Compute wall exposure fraction mask `(D * H * W)`.
    pub fn exposed_mask(&self, solid: &[f32]) -> Vec<f32> {
        let hw = self.height * self.width;
        let mut out = vec![0.0f32; self.num_dirs * hw];
        for i in 0..(self.num_dirs * hw) {
            let idx = self.step1_idx[i];
            out[i] = if idx < hw { 1.0 - solid[idx] } else { 1.0 };
        }
        out
    }

    /// Compute wall radiosity `(C*H*W)` and volumetric source `(D_src*C*H*W)` where D_src=1 if isotropic else D.
    pub fn compute_sources(
        &self,
        rad: &[f32],
        scene: &SceneFields,
        wall_rad: &mut [f32],
        vol_src: &mut [f32],
    ) {
        let d = self.num_dirs;
        let c_n = scene.channels;
        let hw = self.height * self.width;
        let w_dir = 1.0 / (d as f32);

        // Wall bounce radiosity on exposed solid faces
        for y in 0..self.height {
            for x in 0..self.width {
                let p = y * self.width + x;
                let sol = scene.solid[p];
                if sol < 0.5 {
                    for c in 0..c_n {
                        wall_rad[c * hw + p] = 0.0;
                    }
                    continue;
                }
                let mut hn = 0.0f32;
                let mut acc_c = [0.0f32; 4];
                for di in 0..d {
                    let s1 = self.step1_idx[di * hw + p];
                    let exp = if s1 < hw { 1.0 - scene.solid[s1] } else { 1.0 };
                    let we = w_dir * exp;
                    hn += we;
                    let base = (di * c_n) * hw + p;
                    for c in 0..c_n {
                        acc_c[c] += we * rad[base + c * hw];
                    }
                }
                let inv_hn = 1.0 / hn.max(1e-6);
                for c in 0..c_n {
                    let idx = c * hw + p;
                    wall_rad[idx] = scene.wall_emission[idx] + scene.albedo[idx] * acc_c[c] * inv_hn;
                }
            }
        }

        // Volumetric source (isotropic D_src=1 fast path or HG D_src=D)
        if scene.phase_g.abs() < 1e-6 {
            for c in 0..c_n {
                for p in 0..hw {
                    let idx = c * hw + p;
                    let open = 1.0 - scene.solid[p];
                    let mut mean_r = 0.0f32;
                    for di in 0..d {
                        mean_r += rad[(di * c_n + c) * hw + p];
                    }
                    mean_r *= w_dir;
                    vol_src[idx] = (scene.vol_emission[idx] + scene.sigma_s[idx] * mean_r) * open;
                }
            }
        } else {
            let p_mat = self.phase_matrix(scene.phase_g);
            vol_src.par_chunks_mut(c_n * hw).enumerate().for_each(|(di, out_d)| {
                let p_row = &p_mat[di * d..(di + 1) * d];
                for c in 0..c_n {
                    for p in 0..hw {
                        let idx = c * hw + p;
                        let open = 1.0 - scene.solid[p];
                        let mut scat = 0.0f32;
                        for dj in 0..d {
                            scat += p_row[dj] * rad[(dj * c_n + c) * hw + p];
                        }
                        scat *= w_dir;
                        out_d[idx] = (scene.vol_emission[idx] + scene.sigma_s[idx] * scat) * open;
                    }
                }
            });
        }
    }

    /// Execute parallel ray-marching sweep across all D directions.
    pub fn transport_sweep(
        &self,
        wall_rad: &[f32],
        vol_src: &[f32],
        scene: &SceneFields,
        rad_out: &mut [f32],
    ) {
        let h = self.height;
        let w = self.width;
        let hw = h * w;
        let c_n = scene.channels;
        let iso = scene.phase_g.abs() < 1e-6;

        let mut trans = vec![0.0f32; c_n * hw];
        let mut emit_wall = vec![0.0f32; c_n * hw];
        let mut emit_vol_iso = vec![0.0f32; c_n * hw];
        let mut beta_all = vec![0.0f32; c_n * hw];

        for c in 0..c_n {
            for p in 0..hw {
                let idx = c * hw + p;
                let open = 1.0 - scene.solid[p];
                let st = (scene.sigma_a[idx] + scene.sigma_s[idx]) * open;
                let (tr, beta) = Self::exp_integrator(st, self.step_size);
                trans[idx] = tr * open;
                beta_all[idx] = beta * open;
                emit_wall[idx] = scene.solid[p] * wall_rad[idx];
                if iso {
                    emit_vol_iso[idx] = vol_src[idx] * beta_all[idx];
                }
            }
        }

        rad_out.par_chunks_mut(c_n * hw).enumerate().for_each(|(di, out_d)| {
            let [dx, dy] = self.dirs[di];
            let vol_d = if iso { &emit_vol_iso } else { &vol_src[di * c_n * hw..(di + 1) * c_n * hw] };
            for y in 0..h {
                let fy = y as f32 + 0.5;
                for x in 0..w {
                    let fx = x as f32 + 0.5;
                    let mut t_acc = [1.0f32; 4];
                    let mut acc = [0.0f32; 4];
                    for m in 1..=self.max_steps {
                        let dist = (m as f32) * self.step_size;
                        let sx = (fx - dist * dx).floor() as isize;
                        let sy = (fy - dist * dy).floor() as isize;
                        if sx < 0 || sx >= (w as isize) || sy < 0 || sy >= (h as isize) {
                            break;
                        }
                        let p = (sy as usize) * w + (sx as usize);
                        if scene.solid[p] > 0.5 {
                            for c in 0..c_n {
                                acc[c] += t_acc[c] * emit_wall[c * hw + p];
                            }
                            break;
                        } else {
                            let mut tmax = 0.0f32;
                            for c in 0..c_n {
                                let idx = c * hw + p;
                                let v_e = if iso { vol_d[idx] } else { vol_d[idx] * beta_all[idx] };
                                acc[c] += t_acc[c] * v_e;
                                t_acc[c] *= trans[idx];
                                tmax = tmax.max(t_acc[c]);
                            }
                            if tmax < 1e-7 {
                                break;
                            }
                        }
                    }
                    let pout = y * w + x;
                    for c in 0..c_n {
                        out_d[c * hw + pout] = acc[c];
                    }
                }
            }
        });
    }

    pub fn step_source_iteration(&self, rad: &[f32], scene: &SceneFields, rad_out: &mut [f32]) {
        let hw = self.height * self.width;
        let c_n = scene.channels;
        let d_src = if scene.phase_g.abs() < 1e-6 { 1 } else { self.num_dirs };
        let mut wall_rad = vec![0.0f32; c_n * hw];
        let mut vol_src = vec![0.0f32; d_src * c_n * hw];
        self.compute_sources(rad, scene, &mut wall_rad, &mut vol_src);
        self.transport_sweep(&wall_rad, &vol_src, scene, rad_out);
    }

    pub fn primary_emission(&self, scene: &SceneFields) -> Vec<f32> {
        let chw = scene.channels * self.height * self.width;
        let mut out = vec![0.0f32; self.num_dirs * chw];
        let d_src = if scene.phase_g.abs() < 1e-6 { 1 } else { self.num_dirs };
        let mut vol_src = vec![0.0f32; d_src * chw];
        for ds in 0..d_src {
            for i in 0..chw {
                let p = i % (self.height * self.width);
                vol_src[ds * chw + i] = scene.vol_emission[i] * (1.0 - scene.solid[p]);
            }
        }
        let mut wall = vec![0.0f32; chw];
        for i in 0..chw {
            let p = i % (self.height * self.width);
            wall[i] = scene.wall_emission[i] * scene.solid[p];
        }
        self.transport_sweep(&wall, &vol_src, scene, &mut out);
        out
    }

    /// Exact adjoint transport sweep T^T for implicit equilibrium differentiation.
    pub fn transport_sweep_adjoint(
        &self,
        grad_rad: &[f32],
        scene: &SceneFields,
        grad_wall: &mut [f32],
        grad_vol: &mut [f32],
    ) {
        let h = self.height;
        let w = self.width;
        let hw = h * w;
        let c_n = scene.channels;
        let iso = scene.phase_g.abs() < 1e-6;

        grad_wall.fill(0.0);
        grad_vol.fill(0.0);

        let mut trans = vec![0.0f32; c_n * hw];
        let mut beta_all = vec![0.0f32; c_n * hw];
        for c in 0..c_n {
            for p in 0..hw {
                let idx = c * hw + p;
                let open = 1.0 - scene.solid[p];
                let st = (scene.sigma_a[idx] + scene.sigma_s[idx]) * open;
                let (tr, beta) = Self::exp_integrator(st, self.step_size);
                trans[idx] = tr * open;
                beta_all[idx] = beta * open;
            }
        }

        for di in 0..self.num_dirs {
            let [dx, dy] = self.dirs[di];
            let g_d = &grad_rad[di * c_n * hw..(di + 1) * c_n * hw];
            let gv_off = if iso { 0 } else { di * c_n * hw };
            for y in 0..h {
                let fy = y as f32 + 0.5;
                for x in 0..w {
                    let fx = x as f32 + 0.5;
                    let pin = y * w + x;
                    let mut go = [0.0f32; 4];
                    let mut t_acc = [1.0f32; 4];
                    let mut gmax = 0.0f32;
                    for c in 0..c_n {
                        go[c] = g_d[c * hw + pin];
                        gmax = gmax.max(go[c].abs());
                    }
                    if gmax == 0.0 {
                        continue;
                    }
                    for m in 1..=self.max_steps {
                        let dist = (m as f32) * self.step_size;
                        let sx = (fx - dist * dx).floor() as isize;
                        let sy = (fy - dist * dy).floor() as isize;
                        if sx < 0 || sx >= (w as isize) || sy < 0 || sy >= (h as isize) {
                            break;
                        }
                        let p = (sy as usize) * w + (sx as usize);
                        if scene.solid[p] > 0.5 {
                            for c in 0..c_n {
                                grad_wall[c * hw + p] += go[c] * t_acc[c];
                            }
                            break;
                        } else {
                            let mut tmax = 0.0f32;
                            for c in 0..c_n {
                                let idx = c * hw + p;
                                grad_vol[gv_off + idx] += go[c] * t_acc[c] * beta_all[idx];
                                t_acc[c] *= trans[idx];
                                tmax = tmax.max(t_acc[c]);
                            }
                            if tmax < 1e-7 {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn fluence(&self, rad: &[f32], channels: usize) -> Vec<f32> {
        let chw = channels * self.height * self.width;
        let mut phi = vec![0.0f32; chw];
        let inv_d = 1.0 / (self.num_dirs as f32);
        for di in 0..self.num_dirs {
            let s = &rad[di * chw..(di + 1) * chw];
            for i in 0..chw {
                phi[i] += s[i] * inv_d;
            }
        }
        phi
    }
}
