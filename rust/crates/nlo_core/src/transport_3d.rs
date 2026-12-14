//! From-scratch 3D Discrete-Ordinates Radiative Transfer (Fibonacci Sphere + HG + Exposed Walls).

use crate::solvers_cpu::SolveResult;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct SceneFields3D {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub solid: Vec<f32>,         // (Z * Y * X)
    pub albedo: Vec<f32>,        // (C * Z * Y * X)
    pub wall_emission: Vec<f32>, // (C * Z * Y * X)
    pub sigma_a: Vec<f32>,       // (C * Z * Y * X)
    pub sigma_s: Vec<f32>,       // (C * Z * Y * X)
    pub vol_emission: Vec<f32>,  // (C * Z * Y * X)
    pub phase_g: f32,
}

impl SceneFields3D {
    pub fn vox(&self) -> usize {
        self.depth * self.height * self.width
    }

    pub fn zero_emission_clone(&self) -> Self {
        let mut s = self.clone();
        s.wall_emission.fill(0.0);
        s.vol_emission.fill(0.0);
        s
    }

    pub fn blank_room(depth: usize, height: usize, width: usize, channels: usize) -> Self {
        let vox = depth * height * width;
        let cvox = channels * vox;
        let mut solid = vec![0.0f32; vox];
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    if z < 2 || z + 2 >= depth || y < 2 || y + 2 >= height || x < 2 || x + 2 >= width {
                        solid[(z * height + y) * width + x] = 1.0;
                    }
                }
            }
        }
        Self {
            depth,
            height,
            width,
            channels,
            solid,
            albedo: vec![0.78f32; cvox],
            wall_emission: vec![0.0f32; cvox],
            sigma_a: vec![0.0f32; cvox],
            sigma_s: vec![0.0f32; cvox],
            vol_emission: vec![0.0f32; cvox],
            phase_g: 0.0,
        }
    }

    pub fn preset_cornell_3d(depth: usize, height: usize, width: usize) -> Self {
        let mut sc = Self::blank_room(depth, height, width, 3);
        let vox = sc.vox();
        let hw = height * width;
        // Left X wall red, Right X wall blue
        for z in 0..depth {
            for y in 0..height {
                for x in 0..2 {
                    let p = z * hw + y * width + x;
                    sc.albedo[0 * vox + p] = 0.92;
                    sc.albedo[1 * vox + p] = 0.22;
                    sc.albedo[2 * vox + p] = 0.18;
                }
                for x in (width - 2)..width {
                    let p = z * hw + y * width + x;
                    sc.albedo[0 * vox + p] = 0.18;
                    sc.albedo[1 * vox + p] = 0.42;
                    sc.albedo[2 * vox + p] = 0.92;
                }
            }
        }
        // Top ceiling area emitter (y in 0..2, centered in x, z)
        let (z0, z1) = ((depth as f32 * 0.34) as usize, (depth as f32 * 0.66) as usize);
        let (x0, x1) = ((width as f32 * 0.34) as usize, (width as f32 * 0.66) as usize);
        for z in z0..z1 {
            for y in 0..2 {
                for x in x0..x1 {
                    let p = z * hw + y * width + x;
                    sc.wall_emission[0 * vox + p] = 6.5;
                    sc.wall_emission[1 * vox + p] = 5.6;
                    sc.wall_emission[2 * vox + p] = 4.4;
                }
            }
        }
        // Central floating 3D pedestal box
        let (bz0, bz1) = ((depth as f32 * 0.38) as usize, (depth as f32 * 0.62) as usize);
        let (by0, by1) = ((height as f32 * 0.45) as usize, (height as f32 * 0.72) as usize);
        let (bx0, bx1) = ((width as f32 * 0.38) as usize, (width as f32 * 0.62) as usize);
        for z in bz0..bz1 {
            for y in by0..by1 {
                for x in bx0..bx1 {
                    sc.solid[z * hw + y * width + x] = 1.0;
                    for c in 0..3 {
                        sc.albedo[c * vox + z * hw + y * width + x] = 0.72;
                    }
                }
            }
        }
        // Volumetric scattering fog cloud in center
        let (cz, cy, cx) = (depth as f32 * 0.5, height as f32 * 0.55, width as f32 * 0.5);
        let rad = (depth.min(height).min(width) as f32) * 0.32;
        let inv_r2 = 1.0 / (rad * rad);
        let scale = 32.0 / (depth as f32);
        for z in 0..depth {
            let dz = (z as f32) - cz;
            for y in 0..height {
                let dy = (y as f32) - cy;
                for x in 0..width {
                    let dx = (x as f32) - cx;
                    let p = z * hw + y * width + x;
                    let open = 1.0 - sc.solid[p];
                    let blob = (-(dz * dz + dy * dy + dx * dx) * inv_r2).exp();
                    let st = 0.14 * scale * blob * open;
                    for c in 0..3 {
                        sc.sigma_s[c * vox + p] = st * 0.88;
                        sc.sigma_a[c * vox + p] = st * 0.12;
                    }
                }
            }
        }
        sc
    }
}

pub fn hg_phase_matrix_3d(dirs: &[[f32; 3]], g: f32) -> Vec<f32> {
    let d = dirs.len();
    if g.abs() < 1e-6 {
        return vec![1.0f32; d * d];
    }
    let g2 = g * g;
    let mut p = vec![0.0f32; d * d];
    for i in 0..d {
        let [xi, yi, zi] = dirs[i];
        let mut sum = 0.0f32;
        for j in 0..d {
            let [xj, yj, zj] = dirs[j];
            let mu = (xi * xj + yi * yj + zi * zj).clamp(-1.0, 1.0);
            let den = (1.0 + g2 - 2.0 * g * mu).max(1e-6);
            let val = (1.0 - g2) / (den * den.sqrt());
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

pub fn fibonacci_sphere_dirs(num_dirs: usize, theta_offset: f32) -> Vec<[f32; 3]> {
    let ga = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    if num_dirs % 2 == 0 && num_dirs >= 2 {
        let half = num_dirs / 2;
        let mut dirs = Vec::with_capacity(num_dirs);
        for i in 0..half {
            let z = 1.0 - ((i as f32) + 0.5) / (half as f32);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = (i as f32) * ga + theta_offset;
            let (sp, cp) = phi.sin_cos();
            let d = [r * cp, r * sp, z];
            dirs.push(d);
        }
        for i in 0..half {
            let [x, y, z] = dirs[i];
            dirs.push([-x, -y, -z]);
        }
        return dirs;
    }
    (0..num_dirs)
        .map(|i| {
            let z = 1.0 - 2.0 * ((i as f32) + 0.5) / (num_dirs as f32);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = (i as f32) * ga + theta_offset;
            let (sp, cp) = phi.sin_cos();
            [r * cp, r * sp, z]
        })
        .collect()
}

pub struct CpuTransport3D {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub num_dirs: usize,
    pub step_size: f32,
    pub max_steps: usize,
    pub dirs: Vec<[f32; 3]>,
    pub step1_idx: Vec<usize>, // (D * Z * Y * X), vox means OOB
}

impl CpuTransport3D {
    pub fn new(depth: usize, height: usize, width: usize, num_dirs: usize, step_size: f32) -> Self {
        let max_steps = (((depth * depth + height * height + width * width) as f32).sqrt() / step_size).ceil() as usize + 1;
        let mut eng = Self {
            depth,
            height,
            width,
            num_dirs,
            step_size,
            max_steps,
            dirs: Vec::new(),
            step1_idx: vec![0; num_dirs * depth * height * width],
        };
        eng.set_angle_offset(0.0);
        eng
    }

    pub fn set_angle_offset(&mut self, theta_offset: f32) {
        self.dirs = fibonacci_sphere_dirs(self.num_dirs, theta_offset);
        let (dz_n, h, w) = (self.depth, self.height, self.width);
        let vox = dz_n * h * w;
        let hw = h * w;
        for (di, &[dx, dy, dz]) in self.dirs.iter().enumerate() {
            for z in 0..dz_n {
                let sz = ((z as f32 + 0.5) - self.step_size * dz).floor() as isize;
                for y in 0..h {
                    let sy = ((y as f32 + 0.5) - self.step_size * dy).floor() as isize;
                    for x in 0..w {
                        let sx = ((x as f32 + 0.5) - self.step_size * dx).floor() as isize;
                        let idx = if sx >= 0
                            && sx < (w as isize)
                            && sy >= 0
                            && sy < (h as isize)
                            && sz >= 0
                            && sz < (dz_n as isize)
                        {
                            (sz as usize) * hw + (sy as usize) * w + (sx as usize)
                        } else {
                            vox
                        };
                        self.step1_idx[di * vox + z * hw + y * w + x] = idx;
                    }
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

    /// 3D exposed wall directional visibility mask `(D, Z*Y*X)`: 1.0 if 1-step neighbor along `-dir` is open or OOB,
    /// with diagonal corner/edge fallback at 1.8*step_size when a solid voxel has zero 1-step open hits.
    pub fn exposed_mask(&self, solid: &[f32]) -> Vec<f32> {
        let (dz_n, h, w) = (self.depth, self.height, self.width);
        let hw = h * w;
        let vox = dz_n * hw;
        let d = self.num_dirs;
        let mut exp = vec![0.0f32; d * vox];
        for di in 0..d {
            let s_row = &self.step1_idx[di * vox..(di + 1) * vox];
            let e_row = &mut exp[di * vox..(di + 1) * vox];
            for p in 0..vox {
                let s1 = s_row[p];
                e_row[p] = if s1 < vox { 1.0 - solid[s1] } else { 1.0 };
            }
        }
        // Edge/corner solid voxel fallback: if zero 1-step directions see open air, probe 1.8 * step_size
        // so interior 1D edges / 0D corners bounce incoming light instead of clamping to black.
        for z in 0..dz_n {
            for y in 0..h {
                for x in 0..w {
                    let p = z * hw + y * w + x;
                    if solid[p] < 0.5 {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    for di in 0..d {
                        sum += exp[di * vox + p];
                    }
                    if sum < 1e-6 {
                        let reach = 1.8 * self.step_size;
                        for (di, &[dx, dy, dz]) in self.dirs.iter().enumerate() {
                            let sx = ((x as f32 + 0.5) - reach * dx).floor() as isize;
                            let sy = ((y as f32 + 0.5) - reach * dy).floor() as isize;
                            let sz = ((z as f32 + 0.5) - reach * dz).floor() as isize;
                            if sx >= 0
                                && sx < (w as isize)
                                && sy >= 0
                                && sy < (h as isize)
                                && sz >= 0
                                && sz < (dz_n as isize)
                            {
                                let q = (sz as usize) * hw + (sy as usize) * w + (sx as usize);
                                exp[di * vox + p] = 1.0 - solid[q];
                            }
                        }
                    }
                }
            }
        }
        exp
    }

    /// 3D Henyey-Greenstein phase matrix row-normalized so mean_j P[i, j] == 1.0.
    pub fn phase_matrix(&self, g: f32) -> Vec<f32> {
        hg_phase_matrix_3d(&self.dirs, g)
    }

    pub fn compute_sources(
        &self,
        rad: &[f32],
        scene: &SceneFields3D,
        wall_rad: &mut [f32],
        vol_src: &mut [f32],
    ) {
        let d = self.num_dirs;
        let c_n = scene.channels;
        let vox = scene.vox();
        let w_dir = 1.0 / (d as f32);

        let exposed = self.exposed_mask(&scene.solid);
        for p in 0..vox {
            let sol = scene.solid[p];
            if sol < 0.5 {
                for c in 0..c_n {
                    wall_rad[c * vox + p] = 0.0;
                }
                continue;
            }
            let mut hn = 0.0f32;
            let mut acc_c = [0.0f32; 4];
            for di in 0..d {
                let we = w_dir * exposed[di * vox + p];
                hn += we;
                let base = (di * c_n) * vox + p;
                for c in 0..c_n {
                    acc_c[c] += we * rad[base + c * vox];
                }
            }
            let inv_hn = 1.0 / hn.max(1e-6);
            for c in 0..c_n {
                let idx = c * vox + p;
                wall_rad[idx] = scene.wall_emission[idx] + scene.albedo[idx] * acc_c[c] * inv_hn;
            }
        }

        if scene.phase_g.abs() < 1e-6 {
            for c in 0..c_n {
                for p in 0..vox {
                    let idx = c * vox + p;
                    let open = 1.0 - scene.solid[p];
                    let mut mean_r = 0.0f32;
                    for di in 0..d {
                        mean_r += rad[(di * c_n + c) * vox + p];
                    }
                    mean_r *= w_dir;
                    vol_src[idx] = (scene.vol_emission[idx] + scene.sigma_s[idx] * mean_r) * open;
                }
            }
        } else {
            let p_mat = self.phase_matrix(scene.phase_g);
            vol_src.par_chunks_mut(c_n * vox).enumerate().for_each(|(di, out_d)| {
                let p_row = &p_mat[di * d..(di + 1) * d];
                for c in 0..c_n {
                    for p in 0..vox {
                        let idx = c * vox + p;
                        let open = 1.0 - scene.solid[p];
                        let mut scat = 0.0f32;
                        for dj in 0..d {
                            scat += p_row[dj] * rad[(dj * c_n + c) * vox + p];
                        }
                        scat *= w_dir;
                        out_d[idx] = (scene.vol_emission[idx] + scene.sigma_s[idx] * scat) * open;
                    }
                }
            });
        }
    }

    pub fn transport_sweep(
        &self,
        wall_rad: &[f32],
        vol_src: &[f32],
        scene: &SceneFields3D,
        rad_out: &mut [f32],
    ) {
        let (dz_n, h, w) = (self.depth, self.height, self.width);
        let hw = h * w;
        let vox = dz_n * hw;
        let c_n = scene.channels;
        let iso = scene.phase_g.abs() < 1e-6;

        let mut trans = vec![0.0f32; c_n * vox];
        let mut emit_wall = vec![0.0f32; c_n * vox];
        let mut emit_vol_iso = vec![0.0f32; c_n * vox];
        let mut beta_all = vec![0.0f32; c_n * vox];

        for c in 0..c_n {
            for p in 0..vox {
                let idx = c * vox + p;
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

        rad_out.par_chunks_mut(c_n * vox).enumerate().for_each(|(di, out_d)| {
            let [dx, dy, dz] = self.dirs[di];
            let vol_d = if iso { &emit_vol_iso } else { &vol_src[di * c_n * vox..(di + 1) * c_n * vox] };
            for z in 0..dz_n {
                let fz = z as f32 + 0.5;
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
                            let sz = (fz - dist * dz).floor() as isize;
                            if sx < 0
                                || sx >= (w as isize)
                                || sy < 0
                                || sy >= (h as isize)
                                || sz < 0
                                || sz >= (dz_n as isize)
                            {
                                break;
                            }
                            let p = (sz as usize) * hw + (sy as usize) * w + (sx as usize);
                            if scene.solid[p] > 0.5 {
                                for c in 0..c_n {
                                    acc[c] += t_acc[c] * emit_wall[c * vox + p];
                                }
                                break;
                            } else {
                                let mut tmax = 0.0f32;
                                for c in 0..c_n {
                                    let idx = c * vox + p;
                                    let ve = if iso { vol_d[idx] } else { vol_d[idx] * beta_all[idx] };
                                    acc[c] += t_acc[c] * ve;
                                    t_acc[c] *= trans[idx];
                                    tmax = tmax.max(t_acc[c]);
                                }
                                if tmax < 1e-7 {
                                    break;
                                }
                            }
                        }
                        let pout = z * hw + y * w + x;
                        for c in 0..c_n {
                            out_d[c * vox + pout] = acc[c];
                        }
                    }
                }
            }
        });
    }

    pub fn step_source_iteration(&self, rad: &[f32], scene: &SceneFields3D, rad_out: &mut [f32]) {
        let cvox = scene.channels * scene.vox();
        let d_src = if scene.phase_g.abs() < 1e-6 { 1 } else { self.num_dirs };
        let mut wall_rad = vec![0.0f32; cvox];
        let mut vol_src = vec![0.0f32; d_src * cvox];
        self.compute_sources(rad, scene, &mut wall_rad, &mut vol_src);
        self.transport_sweep(&wall_rad, &vol_src, scene, rad_out);
    }

    pub fn primary_emission(&self, scene: &SceneFields3D) -> Vec<f32> {
        let vox = scene.vox();
        let cvox = scene.channels * vox;
        let d_src = if scene.phase_g.abs() < 1e-6 { 1 } else { self.num_dirs };
        let mut out = vec![0.0f32; self.num_dirs * cvox];
        let mut wall = vec![0.0f32; cvox];
        let mut vol = vec![0.0f32; d_src * cvox];
        for i in 0..cvox {
            let p = i % vox;
            wall[i] = scene.wall_emission[i] * scene.solid[p];
            let ve = scene.vol_emission[i] * (1.0 - scene.solid[p]);
            for ds in 0..d_src {
                vol[ds * cvox + i] = ve;
            }
        }
        self.transport_sweep(&wall, &vol, scene, &mut out);
        out
    }

    pub fn fluence(&self, rad: &[f32], channels: usize) -> Vec<f32> {
        let cvox = channels * self.depth * self.height * self.width;
        let mut phi = vec![0.0f32; cvox];
        let inv_d = 1.0 / (self.num_dirs as f32);
        for di in 0..self.num_dirs {
            let s = &rad[di * cvox..(di + 1) * cvox];
            for i in 0..cvox {
                phi[i] += s[i] * inv_d;
            }
        }
        phi
    }

    /// Exact adjoint 3D transport sweep T^T for implicit equilibrium differentiation.
    pub fn transport_sweep_adjoint(
        &self,
        grad_rad: &[f32],
        scene: &SceneFields3D,
        grad_wall: &mut [f32],
        grad_vol: &mut [f32],
    ) {
        let (dz_n, h, w) = (self.depth, self.height, self.width);
        let hw = h * w;
        let vox = dz_n * hw;
        let c_n = scene.channels;
        let iso = scene.phase_g.abs() < 1e-6;

        grad_wall.fill(0.0);
        grad_vol.fill(0.0);

        let mut trans = vec![0.0f32; c_n * vox];
        let mut beta_all = vec![0.0f32; c_n * vox];
        for c in 0..c_n {
            for p in 0..vox {
                let idx = c * vox + p;
                let open = 1.0 - scene.solid[p];
                let st = (scene.sigma_a[idx] + scene.sigma_s[idx]) * open;
                let (tr, beta) = Self::exp_integrator(st, self.step_size);
                trans[idx] = tr * open;
                beta_all[idx] = beta * open;
            }
        }

        for di in 0..self.num_dirs {
            let [dx, dy, dz] = self.dirs[di];
            let g_d = &grad_rad[di * c_n * vox..(di + 1) * c_n * vox];
            let gv_off = if iso { 0 } else { di * c_n * vox };
            for z in 0..dz_n {
                let fz = z as f32 + 0.5;
                for y in 0..h {
                    let fy = y as f32 + 0.5;
                    for x in 0..w {
                        let fx = x as f32 + 0.5;
                        let pin = z * hw + y * w + x;
                        let mut go = [0.0f32; 4];
                        let mut t_acc = [1.0f32; 4];
                        let mut gmax = 0.0f32;
                        for c in 0..c_n {
                            go[c] = g_d[c * vox + pin];
                            gmax = gmax.max(go[c].abs());
                        }
                        if gmax == 0.0 {
                            continue;
                        }
                        for m in 1..=self.max_steps {
                            let dist = (m as f32) * self.step_size;
                            let sx = (fx - dist * dx).floor() as isize;
                            let sy = (fy - dist * dy).floor() as isize;
                            let sz = (fz - dist * dz).floor() as isize;
                            if sx < 0
                                || sx >= (w as isize)
                                || sy < 0
                                || sy >= (h as isize)
                                || sz < 0
                                || sz >= (dz_n as isize)
                            {
                                break;
                            }
                            let p = (sz as usize) * hw + (sy as usize) * w + (sx as usize);
                            if scene.solid[p] > 0.5 {
                                for c in 0..c_n {
                                    grad_wall[c * vox + p] += go[c] * t_acc[c];
                                }
                                break;
                            } else {
                                let mut tmax = 0.0f32;
                                for c in 0..c_n {
                                    let idx = c * vox + p;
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
    }
}

pub fn solve_source_iter_3d_cpu(
    eng: &CpuTransport3D,
    sc: &SceneFields3D,
    max_sweeps: usize,
    tol: Option<f32>,
) -> SolveResult {
    let t0 = Instant::now();
    let n = eng.num_dirs * sc.channels * sc.vox();
    let mut rad = vec![0.0f32; n];
    let mut next = vec![0.0f32; n];
    let mut sweeps = 0usize;
    let mut q_norm = 0.0f64;
    let mut hist = Vec::new();
    for k in 0..max_sweeps {
        eng.step_source_iteration(&rad, sc, &mut next);
        sweeps += 1;
        if k == 0 {
            q_norm = next.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() + 1e-8;
        }
        let r_norm: f64 = next
            .iter()
            .zip(rad.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let rel = (r_norm / q_norm) as f32;
        hist.push(rel);
        rad.copy_from_slice(&next);
        if tol.map_or(false, |t_val| rel < t_val) {
            break;
        }
    }
    eng.step_source_iteration(&rad, sc, &mut next);
    let r_fin: f64 = next
        .iter()
        .zip(rad.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    SolveResult {
        radiance: rad,
        sweeps,
        rel_residual: (r_fin / q_norm.max(1e-8)) as f32,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        history_rel_res: hist,
    }
}
