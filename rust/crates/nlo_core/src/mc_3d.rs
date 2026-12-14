//! Continuous 3D Monte Carlo Path Tracer (Boxes, Spheres, Area Lights, GGX+Diffuse, HG Fog Media).

use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct McMaterial {
    pub albedo: [f32; 3],
    pub spec_albedo: [f32; 3],
    pub roughness: f32,
    pub spec_frac: f32,
    pub emission: [f32; 3],
}

impl McMaterial {
    pub fn diffuse(albedo: [f32; 3]) -> Self {
        Self {
            albedo,
            spec_albedo: [0.04, 0.04, 0.04],
            roughness: 0.9,
            spec_frac: 0.0,
            emission: [0.0, 0.0, 0.0],
        }
    }

    pub fn glossy(albedo: [f32; 3], spec_albedo: [f32; 3], roughness: f32, spec_frac: f32) -> Self {
        Self {
            albedo,
            spec_albedo,
            roughness: roughness.clamp(0.04, 1.0),
            spec_frac: spec_frac.clamp(0.0, 1.0),
            emission: [0.0, 0.0, 0.0],
        }
    }

    pub fn emissive(emission: [f32; 3]) -> Self {
        Self {
            albedo: [0.0, 0.0, 0.0],
            spec_albedo: [0.0, 0.0, 0.0],
            roughness: 1.0,
            spec_frac: 0.0,
            emission,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct McBox {
    pub center: [f32; 3],
    pub half: [f32; 3],
    pub cos_yaw: f32,
    pub sin_yaw: f32,
    pub mat: McMaterial,
}

impl McBox {
    pub fn new(center: [f32; 3], half: [f32; 3], yaw_rad: f32, mat: McMaterial) -> Self {
        let (sy, cy) = yaw_rad.sin_cos();
        Self {
            center,
            half,
            cos_yaw: cy,
            sin_yaw: sy,
            mat,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct McSphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub mat: McMaterial,
}

#[derive(Clone, Copy, Debug)]
pub struct McRectLight {
    pub corner: [f32; 3],
    pub u: [f32; 3],
    pub v: [f32; 3],
    pub normal: [f32; 3],
    pub area: f32,
    pub emission: [f32; 3],
}

impl McRectLight {
    pub fn from_corner_uv(corner: [f32; 3], u: [f32; 3], v: [f32; 3], emission: [f32; 3]) -> Self {
        let cr = cross3(u, v);
        let area = len3(cr).max(1e-8);
        Self {
            corner,
            u,
            v,
            normal: mul3(cr, 1.0 / area),
            area,
            emission,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct McMedium {
    pub enabled: bool,
    pub min_pt: [f32; 3],
    pub max_pt: [f32; 3],
    pub sigma_s: [f32; 3],
    pub sigma_t: f32,
    pub phase_g: f32,
}

impl McMedium {
    pub fn none() -> Self {
        Self {
            enabled: false,
            min_pt: [0.0; 3],
            max_pt: [0.0; 3],
            sigma_s: [0.0; 3],
            sigma_t: 0.0,
            phase_g: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct McCamera3D {
    pub pos: [f32; 3],
    pub look_at: [f32; 3],
    pub up: [f32; 3],
    pub fov_deg: f32,
}

impl McCamera3D {
    pub fn default_cornell() -> Self {
        Self {
            pos: [0.0, -0.02, -0.94],
            look_at: [0.0, -0.02, 0.25],
            up: [0.0, 1.0, 0.0],
            fov_deg: 72.0,
        }
    }

    pub fn basis(&self, aspect: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let fwd = norm3(sub3(self.look_at, self.pos));
        let right_n = norm3(cross3(self.up, fwd));
        let up_n = norm3(cross3(fwd, right_n));
        let half_h = (0.5 * self.fov_deg.to_radians()).tan();
        let half_w = half_h * aspect;
        (fwd, mul3(right_n, half_w), mul3(up_n, half_h))
    }
}

#[derive(Clone, Debug)]
pub struct McScene3D {
    /// 6 enclosure walls of [-1, 1]^3: [-X, +X, -Y, +Y, -Z, +Z].
    pub walls: [McMaterial; 6],
    pub boxes: Vec<McBox>,
    pub spheres: Vec<McSphere>,
    pub lights: Vec<McRectLight>,
    pub medium: McMedium,
}

impl McScene3D {
    pub fn furnace(albedo: f32, wall_emission: f32) -> Self {
        let m = McMaterial {
            albedo: [albedo, albedo, albedo],
            spec_albedo: [0.0, 0.0, 0.0],
            roughness: 1.0,
            spec_frac: 0.0,
            emission: [wall_emission, wall_emission, wall_emission],
        };
        Self {
            walls: [m; 6],
            boxes: Vec::new(),
            spheres: Vec::new(),
            lights: Vec::new(),
            medium: McMedium::none(),
        }
    }

    pub fn cornell_continuous(with_fog: bool) -> Self {
        let white = McMaterial::diffuse([0.74, 0.72, 0.69]);
        let red = McMaterial::diffuse([0.86, 0.16, 0.14]);
        let blue = McMaterial::diffuse([0.16, 0.36, 0.88]);
        let back_dark = McMaterial::diffuse([0.32, 0.32, 0.34]);
        let walls = [red, blue, white, white, back_dark, white];

        let boxes = vec![
            McBox::new(
                [-0.36, -0.58, 0.28],
                [0.24, 0.42, 0.24],
                0.38,
                McMaterial::glossy([0.76, 0.72, 0.64], [0.85, 0.82, 0.78], 0.22, 0.35),
            ),
            McBox::new(
                [0.42, -0.74, -0.10],
                [0.22, 0.26, 0.22],
                -0.42,
                McMaterial::diffuse([0.78, 0.68, 0.56]),
            ),
        ];
        let spheres = vec![McSphere {
            center: [0.22, -0.18, 0.32],
            radius: 0.24,
            mat: McMaterial::glossy([0.18, 0.72, 0.68], [0.92, 0.94, 0.95], 0.14, 0.55),
        }];
        let lights = vec![McRectLight::from_corner_uv(
            [-0.28, 0.992, 0.05],
            [0.56, 0.0, 0.0],
            [0.0, 0.0, 0.48],
            [14.0, 11.5, 8.2],
        )];
        let medium = if with_fog {
            McMedium {
                enabled: true,
                min_pt: [-0.85, -0.85, -0.25],
                max_pt: [0.85, 0.65, 0.85],
                sigma_s: [0.34, 0.35, 0.37],
                sigma_t: 0.40,
                phase_g: 0.45,
            }
        } else {
            McMedium::none()
        };
        Self {
            walls,
            boxes,
            spheres,
            lights,
            medium,
        }
    }
}

#[derive(Clone, Debug)]
pub struct McRenderResult {
    pub hdr: Vec<f32>, // (H * W * 3)
    pub width: usize,
    pub height: usize,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy)]
struct RngPcg(u64);

impl RngPcg {
    fn new(seed: u64, stream: u64) -> Self {
        let mut s = Self(0);
        s.0 = seed.wrapping_mul(6364136223846793005).wrapping_add((stream << 1) | 1);
        s.next_u32();
        s
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16777216.0)
    }
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn had3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a).max(1e-8);
    mul3(a, 1.0 / l)
}

fn onb_from_n(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[2].abs() < 0.999 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = norm3(cross3(up, n));
    let b = cross3(n, t);
    (t, b)
}

#[derive(Clone, Copy)]
struct HitInfo {
    t: f32,
    pos: [f32; 3],
    normal: [f32; 3],
    mat: McMaterial,
    light_idx: i32,
}

fn intersect_aabb(o: [f32; 3], d: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> Option<(f32, f32)> {
    let mut tmin = 0.0f32;
    let mut tmax = 1e30f32;
    for k in 0..3 {
        let inv = if d[k].abs() > 1e-8 { 1.0 / d[k] } else { 1e8 };
        let t0 = (bmin[k] - o[k]) * inv;
        let t1 = (bmax[k] - o[k]) * inv;
        tmin = tmin.max(t0.min(t1));
        tmax = tmax.min(t0.max(t1));
        if tmax <= tmin {
            return None;
        }
    }
    Some((tmin, tmax))
}

fn intersect_scene(scene: &McScene3D, o: [f32; 3], d: [f32; 3], t_max_in: f32) -> Option<HitInfo> {
    let mut best_t = t_max_in;
    let mut best_n = [0.0f32; 3];
    let mut best_mat = scene.walls[0];
    let mut best_light = -1i32;
    let mut found = false;

    // 1. Enclosure walls [-1, 1]^3
    let wall_normals = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    for w_idx in 0..6 {
        let axis = w_idx / 2;
        let bound = if w_idx % 2 == 0 { -1.0 } else { 1.0 };
        if d[axis].abs() < 1e-7 {
            continue;
        }
        let t = (bound - o[axis]) / d[axis];
        if t > 1e-4 && t < best_t {
            let p = add3(o, mul3(d, t));
            if p[(axis + 1) % 3].abs() <= 1.0005 && p[(axis + 2) % 3].abs() <= 1.0005 {
                best_t = t;
                best_n = wall_normals[w_idx];
                best_mat = scene.walls[w_idx];
                best_light = -1;
                found = true;
            }
        }
    }

    // 2. Oriented boxes (Y-yaw)
    for b in &scene.boxes {
        let rel = sub3(o, b.center);
        let o_loc = [
            rel[0] * b.cos_yaw + rel[2] * b.sin_yaw,
            rel[1],
            -rel[0] * b.sin_yaw + rel[2] * b.cos_yaw,
        ];
        let d_loc = [
            d[0] * b.cos_yaw + d[2] * b.sin_yaw,
            d[1],
            -d[0] * b.sin_yaw + d[2] * b.cos_yaw,
        ];
        let mut t0 = 1e-4f32;
        let mut t1 = best_t;
        let mut hit_axis = 0usize;
        let mut hit_sign = 1.0f32;
        let mut ok = true;
        for k in 0..3 {
            let inv = if d_loc[k].abs() > 1e-8 { 1.0 / d_loc[k] } else { 1e8 };
            let a = (-b.half[k] - o_loc[k]) * inv;
            let z = (b.half[k] - o_loc[k]) * inv;
            let (tmin_k, tmax_k, s_k) = if a < z { (a, z, -1.0) } else { (z, a, 1.0) };
            if tmin_k > t0 {
                t0 = tmin_k;
                hit_axis = k;
                hit_sign = s_k;
            }
            if tmax_k < t1 {
                t1 = tmax_k;
            }
            if t0 >= t1 {
                ok = false;
                break;
            }
        }
        if ok && t0 > 1e-4 && t0 < best_t {
            let mut nl = [0.0f32; 3];
            nl[hit_axis] = hit_sign;
            best_t = t0;
            best_n = [
                nl[0] * b.cos_yaw - nl[2] * b.sin_yaw,
                nl[1],
                nl[0] * b.sin_yaw + nl[2] * b.cos_yaw,
            ];
            best_mat = b.mat;
            best_light = -1;
            found = true;
        }
    }

    // 3. Spheres
    for sp in &scene.spheres {
        let oc = sub3(o, sp.center);
        let b = dot3(oc, d);
        let c = dot3(oc, oc) - sp.radius * sp.radius;
        let disc = b * b - c;
        if disc > 0.0 {
            let sd = disc.sqrt();
            let mut t = -b - sd;
            if t <= 1e-4 {
                t = -b + sd;
            }
            if t > 1e-4 && t < best_t {
                best_t = t;
                let p = add3(o, mul3(d, t));
                best_n = norm3(sub3(p, sp.center));
                best_mat = sp.mat;
                best_light = -1;
                found = true;
            }
        }
    }

    // 4. Rectangular Area Lights (single-sided or front/back)
    for (li, lt) in scene.lights.iter().enumerate() {
        let denom = dot3(lt.normal, d);
        if denom.abs() < 1e-7 {
            continue;
        }
        let t = dot3(sub3(lt.corner, o), lt.normal) / denom;
        if t > 1e-4 && t < best_t {
            let p = add3(o, mul3(d, t));
            let rel = sub3(p, lt.corner);
            let uu = dot3(lt.u, lt.u).max(1e-8);
            let vv = dot3(lt.v, lt.v).max(1e-8);
            let s = dot3(rel, lt.u) / uu;
            let q = dot3(rel, lt.v) / vv;
            if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&q) {
                best_t = t;
                best_n = if denom < 0.0 { lt.normal } else { mul3(lt.normal, -1.0) };
                best_mat = McMaterial::emissive(if denom < 0.0 { lt.emission } else { [0.0; 3] });
                best_light = if denom < 0.0 { li as i32 } else { -1 };
                found = true;
            }
        }
    }

    if !found {
        return None;
    }
    let pos = add3(o, mul3(d, best_t));
    if dot3(best_n, d) > 0.0 {
        best_n = mul3(best_n, -1.0);
    }
    Some(HitInfo {
        t: best_t,
        pos,
        normal: best_n,
        mat: best_mat,
        light_idx: best_light,
    })
}

fn occluded(scene: &McScene3D, o: [f32; 3], d: [f32; 3], max_t: f32) -> bool {
    if let Some(h) = intersect_scene(scene, o, d, max_t) {
        h.light_idx < 0 && h.t < max_t - 2e-4
    } else {
        false
    }
}

fn medium_transmittance(scene: &McScene3D, o: [f32; 3], d: [f32; 3], max_t: f32) -> f32 {
    if !scene.medium.enabled || scene.medium.sigma_t <= 1e-7 {
        return 1.0;
    }
    if let Some((t0, t1)) = intersect_aabb(o, d, scene.medium.min_pt, scene.medium.max_pt) {
        let a = t0.max(0.0);
        let b = t1.min(max_t);
        if b > a {
            return (-scene.medium.sigma_t * (b - a)).exp();
        }
    }
    1.0
}

fn ggx_d(ndoth: f32, alpha2: f32) -> f32 {
    let d = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    alpha2 / (std::f32::consts::PI * d * d).max(1e-8)
}

fn ggx_g1(ndotv: f32, alpha2: f32) -> f32 {
    let s = (alpha2 + (1.0 - alpha2) * ndotv * ndotv).max(1e-8).sqrt();
    (2.0 * ndotv) / (ndotv + s).max(1e-6)
}

fn eval_bsdf_cos_and_pdf(mat: &McMaterial, n: [f32; 3], wo: [f32; 3], wi: [f32; 3]) -> ([f32; 3], f32) {
    let ndotwi = dot3(n, wi).max(0.0);
    let ndotwo = dot3(n, wo).max(1e-4);
    if ndotwi <= 0.0 {
        return ([0.0; 3], 0.0);
    }
    let w_d = 1.0 - mat.spec_frac;
    let w_s = mat.spec_frac;
    let inv_pi = std::f32::consts::FRAC_1_PI;
    let pdf_diff = ndotwi * inv_pi;
    let mut fc = mul3(mat.albedo, w_d * pdf_diff);
    let mut pdf = w_d * pdf_diff;

    if w_s > 1e-5 {
        let h = norm3(add3(wo, wi));
        let ndoth = dot3(n, h).max(0.0);
        let wodoth = dot3(wo, h).max(1e-4);
        let widoth = dot3(wi, h).max(0.0);
        let alpha = (mat.roughness * mat.roughness).clamp(0.02, 1.0);
        let alpha2 = alpha * alpha;
        let d_val = ggx_d(ndoth, alpha2);
        let g_val = ggx_g1(ndotwo, alpha2) * ggx_g1(ndotwi, alpha2);
        let f_schlick = (1.0 - widoth).powi(5);
        let scale = (w_s * d_val * g_val) / (4.0 * ndotwo).max(1e-5);
        for c in 0..3 {
            let f0 = mat.spec_albedo[c];
            let f = f0 + (1.0 - f0) * f_schlick;
            fc[c] += scale * f;
        }
        let pdf_spec = (d_val * ndoth) / (4.0 * wodoth).max(1e-6);
        pdf += w_s * pdf_spec;
    }
    (fc, pdf)
}

fn sample_bsdf(mat: &McMaterial, n: [f32; 3], wo: [f32; 3], rng: &mut RngPcg) -> Option<([f32; 3], f32, [f32; 3])> {
    let (t_ax, b_ax) = onb_from_n(n);
    let u0 = rng.next_f32();
    let u1 = rng.next_f32();
    let u2 = rng.next_f32();

    let wi = if u0 < mat.spec_frac {
        let alpha = (mat.roughness * mat.roughness).clamp(0.02, 1.0);
        let alpha2 = alpha * alpha;
        let cos2 = (1.0 - u1) / (1.0 + (alpha2 - 1.0) * u1).max(1e-6);
        let cos_t = cos2.max(0.0).sqrt();
        let sin_t = (1.0 - cos2).max(0.0).sqrt();
        let phi = 2.0 * std::f32::consts::PI * u2;
        let (sp, cp) = phi.sin_cos();
        let h = norm3(add3(
            add3(mul3(t_ax, sin_t * cp), mul3(b_ax, sin_t * sp)),
            mul3(n, cos_t),
        ));
        let d_wo = 2.0 * dot3(wo, h);
        sub3(mul3(h, d_wo), wo)
    } else {
        let r = u1.sqrt();
        let phi = 2.0 * std::f32::consts::PI * u2;
        let (sp, cp) = phi.sin_cos();
        let z = (1.0 - u1).max(0.0).sqrt();
        add3(add3(mul3(t_ax, r * cp), mul3(b_ax, r * sp)), mul3(n, z))
    };

    if dot3(n, wi) <= 1e-5 {
        return None;
    }
    let (fc, pdf) = eval_bsdf_cos_and_pdf(mat, n, wo, wi);
    if pdf <= 1e-7 {
        return None;
    }
    Some((wi, pdf, mul3(fc, 1.0 / pdf)))
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    if g.abs() < 1e-5 {
        return 0.25 * std::f32::consts::FRAC_1_PI;
    }
    let g2 = g * g;
    let den = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-5);
    0.25 * std::f32::consts::FRAC_1_PI * (1.0 - g2) / (den * den.sqrt())
}

fn sample_hg(wo_neg: [f32; 3], g: f32, rng: &mut RngPcg) -> ([f32; 3], f32) {
    let u1 = rng.next_f32();
    let u2 = rng.next_f32();
    let cos_t = if g.abs() < 1e-4 {
        1.0 - 2.0 * u1
    } else {
        let sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ((1.0 + g * g - sq * sq) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    let (sp, cp) = phi.sin_cos();
    let (t_ax, b_ax) = onb_from_n(wo_neg);
    let wi = norm3(add3(
        add3(mul3(t_ax, sin_t * cp), mul3(b_ax, sin_t * sp)),
        mul3(wo_neg, cos_t),
    ));
    (wi, hg_phase(cos_t, g))
}

fn sample_nee(
    scene: &McScene3D,
    x: [f32; 3],
    n_opt: Option<[f32; 3]>,
    wo: [f32; 3],
    mat: Option<&McMaterial>,
    rng: &mut RngPcg,
) -> [f32; 3] {
    if scene.lights.is_empty() {
        return [0.0; 3];
    }
    let nl = scene.lights.len();
    let l_idx = ((rng.next_f32() * nl as f32) as usize).min(nl - 1);
    let lt = &scene.lights[l_idx];
    let y = add3(
        lt.corner,
        add3(mul3(lt.u, rng.next_f32()), mul3(lt.v, rng.next_f32())),
    );
    let to_l = sub3(y, x);
    let dist2 = dot3(to_l, to_l).max(1e-8);
    let dist = dist2.sqrt();
    let wi = mul3(to_l, 1.0 / dist);
    let cos_l = dot3(lt.normal, mul3(wi, -1.0));
    if cos_l <= 1e-5 {
        return [0.0; 3];
    }
    if let Some(n) = n_opt {
        if dot3(n, wi) <= 1e-5 {
            return [0.0; 3];
        }
    }
    let pdf_l = (dist2 / (nl as f32 * lt.area * cos_l)).max(1e-7);
    let orig = match n_opt {
        Some(n) => add3(x, mul3(n, 2e-4)),
        None => add3(x, mul3(wi, 2e-4)),
    };
    if occluded(scene, orig, wi, dist - 2e-4) {
        return [0.0; 3];
    }
    let t_med = medium_transmittance(scene, orig, wi, dist);
    let (bsdf_val, pdf_bsdf) = match (n_opt, mat) {
        (Some(n), Some(m)) => eval_bsdf_cos_and_pdf(m, n, wo, wi),
        _ => {
            let ph = hg_phase(dot3(mul3(wo, -1.0), wi), scene.medium.phase_g);
            let sc_alb = mul3(scene.medium.sigma_s, ph / scene.medium.sigma_t.max(1e-6));
            (sc_alb, ph)
        }
    };
    if pdf_bsdf <= 0.0 {
        return [0.0; 3];
    }
    let w_mis = (pdf_l * pdf_l) / (pdf_l * pdf_l + pdf_bsdf * pdf_bsdf);
    let scale = w_mis * t_med / pdf_l;
    mul3(had3(bsdf_val, lt.emission), scale)
}

/// Render an unbiased Monte Carlo path-traced HDR image `(H, W, 3)` on CPU.
pub fn render_mc_3d_cpu(
    scene: &McScene3D,
    cam: &McCamera3D,
    width: usize,
    height: usize,
    spp: usize,
    max_bounces: usize,
    seed: u64,
) -> McRenderResult {
    let t0 = Instant::now();
    let aspect = (width as f32) / (height.max(1) as f32);
    let (fwd, right, up) = cam.basis(aspect);
    let mut hdr = vec![0.0f32; height * width * 3];
    let has_lights = !scene.lights.is_empty();

    hdr.par_chunks_mut(width * 3).enumerate().for_each(|(y, row)| {
        for x in 0..width {
            let mut rng = RngPcg::new(seed, (y * width + x) as u64 + 1);
            let mut acc = [0.0f32; 3];
            for _ in 0..spp {
                let u = ((x as f32 + rng.next_f32()) / width as f32) * 2.0 - 1.0;
                let v = 1.0 - ((y as f32 + rng.next_f32()) / height as f32) * 2.0;
                let mut o = cam.pos;
                let mut d = norm3(add3(fwd, add3(mul3(right, u), mul3(up, v))));
                let mut thru = [1.0f32; 3];
                let mut prev_pdf = 0.0f32;
                let mut prev_specular_only = true;

                for bounce in 0..max_bounces {
                    let hit = intersect_scene(scene, o, d, 1e20);
                    let t_surf = hit.map_or(1e20, |h| h.t);

                    // Participating medium distance sampling
                    let mut scattered_med = false;
                    if scene.medium.enabled && scene.medium.sigma_t > 1e-6 {
                        if let Some((m0, m1)) = intersect_aabb(o, d, scene.medium.min_pt, scene.medium.max_pt) {
                            let a = m0.max(0.0);
                            let b = m1.min(t_surf);
                            if b > a {
                                let span = b - a;
                                let t_free = -rng.next_f32().max(1e-7).ln() / scene.medium.sigma_t;
                                if t_free < span {
                                    let t_scat = a + t_free;
                                    let p_scat = add3(o, mul3(d, t_scat));
                                    let wo = mul3(d, -1.0);
                                    if has_lights {
                                        let dir_l = sample_nee(scene, p_scat, None, wo, None, &mut rng);
                                        for c in 0..3 {
                                            acc[c] += thru[c] * dir_l[c];
                                        }
                                    }
                                    let inv_st = 1.0 / scene.medium.sigma_t;
                                    for c in 0..3 {
                                        thru[c] *= scene.medium.sigma_s[c] * inv_st;
                                    }
                                    let (new_d, ph_pdf) = sample_hg(d, scene.medium.phase_g, &mut rng);
                                    o = p_scat;
                                    d = new_d;
                                    prev_pdf = ph_pdf;
                                    prev_specular_only = false;
                                    scattered_med = true;
                                } else {
                                    let t_seg = (-scene.medium.sigma_t * span).exp();
                                    thru = mul3(thru, t_seg);
                                }
                            }
                        }
                    }

                    if !scattered_med {
                        let Some(h) = hit else { break };
                        let em = h.mat.emission;
                        if em[0] + em[1] + em[2] > 0.0 {
                            let w_mis = if bounce == 0 || !has_lights || prev_specular_only || h.light_idx < 0 {
                                1.0
                            } else {
                                let lt = &scene.lights[h.light_idx as usize];
                                let cos_l = dot3(lt.normal, mul3(d, -1.0)).max(1e-5);
                                let pdf_l = (h.t * h.t) / (scene.lights.len() as f32 * lt.area * cos_l);
                                (prev_pdf * prev_pdf) / (prev_pdf * prev_pdf + pdf_l * pdf_l).max(1e-12)
                            };
                            for c in 0..3 {
                                acc[c] += thru[c] * w_mis * em[c];
                            }
                            if h.light_idx >= 0 {
                                break;
                            }
                        }

                        let wo = mul3(d, -1.0);
                        if has_lights {
                            let nee_rgb = sample_nee(scene, h.pos, Some(h.normal), wo, Some(&h.mat), &mut rng);
                            for c in 0..3 {
                                acc[c] += thru[c] * nee_rgb[c];
                            }
                        }

                        let Some((wi, pdf_b, bsdf_w)) = sample_bsdf(&h.mat, h.normal, wo, &mut rng) else {
                            break;
                        };
                        thru = had3(thru, bsdf_w);
                        o = add3(h.pos, mul3(h.normal, 2e-4));
                        d = wi;
                        prev_pdf = pdf_b;
                        prev_specular_only = false;
                    }

                    // Russian Roulette after bounce 2
                    if bounce >= 2 {
                        let p_surv = thru[0].max(thru[1]).max(thru[2]).clamp(0.05, 0.96);
                        if rng.next_f32() > p_surv {
                            break;
                        }
                        thru = mul3(thru, 1.0 / p_surv);
                    }
                }
            }
            let inv_spp = 1.0 / (spp.max(1) as f32);
            row[x * 3] = acc[0] * inv_spp;
            row[x * 3 + 1] = acc[1] * inv_spp;
            row[x * 3 + 2] = acc[2] * inv_spp;
        }
    });

    McRenderResult {
        hdr,
        width,
        height,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mc_cpu_white_furnace_exact() {
        let sc = McScene3D::furnace(0.6, 1.0);
        let cam = McCamera3D::default_cornell();
        let res = render_mc_3d_cpu(&sc, &cam, 16, 16, 64, 32, 42);
        let mean: f32 = res.hdr.iter().sum::<f32>() / (res.hdr.len() as f32);
        assert!(
            (mean - 2.5).abs() < 0.08,
            "White furnace expected ~2.5, got {mean}"
        );
    }

    #[test]
    fn mc_cpu_cornell_fog_color_bleeding() {
        let sc = McScene3D::cornell_continuous(true);
        let cam = McCamera3D::default_cornell();
        let res = render_mc_3d_cpu(&sc, &cam, 32, 32, 16, 8, 7);
        assert!(res.hdr.iter().all(|v| v.is_finite() && *v >= 0.0));
        let mut left_r = 0.0f32;
        let mut left_b = 0.0f32;
        let mut right_r = 0.0f32;
        let mut right_b = 0.0f32;
        let n_side = 16 * 8;
        for y in 8..24 {
            for x in 1..9 {
                let i = (y * 32 + x) * 3;
                left_r += res.hdr[i];
                left_b += res.hdr[i + 2];
            }
            for x in 23..31 {
                let i = (y * 32 + x) * 3;
                right_r += res.hdr[i];
                right_b += res.hdr[i + 2];
            }
        }
        assert!(left_r / n_side as f32 > left_b / n_side as f32);
        assert!(right_b / n_side as f32 > right_r / n_side as f32);
    }
}
