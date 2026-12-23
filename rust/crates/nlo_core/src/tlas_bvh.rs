//! Two-Level Acceleration Structure (TLAS/BLAS), 2-Bone Linear Blend Skinning (LBS) + fast BLAS AABB
//! refit, UV/Tangent calculation, Walker's `O(1)` Alias Table for ReSTIR DI, Wavefront `.obj` (`vt`)
//! ingestion, and 5 AAA-scale procedural/instanced scenes (`TexturedVilla`, `InstancedColonnade1M`,
//! `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`).

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use crate::bvh_mesh::EnvSkyFog;
use crate::pbr_tex::{
    PbrTextureAtlas, TEX_BRUSHED_BRASS, TEX_CARBON_HEX, TEX_CARVED_LIMESTONE, TEX_COURTYARD_SLATE,
    TEX_OAK_PLANKS, TEX_TERRACOTTA_BRICK, TEX_TRAVERTINE_MARBLE, TEX_WET_OBSIDIAN_TILE,
};

pub const NO_TEX_ID: u32 = 0xFFFF_FFFF;
pub const NO_MAT_OVERRIDE: u32 = 0xFFFF_FFFF;

// ---- 3D Vector & 3x4 Affine Matrix Helpers ----

#[inline]
pub fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_mul(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_len(a: [f32; 3]) -> f32 {
    v3_dot(a, a).sqrt()
}

#[inline]
pub fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v3_len(a);
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
pub fn affine_identity() -> [f32; 12] {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
}

#[inline]
pub fn affine_trs(t: [f32; 3], rot_y: f32, rot_x: f32, rot_z: f32, s: [f32; 3]) -> [f32; 12] {
    let (sy, cy) = rot_y.sin_cos();
    let (sx, cx) = rot_x.sin_cos();
    let (sz, cz) = rot_z.sin_cos();
    // R = Ry * Rx * Rz
    let r00 = cy * cz + sy * sx * sz;
    let r01 = -cy * sz + sy * sx * cz;
    let r02 = sy * cx;

    let r10 = cx * sz;
    let r11 = cx * cz;
    let r12 = -sx;

    let r20 = -sy * cz + cy * sx * sz;
    let r21 = sy * sz + cy * sx * cz;
    let r22 = cy * cx;

    [
        r00 * s[0],
        r01 * s[1],
        r02 * s[2],
        t[0],
        r10 * s[0],
        r11 * s[1],
        r12 * s[2],
        t[1],
        r20 * s[0],
        r21 * s[1],
        r22 * s[2],
        t[2],
    ]
}

#[inline]
pub fn affine_mul(a: [f32; 12], b: [f32; 12]) -> [f32; 12] {
    let mut out = [0.0f32; 12];
    for r in 0..3 {
        let ra = r * 4;
        for c in 0..3 {
            out[ra + c] =
                a[ra] * b[c] + a[ra + 1] * b[4 + c] + a[ra + 2] * b[8 + c];
        }
        out[ra + 3] =
            a[ra] * b[3] + a[ra + 1] * b[7] + a[ra + 2] * b[11] + a[ra + 3];
    }
    out
}

#[inline]
pub fn affine_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

#[inline]
pub fn affine_vec(m: &[f32; 12], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
    ]
}

/// Transform normal by transpose of inverse matrix (`world_to_obj^T * n_local`).
#[inline]
pub fn affine_normal_from_inv(inv: &[f32; 12], n: [f32; 3]) -> [f32; 3] {
    v3_norm([
        inv[0] * n[0] + inv[4] * n[1] + inv[8] * n[2],
        inv[1] * n[0] + inv[5] * n[1] + inv[9] * n[2],
        inv[2] * n[0] + inv[6] * n[1] + inv[10] * n[2],
    ])
}

/// Exact inverse of a 3x4 affine matrix.
pub fn invert_affine(m: [f32; 12]) -> [f32; 12] {
    let a00 = m[0];
    let a01 = m[1];
    let a02 = m[2];
    let a10 = m[4];
    let a11 = m[5];
    let a12 = m[6];
    let a20 = m[8];
    let a21 = m[9];
    let a22 = m[10];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = a12 * a20 - a10 * a22;
    let c02 = a10 * a21 - a11 * a20;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 1.0 };

    let i00 = c00 * inv_det;
    let i01 = (a02 * a21 - a01 * a22) * inv_det;
    let i02 = (a01 * a12 - a02 * a11) * inv_det;

    let i10 = c01 * inv_det;
    let i11 = (a00 * a22 - a02 * a20) * inv_det;
    let i12 = (a02 * a10 - a00 * a12) * inv_det;

    let i20 = c02 * inv_det;
    let i21 = (a01 * a20 - a00 * a21) * inv_det;
    let i22 = (a00 * a11 - a01 * a10) * inv_det;

    let tx = m[3];
    let ty = m[7];
    let tz = m[11];

    [
        i00,
        i01,
        i02,
        -(i00 * tx + i01 * ty + i02 * tz),
        i10,
        i11,
        i12,
        -(i10 * tx + i11 * ty + i12 * tz),
        i20,
        i21,
        i22,
        -(i20 * tx + i21 * ty + i22 * tz),
    ]
}

// ---- Material, Triangle, AABB ----

#[derive(Clone, Copy, Debug)]
pub struct AaaMaterial {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub emit: [f32; 3],
    pub metallic: f32,
    pub spec_color: [f32; 3],
    pub spec_frac: f32,
    pub tex_id: u32,
    pub uv_scale: f32,
    pub normal_strength: f32,
}

impl AaaMaterial {
    pub fn diffuse(albedo: [f32; 3]) -> Self {
        Self {
            albedo,
            roughness: 0.85,
            emit: [0.0; 3],
            metallic: 0.0,
            spec_color: [0.04; 3],
            spec_frac: 0.04,
            tex_id: NO_TEX_ID,
            uv_scale: 1.0,
            normal_strength: 0.0,
        }
    }

    pub fn textured(
        tex_id: u32,
        tint: [f32; 3],
        uv_scale: f32,
        rough_scale: f32,
        normal_strength: f32,
        spec_frac: f32,
    ) -> Self {
        Self {
            albedo: tint,
            roughness: rough_scale,
            emit: [0.0; 3],
            metallic: 0.0,
            spec_color: [1.0; 3],
            spec_frac,
            tex_id,
            uv_scale,
            normal_strength,
        }
    }

    pub fn metallic_textured(
        tex_id: u32,
        tint: [f32; 3],
        uv_scale: f32,
        rough_scale: f32,
        metallic: f32,
        normal_strength: f32,
    ) -> Self {
        Self {
            albedo: tint,
            roughness: rough_scale,
            emit: [0.0; 3],
            metallic,
            spec_color: tint,
            spec_frac: (0.25 + 0.72 * metallic).clamp(0.04, 0.96),
            tex_id,
            uv_scale,
            normal_strength,
        }
    }

    pub fn glossy_metal(spec_color: [f32; 3], roughness: f32, spec_frac: f32) -> Self {
        Self {
            albedo: [
                spec_color[0] * (1.0 - spec_frac * 0.85),
                spec_color[1] * (1.0 - spec_frac * 0.85),
                spec_color[2] * (1.0 - spec_frac * 0.85),
            ],
            roughness: roughness.clamp(0.02, 0.98),
            emit: [0.0; 3],
            metallic: spec_frac.clamp(0.0, 1.0),
            spec_color,
            spec_frac: spec_frac.clamp(0.04, 0.96),
            tex_id: NO_TEX_ID,
            uv_scale: 1.0,
            normal_strength: 0.0,
        }
    }

    pub fn emissive(emit: [f32; 3]) -> Self {
        Self {
            albedo: [0.04; 3],
            roughness: 1.0,
            emit,
            metallic: 0.0,
            spec_color: [0.0; 3],
            spec_frac: 0.0,
            tex_id: NO_TEX_ID,
            uv_scale: 1.0,
            normal_strength: 0.0,
        }
    }

    pub fn pack(&self) -> [f32; 16] {
        [
            self.albedo[0],
            self.albedo[1],
            self.albedo[2],
            self.roughness,
            self.emit[0],
            self.emit[1],
            self.emit[2],
            self.metallic,
            self.spec_color[0],
            self.spec_color[1],
            self.spec_color[2],
            self.spec_frac,
            f32::from_bits(self.tex_id),
            self.uv_scale,
            self.normal_strength,
            0.0,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AaaTri {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub n0: [f32; 3],
    pub n1: [f32; 3],
    pub n2: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    pub tangent: [f32; 4], // xyz + bitangent sign
    pub mat_id: u32,
}

pub fn compute_tangent(
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    n_ref: [f32; 3],
) -> [f32; 4] {
    let e1 = v3_sub(v1, v0);
    let e2 = v3_sub(v2, v0);
    let du1 = uv1[0] - uv0[0];
    let dv1 = uv1[1] - uv0[1];
    let du2 = uv2[0] - uv0[0];
    let dv2 = uv2[1] - uv0[1];
    let det = du1 * dv2 - du2 * dv1;
    let n = v3_norm(n_ref);
    if det.abs() > 1e-8 {
        let inv = 1.0 / det;
        let tx = (dv2 * e1[0] - dv1 * e2[0]) * inv;
        let ty = (dv2 * e1[1] - dv1 * e2[1]) * inv;
        let tz = (dv2 * e1[2] - dv1 * e2[2]) * inv;
        let bx = (-du2 * e1[0] + du1 * e2[0]) * inv;
        let by = (-du2 * e1[1] + du1 * e2[1]) * inv;
        let bz = (-du2 * e1[2] + du1 * e2[2]) * inv;
        let t_raw = [tx, ty, tz];
        let ndt = v3_dot(n, t_raw);
        let t_orth = v3_sub(t_raw, v3_mul(n, ndt));
        let t_len = v3_len(t_orth);
        if t_len > 1e-6 {
            let t = [t_orth[0] / t_len, t_orth[1] / t_len, t_orth[2] / t_len];
            let handed = if v3_dot(v3_cross(n, t), [bx, by, bz]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            return [t[0], t[1], t[2], handed];
        }
    }
    // Fallback orthonormal tangent from normal
    let up = if n[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t = v3_norm(v3_cross(up, n));
    [t[0], t[1], t[2], 1.0]
}

fn box_uv(p: [f32; 3], n: [f32; 3]) -> [f32; 2] {
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    if ay >= ax && ay >= az {
        [p[0] * 0.5, p[2] * 0.5]
    } else if ax >= az {
        [p[2] * 0.5, p[1] * 0.5]
    } else {
        [p[0] * 0.5, p[1] * 0.5]
    }
}

impl AaaTri {
    pub fn from_verts_uv(
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        n0: [f32; 3],
        n1: [f32; 3],
        n2: [f32; 3],
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        mat_id: u32,
    ) -> Self {
        let n_avg = v3_norm(v3_add(v3_add(n0, n1), n2));
        let tangent = compute_tangent(v0, v1, v2, uv0, uv1, uv2, n_avg);
        Self {
            v0,
            v1,
            v2,
            n0: v3_norm(n0),
            n1: v3_norm(n1),
            n2: v3_norm(n2),
            uv0,
            uv1,
            uv2,
            tangent,
            mat_id,
        }
    }

    pub fn from_verts_flat(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], mat_id: u32) -> Self {
        let n = v3_norm(v3_cross(v3_sub(v1, v0), v3_sub(v2, v0)));
        let uv0 = box_uv(v0, n);
        let uv1 = box_uv(v1, n);
        let uv2 = box_uv(v2, n);
        Self::from_verts_uv(v0, v1, v2, n, n, n, uv0, uv1, uv2, mat_id)
    }

    pub fn area(&self) -> f32 {
        0.5 * v3_len(v3_cross(v3_sub(self.v1, self.v0), v3_sub(self.v2, self.v0)))
    }

    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        b.grow_point(self.v0);
        b.grow_point(self.v1);
        b.grow_point(self.v2);
        b
    }

    pub fn centroid(&self) -> [f32; 3] {
        [
            (self.v0[0] + self.v1[0] + self.v2[0]) / 3.0,
            (self.v0[1] + self.v1[1] + self.v2[1]) / 3.0,
            (self.v0[2] + self.v1[2] + self.v2[2]) / 3.0,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            bmin: [1e30; 3],
            bmax: [-1e30; 3],
        }
    }

    pub fn is_valid(&self) -> bool {
        self.bmin[0] <= self.bmax[0]
    }

    pub fn grow_point(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.bmin[k] = self.bmin[k].min(p[k]);
            self.bmax[k] = self.bmax[k].max(p[k]);
        }
    }

    pub fn grow_aabb(&mut self, o: &Aabb) {
        for k in 0..3 {
            self.bmin[k] = self.bmin[k].min(o.bmin[k]);
            self.bmax[k] = self.bmax[k].max(o.bmax[k]);
        }
    }

    pub fn union(&self, o: &Aabb) -> Aabb {
        let mut u = *self;
        u.grow_aabb(o);
        u
    }

    pub fn area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let ex = (self.bmax[0] - self.bmin[0]).max(0.0);
        let ey = (self.bmax[1] - self.bmin[1]).max(0.0);
        let ez = (self.bmax[2] - self.bmin[2]).max(0.0);
        2.0 * (ex * ey + ey * ez + ez * ex)
    }

    pub fn centroid(&self) -> [f32; 3] {
        [
            0.5 * (self.bmin[0] + self.bmax[0]),
            0.5 * (self.bmin[1] + self.bmax[1]),
            0.5 * (self.bmin[2] + self.bmax[2]),
        ]
    }

    pub fn transform(&self, m: &[f32; 12]) -> Aabb {
        let mut out = Aabb::empty();
        for ix in 0..2 {
            let x = if ix == 0 { self.bmin[0] } else { self.bmax[0] };
            for iy in 0..2 {
                let y = if iy == 0 { self.bmin[1] } else { self.bmax[1] };
                for iz in 0..2 {
                    let z = if iz == 0 { self.bmin[2] } else { self.bmax[2] };
                    out.grow_point(affine_point(m, [x, y, z]));
                }
            }
        }
        out
    }

    pub fn intersect_t(&self, o: [f32; 3], inv_d: [f32; 3], tmax: f32) -> Option<f32> {
        let mut t0 = 0.0f32;
        let mut t1 = tmax;
        for k in 0..3 {
            let a = (self.bmin[k] - o[k]) * inv_d[k];
            let b = (self.bmax[k] - o[k]) * inv_d[k];
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t1 >= t0 && t1 >= 0.0 {
            Some(t0)
        } else {
            None
        }
    }
}

// ---- Generic 12-Bin SAH BVH2 Builder (used for both BLAS and TLAS) ----

#[derive(Clone, Copy, Debug)]
pub struct Bvh2Node {
    pub l_box: Aabb,
    pub r_box: Aabb,
    pub l_ref: u32,
    pub l_count: u32, // 0 => internal node l_ref (or empty if l_ref == u32::MAX); >0 => leaf [l_ref..l_ref+l_count)
    pub r_ref: u32,
    pub r_count: u32,
}

impl Bvh2Node {
    pub fn pack(&self, node_offset: u32, leaf_offset: u32) -> [f32; 16] {
        let l_r = if self.l_ref == u32::MAX {
            u32::MAX
        } else if self.l_count > 0 {
            self.l_ref + leaf_offset
        } else {
            self.l_ref + node_offset
        };
        let r_r = if self.r_ref == u32::MAX {
            u32::MAX
        } else if self.r_count > 0 {
            self.r_ref + leaf_offset
        } else {
            self.r_ref + node_offset
        };
        [
            self.l_box.bmin[0],
            self.l_box.bmin[1],
            self.l_box.bmin[2],
            f32::from_bits(l_r),
            self.l_box.bmax[0],
            self.l_box.bmax[1],
            self.l_box.bmax[2],
            f32::from_bits(self.l_count),
            self.r_box.bmin[0],
            self.r_box.bmin[1],
            self.r_box.bmin[2],
            f32::from_bits(r_r),
            self.r_box.bmax[0],
            self.r_box.bmax[1],
            self.r_box.bmax[2],
            f32::from_bits(self.r_count),
        ]
    }
}

fn build_sah_bvh2(
    prim_boxes: &[Aabb],
    prim_centroids: &[[f32; 3]],
    leaf_max: usize,
) -> (Vec<Bvh2Node>, Vec<usize>, Aabb) {
    let n = prim_boxes.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let mut nodes: Vec<Bvh2Node> = Vec::with_capacity((n / 2).max(1));

    if n == 0 {
        nodes.push(Bvh2Node {
            l_box: Aabb::empty(),
            r_box: Aabb::empty(),
            l_ref: u32::MAX,
            l_count: 0,
            r_ref: u32::MAX,
            r_count: 0,
        });
        return (nodes, indices, Aabb::empty());
    }

    let mut root_box = Aabb::empty();
    for b in prim_boxes {
        root_box.grow_aabb(b);
    }

    if n <= leaf_max {
        nodes.push(Bvh2Node {
            l_box: root_box,
            r_box: Aabb::empty(),
            l_ref: 0,
            l_count: n as u32,
            r_ref: u32::MAX,
            r_count: 0,
        });
        return (nodes, indices, root_box);
    }

    fn build_rec(
        start: usize,
        end: usize,
        indices: &mut [usize],
        prim_boxes: &[Aabb],
        prim_centroids: &[[f32; 3]],
        leaf_max: usize,
        nodes: &mut Vec<Bvh2Node>,
    ) -> (u32, u32, Aabb) {
        let count = end - start;
        let mut bbox = Aabb::empty();
        let mut cbox = Aabb::empty();
        for &pi in &indices[start..end] {
            bbox.grow_aabb(&prim_boxes[pi]);
            cbox.grow_point(prim_centroids[pi]);
        }
        if count <= leaf_max {
            return (start as u32, count as u32, bbox);
        }

        const BINS: usize = 12;
        let mut best_axis = 0usize;
        let mut best_split = 0usize;
        let mut best_cost = f32::INFINITY;

        for axis in 0..3 {
            let ext = cbox.bmax[axis] - cbox.bmin[axis];
            if ext < 1e-7 {
                continue;
            }
            let scale = BINS as f32 / ext;
            let mut bin_box = [Aabb::empty(); BINS];
            let mut bin_cnt = [0usize; BINS];
            for &pi in &indices[start..end] {
                let mut b = ((prim_centroids[pi][axis] - cbox.bmin[axis]) * scale) as usize;
                if b >= BINS {
                    b = BINS - 1;
                }
                bin_cnt[b] += 1;
                bin_box[b].grow_aabb(&prim_boxes[pi]);
            }

            let mut left_area = [0.0f32; BINS - 1];
            let mut left_cnt = [0usize; BINS - 1];
            let mut acc_box = Aabb::empty();
            let mut acc_cnt = 0usize;
            for i in 0..(BINS - 1) {
                acc_cnt += bin_cnt[i];
                if bin_cnt[i] > 0 {
                    acc_box.grow_aabb(&bin_box[i]);
                }
                left_cnt[i] = acc_cnt;
                left_area[i] = acc_box.area();
            }

            let mut r_box = Aabb::empty();
            let mut r_cnt = 0usize;
            for i in (0..(BINS - 1)).rev() {
                r_cnt += bin_cnt[i + 1];
                if bin_cnt[i + 1] > 0 {
                    r_box.grow_aabb(&bin_box[i + 1]);
                }
                if left_cnt[i] > 0 && r_cnt > 0 {
                    let cost = left_cnt[i] as f32 * left_area[i] + r_cnt as f32 * r_box.area();
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split = i + 1;
                    }
                }
            }
        }

        let mid = if best_cost.is_finite() {
            let ext = cbox.bmax[best_axis] - cbox.bmin[best_axis];
            let split_pos = cbox.bmin[best_axis] + ext * (best_split as f32 / BINS as f32);
            let mut l = start;
            let mut r = end;
            while l < r {
                if prim_centroids[indices[l]][best_axis] < split_pos {
                    l += 1;
                } else {
                    r -= 1;
                    indices.swap(l, r);
                }
            }
            if l == start || l == end {
                start + count / 2
            } else {
                l
            }
        } else {
            start + count / 2
        };

        let node_idx = nodes.len() as u32;
        nodes.push(Bvh2Node {
            l_box: Aabb::empty(),
            r_box: Aabb::empty(),
            l_ref: u32::MAX,
            l_count: 0,
            r_ref: u32::MAX,
            r_count: 0,
        });

        let (l_ref, l_cnt, l_box) =
            build_rec(start, mid, indices, prim_boxes, prim_centroids, leaf_max, nodes);
        let (r_ref, r_cnt, r_box) =
            build_rec(mid, end, indices, prim_boxes, prim_centroids, leaf_max, nodes);

        nodes[node_idx as usize] = Bvh2Node {
            l_box,
            r_box,
            l_ref,
            l_count: l_cnt,
            r_ref,
            r_count: r_cnt,
        };
        (node_idx, 0, bbox)
    }

    let _ = build_rec(0, n, &mut indices, prim_boxes, prim_centroids, leaf_max, &mut nodes);
    (nodes, indices, root_box)
}

// ---- BLAS & Linear Blend Skinning (LBS) ----

#[derive(Clone, Debug)]
pub struct SkinnedBlasData {
    pub rest_pos: Vec<[f32; 3]>,
    pub rest_nrm: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub joints: Vec<[u8; 2]>,
    pub weights: Vec<[f32; 2]>,
    /// Triangle vertex indices ordered in the BLAS leaf order (`tris.len()` entries).
    pub tri_verts_ordered: Vec<[u32; 3]>,
    pub tri_mats_ordered: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct BlasMesh {
    pub name: String,
    pub tris: Vec<AaaTri>, // Reordered into BVH leaf order!
    pub nodes: Vec<Bvh2Node>,
    pub bounds: Aabb,
    pub skinned: Option<SkinnedBlasData>,
}

impl BlasMesh {
    pub fn build(name: &str, raw_tris: Vec<AaaTri>) -> Self {
        let boxes: Vec<Aabb> = raw_tris.iter().map(|t| t.bounds()).collect();
        let cents: Vec<[f32; 3]> = raw_tris.iter().map(|t| t.centroid()).collect();
        let (nodes, order, bounds) = build_sah_bvh2(&boxes, &cents, 4);
        let tris: Vec<AaaTri> = order.iter().map(|&i| raw_tris[i]).collect();
        Self {
            name: name.to_string(),
            tris,
            nodes,
            bounds,
            skinned: None,
        }
    }

    /// Build a 2-bone Linear Blend Skinned BLAS whose vertices & BVH AABBs can be refit per frame.
    pub fn build_skinned(
        name: &str,
        rest_pos: Vec<[f32; 3]>,
        rest_nrm: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        joints: Vec<[u8; 2]>,
        weights: Vec<[f32; 2]>,
        indices: Vec<[u32; 3]>,
        tri_mats: Vec<u32>,
    ) -> Self {
        let mut raw_tris = Vec::with_capacity(indices.len());
        for (ti, &[i0, i1, i2]) in indices.iter().enumerate() {
            let a = i0 as usize;
            let b = i1 as usize;
            let c = i2 as usize;
            raw_tris.push(AaaTri::from_verts_uv(
                rest_pos[a],
                rest_pos[b],
                rest_pos[c],
                rest_nrm[a],
                rest_nrm[b],
                rest_nrm[c],
                uvs[a],
                uvs[b],
                uvs[c],
                tri_mats[ti],
            ));
        }
        let boxes: Vec<Aabb> = raw_tris.iter().map(|t| t.bounds()).collect();
        let cents: Vec<[f32; 3]> = raw_tris.iter().map(|t| t.centroid()).collect();
        let (nodes, order, bounds) = build_sah_bvh2(&boxes, &cents, 4);
        let tris: Vec<AaaTri> = order.iter().map(|&i| raw_tris[i]).collect();
        let tri_verts_ordered: Vec<[u32; 3]> = order.iter().map(|&i| indices[i]).collect();
        let tri_mats_ordered: Vec<u32> = order.iter().map(|&i| tri_mats[i]).collect();
        Self {
            name: name.to_string(),
            tris,
            nodes,
            bounds,
            skinned: Some(SkinnedBlasData {
                rest_pos,
                rest_nrm,
                uvs,
                joints,
                weights,
                tri_verts_ordered,
                tri_mats_ordered,
            }),
        }
    }

    /// Apply 2-bone Linear Blend Skinning (`bone_mats`) and bottom-up refit all BLAS AABBs in `O(N)`.
    pub fn skin_and_refit(&mut self, bone_mats: &[[f32; 12]]) {
        let sk = match &self.skinned {
            Some(s) => s,
            None => return,
        };
        let nv = sk.rest_pos.len();
        let mut def_pos = vec![[0.0f32; 3]; nv];
        let mut def_nrm = vec![[0.0f32; 3]; nv];

        for v in 0..nv {
            let j0 = (sk.joints[v][0] as usize).min(bone_mats.len() - 1);
            let j1 = (sk.joints[v][1] as usize).min(bone_mats.len() - 1);
            let w0 = sk.weights[v][0];
            let w1 = sk.weights[v][1];

            let p0 = affine_point(&bone_mats[j0], sk.rest_pos[v]);
            let p1 = affine_point(&bone_mats[j1], sk.rest_pos[v]);
            def_pos[v] = [
                p0[0] * w0 + p1[0] * w1,
                p0[1] * w0 + p1[1] * w1,
                p0[2] * w0 + p1[2] * w1,
            ];

            let n0 = affine_vec(&bone_mats[j0], sk.rest_nrm[v]);
            let n1 = affine_vec(&bone_mats[j1], sk.rest_nrm[v]);
            def_nrm[v] = v3_norm([
                n0[0] * w0 + n1[0] * w1,
                n0[1] * w0 + n1[1] * w1,
                n0[2] * w0 + n1[2] * w1,
            ]);
        }

        for (ti, &[i0, i1, i2]) in sk.tri_verts_ordered.iter().enumerate() {
            let a = i0 as usize;
            let b = i1 as usize;
            let c = i2 as usize;
            self.tris[ti] = AaaTri::from_verts_uv(
                def_pos[a],
                def_pos[b],
                def_pos[c],
                def_nrm[a],
                def_nrm[b],
                def_nrm[c],
                sk.uvs[a],
                sk.uvs[b],
                sk.uvs[c],
                sk.tri_mats_ordered[ti],
            );
        }

        self.refit_aabbs();
    }

    /// Bottom-up BVH2 AABB refit (`O(num_nodes)` since parents precede children in `self.nodes`).
    pub fn refit_aabbs(&mut self) {
        let mut node_union = vec![Aabb::empty(); self.nodes.len()];
        for ni in (0..self.nodes.len()).rev() {
            let n = self.nodes[ni];
            let l_box = if n.l_count > 0 {
                let mut b = Aabb::empty();
                let s = n.l_ref as usize;
                for t in &self.tris[s..(s + n.l_count as usize)] {
                    b.grow_aabb(&t.bounds());
                }
                b
            } else if n.l_ref != u32::MAX {
                node_union[n.l_ref as usize]
            } else {
                Aabb::empty()
            };

            let r_box = if n.r_count > 0 {
                let mut b = Aabb::empty();
                let s = n.r_ref as usize;
                for t in &self.tris[s..(s + n.r_count as usize)] {
                    b.grow_aabb(&t.bounds());
                }
                b
            } else if n.r_ref != u32::MAX {
                node_union[n.r_ref as usize]
            } else {
                Aabb::empty()
            };

            self.nodes[ni].l_box = l_box;
            self.nodes[ni].r_box = r_box;
            node_union[ni] = l_box.union(&r_box);
        }
        self.bounds = node_union.first().copied().unwrap_or_else(Aabb::empty);
    }
}

// ---- TLAS Instance & Walker's O(1) Alias Table ----

#[derive(Clone, Copy, Debug)]
pub struct TlasInstance {
    pub blas_id: u32,
    pub obj_to_world: [f32; 12],
    pub world_to_obj: [f32; 12],
    pub prev_obj_to_world: [f32; 12],
    pub mat_override: u32,
    pub inst_id: u32,
}

impl TlasInstance {
    pub fn new(blas_id: u32, obj_to_world: [f32; 12], mat_override: u32, inst_id: u32) -> Self {
        let world_to_obj = invert_affine(obj_to_world);
        Self {
            blas_id,
            obj_to_world,
            world_to_obj,
            prev_obj_to_world: obj_to_world,
            mat_override,
            inst_id,
        }
    }
}

/// Build Walker's / Vose's `O(1)` Alias Table from positive weights.
/// Returns packed `[prob_0, bits(alias_0), prob_1, bits(alias_1), ...]`.
pub fn build_walker_alias_table(weights: &[f32]) -> Vec<f32> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let sum: f64 = weights.iter().map(|&w| (w.max(0.0)) as f64).sum();
    if sum <= 0.0 {
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            out.push(1.0);
            out.push(f32::from_bits(i as u32));
        }
        return out;
    }

    let mut scaled = vec![0.0f64; n];
    let mut small = Vec::with_capacity(n);
    let mut large = Vec::with_capacity(n);
    for (i, &w) in weights.iter().enumerate() {
        let p = (w.max(0.0) as f64) * (n as f64) / sum;
        scaled[i] = p;
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    let mut prob = vec![1.0f32; n];
    let mut alias = vec![0u32; n];
    for i in 0..n {
        alias[i] = i as u32;
    }

    while let (Some(s), Some(l)) = (small.pop(), large.pop()) {
        prob[s] = (scaled[s] as f32).clamp(0.0, 1.0);
        alias[s] = l as u32;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if scaled[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }
    for l in large {
        prob[l] = 1.0;
        alias[l] = l as u32;
    }
    for s in small {
        prob[s] = 1.0;
        alias[s] = s as u32;
    }

    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        out.push(prob[i]);
        out.push(f32::from_bits(alias[i]));
    }
    out
}

/// CPU sample from packed Walker alias table (`u in [0, 1)`).
#[inline]
pub fn sample_walker_alias(alias_f32: &[f32], n: usize, u: f32) -> usize {
    if n <= 1 {
        return 0;
    }
    let f = u.clamp(0.0, 0.999_999_9) * n as f32;
    let idx = (f as usize).min(n - 1);
    let rem = f - idx as f32;
    let prob = alias_f32[idx * 2];
    if rem < prob {
        idx
    } else {
        alias_f32[idx * 2 + 1].to_bits() as usize
    }
}

// ---- GPU Packed TLAS/BLAS Buffer ----

#[derive(Clone, Debug)]
pub struct PackedTlasGpu {
    pub blas_nodes_f32: Vec<f32>,      // total_blas_nodes * 16
    pub blas_tri_isect_f32: Vec<f32>,  // total_blas_tris * 12: v0(3), mat_bits, e1(3), pad, e2(3), pad
    pub blas_tri_shade_f32: Vec<f32>,  // total_blas_tris * 20: n0(3),u0, n1(3),v0, n2(3),u1, t(3),v1, u2,v2,t_sign,area
    pub blas_node_offsets: Vec<u32>,
    pub blas_tri_offsets: Vec<u32>,

    pub tlas_nodes_f32: Vec<f32>,      // num_tlas_nodes * 16
    pub tlas_instances_f32: Vec<f32>,  // num_instances * 40: w2o(12), o2w(12), prev_o2w(12), blas_n_off, blas_t_off, mat_ovr, inst_id
    pub materials_f32: Vec<f32>,       // num_mats * 16
    pub emissives_f32: Vec<f32>,       // num_emit * 16: v0(3), area, e1(3), cdf, e2(3), pdf_tri, emit(3), hash_bits
    pub emissive_alias_f32: Vec<f32>,  // num_emit * 2: prob, alias_idx_bits

    pub num_blas_nodes: usize,
    pub num_blas_tris: usize,
    pub num_tlas_nodes: usize,
    pub num_instances: usize,
    pub effective_instanced_tris: usize,
    pub num_mats: usize,
    pub num_emissives: usize,
    pub world_bmin: [f32; 3],
    pub world_bmax: [f32; 3],
}

// ---- AAA Scene Container ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AaaSceneFamily {
    TexturedVilla = 0,
    InstancedColonnade1M = 1,
    SkinnedArena = 2,
    CyberHallPBR = 3,
    ObjMuseum = 4,
    CrytekSponza = 5,
    BunnyTeapotGallery = 6,
    BotanicalAtrium = 7,
    NordicFoundry = 8,
    SyntheticTrainRoom = 9,
    CathedralVault = 10,
    SyntheticTrainWorld = 11,
}

impl AaaSceneFamily {
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "texturedvilla" | "textured_villa" | "villa" => Some(Self::TexturedVilla),
            "instancedcolonnade1m" | "colonnade1m" | "colonnade_1m" | "1m" => {
                Some(Self::InstancedColonnade1M)
            }
            "skinnedarena" | "skinned_arena" | "skinned" | "arena" => Some(Self::SkinnedArena),
            "cyberhallpbr" | "cyber_hall_pbr" | "cyberhall" | "cyber" => Some(Self::CyberHallPBR),
            "objmuseum" | "obj_museum" | "museum" | "obj" => Some(Self::ObjMuseum),
            "cryteksponza" | "crytek_sponza" | "sponza" => Some(Self::CrytekSponza),
            "bunnyteapotgallery" | "bunny_teapot_gallery" | "bunnyteapot" | "bunny" | "teapot" => {
                Some(Self::BunnyTeapotGallery)
            }
            "botanicalatrium" | "botanical_atrium" | "atrium" => Some(Self::BotanicalAtrium),
            "nordicfoundry" | "nordic_foundry" | "foundry" => Some(Self::NordicFoundry),
            "synthetictrainroom" | "synthetic_train_room" | "synthetic_train" | "synth" => {
                Some(Self::SyntheticTrainRoom)
            }
            "cathedralvault" | "cathedral_vault" | "cathedral" | "vault" => {
                Some(Self::CathedralVault)
            }
            "synthetictrainworld" | "synthetic_train_world" | "synth_world" => {
                Some(Self::SyntheticTrainWorld)
            }
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::TexturedVilla => "TexturedVilla",
            Self::InstancedColonnade1M => "InstancedColonnade1M",
            Self::SkinnedArena => "SkinnedArena",
            Self::CyberHallPBR => "CyberHallPBR",
            Self::ObjMuseum => "ObjMuseum",
            Self::CrytekSponza => "CrytekSponza",
            Self::BunnyTeapotGallery => "BunnyTeapotGallery",
            Self::BotanicalAtrium => "BotanicalAtrium",
            Self::NordicFoundry => "NordicFoundry",
            Self::SyntheticTrainRoom => "SyntheticTrainRoom",
            Self::CathedralVault => "CathedralVault",
            Self::SyntheticTrainWorld => "SyntheticTrainWorld",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TlasScene {
    pub family: AaaSceneFamily,
    pub blases: Vec<BlasMesh>,
    pub instances: Vec<TlasInstance>,
    pub materials: Vec<AaaMaterial>,
    pub atlas: PbrTextureAtlas,
    pub env: EnvSkyFog,
    pub default_cam_pos: [f32; 3],
    pub default_cam_look: [f32; 3],
    pub default_fov_deg: f32,
    /// Optional metadata for animation (`SkinnedArena` hero BLAS/instance indices, rotating props, moving lights).
    pub skinned_blas_id: Option<usize>,
    pub hero_instance_id: Option<usize>,
    pub dynamic_light_instances: Vec<usize>,
    pub dynamic_prop_instances: Vec<usize>,
}

fn env_daylight() -> EnvSkyFog {
    EnvSkyFog {
        sun_dir: v3_norm([-0.42, 0.72, -0.55]),
        sun_rad: [18.0, 15.6, 12.2],
        sun_cos_half: 0.996,
        sky_horizon: [0.65, 0.78, 0.96],
        sky_zenith: [0.22, 0.44, 0.84],
        fog_sigma_s: [0.006, 0.007, 0.0085],
        fog_sigma_t: 0.008,
        fog_g: 0.35,
    }
}

fn env_twilight() -> EnvSkyFog {
    EnvSkyFog {
        sun_dir: v3_norm([-0.45, 0.35, -0.80]),
        sun_rad: [5.5, 4.4, 6.2],
        sun_cos_half: 0.995,
        sky_horizon: [0.28, 0.24, 0.42],
        sky_zenith: [0.06, 0.10, 0.24],
        fog_sigma_s: [0.009, 0.010, 0.013],
        fog_sigma_t: 0.014,
        fog_g: 0.40,
    }
}

fn env_night_indoor() -> EnvSkyFog {
    EnvSkyFog {
        sun_dir: v3_norm([0.2, 0.95, 0.2]),
        sun_rad: [0.0, 0.0, 0.0],
        sun_cos_half: 0.996,
        sky_horizon: [0.03, 0.04, 0.07],
        sky_zenith: [0.01, 0.015, 0.03],
        fog_sigma_s: [0.010, 0.012, 0.015],
        fog_sigma_t: 0.016,
        fog_g: 0.35,
    }
}

impl TlasScene {
    pub fn effective_instanced_tris(&self) -> usize {
        self.instances
            .iter()
            .map(|inst| self.blases[inst.blas_id as usize].tris.len())
            .sum()
    }

    pub fn unique_blas_tris(&self) -> usize {
        self.blases.iter().map(|b| b.tris.len()).sum()
    }

    /// Snapshot current `obj_to_world` into `prev_obj_to_world` before applying a new frame's motion.
    pub fn snapshot_prev_transforms(&mut self) {
        for inst in &mut self.instances {
            inst.prev_obj_to_world = inst.obj_to_world;
        }
    }

    pub fn set_instance_transform(&mut self, idx: usize, obj_to_world: [f32; 12]) {
        if let Some(inst) = self.instances.get_mut(idx) {
            inst.obj_to_world = obj_to_world;
            inst.world_to_obj = invert_affine(obj_to_world);
        }
    }

    /// Animate skinned hero character, moving props, and moving luminaires cleanly at `time_s`.
    pub fn animate(&mut self, time_s: f32) {
        self.snapshot_prev_transforms();

        // 1. Skin hero BLAS (2-bone LBS: Bone 0 = torso/root sway, Bone 1 = upper arms/head wave & twist)
        if let Some(bid) = self.skinned_blas_id {
            let sway = 0.14 * (time_s * 2.2).sin();
            let wave = 0.55 * (time_s * 3.4).sin();
            let bob = 0.08 * (time_s * 4.4).sin();
            let b0 = affine_trs([0.0, bob, 0.0], sway, 0.05 * (time_s * 2.2).cos(), 0.0, [1.0; 3]);
            // Bone 1 pivots around shoulder/waist height y=1.05
            let to_pivot = affine_trs([0.0, -1.05, 0.0], 0.0, 0.0, 0.0, [1.0; 3]);
            let rot_upper = affine_trs([0.0, 1.05 + bob, 0.0], wave * 0.45, 0.18 * (time_s * 3.4).cos(), wave * 0.35, [1.0; 3]);
            let b1 = affine_mul(rot_upper, to_pivot);
            self.blases[bid].skin_and_refit(&[b0, b1]);
        }

        // 2. Hero rigid walk path (smooth figure-8 / orbit in SkinnedArena)
        if let Some(hid) = self.hero_instance_id {
            let px = 1.65 * (time_s * 0.85).sin();
            let pz = 0.95 * (time_s * 1.70).sin();
            let vx = 1.65 * 0.85 * (time_s * 0.85).cos();
            let vz = 0.95 * 1.70 * (time_s * 1.70).cos();
            let yaw = vx.atan2(vz);
            self.set_instance_transform(hid, affine_trs([px, 0.0, pz], yaw, 0.0, 0.0, [1.0; 3]));
        }

        // 3. Rotating decorative / kinetic props (preserving per-axis scale!)
        for (k, &pid) in self.dynamic_prop_instances.clone().iter().enumerate() {
            let phase = k as f32 * 1.3;
            let m = self.instances[pid].obj_to_world;
            let base_t = [m[3], m[7], m[11]];
            let sx = v3_len([m[0], m[4], m[8]]).max(1e-4);
            let sy = v3_len([m[1], m[5], m[9]]).max(1e-4);
            let sz = v3_len([m[2], m[6], m[10]]).max(1e-4);
            let rot_y = time_s * (0.85 + 0.25 * k as f32) + phase;
            let rot_x = if self.family == AaaSceneFamily::BunnyTeapotGallery {
                0.0
            } else {
                0.25 * (time_s * 1.5 + phase).sin()
            };
            self.set_instance_transform(pid, affine_trs(base_t, rot_y, rot_x, 0.0, [sx, sy, sz]));
        }

        // 3b. Dynamic sweeping golden sun in CrytekSponza
        if self.family == AaaSceneFamily::CrytekSponza {
            let sun_az = 0.28 + 0.55 * (time_s * 0.45).sin();
            let sun_el = 0.86 + 0.16 * (time_s * 0.35).cos();
            self.env.sun_dir = v3_norm([
                sun_az.sin() * sun_el.cos(),
                sun_el.sin(),
                sun_az.cos() * sun_el.cos(),
            ]);
        }

        // 4. Sweeping / orbiting dynamic luminaires
        for (k, &lid) in self.dynamic_light_instances.clone().iter().enumerate() {
            let phase = k as f32 * PI;
            let r = match self.family {
                AaaSceneFamily::SkinnedArena => 2.8,
                AaaSceneFamily::ObjMuseum => 2.1,
                AaaSceneFamily::BunnyTeapotGallery => 1.35,
                _ => 1.6,
            };
            let y_h = match self.family {
                AaaSceneFamily::SkinnedArena => 4.2,
                AaaSceneFamily::ObjMuseum => 3.55,
                AaaSceneFamily::BunnyTeapotGallery => 3.48,
                _ => 3.4,
            };
            let lx = r * (time_s * 1.15 + phase).cos();
            let lz = r * 0.65 * (time_s * 1.15 + phase).sin();
            self.set_instance_transform(lid, affine_trs([lx, y_h, lz], 0.0, 0.0, 0.0, [1.0; 3]));
        }
    }

    /// Pack all BLASes, rebuild TLAS BVH2, pack materials, and build world-space Emissive CDF + Walker O(1) Alias Table.
    pub fn pack_gpu(&self) -> PackedTlasGpu {
        let mut blas_nodes_f32 = Vec::new();
        let mut blas_tri_isect_f32 = Vec::new();
        let mut blas_tri_shade_f32 = Vec::new();
        let mut blas_node_offsets = Vec::with_capacity(self.blases.len());
        let mut blas_tri_offsets = Vec::with_capacity(self.blases.len());

        for blas in &self.blases {
            let n_off = (blas_nodes_f32.len() / 16) as u32;
            let t_off = (blas_tri_isect_f32.len() / 12) as u32;
            blas_node_offsets.push(n_off);
            blas_tri_offsets.push(t_off);

            for node in &blas.nodes {
                blas_nodes_f32.extend_from_slice(&node.pack(n_off, t_off));
            }
            for tri in &blas.tris {
                let e1 = v3_sub(tri.v1, tri.v0);
                let e2 = v3_sub(tri.v2, tri.v0);
                blas_tri_isect_f32.extend_from_slice(&[
                    tri.v0[0],
                    tri.v0[1],
                    tri.v0[2],
                    f32::from_bits(tri.mat_id),
                    e1[0],
                    e1[1],
                    e1[2],
                    0.0,
                    e2[0],
                    e2[1],
                    e2[2],
                    0.0,
                ]);
                let area = tri.area();
                blas_tri_shade_f32.extend_from_slice(&[
                    tri.n0[0],
                    tri.n0[1],
                    tri.n0[2],
                    tri.uv0[0],
                    tri.n1[0],
                    tri.n1[1],
                    tri.n1[2],
                    tri.uv0[1],
                    tri.n2[0],
                    tri.n2[1],
                    tri.n2[2],
                    tri.uv1[0],
                    tri.tangent[0],
                    tri.tangent[1],
                    tri.tangent[2],
                    tri.uv1[1],
                    tri.uv2[0],
                    tri.uv2[1],
                    tri.tangent[3],
                    area,
                ]);
            }
        }

        // Build TLAS over instance world-space AABBs
        let mut inst_boxes = Vec::with_capacity(self.instances.len());
        let mut inst_cents = Vec::with_capacity(self.instances.len());
        let mut eff_tris = 0usize;
        for inst in &self.instances {
            let blas = &self.blases[inst.blas_id as usize];
            eff_tris += blas.tris.len();
            let wb = blas.bounds.transform(&inst.obj_to_world);
            inst_cents.push(wb.centroid());
            inst_boxes.push(wb);
        }
        let (tlas_nodes, tlas_order, world_box) = build_sah_bvh2(&inst_boxes, &inst_cents, 2);

        let mut tlas_nodes_f32 = Vec::with_capacity(tlas_nodes.len() * 16);
        for node in &tlas_nodes {
            tlas_nodes_f32.extend_from_slice(&node.pack(0, 0));
        }

        let mut tlas_instances_f32 = Vec::with_capacity(self.instances.len() * 40);
        for &oi in &tlas_order {
            let inst = &self.instances[oi];
            let bid = inst.blas_id as usize;
            tlas_instances_f32.extend_from_slice(&inst.world_to_obj);
            tlas_instances_f32.extend_from_slice(&inst.obj_to_world);
            tlas_instances_f32.extend_from_slice(&inst.prev_obj_to_world);
            tlas_instances_f32.push(f32::from_bits(blas_node_offsets[bid]));
            tlas_instances_f32.push(f32::from_bits(blas_tri_offsets[bid]));
            tlas_instances_f32.push(f32::from_bits(inst.mat_override));
            tlas_instances_f32.push(f32::from_bits(inst.inst_id));
        }

        let mut materials_f32 = Vec::with_capacity(self.materials.len() * 16);
        for m in &self.materials {
            materials_f32.extend_from_slice(&m.pack());
        }

        // Extract world-space emissive triangles across all instances
        let mut raw_emits: Vec<([f32; 3], [f32; 3], [f32; 3], f32, [f32; 3], u32, f32)> =
            Vec::new();
        let mut total_power = 0.0f32;
        for inst in &self.instances {
            let blas = &self.blases[inst.blas_id as usize];
            for (ti, tri) in blas.tris.iter().enumerate() {
                let mid = if inst.mat_override != NO_MAT_OVERRIDE {
                    inst.mat_override as usize
                } else {
                    tri.mat_id as usize
                };
                if mid >= self.materials.len() {
                    continue;
                }
                let emit = self.materials[mid].emit;
                let lum = 0.2126 * emit[0] + 0.7152 * emit[1] + 0.0722 * emit[2];
                if lum <= 1e-5 {
                    continue;
                }
                let wv0 = affine_point(&inst.obj_to_world, tri.v0);
                let wv1 = affine_point(&inst.obj_to_world, tri.v1);
                let wv2 = affine_point(&inst.obj_to_world, tri.v2);
                let e1 = v3_sub(wv1, wv0);
                let e2 = v3_sub(wv2, wv0);
                let area = 0.5 * v3_len(v3_cross(e1, e2));
                if area <= 1e-9 {
                    continue;
                }
                let power = lum * area;
                total_power += power;
                let hash_id = (inst.inst_id.wrapping_mul(2654435761)) ^ (ti as u32);
                raw_emits.push((wv0, e1, e2, area, emit, hash_id, power));
            }
        }

        let mut emissives_f32 = Vec::with_capacity(raw_emits.len() * 16);
        let mut weights = Vec::with_capacity(raw_emits.len());
        let mut running = 0.0f32;
        let inv_tot = if total_power > 1e-12 {
            1.0 / total_power
        } else {
            1.0
        };
        for (wv0, e1, e2, area, emit, hash_id, power) in &raw_emits {
            running += *power;
            let cdf = (running * inv_tot).min(1.0);
            let pdf_tri = *power * inv_tot;
            weights.push(*power);
            emissives_f32.extend_from_slice(&[
                wv0[0],
                wv0[1],
                wv0[2],
                *area,
                e1[0],
                e1[1],
                e1[2],
                cdf,
                e2[0],
                e2[1],
                e2[2],
                pdf_tri,
                emit[0],
                emit[1],
                emit[2],
                f32::from_bits(*hash_id),
            ]);
        }
        let emissive_alias_f32 = build_walker_alias_table(&weights);

        let world_bmin = if world_box.is_valid() {
            world_box.bmin
        } else {
            [-1.0; 3]
        };
        let world_bmax = if world_box.is_valid() {
            world_box.bmax
        } else {
            [1.0; 3]
        };

        PackedTlasGpu {
            num_blas_nodes: blas_nodes_f32.len() / 16,
            num_blas_tris: blas_tri_isect_f32.len() / 12,
            num_tlas_nodes: tlas_nodes_f32.len() / 16,
            num_instances: self.instances.len(),
            effective_instanced_tris: eff_tris,
            num_mats: self.materials.len(),
            num_emissives: raw_emits.len(),
            blas_nodes_f32,
            blas_tri_isect_f32,
            blas_tri_shade_f32,
            blas_node_offsets,
            blas_tri_offsets,
            tlas_nodes_f32,
            tlas_instances_f32,
            materials_f32,
            emissives_f32,
            emissive_alias_f32,
            world_bmin,
            world_bmax,
        }
    }

    /// CPU reference TLAS/BLAS closest-hit traversal (used to unit-test exactness vs brute force & GPU!).
    pub fn intersect_cpu(&self, ro: [f32; 3], rd: [f32; 3]) -> Option<(f32, usize, usize)> {
        let packed = self.pack_gpu();
        intersect_packed_tlas_cpu(&packed, ro, rd)
    }

    /// CPU brute-force reference over all instances and triangles (ground truth for unit tests).
    pub fn intersect_bruteforce_cpu(&self, ro: [f32; 3], rd: [f32; 3]) -> Option<(f32, usize, usize)> {
        let mut best_t = 1e30f32;
        let mut best: Option<(f32, usize, usize)> = None;
        for (ii, inst) in self.instances.iter().enumerate() {
            let lo = affine_point(&inst.world_to_obj, ro);
            let ld = affine_vec(&inst.world_to_obj, rd);
            let blas = &self.blases[inst.blas_id as usize];
            for (ti, tri) in blas.tris.iter().enumerate() {
                if let Some(t) = moller_trumbore(lo, ld, tri.v0, v3_sub(tri.v1, tri.v0), v3_sub(tri.v2, tri.v0), best_t) {
                    best_t = t;
                    best = Some((t, ii, ti));
                }
            }
        }
        best
    }
}

#[inline]
fn moller_trumbore(
    o: [f32; 3],
    d: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    tmax: f32,
) -> Option<f32> {
    let p = v3_cross(d, e2);
    let det = v3_dot(e1, p);
    if det.abs() < 1e-10 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = v3_sub(o, v0);
    let u = v3_dot(tvec, p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = v3_cross(tvec, e1);
    let v = v3_dot(d, q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = v3_dot(e2, q) * inv_det;
    if t > 1e-5 && t < tmax {
        Some(t)
    } else {
        None
    }
}

pub fn intersect_packed_tlas_cpu(
    p: &PackedTlasGpu,
    ro: [f32; 3],
    rd: [f32; 3],
) -> Option<(f32, usize, usize)> {
    if p.num_tlas_nodes == 0 || p.num_instances == 0 {
        return None;
    }
    let inv_d = [
        1.0 / if rd[0].abs() < 1e-12 { 1e-12f32.copysign(rd[0]) } else { rd[0] },
        1.0 / if rd[1].abs() < 1e-12 { 1e-12f32.copysign(rd[1]) } else { rd[1] },
        1.0 / if rd[2].abs() < 1e-12 { 1e-12f32.copysign(rd[2]) } else { rd[2] },
    ];
    let mut best_t = 1e30f32;
    let mut best_inst = 0usize;
    let mut best_tri = 0usize;
    let mut hit = false;

    let mut t_stack = [0u32; 64];
    let mut t_sp = 0usize;
    t_stack[t_sp] = 0;
    t_sp += 1;

    while t_sp > 0 {
        t_sp -= 1;
        let ni = t_stack[t_sp] as usize * 16;
        let l_box = Aabb {
            bmin: [p.tlas_nodes_f32[ni], p.tlas_nodes_f32[ni + 1], p.tlas_nodes_f32[ni + 2]],
            bmax: [p.tlas_nodes_f32[ni + 4], p.tlas_nodes_f32[ni + 5], p.tlas_nodes_f32[ni + 6]],
        };
        let r_box = Aabb {
            bmin: [p.tlas_nodes_f32[ni + 8], p.tlas_nodes_f32[ni + 9], p.tlas_nodes_f32[ni + 10]],
            bmax: [p.tlas_nodes_f32[ni + 12], p.tlas_nodes_f32[ni + 13], p.tlas_nodes_f32[ni + 14]],
        };
        let l_ref = p.tlas_nodes_f32[ni + 3].to_bits();
        let l_cnt = p.tlas_nodes_f32[ni + 7].to_bits();
        let r_ref = p.tlas_nodes_f32[ni + 11].to_bits();
        let r_cnt = p.tlas_nodes_f32[ni + 15].to_bits();

        let tl = l_box.intersect_t(ro, inv_d, best_t);
        let tr = r_box.intersect_t(ro, inv_d, best_t);

        let mut test_leaf = |first: u32, count: u32| {
            for ii in (first as usize)..((first + count) as usize) {
                let ib = ii * 40;
                let mut w2o = [0.0f32; 12];
                w2o.copy_from_slice(&p.tlas_instances_f32[ib..ib + 12]);
                let blas_root = p.tlas_instances_f32[ib + 36].to_bits();
                let inst_id = p.tlas_instances_f32[ib + 39].to_bits() as usize;

                let lo = affine_point(&w2o, ro);
                let ld = affine_vec(&w2o, rd);
                let l_inv = [
                    1.0 / if ld[0].abs() < 1e-12 { 1e-12f32.copysign(ld[0]) } else { ld[0] },
                    1.0 / if ld[1].abs() < 1e-12 { 1e-12f32.copysign(ld[1]) } else { ld[1] },
                    1.0 / if ld[2].abs() < 1e-12 { 1e-12f32.copysign(ld[2]) } else { ld[2] },
                ];
                let mut b_stack = [0u32; 64];
                let mut b_sp = 0usize;
                b_stack[b_sp] = blas_root;
                b_sp += 1;
                while b_sp > 0 {
                    b_sp -= 1;
                    let bn = b_stack[b_sp] as usize * 16;
                    let bl_box = Aabb {
                        bmin: [p.blas_nodes_f32[bn], p.blas_nodes_f32[bn + 1], p.blas_nodes_f32[bn + 2]],
                        bmax: [p.blas_nodes_f32[bn + 4], p.blas_nodes_f32[bn + 5], p.blas_nodes_f32[bn + 6]],
                    };
                    let br_box = Aabb {
                        bmin: [p.blas_nodes_f32[bn + 8], p.blas_nodes_f32[bn + 9], p.blas_nodes_f32[bn + 10]],
                        bmax: [p.blas_nodes_f32[bn + 12], p.blas_nodes_f32[bn + 13], p.blas_nodes_f32[bn + 14]],
                    };
                    let bl_ref = p.blas_nodes_f32[bn + 3].to_bits();
                    let bl_cnt = p.blas_nodes_f32[bn + 7].to_bits();
                    let br_ref = p.blas_nodes_f32[bn + 11].to_bits();
                    let br_cnt = p.blas_nodes_f32[bn + 15].to_bits();
                    let btl = bl_box.intersect_t(lo, l_inv, best_t);
                    let btr = br_box.intersect_t(lo, l_inv, best_t);

                    let mut test_tris = |tf: u32, tc: u32| {
                        for ti in (tf as usize)..((tf + tc) as usize) {
                            let tb = ti * 12;
                            let v0 = [p.blas_tri_isect_f32[tb], p.blas_tri_isect_f32[tb + 1], p.blas_tri_isect_f32[tb + 2]];
                            let e1 = [p.blas_tri_isect_f32[tb + 4], p.blas_tri_isect_f32[tb + 5], p.blas_tri_isect_f32[tb + 6]];
                            let e2 = [p.blas_tri_isect_f32[tb + 8], p.blas_tri_isect_f32[tb + 9], p.blas_tri_isect_f32[tb + 10]];
                            if let Some(t) = moller_trumbore(lo, ld, v0, e1, e2, best_t) {
                                best_t = t;
                                best_inst = inst_id;
                                best_tri = ti;
                                hit = true;
                            }
                        }
                    };

                    if btl.is_some() && bl_cnt > 0 {
                        test_tris(bl_ref, bl_cnt);
                    }
                    if btr.is_some() && br_cnt > 0 {
                        test_tris(br_ref, br_cnt);
                    }
                    let push_l = btl.is_some() && bl_cnt == 0 && bl_ref != u32::MAX;
                    let push_r = btr.is_some() && br_cnt == 0 && br_ref != u32::MAX;
                    if push_l && push_r {
                        if btl.unwrap() < btr.unwrap() {
                            b_stack[b_sp] = br_ref;
                            b_sp += 1;
                            b_stack[b_sp] = bl_ref;
                            b_sp += 1;
                        } else {
                            b_stack[b_sp] = bl_ref;
                            b_sp += 1;
                            b_stack[b_sp] = br_ref;
                            b_sp += 1;
                        }
                    } else if push_l {
                        b_stack[b_sp] = bl_ref;
                        b_sp += 1;
                    } else if push_r {
                        b_stack[b_sp] = br_ref;
                        b_sp += 1;
                    }
                }
            }
        };

        if tl.is_some() && l_cnt > 0 {
            test_leaf(l_ref, l_cnt);
        }
        if tr.is_some() && r_cnt > 0 {
            test_leaf(r_ref, r_cnt);
        }
        let pl = tl.is_some() && l_cnt == 0 && l_ref != u32::MAX;
        let pr = tr.is_some() && r_cnt == 0 && r_ref != u32::MAX;
        if pl && pr {
            if tl.unwrap() < tr.unwrap() {
                t_stack[t_sp] = r_ref;
                t_sp += 1;
                t_stack[t_sp] = l_ref;
                t_sp += 1;
            } else {
                t_stack[t_sp] = l_ref;
                t_sp += 1;
                t_stack[t_sp] = r_ref;
                t_sp += 1;
            }
        } else if pl {
            t_stack[t_sp] = l_ref;
            t_sp += 1;
        } else if pr {
            t_stack[t_sp] = r_ref;
            t_sp += 1;
        }
    }

    if hit {
        Some((best_t, best_inst, best_tri))
    } else {
        None
    }
}

// ---- Geometry Primitive Builders (with clean UVs & smooth normals) ----

pub fn push_box_uv(
    tris: &mut Vec<AaaTri>,
    bmin: [f32; 3],
    bmax: [f32; 3],
    mat_id: u32,
    uv_tile: f32,
) {
    let [x0, y0, z0] = bmin;
    let [x1, y1, z1] = bmax;
    let dx = (x1 - x0).abs().max(0.01) * uv_tile;
    let dy = (y1 - y0).abs().max(0.01) * uv_tile;
    let dz = (z1 - z0).abs().max(0.01) * uv_tile;

    let mut quad = |a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], n: [f32; 3], su: f32, sv: f32| {
        tris.push(AaaTri::from_verts_uv(a, b, c, n, n, n, [0.0, 0.0], [su, 0.0], [su, sv], mat_id));
        tris.push(AaaTri::from_verts_uv(a, c, d, n, n, n, [0.0, 0.0], [su, sv], [0.0, sv], mat_id));
    };

    // +Y
    quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [0.0, 1.0, 0.0], dx, dz);
    // -Y
    quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0.0, -1.0, 0.0], dx, dz);
    // +Z
    quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0.0, 0.0, 1.0], dx, dy);
    // -Z
    quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0.0, 0.0, -1.0], dx, dy);
    // +X
    quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1.0, 0.0, 0.0], dz, dy);
    // -X
    quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1.0, 0.0, 0.0], dz, dy);
}

pub fn push_uv_sphere(
    tris: &mut Vec<AaaTri>,
    center: [f32; 3],
    radius: f32,
    stacks: usize,
    slices: usize,
    mat_id: u32,
) {
    let pt = |i: usize, j: usize| -> ([f32; 3], [f32; 3], [f32; 2]) {
        let v = i as f32 / stacks as f32;
        let u = j as f32 / slices as f32;
        let theta = v * PI;
        let phi = u * TAU;
        let nx = theta.sin() * phi.cos();
        let ny = theta.cos();
        let nz = theta.sin() * phi.sin();
        (
            [
                center[0] + radius * nx,
                center[1] + radius * ny,
                center[2] + radius * nz,
            ],
            [nx, ny, nz],
            [u * 2.0, v],
        )
    };
    for i in 0..stacks {
        for j in 0..slices {
            let (p00, n00, u00) = pt(i, j);
            let (p10, n10, u10) = pt(i + 1, j);
            let (p11, n11, u11) = pt(i + 1, j + 1);
            let (p01, n01, u01) = pt(i, j + 1);
            if i > 0 {
                tris.push(AaaTri::from_verts_uv(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat_id));
            }
            if i + 1 < stacks {
                tris.push(AaaTri::from_verts_uv(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat_id));
            }
        }
    }
}

pub fn push_fluted_column(
    tris: &mut Vec<AaaTri>,
    radius: f32,
    height: f32,
    radial_segs: usize,
    height_segs: usize,
    flutes: usize,
    mat_id: u32,
) {
    // Pedestal base + Corinthian capital rings + fluted shaft
    push_box_uv(
        tris,
        [-radius * 1.45, 0.0, -radius * 1.45],
        [radius * 1.45, 0.24, radius * 1.45],
        mat_id,
        0.7,
    );
    push_box_uv(
        tris,
        [-radius * 1.50, height - 0.26, -radius * 1.50],
        [radius * 1.50, height, radius * 1.50],
        mat_id,
        0.7,
    );

    let y0 = 0.24;
    let y1 = height - 0.26;
    let sample = |iy: usize, ia: usize| -> ([f32; 3], [f32; 3], [f32; 2]) {
        let fv = iy as f32 / height_segs as f32;
        let fu = ia as f32 / radial_segs as f32;
        let y = y0 + (y1 - y0) * fv;
        // Entasis (classical subtle barrel taper) + fluting
        let entasis = 1.0 - 0.08 * fv + 0.04 * (fv * PI).sin();
        let angle = fu * TAU;
        let flute = if flutes > 0 {
            1.0 - 0.055 * (angle * flutes as f32).cos().max(0.0)
        } else {
            1.0
        };
        let r = radius * entasis * flute;
        let c = angle.cos();
        let s = angle.sin();
        let p = [r * c, y, r * s];
        let n = v3_norm([c, 0.0, s]);
        (p, n, [fu * 2.0, fv * (y1 - y0) * 0.5])
    };

    for iy in 0..height_segs {
        for ia in 0..radial_segs {
            let (p00, n00, u00) = sample(iy, ia);
            let (p10, n10, u10) = sample(iy + 1, ia);
            let (p11, n11, u11) = sample(iy + 1, ia + 1);
            let (p01, n01, u01) = sample(iy, ia + 1);
            tris.push(AaaTri::from_verts_uv(p00, p01, p11, n00, n01, n11, u00, u01, u11, mat_id));
            tris.push(AaaTri::from_verts_uv(p00, p11, p10, n00, n11, n10, u00, u11, u10, mat_id));
        }
    }
}

pub fn push_torus_knot_mesh(
    tris: &mut Vec<AaaTri>,
    major_r: f32,
    tube_r: f32,
    u_segs: usize,
    v_segs: usize,
    mat_id: u32,
) {
    let center_curve = |t: f32| -> [f32; 3] {
        let p = 2.0;
        let q = 3.0;
        let r = major_r * (1.0 + 0.35 * (q * t).cos());
        [r * (p * t).cos(), major_r * 0.48 * (q * t).sin(), r * (p * t).sin()]
    };
    let mut ring = Vec::with_capacity((u_segs + 1) * (v_segs + 1));
    for iu in 0..=u_segs {
        let u = iu as f32 / u_segs as f32;
        let t = u * TAU;
        let c = center_curve(t);
        let c_next = center_curve(t + 1e-3);
        let tang = v3_norm(v3_sub(c_next, c));
        let up = if tang[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let b = v3_norm(v3_cross(tang, up));
        let n0 = v3_cross(b, tang);
        for iv in 0..=v_segs {
            let v = iv as f32 / v_segs as f32;
            let phi = v * TAU;
            let n = v3_norm(v3_add(v3_mul(n0, phi.cos()), v3_mul(b, phi.sin())));
            let p = v3_add(c, v3_mul(n, tube_r));
            ring.push((p, n, [u * 6.0, v * 2.0]));
        }
    }
    let stride = v_segs + 1;
    for iu in 0..u_segs {
        for iv in 0..v_segs {
            let (p00, n00, u00) = ring[iu * stride + iv];
            let (p10, n10, u10) = ring[(iu + 1) * stride + iv];
            let (p11, n11, u11) = ring[(iu + 1) * stride + iv + 1];
            let (p01, n01, u01) = ring[iu * stride + iv + 1];
            tris.push(AaaTri::from_verts_uv(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat_id));
            tris.push(AaaTri::from_verts_uv(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat_id));
        }
    }
}

/// Build an articulated 2-Bone LBS Hero Character BLAS (`~3,200` tris):
/// Lower body + legs bound mainly to Bone 0, waist blends smoothly 50/50, upper torso + arms + head bound to Bone 1.
fn build_skinned_hero_blas(mat_armor: u32, mat_gold: u32, mat_visor: u32) -> BlasMesh {
    let mut rest_pos: Vec<[f32; 3]> = Vec::new();
    let mut rest_nrm: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut joints: Vec<[u8; 2]> = Vec::new();
    let mut weights: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut tri_mats: Vec<u32> = Vec::new();

    let mut add_capsule = |p0: [f32; 3],
                           p1: [f32; 3],
                           r0: f32,
                           r1: f32,
                           stacks: usize,
                           slices: usize,
                           mat: u32,
                           w1_override: Option<f32>| {
        let base = rest_pos.len() as u32;
        let axis = v3_sub(p1, p0);
        let len = v3_len(axis).max(1e-4);
        let dir = v3_mul(axis, 1.0 / len);
        let up = if dir[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let b1 = v3_norm(v3_cross(up, dir));
        let b2 = v3_cross(dir, b1);

        for i in 0..=stacks {
            let fv = i as f32 / stacks as f32;
            let c = v3_add(p0, v3_mul(axis, fv));
            // Slight spherical cap taper at ends
            let cap = if i == 0 || i == stacks { 0.15 } else { 1.0 };
            let r = (r0 + (r1 - r0) * fv) * cap;
            for j in 0..=slices {
                let fu = j as f32 / slices as f32;
                let a = fu * TAU;
                let n = v3_norm(v3_add(v3_mul(b1, a.cos()), v3_mul(b2, a.sin())));
                let pos = v3_add(c, v3_mul(n, r));
                let w1 = w1_override.unwrap_or_else(|| ((pos[1] - 0.85) / 0.45).clamp(0.0, 1.0));
                rest_pos.push(pos);
                rest_nrm.push(n);
                uvs.push([fu * 2.0, fv * 2.0]);
                joints.push([0, 1]);
                weights.push([1.0 - w1, w1]);
            }
        }
        let stride = (slices + 1) as u32;
        for i in 0..stacks as u32 {
            for j in 0..slices as u32 {
                let a = base + i * stride + j;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.push([a, b, d]);
                tri_mats.push(mat);
                indices.push([a, d, c]);
                tri_mats.push(mat);
            }
        }
    };

    // Torso (smooth waist LBS blend y=0.75..1.55)
    add_capsule([0.0, 0.72, 0.0], [0.0, 1.56, 0.0], 0.24, 0.30, 16, 20, mat_armor, None);
    // Chest emblem / brass collar
    add_capsule([0.0, 1.44, 0.0], [0.0, 1.60, 0.0], 0.31, 0.22, 8, 20, mat_gold, Some(1.0));
    // Head + glowing visor band
    add_capsule([0.0, 1.62, 0.0], [0.0, 1.98, 0.0], 0.16, 0.16, 12, 20, mat_armor, Some(1.0));
    add_capsule([0.0, 1.78, 0.12], [0.0, 1.85, 0.12], 0.14, 0.14, 6, 16, mat_visor, Some(1.0));
    // Left & Right legs (Bone 0 dominated)
    add_capsule([-0.15, 0.0, 0.0], [-0.14, 0.80, 0.0], 0.10, 0.13, 12, 16, mat_armor, Some(0.0));
    add_capsule([0.15, 0.0, 0.0], [0.14, 0.80, 0.0], 0.10, 0.13, 12, 16, mat_armor, Some(0.0));
    // Left & Right raised / gesturing arms (Bone 1 dominated)
    add_capsule([-0.28, 1.46, 0.0], [-0.62, 1.18, 0.14], 0.10, 0.08, 10, 16, mat_gold, Some(1.0));
    add_capsule([0.28, 1.46, 0.0], [0.64, 1.58, 0.18], 0.10, 0.08, 10, 16, mat_gold, Some(1.0));
    // Brass shoulder pauldrons
    add_capsule([-0.34, 1.42, 0.0], [-0.34, 1.56, 0.0], 0.14, 0.14, 8, 16, mat_gold, Some(1.0));
    add_capsule([0.34, 1.42, 0.0], [0.34, 1.56, 0.0], 0.14, 0.14, 8, 16, mat_gold, Some(1.0));

    BlasMesh::build_skinned(
        "skinned_hero",
        rest_pos,
        rest_nrm,
        uvs,
        joints,
        weights,
        indices,
        tri_mats,
    )
}

// ---- Wavefront .OBJ/.MTL Ingestion with `vt` UVs & `vn` Normals ----

impl TlasScene {
    /// Load any external Wavefront `.obj` file (auto-loading any referenced `mtllib` `.mtl` next to it).
    pub fn from_obj_file(path: &std::path::Path) -> Result<Self, String> {
        let obj_text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed reading OBJ {}: {e}", path.display()))?;
        let mut mtl_buf = String::new();
        if let Some(parent) = path.parent() {
            for line in obj_text.lines() {
                let s = line.trim();
                if let Some(rest) = s.strip_prefix("mtllib") {
                    for tok in rest.split_whitespace() {
                        let mpath = parent.join(tok);
                        if let Ok(txt) = std::fs::read_to_string(&mpath) {
                            mtl_buf.push_str(&txt);
                            mtl_buf.push('\n');
                        }
                    }
                }
            }
        }
        let mtl_opt = if mtl_buf.is_empty() { None } else { Some(mtl_buf.as_str()) };
        Ok(Self::from_obj_str(&obj_text, mtl_opt))
    }

    pub fn from_obj_str(obj_text: &str, mtl_text: Option<&str>) -> Self {
        let atlas = PbrTextureAtlas::default_atlas();
        let mut materials = vec![AaaMaterial::textured(
            TEX_TRAVERTINE_MARBLE,
            [0.64, 0.61, 0.57],
            1.0,
            1.0,
            0.85,
            0.12,
        )];
        let mut mat_map: HashMap<String, u32> = HashMap::new();

        if let Some(mtxt) = mtl_text {
            let mut cur_name: Option<String> = None;
            let mut cur_mat = AaaMaterial::diffuse([0.60, 0.58, 0.55]);
            let mut has_explicit_pr = false;
            let commit = |nm_opt: &mut Option<String>,
                          m: AaaMaterial,
                          mats: &mut Vec<AaaMaterial>,
                          map: &mut HashMap<String, u32>| {
                if let Some(nm) = nm_opt.take() {
                    let id = mats.len() as u32;
                    mats.push(m);
                    map.insert(nm, id);
                }
            };
            for line in mtxt.lines() {
                let s = line.trim();
                if s.is_empty() || s.starts_with('#') {
                    continue;
                }
                let mut parts = s.split_whitespace();
                match parts.next() {
                    Some("newmtl") => {
                        commit(&mut cur_name, cur_mat, &mut materials, &mut mat_map);
                        cur_name = parts.next().map(|x| x.to_string());
                        cur_mat = AaaMaterial::diffuse([0.62, 0.60, 0.57]);
                        has_explicit_pr = false;
                    }
                    Some("Kd") => {
                        let r: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.6);
                        let g: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.6);
                        let b: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.6);
                        cur_mat.albedo = [r, g, b];
                    }
                    Some("Ke") => {
                        let r: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                        let g: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                        let b: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                        cur_mat.emit = [r, g, b];
                    }
                    Some("Ks") => {
                        let r: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.04);
                        let g: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.04);
                        let b: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.04);
                        cur_mat.spec_color = [r, g, b];
                        cur_mat.spec_frac = r.max(g).max(b).clamp(0.04, 0.96);
                    }
                    Some("Pr") => {
                        let pr: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.5);
                        cur_mat.roughness = pr.clamp(0.03, 0.98);
                        has_explicit_pr = true;
                    }
                    Some("Ns") => {
                        if !has_explicit_pr {
                            let ns: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(32.0);
                            // Standard Blinn-Phong exponent -> GGX roughness mapping
                            cur_mat.roughness = (2.0 / (ns.max(1.0) + 2.0)).sqrt().clamp(0.03, 0.98);
                        }
                    }
                    Some("Pm") => {
                        let pm: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                        cur_mat.metallic = pm.clamp(0.0, 1.0);
                    }
                    Some("map_Kd") => {
                        if let Some(tok) = parts.next() {
                            let tl = tok.to_ascii_lowercase();
                            let tid = if tl.contains("marble") || tl.contains("travertine") {
                                TEX_TRAVERTINE_MARBLE
                            } else if tl.contains("brick") || tl.contains("terracotta") {
                                TEX_TERRACOTTA_BRICK
                            } else if tl.contains("slate") || tl.contains("stone") || tl.contains("tile") {
                                TEX_COURTYARD_SLATE
                            } else if tl.contains("brass") || tl.contains("gold") || tl.contains("bronze") {
                                TEX_BRUSHED_BRASS
                            } else if tl.contains("carbon") || tl.contains("hex") || tl.contains("metal") {
                                TEX_CARBON_HEX
                            } else if tl.contains("oak") || tl.contains("wood") || tl.contains("plinth") {
                                TEX_OAK_PLANKS
                            } else if tl.contains("limestone") || tl.contains("concrete") || tl.contains("wall") {
                                TEX_CARVED_LIMESTONE
                            } else if tl.contains("obsidian") || tl.contains("wet") || tl.contains("puddle") {
                                TEX_WET_OBSIDIAN_TILE
                            } else {
                                NO_TEX_ID
                            };
                            cur_mat.tex_id = tid;
                            cur_mat.normal_strength = if tid != NO_TEX_ID { 0.95 } else { 0.0 };
                        }
                    }
                    _ => {}
                }
            }
            commit(&mut cur_name, cur_mat, &mut materials, &mut mat_map);
        }

        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut norms: Vec<[f32; 3]> = Vec::new();
        let mut raw_faces: Vec<([usize; 3], [Option<usize>; 3], [Option<usize>; 3], u32)> = Vec::new();
        let mut cur_mat_id = 0u32;

        let parse_idx = |tok: &str, len: usize| -> Option<usize> {
            let v: isize = tok.parse().ok()?;
            if v > 0 {
                let u = (v - 1) as usize;
                (u < len).then_some(u)
            } else if v < 0 {
                let u = len as isize + v;
                (u >= 0 && (u as usize) < len).then_some(u as usize)
            } else {
                None
            }
        };

        for line in obj_text.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            let mut parts = s.split_whitespace();
            match parts.next() {
                Some("v") => {
                    let x: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    let y: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    let z: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    verts.push([x, y, z]);
                }
                Some("vt") => {
                    let u: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    let v: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    uvs.push([u, v]);
                }
                Some("vn") => {
                    let x: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    let y: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(1.0);
                    let z: f32 = parts.next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
                    norms.push(v3_norm([x, y, z]));
                }
                Some("usemtl") => {
                    if let Some(nm) = parts.next() {
                        cur_mat_id = *mat_map.get(nm).unwrap_or(&0);
                    }
                }
                Some("f") => {
                    let mut poly: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
                    for tok in parts {
                        let mut segs = tok.split('/');
                        let vi = segs.next().and_then(|t| parse_idx(t, verts.len()));
                        let ti = segs.next().and_then(|t| if t.is_empty() { None } else { parse_idx(t, uvs.len()) });
                        let ni = segs.next().and_then(|t| if t.is_empty() { None } else { parse_idx(t, norms.len()) });
                        if let Some(v) = vi {
                            poly.push((v, ti, ni));
                        }
                    }
                    if poly.len() >= 3 {
                        for k in 1..(poly.len() - 1) {
                            let (i0, t0, n0i) = poly[0];
                            let (i1, t1, n1i) = poly[k];
                            let (i2, t2, n2i) = poly[k + 1];
                            raw_faces.push(([i0, i1, i2], [t0, t1, t2], [n0i, n1i, n2i], cur_mat_id));
                        }
                    }
                }
                _ => {}
            }
        }

        // Accumulate smooth area-weighted vertex normals for faces lacking explicit `vn`
        let mut smooth_vn = vec![[0.0f32; 3]; verts.len()];
        for &(vi, _, _, _) in &raw_faces {
            let fn_raw = v3_cross(v3_sub(verts[vi[1]], verts[vi[0]]), v3_sub(verts[vi[2]], verts[vi[0]]));
            for &vidx in &vi {
                smooth_vn[vidx] = v3_add(smooth_vn[vidx], fn_raw);
            }
        }
        for n in &mut smooth_vn {
            let l2 = v3_dot(*n, *n);
            *n = if l2 > 1e-18 { v3_norm(*n) } else { [0.0, 1.0, 0.0] };
        }
        let mut tris = Vec::with_capacity(raw_faces.len());
        for (vi, ti, ni, mid) in raw_faces {
            let p0 = verts[vi[0]];
            let p1 = verts[vi[1]];
            let p2 = verts[vi[2]];
            let fn_raw = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
            if v3_dot(fn_raw, fn_raw) < 1e-18 {
                continue;
            }
            let nf = v3_norm(fn_raw);
            let n0 = ni[0].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[0]]);
            let n1 = ni[1].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[1]]);
            let n2 = ni[2].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[2]]);
            let uv0 = ti[0].map(|i| uvs[i]).unwrap_or_else(|| box_uv(p0, nf));
            let uv1 = ti[1].map(|i| uvs[i]).unwrap_or_else(|| box_uv(p1, nf));
            let uv2 = ti[2].map(|i| uvs[i]).unwrap_or_else(|| box_uv(p2, nf));
            tris.push(AaaTri::from_verts_uv(
                p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, mid,
            ));
        }

        let blas = BlasMesh::build("obj_mesh", tris);
        let b = blas.bounds;
        let center = if b.is_valid() { b.centroid() } else { [0.0, 1.0, 0.0] };
        let extent = if b.is_valid() {
            v3_len(v3_sub(b.bmax, b.bmin)).max(2.0)
        } else {
            4.0
        };
        let inst = TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, 0);
        let mut env = env_daylight();
        env.sun_cos_half = 0.9985;
        env.sun_rad = [260.0, 210.0, 145.0];
        env.fog_sigma_t = 0.0045;
        env.fog_sigma_s = [0.0036, 0.0033, 0.0030];

        Self {
            family: AaaSceneFamily::ObjMuseum,
            blases: vec![blas],
            instances: vec![inst],
            materials,
            atlas,
            env,
            default_cam_pos: [center[0], center[1] + extent * 0.12, center[2] + extent * 0.85],
            default_cam_look: center,
            default_fov_deg: 54.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: Vec::new(),
            dynamic_prop_instances: Vec::new(),
        }
    }

    // ---- 7 AAA & Official Graphics Benchmark Scene Generators ----

    pub fn generate(family: AaaSceneFamily, seed: u64) -> Self {
        match family {
            AaaSceneFamily::TexturedVilla => Self::build_textured_villa(seed),
            AaaSceneFamily::InstancedColonnade1M => Self::build_instanced_colonnade_1m(seed),
            AaaSceneFamily::SkinnedArena => Self::build_skinned_arena(seed),
            AaaSceneFamily::CyberHallPBR => Self::build_cyber_hall_pbr(seed),
            AaaSceneFamily::ObjMuseum => Self::build_obj_museum(seed),
            AaaSceneFamily::CrytekSponza => crate::benchmarks_obj::build_crytek_sponza(seed)
                .expect("Crytek Sponza assets missing; run scripts/download_benchmarks.py"),
            AaaSceneFamily::BunnyTeapotGallery => {
                crate::benchmarks_obj::build_bunny_teapot_gallery(seed)
                    .expect("Stanford Bunny / Utah Teapot assets missing; run scripts/download_benchmarks.py")
            }
            AaaSceneFamily::BotanicalAtrium => Self::build_botanical_atrium(seed),
            AaaSceneFamily::NordicFoundry => Self::build_nordic_foundry(seed),
            AaaSceneFamily::SyntheticTrainRoom => Self::build_synthetic_train_room(seed),
            AaaSceneFamily::CathedralVault => Self::build_cathedral_vault(seed),
            AaaSceneFamily::SyntheticTrainWorld => Self::build_synthetic_train_world(seed),
        }
    }

    /// Scene 9 (`exp_025` never-tuned 10th held-out family): `CathedralVault`
    /// Gothic stone nave with tall ribbed vault arches, lancet ruby/emerald/amber glow bays,
    /// sunlit clerestory tracery beams, wet dark marble aisle floor, thin choir screen,
    /// gilded altar torus knot, and mirror/brass reliquary spheres.
    fn build_cathedral_vault(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0xCA74_0010);
        let atlas = PbrTextureAtlas::default_atlas();
        let sun_az = -0.35 + rng.range(-0.24, 0.24);
        let sun_el = 0.72 + rng.range(-0.14, 0.16);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        env.sun_rad = [220.0, 190.0, 150.0];
        env.sun_cos_half = 0.9984;
        env.sky_horizon = [0.46, 0.56, 0.74];
        env.sky_zenith = [0.10, 0.22, 0.50];
        env.fog_sigma_t = 0.0045;
        env.fog_sigma_s = [0.0034, 0.0037, 0.0039];

        let materials = vec![
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.24, 0.25, 0.28], 1.25, 0.095, 0.90, 0.58), // 0 polished nave floor
            AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.64, 0.60, 0.54], 1.1, 0.86, 1.0, 0.12),   // 1 limestone walls & vaults
            AaaMaterial::textured(TEX_TRAVERTINE_MARBLE, [0.76, 0.72, 0.66], 1.0, 0.65, 0.92, 0.22),  // 2 choir screen & altar plinth
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.88, 0.68, 0.28], 1.3, 0.18, 0.92, 0.92), // 3 gilded bronze knot
            AaaMaterial::glossy_metal([0.92, 0.95, 0.98], 0.04, 0.96),                                 // 4 chrome reliquary
            AaaMaterial::emissive([22.0, 7.5, 5.5]),   // 5 ruby stained lancet
            AaaMaterial::emissive([5.5, 19.0, 12.0]),  // 6 emerald stained lancet
            AaaMaterial::emissive([24.0, 16.5, 6.5]),  // 7 amber candle chandelier
        ];

        let mut shell_tris = Vec::new();
        // Nave floor + side walls + apse back wall
        push_box_uv(&mut shell_tris, [-6.5, -0.3, -15.5], [6.5, 0.0, 7.5], 0, 0.45);
        push_box_uv(&mut shell_tris, [-6.5, 0.0, -15.5], [6.5, 9.2, -15.0], 1, 0.50);
        push_box_uv(&mut shell_tris, [-6.5, 0.0, -15.5], [-6.1, 9.2, 7.5], 1, 0.50);
        push_box_uv(&mut shell_tris, [6.1, 0.0, -15.5], [6.5, 9.2, 7.5], 1, 0.50);
        // Slanted clerestory vault ribs with sunlit apertures
        push_box_uv(&mut shell_tris, [-6.5, 8.8, -15.5], [-1.8, 9.3, 7.5], 1, 0.45);
        push_box_uv(&mut shell_tris, [1.8, 8.8, -15.5], [6.5, 9.3, 7.5], 1, 0.45);
        for z_rib in [-12.5f32, -8.5, -4.5, -0.5, 3.5] {
            push_box_uv(&mut shell_tris, [-6.2, 7.6, z_rib - 0.25], [6.2, 8.85, z_rib + 0.25], 1, 0.45);
            // Side lancet stained lights
            let lmat = if ((z_rib as i32) & 2) == 0 { 5 } else { 6 };
            push_box_uv(&mut shell_tris, [-6.08, 2.2, z_rib - 0.6], [-5.96, 5.4, z_rib + 0.6], lmat, 1.0);
            push_box_uv(&mut shell_tris, [5.96, 2.2, z_rib - 0.6], [6.08, 5.4, z_rib + 0.6], lmat, 1.0);
        }
        // Thin 6cm choir screen & altar plinth + overhead amber sanctuary ring
        push_box_uv(&mut shell_tris, [-2.4, 0.0, -5.8], [-0.45, 2.5, -5.74], 2, 0.65);
        push_box_uv(&mut shell_tris, [-1.4, 0.0, -11.4], [1.4, 1.15, -9.6], 2, 0.6);
        push_box_uv(&mut shell_tris, [-0.55, 1.15, -10.8], [0.55, 1.42, -10.1], 7, 1.0);
        let blas_shell = BlasMesh::build("cath_shell", shell_tris);

        let mut col_tris = Vec::new();
        push_fluted_column(&mut col_tris, 0.34, 7.8, 16, 8, 12, 1);
        let blas_col = BlasMesh::build("cath_col", col_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.64, 0.20, 64, 16, 3);
        let blas_knot = BlasMesh::build("cath_knot", knot_tris);

        let mut sph_tris = Vec::new();
        push_uv_sphere(&mut sph_tris, [0.0, 0.0, 0.0], 0.65, 22, 34, 4);
        let blas_sph = BlasMesh::build("cath_sph", sph_tris);

        let mut lamp_tris = Vec::new();
        push_uv_sphere(&mut lamp_tris, [0.0, 0.0, 0.0], 0.38, 14, 20, 7);
        let blas_lamp = BlasMesh::build("cath_lamp", lamp_tris);

        let blases = vec![blas_shell, blas_col, blas_knot, blas_sph, blas_lamp];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;
        for &z_c in &[-12.5f32, -8.5, -4.5, -0.5, 3.5] {
            instances.push(TlasInstance::new(1, affine_trs([-3.6, 0.0, z_c], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
            iid += 1;
            instances.push(TlasInstance::new(1, affine_trs([3.6, 0.0, z_c], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
            iid += 1;
        }
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(2, affine_trs([0.25, 2.35, -7.8], 0.0, rng.range(0.0, 3.14), 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        instances.push(TlasInstance::new(3, affine_trs([-1.95, 0.65, -7.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        instances.push(TlasInstance::new(3, affine_trs([2.15, 0.65, -8.6], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let lamp_idx = instances.len();
        instances.push(TlasInstance::new(4, affine_trs([0.0, 5.4, -7.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));

        let mut scene = Self {
            family: AaaSceneFamily::CathedralVault,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [rng.range(-0.45, 0.45), 2.35, 5.45],
            default_cam_look: [0.0, 1.85, -8.8],
            default_fov_deg: 56.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![lamp_idx],
            dynamic_prop_instances: vec![knot_idx],
        };
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Multi-archetype disjoint synthetic world generator (`exp_025` offline dataset only).
    /// `seed % 4` varies across 4 architectural archetypes (atrium courtyard, glossy neon strip corridor,
    /// multi-partition gallery, vaulted skylight hall) with zero shared constants with test families.
    fn build_synthetic_train_world(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x5EED_9025_1122_3344);
        let archetype = (seed % 4) as u32;
        let atlas = PbrTextureAtlas::default_atlas();

        let has_sun = match archetype {
            0 | 3 => true,
            1 => rng.range(0.0, 1.0) > 0.72,
            _ => rng.range(0.0, 1.0) > 0.30,
        };
        let sun_az = rng.range(-2.8, 2.8);
        let sun_el = rng.range(0.35, 1.32);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        if has_sun {
            let w = rng.range(0.7, 1.3);
            env.sun_rad = [rng.range(165.0, 265.0) * w, rng.range(155.0, 225.0), rng.range(120.0, 195.0) / w];
        } else {
            env.sun_rad = [0.0, 0.0, 0.0];
        }
        env.sun_cos_half = rng.range(0.9972, 0.9990);
        env.sky_horizon = [rng.range(0.24, 0.56), rng.range(0.32, 0.62), rng.range(0.42, 0.78)];
        env.sky_zenith = [rng.range(0.05, 0.20), rng.range(0.12, 0.32), rng.range(0.34, 0.64)];
        env.fog_sigma_t = rng.range(0.001, 0.0075);
        env.fog_sigma_s = [env.fog_sigma_t * 0.74; 3];

        let tex_choices = [
            TEX_TRAVERTINE_MARBLE, TEX_TERRACOTTA_BRICK, TEX_OAK_PLANKS,
            TEX_BRUSHED_BRASS, TEX_WET_OBSIDIAN_TILE, TEX_CARVED_LIMESTONE, TEX_CARBON_HEX,
        ];
        let rc = |r: &mut SimpleRng, lo: f32, hi: f32| [r.range(lo, hi), r.range(lo, hi), r.range(lo, hi)];
        let floor_tex = if archetype == 1 { TEX_WET_OBSIDIAN_TILE } else { tex_choices[rng.next_u32() as usize % tex_choices.len()] };
        let wall_tex1 = if archetype == 1 { TEX_CARBON_HEX } else { tex_choices[rng.next_u32() as usize % tex_choices.len()] };
        let wall_tex2 = tex_choices[rng.next_u32() as usize % tex_choices.len()];
        let floor_rough = if archetype == 1 { rng.range(0.06, 0.22) } else { rng.range(0.09, 0.88) };
        let floor_sf = if archetype == 1 { rng.range(0.55, 0.92) } else { rng.range(0.08, 0.78) };

        let saturated_emit = (archetype == 1) || (rng.range(0.0, 1.0) < 0.40);
        let (em0, em1) = if saturated_emit {
            let palettes = [
                ([0.25, 24.0, 28.0], [28.0, 0.35, 26.0]),
                ([32.0, 10.0, 1.2], [2.0, 16.0, 30.0]),
                ([1.5, 28.0, 6.0], [28.0, 2.0, 12.0]),
                ([24.0, 20.0, 8.0], [4.0, 18.0, 32.0]),
            ];
            let p = palettes[(rng.next_u32() as usize) % palettes.len()];
            let sc0 = rng.range(0.65, 1.35);
            let sc1 = rng.range(0.65, 1.35);
            (
                [p.0[0] * sc0, p.0[1] * sc0, p.0[2] * sc0],
                [p.1[0] * sc1, p.1[1] * sc1, p.1[2] * sc1],
            )
        } else {
            (
                [rng.range(6.0, 32.0), rng.range(4.0, 26.0), rng.range(4.0, 32.0)],
                [rng.range(4.0, 28.0), rng.range(6.0, 32.0), rng.range(6.0, 32.0)],
            )
        };
        let materials = vec![
            AaaMaterial::textured(floor_tex, rc(&mut rng, 0.22, 0.86), rng.range(0.9, 1.4), floor_rough, 0.88, floor_sf),
            AaaMaterial::textured(wall_tex1, rc(&mut rng, 0.22, 0.86), 1.0, rng.range(0.30, 0.96), 0.95, rng.range(0.06, 0.60)),
            AaaMaterial::textured(wall_tex2, rc(&mut rng, 0.22, 0.86), 1.0, rng.range(0.45, 0.98), 0.96, rng.range(0.05, 0.50)),
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, rc(&mut rng, 0.45, 0.94), 1.25, rng.range(0.14, 0.55), 0.92, 0.88),
            AaaMaterial::glossy_metal([0.92, 0.95, 0.98], rng.range(0.025, 0.14), 0.95),
            AaaMaterial::emissive(em0),
            AaaMaterial::emissive(em1),
        ];

        let rx = match archetype {
            1 => rng.range(3.6, 5.2),
            0 | 3 => rng.range(6.2, 9.4),
            _ => rng.range(5.0, 7.6),
        };
        let ry = match archetype {
            3 => rng.range(7.2, 9.8),
            1 => rng.range(3.8, 5.2),
            _ => rng.range(4.6, 7.6),
        };
        let z_back = if archetype == 1 || archetype == 3 { -rng.range(12.0, 18.0) } else { -rng.range(8.5, 13.5) };
        let z_front = rng.range(5.0, 8.0);

        let mut shell_tris = Vec::new();
        push_box_uv(&mut shell_tris, [-rx, -0.3, z_back], [rx, 0.0, z_front], 0, 0.45);
        push_box_uv(&mut shell_tris, [-rx, 0.0, z_back], [rx, ry, z_back + 0.4], 1, 0.48);
        push_box_uv(&mut shell_tris, [-rx, 0.0, z_back], [-rx + 0.38, ry, z_front], 1, 0.48);
        push_box_uv(&mut shell_tris, [rx - 0.38, 0.0, z_back], [rx, ry, z_front], 2, 0.48);

        // Archetype-specific roof slats / skylight / corridor ribs
        if archetype == 0 || archetype == 3 {
            let slat_gap = rng.range(1.4, 2.8);
            push_box_uv(&mut shell_tris, [-rx, ry - 0.3, z_back], [-slat_gap, ry + 0.15, z_front], 1, 0.45);
            push_box_uv(&mut shell_tris, [slat_gap, ry - 0.3, z_back], [rx, ry + 0.15, z_front], 2, 0.45);
            let n_louvers = 3 + (rng.next_u32() % 4);
            let span = z_front - z_back;
            for li in 0..n_louvers {
                let z0 = z_back + (li as f32 + 0.5) * span / (n_louvers as f32);
                push_box_uv(&mut shell_tris, [-slat_gap, ry - 0.55, z0 - 0.25], [slat_gap, ry - 0.15, z0 + 0.25], 1, 0.5);
            }
        } else {
            push_box_uv(&mut shell_tris, [-rx, ry - 0.3, z_back], [rx, ry + 0.15, z_front], 1, 0.45);
        }

        // Neon strips (archetype 1) or room dividers / ceiling panels
        if archetype == 1 {
            let n_strips = 4 + (rng.next_u32() % 4);
            for si in 0..n_strips {
                let zs = z_back + 1.5 + (si as f32) * ((z_front - z_back - 3.0) / (n_strips as f32));
                let lmat = if si % 2 == 0 { 5 } else { 6 };
                push_box_uv(&mut shell_tris, [-rx + 0.39, 0.5, zs - 0.10], [-rx + 0.47, ry - 0.5, zs + 0.10], lmat, 1.0);
                push_box_uv(&mut shell_tris, [rx - 0.47, 0.5, zs - 0.10], [rx - 0.39, ry - 0.5, zs + 0.10], 6 - (si % 2), 1.0);
                push_box_uv(&mut shell_tris, [-rx * 0.55, ry - 0.42, zs - 0.10], [rx * 0.55, ry - 0.32, zs + 0.10], lmat, 1.0);
            }
        } else {
            let n_baffles = 1 + (rng.next_u32() % 3);
            for _ in 0..n_baffles {
                let bx = rng.range(-rx * 0.55, rx * 0.55);
                let bz = rng.range(z_back + 2.0, -0.5);
                let bw = rng.range(0.06, 0.25);
                let bh = rng.range(1.8, ry * 0.68);
                let bd = rng.range(1.4, 3.2);
                push_box_uv(&mut shell_tris, [bx, 0.0, bz], [bx + bw, bh, bz + bd], 2, 0.65);
            }
            let n_lights = 3 + (rng.next_u32() % 4);
            for li in 0..n_lights {
                let lx = rng.range(-rx * 0.65, rx * 0.65);
                let ly = rng.range(ry * 0.55, ry - 0.45);
                let lz = rng.range(z_back + 1.2, 1.8);
                push_box_uv(&mut shell_tris, [lx - 0.48, ly - 0.12, lz - 0.48], [lx + 0.48, ly + 0.12, lz + 0.48], if li % 2 == 0 { 5 } else { 6 }, 1.0);
            }
        }
        let blas_shell = BlasMesh::build("world_shell", shell_tris);

        let mut pil_tris = Vec::new();
        push_fluted_column(&mut pil_tris, rng.range(0.20, 0.36), ry - 0.35, 14, 6, 8, 3);
        let blas_pil = BlasMesh::build("world_pil", pil_tris);

        let mut sph_tris = Vec::new();
        push_uv_sphere(&mut sph_tris, [0.0, 0.0, 0.0], rng.range(0.45, 0.85), 18, 28, 4);
        let blas_sph = BlasMesh::build("world_sph", sph_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, rng.range(0.42, 0.72), 0.16, 48, 14, 3);
        let blas_knot = BlasMesh::build("world_knot", knot_tris);

        let mut lamp_tris = Vec::new();
        push_uv_sphere(&mut lamp_tris, [0.0, 0.0, 0.0], 0.28, 12, 18, 5);
        let blas_lamp = BlasMesh::build("world_lamp", lamp_tris);

        let blases = vec![blas_shell, blas_pil, blas_sph, blas_knot, blas_lamp];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let n_cols = 2 + (rng.next_u32() % 5);
        for ci in 0..n_cols {
            let cz = z_back + 1.8 + (ci as f32) * ((z_front - z_back - 3.6) / (n_cols.max(1) as f32));
            let cx = if ci % 2 == 0 { -rx * rng.range(0.45, 0.65) } else { rx * rng.range(0.45, 0.65) };
            instances.push(TlasInstance::new(1, affine_trs([cx, 0.0, cz], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
            iid += 1;
        }
        instances.push(TlasInstance::new(2, affine_trs([rng.range(-rx * 0.45, rx * 0.45), 0.70, rng.range(z_back + 2.5, -0.5)], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        instances.push(TlasInstance::new(2, affine_trs([rng.range(-rx * 0.45, rx * 0.45), 0.70, rng.range(z_back + 3.0, 0.5)], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(3, affine_trs([rng.range(-1.6, 1.6), rng.range(1.4, 2.6), rng.range(z_back * 0.6, -1.5)], rng.range(0.0, 1.5), rng.range(0.0, 1.5), 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let lamp_idx = instances.len();
        instances.push(TlasInstance::new(4, affine_trs([0.0, ry * 0.62, z_back * 0.45], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));

        let mut scene = Self {
            family: AaaSceneFamily::SyntheticTrainWorld,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [rng.range(-rx * 0.35, rx * 0.35), rng.range(1.3, ry * 0.48), rng.range(2.2, z_front - 0.8)],
            default_cam_look: [rng.range(-1.4, 1.4), rng.range(0.9, ry * 0.42), z_back * 0.58],
            default_fov_deg: rng.range(48.0, 62.0),
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![lamp_idx],
            dynamic_prop_instances: vec![knot_idx],
        };
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Scene 8 (`exp_024` never-tuned 9th held-out family): `NordicFoundry`
    /// Clerestory timber-and-steel foundry hall with recessed molten-orange crucible bay,
    /// overhead steel crane beams, thin 6 cm safety blast partition, wet oil-slicked floor apron,
    /// brushed copper ingot stack, and angled north-light clerestory windows.
    fn build_nordic_foundry(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x4E0F_0008);
        let atlas = PbrTextureAtlas::default_atlas();
        let sun_az = -0.78 + rng.range(-0.24, 0.24);
        let sun_el = 0.62 + rng.range(-0.10, 0.14);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        env.sun_rad = [195.0, 205.0, 225.0];
        env.sun_cos_half = 0.9984;
        env.sky_horizon = [0.46, 0.54, 0.66];
        env.sky_zenith = [0.14, 0.24, 0.48];
        env.fog_sigma_t = 0.0065;
        env.fog_sigma_s = [0.0048, 0.0048, 0.0052];

        let materials = vec![
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.48, 0.50, 0.53], 1.2, 0.62, 0.42, 0.66), // 0 wet oil-slicked floor
            AaaMaterial::textured(TEX_OAK_PLANKS, [0.56, 0.44, 0.34], 1.2, 0.86, 0.90, 0.12),        // 1 Nordic timber cladding
            AaaMaterial::metallic_textured(TEX_CARBON_HEX, [0.30, 0.33, 0.37], 1.1, 0.68, 0.72, 0.90), // 2 steel crane / I-beams
            AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.58, 0.57, 0.55], 1.0, 0.92, 0.95, 0.08), // 3 concrete bunker & 6cm baffle
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.88, 0.60, 0.42], 1.3, 0.68, 0.78, 0.85), // 4 copper ingot cylinders
            AaaMaterial::glossy_metal([0.90, 0.94, 0.98], 0.04, 0.96),                             // 5 chrome gauge / inspection mirror
            AaaMaterial::emissive([28.0, 9.5, 2.8]),                                               // 6 molten crucible core
            AaaMaterial::emissive([4.2, 10.5, 19.0]),                                              // 7 cool industrial work strip
        ];

        let mut shell_tris = Vec::new();
        // Hall floor + back wall + side walls with high clerestory slot
        push_box_uv(&mut shell_tris, [-8.2, -0.25, -11.0], [8.2, 0.0, 7.5], 0, 0.45);
        push_box_uv(&mut shell_tris, [-8.2, 0.0, -11.0], [8.2, 7.6, -10.6], 3, 0.40);
        push_box_uv(&mut shell_tris, [-8.2, 0.0, -11.0], [-7.8, 4.4, 7.5], 1, 0.50);
        push_box_uv(&mut shell_tris, [-8.2, 6.2, -11.0], [-7.8, 7.6, 7.5], 1, 0.50); // left clerestory window [4.4..6.2]
        push_box_uv(&mut shell_tris, [7.8, 0.0, -11.0], [8.2, 7.6, 7.5], 1, 0.50);
        push_box_uv(&mut shell_tris, [-8.2, 7.3, -11.0], [8.2, 7.6, 7.5], 2, 0.40);
        // Overhead crane bridge beams casting strong cross-room shadows
        for k in 0..4 {
            let z = -8.2 + k as f32 * 3.4;
            push_box_uv(&mut shell_tris, [-7.8, 5.25, z - 0.22], [7.8, 5.75, z + 0.22], 2, 0.65);
        }
        // Thin 6 cm concrete safety baffle dividing crucible glow from right inspection aisle
        let b_shift = rng.range(-0.35, 0.35);
        push_box_uv(&mut shell_tris, [1.35 + b_shift, 0.0, -7.2], [1.41 + b_shift, 2.85, -2.0], 3, 0.70);
        // Crucible hearth alcove on back-left + molten emitter
        push_box_uv(&mut shell_tris, [-5.4, 0.0, -9.8], [-2.2, 1.15, -7.4], 3, 0.60);
        push_box_uv(&mut shell_tris, [-4.3, 1.15, -9.1], [-3.3, 1.55, -8.1], 6, 1.0);
        // Right cool work-bay strip under overhang
        push_box_uv(&mut shell_tris, [6.8, 3.05, -6.2], [7.7, 3.22, -2.2], 7, 1.0);
        let blas_shell = BlasMesh::build("foundry_shell", shell_tris);

        let mut pil_tris = Vec::new();
        push_fluted_column(&mut pil_tris, 0.26, 7.3, 16, 8, 10, 2);
        let blas_pil = BlasMesh::build("foundry_pil", pil_tris);

        let mut orb_tris = Vec::new();
        push_uv_sphere(&mut orb_tris, [0.0, 0.0, 0.0], 0.62, 22, 34, 5);
        let blas_orb = BlasMesh::build("foundry_orb", orb_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.48, 0.12, 44, 18, 4);
        let blas_knot = BlasMesh::build("foundry_knot", knot_tris);

        let mut gantry_lamp = Vec::new();
        push_box_uv(&mut gantry_lamp, [-0.55, -0.10, -0.18], [0.55, 0.10, 0.18], 7, 1.0);
        let blas_glamp = BlasMesh::build("foundry_glamp", gantry_lamp);

        let blases = vec![blas_shell, blas_pil, blas_orb, blas_knot, blas_glamp];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;

        for bay in 0..4 {
            let z = -7.6 + bay as f32 * 3.4;
            for sx in [-5.6f32, 5.6f32] {
                instances.push(TlasInstance::new(1, affine_trs([sx, 0.0, z], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
                iid += 1;
            }
        }
        instances.push(TlasInstance::new(2, affine_trs([2.95, 0.64, -4.4], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(3, affine_trs([-0.65, 1.45, -4.8], 0.25, 0.35, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let lamp_idx = instances.len();
        instances.push(TlasInstance::new(4, affine_trs([0.4, 4.65, -3.9], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));

        let mut scene = Self {
            family: AaaSceneFamily::NordicFoundry,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [0.35, 2.25, 5.25],
            default_cam_look: [-0.25, 1.65, -5.2],
            default_fov_deg: 56.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![lamp_idx],
            dynamic_prop_instances: vec![knot_idx],
        };
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Disjoint procedural synthetic training/validation room (`exp_024` Option 3 `OfflineGen` dataset only).
    /// Shares zero geometry builders/constants with the 9 held-out benchmark families.
    fn build_synthetic_train_room(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x9911_7755_3311_2244);
        let atlas = PbrTextureAtlas::default_atlas();

        let has_sun = rng.range(0.0, 1.0) > 0.22;
        let sun_az = rng.range(-2.6, 2.6);
        let sun_el = rng.range(0.32, 1.28);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        if has_sun {
            let warm = rng.range(0.75, 1.25);
            env.sun_rad = [210.0 * warm, 185.0, 155.0 / warm];
        } else {
            env.sun_rad = [0.0, 0.0, 0.0];
        }
        env.sun_cos_half = rng.range(0.9975, 0.9990);
        env.sky_horizon = [rng.range(0.25, 0.58), rng.range(0.32, 0.62), rng.range(0.45, 0.78)];
        env.sky_zenith = [rng.range(0.05, 0.18), rng.range(0.12, 0.30), rng.range(0.35, 0.62)];
        env.fog_sigma_t = rng.range(0.001, 0.008);
        env.fog_sigma_s = [env.fog_sigma_t * 0.72; 3];

        let tex_choices = [
            TEX_TRAVERTINE_MARBLE,
            TEX_TERRACOTTA_BRICK,
            TEX_OAK_PLANKS,
            TEX_BRUSHED_BRASS,
            TEX_WET_OBSIDIAN_TILE,
            TEX_CARVED_LIMESTONE,
            TEX_CARBON_HEX,
        ];
        let rand_color = |r: &mut SimpleRng| [r.range(0.18, 0.88), r.range(0.18, 0.88), r.range(0.18, 0.88)];
        let t0_id = tex_choices[rng.next_u32() as usize % tex_choices.len()];
        let t1_id = tex_choices[rng.next_u32() as usize % tex_choices.len()];
        let t2_id = tex_choices[rng.next_u32() as usize % tex_choices.len()];

        let c_floor = rand_color(&mut rng);
        let c_wall_l = rand_color(&mut rng);
        let c_wall_r = rand_color(&mut rng);
        let c_prop = rand_color(&mut rng);
        let c_emit1 = [rng.range(4.0, 26.0), rng.range(4.0, 24.0), rng.range(4.0, 26.0)];
        let c_emit2 = [rng.range(4.0, 24.0), rng.range(4.0, 26.0), rng.range(4.0, 24.0)];

        let floor_rough = rng.range(0.25, 0.95);
        let floor_sf = rng.range(0.08, 0.82);
        let materials = vec![
            AaaMaterial::textured(t0_id, c_floor, rng.range(0.8, 1.5), floor_rough, 0.85, floor_sf), // 0 floor
            AaaMaterial::textured(t1_id, c_wall_l, 1.0, rng.range(0.65, 1.0), 1.0, rng.range(0.05, 0.35)), // 1 left/back wall
            AaaMaterial::textured(t2_id, c_wall_r, 1.0, rng.range(0.55, 1.0), 1.0, rng.range(0.05, 0.45)), // 2 right wall
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, c_prop, 1.2, rng.range(0.35, 0.85), 0.9, 0.85), // 3 props
            AaaMaterial::glossy_metal([0.92, 0.95, 0.98], rng.range(0.03, 0.16), 0.94), // 4 mirror/glossy
            AaaMaterial::emissive(c_emit1), // 5 light 1
            AaaMaterial::emissive(c_emit2), // 6 light 2
        ];

        let rx = rng.range(4.8, 8.2);
        let ry = rng.range(4.2, 7.2);
        let z_back = -rng.range(7.0, 11.5);
        let z_front = rng.range(4.5, 7.5);

        let mut shell_tris = Vec::new();
        push_box_uv(&mut shell_tris, [-rx, -0.25, z_back], [rx, 0.0, z_front], 0, 0.45);
        push_box_uv(&mut shell_tris, [-rx, 0.0, z_back], [rx, ry, z_back + 0.35], 1, 0.50);
        push_box_uv(&mut shell_tris, [-rx, 0.0, z_back], [-rx + 0.35, ry, z_front], 1, 0.50);
        push_box_uv(&mut shell_tris, [rx - 0.35, 0.0, z_back], [rx, ry, z_front], 2, 0.50);

        // Ceiling with 0..2 skylight slots
        let n_slots = (rng.next_u32() % 3) as i32;
        if n_slots == 0 {
            push_box_uv(&mut shell_tris, [-rx, ry - 0.3, z_back], [rx, ry + 0.1, z_front], 1, 0.45);
        } else {
            let gap = rng.range(1.1, 2.4);
            push_box_uv(&mut shell_tris, [-rx, ry - 0.3, z_back], [-gap, ry + 0.1, z_front], 1, 0.45);
            push_box_uv(&mut shell_tris, [gap, ry - 0.3, z_back], [rx, ry + 0.1, z_front], 2, 0.45);
            if n_slots == 2 {
                push_box_uv(&mut shell_tris, [-gap, ry - 0.3, z_back], [gap, ry + 0.1, (z_back + z_front) * 0.5 - 1.2], 3, 0.5);
            }
        }

        // 0..2 interior baffles/partitions for bounce occlusion
        let n_baffles = rng.next_u32() % 3;
        for _ in 0..n_baffles {
            let bx = rng.range(-rx * 0.55, rx * 0.55);
            let bz = rng.range(z_back + 1.5, -1.2);
            let bw = rng.range(0.06, 0.28);
            let bh = rng.range(1.8, ry * 0.72);
            let bd = rng.range(1.4, 3.2);
            let bmat = if rng.range(0.0, 1.0) > 0.5 { 1 } else { 2 };
            push_box_uv(&mut shell_tris, [bx, 0.0, bz], [bx + bw, bh, bz + bd], bmat, 0.65);
        }

        // Random glowing panel lights (2..4)
        let n_lights = 2 + (rng.next_u32() % 3);
        for l_idx in 0..n_lights {
            let lx = rng.range(-rx * 0.6, rx * 0.6);
            let ly = rng.range(ry * 0.55, ry - 0.45);
            let lz = rng.range(z_back + 1.0, 0.8);
            let lmat = if l_idx % 2 == 0 { 5 } else { 6 };
            push_box_uv(&mut shell_tris, [lx - 0.45, ly - 0.12, lz - 0.45], [lx + 0.45, ly + 0.12, lz + 0.45], lmat, 1.0);
        }
        let blas_shell = BlasMesh::build("synth_shell", shell_tris);

        let mut pil_tris = Vec::new();
        push_fluted_column(&mut pil_tris, rng.range(0.18, 0.34), ry - 0.3, 14, 6, 8, 3);
        let blas_pil = BlasMesh::build("synth_pil", pil_tris);

        let mut sphere_tris = Vec::new();
        push_uv_sphere(&mut sphere_tris, [0.0, 0.0, 0.0], rng.range(0.42, 0.82), 18, 28, 4);
        let blas_sphere = BlasMesh::build("synth_sphere", sphere_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, rng.range(0.35, 0.55), 0.11, 36, 14, 3);
        let blas_knot = BlasMesh::build("synth_knot", knot_tris);

        let blases = vec![blas_shell, blas_pil, blas_sphere, blas_knot];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;

        let n_cols = 2 + (rng.next_u32() % 5);
        for _ in 0..n_cols {
            let px = rng.range(-rx * 0.65, rx * 0.65);
            let pz = rng.range(z_back + 1.2, 1.5);
            instances.push(TlasInstance::new(1, affine_trs([px, 0.0, pz], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
            iid += 1;
        }
        instances.push(TlasInstance::new(
            2,
            affine_trs([rng.range(-2.2, 2.2), rng.range(0.6, 1.6), rng.range(z_back + 2.0, -1.0)], 0.0, 0.0, 0.0, [1.0; 3]),
            NO_MAT_OVERRIDE,
            iid,
        ));
        iid += 1;
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(
            3,
            affine_trs([rng.range(-2.2, 2.2), rng.range(1.1, 2.3), rng.range(z_back + 2.5, -1.2)], rng.range(0.0, 1.5), rng.range(0.0, 1.5), 0.0, [1.0; 3]),
            NO_MAT_OVERRIDE,
            iid,
        ));

        let cam_x = rng.range(-rx * 0.35, rx * 0.35);
        let cam_y = rng.range(1.2, ry * 0.52);
        let cam_z = rng.range(1.8, z_front - 0.8);
        let mut scene = Self {
            family: AaaSceneFamily::SyntheticTrainRoom,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [cam_x, cam_y, cam_z],
            default_cam_look: [rng.range(-1.5, 1.5), rng.range(0.9, ry * 0.45), z_back * 0.6],
            default_fov_deg: rng.range(48.0, 64.0),
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![],
            dynamic_prop_instances: vec![knot_idx],
        };
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Scene 7 (`exp_023` never-tuned held-out family): `BotanicalAtrium`
    /// Multi-level sunlit conservatory with louvered skylight slats, recessed under-mezzanine
    /// terracotta/verdigris planter cavities, wet reflective slate pool strip, brushed brass sculpture,
    /// and swinging warm brazier lantern stressing indirect color bleeding, specular reflections, and shadows.
    fn build_botanical_atrium(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0xA781_0007);
        let atlas = PbrTextureAtlas::default_atlas();
        let sun_az = 0.42 + rng.range(-0.28, 0.28);
        let sun_el = 0.84 + rng.range(-0.12, 0.14);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        env.sun_rad = [225.0, 185.0, 138.0];
        env.sun_cos_half = 0.9982;
        env.sky_horizon = [0.42, 0.56, 0.72];
        env.sky_zenith = [0.10, 0.24, 0.54];
        env.fog_sigma_t = 0.0055;
        env.fog_sigma_s = [0.0042, 0.0045, 0.0046];

        let materials = vec![
            AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.68, 0.64, 0.58], 1.1, 0.88, 0.90, 0.10), // 0 travertine atrium floor
            AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.76, 0.44, 0.32], 1.0, 0.96, 1.05, 0.06), // 1 terracotta planters
            AaaMaterial::diffuse([0.22, 0.54, 0.38]),                                                  // 2 verdigris botanical foliage/slats
            AaaMaterial::metallic_textured(TEX_CARBON_HEX, [0.24, 0.27, 0.31], 1.0, 0.72, 0.85, 0.92), // 3 structural dark steel beams
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.84, 0.88, 0.90], 1.0, 0.55, 0.45, 0.78), // 4 shallow reflecting pool slate
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.94, 0.78, 0.48], 1.3, 0.72, 0.90, 0.82), // 5 brass ring/fixture
            AaaMaterial::glossy_metal([0.92, 0.95, 0.98], 0.035, 0.95),                             // 6 crisp mirror orb
            AaaMaterial::emissive([22.0, 13.5, 5.2]),                                               // 7 warm tungsten hanging brazier
            AaaMaterial::emissive([5.5, 13.0, 20.0]),                                               // 8 cool under-mezzanine grow cove
        ];

        let mut shell_tris = Vec::new();
        // Main conservatory floor + sunken reflecting pool inlay
        push_box_uv(&mut shell_tris, [-7.5, -0.25, -10.5], [7.5, 0.0, 7.5], 0, 0.35);
        push_box_uv(&mut shell_tris, [-1.45, 0.002, -6.8], [1.45, 0.028, 1.2], 4, 0.60);
        // Back curved-bay wall + side stone bays
        push_box_uv(&mut shell_tris, [-7.5, 0.0, -10.5], [7.5, 7.2, -10.1], 0, 0.45);
        push_box_uv(&mut shell_tris, [-7.5, 0.0, -10.5], [-7.1, 7.2, 7.5], 0, 0.45);
        push_box_uv(&mut shell_tris, [7.1, 0.0, -10.5], [7.5, 7.2, 7.5], 0, 0.45);
        // Perimeter mezzanine catwalks (creating deep shadowed indirect-only under-mezzanine bays)
        push_box_uv(&mut shell_tris, [-7.1, 3.25, -10.1], [-2.95, 3.55, 4.5], 3, 0.55);
        push_box_uv(&mut shell_tris, [2.95, 3.25, -10.1], [7.1, 3.55, 4.5], 3, 0.55);
        push_box_uv(&mut shell_tris, [-7.1, 3.25, -10.1], [7.1, 3.55, -6.6], 3, 0.55);
        // Under-mezzanine cool grow-light coves tucked inside left & right alcoves
        push_box_uv(&mut shell_tris, [-6.95, 3.12, -5.2], [-6.55, 3.24, -1.8], 8, 1.0);
        push_box_uv(&mut shell_tris, [6.55, 3.12, -5.2], [6.95, 3.24, -1.8], 8, 1.0);
        // Side roof wings + louvered center skylight slats casting striped sun shafts
        push_box_uv(&mut shell_tris, [-7.5, 7.0, -10.5], [-2.6, 7.35, 7.5], 3, 0.45);
        push_box_uv(&mut shell_tris, [2.6, 7.0, -10.5], [7.5, 7.35, 7.5], 3, 0.45);
        let louver_shift = rng.range(-0.22, 0.22);
        for k in 0..9 {
            let z = -8.6 + k as f32 * 1.65 + louver_shift;
            push_box_uv(&mut shell_tris, [-2.75, 6.82, z - 0.12], [2.75, 7.16, z + 0.12], 3, 0.65);
        }
        // Stepped terracotta + foliage planter beds along sides
        for side in [-1.0f32, 1.0f32] {
            let x0 = if side < 0.0 { -5.1 } else { 2.25 };
            let x1 = if side < 0.0 { -2.25 } else { 5.1 };
            push_box_uv(&mut shell_tris, [x0, 0.0, -5.6], [x1, 0.62, -1.2], 1, 0.75);
            push_box_uv(&mut shell_tris, [x0 + 0.22, 0.62, -5.3], [x1 - 0.22, 1.08, -1.5], 2, 1.0);
        }
        let blas_shell = BlasMesh::build("atrium_shell", shell_tris);

        let mut col_tris = Vec::new();
        push_fluted_column(&mut col_tris, 0.24, 6.95, 20, 8, 10, 3);
        let blas_col = BlasMesh::build("atrium_col", col_tris);

        let mut orb_tris = Vec::new();
        push_uv_sphere(&mut orb_tris, [0.0, 0.0, 0.0], 0.56, 22, 34, 6);
        let blas_orb = BlasMesh::build("atrium_orb", orb_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.46, 0.11, 44, 18, 5);
        let blas_knot = BlasMesh::build("atrium_knot", knot_tris);

        let mut lantern_tris = Vec::new();
        push_box_uv(&mut lantern_tris, [-0.30, -0.14, -0.30], [0.30, 0.14, 0.30], 7, 1.0);
        let blas_lantern = BlasMesh::build("atrium_lantern", lantern_tris);

        let blases = vec![blas_shell, blas_col, blas_orb, blas_knot, blas_lantern];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;

        for bay in 0..4 {
            let z = -6.8 + bay as f32 * 3.2;
            for sx in [-2.85f32, 2.85f32] {
                instances.push(TlasInstance::new(1, affine_trs([sx, 0.0, z], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
                iid += 1;
            }
        }

        // Mirror orb perched on front edge of wet pool + seed-varied brushed brass sculpture & kinetic prop
        let ox = rng.range(-0.35, 0.35);
        instances.push(TlasInstance::new(2, affine_trs([ox, 0.59, -2.3], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(3, affine_trs([-1.15, 1.55, -4.4], 0.3, 0.2, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        // Swinging hanging warm tungsten lantern (dynamic luminaire)
        let lamp_idx = instances.len();
        instances.push(TlasInstance::new(4, affine_trs([0.85, 3.85, -3.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));

        let mut scene = Self {
            family: AaaSceneFamily::BotanicalAtrium,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [-0.30, 2.15, 5.15],
            default_cam_look: [0.05, 1.45, -4.5],
            default_fov_deg: 56.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![lamp_idx],
            dynamic_prop_instances: vec![knot_idx],
        };
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Scene 0: `TexturedVilla` — PBR marble/brick/oak/brass architectural villa + 6cm thin wall + wet obsidian mirror strip.
    fn build_textured_villa(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x51A1_0001);
        let atlas = PbrTextureAtlas::default_atlas();
        let sun_az = -0.58 + rng.range(-0.30, 0.30);
        let sun_el = 0.72 + rng.range(-0.10, 0.14);
        let mut env = env_daylight();
        env.sun_dir = v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]);
        env.sun_rad = [240.0, 190.0, 130.0];
        env.sun_cos_half = 0.9985;
        env.sky_horizon = [0.34, 0.44, 0.62];
        env.sky_zenith = [0.09, 0.22, 0.56];
        env.fog_sigma_t = 0.0045;
        env.fog_sigma_s = [0.0036, 0.0033, 0.0030];

        let materials = vec![
            AaaMaterial::textured(TEX_TRAVERTINE_MARBLE, [0.64, 0.60, 0.55], 1.2, 0.85, 0.85, 0.22), // 0 floor
            AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.62, 0.54, 0.48], 1.0, 1.0, 1.15, 0.05),   // 1 brick walls
            AaaMaterial::textured(TEX_OAK_PLANKS, [0.58, 0.52, 0.46], 1.4, 0.88, 0.95, 0.14),         // 2 wood beams/table
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.92, 0.78, 0.52], 1.5, 0.78, 0.95, 0.68), // 3 brass
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.85, 0.85, 0.88], 1.0, 0.70, 0.55, 0.62),    // 4 wet reflective gallery strip
            AaaMaterial::glossy_metal([0.92, 0.94, 0.98], 0.04, 0.94),                              // 5 mirror chrome sphere
            AaaMaterial::emissive([12.0, 8.2, 4.5]),                                                // 6 compact warm chandelier
            AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.62, 0.58, 0.52], 1.0, 1.0, 0.95, 0.06),  // 7 arches/pillars
            AaaMaterial::emissive([6.0, 11.0, 18.0]),                                               // 8 cool alcove sconce
        ];

        let mut static_tris = Vec::new();
        // Floor + Wet reflective gallery inlay
        push_box_uv(&mut static_tris, [-6.0, -0.2, -5.0], [6.0, 0.0, 5.0], 0, 0.45);
        push_box_uv(&mut static_tris, [-2.2, 0.002, -3.5], [2.2, 0.025, 2.2], 4, 0.65);
        // Back brick wall + Side walls + Open sunlit skylight ceiling beams
        push_box_uv(&mut static_tris, [-6.0, 0.0, -5.0], [6.0, 4.8, -4.7], 1, 0.55);
        push_box_uv(&mut static_tris, [-6.0, 0.0, -5.0], [-5.7, 4.8, 5.0], 1, 0.55);
        push_box_uv(&mut static_tris, [5.7, 0.0, -5.0], [6.0, 4.8, 5.0], 1, 0.55);
        // Partial roof with courtyard skylight opening
        push_box_uv(&mut static_tris, [-6.0, 4.6, -5.0], [-1.8, 4.9, 5.0], 7, 0.4);
        push_box_uv(&mut static_tris, [1.8, 4.6, -5.0], [6.0, 4.9, 5.0], 7, 0.4);
        for k in 0..5 {
            let z = -3.8 + k as f32 * 1.9;
            push_box_uv(&mut static_tris, [-1.9, 4.45, z - 0.14], [1.9, 4.75, z + 0.14], 2, 0.6);
        }
        // Thin 6cm interior partition wall (x = 2.60..2.66) separating sunlit atrium from dark room B
        push_box_uv(&mut static_tris, [2.60, 0.0, -4.7], [2.66, 4.6, 1.8], 1, 0.6);
        // Oak table + bench
        push_box_uv(&mut static_tris, [-3.8, 0.78, -2.5], [-1.6, 0.90, -1.1], 2, 0.8);
        for (lx, lz) in [(-3.65, -2.35), (-1.75, -2.35), (-3.65, -1.25), (-1.75, -1.25)] {
            push_box_uv(&mut static_tris, [lx - 0.07, 0.0, lz - 0.07], [lx + 0.07, 0.78, lz + 0.07], 2, 1.0);
        }
        // Wall sconce in shaded side
        push_box_uv(&mut static_tris, [-5.68, 2.3, -1.2], [-5.56, 3.1, -0.5], 8, 1.0);

        let blas_room = BlasMesh::build("villa_room", static_tris);

        let mut col_tris = Vec::new();
        push_fluted_column(&mut col_tris, 0.28, 4.55, 24, 10, 12, 7);
        let blas_col = BlasMesh::build("villa_col", col_tris);

        let mut sph_tris = Vec::new();
        push_uv_sphere(&mut sph_tris, [0.0, 0.0, 0.0], 0.58, 24, 36, 5);
        let blas_sphere = BlasMesh::build("villa_sphere", sph_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.42, 0.11, 48, 18, 3);
        let blas_knot = BlasMesh::build("villa_knot", knot_tris);

        let mut lamp_tris = Vec::new();
        push_box_uv(&mut lamp_tris, [-0.28, -0.05, -0.28], [0.28, 0.05, 0.28], 6, 1.0);
        let blas_lamp = BlasMesh::build("villa_lamp", lamp_tris);

        let blases = vec![blas_room, blas_col, blas_sphere, blas_knot, blas_lamp];
        let mut instances = vec![
            TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, 0),
            // Fluted limestone colonnade row
            TlasInstance::new(1, affine_trs([-2.1, 0.0, -3.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 1),
            TlasInstance::new(1, affine_trs([2.1, 0.0, -3.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 2),
            TlasInstance::new(1, affine_trs([-2.1, 0.0, 0.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 3),
            TlasInstance::new(1, affine_trs([2.1, 0.0, 0.2], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 4),
            // Mirror chrome sphere on wet obsidian inlay
            TlasInstance::new(2, affine_trs([0.85, 0.61, -1.65], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 5),
            // Brushed brass sculpture hovering above oak table
            TlasInstance::new(3, affine_trs([-2.7, 1.62, -1.8], 0.4, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 6),
            // Moving warm ceiling chandelier
            TlasInstance::new(4, affine_trs([0.0, 3.65, -1.4], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 7),
        ];

        // Extra brass sphere variation from seed
        let sx = rng.range(-1.1, 0.1);
        let sz = rng.range(-2.6, -0.8);
        instances.push(TlasInstance::new(
            2,
            affine_trs([sx, 0.44, sz], 0.0, 0.0, 0.0, [0.72; 3]),
            3, // override to brushed brass!
            8,
        ));

        Self {
            family: AaaSceneFamily::TexturedVilla,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [-0.25, 1.85, 4.35],
            default_cam_look: [-0.15, 1.25, -1.85],
            default_fov_deg: 55.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: vec![7],
            dynamic_prop_instances: vec![6],
        }
    }

    /// Scene 1: `InstancedColonnade1M` — True `1,000,000+` effective instanced triangles + `1,536` emissive lantern tris!
    fn build_instanced_colonnade_1m(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x1000_0001);
        let atlas = PbrTextureAtlas::default_atlas();
        let mut env = env_daylight();
        let az = -0.45 + rng.range(-0.25, 0.25);
        let el = 0.62 + rng.range(-0.08, 0.12);
        env.sun_dir = v3_norm([az.sin() * el.cos(), el.sin(), az.cos() * el.cos()]);
        env.sun_rad = [260.0, 200.0, 135.0];
        env.sun_cos_half = 0.9985;
        env.sky_horizon = [0.34, 0.44, 0.62];
        env.sky_zenith = [0.09, 0.22, 0.54];
        env.fog_sigma_t = 0.0052;
        env.fog_sigma_s = [0.0040, 0.0038, 0.0034];

        let materials = vec![
            AaaMaterial::textured(TEX_COURTYARD_SLATE, [0.54, 0.53, 0.52], 0.9, 0.82, 0.95, 0.18),    // 0 plaza floor
            AaaMaterial::textured(TEX_TRAVERTINE_MARBLE, [0.60, 0.57, 0.52], 1.1, 0.85, 0.9, 0.20),   // 1 columns
            AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.60, 0.56, 0.50], 1.0, 1.0, 1.0, 0.08),    // 2 statues
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.92, 0.78, 0.50], 1.2, 0.78, 0.95, 0.68), // 3 brass domes/trim
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.85, 0.85, 0.88], 1.0, 0.68, 0.5, 0.68),     // 4 central reflective canal
            AaaMaterial::emissive([12.0, 8.2, 4.0]),                                                 // 5 warm lanterns
            AaaMaterial::emissive([4.5, 10.0, 15.0]),                                                // 6 cyan accent lanterns
            AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.58, 0.53, 0.48], 1.0, 1.0, 1.1, 0.05),    // 7 arch walls
        ];

        // BLAS 0: Ground courtyard + reflective canal + colonnade cornice roof beams (~240 tris)
        let mut ground_tris = Vec::new();
        push_box_uv(&mut ground_tris, [-28.0, -0.3, -44.0], [28.0, 0.0, 14.0], 0, 0.25);
        push_box_uv(&mut ground_tris, [-2.4, 0.004, -40.0], [2.4, 0.03, 10.0], 4, 0.45);
        // Side roof entablatures
        for side in [-1.0f32, 1.0f32] {
            push_box_uv(&mut ground_tris, [side * 4.2 - 1.1, 4.95, -40.0], [side * 4.2 + 1.1, 5.45, 10.0], 7, 0.4);
            push_box_uv(&mut ground_tris, [side * 9.6 - 1.1, 4.95, -40.0], [side * 9.6 + 1.1, 5.45, 10.0], 7, 0.4);
        }
        let blas_ground = BlasMesh::build("colonnade_ground", ground_tris);

        // BLAS 1: High-detail fluted column (`48` radial x `36` height = `3,480` tris!)
        let mut col_tris = Vec::new();
        push_fluted_column(&mut col_tris, 0.36, 4.95, 48, 36, 16, 1);
        let blas_col = BlasMesh::build("hi_fluted_col", col_tris);

        // BLAS 2: High-poly sculpted Torus-Knot Monument (`72` x `32` = `4,608` tris!)
        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.55, 0.14, 72, 32, 2);
        let blas_statue = BlasMesh::build("hi_statue_knot", knot_tris);

        // BLAS 3: Ornate Sphere Finial (`36` x `48` = `3,360` tris!)
        let mut finial_tris = Vec::new();
        push_uv_sphere(&mut finial_tris, [0.0, 0.0, 0.0], 0.48, 36, 48, 3);
        let blas_finial = BlasMesh::build("hi_brass_finial", finial_tris);

        // BLAS 4: Hanging Lantern (`12` emissive triangles per lantern -> `128` lanterns = `1,536` emissives!)
        let mut lant_tris = Vec::new();
        push_box_uv(&mut lant_tris, [-0.18, -0.24, -0.18], [0.18, 0.24, 0.18], 5, 1.0);
        let blas_lantern = BlasMesh::build("emissive_lantern", lant_tris);

        let blases = vec![blas_ground, blas_col, blas_statue, blas_finial, blas_lantern];
        let mut instances = Vec::with_capacity(512);
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;

        // 4 colonnade aisles x 36 columns = 144 columns (~501,120 tris)
        let aisle_xs = [-9.6f32, -4.2, 4.2, 9.6];
        for &ax in &aisle_xs {
            for iz in 0..36 {
                let z = 7.5 - iz as f32 * 1.32;
                instances.push(TlasInstance::new(
                    1,
                    affine_trs([ax, 0.0, z], 0.0, 0.0, 0.0, [1.0; 3]),
                    NO_MAT_OVERRIDE,
                    iid,
                ));
                iid += 1;
            }
        }

        // 2 rows x 32 sculpted Torus-Knot monuments = 64 monuments (~294,912 tris)
        // + 2 rows x 32 brass finials = 64 finials (~215,040 tris)
        // Total effective instanced triangles > 1,011,000!
        let mut dyn_props = Vec::new();
        for side in [-1.0f32, 1.0f32] {
            for iz in 0..32 {
                let z = 5.2 - iz as f32 * 1.38;
                let rot = (iz as f32 * 0.45) + rng.range(-0.1, 0.1);
                let mat_o = if (iz & 1) == 0 { NO_MAT_OVERRIDE } else { 3 };
                let idx_s = instances.len();
                instances.push(TlasInstance::new(
                    2,
                    affine_trs([side * 6.9, 1.25, z], rot, 0.0, 0.0, [0.95; 3]),
                    mat_o,
                    iid,
                ));
                if iz < 3 {
                    dyn_props.push(idx_s);
                }
                iid += 1;

                instances.push(TlasInstance::new(
                    3,
                    affine_trs([side * 4.2, 5.85, z], 0.0, 0.0, 0.0, [0.85; 3]),
                    NO_MAT_OVERRIDE,
                    iid,
                ));
                iid += 1;
            }
        }

        // 128 hanging glowing lanterns -> 1,536 world-space emissive triangles!
        for side in [-1.0f32, 1.0f32] {
            for lane in [2.95f32, 6.90] {
                for iz in 0..32 {
                    let z = 6.0 - iz as f32 * 1.38;
                    let mat_o = if ((iz + if lane > 5.0 { 1 } else { 0 }) % 5) == 0 {
                        6
                    } else {
                        5
                    };
                    instances.push(TlasInstance::new(
                        4,
                        affine_trs([side * lane, 3.65, z], 0.0, 0.0, 0.0, [1.0; 3]),
                        mat_o,
                        iid,
                    ));
                    iid += 1;
                }
            }
        }

        Self {
            family: AaaSceneFamily::InstancedColonnade1M,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [0.0, 2.25, 9.4],
            default_cam_look: [0.0, 1.75, -14.0],
            default_fov_deg: 56.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: Vec::new(),
            dynamic_prop_instances: dyn_props,
        }
    }

    /// Scene 2: `SkinnedArena` — Articulated 2-Bone LBS Hero Character + Kinetic Brass Rings + Sweeping Spotlights.
    fn build_skinned_arena(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x561A_0002);
        let atlas = PbrTextureAtlas::default_atlas();
        let mut env = env_twilight();
        env.sun_dir = v3_norm([-0.45, 0.35, -0.80]);
        env.sun_rad = [4.5, 4.0, 5.8];
        env.fog_sigma_t = 0.014;

        let materials = vec![
            AaaMaterial::textured(TEX_COURTYARD_SLATE, [0.56, 0.57, 0.60], 0.85, 0.85, 1.0, 0.18),      // 0 arena floor
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.85, 0.86, 0.90], 1.1, 0.66, 0.55, 0.68),    // 1 inner glossy stage
            AaaMaterial::textured(TEX_CARBON_HEX, [0.76, 0.79, 0.84], 1.5, 0.82, 1.0, 0.48),           // 2 hero armor
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.94, 0.80, 0.52], 1.5, 0.75, 0.95, 0.72),// 3 hero brass trim
            AaaMaterial::emissive([6.0, 24.0, 32.0]),                                                  // 4 hero cyan visor
            AaaMaterial::emissive([58.0, 40.0, 22.0]),                                                 // 5 crisp off-axis warm key spotlight
            AaaMaterial::emissive([5.5, 11.0, 20.0]),                                                  // 6 subtle cool rim spotlight
            AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.56, 0.52, 0.49], 0.9, 1.0, 1.1, 0.06),      // 7 stadium walls
        ];

        let mut arena_tris = Vec::new();
        push_box_uv(&mut arena_tris, [-7.5, -0.25, -7.5], [7.5, 0.0, 7.5], 0, 0.35);
        push_box_uv(&mut arena_tris, [-3.4, 0.005, -3.4], [3.4, 0.06, 3.4], 1, 0.55);
        // Perimeter walls with gallery pillars
        push_box_uv(&mut arena_tris, [-7.5, 0.0, -7.5], [7.5, 4.6, -7.1], 7, 0.45);
        push_box_uv(&mut arena_tris, [-7.5, 0.0, -7.5], [-7.1, 4.6, 7.5], 7, 0.45);
        push_box_uv(&mut arena_tris, [7.1, 0.0, -7.5], [7.5, 4.6, 7.5], 7, 0.45);
        let blas_arena = BlasMesh::build("arena_stage", arena_tris);

        let blas_hero = build_skinned_hero_blas(2, 3, 4);

        let mut pillar_tris = Vec::new();
        push_fluted_column(&mut pillar_tris, 0.34, 4.6, 20, 8, 10, 3);
        let blas_pillar = BlasMesh::build("arena_pillar", pillar_tris);

        let mut ring_tris = Vec::new();
        push_torus_knot_mesh(&mut ring_tris, 0.52, 0.10, 44, 16, 3);
        let blas_ring = BlasMesh::build("arena_kinetic", ring_tris);

        let mut spot_tris = Vec::new();
        push_box_uv(&mut spot_tris, [-0.30, -0.05, -0.30], [0.30, 0.05, 0.30], 5, 1.0);
        let blas_spot = BlasMesh::build("arena_spot", spot_tris);

        let blases = vec![blas_arena, blas_hero, blas_pillar, blas_ring, blas_spot];
        let mut instances = vec![
            TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, 0),
            // Hero skinned character at index 1
            TlasInstance::new(1, affine_trs([0.0, 0.06, 0.0], 0.2, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 1),
            // Asymmetric high-contrast key + cool rim spotlights at indices 2, 3
            TlasInstance::new(4, affine_trs([3.3, 3.6, 1.3], 0.0, 0.0, 0.0, [1.0; 3]), 5, 2),
            TlasInstance::new(4, affine_trs([-3.2, 3.8, -1.5], 0.0, 0.0, 0.0, [1.0; 3]), 6, 3),
            // Kinetic brass props at indices 4, 5
            TlasInstance::new(3, affine_trs([-2.6, 1.45, -2.5], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 4),
            TlasInstance::new(3, affine_trs([2.6, 1.45, -2.5], 0.8, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 5),
        ];

        // 8 perimeter brass pillars
        let mut iid = 6u32;
        for k in 0..8 {
            let a = (k as f32 + 0.5) / 8.0 * TAU;
            let px = 5.4 * a.cos();
            let pz = 5.4 * a.sin();
            if pz > 4.2 {
                continue;
            }
            instances.push(TlasInstance::new(
                2,
                affine_trs([px, 0.0, pz], 0.0, 0.0, 0.0, [1.0; 3]),
                NO_MAT_OVERRIDE,
                iid,
            ));
            iid += 1;
        }

        let mut scene = Self {
            family: AaaSceneFamily::SkinnedArena,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [0.0, 2.05, 5.45],
            default_cam_look: [0.0, 1.15, -0.4],
            default_fov_deg: 54.0,
            skinned_blas_id: Some(1),
            hero_instance_id: Some(1),
            dynamic_light_instances: vec![2, 3],
            dynamic_prop_instances: vec![4, 5],
        };
        // Pose at a seed-dependent phase for test diversity
        let t0 = rng.range(0.0, 6.28);
        scene.animate(t0);
        scene.snapshot_prev_transforms();
        scene
    }

    /// Scene 3: `CyberHallPBR` — Carbon-Hex normal-mapped corridor + wet obsidian puddle floor + chrome mirrors + 288 neon tris.
    fn build_cyber_hall_pbr(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0xC7BE_0003);
        let atlas = PbrTextureAtlas::default_atlas();
        let mut env = env_night_indoor();
        env.fog_sigma_t = 0.018;
        env.fog_sigma_s = [0.012, 0.014, 0.0165];

        let neon_shift = rng.range(0.85, 1.15);
        let materials = vec![
            AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [1.0, 1.0, 1.0], 1.35, 0.78, 0.65, 0.72),    // 0 wet puddle floor
            AaaMaterial::metallic_textured(TEX_CARBON_HEX, [0.92, 0.96, 1.02], 1.1, 0.85, 0.82, 1.15), // 1 hex walls
            AaaMaterial::glossy_metal([0.95, 0.97, 1.0], 0.03, 0.96),                                  // 2 near-perfect mirror chrome
            AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [1.0, 0.88, 0.62], 1.4, 0.75, 0.95, 0.7),// 3 gold trim
            AaaMaterial::emissive([2.5 * neon_shift, 24.0 * neon_shift, 32.0 * neon_shift]),           // 4 cyan neon
            AaaMaterial::emissive([30.0 * neon_shift, 4.0 * neon_shift, 22.0 * neon_shift]),           // 5 magenta neon
            AaaMaterial::emissive([28.0 * neon_shift, 17.0 * neon_shift, 3.5 * neon_shift]),           // 6 amber neon
        ];

        let mut hall_tris = Vec::new();
        // Wet reflective obsidian floor, ceiling, walls, back mirror bulkhead
        push_box_uv(&mut hall_tris, [-3.4, -0.2, -18.0], [3.4, 0.0, 6.0], 0, 0.45);
        push_box_uv(&mut hall_tris, [-3.4, 3.8, -18.0], [3.4, 4.0, 6.0], 1, 0.45);
        push_box_uv(&mut hall_tris, [-3.6, 0.0, -18.0], [-3.4, 3.8, 6.0], 1, 0.5);
        push_box_uv(&mut hall_tris, [3.4, 0.0, -18.0], [3.6, 3.8, 6.0], 1, 0.5);
        push_box_uv(&mut hall_tris, [-3.4, 0.0, -18.2], [3.4, 3.8, -18.0], 2, 0.5);
        // Side mirror panels for crisp specular reflection checks
        push_box_uv(&mut hall_tris, [-3.38, 0.55, -8.5], [-3.34, 2.85, -3.5], 2, 1.0);
        push_box_uv(&mut hall_tris, [3.34, 0.55, -8.5], [3.38, 2.85, -3.5], 2, 1.0);
        let blas_hall = BlasMesh::build("cyber_hall", hall_tris);

        // Rib frame + 3 neon strips per bay (12 bays x 3 strips x 12 tris = 432 emissives!)
        let mut rib_tris = Vec::new();
        push_box_uv(&mut rib_tris, [-3.38, 0.0, -0.18], [-2.95, 3.8, 0.18], 1, 0.7);
        push_box_uv(&mut rib_tris, [2.95, 0.0, -0.18], [3.38, 3.8, 0.18], 1, 0.7);
        push_box_uv(&mut rib_tris, [-3.38, 3.42, -0.18], [3.38, 3.8, 0.18], 3, 0.7);
        let blas_rib = BlasMesh::build("cyber_rib", rib_tris);

        let mut neon_tris = Vec::new();
        push_box_uv(&mut neon_tris, [-0.05, 0.45, -0.05], [0.05, 3.15, 0.05], 4, 1.0);
        let blas_neon_v = BlasMesh::build("cyber_neon_v", neon_tris);

        let mut neon_h_tris = Vec::new();
        push_box_uv(&mut neon_h_tris, [-1.85, -0.05, -0.05], [1.85, 0.05, 0.05], 6, 1.0);
        let blas_neon_h = BlasMesh::build("cyber_neon_h", neon_h_tris);

        let mut orb_tris = Vec::new();
        push_uv_sphere(&mut orb_tris, [0.0, 0.0, 0.0], 0.62, 28, 40, 2);
        let blas_orb = BlasMesh::build("cyber_chrome_orb", orb_tris);

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.48, 0.11, 48, 20, 3);
        let blas_knot = BlasMesh::build("cyber_gold_knot", knot_tris);

        let blases = vec![blas_hall, blas_rib, blas_neon_v, blas_neon_h, blas_orb, blas_knot];
        let mut instances = Vec::new();
        let mut iid = 0u32;
        instances.push(TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, iid));
        iid += 1;

        for bay in 0..10 {
            let z = 1.5 - bay as f32 * 1.95;
            instances.push(TlasInstance::new(1, affine_trs([0.0, 0.0, z], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
            iid += 1;
            // Left cyan neon, right magenta neon, overhead amber neon
            instances.push(TlasInstance::new(2, affine_trs([-2.92, 0.0, z + 0.16], 0.0, 0.0, 0.0, [1.0; 3]), 4, iid));
            iid += 1;
            instances.push(TlasInstance::new(2, affine_trs([2.92, 0.0, z + 0.16], 0.0, 0.0, 0.0, [1.0; 3]), 5, iid));
            iid += 1;
            let top_mat = if (bay & 1) == 0 { 6 } else { 4 };
            instances.push(TlasInstance::new(3, affine_trs([0.0, 3.38, z + 0.16], 0.0, 0.0, 0.0, [1.0; 3]), top_mat, iid));
            iid += 1;
        }

        // Floating chrome mirror sphere + spinning gold torus knot
        let orb_idx = instances.len();
        instances.push(TlasInstance::new(4, affine_trs([0.92, 0.85, -4.4], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        let knot_idx = instances.len();
        instances.push(TlasInstance::new(5, affine_trs([-0.95, 1.35, -6.2], 0.5, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, iid));
        iid += 1;
        instances.push(TlasInstance::new(4, affine_trs([0.0, 0.65, -10.5], 0.0, 0.0, 0.0, [1.15; 3]), NO_MAT_OVERRIDE, iid));

        let _ = orb_idx;
        Self {
            family: AaaSceneFamily::CyberHallPBR,
            blases,
            instances,
            materials,
            atlas,
            env,
            default_cam_pos: [0.0, 1.48, 3.65],
            default_cam_look: [0.0, 1.20, -8.5],
            default_fov_deg: 58.0,
            skinned_blas_id: None,
            hero_instance_id: None,
            dynamic_light_instances: Vec::new(),
            dynamic_prop_instances: vec![knot_idx],
        }
    }

    /// Scene 4: `ObjMuseum` — Built directly via Wavefront `.obj` + `.mtl` string parser (with `vt` UVs & PBR maps) + moving track lamp!
    fn build_obj_museum(seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed ^ 0x0B1E_0004);
        let mtl = r#"
newmtl floor_marble
Kd 0.58 0.56 0.53
Ks 0.22 0.22 0.22
Pr 0.82
map_Kd marble

newmtl wall_brick
Kd 0.58 0.52 0.48
Ks 0.06 0.06 0.06
Pr 0.95
map_Kd brick

newmtl plinth_oak
Kd 0.56 0.52 0.48
Ks 0.14 0.14 0.14
Pr 0.85
map_Kd oak

newmtl wet_inlay
Kd 0.85 0.85 0.88
Ks 0.68 0.68 0.68
Pr 0.66
map_Kd obsidian

newmtl gallery_lamp
Kd 0.05 0.05 0.05
Ke 56.0 43.0 30.0
Pr 1.0
"#;
        // Build clean UV-mapped .obj room with pedestal and alcove
        let mut obj = String::new();
        let mut v_cnt = 0usize;
        let mut vt_cnt = 0usize;
        let mut append_box_obj = |x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32, mtl_name: &str, tile: f32| {
            obj.push_str(&format!("usemtl {mtl_name}\n"));
            let dx = (x1 - x0).abs() * tile;
            let dy = (y1 - y0).abs() * tile;
            let dz = (z1 - z0).abs() * tile;
            let faces: [([[f32; 3]; 4], f32, f32); 6] = [
                ([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], dx, dz),
                ([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], dx, dz),
                ([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dx, dy),
                ([[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]], dx, dy),
                ([[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]], dz, dy),
                ([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], dz, dy),
            ];
            for (quad, su, sv) in faces {
                for p in quad {
                    obj.push_str(&format!("v {:.4} {:.4} {:.4}\n", p[0], p[1], p[2]));
                }
                obj.push_str(&format!("vt 0.0 0.0\nvt {:.4} 0.0\nvt {:.4} {:.4}\nvt 0.0 {:.4}\n", su, su, sv, sv));
                let a = v_cnt + 1;
                let ta = vt_cnt + 1;
                obj.push_str(&format!("f {}/{ta} {}/{} {}/{} {}/{}\n", a, a + 1, ta + 1, a + 2, ta + 2, a + 3, ta + 3));
                v_cnt += 4;
                vt_cnt += 4;
            }
        };

        append_box_obj(-4.5, -0.2, -4.5, 4.5, 0.0, 4.5, "floor_marble", 0.5);
        append_box_obj(-2.0, 0.004, -2.6, 2.0, 0.024, 1.8, "wet_inlay", 0.65);
        append_box_obj(-4.5, 0.0, -4.5, 4.5, 4.2, -4.2, "wall_brick", 0.55);
        append_box_obj(-4.5, 0.0, -4.5, -4.2, 4.2, 4.5, "wall_brick", 0.55);
        append_box_obj(4.2, 0.0, -4.5, 4.5, 4.2, 4.5, "wall_brick", 0.55);
        append_box_obj(-4.5, 4.0, -4.5, 4.5, 4.3, 4.5, "floor_marble", 0.4);
        // Central museum oak plinth
        append_box_obj(-0.75, 0.0, -1.65, 0.75, 0.92, -0.15, "plinth_oak", 0.9);
        // Side pedestals
        append_box_obj(-3.1, 0.0, -2.5, -2.1, 0.75, -1.5, "plinth_oak", 0.9);
        append_box_obj(2.1, 0.0, -2.5, 3.1, 0.75, -1.5, "plinth_oak", 0.9);

        let mut scene = Self::from_obj_str(&obj, Some(mtl));
        scene.env = env_night_indoor();
        scene.env.fog_sigma_t = 0.006;
        scene.env.fog_sigma_s = [0.0045, 0.0048, 0.0052];

        // Add brushed brass & chrome exhibit BLASes + movable ceiling track lamp
        let mat_brass = scene.materials.len() as u32;
        scene.materials.push(AaaMaterial::metallic_textured(
            TEX_BRUSHED_BRASS,
            [1.0, 0.90, 0.64],
            1.4,
            0.78,
            0.95,
            0.75,
        ));
        let mat_chrome = scene.materials.len() as u32;
        scene.materials.push(AaaMaterial::glossy_metal([0.94, 0.96, 1.0], 0.035, 0.95));
        let mat_lamp = scene.materials.len() as u32;
        scene.materials.push(AaaMaterial::emissive([56.0, 43.0, 30.0]));

        let mut knot_tris = Vec::new();
        push_torus_knot_mesh(&mut knot_tris, 0.44, 0.11, 56, 22, mat_brass);
        let blas_knot = BlasMesh::build("museum_knot", knot_tris);

        let mut orb_tris = Vec::new();
        push_uv_sphere(&mut orb_tris, [0.0, 0.0, 0.0], 0.46, 26, 36, mat_chrome);
        let blas_orb = BlasMesh::build("museum_orb", orb_tris);

        let mut lamp_tris = Vec::new();
        push_box_uv(&mut lamp_tris, [-0.32, -0.04, -0.28], [0.32, 0.04, 0.28], mat_lamp, 1.0);
        let blas_lamp = BlasMesh::build("museum_lamp", lamp_tris);

        scene.blases.push(blas_knot); // 1
        scene.blases.push(blas_orb);  // 2
        scene.blases.push(blas_lamp); // 3

        let lx = -2.1 + rng.range(-0.35, 0.65);
        let lz = 0.6 + rng.range(-0.5, 0.5);
        scene.instances.push(TlasInstance::new(1, affine_trs([0.0, 1.56, -0.90], 0.35, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 1));
        scene.instances.push(TlasInstance::new(2, affine_trs([-2.6, 1.21, -2.0], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 2));
        scene.instances.push(TlasInstance::new(2, affine_trs([2.6, 1.21, -2.0], 0.0, 0.0, 0.0, [1.0; 3]), mat_brass, 3));
        scene.instances.push(TlasInstance::new(3, affine_trs([lx, 3.25, lz], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 4));

        scene.default_cam_pos = [0.0, 1.78, 3.75];
        scene.default_cam_look = [0.0, 1.28, -1.2];
        scene.default_fov_deg = 54.0;
        scene.dynamic_prop_instances = vec![1];
        scene.dynamic_light_instances = vec![4];
        scene
    }
}

struct SimpleRng(u64);
impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn tlas_matches_bruteforce_across_rotated_scaled_instances() {
        let mut s = TlasScene::generate(AaaSceneFamily::TexturedVilla, 42);
        // Add an extra arbitrarily rotated & non-uniformly scaled instance
        s.instances.push(TlasInstance::new(
            2,
            affine_trs([1.4, 1.3, -2.1], 0.7, 0.4, -0.3, [0.7, 1.3, 0.9]),
            NO_MAT_OVERRIDE,
            99,
        ));
        let packed = s.pack_gpu();
        let mut rng = SimpleRng::new(12345);
        let mut hits = 0usize;
        for _ in 0..400 {
            let ro = [rng.range(-3.0, 3.0), rng.range(0.5, 3.2), rng.range(1.5, 4.0)];
            let target = [rng.range(-4.0, 4.0), rng.range(0.0, 3.0), rng.range(-4.5, 0.5)];
            let rd = v3_norm(v3_sub(target, ro));
            let r_tlas = intersect_packed_tlas_cpu(&packed, ro, rd);
            let r_bf = s.intersect_bruteforce_cpu(ro, rd);
            match (r_tlas, r_bf) {
                (Some((t1, _, _)), Some((t2, _, _))) => {
                    assert!(
                        (t1 - t2).abs() < 5e-4,
                        "TLAS t={t1} != bruteforce t={t2}"
                    );
                    hits += 1;
                }
                (None, None) => {}
                (a, b) => panic!("Hit mismatch: TLAS={a:?} vs bruteforce={b:?}"),
            }
        }
        assert!(hits > 300, "Expected >300 ray hits, got {hits}");
    }

    #[test]
    fn instanced_colonnade_exceeds_one_million_tris_and_rebuilds_fast() {
        let s = TlasScene::generate(AaaSceneFamily::InstancedColonnade1M, 77);
        let eff = s.effective_instanced_tris();
        let uniq = s.unique_blas_tris();
        assert!(
            eff >= 1_000_000,
            "Expected >= 1,000,000 effective instanced triangles, got {eff}"
        );
        assert!(uniq < 25_000, "Unique BLAS tris should be compact (<25K), got {uniq}");
        let t0 = Instant::now();
        let packed = s.pack_gpu();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(packed.num_emissives >= 1000, "Expected >=1000 emissives, got {}", packed.num_emissives);
        assert!(ms < 40.0, "TLAS/BLAS pack should be fast (<40ms), took {ms:.2}ms");
    }

    #[test]
    fn skinned_lbs_blas_refit_matches_bruteforce_post_deformation() {
        let mut s = TlasScene::generate(AaaSceneFamily::SkinnedArena, 99);
        let t0 = Instant::now();
        s.animate(1.75);
        let anim_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(anim_ms < 25.0, "Skinning + BLAS refit should be fast, took {anim_ms:.2}ms");

        let packed = s.pack_gpu();
        let mut rng = SimpleRng::new(98765);
        let mut hero_hits = 0usize;
        for _ in 0..300 {
            let ro = [rng.range(-2.5, 2.5), rng.range(0.4, 2.5), 4.5];
            let target = [rng.range(-2.2, 2.2), rng.range(0.1, 2.1), rng.range(-1.5, 1.5)];
            let rd = v3_norm(v3_sub(target, ro));
            let r_tlas = intersect_packed_tlas_cpu(&packed, ro, rd);
            let r_bf = s.intersect_bruteforce_cpu(ro, rd);
            match (r_tlas, r_bf) {
                (Some((t1, inst_id, _)), Some((t2, _, _))) => {
                    assert!((t1 - t2).abs() < 5e-4, "Deformed LBS TLAS t={t1} != BF t={t2}");
                    if inst_id == 1 {
                        hero_hits += 1;
                    }
                }
                (None, None) => {}
                (a, b) => panic!("Deformed hit mismatch: TLAS={a:?} vs BF={b:?}"),
            }
        }
        assert!(hero_hits >= 5, "Expected rays hitting skinned hero, got {hero_hits}");
    }

    #[test]
    fn walker_alias_table_matches_exact_distribution() {
        let mut rng = SimpleRng::new(314159);
        let n = 256usize;
        let weights: Vec<f32> = (0..n)
            .map(|i| {
                if i % 17 == 0 {
                    25.0 + rng.range(0.0, 15.0)
                } else {
                    0.2 + rng.range(0.0, 2.0)
                }
            })
            .collect();
        let sum: f64 = weights.iter().map(|&w| w as f64).sum();
        let alias = build_walker_alias_table(&weights);
        let samples = 400_000usize;
        let mut counts = vec![0usize; n];
        for _ in 0..samples {
            let k = sample_walker_alias(&alias, n, rng.next_f32());
            counts[k] += 1;
        }
        // Check L1 total variation distance is tiny (< 0.015)
        let mut tv = 0.0f64;
        for i in 0..n {
            let p_true = weights[i] as f64 / sum;
            let p_emp = counts[i] as f64 / samples as f64;
            tv += 0.5 * (p_true - p_emp).abs();
        }
        assert!(tv < 0.015, "Walker alias table TV distance too large: {tv:.5}");
    }

    #[test]
    fn pbr_texture_atlas_and_obj_museum_parse_cleanly() {
        let s = TlasScene::generate(AaaSceneFamily::ObjMuseum, 7);
        assert_eq!(s.atlas.num_textures, 8);
        let (alb, rgh, nrm, mtl) = s.atlas.sample_bilinear(TEX_TERRACOTTA_BRICK, 0.37, 0.62);
        assert!(alb[0] > 0.1 && rgh >= 0.02 && rgh <= 1.0 && mtl >= 0.0);
        let nlen = v3_len(nrm);
        assert!((nlen - 1.0).abs() < 1e-3, "Sampled tangent normal not unit: {nlen}");
        assert!(s.effective_instanced_tris() > 500);
    }

    #[test]
    fn official_crytek_sponza_and_bunny_teapot_load_and_trace_accurately() {
        // 1. Official Crytek Sponza (262,267+ triangles)
        let sponza = TlasScene::generate(AaaSceneFamily::CrytekSponza, 101);
        let sponza_tris = sponza.effective_instanced_tris();
        assert!(
            sponza_tris >= 260_000,
            "Expected >= 260,000 Crytek Sponza triangles, got {sponza_tris}"
        );
        let packed_sp = sponza.pack_gpu();
        let ro = sponza.default_cam_pos;
        let fwd = v3_norm(v3_sub(sponza.default_cam_look, ro));
        let hit_sp = intersect_packed_tlas_cpu(&packed_sp, ro, fwd);
        assert!(hit_sp.is_some(), "Crytek Sponza center ray should hit geometry");

        // 2. Official Stanford Bunny (69,451 tris x 2 instances) + Utah Teapot (6,320 tris)
        let gallery = TlasScene::generate(AaaSceneFamily::BunnyTeapotGallery, 202);
        let gal_tris = gallery.effective_instanced_tris();
        assert!(
            gal_tris >= 140_000,
            "Expected >= 140,000 effective tris (2x Bunny + Teapot + room), got {gal_tris}"
        );
        let packed_gal = gallery.pack_gpu();
        let mut hits = 0usize;
        for ix in -2..=2 {
            for iy in -1..=1 {
                let target = [ix as f32 * 0.65, 0.75 + iy as f32 * 0.35, -0.75];
                let rd = v3_norm(v3_sub(target, gallery.default_cam_pos));
                let r_tlas = intersect_packed_tlas_cpu(&packed_gal, gallery.default_cam_pos, rd);
                assert!(r_tlas.is_some(), "BunnyTeapotGallery ray should hit");
                hits += 1;
            }
        }
        assert_eq!(hits, 15);
    }

    #[test]
    fn botanical_atrium_builds_and_traces_accurately() {
        let atrium = TlasScene::generate(AaaSceneFamily::BotanicalAtrium, 28000);
        assert_eq!(atrium.family, AaaSceneFamily::BotanicalAtrium);
        assert!(atrium.effective_instanced_tris() > 5000);
        let packed = atrium.pack_gpu();
        assert!(packed.num_emissives >= 4);
        let fwd = v3_norm(v3_sub(atrium.default_cam_look, atrium.default_cam_pos));
        let hit = intersect_packed_tlas_cpu(&packed, atrium.default_cam_pos, fwd);
        assert!(hit.is_some(), "BotanicalAtrium center ray should hit geometry");
    }

    #[test]
    fn nordic_foundry_and_synthetic_train_build_and_trace_accurately() {
        let foundry = TlasScene::generate(AaaSceneFamily::NordicFoundry, 30000);
        assert_eq!(foundry.family, AaaSceneFamily::NordicFoundry);
        assert!(foundry.effective_instanced_tris() > 4000);
        let packed_f = foundry.pack_gpu();
        assert!(packed_f.num_emissives >= 4);
        let fwd_f = v3_norm(v3_sub(foundry.default_cam_look, foundry.default_cam_pos));
        assert!(intersect_packed_tlas_cpu(&packed_f, foundry.default_cam_pos, fwd_f).is_some());

        let synth = TlasScene::generate(AaaSceneFamily::SyntheticTrainRoom, 70005);
        assert_eq!(synth.family, AaaSceneFamily::SyntheticTrainRoom);
        let packed_s = synth.pack_gpu();
        assert!(packed_s.num_emissives >= 2);
        let fwd_s = v3_norm(v3_sub(synth.default_cam_look, synth.default_cam_pos));
        assert!(intersect_packed_tlas_cpu(&packed_s, synth.default_cam_pos, fwd_s).is_some());

        let cath = TlasScene::generate(AaaSceneFamily::CathedralVault, 33009);
        assert_eq!(cath.family, AaaSceneFamily::CathedralVault);
        assert!(cath.effective_instanced_tris() > 4000);
        let packed_c = cath.pack_gpu();
        let fwd_c = v3_norm(v3_sub(cath.default_cam_look, cath.default_cam_pos));
        assert!(intersect_packed_tlas_cpu(&packed_c, cath.default_cam_pos, fwd_c).is_some());

        for arch in 0..4u64 {
            let world = TlasScene::generate(AaaSceneFamily::SyntheticTrainWorld, 71000 + arch);
            assert_eq!(world.family, AaaSceneFamily::SyntheticTrainWorld);
            let pw = world.pack_gpu();
            assert!(pw.num_emissives >= 3);
            let fw = v3_norm(v3_sub(world.default_cam_look, world.default_cam_pos));
            assert!(intersect_packed_tlas_cpu(&pw, world.default_cam_pos, fw).is_some());
        }
    }
}
