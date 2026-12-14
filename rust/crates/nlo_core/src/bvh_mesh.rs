//! Arbitrary Triangle-Mesh Loader (.obj/.mtl), Procedural Game-Scale Worlds, and Binned SAH BVH2 Builder.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// GPU-aligned material record (`16` floats).
#[derive(Clone, Copy, Debug)]
pub struct TriMaterial {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub spec_albedo: [f32; 3],
    pub spec_frac: f32,
    pub emission: [f32; 3],
    pub flags: f32,
}

impl TriMaterial {
    pub fn diffuse(albedo: [f32; 3]) -> Self {
        Self {
            albedo,
            roughness: 0.92,
            spec_albedo: [0.04, 0.04, 0.04],
            spec_frac: 0.0,
            emission: [0.0, 0.0, 0.0],
            flags: 0.0,
        }
    }

    pub fn glossy(albedo: [f32; 3], spec_albedo: [f32; 3], roughness: f32, spec_frac: f32) -> Self {
        Self {
            albedo,
            roughness: roughness.clamp(0.05, 1.0),
            spec_albedo,
            spec_frac: spec_frac.clamp(0.0, 1.0),
            emission: [0.0, 0.0, 0.0],
            flags: 0.0,
        }
    }

    pub fn emissive(emission: [f32; 3]) -> Self {
        Self {
            albedo: [0.0, 0.0, 0.0],
            roughness: 1.0,
            spec_albedo: [0.0, 0.0, 0.0],
            spec_frac: 0.0,
            emission,
            flags: 1.0,
        }
    }

    pub fn pack(&self) -> [f32; 16] {
        [
            self.albedo[0], self.albedo[1], self.albedo[2], self.roughness,
            self.spec_albedo[0], self.spec_albedo[1], self.spec_albedo[2], self.spec_frac,
            self.emission[0], self.emission[1], self.emission[2], self.flags,
            0.0, 0.0, 0.0, 0.0,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeshTri {
    pub v: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    pub mat_id: u32,
    pub inst_id: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct EnvSkyFog {
    pub sun_dir: [f32; 3],
    pub sun_rad: [f32; 3],
    pub sun_cos_half: f32,
    pub sky_horizon: [f32; 3],
    pub sky_zenith: [f32; 3],
    pub fog_sigma_s: [f32; 3],
    pub fog_sigma_t: f32,
    pub fog_g: f32,
}

impl Default for EnvSkyFog {
    fn default() -> Self {
        Self {
            sun_dir: norm3([0.35, 0.85, 0.40]),
            sun_rad: [0.0, 0.0, 0.0],
            sun_cos_half: 0.996,
            sky_horizon: [0.0, 0.0, 0.0],
            sky_zenith: [0.0, 0.0, 0.0],
            fog_sigma_s: [0.0, 0.0, 0.0],
            fog_sigma_t: 0.0,
            fog_g: 0.3,
        }
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-8 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[derive(Clone, Copy, Debug)]
struct Aabb {
    bmin: [f32; 3],
    bmax: [f32; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self {
            bmin: [1e30, 1e30, 1e30],
            bmax: [-1e30, -1e30, -1e30],
        }
    }

    fn grow_pt(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            if p[k] < self.bmin[k] {
                self.bmin[k] = p[k];
            }
            if p[k] > self.bmax[k] {
                self.bmax[k] = p[k];
            }
        }
    }

    fn grow_box(&mut self, o: &Aabb) {
        for k in 0..3 {
            if o.bmin[k] < self.bmin[k] {
                self.bmin[k] = o.bmin[k];
            }
            if o.bmax[k] > self.bmax[k] {
                self.bmax[k] = o.bmax[k];
            }
        }
    }

    fn area(&self) -> f32 {
        let ex = (self.bmax[0] - self.bmin[0]).max(0.0);
        let ey = (self.bmax[1] - self.bmin[1]).max(0.0);
        let ez = (self.bmax[2] - self.bmin[2]).max(0.0);
        2.0 * (ex * ey + ey * ez + ez * ex)
    }

    fn intersect_t(&self, o: [f32; 3], inv_d: [f32; 3], tmax: f32) -> Option<f32> {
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

/// GPU-packed BVH2 inner node storing both child AABBs (`20` floats / `80` bytes):
/// `[l_min(3), l_max(3), r_min(3), r_max(3), l_first_or_node_f, l_count_f, r_first_or_node_f, r_count_f, ...pad]`
/// Note: integer fields stored as `f32::from_bits(u32)` via `bitcast`.
#[derive(Clone, Debug)]
pub struct PackedBvhGpu {
    pub bvh_nodes_f32: Vec<f32>,   // num_nodes * 16
    pub tri_isect_f32: Vec<f32>,   // num_tris * 12: v0(3), mat_bits, e1(3), inst_bits, e2(3), pad
    pub tri_shade_f32: Vec<f32>,   // num_tris * 12: n0(3), area, n1(3), pad, n2(3), pad
    pub materials_f32: Vec<f32>,   // num_mats * 16
    pub emissives_f32: Vec<f32>,   // num_emit * 16: v0(3), area, e1(3), cdf, e2(3), lum, emit(3), tri_id_bits
    pub num_nodes: usize,
    pub num_tris: usize,
    pub num_mats: usize,
    pub num_emissives: usize,
    pub world_bmin: [f32; 3],
    pub world_bmax: [f32; 3],
}

#[derive(Clone, Debug)]
struct BuildNode {
    l_box: Aabb,
    r_box: Aabb,
    l_ref: u32,
    l_count: u32, // 0 => internal node index l_ref; >0 => leaf start l_ref, count l_count
    r_ref: u32,
    r_count: u32,
}

#[derive(Clone, Debug)]
pub struct GameMeshScene {
    pub tris: Vec<MeshTri>,
    pub materials: Vec<TriMaterial>,
    pub env: EnvSkyFog,
    pub default_cam_pos: [f32; 3],
    pub default_cam_look: [f32; 3],
    pub default_fov_deg: f32,
}

impl GameMeshScene {
    /// Load Wavefront `.obj` + optional `.mtl` and center/fit cleanly.
    pub fn from_obj_str(obj_text: &str, mtl_text: Option<&str>) -> Self {
        let mut mats: Vec<TriMaterial> = vec![TriMaterial::diffuse([0.74, 0.72, 0.69])];
        let mut mat_map: HashMap<String, u32> = HashMap::new();

        if let Some(mtxt) = mtl_text {
            let mut cur_name: Option<String> = None;
            let mut cur_mat = TriMaterial::diffuse([0.74, 0.72, 0.69]);
            let commit_mat = |name_opt: &mut Option<String>, m: TriMaterial, mats: &mut Vec<TriMaterial>, map: &mut HashMap<String, u32>| {
                if let Some(nm) = name_opt.take() {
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
                        commit_mat(&mut cur_name, cur_mat, &mut mats, &mut mat_map);
                        cur_name = parts.next().map(|x| x.to_string());
                        cur_mat = TriMaterial::diffuse([0.74, 0.72, 0.69]);
                    }
                    Some("Kd") => {
                        let r = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.7);
                        let g = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.7);
                        let b = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.7);
                        cur_mat.albedo = [r, g, b];
                    }
                    Some("Ks") => {
                        let r = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        let g = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        let b = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        let sm = (r + g + b) / 3.0;
                        if sm > 0.08 {
                            cur_mat.spec_albedo = [r, g, b];
                            cur_mat.spec_frac = sm.clamp(0.1, 0.75);
                        }
                    }
                    Some("Ke") => {
                        let r = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        let g = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        let b = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                        if r + g + b > 1e-4 {
                            cur_mat.emission = [r, g, b];
                            cur_mat.flags = 1.0;
                        }
                    }
                    Some("Ns") => {
                        let ns: f32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(16.0);
                        cur_mat.roughness = (2.0 / (ns + 2.0)).sqrt().clamp(0.06, 1.0);
                    }
                    Some("Pr") => {
                        let pr: f32 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.5);
                        cur_mat.roughness = pr.clamp(0.05, 1.0);
                    }
                    _ => {}
                }
            }
            commit_mat(&mut cur_name, cur_mat, &mut mats, &mut mat_map);
        }

        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut norms: Vec<[f32; 3]> = Vec::new();
        let mut tris: Vec<MeshTri> = Vec::new();
        let mut active_mat = 0u32;
        let mut inst_id = 0u32;

        let parse_idx = |tok: &str, v_len: usize, n_len: usize| -> (usize, Option<usize>) {
            let mut segs = tok.split('/');
            let vi_raw: isize = segs.next().and_then(|x| x.parse().ok()).unwrap_or(1);
            let _vt = segs.next();
            let ni_raw: Option<isize> = segs.next().and_then(|x| if x.is_empty() { None } else { x.parse().ok() });
            let vi = if vi_raw < 0 {
                (v_len as isize + vi_raw).max(0) as usize
            } else {
                (vi_raw - 1).max(0) as usize
            };
            let ni = ni_raw.map(|nr| {
                if nr < 0 {
                    (n_len as isize + nr).max(0) as usize
                } else {
                    (nr - 1).max(0) as usize
                }
            });
            (vi.min(v_len.saturating_sub(1)), ni.map(|u| u.min(n_len.saturating_sub(1))))
        };

        for line in obj_text.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            let mut parts = s.split_whitespace();
            match parts.next() {
                Some("v") => {
                    let x = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                    let y = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                    let z = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                    verts.push([x, y, z]);
                }
                Some("vn") => {
                    let x = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                    let y = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1.0);
                    let z = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                    norms.push(norm3([x, y, z]));
                }
                Some("usemtl") => {
                    if let Some(nm) = parts.next() {
                        active_mat = *mat_map.get(nm).unwrap_or(&0);
                    }
                }
                Some("o") | Some("g") => {
                    inst_id += 1;
                }
                Some("f") => {
                    let f_toks: Vec<&str> = parts.collect();
                    if f_toks.len() < 3 || verts.is_empty() {
                        continue;
                    }
                    let (v0i, n0i) = parse_idx(f_toks[0], verts.len(), norms.len());
                    for k in 1..(f_toks.len() - 1) {
                        let (v1i, n1i) = parse_idx(f_toks[k], verts.len(), norms.len());
                        let (v2i, n2i) = parse_idx(f_toks[k + 1], verts.len(), norms.len());
                        let p0 = verts[v0i];
                        let p1 = verts[v1i];
                        let p2 = verts[v2i];
                        let fnm = cross3(sub3(p1, p0), sub3(p2, p0));
                        if dot3(fnm, fnm) < 1e-12 {
                            continue;
                        }
                        let flat_n = norm3(fnm);
                        let nn0 = n0i.map(|i| norms[i]).unwrap_or(flat_n);
                        let nn1 = n1i.map(|i| norms[i]).unwrap_or(flat_n);
                        let nn2 = n2i.map(|i| norms[i]).unwrap_or(flat_n);
                        tris.push(MeshTri {
                            v: [p0, p1, p2],
                            n: [nn0, nn1, nn2],
                            mat_id: active_mat,
                            inst_id,
                        });
                    }
                }
                _ => {}
            }
        }

        let mut env = EnvSkyFog::default();
        let has_emit = mats.iter().any(|m| m.emission[0] + m.emission[1] + m.emission[2] > 1e-4);
        if !has_emit {
            env.sun_rad = [3.8, 3.3, 2.7];
            env.sky_horizon = [0.42, 0.56, 0.78];
            env.sky_zenith = [0.18, 0.34, 0.68];
        }

        let mut bb = Aabb::empty();
        for t in &tris {
            for &p in &t.v {
                bb.grow_pt(p);
            }
        }
        let ctr = mul3(add3(bb.bmin, bb.bmax), 0.5);
        let span = sub3(bb.bmax, bb.bmin);
        let rad = (span[0].max(span[1]).max(span[2]) * 0.5).max(0.5);
        Self {
            tris,
            materials: mats,
            env,
            default_cam_pos: [ctr[0], ctr[1] + 0.1 * rad, bb.bmin[2] - 1.35 * rad],
            default_cam_look: ctr,
            default_fov_deg: 62.0,
        }
    }

    pub fn from_obj_file(obj_path: &Path) -> Result<Self, String> {
        let obj_txt = fs::read_to_string(obj_path).map_err(|e| format!("Failed reading {}: {e}", obj_path.display()))?;
        let mtl_path = obj_txt
            .lines()
            .find_map(|l| l.trim().strip_prefix("mtllib "))
            .and_then(|rel| obj_path.parent().map(|p| p.join(rel.trim())));
        let mtl_txt = mtl_path.and_then(|mp| fs::read_to_string(mp).ok());
        Ok(Self::from_obj_str(&obj_txt, mtl_txt.as_deref()))
    }

    /// Build binned SAH BVH2 and pack all triangles, BVH nodes, and power-importance emissive CDF.
    pub fn build_bvh(&self) -> PackedBvhGpu {
        assert!(!self.tris.is_empty(), "Cannot build BVH from empty triangle mesh");
        let n = self.tris.len();
        let mut tri_aabbs = Vec::with_capacity(n);
        let mut tri_cent = Vec::with_capacity(n);
        let mut world = Aabb::empty();
        for t in &self.tris {
            let mut b = Aabb::empty();
            b.grow_pt(t.v[0]);
            b.grow_pt(t.v[1]);
            b.grow_pt(t.v[2]);
            world.grow_box(&b);
            tri_cent.push([
                (t.v[0][0] + t.v[1][0] + t.v[2][0]) / 3.0,
                (t.v[0][1] + t.v[1][1] + t.v[2][1]) / 3.0,
                (t.v[0][2] + t.v[1][2] + t.v[2][2]) / 3.0,
            ]);
            tri_aabbs.push(b);
        }

        let mut indices: Vec<usize> = (0..n).collect();
        let mut nodes: Vec<BuildNode> = Vec::with_capacity(n * 2);

        struct SplitRes {
            l_box: Aabb,
            r_box: Aabb,
            mid: usize,
        }

        fn sah_split(indices: &mut [usize], tri_aabbs: &[Aabb], tri_cent: &[[f32; 3]], parent_box: &Aabb) -> Option<SplitRes> {
            let cnt = indices.len();
            if cnt <= 2 {
                return None;
            }
            const BINS: usize = 12;
            let parent_area = parent_box.area().max(1e-8);
            let mut best_cost = (cnt as f32) * 1.1; // leaf cost ~ 1.1 * cnt vs traversal 0.5 + sah
            let mut best_axis = None;
            let mut best_pos = 0.0f32;

            let mut cb = Aabb::empty();
            for &ti in indices.iter() {
                cb.grow_pt(tri_cent[ti]);
            }

            for axis in 0..3 {
                let cmin = cb.bmin[axis];
                let cmax = cb.bmax[axis];
                if (cmax - cmin) < 1e-6 {
                    continue;
                }
                let mut bin_box = [Aabb::empty(); BINS];
                let mut bin_cnt = [0u32; BINS];
                let scale = (BINS as f32) / (cmax - cmin);
                for &ti in indices.iter() {
                    let b = (((tri_cent[ti][axis] - cmin) * scale) as usize).min(BINS - 1);
                    bin_cnt[b] += 1;
                    bin_box[b].grow_box(&tri_aabbs[ti]);
                }

                let mut left_area = [0.0f32; BINS - 1];
                let mut left_cnt = [0u32; BINS - 1];
                let mut lb = Aabb::empty();
                let mut lc = 0u32;
                for i in 0..(BINS - 1) {
                    lb.grow_box(&bin_box[i]);
                    lc += bin_cnt[i];
                    left_box_update(&mut left_area[i], &lb);
                    left_cnt[i] = lc;
                }
                let mut rb = Aabb::empty();
                let mut rc = 0u32;
                for i in (0..(BINS - 1)).rev() {
                    rb.grow_box(&bin_box[i + 1]);
                    rc += bin_cnt[i + 1];
                    if left_cnt[i] == 0 || rc == 0 {
                        continue;
                    }
                    let cost = 0.4 + (left_area[i] * (left_cnt[i] as f32) + rb.area() * (rc as f32)) / parent_area;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = Some(axis);
                        best_pos = cmin + ((i + 1) as f32) / scale;
                    }
                }
            }

            let ax = best_axis?;
            let mut i = 0usize;
            let mut j = cnt;
            while i < j {
                if tri_cent[indices[i]][ax] < best_pos {
                    i += 1;
                } else {
                    j -= 1;
                    indices.swap(i, j);
                }
            }
            if i == 0 || i == cnt {
                i = cnt / 2;
            }
            let mut l_box = Aabb::empty();
            for &ti in &indices[..i] {
                l_box.grow_box(&tri_aabbs[ti]);
            }
            let mut r_box = Aabb::empty();
            for &ti in &indices[i..] {
                r_box.grow_box(&tri_aabbs[ti]);
            }
            Some(SplitRes { l_box, r_box, mid: i })
        }

        #[inline]
        fn left_box_update(out: &mut f32, lb: &Aabb) {
            *out = lb.area();
        }

        // Recursive builder returning `(ref_id, count)` where `count == 0` => internal node `ref_id`,
        // `count > 0` => leaf range `[ref_id .. ref_id + count)` in reordered `indices`.
        fn build_rec(
            base_off: usize,
            slice: &mut [usize],
            box_bounds: &Aabb,
            tri_aabbs: &[Aabb],
            tri_cent: &[[f32; 3]],
            nodes: &mut Vec<BuildNode>,
        ) -> (u32, u32) {
            if slice.len() <= 2 {
                return (base_off as u32, slice.len() as u32);
            }
            let sp = match sah_split(slice, tri_aabbs, tri_cent, box_bounds) {
                Some(s) => s,
                None => {
                    if slice.len() <= 4 {
                        return (base_off as u32, slice.len() as u32);
                    }
                    // Force longest-axis median split to guarantee shallow leaf cap
                    let ex = sub3(box_bounds.bmax, box_bounds.bmin);
                    let ax = if ex[0] >= ex[1] && ex[0] >= ex[2] {
                        0
                    } else if ex[1] >= ex[2] {
                        1
                    } else {
                        2
                    };
                    slice.sort_by(|&a, &b| tri_cent[a][ax].total_cmp(&tri_cent[b][ax]));
                    let mid = slice.len() / 2;
                    let mut lb = Aabb::empty();
                    let mut rb = Aabb::empty();
                    for &ti in &slice[..mid] {
                        lb.grow_box(&tri_aabbs[ti]);
                    }
                    for &ti in &slice[mid..] {
                        rb.grow_box(&tri_aabbs[ti]);
                    }
                    SplitRes { l_box: lb, r_box: rb, mid }
                }
            };

            let node_idx = nodes.len();
            nodes.push(BuildNode {
                l_box: sp.l_box,
                r_box: sp.r_box,
                l_ref: 0,
                l_count: 0,
                r_ref: 0,
                r_count: 0,
            });
            let (l_slice, r_slice) = slice.split_at_mut(sp.mid);
            let (l_ref, l_cnt) = build_rec(base_off, l_slice, &sp.l_box, tri_aabbs, tri_cent, nodes);
            let (r_ref, r_cnt) = build_rec(base_off + sp.mid, r_slice, &sp.r_box, tri_aabbs, tri_cent, nodes);
            nodes[node_idx].l_ref = l_ref;
            nodes[node_idx].l_count = l_cnt;
            nodes[node_idx].r_ref = r_ref;
            nodes[node_idx].r_count = r_cnt;
            (node_idx as u32, 0)
        }

        let (root_ref, root_cnt) = build_rec(0, &mut indices, &world, &tri_aabbs, &tri_cent, &mut nodes);
        if root_cnt > 0 {
            // Tiny <=2 triangle scene: wrap single root node so kernel always starts at node 0
            nodes.push(BuildNode {
                l_box: world,
                r_box: Aabb::empty(),
                l_ref: root_ref,
                l_count: root_cnt,
                r_ref: 0,
                r_count: 0,
            });
        }

        let num_nodes = nodes.len();
        let mut bvh_nodes_f32 = Vec::with_capacity(num_nodes * 16);
        for nd in &nodes {
            bvh_nodes_f32.extend_from_slice(&[
                nd.l_box.bmin[0], nd.l_box.bmin[1], nd.l_box.bmin[2],
                nd.l_box.bmax[0], nd.l_box.bmax[1], nd.l_box.bmax[2],
                nd.r_box.bmin[0], nd.r_box.bmin[1], nd.r_box.bmin[2],
                nd.r_box.bmax[0], nd.r_box.bmax[1], nd.r_box.bmax[2],
                f32::from_bits(nd.l_ref),
                f32::from_bits(nd.l_count),
                f32::from_bits(nd.r_ref),
                f32::from_bits(nd.r_count),
            ]);
        }

        let mut tri_isect_f32 = Vec::with_capacity(n * 12);
        let mut tri_shade_f32 = Vec::with_capacity(n * 12);
        let mut emissive_tmp = Vec::new();
        let mut total_power = 0.0f32;
        for t in &self.tris {
            let e1 = sub3(t.v[1], t.v[0]);
            let e2 = sub3(t.v[2], t.v[0]);
            let area = 0.5 * dot3(cross3(e1, e2), cross3(e1, e2)).sqrt().max(1e-10);
            let m = &self.materials[(t.mat_id as usize).min(self.materials.len() - 1)];
            let lum = 0.2126 * m.emission[0] + 0.7152 * m.emission[1] + 0.0722 * m.emission[2];
            if lum > 1e-5 {
                total_power += lum * area;
            }
        }
        let inv_tot = 1.0 / total_power.max(1e-8);

        for (out_ti, &orig_ti) in indices.iter().enumerate() {
            let t = &self.tris[orig_ti];
            let e1 = sub3(t.v[1], t.v[0]);
            let e2 = sub3(t.v[2], t.v[0]);
            let cr = cross3(e1, e2);
            let area = 0.5 * dot3(cr, cr).sqrt().max(1e-10);
            let m = &self.materials[(t.mat_id as usize).min(self.materials.len() - 1)];
            let lum = 0.2126 * m.emission[0] + 0.7152 * m.emission[1] + 0.0722 * m.emission[2];
            let p_sel = if lum > 1e-5 { (lum * area) * inv_tot } else { 0.0 };
            tri_isect_f32.extend_from_slice(&[
                t.v[0][0], t.v[0][1], t.v[0][2], f32::from_bits(t.mat_id),
                e1[0], e1[1], e1[2], f32::from_bits(t.inst_id),
                e2[0], e2[1], e2[2], 0.0,
            ]);
            tri_shade_f32.extend_from_slice(&[
                t.n[0][0], t.n[0][1], t.n[0][2], area,
                t.n[1][0], t.n[1][1], t.n[1][2], p_sel,
                t.n[2][0], t.n[2][1], t.n[2][2], 0.0,
            ]);
            if lum > 1e-5 {
                let pwr = lum * area;
                emissive_tmp.push((out_ti as u32, t.v[0], e1, e2, area, lum, m.emission, pwr));
            }
        }

        let num_emissives = emissive_tmp.len();
        let mut emissives_f32 = Vec::with_capacity(num_emissives.max(1) * 16);
        let mut running = 0.0f32;
        for (tri_id, v0, e1, e2, area, lum, emit, pwr) in emissive_tmp {
            running += pwr * inv_tot;
            emissives_f32.extend_from_slice(&[
                v0[0], v0[1], v0[2], area,
                e1[0], e1[1], e1[2], running.min(1.0),
                e2[0], e2[1], e2[2], lum,
                emit[0], emit[1], emit[2], f32::from_bits(tri_id),
            ]);
        }
        if num_emissives == 0 {
            emissives_f32.resize(16, 0.0);
        } else {
            let last = num_emissives * 16 - 9;
            emissives_f32[last] = 1.0; // exact CDF end = 1.0
        }

        let mut materials_f32 = Vec::with_capacity(self.materials.len() * 16);
        for m in &self.materials {
            materials_f32.extend_from_slice(&m.pack());
        }

        // Pad world bounds slightly so normalized coords stay strictly inside [0, 1]^3
        let eps = 1e-3;
        PackedBvhGpu {
            bvh_nodes_f32,
            tri_isect_f32,
            tri_shade_f32,
            materials_f32,
            emissives_f32,
            num_nodes,
            num_tris: n,
            num_mats: self.materials.len(),
            num_emissives,
            world_bmin: [world.bmin[0] - eps, world.bmin[1] - eps, world.bmin[2] - eps],
            world_bmax: [world.bmax[0] + eps, world.bmax[1] + eps, world.bmax[2] + eps],
        }
    }

    /// CPU Möller-Trumbore reference closest-hit (`t`, `mat_id`) over all triangles.
    pub fn intersect_brute(&self, o: [f32; 3], d: [f32; 3], tmax: f32) -> Option<(f32, u32)> {
        let mut best_t = tmax;
        let mut best_m = 0u32;
        let mut found = false;
        for t in &self.tris {
            if let Some(hit_t) = ray_tri_mt(o, d, t.v[0], sub3(t.v[1], t.v[0]), sub3(t.v[2], t.v[0]), best_t) {
                best_t = hit_t;
                best_m = t.mat_id;
                found = true;
            }
        }
        if found { Some((best_t, best_m)) } else { None }
    }
}

fn ray_tri_mt(o: [f32; 3], d: [f32; 3], v0: [f32; 3], e1: [f32; 3], e2: [f32; 3], tmax: f32) -> Option<f32> {
    let pvec = cross3(d, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(d, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t > 1e-4 && t < tmax { Some(t) } else { None }
}

impl PackedBvhGpu {
    /// CPU reference traversal of packed GPU BVH2 buffers (verifies exact GPU layout!).
    pub fn intersect_cpu_packed(&self, o: [f32; 3], d: [f32; 3], tmax: f32) -> Option<(f32, u32)> {
        let inv_d = [
            if d[0].abs() > 1e-9 { 1.0 / d[0] } else { 1e9 * d[0].signum().max(1.0) },
            if d[1].abs() > 1e-9 { 1.0 / d[1] } else { 1e9 * d[1].signum().max(1.0) },
            if d[2].abs() > 1e-9 { 1.0 / d[2] } else { 1e9 * d[2].signum().max(1.0) },
        ];
        let mut stack = [(0u32, 0u32); 64];
        let mut sp = 0usize;
        stack[sp] = (0, 0);
        sp += 1;

        let mut best_t = tmax;
        let mut best_m = 0u32;
        let mut found = false;

        let intersect_leaf = |start: u32, cnt: u32, best_t: &mut f32, best_m: &mut u32, found: &mut bool| {
            for k in 0..cnt {
                let ti = ((start + k) as usize) * 12;
                let v0 = [self.tri_isect_f32[ti], self.tri_isect_f32[ti + 1], self.tri_isect_f32[ti + 2]];
                let e1 = [self.tri_isect_f32[ti + 4], self.tri_isect_f32[ti + 5], self.tri_isect_f32[ti + 6]];
                let e2 = [self.tri_isect_f32[ti + 8], self.tri_isect_f32[ti + 9], self.tri_isect_f32[ti + 10]];
                if let Some(ht) = ray_tri_mt(o, d, v0, e1, e2, *best_t) {
                    *best_t = ht;
                    *best_m = self.tri_isect_f32[ti + 3].to_bits();
                    *found = true;
                }
            }
        };

        while sp > 0 {
            sp -= 1;
            let (ref_id, cnt) = stack[sp];
            if cnt > 0 {
                intersect_leaf(ref_id, cnt, &mut best_t, &mut best_m, &mut found);
                continue;
            }
            let ni = (ref_id as usize) * 16;
            let l_box = Aabb {
                bmin: [self.bvh_nodes_f32[ni], self.bvh_nodes_f32[ni + 1], self.bvh_nodes_f32[ni + 2]],
                bmax: [self.bvh_nodes_f32[ni + 3], self.bvh_nodes_f32[ni + 4], self.bvh_nodes_f32[ni + 5]],
            };
            let r_box = Aabb {
                bmin: [self.bvh_nodes_f32[ni + 6], self.bvh_nodes_f32[ni + 7], self.bvh_nodes_f32[ni + 8]],
                bmax: [self.bvh_nodes_f32[ni + 9], self.bvh_nodes_f32[ni + 10], self.bvh_nodes_f32[ni + 11]],
            };
            let lr = self.bvh_nodes_f32[ni + 12].to_bits();
            let lc = self.bvh_nodes_f32[ni + 13].to_bits();
            let rr = self.bvh_nodes_f32[ni + 14].to_bits();
            let rc = self.bvh_nodes_f32[ni + 15].to_bits();

            let tl = l_box.intersect_t(o, inv_d, best_t);
            let tr = r_box.intersect_t(o, inv_d, best_t);

            match (tl, tr) {
                (Some(dl), Some(dr)) => {
                    if dl <= dr {
                        stack[sp] = (rr, rc);
                        sp += 1;
                        stack[sp] = (lr, lc);
                        sp += 1;
                    } else {
                        stack[sp] = (lr, lc);
                        sp += 1;
                        stack[sp] = (rr, rc);
                        sp += 1;
                    }
                }
                (Some(_), None) => {
                    stack[sp] = (lr, lc);
                    sp += 1;
                }
                (None, Some(_)) => {
                    stack[sp] = (rr, rc);
                    sp += 1;
                }
                (None, None) => {}
            }
        }
        if found { Some((best_t, best_m)) } else { None }
    }
}

/// Deterministic RNG for procedural game-level mesh generation.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 18) ^ self.0) >> 27) as u32
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.u32() as f32) / (u32::MAX as f32))
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.u32() as usize) % n.max(1)
    }
}

/// Helper accumulating subdivided triangle-mesh geometry cleanly.
pub struct MeshBuilder {
    pub tris: Vec<MeshTri>,
    pub materials: Vec<TriMaterial>,
    inst_counter: u32,
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self {
            tris: Vec::new(),
            materials: Vec::new(),
            inst_counter: 1,
        }
    }

    pub fn add_mat(&mut self, m: TriMaterial) -> u32 {
        let id = self.materials.len() as u32;
        self.materials.push(m);
        id
    }

    pub fn push_quad(&mut self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], mat_id: u32, inst_id: u32) {
        self.tris.push(MeshTri { v: [p0, p1, p2], n: [n, n, n], mat_id, inst_id });
        self.tris.push(MeshTri { v: [p0, p2, p3], n: [n, n, n], mat_id, inst_id });
    }

    /// Add tessellated oriented box (24 tris for clean subdivision/BVH leaves).
    pub fn add_box(&mut self, center: [f32; 3], half: [f32; 3], yaw: f32, mat_id: u32) {
        let inst = self.inst_counter;
        self.inst_counter += 1;
        let (sy, cy) = yaw.sin_cos();
        let xform = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
            [
                center[0] + lx * cy - lz * sy,
                center[1] + ly,
                center[2] + lx * sy + lz * cy,
            ]
        };
        let nform = |nx: f32, ny: f32, nz: f32| -> [f32; 3] {
            [nx * cy - nz * sy, ny, nx * sy + nz * cy]
        };
        let (hx, hy, hz) = (half[0], half[1], half[2]);
        let faces = [
            // +Z, -Z, +X, -X, +Y, -Y (outward normals)
            ([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz], [0.0, 0.0, 1.0]),
            ([hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], [0.0, 0.0, -1.0]),
            ([hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [1.0, 0.0, 0.0]),
            ([-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], [-1.0, 0.0, 0.0]),
            ([-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz], [0.0, 1.0, 0.0]),
            ([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz], [0.0, -1.0, 0.0]),
        ];
        for (a, b, c, d, nrm) in faces {
            self.push_quad(
                xform(a[0], a[1], a[2]),
                xform(b[0], b[1], b[2]),
                xform(c[0], c[1], c[2]),
                xform(d[0], d[1], d[2]),
                nform(nrm[0], nrm[1], nrm[2]),
                mat_id,
                inst,
            );
        }
    }

    /// Add tessellated UV sphere with smooth vertex normals (`2 * segs * rings` tris).
    pub fn add_sphere(&mut self, center: [f32; 3], rad: f32, segs: usize, rings: usize, mat_id: u32) {
        let inst = self.inst_counter;
        self.inst_counter += 1;
        let pt_n = |ri: usize, si: usize| -> ([f32; 3], [f32; 3]) {
            let theta = std::f32::consts::PI * (ri as f32) / (rings as f32);
            let phi = std::f32::consts::TAU * (si as f32) / (segs as f32);
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let nrm = [st * cp, ct, st * sp];
            let p = [center[0] + rad * nrm[0], center[1] + rad * nrm[1], center[2] + rad * nrm[2]];
            (p, nrm)
        };
        for r in 0..rings {
            for s in 0..segs {
                let (p00, n00) = pt_n(r, s);
                let (p10, n10) = pt_n(r + 1, s);
                let (p11, n11) = pt_n(r + 1, s + 1);
                let (p01, n01) = pt_n(r, s + 1);
                if r > 0 {
                    self.tris.push(MeshTri { v: [p00, p10, p01], n: [n00, n10, n01], mat_id, inst_id: inst });
                }
                if r + 1 < rings {
                    self.tris.push(MeshTri { v: [p10, p11, p01], n: [n10, n11, n01], mat_id, inst_id: inst });
                }
            }
        }
    }

    /// Add tessellated vertical polygonal pillar/column (`2 * sides` tris + caps).
    pub fn add_cylinder(&mut self, base_ctr: [f32; 3], rad: f32, height: f32, sides: usize, mat_id: u32) {
        let inst = self.inst_counter;
        self.inst_counter += 1;
        for i in 0..sides {
            let a0 = std::f32::consts::TAU * (i as f32) / (sides as f32);
            let a1 = std::f32::consts::TAU * ((i + 1) as f32) / (sides as f32);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let n0 = [c0, 0.0, s0];
            let n1 = [c1, 0.0, s1];
            let b0 = [base_ctr[0] + rad * c0, base_ctr[1], base_ctr[2] + rad * s0];
            let b1 = [base_ctr[0] + rad * c1, base_ctr[1], base_ctr[2] + rad * s1];
            let t0 = [b0[0], base_ctr[1] + height, b0[2]];
            let t1 = [b1[0], base_ctr[1] + height, b1[2]];
            self.tris.push(MeshTri { v: [b0, b1, t1], n: [n0, n1, n1], mat_id, inst_id: inst });
            self.tris.push(MeshTri { v: [b0, t1, t0], n: [n0, n1, n0], mat_id, inst_id: inst });
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameSceneFamily {
    ArchVilla,
    Colonnade,
    NeonCorridor,
}

impl GameSceneFamily {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "ArchVilla" | "arch_villa" => Some(Self::ArchVilla),
            "Colonnade" | "colonnade" => Some(Self::Colonnade),
            "NeonCorridor" | "neon_corridor" => Some(Self::NeonCorridor),
            _ => None,
        }
    }
}

/// Generate procedural multi-thousand-triangle game scenes testing thin-wall zero-leak, sun+sky arcade, and 32+ emitter ReSTIR.
pub fn generate_game_scene(seed: u64, family: GameSceneFamily) -> GameMeshScene {
    let mut rng = Rng64::new(seed);
    let mut b = MeshBuilder::new();
    let mut env = EnvSkyFog::default();
    let (cam_pos, cam_look, fov_deg);

    match family {
        GameSceneFamily::ArchVilla => {
            // Multi-room 10m x 4m x 12m interior separated by a THIN 6cm partition wall + doorway portal!
            let wall_w = b.add_mat(TriMaterial::diffuse([0.78, 0.75, 0.71]));
            let floor_m = b.add_mat(TriMaterial::glossy([0.52, 0.44, 0.36], [0.45, 0.44, 0.42], 0.32, 0.20));
            let acc_cols = [[0.82, 0.24, 0.18], [0.18, 0.48, 0.80], [0.22, 0.68, 0.45], [0.76, 0.56, 0.20]];
            let col_a = acc_cols[rng.usize(acc_cols.len())];
            let col_b = acc_cols[rng.usize(acc_cols.len())];
            let wall_l = b.add_mat(TriMaterial::diffuse(col_a));
            let wall_r = b.add_mat(TriMaterial::diffuse(col_b));
            let brass = b.add_mat(TriMaterial::glossy([0.75, 0.58, 0.28], [0.95, 0.86, 0.62], 0.14, 0.72));
            let jade = b.add_mat(TriMaterial::glossy([0.20, 0.68, 0.60], [0.92, 0.94, 0.94], 0.16, 0.55));
            let pwr_warm = rng.f32(14.0, 22.0);
            let light_warm = b.add_mat(TriMaterial::emissive([pwr_warm * 1.1, pwr_warm * 0.85, pwr_warm * 0.52]));
            let pwr_cool = rng.f32(6.0, 12.0);
            let light_cool = b.add_mat(TriMaterial::emissive([pwr_cool * 0.45, pwr_cool * 0.72, pwr_cool * 1.25]));

            // Outer shell [-5..5, 0..4.2, -5..7]
            b.add_box([0.0, -0.15, 1.0], [5.2, 0.15, 6.2], 0.0, floor_m);
            b.add_box([0.0, 4.35, 1.0], [5.2, 0.15, 6.2], 0.0, wall_w);
            b.add_box([-5.15, 2.1, 1.0], [0.15, 2.25, 6.2], 0.0, wall_l);
            b.add_box([5.15, 2.1, 1.0], [0.15, 2.25, 6.2], 0.0, wall_r);
            b.add_box([0.0, 2.1, 7.15], [5.2, 2.25, 0.15], 0.0, wall_w);
            b.add_box([0.0, 2.1, -5.15], [5.2, 2.25, 0.15], 0.0, wall_w);

            // THIN 6cm interior dividing wall at x = -0.25 separating bright West alcove from darker East gallery,
            // with open doorway on z in [0.4..2.4], y in [0..2.7]
            let door_z = rng.f32(0.5, 2.0);
            b.add_box([-0.25, 2.1, -2.5 + 0.5 * (door_z - 0.9)], [0.03, 2.1, 2.2], 0.0, wall_w);
            b.add_box([-0.25, 2.1, door_z + 3.6], [0.03, 2.1, 2.6], 0.0, wall_w);
            b.add_box([-0.25, 3.45, door_z + 0.1], [0.03, 0.75, 1.1], 0.0, wall_w);

            // Decorative architectural pillars + detailed spheres + rotated furniture plinths (~2,500+ tris)
            for iz in 0..3 {
                let zp = -2.2 + (iz as f32) * 3.0;
                b.add_cylinder([-3.6, 0.0, zp], 0.22, 4.2, 16, wall_w);
                b.add_cylinder([3.6, 0.0, zp], 0.22, 4.2, 16, wall_w);
            }
            for _ in 0..4 {
                let px = rng.f32(-3.8, -1.0);
                let pz = rng.f32(-1.5, 5.5);
                let hy = rng.f32(0.45, 0.95);
                b.add_box([px, hy, pz], [rng.f32(0.35, 0.65), hy, rng.f32(0.35, 0.65)], rng.f32(-0.6, 0.6), wall_w);
                b.add_sphere([px, hy * 2.0 + 0.36, pz], 0.35, 20, 12, jade);
            }
            for _ in 0..3 {
                let px = rng.f32(0.6, 3.8);
                let pz = rng.f32(0.0, 5.6);
                let hy = rng.f32(0.35, 0.85);
                b.add_box([px, hy, pz], [0.48, hy, 0.48], rng.f32(-0.5, 0.5), brass);
                b.add_sphere([px, hy * 2.0 + 0.42, pz], 0.40, 22, 14, brass);
            }

            // Multiple ceiling & wall sconce lights
            b.add_box([-2.4, 4.18, 2.2], [1.1, 0.04, 1.1], 0.0, light_warm);
            b.add_box([-2.4, 4.18, -1.8], [0.8, 0.04, 0.8], 0.0, light_warm);
            b.add_box([2.8, 3.1, 5.8], [0.7, 0.25, 0.06], 0.0, light_cool);

            cam_pos = [rng.f32(-0.3, 0.4), 1.65, -4.1];
            cam_look = [0.0, 1.45, 2.2];
            fov_deg = 66.0;
        }
        GameSceneFamily::Colonnade => {
            // Sponza-inspired sunlit open courtyard colonnade (16m x 8m x 18m, crisp sun + sky + columns + upper balcony)
            let stone = b.add_mat(TriMaterial::diffuse([0.76, 0.72, 0.64]));
            let trav = b.add_mat(TriMaterial::glossy([0.74, 0.68, 0.58], [0.85, 0.82, 0.78], 0.35, 0.22));
            let terracotta = b.add_mat(TriMaterial::diffuse([0.78, 0.26, 0.16]));
            let banner_col = if rng.u32() % 2 == 0 { [0.16, 0.38, 0.78] } else { [0.78, 0.22, 0.38] };
            let banner = b.add_mat(TriMaterial::diffuse(banner_col));
            let bronze = b.add_mat(TriMaterial::glossy([0.62, 0.48, 0.26], [0.92, 0.84, 0.58], 0.14, 0.75));
            let lantern_p = rng.f32(10.0, 18.0);
            let lantern = b.add_mat(TriMaterial::emissive([lantern_p, lantern_p * 0.78, lantern_p * 0.42]));

            // Courtyard floor + outer perimeter walls (top is OPEN to sun & sky!)
            b.add_box([0.0, -0.2, 0.0], [8.0, 0.2, 9.0], 0.0, trav);
            b.add_box([-7.8, 3.6, 0.0], [0.25, 3.8, 9.0], 0.0, terracotta);
            b.add_box([7.8, 3.6, 0.0], [0.25, 3.8, 9.0], 0.0, banner);
            b.add_box([0.0, 3.6, 8.8], [8.0, 3.8, 0.25], 0.0, stone);
            b.add_box([0.0, 3.6, -8.8], [8.0, 3.8, 0.25], 0.0, stone);

            // Side arcade roofs (casting rich shadow corridors into left & right aisles)
            b.add_box([-5.6, 3.8, 0.0], [2.1, 0.18, 8.6], 0.0, stone);
            b.add_box([5.6, 3.8, 0.0], [2.1, 0.18, 8.6], 0.0, stone);
            b.add_box([-5.6, 7.1, 0.0], [2.1, 0.22, 8.6], 0.0, stone);
            b.add_box([5.6, 7.1, 0.0], [2.1, 0.22, 8.6], 0.0, stone);

            // 12 detailed arcade columns along both colonnades + hanging banners + central fountain monument
            for side in [-3.7f32, 3.7f32] {
                for iz in 0..5 {
                    let zp = -6.0 + (iz as f32) * 3.0;
                    b.add_box([side, 0.22, zp], [0.46, 0.22, 0.46], 0.0, stone);
                    b.add_cylinder([side, 0.44, zp], 0.30, 3.2, 18, stone);
                    b.add_cylinder([side, 3.98, zp], 0.26, 2.9, 16, stone);
                    b.add_sphere([side + side.signum() * 1.4, 3.55, zp], 0.18, 12, 8, lantern);
                }
            }
            // Central courtyard bronze sculpture & stepped pedestal
            b.add_box([0.0, 0.35, 1.5], [1.4, 0.35, 1.4], 0.35, stone);
            b.add_cylinder([0.0, 0.70, 1.5], 0.45, 1.1, 20, bronze);
            b.add_sphere([0.0, 2.35, 1.5], 0.62, 24, 16, bronze);
            for k in 0..3 {
                let ang = (k as f32) * 2.094 + rng.f32(-0.3, 0.3);
                b.add_sphere([2.1 * ang.cos(), 0.48, 1.5 + 2.1 * ang.sin()], 0.48, 18, 12, if k % 2 == 0 { terracotta } else { banner });
            }

            let sx = rng.f32(-0.45, 0.45);
            let sz = rng.f32(0.15, 0.55);
            env.sun_dir = norm3([sx, rng.f32(0.65, 0.95), sz]);
            env.sun_rad = [6.5, 5.4, 3.9];
            env.sun_cos_half = 0.992;
            env.sky_horizon = [0.55, 0.70, 0.92];
            env.sky_zenith = [0.22, 0.44, 0.85];

            cam_pos = [rng.f32(-0.6, 0.6), 2.15, -7.2];
            cam_look = [0.0, 1.85, 2.5];
            fov_deg = 64.0;
        }
        GameSceneFamily::NeonCorridor => {
            // Long industrial/sci-fi corridor with 28 small colored emissive fixtures + reflective panels + light fog!
            let dark_metal = b.add_mat(TriMaterial::glossy([0.24, 0.26, 0.30], [0.85, 0.88, 0.92], 0.24, 0.48));
            let floor_tile = b.add_mat(TriMaterial::glossy([0.34, 0.36, 0.40], [0.90, 0.90, 0.92], 0.16, 0.55));
            let crate_m = b.add_mat(TriMaterial::diffuse([0.62, 0.54, 0.44]));
            let chrome = b.add_mat(TriMaterial::glossy([0.45, 0.68, 0.72], [0.95, 0.95, 0.96], 0.10, 0.78));

            let palette = [
                [16.0, 4.5, 1.5],
                [1.8, 13.0, 18.0],
                [14.0, 2.5, 12.0],
                [12.0, 11.5, 9.0],
            ];
            let mut emats = Vec::new();
            for p in palette {
                let s = rng.f32(0.85, 1.35);
                emats.push(b.add_mat(TriMaterial::emissive([p[0] * s, p[1] * s, p[2] * s])));
            }

            // Corridor tunnel 4.8m wide x 3.8m tall x 18m deep (z in [-2..16])
            b.add_box([0.0, -0.15, 7.0], [2.6, 0.15, 9.4], 0.0, floor_tile);
            b.add_box([0.0, 3.95, 7.0], [2.6, 0.15, 9.4], 0.0, dark_metal);
            b.add_box([-2.55, 1.9, 7.0], [0.15, 2.1, 9.4], 0.0, dark_metal);
            b.add_box([2.55, 1.9, 7.0], [0.15, 2.1, 9.4], 0.0, dark_metal);
            b.add_box([0.0, 1.9, 16.35], [2.6, 2.1, 0.15], 0.0, dark_metal);
            b.add_box([0.0, 1.9, -2.35], [2.6, 2.1, 0.15], 0.0, dark_metal);

            // 8 structural ribs + 24 strip emitters (left, right, ceiling per bay -> 24 * 12 = 288 emissive tris!)
            for bay in 0..8 {
                let zp = 0.2 + (bay as f32) * 2.0;
                b.add_box([-2.22, 1.9, zp], [0.18, 1.9, 0.18], 0.0, dark_metal);
                b.add_box([2.22, 1.9, zp], [0.18, 1.9, 0.18], 0.0, dark_metal);
                b.add_box([0.0, 3.68, zp], [2.2, 0.12, 0.18], 0.0, dark_metal);
                let em_a = emats[(bay + rng.usize(2)) % emats.len()];
                let em_b = emats[(bay + 1) % emats.len()];
                let em_c = emats[(bay + 2) % emats.len()];
                b.add_box([-2.36, rng.f32(1.1, 2.4), zp + 1.0], [0.04, 0.08, 0.55], 0.0, em_a);
                b.add_box([2.36, rng.f32(1.1, 2.4), zp + 1.0], [0.04, 0.08, 0.55], 0.0, em_b);
                b.add_box([rng.f32(-0.8, 0.8), 3.76, zp + 1.0], [0.45, 0.04, 0.25], 0.0, em_c);
            }
            for k in 0..5 {
                let side = if k % 2 == 0 { -1.15 } else { 1.15 };
                let zp = 2.0 + (k as f32) * 2.8 + rng.f32(-0.4, 0.4);
                b.add_box([side, 0.48, zp], [0.48, 0.48, 0.48], rng.f32(-0.6, 0.6), crate_m);
                b.add_sphere([side * 0.72, 1.38, zp + 0.5], 0.36, 20, 12, chrome);
            }

            env.fog_sigma_s = [0.055, 0.062, 0.070];
            env.fog_sigma_t = 0.072;
            env.fog_g = 0.52;
            cam_pos = [rng.f32(-0.25, 0.25), 1.42, -1.5];
            cam_look = [0.0, 1.35, 11.0];
            fov_deg = 66.0;
        }
    }

    GameMeshScene {
        tris: b.tris,
        materials: b.materials,
        env,
        default_cam_pos: cam_pos,
        default_cam_look: cam_look,
        default_fov_deg: fov_deg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_obj_loader_and_sah_bvh_exact_vs_bruteforce() {
        let obj = "\
            v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\n\
            v 0 1.5 0\nv -0.6 0.2 0.2\nv 0.6 0.2 0.2\nv 0 0.2 -0.6\n\
            f 1 2 3 4\n\
            f 5 6 7\n\
            f 5 7 8\n\
            f 5 8 6\n";
        let sc = GameMeshScene::from_obj_str(obj, None);
        assert_eq!(sc.tris.len(), 5);
        let bvh = sc.build_bvh();

        let mut rng = Rng64::new(12345);
        for _ in 0..400 {
            let o = [rng.f32(-2.0, 2.0), rng.f32(-1.0, 2.5), rng.f32(-2.0, 2.0)];
            let d = norm3([rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0), rng.f32(-1.0, 1.0)]);
            let h_bf = sc.intersect_brute(o, d, 1e12);
            let h_bv = bvh.intersect_cpu_packed(o, d, 1e12);
            match (h_bf, h_bv) {
                (Some((t0, m0)), Some((t1, m1))) => {
                    assert!((t0 - t1).abs() < 1e-4, "t mismatch {t0} vs {t1}");
                    assert_eq!(m0, m1);
                }
                (None, None) => {}
                other => panic!("Hit mismatch: {other:?}"),
            }
        }
    }

    #[test]
    fn test_all_game_scene_families_bvh_exact_and_rich_mesh() {
        for (fam, min_tris) in [
            (GameSceneFamily::ArchVilla, 1500),
            (GameSceneFamily::Colonnade, 2500),
            (GameSceneFamily::NeonCorridor, 1000),
        ] {
            let sc = generate_game_scene(9500, fam);
            assert!(sc.tris.len() >= min_tris, "{fam:?} has too few tris: {}", sc.tris.len());
            let bvh = sc.build_bvh();
            let mut rng = Rng64::new(777);
            for _ in 0..300 {
                let o = sc.default_cam_pos;
                let d = norm3([rng.f32(-1.0, 1.0), rng.f32(-0.6, 0.8), rng.f32(0.1, 1.0)]);
                let h_bf = sc.intersect_brute(o, d, 1e12);
                let h_bv = bvh.intersect_cpu_packed(o, d, 1e12);
                match (h_bf, h_bv) {
                    (Some((t0, m0)), Some((t1, m1))) => {
                        assert!((t0 - t1).abs() < 5e-4, "{fam:?} t mismatch {t0} vs {t1}");
                        assert_eq!(m0, m1);
                    }
                    (None, None) => {}
                    other => panic!("{fam:?} hit mismatch: {other:?}"),
                }
            }
        }
    }
}
