//! Loaders for standard third-party computer graphics benchmark scenes:
//! - Crytek Sponza (`sponza.obj`, 262,267 faces, 25 architectural materials)
//! - Stanford Bunny (`stanford-bunny.obj`, 69,451 faces) + Utah Teapot (`teapot.obj`, 6,320 faces)

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::bvh_mesh::EnvSkyFog;
use crate::pbr_tex::{
    PbrTextureAtlas, TEX_BRUSHED_BRASS, TEX_CARVED_LIMESTONE, TEX_COURTYARD_SLATE, TEX_OAK_PLANKS,
    TEX_TERRACOTTA_BRICK, TEX_TRAVERTINE_MARBLE, TEX_WET_OBSIDIAN_TILE,
};
use crate::tlas_bvh::{
    affine_identity, affine_trs, push_box_uv, v3_add, v3_cross, v3_norm, v3_sub, AaaMaterial,
    AaaSceneFamily, AaaTri, BlasMesh, TlasInstance, TlasScene, NO_MAT_OVERRIDE,
};

/// Locate `assets/benchmarks` robustly from env var, current dir, or workspace ancestors.
pub fn find_benchmarks_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("NLO_BENCHMARKS_DIR") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        while let Some(dir) = cur {
            let cand = dir.join("assets").join("benchmarks");
            if cand.exists() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }
    let mut cur: Option<&Path> = Some(Path::new(env!("CARGO_MANIFEST_DIR")));
    while let Some(dir) = cur {
        let cand = dir.join("assets").join("benchmarks");
        if cand.exists() {
            return Some(cand);
        }
        cur = dir.parent();
    }
    None
}

fn box_uv_scale(p: [f32; 3], n: [f32; 3], s: f32) -> [f32; 2] {
    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    if ay >= ax && ay >= az {
        [p[0] * s, p[2] * s]
    } else if ax >= az {
        [p[2] * s, p[1] * s]
    } else {
        [p[0] * s, p[1] * s]
    }
}

/// Fast streaming `.obj` parser with automatic area-weighted smooth vertex normal reconstruction
/// whenever `vn` is absent, optional scale/normalization, and custom material-name resolver.
pub fn load_obj_tris<F>(
    path: &Path,
    scale: f32,
    normalize_to_unit_y_on_ground: bool,
    mut resolve_mat: F,
) -> Result<Vec<AaaTri>, String>
where
    F: FnMut(&str) -> u32,
{
    let file = File::open(path).map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(1 << 20, file);

    let mut verts: Vec<[f32; 3]> = Vec::with_capacity(65_536);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(65_536);
    let mut norms: Vec<[f32; 3]> = Vec::with_capacity(65_536);
    let mut raw_faces: Vec<([usize; 3], [Option<usize>; 3], [Option<usize>; 3], u32)> =
        Vec::with_capacity(131_072);
    let mut cur_mat: u32 = 0;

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

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("Read error {}: {e}", path.display()))?;
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut parts = s.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                let y: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                let z: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                verts.push([x * scale, y * scale, z * scale]);
            }
            Some("vt") => {
                let u: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                let v: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                uvs.push([u, v]);
            }
            Some("vn") => {
                let x: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                let y: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(1.0);
                let z: f32 = parts.next().and_then(|t| t.parse().ok()).unwrap_or(0.0);
                norms.push(v3_norm([x, y, z]));
            }
            Some("usemtl") => {
                if let Some(nm) = parts.next() {
                    cur_mat = resolve_mat(nm);
                }
            }
            Some("f") => {
                let mut poly: [(usize, Option<usize>, Option<usize>); 16] = [(0, None, None); 16];
                let mut n_poly = 0usize;
                for tok in parts {
                    if n_poly >= 16 {
                        break;
                    }
                    let mut segs = tok.split('/');
                    let vi = segs.next().and_then(|t| parse_idx(t, verts.len()));
                    let ti = segs
                        .next()
                        .and_then(|t| if t.is_empty() { None } else { parse_idx(t, uvs.len()) });
                    let ni = segs
                        .next()
                        .and_then(|t| if t.is_empty() { None } else { parse_idx(t, norms.len()) });
                    if let Some(v) = vi {
                        poly[n_poly] = (v, ti, ni);
                        n_poly += 1;
                    }
                }
                if n_poly >= 3 {
                    for k in 1..(n_poly - 1) {
                        let (i0, t0, n0) = poly[0];
                        let (i1, t1, n1) = poly[k];
                        let (i2, t2, n2) = poly[k + 1];
                        raw_faces.push(([i0, i1, i2], [t0, t1, t2], [n0, n1, n2], cur_mat));
                    }
                }
            }
            _ => {}
        }
    }

    if normalize_to_unit_y_on_ground && !verts.is_empty() {
        let mut bmin = [1e30f32; 3];
        let mut bmax = [-1e30f32; 3];
        for p in &verts {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
        }
        let cx = 0.5 * (bmin[0] + bmax[0]);
        let cz = 0.5 * (bmin[2] + bmax[2]);
        let h = (bmax[1] - bmin[1]).max(1e-5);
        let inv_h = 1.0 / h;
        for p in &mut verts {
            p[0] = (p[0] - cx) * inv_h;
            p[1] = (p[1] - bmin[1]) * inv_h;
            p[2] = (p[2] - cz) * inv_h;
        }
    }

    // Reconstruct smooth area-weighted vertex normals if any faces lack explicit `vn`
    let need_smooth = raw_faces.iter().any(|(_, _, ns, _)| ns[0].is_none());
    let mut smooth_vn = if need_smooth {
        vec![[0.0f32; 3]; verts.len()]
    } else {
        Vec::new()
    };
    if need_smooth {
        for &(vi, _, _, _) in &raw_faces {
            let p0 = verts[vi[0]];
            let p1 = verts[vi[1]];
            let p2 = verts[vi[2]];
            let fn_area = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
            for &idx in &vi {
                smooth_vn[idx] = v3_add(smooth_vn[idx], fn_area);
            }
        }
        for n in &mut smooth_vn {
            *n = v3_norm(*n);
        }
    }

    let mut tris = Vec::with_capacity(raw_faces.len());
    for (vi, ti, ni, mid) in raw_faces {
        let p0 = verts[vi[0]];
        let p1 = verts[vi[1]];
        let p2 = verts[vi[2]];
        let fn_raw = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        if fn_raw[0] * fn_raw[0] + fn_raw[1] * fn_raw[1] + fn_raw[2] * fn_raw[2] < 1e-18 {
            continue;
        }
        let nf = v3_norm(fn_raw);
        let n0 = ni[0].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[0]]);
        let n1 = ni[1].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[1]]);
        let n2 = ni[2].map(|i| norms[i]).unwrap_or_else(|| smooth_vn[vi[2]]);
        let uv0 = ti[0].map(|i| uvs[i]).unwrap_or_else(|| box_uv_scale(p0, nf, 0.45));
        let uv1 = ti[1].map(|i| uvs[i]).unwrap_or_else(|| box_uv_scale(p1, nf, 0.45));
        let uv2 = ti[2].map(|i| uvs[i]).unwrap_or_else(|| box_uv_scale(p2, nf, 0.45));
        tris.push(AaaTri::from_verts_uv(p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, mid));
    }
    Ok(tris)
}

/// Official Crytek Sponza Palace (`262,267` faces, 25 architectural materials -> PBR atlas + Venetian velvet banners + sun & atrium braziers).
pub fn build_crytek_sponza(seed: u64) -> Result<TlasScene, String> {
    let dir = find_benchmarks_dir().ok_or_else(|| "assets/benchmarks directory not found".to_string())?;
    let obj_path = dir.join("sponza.obj");
    if !obj_path.exists() {
        return Err(format!("Missing {}; run scripts/download_benchmarks.py", obj_path.display()));
    }

    let atlas = PbrTextureAtlas::default_atlas();
    let materials = vec![
        AaaMaterial::textured(TEX_TRAVERTINE_MARBLE, [0.64, 0.60, 0.54], 1.6, 0.85, 0.90, 0.16),    // 0 columns/arches
        AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.62, 0.54, 0.48], 2.2, 1.0, 1.15, 0.05),      // 1 bricks
        AaaMaterial::textured(TEX_COURTYARD_SLATE, [0.58, 0.56, 0.53], 2.6, 0.68, 0.95, 0.36),      // 2 polished courtyard floor
        AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.64, 0.60, 0.54], 1.8, 0.95, 1.05, 0.08),     // 3 carved arches/ceiling/details
        AaaMaterial::diffuse([0.54, 0.07, 0.07]),                                                   // 4 Venetian crimson banner
        AaaMaterial::diffuse([0.08, 0.16, 0.48]),                                                   // 5 royal cobalt banner
        AaaMaterial::diffuse([0.09, 0.34, 0.13]),                                                   // 6 Venetian emerald banner
        AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.92, 0.78, 0.50], 1.5, 0.74, 0.92, 0.74), // 7 brass vases/flagpoles/chains/lion
        AaaMaterial::textured(TEX_OAK_PLANKS, [0.60, 0.52, 0.44], 1.8, 0.88, 0.95, 0.12),           // 8 oak roof rafters
        AaaMaterial::diffuse([0.12, 0.30, 0.09]),                                                   // 9 foliage leaves
        AaaMaterial::emissive([28.0, 12.5, 4.0]),                                                    // 10 warm carved wall lanterns
        AaaMaterial::glossy_metal([0.92, 0.94, 0.98], 0.04, 0.94),                                  // 11 central mirror sphere prop
    ];

    let map_sponza_mat = |nm: &str| -> u32 {
        match nm {
            "bricks" => 1,
            "floor" => 2,
            "arch" | "ceiling" | "details" | "Material__298" | "Material__47" => 3,
            "column_a" | "column_b" | "column_c" => 0,
            "fabric_a" | "fabric_d" => 4,
            "fabric_c" | "fabric_f" => 5,
            "fabric_e" | "fabric_g" => 6,
            "flagpole" | "vase" | "vase_hanging" | "vase_round" | "chain" | "Material__25" => 7,
            "roof" => 8,
            "leaf" | "Material__57" => 9,
            _ => 3,
        }
    };

    // Scale centimeters -> physical meters (`0.01`)
    let sponza_tris = load_obj_tris(&obj_path, 0.01, false, map_sponza_mat)?;
    let blas_sponza = BlasMesh::build("crytek_sponza", sponza_tris);

    let mut brazier_tris = Vec::new();
    push_box_uv(&mut brazier_tris, [-0.14, -0.09, -0.14], [0.14, 0.09, 0.14], 10, 1.0);
    let blas_brazier = BlasMesh::build("sponza_brazier", brazier_tris);

    // Seed-varied crisp golden-hour afternoon sunlight carving diagonal arch shadows across Sponza courtyard!
    let mut st = seed.wrapping_add(0x5A0A_5A0A);
    let mut next_r = |lo: f32, hi: f32| -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lo + (hi - lo) * (((st >> 32) as u32 & 0x00FF_FFFF) as f32 / 16_777_216.0)
    };
    let sun_az = 0.36 + next_r(-0.18, 0.18);
    let sun_el = 1.06 + next_r(-0.08, 0.08); // Crisp late-morning angle pouring sunlight onto Sponza courtyard & colonnade!
    let env = EnvSkyFog {
        sun_dir: v3_norm([sun_az.sin() * sun_el.cos(), sun_el.sin(), sun_az.cos() * sun_el.cos()]),
        sun_rad: [1850.0, 1380.0, 840.0],
        sun_cos_half: 0.9985,
        sky_horizon: [0.42, 0.54, 0.74],
        sky_zenith: [0.10, 0.25, 0.62],
        fog_sigma_s: [0.0040, 0.0036, 0.0032],
        fog_sigma_t: 0.0046,
        fog_g: 0.65,
    };

    let instances = vec![
        TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, 0),
        // 4 compact upper wall sconces tucked under gallery arches so sunlight shadows dominate the courtyard
        TlasInstance::new(1, affine_trs([-6.2, 3.15, -2.55], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 1),
        TlasInstance::new(1, affine_trs([-6.2, 3.15,  2.15], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 2),
        TlasInstance::new(1, affine_trs([ 5.2, 3.15, -2.55], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 3),
        TlasInstance::new(1, affine_trs([ 5.2, 3.15,  2.15], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 4),
    ];

    Ok(TlasScene {
        family: AaaSceneFamily::CrytekSponza,
        blases: vec![blas_sponza, blas_brazier],
        instances,
        materials,
        atlas,
        env,
        // Classic iconic Sponza atrium viewpoint down the X-axis cloister!
        default_cam_pos: [-11.5, 2.15, -0.35],
        default_cam_look: [6.0, 2.65, -0.25],
        default_fov_deg: 56.0,
        skinned_blas_id: None,
        hero_instance_id: None,
        dynamic_light_instances: Vec::new(),
        dynamic_prop_instances: Vec::new(),
    })
}

/// Official Stanford Bunny (`69,451` faces) + Utah Teapot (`6,320` faces) in a Photorealistic PBR Cornell Studio!
pub fn build_bunny_teapot_gallery(seed: u64) -> Result<TlasScene, String> {
    let dir = find_benchmarks_dir().ok_or_else(|| "assets/benchmarks directory not found".to_string())?;
    let bunny_path = dir.join("stanford-bunny.obj");
    let teapot_path = dir.join("teapot.obj");
    if !bunny_path.exists() || !teapot_path.exists() {
        return Err("Missing stanford-bunny.obj or teapot.obj; run scripts/download_benchmarks.py".to_string());
    }

    let atlas = PbrTextureAtlas::default_atlas();
    let materials = vec![
        AaaMaterial::textured(TEX_TRAVERTINE_MARBLE, [0.58, 0.56, 0.53], 1.2, 0.85, 0.85, 0.22),    // 0 studio floor/ceiling
        AaaMaterial::textured(TEX_WET_OBSIDIAN_TILE, [0.85, 0.85, 0.88], 1.2, 0.65, 0.55, 0.72),    // 1 wet mirror floor inlay
        AaaMaterial::diffuse([0.52, 0.09, 0.08]),                                                   // 2 left Cornell crimson wall
        AaaMaterial::diffuse([0.10, 0.26, 0.50]),                                                   // 3 right Cornell cobalt wall
        AaaMaterial::textured(TEX_TERRACOTTA_BRICK, [0.58, 0.52, 0.48], 1.1, 1.0, 1.15, 0.05),      // 4 back terracotta brick wall
        AaaMaterial::textured(TEX_OAK_PLANKS, [0.56, 0.52, 0.47], 1.3, 0.86, 0.9, 0.16),            // 5 museum oak plinths
        AaaMaterial::metallic_textured(TEX_BRUSHED_BRASS, [0.95, 0.80, 0.48], 2.0, 0.68, 0.95, 0.62),// 6 brushed gold Stanford Bunny
        AaaMaterial::glossy_metal([0.94, 0.96, 1.0], 0.032, 0.96),                                  // 7 mirror-chrome Utah Teapot
        AaaMaterial::textured(TEX_CARVED_LIMESTONE, [0.64, 0.59, 0.53], 1.5, 0.92, 0.85, 0.08),     // 8 sculpted limestone Bunny
        AaaMaterial::emissive([68.0, 50.0, 36.0]),                                                  // 9 crisp directional studio key light
        AaaMaterial::emissive([6.0, 12.0, 22.0]),                                                   // 10 restrained cool rim accent strip
    ];

    let mut room_tris = Vec::new();
    push_box_uv(&mut room_tris, [-3.6, -0.2, -3.6], [3.6, 0.0, 3.6], 0, 0.5);
    push_box_uv(&mut room_tris, [-2.2, 0.004, -2.2], [2.2, 0.025, 1.8], 1, 0.75);
    push_box_uv(&mut room_tris, [-3.6, 0.0, -3.6], [3.6, 3.8, -3.4], 4, 0.6);
    push_box_uv(&mut room_tris, [-3.6, 0.0, -3.6], [-3.4, 3.8, 3.6], 2, 0.5);
    push_box_uv(&mut room_tris, [3.4, 0.0, -3.6], [3.6, 3.8, 3.6], 3, 0.5);
    push_box_uv(&mut room_tris, [-3.6, 3.6, -3.6], [3.6, 3.9, 3.6], 0, 0.4);
    // Low oak display plinths
    push_box_uv(&mut room_tris, [-1.85, 0.0, -1.45], [-0.45, 0.42, -0.05], 5, 0.9);
    push_box_uv(&mut room_tris, [0.35, 0.0, -1.65], [1.85, 0.36, -0.15], 5, 0.9);
    // Cool vertical rim light strip on right back corner
    push_box_uv(&mut room_tris, [3.26, 0.4, -3.38], [3.38, 3.1, -3.26], 10, 1.0);
    let blas_room = BlasMesh::build("bunny_studio_room", room_tris);

    let bunny_tris = load_obj_tris(&bunny_path, 1.0, true, |_| 6)?;
    let blas_bunny = BlasMesh::build("stanford_bunny", bunny_tris);

    let teapot_tris = load_obj_tris(&teapot_path, 1.0, true, |_| 7)?;
    let blas_teapot = BlasMesh::build("utah_teapot", teapot_tris);

    let mut lamp_tris = Vec::new();
    push_box_uv(&mut lamp_tris, [-0.34, -0.04, -0.26], [0.34, 0.04, 0.26], 9, 1.0);
    let blas_lamp = BlasMesh::build("studio_softbox", lamp_tris);

    let mut st = seed.wrapping_add(0xB0AA_7EA0);
    let mut next_r = |lo: f32, hi: f32| -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lo + (hi - lo) * (((st >> 32) as u32 & 0x00FF_FFFF) as f32 / 16_777_216.0)
    };
    let bunny_yaw = 0.42 + next_r(-0.35, 0.35);
    let teapot_yaw = -0.55 + next_r(-0.35, 0.35);
    let lx = -1.95 + next_r(-0.35, 0.45);
    let lz = 0.65 + next_r(-0.45, 0.45);

    let instances = vec![
        TlasInstance::new(0, affine_identity(), NO_MAT_OVERRIDE, 0),
        // Brushed Gold Stanford Bunny (69,451 tris) on left oak plinth
        TlasInstance::new(1, affine_trs([-1.15, 0.42, -0.75], bunny_yaw, 0.0, 0.0, [1.38; 3]), 6, 1),
        // Mirror-Chrome Utah Teapot (6,320 tris) on right oak plinth
        TlasInstance::new(2, affine_trs([1.10, 0.36, -0.90], teapot_yaw, 0.0, 0.0, [1.05; 3]), 7, 2),
        // Second Carved Limestone Stanford Bunny instanced directly on wet obsidian floor!
        TlasInstance::new(1, affine_trs([-0.05, 0.025, 0.45], -0.65, 0.0, 0.0, [0.92; 3]), 8, 3),
        // Off-axis directional studio key panel casting strong sculpted key shadows & soft penumbras!
        TlasInstance::new(3, affine_trs([lx, 2.85, lz], 0.0, 0.0, 0.0, [1.0; 3]), NO_MAT_OVERRIDE, 4),
    ];

    let env = EnvSkyFog {
        sun_dir: v3_norm([0.0, 1.0, 0.0]),
        sun_rad: [0.0; 3],
        sun_cos_half: 0.996,
        sky_horizon: [0.02; 3],
        sky_zenith: [0.01; 3],
        fog_sigma_s: [0.003, 0.003, 0.0035],
        fog_sigma_t: 0.004,
        fog_g: 0.35,
    };

    Ok(TlasScene {
        family: AaaSceneFamily::BunnyTeapotGallery,
        blases: vec![blas_room, blas_bunny, blas_teapot, blas_lamp],
        instances,
        materials,
        atlas,
        env,
        default_cam_pos: [0.0, 1.48, 3.25],
        default_cam_look: [0.0, 0.92, -0.75],
        default_fov_deg: 52.0,
        skinned_blas_id: None,
        hero_instance_id: None,
        dynamic_light_instances: vec![4],
        dynamic_prop_instances: vec![1, 2],
    })
}
