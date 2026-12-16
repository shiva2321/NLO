//! Procedural and loadable GPU PBR Texture Atlas (`256x256` RGBA8 tiles).
//!
//! Each material slot `tex_id` owns two contiguous `TEX_SIZE * TEX_SIZE` `u32` maps:
//! - `albedo_rough_rgba8`: Linear RGB albedo in bytes 0..3, roughness in byte 3 (`0..255 -> 0.02..1.0`).
//! - `normal_metal_rgba8`: Tangent-space normal `(nx, ny, nz)` in bytes 0..3 (`nx,ny in [-1,1]`, `nz in [0,1]`),
//!   metallic in byte 3 (`0..255 -> 0.0..1.0`).

pub const TEX_SIZE: usize = 256;
pub const TEX_PIXELS: usize = TEX_SIZE * TEX_SIZE;

pub const TEX_TRAVERTINE_MARBLE: u32 = 0;
pub const TEX_TERRACOTTA_BRICK: u32 = 1;
pub const TEX_COURTYARD_SLATE: u32 = 2;
pub const TEX_BRUSHED_BRASS: u32 = 3;
pub const TEX_CARBON_HEX: u32 = 4;
pub const TEX_OAK_PLANKS: u32 = 5;
pub const TEX_CARVED_LIMESTONE: u32 = 6;
pub const TEX_WET_OBSIDIAN_TILE: u32 = 7;

#[derive(Clone, Debug)]
pub struct PbrTextureAtlas {
    pub tex_size: usize,
    pub num_textures: usize,
    /// `num_textures * tex_size * tex_size` packed RGBA8 (`R | G<<8 | B<<16 | A<<24`).
    pub albedo_rough_rgba8: Vec<u32>,
    /// `num_textures * tex_size * tex_size` packed RGBA8 (`NX | NY<<8 | NZ<<16 | METAL<<24`).
    pub normal_metal_rgba8: Vec<u32>,
}

#[inline]
fn pack_rgba8(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let rb = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let gb = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let bb = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let ab = (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    rb | (gb << 8) | (bb << 16) | (ab << 24)
}

#[inline]
fn unpack_rgba8(p: u32) -> [f32; 4] {
    [
        (p & 0xFF) as f32 / 255.0,
        ((p >> 8) & 0xFF) as f32 / 255.0,
        ((p >> 16) & 0xFF) as f32 / 255.0,
        ((p >> 24) & 0xFF) as f32 / 255.0,
    ]
}

#[inline]
fn hash2i(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Seamless tileable value noise with integer period `period`.
fn tile_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let x0 = ix.rem_euclid(period);
    let x1 = (ix + 1).rem_euclid(period);
    let y0 = iy.rem_euclid(period);
    let y1 = (iy + 1).rem_euclid(period);

    let n00 = hash2i(x0, y0, seed);
    let n10 = hash2i(x1, y0, seed);
    let n01 = hash2i(x0, y1, seed);
    let n11 = hash2i(x1, y1, seed);

    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

fn tile_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut sum = 0.0f32;
    let mut per = base_period;
    for o in 0..octaves {
        sum += amp * tile_noise(u, v, per, seed.wrapping_add(o * 97));
        norm += amp;
        amp *= 0.5;
        per *= 2;
    }
    sum / norm.max(1e-6)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn finalize_tile(
    albedo: &[[f32; 3]],
    rough: &[f32],
    metal: &[f32],
    height: &[f32],
    bump_scale: f32,
) -> (Vec<u32>, Vec<u32>) {
    let mut ar = vec![0u32; TEX_PIXELS];
    let mut nm = vec![0u32; TEX_PIXELS];
    for y in 0..TEX_SIZE {
        let ym = (y + TEX_SIZE - 1) % TEX_SIZE;
        let yp = (y + 1) % TEX_SIZE;
        for x in 0..TEX_SIZE {
            let xm = (x + TEX_SIZE - 1) % TEX_SIZE;
            let xp = (x + 1) % TEX_SIZE;
            let idx = y * TEX_SIZE + x;

            let dhdx = (height[y * TEX_SIZE + xp] - height[y * TEX_SIZE + xm]) * bump_scale;
            let dhdy = (height[yp * TEX_SIZE + x] - height[ym * TEX_SIZE + x]) * bump_scale;
            let mut nx = -dhdx;
            let mut ny = -dhdy;
            let mut nz = 1.0f32;
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            nx *= inv_len;
            ny *= inv_len;
            nz *= inv_len;

            let a = albedo[idx];
            let r_enc = ((rough[idx].clamp(0.02, 1.0) - 0.02) / 0.98).clamp(0.0, 1.0);
            ar[idx] = pack_rgba8(a[0], a[1], a[2], r_enc);
            nm[idx] = pack_rgba8(nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz.clamp(0.0, 1.0), metal[idx]);
        }
    }
    (ar, nm)
}

fn gen_travertine_marble() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.3f32; TEX_PIXELS];
    let mut mtl = vec![0.0f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let w = tile_fbm(u, v, 4, 4, 11);
            let vein_arg = (u * 3.0 + v * 1.0 + 0.55 * w) * std::f32::consts::TAU;
            let vein = (vein_arg.sin() * 0.5 + 0.5).powf(5.0);
            let fine = tile_fbm(u, v, 16, 3, 29);
            let tile_seam_x = ((u * 2.0).fract() - 0.5).abs();
            let tile_seam_y = ((v * 2.0).fract() - 0.5).abs();
            let seam = if tile_seam_x > 0.492 || tile_seam_y > 0.492 { 1.0 } else { 0.0 };

            let base = lerp3([0.84, 0.79, 0.71], [0.56, 0.50, 0.43], vein * 0.65 + fine * 0.2);
            alb[idx] = lerp3(base, [0.28, 0.25, 0.22], seam * 0.75);
            rgh[idx] = (0.20 + 0.14 * fine + 0.10 * vein + 0.45 * seam).clamp(0.06, 0.95);
            mtl[idx] = 0.0;
            hgt[idx] = 0.65 - 0.10 * vein + 0.06 * fine - 0.45 * seam;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 6.0)
}

fn gen_terracotta_brick() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.75f32; TEX_PIXELS];
    let mut mtl = vec![0.0f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    let rows = 8.0f32;
    let cols = 4.0f32;
    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        let row_f = v * rows;
        let row_i = row_f.floor() as i32;
        let fy = row_f - row_f.floor();
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let shift = if (row_i & 1) == 1 { 0.5 } else { 0.0 };
            let col_f = u * cols + shift;
            let col_i = (col_f.floor() as i32).rem_euclid(cols as i32);
            let fx = col_f - col_f.floor();

            let mortar_y = fy < 0.09 || fy > 0.91;
            let mortar_x = fx < 0.045 || fx > 0.955;
            let is_mortar = mortar_x || mortar_y;

            let grain = tile_fbm(u, v, 16, 3, 103);
            let brick_var = hash2i(col_i, row_i, 77);
            let bevel_x = ((0.5 - (fx - 0.5).abs()) / 0.09).clamp(0.0, 1.0);
            let bevel_y = ((0.5 - (fy - 0.5).abs()) / 0.16).clamp(0.0, 1.0);
            let bevel = bevel_x.min(bevel_y);

            if is_mortar {
                alb[idx] = lerp3([0.52, 0.49, 0.44], [0.42, 0.40, 0.36], grain);
                rgh[idx] = 0.88 + 0.08 * grain;
                hgt[idx] = 0.12 + 0.08 * grain;
            } else {
                let c_a = [0.64, 0.25, 0.16];
                let c_b = [0.48, 0.19, 0.13];
                let base = lerp3(c_a, c_b, brick_var * 0.75 + grain * 0.25);
                alb[idx] = [
                    base[0] * (0.86 + 0.26 * grain),
                    base[1] * (0.86 + 0.26 * grain),
                    base[2] * (0.86 + 0.26 * grain),
                ];
                rgh[idx] = (0.62 + 0.22 * grain).clamp(0.35, 0.95);
                hgt[idx] = 0.35 + 0.55 * bevel + 0.10 * grain;
            }
            mtl[idx] = 0.0;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 10.0)
}

fn gen_courtyard_slate() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.5f32; TEX_PIXELS];
    let mut mtl = vec![0.0f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    let grid = 4.0f32;
    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let gx = u * grid;
            let gy = v * grid;
            let ix = gx.floor() as i32;
            let iy = gy.floor() as i32;
            let fx = gx - gx.floor();
            let fy = gy - gy.floor();
            let edge = fx.min(1.0 - fx).min(fy.min(1.0 - fy));
            let groove = (edge / 0.055).clamp(0.0, 1.0);
            let n = tile_fbm(u, v, 8, 4, 211);
            let tile_tint = hash2i(ix, iy, 313);

            let stone = lerp3([0.34, 0.36, 0.39], [0.49, 0.48, 0.45], tile_tint * 0.65 + n * 0.35);
            alb[idx] = lerp3([0.16, 0.16, 0.17], stone, groove);
            rgh[idx] = (0.34 + 0.28 * n + (1.0 - groove) * 0.30).clamp(0.15, 0.95);
            mtl[idx] = 0.02;
            hgt[idx] = 0.18 + 0.68 * groove + 0.14 * n;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 8.5)
}

fn gen_brushed_brass() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.24f32; TEX_PIXELS];
    let mut mtl = vec![0.94f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            // Fine anisotropic horizontal brush lines
            let streak = tile_noise(u, v * 8.0, 8, 401) * 0.6 + tile_noise(u, v * 16.0, 16, 409) * 0.4;
            let patina = tile_fbm(u, v, 4, 3, 419);
            alb[idx] = lerp3([0.86, 0.68, 0.34], [0.68, 0.50, 0.24], patina * 0.35 + streak * 0.20);
            rgh[idx] = (0.16 + 0.12 * streak + 0.08 * patina).clamp(0.08, 0.45);
            mtl[idx] = 0.95;
            hgt[idx] = 0.5 + 0.15 * streak + 0.08 * patina;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 4.0)
}

fn gen_carbon_hex() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.28f32; TEX_PIXELS];
    let mut mtl = vec![0.78f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    let scale = 12.0f32;
    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;

            // Hexagonal cell pattern (approx periodic)
            let px = u * scale;
            let py = v * scale;
            let row = py.floor() as i32;
            let fx = (px + if (row & 1) == 1 { 0.5 } else { 0.0 }).fract() - 0.5;
            let fy = py.fract() - 0.5;
            let hex_d = (fx.abs() * 0.866 + fy.abs() * 0.5).max(fy.abs());
            let cell = ((0.44 - hex_d) / 0.08).clamp(0.0, 1.0);

            // Macro tech panel seams
            let seam = if (u - 0.5).abs() > 0.485 || (v - 0.5).abs() > 0.485 { 1.0 } else { 0.0 };
            let micro = tile_noise(u, v, 32, 503);

            let base = lerp3([0.11, 0.13, 0.17], [0.24, 0.28, 0.34], cell * 0.8 + micro * 0.2);
            alb[idx] = lerp3(base, [0.06, 0.07, 0.09], seam);
            rgh[idx] = (0.18 + 0.22 * (1.0 - cell) + 0.25 * seam).clamp(0.10, 0.75);
            mtl[idx] = 0.82 * (1.0 - 0.5 * seam);
            hgt[idx] = (0.25 + 0.60 * cell) * (1.0 - 0.8 * seam);
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 9.0)
}

fn gen_oak_planks() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.38f32; TEX_PIXELS];
    let mut mtl = vec![0.0f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    let planks = 6.0f32;
    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        let pf = v * planks;
        let pi = pf.floor() as i32;
        let fy = pf - pf.floor();
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let plank_var = hash2i(pi, 17, 601);
            let warp = tile_fbm(u, v, 4, 3, 613);
            let ring = (((v * 18.0 + warp * 2.2 + plank_var * 3.0) * std::f32::consts::TAU).sin() * 0.5 + 0.5).powf(1.8);
            let seam_y: f32 = if fy < 0.035 || fy > 0.965 { 1.0 } else { 0.0 };
            let seam_x_pos = (0.25 + 0.37 * (pi as f32)).fract();
            let seam_x: f32 = if (u - seam_x_pos).abs() < 0.008 { 1.0 } else { 0.0 };
            let seam = seam_x.max(seam_y);

            let c0 = lerp3([0.55, 0.36, 0.20], [0.42, 0.26, 0.14], plank_var);
            let c1 = [c0[0] * 0.68, c0[1] * 0.65, c0[2] * 0.62];
            let wood = lerp3(c0, c1, ring * 0.75);
            alb[idx] = lerp3(wood, [0.14, 0.09, 0.05], seam);
            rgh[idx] = (0.26 + 0.18 * ring + 0.38 * seam).clamp(0.14, 0.85);
            mtl[idx] = 0.0;
            hgt[idx] = 0.62 - 0.12 * ring - 0.50 * seam;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 7.5)
}

fn gen_carved_limestone() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.64f32; TEX_PIXELS];
    let mut mtl = vec![0.0f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let strata = tile_fbm(u, v * 2.0, 4, 4, 701);
            let pits = tile_noise(u, v, 32, 719);
            let flute = ((u * 8.0 * std::f32::consts::TAU).cos() * 0.5 + 0.5).powf(0.8);
            alb[idx] = lerp3([0.74, 0.70, 0.63], [0.58, 0.54, 0.47], strata * 0.55 + (1.0 - flute) * 0.25);
            rgh[idx] = (0.52 + 0.25 * strata + 0.12 * pits).clamp(0.30, 0.92);
            mtl[idx] = 0.0;
            hgt[idx] = 0.35 + 0.45 * flute + 0.12 * strata - 0.10 * pits;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 7.0)
}

fn gen_wet_obsidian_tile() -> (Vec<u32>, Vec<u32>) {
    let mut alb = vec![[0.0; 3]; TEX_PIXELS];
    let mut rgh = vec![0.12f32; TEX_PIXELS];
    let mut mtl = vec![0.15f32; TEX_PIXELS];
    let mut hgt = vec![0.5f32; TEX_PIXELS];

    let grid = 2.0f32;
    for y in 0..TEX_SIZE {
        let v = y as f32 / TEX_SIZE as f32;
        for x in 0..TEX_SIZE {
            let u = x as f32 / TEX_SIZE as f32;
            let idx = y * TEX_SIZE + x;
            let stone = tile_fbm(u, v, 6, 4, 809);
            let vein = tile_noise(u * 2.0 + 0.15 * stone, v * 2.0, 8, 823);
            let fx = (u * grid).fract();
            let fy = (v * grid).fract();
            let edge = fx.min(1.0 - fx).min(fy.min(1.0 - fy));
            let seam = if edge < 0.016 { 1.0 } else { 0.0 };

            // Architectural polished dark basalt/slate with natural micro-roughness (no blotchy puddle stains!)
            let sheen = (stone * 0.65 + vein * 0.35).clamp(0.0, 1.0);
            let base = lerp3([0.11, 0.12, 0.14], [0.15, 0.16, 0.18], sheen);
            alb[idx] = lerp3(base, [0.05, 0.05, 0.06], seam);
            rgh[idx] = (0.095 + 0.065 * sheen + 0.38 * seam).clamp(0.085, 0.72);
            mtl[idx] = 0.22 - 0.06 * sheen;
            hgt[idx] = 0.62 - 0.05 * tile_noise(u, v, 20, 821) - 0.42 * seam;
        }
    }
    finalize_tile(&alb, &rgh, &mtl, &hgt, 5.0)
}

impl PbrTextureAtlas {
    /// Build the default 8-material procedural PBR texture atlas (`256x256` RGBA8 tiles).
    pub fn default_atlas() -> Self {
        let generators: [fn() -> (Vec<u32>, Vec<u32>); 8] = [
            gen_travertine_marble,
            gen_terracotta_brick,
            gen_courtyard_slate,
            gen_brushed_brass,
            gen_carbon_hex,
            gen_oak_planks,
            gen_carved_limestone,
            gen_wet_obsidian_tile,
        ];
        let mut albedo_rough_rgba8 = Vec::with_capacity(generators.len() * TEX_PIXELS);
        let mut normal_metal_rgba8 = Vec::with_capacity(generators.len() * TEX_PIXELS);
        for g in generators {
            let (ar, nm) = g();
            albedo_rough_rgba8.extend_from_slice(&ar);
            normal_metal_rgba8.extend_from_slice(&nm);
        }
        Self {
            tex_size: TEX_SIZE,
            num_textures: generators.len(),
            albedo_rough_rgba8,
            normal_metal_rgba8,
        }
    }

    /// CPU bilinear lookup matching the GPU PBR shader (`albedo_rgb, roughness, normal_ts, metallic`).
    pub fn sample_bilinear(&self, tex_id: u32, u: f32, v: f32) -> ([f32; 3], f32, [f32; 3], f32) {
        let tid = (tex_id as usize).min(self.num_textures.saturating_sub(1));
        let base = tid * self.tex_size * self.tex_size;
        let sz = self.tex_size as i32;
        let fu = u.rem_euclid(1.0) * sz as f32 - 0.5;
        let fv = v.rem_euclid(1.0) * sz as f32 - 0.5;
        let x0 = (fu.floor() as i32).rem_euclid(sz) as usize;
        let y0 = (fv.floor() as i32).rem_euclid(sz) as usize;
        let x1 = (x0 + 1) % self.tex_size;
        let y1 = (y0 + 1) % self.tex_size;
        let tx = fu - fu.floor();
        let ty = fv - fv.floor();

        let s = |buf: &[u32]| -> [f32; 4] {
            let c00 = unpack_rgba8(buf[base + y0 * self.tex_size + x0]);
            let c10 = unpack_rgba8(buf[base + y0 * self.tex_size + x1]);
            let c01 = unpack_rgba8(buf[base + y1 * self.tex_size + x0]);
            let c11 = unpack_rgba8(buf[base + y1 * self.tex_size + x1]);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                let a = c00[k] + (c10[k] - c00[k]) * tx;
                let b = c01[k] + (c11[k] - c01[k]) * tx;
                out[k] = a + (b - a) * ty;
            }
            out
        };

        let ar = s(&self.albedo_rough_rgba8);
        let nm = s(&self.normal_metal_rgba8);
        let nx = nm[0] * 2.0 - 1.0;
        let ny = nm[1] * 2.0 - 1.0;
        let nz = nm[2].max(0.05);
        let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
        (
            [ar[0], ar[1], ar[2]],
            0.02 + 0.98 * ar[3],
            [nx * inv, ny * inv, nz * inv],
            nm[3],
        )
    }
}
