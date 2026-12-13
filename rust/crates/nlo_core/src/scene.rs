//! Scene fields and showcase presets matching `nlo.viz.presets`.

#[derive(Clone, Debug)]
pub struct SceneFields {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub solid: Vec<f32>,         // (H * W)
    pub albedo: Vec<f32>,        // (C * H * W)
    pub wall_emission: Vec<f32>, // (C * H * W)
    pub sigma_a: Vec<f32>,       // (C * H * W)
    pub sigma_s: Vec<f32>,       // (C * H * W)
    pub vol_emission: Vec<f32>,  // (C * H * W)
    pub phase_g: f32,
}

impl SceneFields {
    pub fn blank_room(height: usize, width: usize, channels: usize) -> Self {
        let hw = height * width;
        let chw = channels * hw;
        let mut solid = vec![0.0f32; hw];
        for y in 0..height {
            for x in 0..width {
                if y < 2 || y + 2 >= height || x < 2 || x + 2 >= width {
                    solid[y * width + x] = 1.0;
                }
            }
        }
        Self {
            height,
            width,
            channels,
            solid,
            albedo: vec![0.78f32; chw],
            wall_emission: vec![0.0f32; chw],
            sigma_a: vec![0.0f32; chw],
            sigma_s: vec![0.0f32; chw],
            vol_emission: vec![0.0f32; chw],
            phase_g: 0.0,
        }
    }

    pub fn zero_emission_clone(&self) -> Self {
        let chw = self.channels * self.height * self.width;
        Self {
            height: self.height,
            width: self.width,
            channels: self.channels,
            solid: self.solid.clone(),
            albedo: self.albedo.clone(),
            wall_emission: vec![0.0f32; chw],
            sigma_a: self.sigma_a.clone(),
            sigma_s: self.sigma_s.clone(),
            vol_emission: vec![0.0f32; chw],
            phase_g: self.phase_g,
        }
    }

    pub fn fill_rect_c(&mut self, y0: usize, y1: usize, x0: usize, x1: usize, vals: &[f32], target: FieldKind) {
        let hw = self.height * self.width;
        let buf = match target {
            FieldKind::Albedo => &mut self.albedo,
            FieldKind::WallEmission => &mut self.wall_emission,
            FieldKind::VolEmission => &mut self.vol_emission,
            FieldKind::SigmaA => &mut self.sigma_a,
            FieldKind::SigmaS => &mut self.sigma_s,
        };
        for c in 0..self.channels {
            let v = vals[c];
            for y in y0.min(self.height)..y1.min(self.height) {
                let row = c * hw + y * self.width;
                for x in x0.min(self.width)..x1.min(self.width) {
                    buf[row + x] = v;
                }
            }
        }
    }

    pub fn set_solid_rect(&mut self, y0: usize, y1: usize, x0: usize, x1: usize, val: f32) {
        for y in y0.min(self.height)..y1.min(self.height) {
            for x in x0.min(self.width)..x1.min(self.width) {
                self.solid[y * self.width + x] = val;
            }
        }
    }

    pub fn add_fog_blob(&mut self, cy_frac: f32, cx_frac: f32, rad_frac: f32, density: f32, scat_alb: f32) {
        let hw = self.height * self.width;
        let cy = cy_frac * (self.height as f32);
        let cx = cx_frac * (self.width as f32);
        let rad = (rad_frac * (self.height.min(self.width) as f32)).max(4.0);
        let inv_r2 = 1.0 / (rad * rad);
        for y in 0..self.height {
            let dy = (y as f32) - cy;
            for x in 0..self.width {
                let dx = (x as f32) - cx;
                let blob = (-(dy * dy + dx * dx) * inv_r2).exp();
                let st = density * blob;
                let ds = st * scat_alb;
                let da = st * (1.0 - scat_alb);
                let p = y * self.width + x;
                for c in 0..self.channels {
                    self.sigma_s[c * hw + p] += ds;
                    self.sigma_a[c * hw + p] += da;
                }
            }
        }
    }

    pub fn preset(name: &str, height: usize, width: usize) -> Result<Self, String> {
        let mut sc = Self::blank_room(height, width, 3);
        let scale = 64.0 / (height as f32);
        match name {
            "Cornell Box + Fog" | "cornell" => {
                sc.fill_rect_c(0, height, 0, 2, &[0.92, 0.22, 0.18], FieldKind::Albedo);
                sc.fill_rect_c(0, height, width - 2, width, &[0.18, 0.42, 0.92], FieldKind::Albedo);
                sc.fill_rect_c(
                    0, 2, (0.36 * width as f32) as usize, (0.64 * width as f32) as usize,
                    &[4.8, 3.9, 2.8], FieldKind::WallEmission,
                );
                let (y0, y1) = ((0.45 * height as f32) as usize, (0.72 * height as f32) as usize);
                let (x0, x1) = ((0.38 * width as f32) as usize, (0.62 * width as f32) as usize);
                sc.set_solid_rect(y0, y1, x0, x1, 1.0);
                sc.fill_rect_c(y0, y1, x0, x1, &[0.82, 0.80, 0.76], FieldKind::Albedo);
                sc.add_fog_blob(0.34, 0.50, 0.22, 0.14 * scale, 0.90);
                Ok(sc)
            }
            "God-Rays Slit Chamber (g=0.65)" | "godrays" => {
                sc.phase_g = 0.65;
                sc.albedo.fill(0.65);
                sc.fill_rect_c(
                    (0.15 * height as f32) as usize, (0.85 * height as f32) as usize, 0, 2,
                    &[6.5, 5.4, 3.6], FieldKind::WallEmission,
                );
                let (bx0, bx1) = ((0.24 * width as f32) as usize, (0.30 * width as f32) as usize);
                sc.set_solid_rect(2, height - 2, bx0, bx1, 1.0);
                for (f0, f1) in [(0.18f32, 0.28f32), (0.45, 0.56), (0.72, 0.82)] {
                    sc.set_solid_rect((f0 * height as f32) as usize, (f1 * height as f32) as usize, bx0, bx1, 0.0);
                }
                let haze = 0.06 * scale;
                sc.fill_rect_c(0, height, bx1, width, &[haze * 0.92; 3], FieldKind::SigmaS);
                sc.fill_rect_c(0, height, bx1, width, &[haze * 0.08; 3], FieldKind::SigmaA);
                sc.add_fog_blob(0.55, 0.68, 0.22, 0.10 * scale, 0.92);
                Ok(sc)
            }
            "High-Albedo Labyrinth" | "labyrinth" => {
                sc.albedo.fill(0.90);
                let (b1x0, b1x1) = ((0.30 * width as f32) as usize, (0.35 * width as f32) as usize);
                let (b2x0, b2x1) = ((0.62 * width as f32) as usize, (0.67 * width as f32) as usize);
                sc.set_solid_rect(2, (0.72 * height as f32) as usize, b1x0, b1x1, 1.0);
                sc.fill_rect_c(2, (0.72 * height as f32) as usize, b1x0, b1x1, &[0.92, 0.40, 0.25], FieldKind::Albedo);
                sc.set_solid_rect((0.28 * height as f32) as usize, height - 2, b2x0, b2x1, 1.0);
                sc.fill_rect_c((0.28 * height as f32) as usize, height - 2, b2x0, b2x1, &[0.25, 0.55, 0.92], FieldKind::Albedo);
                sc.fill_rect_c(
                    (0.10 * height as f32) as usize, (0.20 * height as f32) as usize,
                    (0.10 * width as f32) as usize, (0.20 * width as f32) as usize,
                    &[5.5, 4.2, 2.4], FieldKind::VolEmission,
                );
                sc.add_fog_blob(0.50, 0.48, 0.25, 0.09 * scale, 0.90);
                Ok(sc)
            }
            "Dual-Lamp Inverse Arena" | "inverse" => {
                sc.fill_rect_c(0, height, 0, 2, &[0.85, 0.65, 0.55], FieldKind::Albedo);
                sc.fill_rect_c(0, height, width - 2, width, &[0.55, 0.65, 0.85], FieldKind::Albedo);
                sc.set_solid_rect(
                    (0.40 * height as f32) as usize, (0.62 * height as f32) as usize,
                    (0.44 * width as f32) as usize, (0.56 * width as f32) as usize,
                    1.0,
                );
                sc.fill_rect_c(
                    (0.14 * height as f32) as usize, (0.22 * height as f32) as usize,
                    (0.14 * width as f32) as usize, (0.22 * width as f32) as usize,
                    &[3.0, 3.0, 3.0], FieldKind::VolEmission,
                );
                sc.fill_rect_c(
                    (0.78 * height as f32) as usize, (0.86 * height as f32) as usize,
                    (0.78 * width as f32) as usize, (0.86 * width as f32) as usize,
                    &[3.0, 3.0, 3.0], FieldKind::VolEmission,
                );
                sc.add_fog_blob(0.50, 0.50, 0.30, 0.11 * scale, 0.88);
                Ok(sc)
            }
            _ => Err(format!("Unknown preset: {name}")),
        }
    }
}

#[derive(Clone, Copy)]
pub enum FieldKind {
    Albedo,
    WallEmission,
    VolEmission,
    SigmaA,
    SigmaS,
}
