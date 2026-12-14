//! Binary weight loader for 3D Spherical-Harmonic U-FNO `.nlom3` models.
//! Header: magic `b"NLOM3\0\0\0"` (8 bytes), base_width (u32), modes (u32).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const NUM_SH_BASIS: usize = 9; // l=0 (1) + l=1 (3) + l=2 (5) real 3D spherical harmonics

#[derive(Clone, Debug)]
pub struct Ufno3dWeights {
    pub base_width: usize,
    pub modes: usize,
    pub w0: usize,
    pub w1: usize,
    pub w2: usize,

    // Optical gate 3x3x3 conv weights + bias: opt4 (4 ch) -> w0 -> w1 -> w2
    pub opt_e0_w: Vec<f32>, // (w0, 4, 27)
    pub opt_e0_b: Vec<f32>,
    pub opt_e1_w: Vec<f32>, // (w1, w0, 27)
    pub opt_e1_b: Vec<f32>,
    pub opt_e2_w: Vec<f32>, // (w2, w1, 27)
    pub opt_e2_b: Vec<f32>,
    pub opt_gdir_w: Vec<f32>, // (w0)
    pub opt_gdir_b: f32,

    // Dynamic 3D UNet + 3D Spectral Bottleneck (zero spatial bias for strict homogeneity)
    pub e0_w: Vec<f32>,     // (w0, 14, 27)
    pub e1_w: Vec<f32>,     // (w1, w0, 27)
    pub e2_w: Vec<f32>,     // (w2, w1, 27)
    pub fno_w: Vec<f32>,    // (4, m, m, m, w2, w2, 2) -> 4 z/y octant pairs (ky_half x kz_half)
    pub w_e2_w: Vec<f32>,   // (w2, w2)
    pub d1_w: Vec<f32>,     // (w1, w2 + w1, 27)
    pub d0_w: Vec<f32>,     // (w0, w1 + w0, 27)
    pub harm_out_w: Vec<f32>, // (9, w0)

    // Scale MLP: in = w2 + w0 -> 16 -> 1
    pub sc0_w: Vec<f32>, // (16, w2 + w0)
    pub sc0_b: Vec<f32>,
    pub sc2_w: Vec<f32>, // (16)
    pub sc2_b: f32,
}

impl Ufno3dWeights {
    pub fn expected_floats(bw: usize, m: usize) -> usize {
        let w0 = bw;
        let w1 = bw + 4;
        let w2 = bw + 8;
        let in_ch = NUM_SH_BASIS + 5; // 14 (9 SH + wb + iso + 3 phase-g dipoles)
        (w0 * 4 * 27 + w0)
            + (w1 * w0 * 27 + w1)
            + (w2 * w1 * 27 + w2)
            + (w0 + 1)
            + (w0 * in_ch * 27)
            + (w1 * w0 * 27)
            + (w2 * w1 * 27)
            + (4 * m * m * m * w2 * w2 * 2)
            + (w2 * w2)
            + (w1 * (w2 + w1) * 27)
            + (w0 * (w1 + w0) * 27)
            + (NUM_SH_BASIS * w0)
            + (16 * (w2 + w0) + 16 + 16 + 1)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Failed opening .nlom3: {e}"))?;
        let mut r = BufReader::new(f);
        let mut hdr = [0u8; 16];
        r.read_exact(&mut hdr).map_err(|e| format!("Short .nlom3 header: {e}"))?;
        if &hdr[0..8] != b"NLOM3\0\0\0" {
            return Err("Invalid .nlom3 magic bytes".to_string());
        }
        let bw = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let m = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let mut raw = Vec::new();
        r.read_to_end(&mut raw).map_err(|e| format!("Read .nlom3 failed: {e}"))?;
        let expected = Self::expected_floats(bw, m);
        if raw.len() != expected * 4 {
            return Err(format!("Expected {} floats ({} bytes), got {} bytes", expected, expected * 4, raw.len()));
        }
        let mut floats = Vec::with_capacity(expected);
        for c in raw.chunks_exact(4) {
            floats.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Self::from_flat_slice(bw, m, &floats)
    }

    pub fn from_flat_slice(bw: usize, m: usize, data: &[f32]) -> Result<Self, String> {
        let expected = Self::expected_floats(bw, m);
        if data.len() != expected {
            return Err(format!("Expected {expected} floats, got {}", data.len()));
        }
        let w0 = bw;
        let w1 = bw + 4;
        let w2 = bw + 8;
        let mut off = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = data[off..off + n].to_vec();
            off += n;
            v
        };
        let opt_e0_w = take(w0 * 4 * 27);
        let opt_e0_b = take(w0);
        let opt_e1_w = take(w1 * w0 * 27);
        let opt_e1_b = take(w1);
        let opt_e2_w = take(w2 * w1 * 27);
        let opt_e2_b = take(w2);
        let opt_gdir_w = take(w0);
        let opt_gdir_b = take(1)[0];

        let e0_w = take(w0 * (NUM_SH_BASIS + 5) * 27);
        let e1_w = take(w1 * w0 * 27);
        let e2_w = take(w2 * w1 * 27);
        let fno_w = take(4 * m * m * m * w2 * w2 * 2);
        let w_e2_w = take(w2 * w2);
        let d1_w = take(w1 * (w2 + w1) * 27);
        let d0_w = take(w0 * (w1 + w0) * 27);
        let harm_out_w = take(NUM_SH_BASIS * w0);

        let sc0_w = take(16 * (w2 + w0));
        let sc0_b = take(16);
        let sc2_w = take(16);
        let sc2_b = take(1)[0];

        Ok(Self {
            base_width: bw,
            modes: m,
            w0,
            w1,
            w2,
            opt_e0_w,
            opt_e0_b,
            opt_e1_w,
            opt_e1_b,
            opt_e2_w,
            opt_e2_b,
            opt_gdir_w,
            opt_gdir_b,
            e0_w,
            e1_w,
            e2_w,
            fno_w,
            w_e2_w,
            d1_w,
            d0_w,
            harm_out_w,
            sc0_w,
            sc0_b,
            sc2_w,
            sc2_b,
        })
    }

    pub fn num_params(&self) -> usize {
        Self::expected_floats(self.base_width, self.modes)
    }
}

/// Real spherical harmonics basis `(9, D)` on unit sphere directions `dirs[D] = [dx, dy, dz]`.
pub fn sh_basis_3d(dirs: &[[f32; 3]]) -> Vec<f32> {
    let d_n = dirs.len();
    let mut b = vec![0.0f32; NUM_SH_BASIS * d_n];
    for (i, &[x, y, z]) in dirs.iter().enumerate() {
        b[0 * d_n + i] = 1.0;
        b[1 * d_n + i] = 1.7320508 * x;
        b[2 * d_n + i] = 1.7320508 * y;
        b[3 * d_n + i] = 1.7320508 * z;
        b[4 * d_n + i] = 3.8729835 * x * y;
        b[5 * d_n + i] = 3.8729835 * y * z;
        b[6 * d_n + i] = 3.8729835 * x * z;
        b[7 * d_n + i] = 1.9364917 * (x * x - y * y);
        b[8 * d_n + i] = 1.118034 * (3.0 * z * z - 1.0);
    }
    b
}
