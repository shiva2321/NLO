//! Binary `.nlom` v1 weight parser matching `nlo/model/export_nlom.py`.

use std::fs;
use std::path::Path;

pub const NUM_HARMONICS: usize = 15;

#[derive(Clone, Debug)]
pub struct UfnoWeights {
    pub base_width: usize,
    pub modes: usize,
    pub w0: usize,
    pub w1: usize,
    pub w2: usize,

    pub opt_e0_w: Vec<f32>, // (w0, 4, 3, 3)
    pub opt_e0_b: Vec<f32>, // (w0)
    pub opt_e1_w: Vec<f32>, // (w1, w0, 3, 3)
    pub opt_e1_b: Vec<f32>, // (w1)
    pub opt_e2_w: Vec<f32>, // (w2, w1, 3, 3)
    pub opt_e2_b: Vec<f32>, // (w2)
    pub opt_gdir_w: Vec<f32>, // (w0) -> 1x1
    pub opt_gdir_b: f32,

    pub e0_w: Vec<f32>,     // (w0, 19, 3, 3)
    pub e1_w: Vec<f32>,     // (w1, w0, 3, 3)
    pub e2_w: Vec<f32>,     // (w2, w1, 3, 3)
    pub fno_w: Vec<f32>,    // (2, modes, modes, w2, w2, 2)
    pub w_e2_w: Vec<f32>,   // (w2, w2) -> 1x1
    pub d1_w: Vec<f32>,     // (w1, w2 + w1, 3, 3)
    pub d0_w: Vec<f32>,     // (w0, w1 + w0, 3, 3)
    pub harm_out_w: Vec<f32>, // (15, w0) -> 1x1
    pub sc0_w: Vec<f32>,    // (16, w2 + w0)
    pub sc0_b: Vec<f32>,    // (16)
    pub sc2_w: Vec<f32>,    // (16) -> 1x16
    pub sc2_b: f32,
}

impl UfnoWeights {
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 16 {
            return Err("Truncated .nlom header".into());
        }
        if &raw[0..4] != b"NLOM" {
            return Err("Invalid .nlom magic bytes".into());
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if version != 1 {
            return Err(format!("Unsupported .nlom version {version}"));
        }
        let bw = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let modes = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let w0 = bw;
        let w1 = bw + 4;
        let w2 = bw + 8;

        let expected =
            w0 * 4 * 9 + w0 +
            w1 * w0 * 9 + w1 +
            w2 * w1 * 9 + w2 +
            w0 + 1 +
            w0 * (NUM_HARMONICS + 4) * 9 +
            w1 * w0 * 9 +
            w2 * w1 * 9 +
            2 * modes * modes * w2 * w2 * 2 +
            w2 * w2 +
            w1 * (w2 + w1) * 9 +
            w0 * (w1 + w0) * 9 +
            NUM_HARMONICS * w0 +
            16 * (w2 + w0) + 16 +
            16 + 1;

        let payload = &raw[16..];
        if payload.len() != expected * 4 {
            return Err(format!(
                "Payload byte mismatch: got {} bytes, expected {}",
                payload.len(),
                expected * 4
            ));
        }

        let mut floats = Vec::with_capacity(expected);
        for chunk in payload.chunks_exact(4) {
            floats.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut off = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = floats[off..off + n].to_vec();
            off += n;
            v
        };

        let opt_e0_w = take(w0 * 4 * 9);
        let opt_e0_b = take(w0);
        let opt_e1_w = take(w1 * w0 * 9);
        let opt_e1_b = take(w1);
        let opt_e2_w = take(w2 * w1 * 9);
        let opt_e2_b = take(w2);
        let opt_gdir_w = take(w0);
        let opt_gdir_b = take(1)[0];

        let e0_w = take(w0 * (NUM_HARMONICS + 4) * 9);
        let e1_w = take(w1 * w0 * 9);
        let e2_w = take(w2 * w1 * 9);
        let fno_w = take(2 * modes * modes * w2 * w2 * 2);
        let w_e2_w = take(w2 * w2);
        let d1_w = take(w1 * (w2 + w1) * 9);
        let d0_w = take(w0 * (w1 + w0) * 9);
        let harm_out_w = take(NUM_HARMONICS * w0);
        let sc0_w = take(16 * (w2 + w0));
        let sc0_b = take(16);
        let sc2_w = take(16);
        let sc2_b = take(1)[0];

        Ok(Self {
            base_width: bw,
            modes,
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

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref()).map_err(|e| format!("Failed reading {:?}: {e}", path.as_ref()))?;
        Self::from_bytes(&bytes)
    }

    pub fn num_params(&self) -> usize {
        self.opt_e0_w.len() + self.opt_e0_b.len()
            + self.opt_e1_w.len() + self.opt_e1_b.len()
            + self.opt_e2_w.len() + self.opt_e2_b.len()
            + self.opt_gdir_w.len() + 1
            + self.e0_w.len() + self.e1_w.len() + self.e2_w.len()
            + self.fno_w.len() + self.w_e2_w.len()
            + self.d1_w.len() + self.d0_w.len() + self.harm_out_w.len()
            + self.sc0_w.len() + self.sc0_b.len() + self.sc2_w.len() + 1
    }
}
