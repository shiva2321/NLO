//! From-scratch Cooley-Tukey radix-2 2D RFFT/IRFFT with precomputed twiddles + general DFT fallback.

use crate::complex::Complex32;
use core::f32::consts::TAU;

#[inline]
fn fft1d_radix2_inplace(buf: &mut [Complex32], bitrev: &[usize], twiddles: &[Complex32], inverse: bool) {
    let n = buf.len();
    for (i, &j) in bitrev.iter().enumerate() {
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut half = 1usize;
    let mut step = n / 2;
    while half < n {
        let size = half * 2;
        for start in (0..n).step_by(size) {
            for k in 0..half {
                let mut w = twiddles[k * step];
                if inverse {
                    w = w.conj();
                }
                let a = buf[start + k];
                let b = buf[start + k + half] * w;
                buf[start + k] = a + b;
                buf[start + k + half] = a - b;
            }
        }
        half = size;
        step /= 2;
    }
}

fn fft1d_dft_out(src: &[Complex32], dst: &mut [Complex32], inverse: bool) {
    let n = src.len();
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let inv_n = 1.0 / (n as f32);
    for (k, out) in dst.iter_mut().enumerate() {
        let mut acc = Complex32::ZERO;
        let base = sign * TAU * (k as f32) * inv_n;
        for (j, &s) in src.iter().enumerate() {
            let w = Complex32::from_polar_unit(base * (j as f32));
            acc = s.mul_add(w, acc);
        }
        *out = acc;
    }
}

fn make_1d_tables(n: usize) -> Option<(Vec<usize>, Vec<Complex32>)> {
    if !n.is_power_of_two() {
        return None;
    }
    let log2 = n.trailing_zeros();
    let mut bitrev = vec![0usize; n];
    for (i, slot) in bitrev.iter_mut().enumerate() {
        *slot = if log2 == 0 {
            0
        } else {
            i.reverse_bits() >> (usize::BITS - log2)
        };
    }
    let half = n / 2;
    let mut tw = Vec::with_capacity(half.max(1));
    for k in 0..half.max(1) {
        tw.push(Complex32::from_polar_unit(-TAU * (k as f32) / (n as f32)));
    }
    Some((bitrev, tw))
}

/// Reusable zero-allocation 2D RFFT/IRFFT plan matching PyTorch `norm="ortho"`.
pub struct Fft2dPlan {
    pub height: usize,
    pub width: usize,
    pub w_half: usize,
    norm_ortho: f32,
    row_tables: Option<(Vec<usize>, Vec<Complex32>)>,
    col_tables: Option<(Vec<usize>, Vec<Complex32>)>,
}

impl Fft2dPlan {
    pub fn new(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            w_half: width / 2 + 1,
            norm_ortho: 1.0 / ((height * width) as f32).sqrt(),
            row_tables: make_1d_tables(width),
            col_tables: make_1d_tables(height),
        }
    }

    fn transform_1d_rows(&self, grid: &mut [Complex32], tmp: &mut [Complex32], inverse: bool) {
        let w = self.width;
        if let Some((bitrev, tw)) = &self.row_tables {
            for row in grid.chunks_exact_mut(w) {
                fft1d_radix2_inplace(row, bitrev, tw, inverse);
            }
        } else {
            for row in grid.chunks_exact_mut(w) {
                fft1d_dft_out(row, &mut tmp[..w], inverse);
                row.copy_from_slice(&tmp[..w]);
            }
        }
    }

    fn transform_1d_cols(&self, grid: &mut [Complex32], col_in: &mut [Complex32], col_out: &mut [Complex32], inverse: bool) {
        let h = self.height;
        let w = self.width;
        for x in 0..w {
            for y in 0..h {
                col_in[y] = grid[y * w + x];
            }
            if let Some((bitrev, tw)) = &self.col_tables {
                fft1d_radix2_inplace(&mut col_in[..h], bitrev, tw, inverse);
                for y in 0..h {
                    grid[y * w + x] = col_in[y];
                }
            } else {
                fft1d_dft_out(&col_in[..h], &mut col_out[..h], inverse);
                for y in 0..h {
                    grid[y * w + x] = col_out[y];
                }
            }
        }
    }

    /// Compute forward orthonormal 2D RFFT, storing `(height, width / 2 + 1)` complex coefficients.
    pub fn rfft2_ortho(&self, input_hw: &[f32], out_half: &mut [Complex32], scratch: &mut Fft2dScratch) {
        let n = self.height * self.width;
        for (dst, &src) in scratch.grid[..n].iter_mut().zip(input_hw.iter()) {
            *dst = Complex32::new(src, 0.0);
        }
        self.transform_1d_rows(&mut scratch.grid[..n], &mut scratch.tmp, false);
        self.transform_1d_cols(&mut scratch.grid[..n], &mut scratch.col_in, &mut scratch.col_out, false);

        for y in 0..self.height {
            let src_row = &scratch.grid[y * self.width..y * self.width + self.w_half];
            let dst_row = &mut out_half[y * self.w_half..(y + 1) * self.w_half];
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = s.scale(self.norm_ortho);
            }
        }
    }

    /// Compute inverse orthonormal 2D IRFFT from `(height, width / 2 + 1)` Hermitian half-spectrum.
    pub fn irfft2_ortho(&self, in_half: &[Complex32], out_hw: &mut [f32], scratch: &mut Fft2dScratch) {
        let h = self.height;
        let w = self.width;
        let wh = self.w_half;
        let n = h * w;
        for y in 0..h {
            let src_row = &in_half[y * wh..(y + 1) * wh];
            let dst_row = &mut scratch.grid[y * w..(y + 1) * w];
            dst_row[..wh].copy_from_slice(src_row);
            let conj_y = if y == 0 { 0 } else { h - y };
            let conj_row = &in_half[conj_y * wh..(conj_y + 1) * wh];
            for x in wh..w {
                dst_row[x] = conj_row[w - x].conj();
            }
        }
        self.transform_1d_rows(&mut scratch.grid[..n], &mut scratch.tmp, true);
        self.transform_1d_cols(&mut scratch.grid[..n], &mut scratch.col_in, &mut scratch.col_out, true);

        for (dst, &c) in out_hw.iter_mut().zip(scratch.grid[..n].iter()) {
            *dst = c.re * self.norm_ortho;
        }
    }
}

pub struct Fft2dScratch {
    grid: Vec<Complex32>,
    tmp: Vec<Complex32>,
    col_in: Vec<Complex32>,
    col_out: Vec<Complex32>,
}

impl Fft2dScratch {
    pub fn new(height: usize, width: usize) -> Self {
        Self {
            grid: vec![Complex32::ZERO; height * width],
            tmp: vec![Complex32::ZERO; width.max(height)],
            col_in: vec![Complex32::ZERO; height],
            col_out: vec![Complex32::ZERO; height],
        }
    }
}

/// Reusable zero-allocation 3D RFFT/IRFFT plan matching PyTorch `rfftn(..., dim=(-3,-2,-1), norm="ortho")`.
pub struct Fft3dPlan {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub w_half: usize,
    norm_ortho: f32,
    t_z: Option<(Vec<usize>, Vec<Complex32>)>,
    t_y: Option<(Vec<usize>, Vec<Complex32>)>,
    t_x: Option<(Vec<usize>, Vec<Complex32>)>,
}

pub struct Fft3dScratch {
    vol: Vec<Complex32>,
    line_in: Vec<Complex32>,
    line_out: Vec<Complex32>,
}

impl Fft3dScratch {
    pub fn new(depth: usize, height: usize, width: usize) -> Self {
        let m = depth.max(height).max(width);
        Self {
            vol: vec![Complex32::ZERO; depth * height * width],
            line_in: vec![Complex32::ZERO; m],
            line_out: vec![Complex32::ZERO; m],
        }
    }
}

fn exec_1d(
    len: usize,
    tables: &Option<(Vec<usize>, Vec<Complex32>)>,
    buf: &mut [Complex32],
    tmp: &mut [Complex32],
    inverse: bool,
) {
    if let Some((bitrev, tw)) = tables {
        fft1d_radix2_inplace(&mut buf[..len], bitrev, tw, inverse);
    } else {
        fft1d_dft_out(&buf[..len], &mut tmp[..len], inverse);
        buf[..len].copy_from_slice(&tmp[..len]);
    }
}

impl Fft3dPlan {
    pub fn new(depth: usize, height: usize, width: usize) -> Self {
        Self {
            depth,
            height,
            width,
            w_half: width / 2 + 1,
            norm_ortho: 1.0 / ((depth * height * width) as f32).sqrt(),
            t_z: make_1d_tables(depth),
            t_y: make_1d_tables(height),
            t_x: make_1d_tables(width),
        }
    }

    fn transform_axes(&self, s: &mut Fft3dScratch, inverse: bool) {
        let (dz, h, w) = (self.depth, self.height, self.width);
        let hw = h * w;
        for row in s.vol.chunks_exact_mut(w) {
            exec_1d(w, &self.t_x, row, &mut s.line_out, inverse);
        }
        for z in 0..dz {
            for x in 0..w {
                for y in 0..h {
                    s.line_in[y] = s.vol[z * hw + y * w + x];
                }
                exec_1d(h, &self.t_y, &mut s.line_in, &mut s.line_out, inverse);
                for y in 0..h {
                    s.vol[z * hw + y * w + x] = s.line_in[y];
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                for z in 0..dz {
                    s.line_in[z] = s.vol[z * hw + y * w + x];
                }
                exec_1d(dz, &self.t_z, &mut s.line_in, &mut s.line_out, inverse);
                for z in 0..dz {
                    s.vol[z * hw + y * w + x] = s.line_in[z];
                }
            }
        }
    }

    pub fn rfft3_ortho(&self, input: &[f32], out_half: &mut [Complex32], s: &mut Fft3dScratch) {
        let (dz, h, w, wh) = (self.depth, self.height, self.width, self.w_half);
        let vox = dz * h * w;
        for (dst, &src) in s.vol[..vox].iter_mut().zip(input.iter()) {
            *dst = Complex32::new(src, 0.0);
        }
        self.transform_axes(s, false);
        for zy in 0..(dz * h) {
            let src_r = &s.vol[zy * w..zy * w + wh];
            let dst_r = &mut out_half[zy * wh..(zy + 1) * wh];
            for (d, &c) in dst_r.iter_mut().zip(src_r.iter()) {
                *d = c.scale(self.norm_ortho);
            }
        }
    }

    pub fn irfft3_ortho(&self, in_half: &[Complex32], out: &mut [f32], s: &mut Fft3dScratch) {
        let (dz, h, w, wh) = (self.depth, self.height, self.width, self.w_half);
        let hw = h * w;
        let h_wh = h * wh;
        for z in 0..dz {
            let cz = if z == 0 { 0 } else { dz - z };
            for y in 0..h {
                let cy = if y == 0 { 0 } else { h - y };
                let src_r = &in_half[z * h_wh + y * wh..z * h_wh + (y + 1) * wh];
                let dst_r = &mut s.vol[z * hw + y * w..z * hw + (y + 1) * w];
                dst_r[..wh].copy_from_slice(src_r);
                let conj_r = &in_half[cz * h_wh + cy * wh..cz * h_wh + (cy + 1) * wh];
                for x in wh..w {
                    dst_r[x] = conj_r[w - x].conj();
                }
            }
        }
        self.transform_axes(s, true);
        let vox = dz * hw;
        for (dst, &c) in out[..vox].iter_mut().zip(s.vol[..vox].iter()) {
            *dst = c.re * self.norm_ortho;
        }
    }
}
