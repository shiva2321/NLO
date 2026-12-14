// Native CUDA 3D Spherical-Harmonic U-FNO (`Neural3DPreconditioner`) Kernels

#define NUM_SH 9
#define MAX_OUT_CHUNK 8

__inline__ __device__ float odd_act_f(float x) {
    return 0.3f * x + 0.7f * tanhf(x);
}

__inline__ __device__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__inline__ __device__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ float warp_reduce_sum_f(float val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    return val;
}

__inline__ __device__ float2 c_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__inline__ __device__ unsigned int bitrev_u(unsigned int x, int bits) {
    return __brev(x) >> (32 - bits);
}

// Coalesced SH projection + optical normalization -> x_in (C, 14, Z, Y, X)
extern "C" __global__ void harm_proj_norm_3d_kernel(
    const float* __restrict__ v,            // (D, C, vox)
    const double* __restrict__ rms_sq,      // (C)
    const float* __restrict__ basis,        // (9, D)
    const float* __restrict__ hemi_norm_w,  // (C, D, vox)
    const float* __restrict__ sig_s_open,   // (C, vox)
    float* __restrict__ x_in,               // (C, 14, vox)
    int D, int C, int vox, float phase_g
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (c >= C) return;

    __shared__ float sh_basis[NUM_SH][64];
    if (D <= 64) {
        for (int i = threadIdx.x; i < NUM_SH * D; i += blockDim.x) {
            sh_basis[i / D][i % D] = basis[i];
        }
    }
    __syncthreads();
    if (p >= vox) return;

    double rms = sqrt(rms_sq[c] / (double)(D * vox));
    float inv_rms = (rms > 1e-12) ? (float)(1.0 / rms) : 0.0f;
    float inv_d = 1.0f / (float)D;

    float harm[NUM_SH];
    #pragma unroll
    for (int m = 0; m < NUM_SH; ++m) harm[m] = 0.0f;
    float wb = 0.0f;

    for (int d = 0; d < D; ++d) {
        float vn = v[(d * C + c) * vox + p] * inv_rms;
        wb = fmaf(vn, hemi_norm_w[(c * D + d) * vox + p], wb);
        if (D <= 64) {
            #pragma unroll
            for (int m = 0; m < NUM_SH; ++m) {
                harm[m] = fmaf(vn, sh_basis[m][d], harm[m]);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < NUM_SH; ++m) {
                harm[m] = fmaf(vn, basis[m * D + d], harm[m]);
            }
        }
    }

    int base = (c * (NUM_SH + 5)) * vox + p;
    #pragma unroll
    for (int m = 0; m < NUM_SH; ++m) {
        harm[m] *= inv_d;
        x_in[base + m * vox] = harm[m];
    }
    float sig = sig_s_open[c * vox + p];
    x_in[base + (NUM_SH + 0) * vox] = wb;
    x_in[base + (NUM_SH + 1) * vox] = harm[0] * sig;
    x_in[base + (NUM_SH + 2) * vox] = phase_g * harm[1] * sig;
    x_in[base + (NUM_SH + 3) * vox] = phase_g * harm[2] * sig;
    x_in[base + (NUM_SH + 4) * vox] = phase_g * harm[3] * sig;
}

// Unified shared-memory tiled 3x3x3 conv supporting:
//   Block: (16, 8, 2) = 256 threads; Tile: 2x8x16 output -> 4x10x18x2 SMEM halo = 5.76 KB (+ wt 1.7 KB)
//   mode_in = 0: direct inp_a (C_a, Z_out, H_out, W_out)
//   mode_in = 1: avg_pool3d(2) of inp_a (C_a, 2*Z_out, 2*H_out, 2*W_out)
//   mode_in = 2: concat(trilinear_align_false(inp_a), inp_b)
extern "C" __global__ void conv3x3x3_fused_kernel(
    const float* __restrict__ inp_a,
    const float* __restrict__ inp_b,
    const float* __restrict__ weight,   // (out_ch, in_tot, 27)
    const float* __restrict__ bias,     // optional
    const float* __restrict__ gate_in,  // optional
    float* __restrict__ out,            // (C_batch, out_ch, Z_out, H_out, W_out)
    float* __restrict__ gate_out,       // optional
    int C_batch, int C_a, int C_b, int out_ch,
    int Z_a, int H_a, int W_a,
    int Z_out, int H_out, int W_out,
    int mode_in, int act_mode, int has_bias, int has_gate, int write_out, int write_gate
) {
    int ntz = (Z_out + 1) >> 1;
    int nty = (H_out + 7) >> 3;
    int oc_groups = (out_ch + MAX_OUT_CHUNK - 1) / MAX_OUT_CHUNK;

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..7
    int tz = threadIdx.z; // 0..1
    int tid = (tz * 8 + ty) * 16 + tx; // 0..255

    int bx = blockIdx.x;
    int by_z = blockIdx.y;
    int ty_blk = by_z % nty;
    int tz_blk = by_z / nty;
    if (tz_blk >= ntz) return;

    int bc_oc = blockIdx.z;
    int c_b = bc_oc / oc_groups;
    int oc0 = (bc_oc % oc_groups) * MAX_OUT_CHUNK;
    if (c_b >= C_batch) return;

    int x = bx * 16 + tx;
    int y = ty_blk * 8 + ty;
    int z = tz_blk * 2 + tz;

    int in_tot = C_a + ((mode_in == 2) ? C_b : 0);
    int hw_a = H_a * W_a;
    int vox_a = Z_a * hw_a;
    int hw_out = H_out * W_out;
    int vox_out = Z_out * hw_out;

    __shared__ float tile[2][4][10][18];
    __shared__ float wt[MAX_OUT_CHUNK][2][27];
    float acc[MAX_OUT_CHUNK];
    #pragma unroll
    for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
        int oc = oc0 + k;
        acc[k] = (has_bias && oc < out_ch) ? bias[oc] : 0.0f;
    }

    float scale_z = (mode_in == 2) ? ((float)Z_a / (float)Z_out) : 1.0f;
    float scale_y = (mode_in == 2) ? ((float)H_a / (float)H_out) : 1.0f;
    float scale_x = (mode_in == 2) ? ((float)W_a / (float)W_out) : 1.0f;

    int base_z0 = tz_blk * 2 - 1;
    int base_y0 = ty_blk * 8 - 1;
    int base_x0 = bx * 16 - 1;

    for (int ic_base = 0; ic_base < in_tot; ic_base += 2) {
        int chunk = min(2, in_tot - ic_base);
        int w_elems = MAX_OUT_CHUNK * chunk * 27;
        for (int s = tid; s < w_elems; s += 256) {
            int k = s / (chunk * 27);
            int rem = s % (chunk * 27);
            int ci = rem / 27;
            int kp = rem % 27;
            int oc = oc0 + k;
            int ic = ic_base + ci;
            wt[k][ci][kp] = (oc < out_ch) ? weight[(oc * in_tot + ic) * 27 + kp] : 0.0f;
        }
        // 4 * 10 * 18 = 720 halo voxels
        for (int s = tid; s < 720; s += 256) {
            int lz = s / 180;
            int rem = s % 180;
            int ly = rem / 18;
            int lx = rem % 18;
            int gz = base_z0 + lz;
            int gy = base_y0 + ly;
            int gx = base_x0 + lx;
            bool in_b = (gz >= 0 && gz < Z_out && gy >= 0 && gy < H_out && gx >= 0 && gx < W_out);

            for (int ci = 0; ci < chunk; ++ci) {
                int ic = ic_base + ci;
                float v = 0.0f;
                if (in_b) {
                    if (mode_in == 0) {
                        v = inp_a[(c_b * C_a + ic) * vox_a + (gz * H_a + gy) * W_a + gx];
                    } else if (mode_in == 1) {
                        const float* src = inp_a + (c_b * C_a + ic) * vox_a;
                        int z0 = gz * 2, y0 = gy * 2, x0 = gx * 2;
                        v = 0.125f * (
                            src[z0 * hw_a + y0 * W_a + x0] + src[z0 * hw_a + y0 * W_a + x0 + 1] +
                            src[z0 * hw_a + (y0 + 1) * W_a + x0] + src[z0 * hw_a + (y0 + 1) * W_a + x0 + 1] +
                            src[(z0 + 1) * hw_a + y0 * W_a + x0] + src[(z0 + 1) * hw_a + y0 * W_a + x0 + 1] +
                            src[(z0 + 1) * hw_a + (y0 + 1) * W_a + x0] + src[(z0 + 1) * hw_a + (y0 + 1) * W_a + x0 + 1]
                        );
                    } else {
                        if (ic < C_a) {
                            const float* src = inp_a + (c_b * C_a + ic) * vox_a;
                            float sz = fminf(fmaxf(((float)gz + 0.5f) * scale_z - 0.5f, 0.0f), (float)(Z_a - 1));
                            float sy = fminf(fmaxf(((float)gy + 0.5f) * scale_y - 0.5f, 0.0f), (float)(H_a - 1));
                            float sx = fminf(fmaxf(((float)gx + 0.5f) * scale_x - 0.5f, 0.0f), (float)(W_a - 1));
                            int z0 = (int)floorf(sz), y0 = (int)floorf(sy), x0 = (int)floorf(sx);
                            int z1 = min(z0 + 1, Z_a - 1), y1 = min(y0 + 1, H_a - 1), x1 = min(x0 + 1, W_a - 1);
                            float fdz = sz - (float)z0, fdy = sy - (float)y0, fdx = sx - (float)x0;
                            float c00 = src[z0 * hw_a + y0 * W_a + x0] + (src[z0 * hw_a + y0 * W_a + x1] - src[z0 * hw_a + y0 * W_a + x0]) * fdx;
                            float c01 = src[z0 * hw_a + y1 * W_a + x0] + (src[z0 * hw_a + y1 * W_a + x1] - src[z0 * hw_a + y1 * W_a + x0]) * fdx;
                            float c0 = c00 + (c01 - c00) * fdy;
                            float c10 = src[z1 * hw_a + y0 * W_a + x0] + (src[z1 * hw_a + y0 * W_a + x1] - src[z1 * hw_a + y0 * W_a + x0]) * fdx;
                            float c11 = src[z1 * hw_a + y1 * W_a + x0] + (src[z1 * hw_a + y1 * W_a + x1] - src[z1 * hw_a + y1 * W_a + x0]) * fdx;
                            float c1 = c10 + (c11 - c10) * fdy;
                            v = c0 + (c1 - c0) * fdz;
                        } else {
                            int ib = ic - C_a;
                            v = inp_b[(c_b * C_b + ib) * vox_out + gz * hw_out + gy * W_out + gx];
                        }
                    }
                }
                tile[ci][lz][ly][lx] = v;
            }
        }
        __syncthreads();

        if (x < W_out && y < H_out && z < Z_out) {
            for (int ci = 0; ci < chunk; ++ci) {
                #pragma unroll
                for (int kz = 0; kz < 3; ++kz) {
                    float a0 = tile[ci][tz + kz][ty + 0][tx + 0], a1 = tile[ci][tz + kz][ty + 0][tx + 1], a2 = tile[ci][tz + kz][ty + 0][tx + 2];
                    float b0 = tile[ci][tz + kz][ty + 1][tx + 0], b1 = tile[ci][tz + kz][ty + 1][tx + 1], b2 = tile[ci][tz + kz][ty + 1][tx + 2];
                    float c0 = tile[ci][tz + kz][ty + 2][tx + 0], c1 = tile[ci][tz + kz][ty + 2][tx + 1], c2 = tile[ci][tz + kz][ty + 2][tx + 2];
                    int ko = kz * 9;
                    #pragma unroll
                    for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
                        acc[k] = fmaf(wt[k][ci][ko + 0], a0, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 1], a1, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 2], a2, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 3], b0, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 4], b1, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 5], b2, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 6], c0, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 7], c1, acc[k]);
                        acc[k] = fmaf(wt[k][ci][ko + 8], c2, acc[k]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (x < W_out && y < H_out && z < Z_out) {
        int p = z * hw_out + y * W_out + x;
        #pragma unroll
        for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
            int oc = oc0 + k;
            if (oc < out_ch) {
                int dst_idx = (c_b * out_ch + oc) * vox_out + p;
                float val = acc[k];
                if (has_gate) val *= gate_in[dst_idx];
                if (act_mode == 1) val = silu_f(val);
                else if (act_mode == 2) val = odd_act_f(val);
                if (write_out) out[dst_idx] = val;
                if (write_gate) gate_out[dst_idx] = 2.0f * sigmoid_f(val);
            }
        }
    }
}

extern "C" __global__ void opt_pool_and_gdir_3d_kernel(
    const float* __restrict__ o0,         // (C, w0, vox)
    const float* __restrict__ o2,         // (C, w2, vox2)
    const float* __restrict__ opt_gdir_w, // (w0)
    float opt_gdir_b,
    float* __restrict__ g_dir,            // (C, vox)
    float* __restrict__ opt_pool,         // (C, w2)
    int C, int w0, int w2, int vox, int vox2
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (c >= C) return;

    if (tid < vox) {
        float acc = opt_gdir_b;
        for (int k = 0; k < w0; ++k) {
            acc += opt_gdir_w[k] * o0[(c * w0 + k) * vox + tid];
        }
        g_dir[c * vox + tid] = 0.5f * tanhf(acc);
    }

    if (tid < w2) {
        float sum = 0.0f;
        const float* src = o2 + (c * w2 + tid) * vox2;
        for (int p = 0; p < vox2; ++p) sum += src[p];
        opt_pool[c * w2 + tid] = sum / (float)vox2;
    }
}

// =========================================================================
// Shared-memory 3D Radix-2 FFT (pow2 vox2 <= 4096 -> up to 64^3!) + general DFT
// =========================================================================

// Ultra-clean explicit axis-specific 3D SMEM FFT helpers (zero index ambiguity!)
__device__ void smem_fft3d_x(float2* buf, int Z, int H, int W, int sign, int tid, int bdim) {
    int log2w = __ffs(W) - 1;
    int ZH = Z * H;
    int vox = ZH * W;
    for (int idx = tid; idx < vox; idx += bdim) {
        int r = idx / W;
        int x = idx % W;
        int xr = (int)bitrev_u((unsigned int)x, log2w);
        if (x < xr) {
            float2 t = buf[r * W + x];
            buf[r * W + x] = buf[r * W + xr];
            buf[r * W + xr] = t;
        }
    }
    __syncthreads();
    int half_tot = ZH * (W >> 1);
    for (int len = 2; len <= W; len <<= 1) {
        int half = len >> 1;
        float ang_step = (float)sign * 6.283185307179586f / (float)len;
        for (int b = tid; b < half_tot; b += bdim) {
            int row = b / (W >> 1);
            int in_row = b % (W >> 1);
            int grp = in_row / half;
            int k = in_row % half;
            int i0 = row * W + grp * len + k;
            int i1 = i0 + half;
            float s, c;
            __sincosf(ang_step * (float)k, &s, &c);
            float2 u = buf[i0];
            float2 v = c_mul(buf[i1], make_float2(c, s));
            buf[i0] = make_float2(u.x + v.x, u.y + v.y);
            buf[i1] = make_float2(u.x - v.x, u.y - v.y);
        }
        __syncthreads();
    }
}

__device__ void smem_fft3d_y(float2* buf, int Z, int H, int W, int sign, int tid, int bdim) {
    int log2h = __ffs(H) - 1;
    int HW = H * W;
    int vox = Z * HW;
    for (int idx = tid; idx < vox; idx += bdim) {
        int z = idx / HW;
        int rem = idx % HW;
        int y = rem / W;
        int x = rem % W;
        int yr = (int)bitrev_u((unsigned int)y, log2h);
        if (y < yr) {
            float2 t = buf[z * HW + y * W + x];
            buf[z * HW + y * W + x] = buf[z * HW + yr * W + x];
            buf[z * HW + yr * W + x] = t;
        }
    }
    __syncthreads();
    int half_h = H >> 1;
    int half_tot = Z * half_h * W;
    for (int len = 2; len <= H; len <<= 1) {
        int half = len >> 1;
        float ang_step = (float)sign * 6.283185307179586f / (float)len;
        for (int b = tid; b < half_tot; b += bdim) {
            int z = b / (half_h * W);
            int rem = b % (half_h * W);
            int hy = rem / W;
            int x = rem % W;
            int grp = hy / half;
            int k = hy % half;
            int i0 = z * HW + (grp * len + k) * W + x;
            int i1 = i0 + half * W;
            float s, c;
            __sincosf(ang_step * (float)k, &s, &c);
            float2 u = buf[i0];
            float2 v = c_mul(buf[i1], make_float2(c, s));
            buf[i0] = make_float2(u.x + v.x, u.y + v.y);
            buf[i1] = make_float2(u.x - v.x, u.y - v.y);
        }
        __syncthreads();
    }
}

__device__ void smem_fft3d_z(float2* buf, int Z, int H, int W, int sign, int tid, int bdim) {
    int log2z = __ffs(Z) - 1;
    int HW = H * W;
    int vox = Z * HW;
    for (int idx = tid; idx < vox; idx += bdim) {
        int z = idx / HW;
        int p = idx % HW;
        int zr = (int)bitrev_u((unsigned int)z, log2z);
        if (z < zr) {
            float2 t = buf[z * HW + p];
            buf[z * HW + p] = buf[zr * HW + p];
            buf[zr * HW + p] = t;
        }
    }
    __syncthreads();
    int half_z = Z >> 1;
    int half_tot = half_z * HW;
    for (int len = 2; len <= Z; len <<= 1) {
        int half = len >> 1;
        float ang_step = (float)sign * 6.283185307179586f / (float)len;
        for (int b = tid; b < half_tot; b += bdim) {
            int hz = b / HW;
            int p = b % HW;
            int grp = hz / half;
            int k = hz % half;
            int i0 = (grp * len + k) * HW + p;
            int i1 = i0 + half * HW;
            float s, c;
            __sincosf(ang_step * (float)k, &s, &c);
            float2 u = buf[i0];
            float2 v = c_mul(buf[i1], make_float2(c, s));
            buf[i0] = make_float2(u.x + v.x, u.y + v.y);
            buf[i1] = make_float2(u.x - v.x, u.y - v.y);
        }
        __syncthreads();
    }
}

__device__ __inline__ void decode_mode_3d(
    int mi, int Z2, int H2, int m1, int m2, int m3,
    int* out_gz, int* out_gy, int* out_kx
) {
    int m123 = m1 * m2 * m3;
    int blk = mi / m123;
    int rem = mi % m123;
    int kz = rem / (m2 * m3);
    int r2 = rem % (m2 * m3);
    int ky = r2 / m3;
    int kx = r2 % m3;
    int z_blk = blk & 1;
    int y_blk = blk >> 1;
    *out_gz = z_blk ? (Z2 - m1 + kz) : kz;
    *out_gy = y_blk ? (H2 - m2 + ky) : ky;
    *out_kx = kx;
}

extern "C" __global__ void rfft3_extract_modes_kernel(
    const float* __restrict__ e2,     // (C_batch, w2, Z2, H2, W2)
    float* __restrict__ modes_in,     // (C_batch, 4*m1*m2*m3, w2, 2)
    int C_batch, int w2, int Z2, int H2, int W2, int m1, int m2, int m3
) {
    int c_ic = blockIdx.x;
    if (c_ic >= C_batch * w2) return;
    int c_b = c_ic / w2;
    int ic = c_ic % w2;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int HW2 = H2 * W2;
    int vox2 = Z2 * HW2;
    float norm = rsqrtf((float)vox2);
    int n_modes = 4 * m1 * m2 * m3;

    bool pow2 = ((Z2 & (Z2 - 1)) == 0) && ((H2 & (H2 - 1)) == 0) && ((W2 & (W2 - 1)) == 0) && vox2 <= 4096;
    if (pow2) {
        extern __shared__ float2 buf[];
        const float* src = e2 + c_ic * vox2;
        for (int idx = tid; idx < vox2; idx += bdim) {
            buf[idx] = make_float2(src[idx], 0.0f);
        }
        __syncthreads();
        smem_fft3d_x(buf, Z2, H2, W2, -1, tid, bdim);
        smem_fft3d_y(buf, Z2, H2, W2, -1, tid, bdim);
        smem_fft3d_z(buf, Z2, H2, W2, -1, tid, bdim);

        for (int mi = tid; mi < n_modes; mi += bdim) {
            int gz, gy, kx;
            decode_mode_3d(mi, Z2, H2, m1, m2, m3, &gz, &gy, &kx);
            float2 val = buf[(gz * H2 + gy) * W2 + kx];
            int dst = ((c_b * n_modes + mi) * w2 + ic) * 2;
            modes_in[dst + 0] = val.x * norm;
            modes_in[dst + 1] = val.y * norm;
        }
    } else {
        const float* src = e2 + c_ic * vox2;
        for (int mi = tid; mi < n_modes; mi += bdim) {
            int gz, gy, kx;
            decode_mode_3d(mi, Z2, H2, m1, m2, m3, &gz, &gy, &kx);
            float az = -6.283185307179586f * (float)gz / (float)Z2;
            float ay = -6.283185307179586f * (float)gy / (float)H2;
            float ax = -6.283185307179586f * (float)kx / (float)W2;
            float re = 0.0f, im = 0.0f;
            for (int z = 0; z < Z2; ++z) {
                for (int y = 0; y < H2; ++y) {
                    for (int x = 0; x < W2; ++x) {
                        float s, c;
                        __sincosf(az * (float)z + ay * (float)y + ax * (float)x, &s, &c);
                        float v = src[(z * H2 + y) * W2 + x];
                        re = fmaf(v, c, re);
                        im = fmaf(v, s, im);
                    }
                }
            }
            int dst = ((c_b * n_modes + mi) * w2 + ic) * 2;
            modes_in[dst + 0] = re * norm;
            modes_in[dst + 1] = im * norm;
        }
    }
}

extern "C" __global__ void spectral_mode_3d_matmul_kernel(
    const float* __restrict__ modes_in, // (C_batch, 4*m1*m2*m3, w2, 2)
    const float* __restrict__ fno_w,    // (4, m_orig, m_orig, m_orig, w2, w2, 2)
    float* __restrict__ modes_out,      // (C_batch, 4*m1*m2*m3, w2, 2)
    int C_batch, int w2, int m_orig, int m1, int m2, int m3
) {
    int oc = threadIdx.x;
    int mi = blockIdx.x;
    int c_b = blockIdx.y;
    int n_modes = 4 * m1 * m2 * m3;
    if (mi >= n_modes || c_b >= C_batch || oc >= w2) return;

    int m123 = m1 * m2 * m3;
    int blk = mi / m123;
    int rem = mi % m123;
    int kz = rem / (m2 * m3);
    int r2 = rem % (m2 * m3);
    int ky = r2 / m3;
    int kx = r2 % m3;

    int w_base = (((((blk * m_orig + kz) * m_orig + ky) * m_orig + kx) * w2 * w2)) * 2;
    int in_base = ((c_b * n_modes + mi) * w2) * 2;

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    for (int ic = 0; ic < w2; ++ic) {
        float x_re = modes_in[in_base + ic * 2 + 0];
        float x_im = modes_in[in_base + ic * 2 + 1];
        int w_idx = w_base + (ic * w2 + oc) * 2;
        float wr = fno_w[w_idx + 0];
        float wi = fno_w[w_idx + 1];
        acc_re += x_re * wr - x_im * wi;
        acc_im += x_re * wi + x_im * wr;
    }
    int out_idx = ((c_b * n_modes + mi) * w2 + oc) * 2;
    modes_out[out_idx + 0] = acc_re;
    modes_out[out_idx + 1] = acc_im;
}

extern "C" __global__ void irfft3_from_modes_res_odd_kernel(
    const float* __restrict__ modes_out, // (C_batch, 4*m1*m2*m3, w2, 2)
    const float* __restrict__ e2,        // (C_batch, w2, Z2, H2, W2)
    const float* __restrict__ w_e2,      // (w2, w2)
    float* __restrict__ b2,              // (C_batch, w2, Z2, H2, W2)
    int C_batch, int w2, int Z2, int H2, int W2, int m1, int m2, int m3
) {
    int c_oc = blockIdx.x;
    if (c_oc >= C_batch * w2) return;
    int c_b = c_oc / w2;
    int oc = c_oc % w2;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int HW2 = H2 * W2;
    int vox2 = Z2 * HW2;
    int n_modes = 4 * m1 * m2 * m3;
    float norm = rsqrtf((float)vox2);

    bool pow2 = ((Z2 & (Z2 - 1)) == 0) && ((H2 & (H2 - 1)) == 0) && ((W2 & (W2 - 1)) == 0) && vox2 <= 4096;
    if (pow2) {
        extern __shared__ float2 buf[];
        for (int idx = tid; idx < vox2; idx += bdim) {
            buf[idx] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        for (int mi = tid; mi < n_modes; mi += bdim) {
            int gz, gy, kx;
            decode_mode_3d(mi, Z2, H2, m1, m2, m3, &gz, &gy, &kx);
            int src = ((c_b * n_modes + mi) * w2 + oc) * 2;
            float2 v = make_float2(modes_out[src + 0], modes_out[src + 1]);
            buf[(gz * H2 + gy) * W2 + kx] = v;
            if (kx > 0 && kx < W2 - kx) {
                int cz = (gz == 0) ? 0 : (Z2 - gz);
                int cy = (gy == 0) ? 0 : (H2 - gy);
                int cx = W2 - kx;
                buf[(cz * H2 + cy) * W2 + cx] = make_float2(v.x, -v.y);
            }
        }
        __syncthreads();

        smem_fft3d_x(buf, Z2, H2, W2, +1, tid, bdim);
        smem_fft3d_y(buf, Z2, H2, W2, +1, tid, bdim);
        smem_fft3d_z(buf, Z2, H2, W2, +1, tid, bdim);

        const float* e2_c = e2 + (c_b * w2) * vox2;
        const float* w_row = w_e2 + oc * w2;
        float* dst = b2 + c_oc * vox2;
        for (int idx = tid; idx < vox2; idx += bdim) {
            float val = buf[idx].x * norm;
            for (int ic = 0; ic < w2; ++ic) {
                val += w_row[ic] * e2_c[ic * vox2 + idx];
            }
            dst[idx] = odd_act_f(val);
        }
    } else {
        const float* e2_c = e2 + (c_b * w2) * vox2;
        const float* w_row = w_e2 + oc * w2;
        float* dst = b2 + c_oc * vox2;
        int wh = W2 / 2 + 1;
        for (int idx = tid; idx < vox2; idx += bdim) {
            int z = idx / HW2;
            int rem = idx % HW2;
            int y = rem / W2;
            int x = rem % W2;
            float acc = 0.0f;
            for (int mi = 0; mi < n_modes; ++mi) {
                int gz, gy, kx;
                decode_mode_3d(mi, Z2, H2, m1, m2, m3, &gz, &gy, &kx);
                int src = ((c_b * n_modes + mi) * w2 + oc) * 2;
                float vr = modes_out[src + 0];
                float vi = modes_out[src + 1];
                float ang = 6.283185307179586f * (
                    (float)(gz * z) / (float)Z2 + (float)(gy * y) / (float)H2 + (float)(kx * x) / (float)W2
                );
                float s, c;
                __sincosf(ang, &s, &c);
                float term = vr * c - vi * s;
                if (kx > 0 && kx < W2 - kx && kx < wh) {
                    acc += 2.0f * term;
                } else {
                    acc += term;
                }
            }
            float val = acc * norm;
            for (int ic = 0; ic < w2; ++ic) {
                val += w_row[ic] * e2_c[ic * vox2 + idx];
            }
            dst[idx] = odd_act_f(val);
        }
    }
}

extern "C" __global__ void harm_out_and_u_energy_3d_kernel(
    const float* __restrict__ u,          // (C, w0, vox)
    const float* __restrict__ harm_out_w, // (9, w0)
    float* __restrict__ out_harm,         // (C, 9, vox)
    double* __restrict__ u_energy,        // (C, w0) zeroed before launch
    int C, int w0, int vox
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (c >= C) return;

    int tid = threadIdx.x;
    bool active = (p < vox);
    float u_vals[32];
    __shared__ float warp_e[8][32];
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int k = 0; k < w0; ++k) {
        float uv = active ? u[(c * w0 + k) * vox + p] : 0.0f;
        u_vals[k] = uv;
        float e = warp_reduce_sum_f(uv * uv);
        if (lane == 0) warp_e[wid][k] = e;
    }
    __syncthreads();
    if (wid == 0 && lane < w0) {
        float bsum = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 8; ++widx) bsum += warp_e[widx][lane];
        if (bsum != 0.0f) atomicAdd(&u_energy[c * w0 + lane], (double)bsum);
    }

    if (active) {
        for (int m = 0; m < NUM_SH; ++m) {
            float acc = 0.0f;
            for (int k = 0; k < w0; ++k) {
                acc += harm_out_w[m * w0 + k] * u_vals[k];
            }
            out_harm[(c * NUM_SH + m) * vox + p] = acc;
        }
    }
}

extern "C" __global__ void out_dir_scale_add_3d_kernel(
    const float* __restrict__ v,            // (D, C, vox)
    const float* __restrict__ out_harm,     // (C, 9, vox)
    const float* __restrict__ basis,        // (9, D)
    const float* __restrict__ g_dir,        // (C, vox)
    const float* __restrict__ scale_tot,    // (C)
    const float* __restrict__ scale_mult,   // (C)
    float* __restrict__ z_out,              // (D, C, vox)
    int D, int C, int vox, int add_v
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (c >= C) return;

    __shared__ float sh_basis[NUM_SH][64];
    if (D <= 64) {
        for (int i = threadIdx.x; i < NUM_SH * D; i += blockDim.x) {
            sh_basis[i / D][i % D] = basis[i];
        }
    }
    __syncthreads();
    if (p >= vox) return;

    float st = scale_tot[c];
    float sm = scale_mult[c];
    float gd = g_dir[c * vox + p] * sm;

    float h_reg[NUM_SH];
    #pragma unroll
    for (int m = 0; m < NUM_SH; ++m) {
        h_reg[m] = out_harm[(c * NUM_SH + m) * vox + p] * st;
    }

    for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        if (D <= 64) {
            #pragma unroll
            for (int m = 0; m < NUM_SH; ++m) {
                acc = fmaf(h_reg[m], sh_basis[m][d], acc);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < NUM_SH; ++m) {
                acc = fmaf(h_reg[m], basis[m * D + d], acc);
            }
        }
        int idx = (d * C + c) * vox + p;
        float v_val = v[idx];
        float delta = acc + gd * v_val;
        z_out[idx] = add_v ? (v_val + delta) : delta;
    }
}
