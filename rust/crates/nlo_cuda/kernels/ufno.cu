// Ultra-fast zero-allocation fused U-FNO preconditioner CUDA kernels

#define NUM_HARM 15
#define MAX_C 4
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

__inline__ __device__ double warp_reduce_sum_d(double val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    return val;
}

extern "C" __global__ void channel_rms_sq_kernel(
    const float* __restrict__ v,     // (D, C, H, W)
    double* __restrict__ out_sq,     // (C) zeroed before launch
    int D, int C, int HW
) {
    int c = blockIdx.y;
    if (c >= C) return;

    __shared__ double smem[32];
    double sum = 0.0;
    int total = D * HW;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += blockDim.x * gridDim.x) {
        int d = idx / HW;
        int p = idx % HW;
        double val = (double)v[(d * C + c) * HW + p];
        sum += val * val;
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum = warp_reduce_sum_d(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) sum = warp_reduce_sum_d(sum);
    if (threadIdx.x == 0 && sum != 0.0) atomicAdd(&out_sq[c], sum);
}

extern "C" __global__ void harm_proj_norm_kernel(
    const float* __restrict__ v,            // (D, C, H, W)
    const double* __restrict__ rms_sq,      // (C)
    const float* __restrict__ basis,        // (15, D)
    const float* __restrict__ hemi_norm_w,  // (C, D, H, W)
    const float* __restrict__ sig_s_open,   // (C, H, W)
    float* __restrict__ x_in,               // (C, 19, H, W)
    int D, int C, int H, int W, float phase_g
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    if (c >= C) return;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ float sh_basis[NUM_HARM][64];
    if (D <= 64) {
        for (int i = tid; i < NUM_HARM * D; i += 256) {
            sh_basis[i / D][i % D] = basis[i];
        }
    }
    __syncthreads();
    if (x >= W || y >= H) return;

    int HW = H * W;
    int p = y * W + x;
    double rms = sqrt(rms_sq[c] / (double)(D * HW));
    float inv_rms = (rms > 1e-12) ? (float)(1.0 / rms) : 0.0f;
    float inv_d = 1.0f / (float)D;

    float harm[NUM_HARM];
    #pragma unroll
    for (int m = 0; m < NUM_HARM; ++m) harm[m] = 0.0f;
    float wb = 0.0f;

    for (int d = 0; d < D; ++d) {
        float vn = v[(d * C + c) * HW + p] * inv_rms;
        wb = fmaf(vn, hemi_norm_w[(c * D + d) * HW + p], wb);
        if (D <= 64) {
            #pragma unroll
            for (int m = 0; m < NUM_HARM; ++m) {
                harm[m] = fmaf(vn, sh_basis[m][d], harm[m]);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < NUM_HARM; ++m) {
                harm[m] = fmaf(vn, basis[m * D + d], harm[m]);
            }
        }
    }

    int base = (c * (NUM_HARM + 4)) * HW + p;
    #pragma unroll
    for (int m = 0; m < NUM_HARM; ++m) {
        harm[m] *= inv_d;
        x_in[base + m * HW] = harm[m];
    }
    float sig = sig_s_open[c * HW + p];
    x_in[base + (NUM_HARM + 0) * HW] = wb;
    x_in[base + (NUM_HARM + 1) * HW] = harm[0] * sig;
    x_in[base + (NUM_HARM + 2) * HW] = phase_g * harm[1] * sig;
    x_in[base + (NUM_HARM + 3) * HW] = phase_g * harm[2] * sig;
}

// Unified shared-memory tiled 3x3 conv supporting:
//   mode_in = 0: direct inp_a (C_a channels, H_out x W_out)
//   mode_in = 1: avg_pool2d(2) of inp_a (C_a channels, 2*H_out x 2*W_out)
//   mode_in = 2: concat(bilinear_align_false(inp_a, C_a, H_a, W_a), inp_b (C_b, H_out, W_out))
//   act_mode = 0 (linear), 1 (silu + bias), 2 (odd_act after optional * gate)
//   write_gate = 1 -> gate_out = 2*sigmoid(val)
extern "C" __global__ void conv3x3_fused_kernel(
    const float* __restrict__ inp_a,
    const float* __restrict__ inp_b,   // used only if mode_in == 2
    const float* __restrict__ weight,  // (out_ch, in_tot, 3, 3)
    const float* __restrict__ bias,    // optional (nullptr if none)
    const float* __restrict__ gate_in, // optional multiplicative gate (nullptr if none)
    float* __restrict__ out,           // (C_batch, out_ch, H_out, W_out)
    float* __restrict__ gate_out,      // optional (nullptr if none)
    int C_batch, int C_a, int C_b, int out_ch,
    int H_a, int W_a, int H_out, int W_out,
    int mode_in, int act_mode, int has_bias, int has_gate, int write_out, int write_gate
) {
    int oc_groups = (out_ch + MAX_OUT_CHUNK - 1) / MAX_OUT_CHUNK;
    int bc_oc = blockIdx.z;
    int c_b = bc_oc / oc_groups;
    int oc0 = (bc_oc % oc_groups) * MAX_OUT_CHUNK;
    if (c_b >= C_batch) return;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * 16 + tx;
    int y = blockIdx.y * 16 + ty;
    int tid = ty * 16 + tx;

    int in_tot = C_a + ((mode_in == 2) ? C_b : 0);
    int hw_out = H_out * W_out;
    int hw_a = H_a * W_a;
    int hw_b = hw_out;

    __shared__ float tile[4][18][18];
    __shared__ float wt[MAX_OUT_CHUNK][4][9];
    float acc[MAX_OUT_CHUNK];
    #pragma unroll
    for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
        int oc = oc0 + k;
        acc[k] = (has_bias && oc < out_ch) ? bias[oc] : 0.0f;
    }

    float scale_y = (mode_in == 2) ? ((float)H_a / (float)H_out) : 1.0f;
    float scale_x = (mode_in == 2) ? ((float)W_a / (float)W_out) : 1.0f;

    int base_x0 = blockIdx.x * 16 - 1;
    int base_y0 = blockIdx.y * 16 - 1;

    for (int ic_base = 0; ic_base < in_tot; ic_base += 4) {
        int chunk = min(4, in_tot - ic_base);
        int w_elems = MAX_OUT_CHUNK * chunk * 9;
        for (int s = tid; s < w_elems; s += 256) {
            int k = s / (chunk * 9);
            int rem = s % (chunk * 9);
            int ci = rem / 9;
            int kp = rem % 9;
            int oc = oc0 + k;
            int ic = ic_base + ci;
            wt[k][ci][kp] = (oc < out_ch) ? weight[(oc * in_tot + ic) * 9 + kp] : 0.0f;
        }
        for (int s = tid; s < 324; s += 256) {
            int ly = s / 18;
            int lx = s % 18;
            int gy = base_y0 + ly;
            int gx = base_x0 + lx;
            bool in_bounds = (gy >= 0 && gy < H_out && gx >= 0 && gx < W_out);

            for (int ci = 0; ci < chunk; ++ci) {
                int ic = ic_base + ci;
                float v = 0.0f;
                if (in_bounds) {
                    if (mode_in == 0) {
                        v = inp_a[(c_b * C_a + ic) * hw_a + gy * W_a + gx];
                    } else if (mode_in == 1) {
                        const float* src = inp_a + (c_b * C_a + ic) * hw_a;
                        int y0 = gy * 2;
                        int x0 = gx * 2;
                        v = 0.25f * (src[y0 * W_a + x0] + src[y0 * W_a + x0 + 1] +
                                     src[(y0 + 1) * W_a + x0] + src[(y0 + 1) * W_a + x0 + 1]);
                    } else {
                        if (ic < C_a) {
                            const float* src = inp_a + (c_b * C_a + ic) * hw_a;
                            float sy = fminf(fmaxf(((float)gy + 0.5f) * scale_y - 0.5f, 0.0f), (float)(H_a - 1));
                            float sx = fminf(fmaxf(((float)gx + 0.5f) * scale_x - 0.5f, 0.0f), (float)(W_a - 1));
                            int y0 = (int)floorf(sy);
                            int x0 = (int)floorf(sx);
                            int y1 = min(y0 + 1, H_a - 1);
                            int x1 = min(x0 + 1, W_a - 1);
                            float dy = sy - (float)y0;
                            float dx = sx - (float)x0;
                            float v00 = src[y0 * W_a + x0];
                            float v01 = src[y0 * W_a + x1];
                            float v10 = src[y1 * W_a + x0];
                            float v11 = src[y1 * W_a + x1];
                            float top = v00 + (v01 - v00) * dx;
                            float bot = v10 + (v11 - v10) * dx;
                            v = top * (1.0f - dy) + bot * dy;
                        } else {
                            int ib = ic - C_a;
                            v = inp_b[(c_b * C_b + ib) * hw_b + gy * W_out + gx];
                        }
                    }
                }
                tile[ci][ly][lx] = v;
            }
        }
        __syncthreads();

        if (x < W_out && y < H_out) {
            for (int ci = 0; ci < chunk; ++ci) {
                float p00 = tile[ci][ty + 0][tx + 0], p01 = tile[ci][ty + 0][tx + 1], p02 = tile[ci][ty + 0][tx + 2];
                float p10 = tile[ci][ty + 1][tx + 0], p11 = tile[ci][ty + 1][tx + 1], p12 = tile[ci][ty + 1][tx + 2];
                float p20 = tile[ci][ty + 2][tx + 0], p21 = tile[ci][ty + 2][tx + 1], p22 = tile[ci][ty + 2][tx + 2];
                #pragma unroll
                for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
                    acc[k] = fmaf(wt[k][ci][0], p00, acc[k]);
                    acc[k] = fmaf(wt[k][ci][1], p01, acc[k]);
                    acc[k] = fmaf(wt[k][ci][2], p02, acc[k]);
                    acc[k] = fmaf(wt[k][ci][3], p10, acc[k]);
                    acc[k] = fmaf(wt[k][ci][4], p11, acc[k]);
                    acc[k] = fmaf(wt[k][ci][5], p12, acc[k]);
                    acc[k] = fmaf(wt[k][ci][6], p20, acc[k]);
                    acc[k] = fmaf(wt[k][ci][7], p21, acc[k]);
                    acc[k] = fmaf(wt[k][ci][8], p22, acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (x < W_out && y < H_out) {
        int p = y * W_out + x;
        #pragma unroll
        for (int k = 0; k < MAX_OUT_CHUNK; ++k) {
            int oc = oc0 + k;
            if (oc < out_ch) {
                int dst_idx = (c_b * out_ch + oc) * hw_out + p;
                float val = acc[k];
                if (has_gate) val *= gate_in[dst_idx];
                if (act_mode == 1) val = silu_f(val);
                else if (act_mode == 2) val = odd_act_f(val);
                if (write_out) out[dst_idx] = val;
                if (write_gate) {
                    gate_out[dst_idx] = 2.0f * sigmoid_f(val);
                }
            }
        }
    }
}

extern "C" __global__ void opt_pool_and_gdir_kernel(
    const float* __restrict__ o0,         // (C, w0, H, W)
    const float* __restrict__ o2,         // (C, w2, H2, W2)
    const float* __restrict__ opt_gdir_w, // (w0)
    float opt_gdir_b,
    float* __restrict__ g_dir,            // (C, H, W)
    float* __restrict__ opt_pool,         // (C, w2)
    int C, int w0, int w2, int HW, int HW2
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (c >= C) return;

    if (tid < HW) {
        float acc = opt_gdir_b;
        for (int k = 0; k < w0; ++k) {
            acc += opt_gdir_w[k] * o0[(c * w0 + k) * HW + tid];
        }
        g_dir[c * HW + tid] = 0.5f * tanhf(acc);
    }

    if (tid < w2) {
        float sum = 0.0f;
        const float* src = o2 + (c * w2 + tid) * HW2;
        for (int p = 0; p < HW2; ++p) sum += src[p];
        opt_pool[c * w2 + tid] = sum / (float)HW2;
    }
}

// =========================================================================
// Shared-memory Radix-2 2D FFT / SpectralConv2d (handles pow2 H2, W2 <= 64, plus DFT fallback)
// =========================================================================

__inline__ __device__ float2 c_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__inline__ __device__ int bitrev_u(int v, int log2n) {
    int r = 0;
    for (int i = 0; i < log2n; ++i) {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    return r;
}

__device__ void smem_fft1d_rows(float2* buf, int H, int W, int sign, int tid, int bdim) {
    int log2w = __ffs(W) - 1;
    for (int idx = tid; idx < H * W; idx += bdim) {
        int y = idx / W;
        int x = idx % W;
        int xr = bitrev_u(x, log2w);
        if (x < xr) {
            float2 tmp = buf[y * W + x];
            buf[y * W + x] = buf[y * W + xr];
            buf[y * W + xr] = tmp;
        }
    }
    __syncthreads();

    int half_total = H * (W >> 1);
    for (int len = 2; len <= W; len <<= 1) {
        int half = len >> 1;
        float ang_step = (float)sign * 6.283185307179586f / (float)len;
        for (int b = tid; b < half_total; b += bdim) {
            int y = b / (W >> 1);
            int inner = b % (W >> 1);
            int grp = inner / half;
            int k = inner % half;
            int i0 = y * W + grp * len + k;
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

__device__ void smem_fft1d_cols(float2* buf, int H, int W, int sign, int tid, int bdim) {
    int log2h = __ffs(H) - 1;
    for (int idx = tid; idx < H * W; idx += bdim) {
        int y = idx / W;
        int x = idx % W;
        int yr = bitrev_u(y, log2h);
        if (y < yr) {
            float2 tmp = buf[y * W + x];
            buf[y * W + x] = buf[yr * W + x];
            buf[yr * W + x] = tmp;
        }
    }
    __syncthreads();

    int half_total = (H >> 1) * W;
    for (int len = 2; len <= H; len <<= 1) {
        int half = len >> 1;
        float ang_step = (float)sign * 6.283185307179586f / (float)len;
        for (int b = tid; b < half_total; b += bdim) {
            int inner = b / W;
            int x = b % W;
            int grp = inner / half;
            int k = inner % half;
            int y0 = grp * len + k;
            int y1 = y0 + half;
            float s, c;
            __sincosf(ang_step * (float)k, &s, &c);
            float2 u = buf[y0 * W + x];
            float2 v = c_mul(buf[y1 * W + x], make_float2(c, s));
            buf[y0 * W + x] = make_float2(u.x + v.x, u.y + v.y);
            buf[y1 * W + x] = make_float2(u.x - v.x, u.y - v.y);
        }
        __syncthreads();
    }
}

extern "C" __global__ void rfft2_extract_modes_kernel(
    const float* __restrict__ e2,     // (C_batch, w2, H2, W2)
    float* __restrict__ modes_in,     // (C_batch, 2 * m1 * m2, w2, 2)
    int C_batch, int w2, int H2, int W2, int m1, int m2
) {
    int c_ic = blockIdx.x;
    if (c_ic >= C_batch * w2) return;
    int c_b = c_ic / w2;
    int ic = c_ic % w2;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int HW2 = H2 * W2;
    float norm = rsqrtf((float)HW2);

    bool pow2 = ((H2 & (H2 - 1)) == 0) && ((W2 & (W2 - 1)) == 0) && H2 <= 64 && W2 <= 64;
    if (pow2) {
        extern __shared__ float2 buf[];
        const float* src = e2 + c_ic * HW2;
        for (int idx = tid; idx < HW2; idx += bdim) {
            buf[idx] = make_float2(src[idx], 0.0f);
        }
        __syncthreads();
        smem_fft1d_rows(buf, H2, W2, -1, tid, bdim);
        smem_fft1d_cols(buf, H2, W2, -1, tid, bdim);

        int n_modes = 2 * m1 * m2;
        for (int mi = tid; mi < n_modes; mi += bdim) {
            int blk = mi / (m1 * m2);
            int rem = mi % (m1 * m2);
            int ky = rem / m2;
            int kx = rem % m2;
            int gy = (blk == 0) ? ky : (H2 - m1 + ky);
            float2 val = buf[gy * W2 + kx];
            int dst = ((c_b * n_modes + mi) * w2 + ic) * 2;
            modes_in[dst + 0] = val.x * norm;
            modes_in[dst + 1] = val.y * norm;
        }
    } else {
        const float* src = e2 + c_ic * HW2;
        int n_modes = 2 * m1 * m2;
        for (int mi = tid; mi < n_modes; mi += bdim) {
            int blk = mi / (m1 * m2);
            int rem = mi % (m1 * m2);
            int ky = rem / m2;
            int kx = rem % m2;
            int gy = (blk == 0) ? ky : (H2 - m1 + ky);
            float ay = -6.283185307179586f * (float)gy / (float)H2;
            float ax = -6.283185307179586f * (float)kx / (float)W2;
            float re = 0.0f, im = 0.0f;
            for (int y = 0; y < H2; ++y) {
                for (int x = 0; x < W2; ++x) {
                    float s, c;
                    __sincosf(ay * (float)y + ax * (float)x, &s, &c);
                    float v = src[y * W2 + x];
                    re += v * c;
                    im += v * s;
                }
            }
            int dst = ((c_b * n_modes + mi) * w2 + ic) * 2;
            modes_in[dst + 0] = re * norm;
            modes_in[dst + 1] = im * norm;
        }
    }
}

extern "C" __global__ void spectral_mode_matmul_kernel(
    const float* __restrict__ modes_in, // (C_batch, 2 * m1 * m2, w2, 2)
    const float* __restrict__ fno_w,    // (2, modes_orig, modes_orig, w2, w2, 2)
    float* __restrict__ modes_out,      // (C_batch, 2 * m1 * m2, w2, 2)
    int C_batch, int w2, int modes_orig, int m1, int m2
) {
    int oc = threadIdx.x;
    int mi = blockIdx.x;
    int c_b = blockIdx.y;
    int n_modes = 2 * m1 * m2;
    if (mi >= n_modes || c_b >= C_batch || oc >= w2) return;

    int blk = mi / (m1 * m2);
    int rem = mi % (m1 * m2);
    int ky = rem / m2;
    int kx = rem % m2;

    int w_base = (((blk * modes_orig + ky) * modes_orig + kx) * w2 * w2) * 2;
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

extern "C" __global__ void irfft2_from_modes_res_odd_kernel(
    const float* __restrict__ modes_out, // (C_batch, 2 * m1 * m2, w2, 2)
    const float* __restrict__ e2,        // (C_batch, w2, H2, W2)
    const float* __restrict__ w_e2,      // (w2, w2)
    float* __restrict__ b2,              // (C_batch, w2, H2, W2)
    int C_batch, int w2, int H2, int W2, int m1, int m2
) {
    int c_oc = blockIdx.x;
    if (c_oc >= C_batch * w2) return;
    int c_b = c_oc / w2;
    int oc = c_oc % w2;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int HW2 = H2 * W2;
    int n_modes = 2 * m1 * m2;
    float norm = rsqrtf((float)HW2);

    bool pow2 = ((H2 & (H2 - 1)) == 0) && ((W2 & (W2 - 1)) == 0) && H2 <= 64 && W2 <= 64;
    if (pow2) {
        extern __shared__ float2 buf[];
        for (int idx = tid; idx < HW2; idx += bdim) {
            buf[idx] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        for (int mi = tid; mi < n_modes; mi += bdim) {
            int blk = mi / (m1 * m2);
            int rem = mi % (m1 * m2);
            int ky = rem / m2;
            int kx = rem % m2;
            int gy = (blk == 0) ? ky : (H2 - m1 + ky);
            int src = ((c_b * n_modes + mi) * w2 + oc) * 2;
            float2 v = make_float2(modes_out[src + 0], modes_out[src + 1]);
            buf[gy * W2 + kx] = v;
            if (kx > 0 && kx < W2 - kx) {
                int cy = (gy == 0) ? 0 : (H2 - gy);
                int cx = W2 - kx;
                buf[cy * W2 + cx] = make_float2(v.x, -v.y);
            }
        }
        __syncthreads();

        smem_fft1d_rows(buf, H2, W2, +1, tid, bdim);
        smem_fft1d_cols(buf, H2, W2, +1, tid, bdim);

        const float* e2_c = e2 + (c_b * w2) * HW2;
        const float* w_row = w_e2 + oc * w2;
        float* dst = b2 + c_oc * HW2;
        for (int idx = tid; idx < HW2; idx += bdim) {
            float val = buf[idx].x * norm;
            for (int ic = 0; ic < w2; ++ic) {
                val += w_row[ic] * e2_c[ic * HW2 + idx];
            }
            dst[idx] = odd_act_f(val);
        }
    } else {
        const float* e2_c = e2 + (c_b * w2) * HW2;
        const float* w_row = w_e2 + oc * w2;
        float* dst = b2 + c_oc * HW2;
        int wh = W2 / 2 + 1;
        for (int idx = tid; idx < HW2; idx += bdim) {
            int y = idx / W2;
            int x = idx % W2;
            float acc = 0.0f;
            for (int mi = 0; mi < n_modes; ++mi) {
                int blk = mi / (m1 * m2);
                int rem = mi % (m1 * m2);
                int ky = rem / m2;
                int kx = rem % m2;
                int gy = (blk == 0) ? ky : (H2 - m1 + ky);
                int src = ((c_b * n_modes + mi) * w2 + oc) * 2;
                float vr = modes_out[src + 0];
                float vi = modes_out[src + 1];
                float ang = 6.283185307179586f * ((float)(gy * y) / (float)H2 + (float)(kx * x) / (float)W2);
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
                val += w_row[ic] * e2_c[ic * HW2 + idx];
            }
            dst[idx] = odd_act_f(val);
        }
    }
}

extern "C" __global__ void harm_out_and_u_energy_kernel(
    const float* __restrict__ u,          // (C, w0, H, W)
    const float* __restrict__ harm_out_w, // (15, w0)
    float* __restrict__ out_harm,         // (C, 15, H, W)
    double* __restrict__ u_energy,        // (C, w0) zeroed before launch
    int C, int w0, int H, int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    if (c >= C) return;

    int HW = H * W;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    bool active = (x < W && y < H);
    int p = y * W + x;

    float u_vals[32];
    __shared__ float warp_e[8][32];
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int k = 0; k < w0; ++k) {
        float uv = active ? u[(c * w0 + k) * HW + p] : 0.0f;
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
        for (int m = 0; m < NUM_HARM; ++m) {
            float acc = 0.0f;
            for (int k = 0; k < w0; ++k) {
                acc += harm_out_w[m * w0 + k] * u_vals[k];
            }
            out_harm[(c * NUM_HARM + m) * HW + p] = acc;
        }
    }
}

extern "C" __global__ void scale_mlp_kernel(
    const float* __restrict__ opt_pool,  // (C, w2)
    const double* __restrict__ u_energy, // (C, w0)
    const double* __restrict__ rms_sq,   // (C)
    const float* __restrict__ sc0_w,     // (16, w2 + w0)
    const float* __restrict__ sc0_b,     // (16)
    const float* __restrict__ sc2_w,     // (16)
    float sc2_b,
    float* __restrict__ out_scale_tot,   // (C) = scale_mult * rms
    float* __restrict__ out_scale_mult,  // (C) = scale_mult (for g_dir * v / rms * scale_tot == g_dir * v * scale_mult)
    int C, int D, int w0, int w2, int HW
) {
    int c = blockIdx.x;
    if (c >= C || threadIdx.x != 0) return;

    double rms = sqrt(rms_sq[c] / (double)(D * HW));
    if (rms <= 1e-12) {
        out_scale_tot[c] = 0.0f;
        out_scale_mult[c] = 0.0f;
        return;
    }

    int in_dim = w2 + w0;
    float sc_val = sc2_b;
    double inv_hw = 1.0 / (double)HW;
    for (int j = 0; j < 16; ++j) {
        float acc = sc0_b[j];
        const float* row = sc0_w + j * in_dim;
        for (int k = 0; k < w2; ++k) {
            acc += row[k] * opt_pool[c * w2 + k];
        }
        for (int k = 0; k < w0; ++k) {
            acc += row[w2 + k] * (float)(u_energy[c * w0 + k] * inv_hw);
        }
        sc_val += sc2_w[j] * silu_f(acc);
    }
    float sm = expf(2.0f * tanhf(0.5f * sc_val));
    out_scale_mult[c] = sm;
    out_scale_tot[c] = sm * (float)rms;
}

extern "C" __global__ void out_dir_scale_add_kernel(
    const float* __restrict__ v,            // (D, C, H, W)
    const float* __restrict__ out_harm,     // (C, 15, H, W)
    const float* __restrict__ basis,        // (15, D)
    const float* __restrict__ g_dir,        // (C, H, W)
    const float* __restrict__ scale_tot,    // (C)
    const float* __restrict__ scale_mult,   // (C)
    float* __restrict__ z_out,              // (D, C, H, W)
    int D, int C, int H, int W, int add_v
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    if (c >= C) return;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ float sh_basis[NUM_HARM][64];
    if (D <= 64) {
        for (int i = tid; i < NUM_HARM * D; i += 256) {
            sh_basis[i / D][i % D] = basis[i];
        }
    }
    __syncthreads();
    if (x >= W || y >= H) return;

    int HW = H * W;
    int p = y * W + x;
    float st = scale_tot[c];
    float sm = scale_mult[c];
    float gd = g_dir[c * HW + p] * sm;

    float h_reg[NUM_HARM];
    #pragma unroll
    for (int m = 0; m < NUM_HARM; ++m) {
        h_reg[m] = out_harm[(c * NUM_HARM + m) * HW + p] * st;
    }

    for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        if (D <= 64) {
            #pragma unroll
            for (int m = 0; m < NUM_HARM; ++m) {
                acc = fmaf(h_reg[m], sh_basis[m][d], acc);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < NUM_HARM; ++m) {
                acc = fmaf(h_reg[m], basis[m * D + d], acc);
            }
        }
        int idx = (d * C + c) * HW + p;
        float v_val = v[idx];
        float delta = acc + gd * v_val;
        z_out[idx] = add_v ? (v_val + delta) : delta;
    }
}
