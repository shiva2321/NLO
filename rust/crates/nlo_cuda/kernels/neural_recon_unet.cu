// Fast Compact Offline-Trained 3-Scale Neural Reconstructor U-Net (exp_024 Option 3)
// Architecture: 12 -> 32 -> 48 U-Net (74,204 FP32 params, matches PyTorch OfflineGenUNet bit-compatibly)
// Uses SMEM-cached weight tiles (8 outputs/block, 2x fewer global s_in reads) + fused Conv1x1/UpConcat kernels!
//
// Weight Flat Layout (each layer = [weight(C_out * C_in * K * K), bias(C_out)]):
//   0     : stem  24->12 k=1 (300)
//   300   : e0    12->12 k=3 (1,308)
//   1608  : e1_0  12->32 k=3 (3,488)
//   5096  : e1_1  32->32 k=3 (9,248)
//   14344 : b_0   32->48 k=3 (13,872)
//   28216 : b_1   48->48 k=3 d=2 (20,784)
//   49000 : b_2   48->32 k=3 (13,856)
//   62856 : dec1_0 64->32 k=1 (2,080)
//   64936 : dec1_1 32->24 k=3 (6,936)
//   71872 : dec0_0 36->16 k=1 (592)
//   72464 : dec0_1 16->12 k=3 (1,740)
//   74204 : TOTAL

#define UNET_IN_CH 24
#define UNET_OUT_CH 12
#define UNET_TOTAL_PARAMS 74204

__inline__ __device__ float unet_softplus(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ unsigned int unet_lin_to_srgb_u8(float x) {
    float c = x / (1.0f + x);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(fmaxf(c, 0.0f), 1.0f / 2.4f) - 0.055f);
    int b = (int)(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
    return (unsigned int)b;
}

extern "C" __global__ void unet_init_random_weights_kernel(float* __restrict__ w, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= UNET_TOTAL_PARAMS) return;
    unsigned long long z = seed ^ ((unsigned long long)(i + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = (float)((z >> 11) & ((1ULL << 24) - 1)) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
    w[i] = u * 0.05f;
}

extern "C" __global__ void unet_pack_input_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ gi_diff,
    const float4* __restrict__ gi_spec,
    const float*  __restrict__ probe_mask,
    const float4* __restrict__ prev_diff,
    const float4* __restrict__ prev_spec,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float* __restrict__ out_nchw,   // [24, H, W]
    int W, int H, int has_prev, int blind_zero
) {
    int pix = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int HW = W * H;
    if (pix >= HW) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        for (int c = 0; c < UNET_IN_CH; ++c) out_nchw[c * HW + pix] = 0.0f;
        return;
    }

    float4 nr = g_norm_r[pix];
    float4 sa = g_spec_alb[pix];
    unsigned int mid = g_mat_id[pix];
    float4 dd = direct_diff[pix];
    float4 ds = direct_spec[pix];
    float4 gd = gi_diff[pix];
    float4 gs = gi_spec[pix];
    float pm = (probe_mask != nullptr) ? probe_mask[pix] : gd.w;

    float pd0 = 0.0f, pd1 = 0.0f, pd2 = 0.0f, psl = 0.0f, p_ok = 0.0f;
    if (has_prev) {
        int x = pix % W, y = pix / W;
        float2 mv = g_motion[pix];
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 ptq = g_pos_t_prev[qpix];
            float4 nrq = g_norm_r_prev[qpix];
            float nd_t = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (ptq.w > 0.0f && g_mat_id_prev[qpix] == mid && nd_t > 0.88f &&
                fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f) < 0.08f) {
                float4 p4d = prev_diff[qpix];
                float4 p4s = prev_spec[qpix];
                pd0 = log1pf(fmaxf(p4d.x, 0.0f));
                pd1 = log1pf(fmaxf(p4d.y, 0.0f));
                pd2 = log1pf(fmaxf(p4d.z, 0.0f));
                float sl = 0.2126f * fmaxf(p4s.x, 0.0f) + 0.7152f * fmaxf(p4s.y, 0.0f) + 0.0722f * fmaxf(p4s.z, 0.0f);
                psl = log1pf(sl);
                p_ok = 1.0f;
            }
        }
    }

    if (blind_zero) {
        for (int c = 0; c < 12; ++c) out_nchw[c * HW + pix] = 0.0f;
    } else {
        out_nchw[0 * HW + pix] = log1pf(fmaxf(dd.x, 0.0f));
        out_nchw[1 * HW + pix] = log1pf(fmaxf(dd.y, 0.0f));
        out_nchw[2 * HW + pix] = log1pf(fmaxf(dd.z, 0.0f));
        out_nchw[3 * HW + pix] = log1pf(fmaxf(ds.x, 0.0f));
        out_nchw[4 * HW + pix] = log1pf(fmaxf(ds.y, 0.0f));
        out_nchw[5 * HW + pix] = log1pf(fmaxf(ds.z, 0.0f));
        out_nchw[6 * HW + pix] = log1pf(fmaxf(gd.x, 0.0f));
        out_nchw[7 * HW + pix] = log1pf(fmaxf(gd.y, 0.0f));
        out_nchw[8 * HW + pix] = log1pf(fmaxf(gd.z, 0.0f));
        out_nchw[9 * HW + pix] = log1pf(fmaxf(gs.x, 0.0f));
        out_nchw[10 * HW + pix] = log1pf(fmaxf(gs.y, 0.0f));
        out_nchw[11 * HW + pix] = log1pf(fmaxf(gs.z, 0.0f));
    }

    out_nchw[12 * HW + pix] = nr.x;
    out_nchw[13 * HW + pix] = nr.y;
    out_nchw[14 * HW + pix] = nr.z;
    out_nchw[15 * HW + pix] = fminf(log1pf(pt.w) * 0.25f, 2.5f);
    out_nchw[16 * HW + pix] = nr.w;
    out_nchw[17 * HW + pix] = sa.w;
    out_nchw[18 * HW + pix] = blind_zero ? 0.0f : pm;
    out_nchw[19 * HW + pix] = blind_zero ? 0.0f : pd0;
    out_nchw[20 * HW + pix] = blind_zero ? 0.0f : pd1;
    out_nchw[21 * HW + pix] = blind_zero ? 0.0f : pd2;
    out_nchw[22 * HW + pix] = blind_zero ? 0.0f : psl;
    out_nchw[23 * HW + pix] = blind_zero ? 0.0f : p_ok;
}

// Fast 1x1 Stem Conv + ReLU (writes C_out <= 16 channels per pixel from cached SMEM weights)
extern "C" __global__ void unet_conv1x1_nchw_kernel(
    const float* __restrict__ inp,      // [C_in, H, W]
    const float* __restrict__ weight,   // [C_out, C_in]
    const float* __restrict__ bias,     // [C_out]
    float* __restrict__ out,            // [C_out, H, W]
    int C_in, int C_out, int HW, int use_relu
) {
    __shared__ float s_w[16 * 32];
    __shared__ float s_b[16];
    int tid = (int)threadIdx.x;
    for (int i = tid; i < C_out * C_in; i += blockDim.x) s_w[i] = weight[i];
    if (tid < C_out) s_b[tid] = bias[tid];
    __syncthreads();

    int pix = (int)blockIdx.x * (int)blockDim.x + tid;
    if (pix >= HW) return;

    float acc[16];
    for (int co = 0; co < C_out; ++co) acc[co] = s_b[co];
    for (int ci = 0; ci < C_in; ++ci) {
        float x = __ldg(&inp[ci * HW + pix]);
        for (int co = 0; co < C_out; ++co) acc[co] = fmaf(x, s_w[co * C_in + ci], acc[co]);
    }
    for (int co = 0; co < C_out; ++co) {
        float v = use_relu ? fmaxf(acc[co], 0.0f) : acc[co];
        out[co * HW + pix] = v;
    }
}

// Fast SMEM-Tiled NCHW Conv3x3 computing 8 output channels per block + SMEM weight tile!
// Grid: (ceil(W/16), ceil(H/16), ceil(C_out/8)), Block: (16, 16, 1)
extern "C" __global__ void unet_conv3x3_nchw_kernel(
    const float* __restrict__ inp,      // [C_in, H, W]
    const float* __restrict__ weight,   // [C_out, C_in, 3, 3]
    const float* __restrict__ bias,     // [C_out]
    float* __restrict__ out,            // [C_out, H, W]
    int C_in, int C_out, int H, int W, int dilation, int use_relu
) {
    __shared__ float s_in[8][20 * 20];  // 12.8 KB
    __shared__ float s_w[8][8][9];      // 2.3 KB (15.1 KB total -> 3 blocks/SM on sm_86)

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int x = (int)blockIdx.x * 16 + tx;
    int y = (int)blockIdx.y * 16 + ty;
    int co_base = (int)blockIdx.z * 8;
    int tid = ty * 16 + tx;
    int HW = W * H;

    float acc[8];
    #pragma unroll
    for (int oc = 0; oc < 8; ++oc) {
        int co = co_base + oc;
        acc[oc] = (co < C_out) ? bias[co] : 0.0f;
    }

    int pad = dilation;
    int tile_w = 16 + 2 * pad;
    int tile_area = tile_w * tile_w;
    int bx0 = (int)blockIdx.x * 16 - pad;
    int by0 = (int)blockIdx.y * 16 - pad;

    for (int ci_base = 0; ci_base < C_in; ci_base += 8) {
        int ch_chunk = min(8, C_in - ci_base);
        // Cooperatively load input tile (up to 8 channels) + 8x8x9 filter weights into SMEM
        for (int p = tid; p < tile_area; p += 256) {
            int sy = p / tile_w;
            int sx = p - sy * tile_w;
            int gx = bx0 + sx;
            int gy = by0 + sy;
            bool in_b = (gx >= 0 && gx < W && gy >= 0 && gy < H);
            int g_off = gy * W + gx;
            for (int dc = 0; dc < ch_chunk; ++dc) {
                s_in[dc][p] = in_b ? __ldg(&inp[(ci_base + dc) * HW + g_off]) : 0.0f;
            }
        }
        int w_tot = 8 * ch_chunk * 9;
        for (int wi = tid; wi < w_tot; wi += 256) {
            int oc = wi / (ch_chunk * 9);
            int rem = wi - oc * (ch_chunk * 9);
            int dc = rem / 9;
            int k = rem - dc * 9;
            int co = co_base + oc;
            s_w[oc][dc][k] = (co < C_out) ? __ldg(&weight[(co * C_in + (ci_base + dc)) * 9 + k]) : 0.0f;
        }
        __syncthreads();

        if (x < W && y < H) {
            int cx = tx + pad;
            int cy = ty + pad;
            for (int dc = 0; dc < ch_chunk; ++dc) {
                int p00 = (cy - dilation) * tile_w + (cx - dilation);
                int p01 = p00 + dilation;
                int p02 = p01 + dilation;
                int p10 = cy * tile_w + (cx - dilation);
                int p11 = p10 + dilation;
                int p12 = p11 + dilation;
                int p20 = (cy + dilation) * tile_w + (cx - dilation);
                int p21 = p20 + dilation;
                int p22 = p21 + dilation;

                float v0 = s_in[dc][p00], v1 = s_in[dc][p01], v2 = s_in[dc][p02];
                float v3 = s_in[dc][p10], v4 = s_in[dc][p11], v5 = s_in[dc][p12];
                float v6 = s_in[dc][p20], v7 = s_in[dc][p21], v8 = s_in[dc][p22];

                #pragma unroll
                for (int oc = 0; oc < 8; ++oc) {
                    const float* kw = s_w[oc][dc];
                    float a = acc[oc];
                    a = fmaf(v0, kw[0], a); a = fmaf(v1, kw[1], a); a = fmaf(v2, kw[2], a);
                    a = fmaf(v3, kw[3], a); a = fmaf(v4, kw[4], a); a = fmaf(v5, kw[5], a);
                    a = fmaf(v6, kw[6], a); a = fmaf(v7, kw[7], a); a = fmaf(v8, kw[8], a);
                    acc[oc] = a;
                }
            }
        }
        __syncthreads();
    }

    if (x < W && y < H) {
        int g_off = y * W + x;
        #pragma unroll
        for (int oc = 0; oc < 8; ++oc) {
            int co = co_base + oc;
            if (co < C_out) {
                float v = use_relu ? fmaxf(acc[oc], 0.0f) : acc[oc];
                out[co * HW + g_off] = v;
            }
        }
    }
}

extern "C" __global__ void unet_avgpool2x2_nchw_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int C, int H_in, int W_in
) {
    int x = (int)blockIdx.x * 16 + (int)threadIdx.x;
    int y = (int)blockIdx.y * 16 + (int)threadIdx.y;
    int c = (int)blockIdx.z;
    int W_out = W_in >> 1, H_out = H_in >> 1;
    if (x >= W_out || y >= H_out || c >= C) return;

    const float* src = inp + c * (H_in * W_in);
    int x2 = x * 2, y2 = y * 2;
    float s = src[y2 * W_in + x2] + src[y2 * W_in + x2 + 1]
            + src[(y2 + 1) * W_in + x2] + src[(y2 + 1) * W_in + x2 + 1];
    out[c * (H_out * W_out) + y * W_out + x] = 0.25f * s;
}

extern "C" __global__ void unet_upconcat_conv1x1_relu_kernel(
    const float* __restrict__ low,     // [C_low, H/2, W/2]
    const float* __restrict__ skip,    // [C_skip, H, W]
    const float* __restrict__ weight,  // [C_out, C_low + C_skip]
    const float* __restrict__ bias,    // [C_out]
    float* __restrict__ out,           // [C_out, H, W]
    int C_low, int C_skip, int C_out, int H, int W
) {
    __shared__ float s_w[8 * 96];
    __shared__ float s_b[8];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 16 + tx;
    int co_base = (int)blockIdx.z * 8;
    int C_tot = C_low + C_skip;

    for (int wi = tid; wi < 8 * C_tot; wi += 256) {
        int oc = wi / C_tot;
        int c = wi - oc * C_tot;
        int co = co_base + oc;
        s_w[wi] = (co < C_out) ? weight[co * C_tot + c] : 0.0f;
    }
    if (tid < 8) {
        int co = co_base + tid;
        s_b[tid] = (co < C_out) ? bias[co] : 0.0f;
    }
    __syncthreads();

    int x = (int)blockIdx.x * 16 + tx;
    int y = (int)blockIdx.y * 16 + ty;
    if (x >= W || y >= H) return;

    int HW = W * H;
    int W_low = W >> 1, H_low = H >> 1;
    int HW_low = W_low * H_low;
    int lx = min(x >> 1, W_low - 1);
    int ly = min(y >> 1, H_low - 1);
    int l_off = ly * W_low + lx;
    int g_off = y * W + x;

    float acc[8];
    #pragma unroll
    for (int oc = 0; oc < 8; ++oc) acc[oc] = s_b[oc];

    for (int c = 0; c < C_low; ++c) {
        float v = __ldg(&low[c * HW_low + l_off]);
        #pragma unroll
        for (int oc = 0; oc < 8; ++oc) acc[oc] = fmaf(v, s_w[oc * C_tot + c], acc[oc]);
    }
    for (int c = 0; c < C_skip; ++c) {
        float v = __ldg(&skip[c * HW + g_off]);
        #pragma unroll
        for (int oc = 0; oc < 8; ++oc) acc[oc] = fmaf(v, s_w[oc * C_tot + (C_low + c)], acc[oc]);
    }

    #pragma unroll
    for (int oc = 0; oc < 8; ++oc) {
        int co = co_base + oc;
        if (co < C_out) out[co * HW + g_off] = fmaxf(acc[oc], 0.0f);
    }
}

extern "C" __global__ void unet_decode_composite_kernel(
    const float* __restrict__ unet_out,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    float4* __restrict__ out_diff_curr,
    float4* __restrict__ out_spec_curr,
    float*  __restrict__ out_hdr_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure
) {
    int pix = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int HW = W * H;
    if (pix >= HW) return;

    float4 pt = g_pos_t[pix];
    float4 em = g_emit[pix];
    float r = em.x, g = em.y, b = em.z;

    if (pt.w < 0.0f) {
        out_diff_curr[pix] = make_float4(0, 0, 0, 0);
        out_spec_curr[pix] = make_float4(0, 0, 0, 0);
        r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
        out_hdr_rgb[pix * 3 + 0] = r;
        out_hdr_rgb[pix * 3 + 1] = g;
        out_hdr_rgb[pix * 3 + 2] = b;
        if (out_rgba8 != nullptr) {
            out_rgba8[pix] = unet_lin_to_srgb_u8(r * exposure) |
                (unet_lin_to_srgb_u8(g * exposure) << 8) |
                (unet_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
        }
        return;
    }

    float dd0 = expm1f(unet_softplus(unet_out[0 * HW + pix]));
    float dd1 = expm1f(unet_softplus(unet_out[1 * HW + pix]));
    float dd2 = expm1f(unet_softplus(unet_out[2 * HW + pix]));
    float ds0 = expm1f(unet_softplus(unet_out[3 * HW + pix]));
    float ds1 = expm1f(unet_softplus(unet_out[4 * HW + pix]));
    float ds2 = expm1f(unet_softplus(unet_out[5 * HW + pix]));
    float gd0 = expm1f(unet_softplus(unet_out[6 * HW + pix]));
    float gd1 = expm1f(unet_softplus(unet_out[7 * HW + pix]));
    float gd2 = expm1f(unet_softplus(unet_out[8 * HW + pix]));
    float gs0 = expm1f(unet_softplus(unet_out[9 * HW + pix]));
    float gs1 = expm1f(unet_softplus(unet_out[10 * HW + pix]));
    float gs2 = expm1f(unet_softplus(unet_out[11 * HW + pix]));

    float fd0 = dd0 + gd0, fd1 = dd1 + gd1, fd2 = dd2 + gd2;
    float fs0 = ds0 + gs0, fs1 = ds1 + gs1, fs2 = ds2 + gs2;

    out_diff_curr[pix] = make_float4(fd0, fd1, fd2, 1.0f);
    out_spec_curr[pix] = make_float4(fs0, fs1, fs2, 1.0f);

    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    float wd = da.w, sf = sa.w;
    float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
    float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);

    r += fd0 * dk0 + fs0 * sk0;
    g += fd1 * dk1 + fs1 * sk1;
    b += fd2 * dk2 + fs2 * sk2;
    if (vol_shaft != nullptr) {
        float4 vv = vol_shaft[pix];
        r += fmaxf(vv.x, 0.0f);
        g += fmaxf(vv.y, 0.0f);
        b += fmaxf(vv.z, 0.0f);
    }
    r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;

    out_hdr_rgb[pix * 3 + 0] = r;
    out_hdr_rgb[pix * 3 + 1] = g;
    out_hdr_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        out_rgba8[pix] = unet_lin_to_srgb_u8(r * exposure) |
            (unet_lin_to_srgb_u8(g * exposure) << 8) |
            (unet_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
    }
}

extern "C" __global__ void unet_pack_aux_meta_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    float* __restrict__ out_aux10,
    int W, int H
) {
    int pix = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int HW = W * H;
    if (pix >= HW) return;

    float4 pt = g_pos_t[pix];
    float4 em = g_emit[pix];
    float4 vv = (vol_shaft != nullptr) ? vol_shaft[pix] : make_float4(0, 0, 0, 0);

    if (pt.w < 0.0f) {
        for (int c = 0; c < 6; ++c) out_aux10[c * HW + pix] = 0.0f;
        out_aux10[6 * HW + pix] = fmaxf(em.x, 0.0f);
        out_aux10[7 * HW + pix] = fmaxf(em.y, 0.0f);
        out_aux10[8 * HW + pix] = fmaxf(em.z, 0.0f);
        out_aux10[9 * HW + pix] = 0.0f;
        return;
    }

    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    float wd = da.w, sf = sa.w;
    out_aux10[0 * HW + pix] = fmaxf(da.x * wd, 0.03f);
    out_aux10[1 * HW + pix] = fmaxf(da.y * wd, 0.03f);
    out_aux10[2 * HW + pix] = fmaxf(da.z * wd, 0.03f);
    out_aux10[3 * HW + pix] = fmaxf(sa.x * sf, 0.03f);
    out_aux10[4 * HW + pix] = fmaxf(sa.y * sf, 0.03f);
    out_aux10[5 * HW + pix] = fmaxf(sa.z * sf, 0.03f);
    out_aux10[6 * HW + pix] = fmaxf(em.x + fmaxf(vv.x, 0.0f), 0.0f);
    out_aux10[7 * HW + pix] = fmaxf(em.y + fmaxf(vv.y, 0.0f), 0.0f);
    out_aux10[8 * HW + pix] = fmaxf(em.z + fmaxf(vv.z, 0.0f), 0.0f);
    out_aux10[9 * HW + pix] = 1.0f;
}
