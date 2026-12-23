// FP16 Tensor-Core NHWC PixelUnshuffle Recurrent U-Net (`NeuralReconWMMA`) for `exp_025`.
// Architecture matches `src/nlo/neural_recon_wmma.py` (`NRW_TOTAL_PARAMS = 60,720`):
//   PixelUnshuffle(2) + 16ch recurrent hidden state -> [H/2, W/2, 112] NHWC ->
//   3-scale Depthwise-3x3 + 1x1 WMMA Tensor Core U-Net -> PixelShuffle(2) 8ch + 16ch h_curr.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

#define NRW_TOTAL_PARAMS 61728

__device__ __forceinline__ float nrw_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(x, -20.0f), 20.0f)));
}

__device__ __forceinline__ float nrw_silu(float x) {
    return x * nrw_sigmoid(x);
}

__device__ __forceinline__ float nrw_softplus(float x) {
    return (x > 16.0f) ? x : log1pf(expf(fmaxf(x, -20.0f)));
}

__device__ __forceinline__ float nrw_fast_log1p(float x) {
    return (x > 1e-6f) ? __logf(1.0f + x) : 0.0f;
}

__device__ __forceinline__ unsigned int nrw_lin_to_srgb_u8(float x) {
    float c = fminf(fmaxf(x, 0.0f), 100.0f);
    float tm = (c * (2.51f * c + 0.03f)) / (c * (2.43f * c + 0.59f) + 0.14f);
    tm = fminf(fmaxf(tm, 0.0f), 1.0f);
    float s = (tm <= 0.0031308f) ? (12.92f * tm) : (1.055f * powf(tm, 1.0f / 2.4f) - 0.055f);
    int q = (int)llroundf(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f);
    return (unsigned int)max(0, min(q, 255));
}

// Convert FP32 weights `[C_out, C_in]` row-major -> transposed FP16 `[C_in, C_out]` row-major
extern "C" __global__ void nrw_transpose_pw_to_f16_kernel(
    const float* __restrict__ w_f32, // [C_out, C_in]
    half* __restrict__ wt_f16,       // [C_in, C_out]
    int C_in, int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = C_in * C_out;
    if (idx >= tot) return;
    int ci = idx / C_out;
    int co = idx - ci * C_out;
    wt_f16[ci * C_out + co] = __float2half(w_f32[co * C_in + ci]);
}

extern "C" __global__ void nrw_init_random_weights_kernel(float* __restrict__ w, unsigned long long seed) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= NRW_TOTAL_PARAMS) return;
    unsigned long long z = seed ^ ((unsigned long long)idx * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = (float)((z >> 40) & 0xFFFFFF) / 16777216.0f;
    w[idx] = (u * 2.0f - 1.0f) * 0.04f;
}

// Pack 24-ch pixel features (log1p + geometry) -> PixelUnshuffle(2) + warped 16-ch h_prev -> NHWC half [H2*W2, 112]
// Notice exact PyTorch PixelUnshuffle(2) channel order: ch * 4 + dy * 2 + dx!
// Launch: block = (32, 2, 1), grid = (div_ceil(W2, 32), div_ceil(H2, 2), 1)
extern "C" __global__ void nrw_pack_unshuffle_nhwc_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ spec_or_probe_s,
    const float*  __restrict__ probe_mask,
    const half*   __restrict__ h_prev_nhwc, // [H2*W2, 16]
    half* __restrict__ out_nhwc,            // [H2*W2, 112]
    int*  __restrict__ out_warp_idx,        // nullable [H2*W2] for exact PyTorch BPTT parity
    int W, int H, int has_prev, int blind_zero, int use_nf
) {
    __shared__ alignas(16) half s_tile[64][112]; // 14 KB: 2 warps x 32 tokens x 112 halfs

    int W2 = W >> 1;
    int H2 = H >> 1;
    int tx = (int)threadIdx.x; // 0..31
    int ty = (int)threadIdx.y; // 0..1
    int tid = (ty << 5) | tx;
    int x2_base = (int)blockIdx.x * 32;
    int x2 = x2_base + tx;
    int y2 = (int)blockIdx.y * 2 + ty;

    if (x2 < W2 && y2 < H2) {
        int tok = y2 * W2 + x2;
        half* dst = &s_tile[tid][0];

        if (blind_zero) {
            #pragma unroll
            for (int u = 0; u < 14; ++u) *(uint4*)(dst + u * 8) = make_uint4(0, 0, 0, 0);
            if (out_warp_idx != nullptr) out_warp_idx[tok] = -1;
        } else {
            float acc_mvx = 0.0f, acc_mvy = 0.0f, valid_cnt = 0.0f;
            #pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                int y = y2 * 2 + dy;
                #pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    int x = x2 * 2 + dx;
                    int pix = y * W + x;
                    int sub = (dy << 1) | dx;

                    float4 pt = __ldg(&g_pos_t[pix]);
                    float4 nr = __ldg(&g_norm_r[pix]);
                    float4 dd = __ldg(&direct_diff[pix]);
                    float4 ds = __ldg(&direct_spec[pix]);
                    float4 nd = use_nf ? __ldg(&nn_diff[pix]) : make_float4(0, 0, 0, 0);
                    float4 ns = use_nf ? __ldg(&nn_spec[pix]) : make_float4(0, 0, 0, 0);
                    float pmask = __ldg(&probe_mask[pix]);
                    float4 prd = (pmask > 0.5f) ? __ldg(&probe_diff[pix]) : make_float4(0, 0, 0, 0);
                    float4 prs = __ldg(&spec_or_probe_s[pix]);
                    float has_s = (prs.w > 0.5f) ? 1.0f : 0.0f;

                    dst[0  * 4 + sub] = __float2half(nrw_fast_log1p(dd.x));
                    dst[1  * 4 + sub] = __float2half(nrw_fast_log1p(dd.y));
                    dst[2  * 4 + sub] = __float2half(nrw_fast_log1p(dd.z));
                    dst[3  * 4 + sub] = __float2half(nrw_fast_log1p(ds.x));
                    dst[4  * 4 + sub] = __float2half(nrw_fast_log1p(ds.y));
                    dst[5  * 4 + sub] = __float2half(nrw_fast_log1p(ds.z));
                    dst[6  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.x) : 0.0f);
                    dst[7  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.y) : 0.0f);
                    dst[8  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.z) : 0.0f);
                    dst[9  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.x) : 0.0f);
                    dst[10 * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.y) : 0.0f);
                    dst[11 * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.z) : 0.0f);
                    dst[12 * 4 + sub] = __float2half((pmask > 0.5f) ? nrw_fast_log1p(prd.x) : 0.0f);
                    dst[13 * 4 + sub] = __float2half((pmask > 0.5f) ? nrw_fast_log1p(prd.y) : 0.0f);
                    dst[14 * 4 + sub] = __float2half((pmask > 0.5f) ? nrw_fast_log1p(prd.z) : 0.0f);
                    dst[15 * 4 + sub] = __float2half((has_s > 0.5f) ? nrw_fast_log1p(prs.x) : 0.0f);
                    dst[16 * 4 + sub] = __float2half((has_s > 0.5f) ? nrw_fast_log1p(prs.y) : 0.0f);
                    dst[17 * 4 + sub] = __float2half((has_s > 0.5f) ? nrw_fast_log1p(prs.z) : 0.0f);
                    dst[18 * 4 + sub] = __float2half((pt.w > 0.0f) ? fminf(nrw_fast_log1p(pt.w) * 0.25f, 2.0f) : 0.0f);
                    dst[19 * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.x : 0.0f);
                    dst[20 * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.y : 0.0f);
                    dst[21 * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.z : 0.0f);
                    dst[22 * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.w : 1.0f);
                    dst[23 * 4 + sub] = __float2half(pmask + 2.0f * has_s);

                    if (has_prev && pt.w > 0.0f) {
                        float2 mv = __ldg(&g_motion[pix]);
                        int qx = (int)llroundf((float)x + mv.x);
                        int qy = (int)llroundf((float)y + mv.y);
                        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
                            int qpix = qy * W + qx;
                            float4 ptq = __ldg(&g_pos_t_prev[qpix]);
                            float4 nrq = __ldg(&g_norm_r_prev[qpix]);
                            float ndot = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
                            if (ptq.w > 0.0f && __ldg(&g_mat_id[pix]) == __ldg(&g_mat_id_prev[qpix]) && ndot > 0.88f &&
                                fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f) < 0.08f) {
                                acc_mvx += mv.x;
                                acc_mvy += mv.y;
                                valid_cnt += 1.0f;
                            }
                        }
                    }
                }
            }

            int src_tok = -1;
            if (has_prev && valid_cnt >= 2.0f) {
                int qx2 = (int)llroundf((float)x2 + 0.5f * (acc_mvx / valid_cnt));
                int qy2 = (int)llroundf((float)y2 + 0.5f * (acc_mvy / valid_cnt));
                if (qx2 >= 0 && qx2 < W2 && qy2 >= 0 && qy2 < H2) {
                    src_tok = qy2 * W2 + qx2;
                }
            }
            if (src_tok >= 0) {
                const uint4* src_h = (const uint4*)(h_prev_nhwc + src_tok * 16);
                *(uint4*)(dst + 96) = __ldg(&src_h[0]);
                *(uint4*)(dst + 104) = __ldg(&src_h[1]);
                if (out_warp_idx != nullptr) out_warp_idx[tok] = src_tok;
            } else {
                *(uint4*)(dst + 96) = make_uint4(0, 0, 0, 0);
                *(uint4*)(dst + 104) = make_uint4(0, 0, 0, 0);
                if (out_warp_idx != nullptr) out_warp_idx[tok] = -1;
            }
        }
    }
    __syncthreads();

    if (y2 < H2) {
        int n_row = min(32, W2 - x2_base);
        int tot_u4 = n_row * 14;
        uint4* g_dst = (uint4*)(out_nhwc + (y2 * W2 + x2_base) * 112);
        const uint4* s_src = (const uint4*)(&s_tile[ty * 32][0]);
        for (int u = tx; u < tot_u4; u += 32) {
            g_dst[u] = s_src[u];
        }
    }
}

// Convert NCHW float pix24 [24, H, W] + h_prev [16, H/2, W/2] -> NHWC half [H2*W2, 112] (for PyTorch parity test)
extern "C" __global__ void nrw_pack_nchw_to_nhwc_kernel(
    const float* __restrict__ pix24_nchw,
    const float* __restrict__ h_prev_nchw,
    half* __restrict__ out_nhwc,
    int W, int H
) {
    int x2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y2 = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int W2 = W >> 1;
    int H2 = H >> 1;
    if (x2 >= W2 || y2 >= H2) return;
    int HW = W * H;
    int HW2 = W2 * H2;
    int tok = y2 * W2 + x2;
    half* dst = out_nhwc + tok * 112;
    for (int c = 0; c < 24; ++c) {
        const float* chp = pix24_nchw + c * HW;
        dst[c * 4 + 0] = __float2half(chp[(y2 * 2 + 0) * W + (x2 * 2 + 0)]);
        dst[c * 4 + 1] = __float2half(chp[(y2 * 2 + 0) * W + (x2 * 2 + 1)]);
        dst[c * 4 + 2] = __float2half(chp[(y2 * 2 + 1) * W + (x2 * 2 + 0)]);
        dst[c * 4 + 3] = __float2half(chp[(y2 * 2 + 1) * W + (x2 * 2 + 1)]);
    }
    for (int c = 0; c < 16; ++c) {
        dst[96 + c] = __float2half(h_prev_nchw[c * HW2 + tok]);
    }
}

// Fast FP16 Tensor Core 1x1 pointwise NHWC conv (64 x 64 output tile per block, uint4 vectorized):
// Y[N, C_out] = act(X[N, C_in] @ W_T[C_in, C_out] + bias[C_out]) (+ res[N, C_out])
// Launch: grid = (div_ceil(N_tok, 64), div_ceil(C_out, 64), 1), block = (128, 1, 1) (4 warps)
extern "C" __global__ void __launch_bounds__(128, 4) nrw_pw_wmma_nhwc_kernel(
    const half*  __restrict__ X,       // [N_tok, C_in]
    const half*  __restrict__ W_T,     // [C_in, C_out] row-major
    const float* __restrict__ bias,    // [C_out]
    const half*  __restrict__ res_in,  // nullable [N_tok, C_out]
    half*        __restrict__ Y,       // [N_tok, C_out]
    int N_tok, int C_in, int C_out, int use_silu
) {
    __shared__ alignas(16) half  s_a[64 * 16];    // 2 KB
    __shared__ alignas(16) half  s_b[16 * 64];    // 2 KB
    __shared__ alignas(16) float s_out[64 * 64];  // 16 KB (20 KB total SMEM!)

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int t_blk = (int)blockIdx.x * 64;
    int co_blk = (int)blockIdx.y * 64;
    if (t_blk >= N_tok || co_blk >= C_out) return;
    bool has_c3 = (co_blk + 48) < C_out;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    wmma::fill_fragment(c2, 0.0f);
    if (has_c3) wmma::fill_fragment(c3, 0.0f);

    // Every C_in & C_out in {48, 64, 96, 112, 128} is a multiple of 16 -> uint4 = 8 halfs aligned!
    for (int ci = 0; ci < C_in; ci += 16) {
        // 128 uint4 = 64 * 16 halfs -> 1 uint4 per thread!
        {
            int r = tid >> 1;          // 0..63
            int k8 = (tid & 1) << 3;   // 0 or 8
            int gt = t_blk + r;
            *(uint4*)(s_a + r * 16 + k8) = (gt < N_tok)
                ? __ldg((const uint4*)(X + gt * C_in + ci + k8))
                : make_uint4(0, 0, 0, 0);
        }
        // 128 uint4 = 16 * 64 halfs -> 1 uint4 per thread!
        {
            int k = tid >> 3;          // 0..15
            int co8 = (tid & 7) << 3;  // 0, 8, ..., 56
            int gco = co_blk + co8;
            *(uint4*)(s_b + k * 64 + co8) = (gco < C_out)
                ? __ldg((const uint4*)(W_T + (ci + k) * C_out + gco))
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1, fb2, fb3;
        wmma::load_matrix_sync(fa, s_a + warp_id * 16 * 16, 16);
        wmma::load_matrix_sync(fb0, s_b + 0,  64);
        wmma::load_matrix_sync(fb1, s_b + 16, 64);
        wmma::load_matrix_sync(fb2, s_b + 32, 64);
        wmma::mma_sync(c0, fa, fb0, c0);
        wmma::mma_sync(c1, fa, fb1, c1);
        wmma::mma_sync(c2, fa, fb2, c2);
        if (has_c3) {
            wmma::load_matrix_sync(fb3, s_b + 48, 64);
            wmma::mma_sync(c3, fa, fb3, c3);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(s_out + warp_id * 16 * 64 + 0,  c0, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(s_out + warp_id * 16 * 64 + 16, c1, 64, wmma::mem_row_major);
    wmma::store_matrix_sync(s_out + warp_id * 16 * 64 + 32, c2, 64, wmma::mem_row_major);
    if (has_c3) wmma::store_matrix_sync(s_out + warp_id * 16 * 64 + 48, c3, 64, wmma::mem_row_major);
    __syncthreads();

    // Cooperative uint4 vectorized store (512 uint4s = 4 iterations/thread)
    for (int u = tid; u < 512; u += 128) {
        int r = u >> 3;          // 0..63
        int co8 = (u & 7) << 3;  // 0, 8, ..., 56
        int gt = t_blk + r;
        int gco = co_blk + co8;
        if (gt < N_tok && gco < C_out) {
            float4 b_lo = __ldg((const float4*)(bias + gco));
            float4 b_hi = __ldg((const float4*)(bias + gco + 4));
            const float* so = s_out + r * 64 + co8;
            float v[8] = {
                so[0] + b_lo.x, so[1] + b_lo.y, so[2] + b_lo.z, so[3] + b_lo.w,
                so[4] + b_hi.x, so[5] + b_hi.y, so[6] + b_hi.z, so[7] + b_hi.w
            };
            if (use_silu) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = nrw_silu(v[k]);
            }
            if (res_in != nullptr) {
                uint4 ru = __ldg((const uint4*)(res_in + gt * C_out + gco));
                const half* rh = (const half*)&ru;
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] += __half2float(rh[k]);
            }
            uint4 out_u;
            half2* oh2 = (half2*)&out_u;
            oh2[0] = __floats2half2_rn(v[0], v[1]);
            oh2[1] = __floats2half2_rn(v[2], v[3]);
            oh2[2] = __floats2half2_rn(v[4], v[5]);
            oh2[3] = __floats2half2_rn(v[6], v[7]);
            *(uint4*)(Y + gt * C_out + gco) = out_u;
        }
    }
}

// Fast half2 Horizontal-Reuse NHWC Depthwise 3x3 Conv (4 horizontal pixels per thread)
// Launch: block = (8, 16, 1), grid = (div_ceil(C / 2, 8), div_ceil(H * div_ceil(W, 4), 16), 1)
extern "C" __global__ void nrw_dw3x3_nhwc_kernel(
    const half*  __restrict__ X,     // [H, W, C]
    const float* __restrict__ w,     // [C, 9] row-major
    const float* __restrict__ bias,  // [C]
    half*        __restrict__ Y,     // [H, W, C]
    int H, int W, int C, int dilation
) {
    int c2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; // half2 pair index: 0..C/2-1
    int C2 = C >> 1;
    if (c2 >= C2) return;
    int g4 = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int W4 = (W + 3) >> 2;
    int y = g4 / W4;
    if (y >= H) return;
    int x0 = (g4 - y * W4) << 2;

    int c = c2 << 1;
    const float* w0 = w + c * 9;
    const float* w1 = w + (c + 1) * 9;
    float b0 = __ldg(&bias[c]), b1 = __ldg(&bias[c + 1]);
    float2 acc[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) acc[p] = make_float2(b0, b1);

    const half2* X2 = (const half2*)X;
    half2* Y2 = (half2*)Y;

    if (dilation == 1) {
        // Horizontal sliding reuse for dilation=1: read x0-1 .. x0+4 (6 taps per row instead of 3x4=12!)
        #pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = y + ky;
            if (iy < 0 || iy >= H) continue;
            const half2* row = X2 + iy * W * C2 + c2;
            float2 tap[6];
            #pragma unroll
            for (int t = 0; t < 6; ++t) {
                int ix = x0 - 1 + t;
                tap[t] = (ix >= 0 && ix < W) ? __half22float2(__ldg(&row[ix * C2])) : make_float2(0.0f, 0.0f);
            }
            int ri = (ky + 1) * 3;
            float w00 = __ldg(&w0[ri + 0]), w01 = __ldg(&w0[ri + 1]), w02 = __ldg(&w0[ri + 2]);
            float w10 = __ldg(&w1[ri + 0]), w11 = __ldg(&w1[ri + 1]), w12 = __ldg(&w1[ri + 2]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc[p].x = fmaf(tap[p + 0].x, w00, fmaf(tap[p + 1].x, w01, fmaf(tap[p + 2].x, w02, acc[p].x)));
                acc[p].y = fmaf(tap[p + 0].y, w10, fmaf(tap[p + 1].y, w11, fmaf(tap[p + 2].y, w12, acc[p].y)));
            }
        }
    } else {
        #pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = y + ky * dilation;
            if (iy < 0 || iy >= H) continue;
            const half2* row = X2 + iy * W * C2 + c2;
            int ri = (ky + 1) * 3;
            #pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                float kw0 = __ldg(&w0[ri + kx + 1]);
                float kw1 = __ldg(&w1[ri + kx + 1]);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int ix = x0 + p + kx * dilation;
                    if (ix >= 0 && ix < W) {
                        float2 v = __half22float2(__ldg(&row[ix * C2]));
                        acc[p].x = fmaf(v.x, kw0, acc[p].x);
                        acc[p].y = fmaf(v.y, kw1, acc[p].y);
                    }
                }
            }
        }
    }

    half2* dst = Y2 + (y * W + x0) * C2 + c2;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (x0 + p < W) dst[p * C2] = __floats2half2_rn(acc[p].x, acc[p].y);
    }
}

// Vectorized uint4 (8 halfs) NHWC 2x2 Average Pool
// Launch: block = (8, 16, 1), grid = (div_ceil(C / 8, 8), div_ceil(H2 * W2, 16), 1)
extern "C" __global__ void nrw_avgpool2x2_nhwc_kernel(
    const half* __restrict__ X, // [H, W, C]
    half*       __restrict__ Y, // [H/2, W/2, C]
    int H, int W, int C
) {
    int c8 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int C8 = C >> 3;
    int xy2 = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int H2 = H >> 1, W2 = W >> 1;
    if (c8 >= C8 || xy2 >= H2 * W2) return;
    int y2 = xy2 / W2;
    int x2 = xy2 - y2 * W2;
    int y0 = y2 * 2, x0 = x2 * 2;

    const uint4* Xu = (const uint4*)X;
    uint4 u00 = __ldg(&Xu[(y0 * W + x0) * C8 + c8]);
    uint4 u01 = __ldg(&Xu[(y0 * W + x0 + 1) * C8 + c8]);
    uint4 u10 = __ldg(&Xu[((y0 + 1) * W + x0) * C8 + c8]);
    uint4 u11 = __ldg(&Xu[((y0 + 1) * W + x0 + 1) * C8 + c8]);

    const half2* h00 = (const half2*)&u00;
    const half2* h01 = (const half2*)&u01;
    const half2* h10 = (const half2*)&u10;
    const half2* h11 = (const half2*)&u11;
    uint4 out_u;
    half2* oh = (half2*)&out_u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 a = __half22float2(h00[k]);
        float2 b = __half22float2(h01[k]);
        float2 c = __half22float2(h10[k]);
        float2 d = __half22float2(h11[k]);
        oh[k] = __floats2half2_rn(0.25f * (a.x + b.x + c.x + d.x), 0.25f * (a.y + b.y + c.y + d.y));
    }
    ((uint4*)Y)[xy2 * C8 + c8] = out_u;
}

// Vectorized uint4 (8 halfs) NHWC 2x Nearest Upsample + Skip Concat
// Launch: block = (8, 16, 1), grid = (div_ceil((C_up + C_sk) / 8, 8), div_ceil(H * W, 16), 1)
extern "C" __global__ void nrw_up2x_concat_nhwc_kernel(
    const half* __restrict__ Up,    // [H/2, W/2, C_up]
    const half* __restrict__ Skip,  // [H, W, C_sk]
    half*       __restrict__ Y,     // [H, W, C_up + C_sk]
    int H, int W, int C_up, int C_sk
) {
    int c8 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int Cup8 = C_up >> 3;
    int Ctot8 = (C_up + C_sk) >> 3;
    int xy = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (c8 >= Ctot8 || xy >= H * W) return;
    int y = xy / W;
    int x = xy - y * W;
    uint4 v;
    if (c8 < Cup8) {
        int W2 = W >> 1;
        v = __ldg(&((const uint4*)Up)[((y >> 1) * W2 + (x >> 1)) * Cup8 + c8]);
    } else {
        int Csk8 = C_sk >> 3;
        v = __ldg(&((const uint4*)Skip)[xy * Csk8 + (c8 - Cup8)]);
    }
    ((uint4*)Y)[xy * Ctot8 + c8] = v;
}

// Unpack NHWC head_pw [H2*W2, 48] -> (raw8_nchw [8, H, W], h_curr_nchw [16, H2, W2]) for PyTorch parity test
extern "C" __global__ void nrw_unpack_head_to_nchw_kernel(
    const half* __restrict__ head_nhwc, // [H2*W2, 48]
    float* __restrict__ out_raw8_nchw,  // [8, H, W]
    float* __restrict__ out_h16_nchw,   // [16, H2, W2]
    int W, int H
) {
    int x2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y2 = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int W2 = W >> 1, H2 = H >> 1;
    if (x2 >= W2 || y2 >= H2) return;
    int HW = W * H, HW2 = W2 * H2;
    int tok = y2 * W2 + x2;
    const half* src = head_nhwc + tok * 48;

    for (int oc = 0; oc < 8; ++oc) {
        float* dp = out_raw8_nchw + oc * HW;
        dp[(y2 * 2 + 0) * W + (x2 * 2 + 0)] = __half2float(src[oc * 4 + 0]);
        dp[(y2 * 2 + 0) * W + (x2 * 2 + 1)] = __half2float(src[oc * 4 + 1]);
        dp[(y2 * 2 + 1) * W + (x2 * 2 + 0)] = __half2float(src[oc * 4 + 2]);
        dp[(y2 * 2 + 1) * W + (x2 * 2 + 1)] = __half2float(src[oc * 4 + 3]);
    }
    for (int hc = 0; hc < 16; ++hc) {
        out_h16_nchw[hc * HW2 + tok] = tanhf(__half2float(src[32 + hc]));
    }
}

// Decode PixelShuffle(2) NHWC head_pw [H2*W2, 48] -> Bounded HDR RGB + update h_curr_nhwc [H2*W2, 16]
extern "C" __global__ void nrw_decode_composite_kernel(
    const half*   __restrict__ head_nhwc,  // [H2*W2, 48]
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    half*         __restrict__ h_curr_nhwc, // [H2*W2, 16]
    float*        __restrict__ out_hdr_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, int use_nf, float exposure
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= W || y >= H) return;

    int x2 = x >> 1, y2 = y >> 1;
    int W2 = W >> 1;
    int tok = y2 * W2 + x2;
    const half* src = head_nhwc + tok * 48;

    // One thread per 2x2 cell updates 16-ch tanh hidden state via vectorized uint4 stores
    if ((x & 1) == 0 && (y & 1) == 0) {
        uint4 u0 = __ldg((const uint4*)(src + 32));
        uint4 u1 = __ldg((const uint4*)(src + 40));
        const half* h0 = (const half*)&u0;
        const half* h1 = (const half*)&u1;
        uint4 o0, o1;
        half2* oh0 = (half2*)&o0;
        half2* oh1 = (half2*)&o1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            oh0[k] = __floats2half2_rn(tanhf(__half2float(h0[k * 2])), tanhf(__half2float(h0[k * 2 + 1])));
            oh1[k] = __floats2half2_rn(tanhf(__half2float(h1[k * 2])), tanhf(__half2float(h1[k * 2 + 1])));
        }
        uint4* hd = (uint4*)(h_curr_nhwc + tok * 16);
        hd[0] = o0;
        hd[1] = o1;
    }

    int pix = y * W + x;
    float4 pt = __ldg(&g_pos_t[pix]);
    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;

    if (pt.w >= 0.0f) {
        int sub = ((y & 1) << 1) | (x & 1);
        float raw[8];
        #pragma unroll
        for (int oc = 0; oc < 8; ++oc) {
            raw[oc] = __half2float(src[oc * 4 + sub]);
        }
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);

        float gd = 2.0f * nrw_sigmoid(raw[6]);
        float gs = 2.0f * nrw_sigmoid(raw[7]);
        float4 nd = use_nf ? __ldg(&nn_diff[pix]) : make_float4(0, 0, 0, 0);
        float4 ns = use_nf ? __ldg(&nn_spec[pix]) : make_float4(0, 0, 0, 0);

        float fd0 = expm1f(nrw_softplus(fminf(fmaxf(raw[0], -12.0f), 4.5f))) + fmaxf(nd.x, 0.0f) * gd;
        float fd1 = expm1f(nrw_softplus(fminf(fmaxf(raw[1], -12.0f), 4.5f))) + fmaxf(nd.y, 0.0f) * gd;
        float fd2 = expm1f(nrw_softplus(fminf(fmaxf(raw[2], -12.0f), 4.5f))) + fmaxf(nd.z, 0.0f) * gd;

        float fs0 = expm1f(nrw_softplus(fminf(fmaxf(raw[3], -12.0f), 4.5f))) + fmaxf(ns.x, 0.0f) * gs;
        float fs1 = expm1f(nrw_softplus(fminf(fmaxf(raw[4], -12.0f), 4.5f))) + fmaxf(ns.y, 0.0f) * gs;
        float fs2 = expm1f(nrw_softplus(fminf(fmaxf(raw[5], -12.0f), 4.5f))) + fmaxf(ns.z, 0.0f) * gs;

        r += fd0 * dk0 + fs0 * sk0;
        g += fd1 * dk1 + fs1 * sk1;
        b += fd2 * dk2 + fs2 * sk2;
        if (vol_shaft != nullptr) {
            float4 vv = __ldg(&vol_shaft[pix]);
            r += fmaxf(vv.x, 0.0f);
            g += fmaxf(vv.y, 0.0f);
            b += fmaxf(vv.z, 0.0f);
        }
    }

    r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;

    out_hdr_rgb[pix * 3 + 0] = r;
    out_hdr_rgb[pix * 3 + 1] = g;
    out_hdr_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        out_rgba8[pix] = nrw_lin_to_srgb_u8(r * exposure) |
            (nrw_lin_to_srgb_u8(g * exposure) << 8) |
            (nrw_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
    }
}

// Pack NCHW input [24, H, W] and aux16 [16, H, W] during dataset capture
extern "C" __global__ void nrw_pack_capture_nchw_kernel(
    const half*   __restrict__ unet_nhwc,  // [H2*W2, 112] -> unpack ch 0..95 back to [24, H, W]
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    float* __restrict__ out_pix24_nchw,   // [24, H, W]
    float* __restrict__ out_aux16_nchw,   // [16, H, W]
    int W, int H, int use_nf
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int HW = W * H;
    int tok = (y >> 1) * (W >> 1) + (x >> 1);
    int sub = ((y & 1) << 1) | (x & 1);
    const half* src = unet_nhwc + tok * 112;
    for (int c = 0; c < 24; ++c) {
        out_pix24_nchw[c * HW + pix] = __half2float(src[c * 4 + sub]);
    }

    float4 pt = g_pos_t[pix];
    float surf = (pt.w >= 0.0f) ? 1.0f : 0.0f;
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    float4 em = g_emit[pix];
    float4 vv = (vol_shaft != nullptr) ? vol_shaft[pix] : make_float4(0, 0, 0, 0);
    float4 nd = use_nf ? nn_diff[pix] : make_float4(0, 0, 0, 0);
    float4 ns = use_nf ? nn_spec[pix] : make_float4(0, 0, 0, 0);

    out_aux16_nchw[0  * HW + pix] = fmaxf(da.x * da.w, 0.03f);
    out_aux16_nchw[1  * HW + pix] = fmaxf(da.y * da.w, 0.03f);
    out_aux16_nchw[2  * HW + pix] = fmaxf(da.z * da.w, 0.03f);
    out_aux16_nchw[3  * HW + pix] = fmaxf(sa.x * sa.w, 0.03f);
    out_aux16_nchw[4  * HW + pix] = fmaxf(sa.y * sa.w, 0.03f);
    out_aux16_nchw[5  * HW + pix] = fmaxf(sa.z * sa.w, 0.03f);
    out_aux16_nchw[6  * HW + pix] = fmaxf(em.x, 0.0f) + surf * fmaxf(vv.x, 0.0f);
    out_aux16_nchw[7  * HW + pix] = fmaxf(em.y, 0.0f) + surf * fmaxf(vv.y, 0.0f);
    out_aux16_nchw[8  * HW + pix] = fmaxf(em.z, 0.0f) + surf * fmaxf(vv.z, 0.0f);
    out_aux16_nchw[9  * HW + pix] = surf;
    out_aux16_nchw[10 * HW + pix] = fmaxf(nd.x, 0.0f);
    out_aux16_nchw[11 * HW + pix] = fmaxf(nd.y, 0.0f);
    out_aux16_nchw[12 * HW + pix] = fmaxf(nd.z, 0.0f);
    out_aux16_nchw[13 * HW + pix] = fmaxf(ns.x, 0.0f);
    out_aux16_nchw[14 * HW + pix] = fmaxf(ns.y, 0.0f);
    out_aux16_nchw[15 * HW + pix] = fmaxf(ns.z, 0.0f);
}

// ====================================================================================================
// exp_026 NeuralPT_Res (`gi_mode = 16`): Geometry-Guided Full-Res Residual + 1/9 Plane-Gathered Probes
// ====================================================================================================

extern "C" __global__ void nrw2_pregather_full_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    const float*  __restrict__ probe_mask,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ spec_hist_prev,
    float4* __restrict__ out_probe_gth,
    float4* __restrict__ out_dd_filt,
    float4* __restrict__ out_ds_filt,
    float4* __restrict__ out_spec_cb,
    float4* __restrict__ out_w_up,
    int*    __restrict__ out_warp_full,
    int*    __restrict__ out_spec_warp_full,
    int W, int H, int has_prev, int use_nf,
    float cx, float cy, float cz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float pjx, float pjy
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) {
        out_probe_gth[pix] = make_float4(0, 0, 0, 0);
        out_dd_filt[pix] = make_float4(0, 0, 0, 0);
        out_ds_filt[pix] = make_float4(0, 0, 0, 0);
        out_spec_cb[pix] = make_float4(0, 0, 0, 0);
        out_w_up[pix] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        out_warp_full[pix] = -1;
        out_spec_warp_full[pix] = -1;
        return;
    }

    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);
    float sf = __ldg(&g_spec_alb[pix]).w;

    // 1. Tangent-plane-validated surface temporal warp
    int wf = -1;
    float2 mv = make_float2(0.0f, 0.0f);
    float fx = (float)x, fy = (float)y;
    if (has_prev) {
        mv = __ldg(&g_motion[pix]);
        fx = (float)x + mv.x;
        fy = (float)y + mv.y;
        int qx = (int)llroundf(fx);
        int qy = (int)llroundf(fy);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H && fabsf(mv.x) < 1e4f) {
            int qpix = qy * W + qx;
            float4 ptq = __ldg(&g_pos_t_prev[qpix]);
            if (ptq.w > 0.0f && __ldg(&g_mat_id_prev[qpix]) == mid_c) {
                float4 nrq = __ldg(&g_norm_r_prev[qpix]);
                float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
                float dpx = pt.x - ptq.x, dpy = pt.y - ptq.y, dpz = pt.z - ptq.z;
                float d_plane = fabsf(dpx * nr.x + dpy * nr.y + dpz * nr.z);
                float rel_z = fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f);
                if (nd > 0.88f && d_plane < 0.035f * fmaxf(pt.w, 0.25f) + 0.015f && rel_z < 0.06f) {
                    wf = qpix;
                }
            }
        }
    }
    out_warp_full[pix] = wf;

    // 2. Virtual-hit parallax temporal warp for crisp mirrors & glossy reflections
    int swf = -1;
    if (has_prev) {
        float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
        if (sht > 0.01f && rough < 0.22f) {
            float vx = cx - pt.x, vy = cy - pt.y, vz = cz - pt.z;
            float inv_v = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
            vx *= inv_v; vy *= inv_v; vz *= inv_v;
            float ndv = nr.x * vx + nr.y * vy + nr.z * vz;
            float rdx = 2.0f * ndv * nr.x - vx, rdy = 2.0f * ndv * nr.y - vy, rdz = 2.0f * ndv * nr.z - vz;
            float pxv = pt.x + rdx * sht - pcx, pyv = pt.y + rdy * sht - pcy, pzv = pt.z + rdz * sht - pcz;
            float pz = pxv * pfx_u + pyv * pfy_u + pzv * pfz_u;
            if (pz > 1e-4f) {
                float px_ndc = (pxv * prx_u + pyv * pry_u + pzv * prz_u) * prev_inv_half_w / pz;
                float py_ndc = (pxv * pux_u + pyv * puy_u + pzv * puz_u) * prev_inv_half_h / pz;
                float sfx = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
                float sfy = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
                int sx = (int)llroundf(sfx), sy = (int)llroundf(sfy);
                if (sx >= 0 && sx < W && sy >= 0 && sy < H) {
                    int qpix = sy * W + sx;
                    float4 ptq = __ldg(&g_pos_t_prev[qpix]);
                    float4 nrq = __ldg(&g_norm_r_prev[qpix]);
                    float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
                    if (ptq.w > 0.0f && __ldg(&g_mat_id_prev[qpix]) == mid_c && nd > 0.90f && fabsf(rough - nrq.w) < 0.07f) {
                        swf = qpix;
                    }
                }
            }
        }
        if (swf < 0 && wf >= 0) {
            float4 nrq = __ldg(&g_norm_r_prev[wf]);
            if (fabsf(rough - nrq.w) < 0.07f) swf = wf;
        }
    }
    out_spec_warp_full[pix] = swf;

    float plane_tol_d = fmaxf(0.025f * pt.w, 0.012f);

    // 3. 5x5 tangent-plane-aware sparse probe gather (NO cross-wall / cross-curtain bleed!)
    float3 pg_acc = make_float3(0.0f, 0.0f, 0.0f);
    float pg_wsum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int qy = y + dy;
        if (qy < 0 || qy >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int qx = x + dx;
            if (qx < 0 || qx >= W) continue;
            int qp = qy * W + qx;
            if (__ldg(&probe_mask[qp]) < 0.5f) continue;
            float4 ptq = __ldg(&g_pos_t[qp]);
            if (ptq.w < 0.0f) continue;
            float4 nrq = __ldg(&g_norm_r[qp]);
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wg = expf(-d_plane / plane_tol_d) * powf(nd, 32.0f) * ((__ldg(&g_mat_id[qp]) == mid_c) ? 1.0f : 0.10f);
            float ws = expf(-(float)(dx * dx + dy * dy) / 3.5f);
            float w = wg * ws;
            if (w > 1e-5f) {
                float4 pdq = __ldg(&probe_diff[qp]);
                pg_acc.x += w * fmaxf(pdq.x, 0.0f);
                pg_acc.y += w * fmaxf(pdq.y, 0.0f);
                pg_acc.z += w * fmaxf(pdq.z, 0.0f);
                pg_wsum += w;
            }
        }
    }
    if (pg_wsum > 1e-4f) {
        float inv_pg = 1.0f / pg_wsum;
        out_probe_gth[pix] = make_float4(pg_acc.x * inv_pg, pg_acc.y * inv_pg, pg_acc.z * inv_pg, 1.0f);
    } else if (use_nf) {
        float4 nd0 = __ldg(&nn_diff[pix]);
        out_probe_gth[pix] = make_float4(fmaxf(nd0.x, 0.0f), fmaxf(nd0.y, 0.0f), fmaxf(nd0.z, 0.0f), 0.5f);
    } else {
        out_probe_gth[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 4. 3x3 geometry+edge-preserving spatial direct gather (crisp shadow edges stay sharp!)
    float4 dd0 = __ldg(&direct_diff[pix]);
    float4 ds0 = __ldg(&direct_spec[pix]);
    float ldd0 = 0.2126f * dd0.x + 0.7152f * dd0.y + 0.0722f * dd0.z;
    float lds0 = 0.2126f * ds0.x + 0.7152f * ds0.y + 0.0722f * ds0.z;
    float sig_ld = fmaxf(0.28f * fmaxf(ldd0, 0.0f) + 0.06f, 0.04f);
    float sig_ls = fmaxf(0.28f * fmaxf(lds0, 0.0f) + 0.06f, 0.04f);
    float3 ddf = make_float3(fmaxf(dd0.x, 0.0f), fmaxf(dd0.y, 0.0f), fmaxf(dd0.z, 0.0f));
    float3 dsf = make_float3(fmaxf(ds0.x, 0.0f), fmaxf(ds0.y, 0.0f), fmaxf(ds0.z, 0.0f));
    float wddf = 1.0f, wdsf = 1.0f;
    float plane_tol_dir = fmaxf(0.02f * pt.w, 0.01f);

    for (int dy = -1; dy <= 1; ++dy) {
        int qy = y + dy;
        if (qy < 0 || qy >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int qx = x + dx;
            if (qx < 0 || qx >= W) continue;
            int qp = qy * W + qx;
            float4 ptq = __ldg(&g_pos_t[qp]);
            if (ptq.w < 0.0f || __ldg(&g_mat_id[qp]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r[qp]);
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wg = expf(-d_plane / plane_tol_dir) * powf(nd, 64.0f) * ((dx != 0 && dy != 0) ? 0.65f : 0.85f);

            float4 ddq = __ldg(&direct_diff[qp]);
            float lddq = 0.2126f * ddq.x + 0.7152f * ddq.y + 0.0722f * ddq.z;
            float wd = wg * expf(-fabsf(ldd0 - lddq) / sig_ld);
            ddf.x += wd * fmaxf(ddq.x, 0.0f); ddf.y += wd * fmaxf(ddq.y, 0.0f); ddf.z += wd * fmaxf(ddq.z, 0.0f);
            wddf += wd;

            float4 dsq = __ldg(&direct_spec[qp]);
            float ldsq = 0.2126f * dsq.x + 0.7152f * dsq.y + 0.0722f * dsq.z;
            float ws = wg * expf(-fabsf(rough - nrq.w) / 0.04f) * expf(-fabsf(lds0 - ldsq) / sig_ls);
            dsf.x += ws * fmaxf(dsq.x, 0.0f); dsf.y += ws * fmaxf(dsq.y, 0.0f); dsf.z += ws * fmaxf(dsq.z, 0.0f);
            wdsf += ws;
        }
    }
    out_dd_filt[pix] = make_float4(ddf.x / wddf, ddf.y / wddf, ddf.z / wddf, 1.0f);
    out_ds_filt[pix] = make_float4(dsf.x / wdsf, dsf.y / wdsf, dsf.z / wdsf, 1.0f);

    // 5. Specular checkerboard reconstruct + virtual-parallax opposite-parity fill (mirrors untouched!)
    float4 ps0 = __ldg(&probe_spec[pix]);
    if (ps0.w > 0.5f) {
        out_spec_cb[pix] = make_float4(fmaxf(ps0.x, 0.0f), fmaxf(ps0.y, 0.0f), fmaxf(ps0.z, 0.0f), 1.0f);
    } else if (sf > 0.04f && rough < 0.32f) {
        const int cdx[4] = {-1, 1, 0, 0};
        const int cdy[4] = {0, 0, -1, 1};
        float3 sc_acc = make_float3(0.0f, 0.0f, 0.0f);
        float sc_wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int qx = x + cdx[k], qy = y + cdy[k];
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int qp = qy * W + qx;
            float4 sq = __ldg(&probe_spec[qp]);
            if (sq.w < 0.5f) continue;
            float4 ptq = __ldg(&g_pos_t[qp]);
            if (ptq.w < 0.0f || __ldg(&g_mat_id[qp]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r[qp]);
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float w = expf(-d_plane / plane_tol_d) * powf(nd, 64.0f) * expf(-fabsf(rough - nrq.w) / 0.04f);
            sc_acc.x += w * fmaxf(sq.x, 0.0f);
            sc_acc.y += w * fmaxf(sq.y, 0.0f);
            sc_acc.z += w * fmaxf(sq.z, 0.0f);
            sc_wsum += w;
        }
        float3 sp_est = (sc_wsum > 1e-5f) ? make_float3(sc_acc.x / sc_wsum, sc_acc.y / sc_wsum, sc_acc.z / sc_wsum) : make_float3(0, 0, 0);
        if (swf >= 0 && rough < 0.22f && spec_hist_prev != nullptr) {
            float4 sp_prev = __ldg(&spec_hist_prev[swf]);
            float tb = (sc_wsum > 1e-5f) ? 0.65f : 1.0f;
            sp_est.x = sp_est.x * (1.0f - tb) + fmaxf(sp_prev.x, 0.0f) * tb;
            sp_est.y = sp_est.y * (1.0f - tb) + fmaxf(sp_prev.y, 0.0f) * tb;
            sp_est.z = sp_est.z * (1.0f - tb) + fmaxf(sp_prev.z, 0.0f) * tb;
        }
        out_spec_cb[pix] = make_float4(sp_est.x, sp_est.y, sp_est.z, (sc_wsum > 1e-5f || swf >= 0) ? 1.0f : 0.0f);
    } else {
        out_spec_cb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // 6. Exact 4-tap joint-bilateral upsample weights from H/2xW/2 -> (x, y)
    int W2 = W >> 1, H2 = H >> 1;
    float fx2 = 0.5f * ((float)x + 0.5f) - 0.5f;
    float fy2 = 0.5f * ((float)y + 0.5f) - 0.5f;
    int x2_0 = max(0, min((int)floorf(fx2), W2 - 1));
    int y2_0 = max(0, min((int)floorf(fy2), H2 - 1));
    int x2_1 = min(x2_0 + 1, W2 - 1);
    int y2_1 = min(y2_0 + 1, H2 - 1);
    float tx = fminf(fmaxf(fx2 - (float)x2_0, 0.0f), 1.0f);
    float ty = fminf(fmaxf(fy2 - (float)y2_0, 0.0f), 1.0f);

    int my_x2 = x >> 1, my_y2 = y >> 1;
    int cx2_arr[4] = {x2_0, x2_1, x2_0, x2_1};
    int cy2_arr[4] = {y2_0, y2_0, y2_1, y2_1};
    float wb_arr[4] = {(1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty};
    float wu[4];
    float wu_sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int cx2 = cx2_arr[k], cy2 = cy2_arr[k];
        int rx = (cx2 == my_x2) ? x : ((cx2 < my_x2) ? (cx2 * 2 + 1) : (cx2 * 2));
        int ry = (cy2 == my_y2) ? y : ((cy2 < my_y2) ? (cy2 * 2 + 1) : (cy2 * 2));
        int rp = ry * W + rx;
        float4 ptr = __ldg(&g_pos_t[rp]);
        float wg = 0.0f;
        if (ptr.w >= 0.0f) {
            float4 nrr = __ldg(&g_norm_r[rp]);
            float d_plane = fabsf((ptr.x - pt.x) * nr.x + (ptr.y - pt.y) * nr.y + (ptr.z - pt.z) * nr.z);
            float nd = fmaxf(nr.x * nrr.x + nr.y * nrr.y + nr.z * nrr.z, 0.0f);
            float wm = (__ldg(&g_mat_id[rp]) == mid_c) ? 1.0f : 0.08f;
            wg = expf(-d_plane / fmaxf(0.03f * pt.w, 0.015f)) * powf(nd, 24.0f) * wm;
        }
        wu[k] = wb_arr[k] * wg;
        wu_sum += wu[k];
    }
    if (wu_sum > 1e-6f) {
        float inv_w = 1.0f / wu_sum;
        out_w_up[pix] = make_float4(wu[0] * inv_w, wu[1] * inv_w, wu[2] * inv_w, wu[3] * inv_w);
    } else {
        out_w_up[pix] = make_float4(wb_arr[0], wb_arr[1], wb_arr[2], wb_arr[3]);
    }
}

extern "C" __global__ void nrw2_pack_unshuffle_nhwc_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ dd_filt,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_gth,
    const float4* __restrict__ spec_cb,
    const float*  __restrict__ probe_mask,
    const int*    __restrict__ warp_full,
    const float4* __restrict__ ind_d_hist_prev,
    const half*   __restrict__ h_prev_nhwc,
    half* __restrict__ out_nhwc,
    int*  __restrict__ out_warp_h2,
    int W, int H, int has_prev, int blind_zero, int use_nf
) {
    __shared__ alignas(16) half s_tile[64][112];

    int W2 = W >> 1;
    int H2 = H >> 1;
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = (ty << 5) | tx;
    int x2_base = (int)blockIdx.x * 32;
    int x2 = x2_base + tx;
    int y2 = (int)blockIdx.y * 2 + ty;

    if (x2 < W2 && y2 < H2) {
        int tok = y2 * W2 + x2;
        half* dst = &s_tile[tid][0];

        if (blind_zero) {
            #pragma unroll
            for (int u = 0; u < 14; ++u) *(uint4*)(dst + u * 8) = make_uint4(0, 0, 0, 0);
            if (out_warp_h2 != nullptr) out_warp_h2[tok] = -1;
        } else {
            float acc_mvx = 0.0f, acc_mvy = 0.0f, valid_cnt = 0.0f;
            #pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                int y = y2 * 2 + dy;
                #pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    int x = x2 * 2 + dx;
                    int pix = y * W + x;
                    int sub = (dy << 1) | dx;

                    float4 pt = __ldg(&g_pos_t[pix]);
                    float4 nr = __ldg(&g_norm_r[pix]);
                    float4 df = __ldg(&dd_filt[pix]);
                    float4 nd = use_nf ? __ldg(&nn_diff[pix]) : make_float4(0, 0, 0, 0);
                    float4 ns = use_nf ? __ldg(&nn_spec[pix]) : make_float4(0, 0, 0, 0);
                    float4 pg = __ldg(&probe_gth[pix]);
                    float4 scb = __ldg(&spec_cb[pix]);
                    int wf = __ldg(&warp_full[pix]);
                    float4 idp = (has_prev && wf >= 0 && ind_d_hist_prev != nullptr)
                        ? __ldg(&ind_d_hist_prev[wf])
                        : make_float4(0, 0, 0, 0);
                    float pmask = __ldg(&probe_mask[pix]);

                    dst[0  * 4 + sub] = __float2half(nrw_fast_log1p(df.x));
                    dst[1  * 4 + sub] = __float2half(nrw_fast_log1p(df.y));
                    dst[2  * 4 + sub] = __float2half(nrw_fast_log1p(df.z));
                    dst[3  * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.x : 0.0f);
                    dst[4  * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.y : 0.0f);
                    dst[5  * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.z : 0.0f);
                    dst[6  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.x) : 0.0f);
                    dst[7  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.y) : 0.0f);
                    dst[8  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(nd.z) : 0.0f);
                    dst[9  * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.x) : 0.0f);
                    dst[10 * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.y) : 0.0f);
                    dst[11 * 4 + sub] = __float2half(use_nf ? nrw_fast_log1p(ns.z) : 0.0f);
                    dst[12 * 4 + sub] = __float2half(nrw_fast_log1p(pg.x));
                    dst[13 * 4 + sub] = __float2half(nrw_fast_log1p(pg.y));
                    dst[14 * 4 + sub] = __float2half(nrw_fast_log1p(pg.z));
                    dst[15 * 4 + sub] = __float2half((wf >= 0) ? nrw_fast_log1p(idp.x) : 0.0f);
                    dst[16 * 4 + sub] = __float2half((wf >= 0) ? nrw_fast_log1p(idp.y) : 0.0f);
                    dst[17 * 4 + sub] = __float2half((wf >= 0) ? nrw_fast_log1p(idp.z) : 0.0f);
                    dst[18 * 4 + sub] = __float2half(nrw_fast_log1p(scb.x));
                    dst[19 * 4 + sub] = __float2half(nrw_fast_log1p(scb.y));
                    dst[20 * 4 + sub] = __float2half(nrw_fast_log1p(scb.z));
                    dst[21 * 4 + sub] = __float2half((pt.w > 0.0f) ? fminf(nrw_fast_log1p(pt.w) * 0.25f, 2.0f) : 0.0f);
                    dst[22 * 4 + sub] = __float2half((pt.w > 0.0f) ? nr.w : 1.0f);
                    float ind_flag = ((pmask > 0.5f) ? 0.5f : 0.0f) + ((scb.w > 0.5f) ? 0.5f : 0.0f) + ((wf >= 0) ? 1.0f : 0.0f);
                    dst[23 * 4 + sub] = __float2half(ind_flag);

                    if (wf >= 0) {
                        float2 mv = __ldg(&g_motion[pix]);
                        acc_mvx += mv.x;
                        acc_mvy += mv.y;
                        valid_cnt += 1.0f;
                    }
                }
            }

            int src_tok = -1;
            if (has_prev && valid_cnt >= 2.0f) {
                int qx2 = (int)llroundf((float)x2 + 0.5f * (acc_mvx / valid_cnt));
                int qy2 = (int)llroundf((float)y2 + 0.5f * (acc_mvy / valid_cnt));
                if (qx2 >= 0 && qx2 < W2 && qy2 >= 0 && qy2 < H2) {
                    src_tok = qy2 * W2 + qx2;
                }
            }
            if (src_tok >= 0 && h_prev_nhwc != nullptr) {
                const uint4* src_h = (const uint4*)(h_prev_nhwc + src_tok * 16);
                *(uint4*)(dst + 96) = __ldg(&src_h[0]);
                *(uint4*)(dst + 104) = __ldg(&src_h[1]);
                if (out_warp_h2 != nullptr) out_warp_h2[tok] = src_tok;
            } else {
                *(uint4*)(dst + 96) = make_uint4(0, 0, 0, 0);
                *(uint4*)(dst + 104) = make_uint4(0, 0, 0, 0);
                if (out_warp_h2 != nullptr) out_warp_h2[tok] = -1;
            }
        }
    }
    __syncthreads();

    if (y2 < H2) {
        int n_row = min(32, W2 - x2_base);
        int tot_u4 = n_row * 14;
        uint4* g_dst = (uint4*)(out_nhwc + (y2 * W2 + x2_base) * 112);
        const uint4* s_src = (const uint4*)&s_tile[ty * 32][0];
        for (int i = tx; i < tot_u4; i += 32) {
            g_dst[i] = s_src[i];
        }
    }
}

extern "C" __global__ void nrw2_decode_composite_kernel(
    const half*   __restrict__ head_nhwc,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ dd_filt,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ ds_filt,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_gth,
    const float4* __restrict__ spec_cb,
    const float4* __restrict__ w_up,
    const int*    __restrict__ warp_full,
    const int*    __restrict__ spec_warp_full,
    const float4* __restrict__ prev_dir_d,
    const float4* __restrict__ prev_dir_s,
    const float4* __restrict__ prev_ind_d,
    const float4* __restrict__ prev_spec,
    float4* __restrict__ out_dir_d,
    float4* __restrict__ out_dir_s,
    float4* __restrict__ out_ind_d,
    float4* __restrict__ out_spec,
    half*         __restrict__ h_curr_nhwc,
    float*        __restrict__ out_hdr_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, int has_prev, int blind_zero, int use_nf, float exposure
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= W || y >= H) return;

    int x2 = x >> 1, y2 = y >> 1;
    int W2 = W >> 1, H2 = H >> 1;
    int tok = y2 * W2 + x2;
    const half* src_cell = head_nhwc + tok * 48;

    if ((x & 1) == 0 && (y & 1) == 0) {
        uint4 u0 = __ldg((const uint4*)(src_cell + 32));
        uint4 u1 = __ldg((const uint4*)(src_cell + 40));
        const half* h0 = (const half*)&u0;
        const half* h1 = (const half*)&u1;
        uint4 o0, o1;
        half2* oh0 = (half2*)&o0;
        half2* oh1 = (half2*)&o1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            oh0[k] = __floats2half2_rn(tanhf(__half2float(h0[k * 2])), tanhf(__half2float(h0[k * 2 + 1])));
            oh1[k] = __floats2half2_rn(tanhf(__half2float(h1[k * 2])), tanhf(__half2float(h1[k * 2 + 1])));
        }
        uint4* hd = (uint4*)(h_curr_nhwc + tok * 16);
        hd[0] = o0;
        hd[1] = o1;
    }

    int pix = y * W + x;
    float4 pt = __ldg(&g_pos_t[pix]);
    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;

    if (pt.w < 0.0f) {
        out_dir_d[pix] = make_float4(0, 0, 0, 0);
        out_dir_s[pix] = make_float4(0, 0, 0, 0);
        out_ind_d[pix] = make_float4(0, 0, 0, 0);
        out_spec[pix] = make_float4(0, 0, 0, 0);
    } else {
        float fx2 = 0.5f * ((float)x + 0.5f) - 0.5f;
        float fy2 = 0.5f * ((float)y + 0.5f) - 0.5f;
        int x2_0 = max(0, min((int)floorf(fx2), W2 - 1));
        int y2_0 = max(0, min((int)floorf(fy2), H2 - 1));
        int x2_1 = min(x2_0 + 1, W2 - 1);
        int y2_1 = min(y2_0 + 1, H2 - 1);
        float4 wu = __ldg(&w_up[pix]);
        const half* s00 = head_nhwc + (y2_0 * W2 + x2_0) * 48;
        const half* s10 = head_nhwc + (y2_0 * W2 + x2_1) * 48;
        const half* s01 = head_nhwc + (y2_1 * W2 + x2_0) * 48;
        const half* s11 = head_nhwc + (y2_1 * W2 + x2_1) * 48;

        float up[14];
        #pragma unroll
        for (int c = 0; c < 14; ++c) {
            up[c] = wu.x * __half2float(s00[c])
                  + wu.y * __half2float(s10[c])
                  + wu.z * __half2float(s01[c])
                  + wu.w * __half2float(s11[c]);
        }
        int sub = ((y & 1) << 1) | (x & 1);
        float fine0 = 0.35f * tanhf(__half2float(src_cell[16 + 0 * 4 + sub]));
        float fine1 = 0.35f * tanhf(__half2float(src_cell[16 + 1 * 4 + sub]));
        float fine2 = 0.35f * tanhf(__half2float(src_cell[16 + 2 * 4 + sub]));
        float ao_m  = 0.65f + 0.55f * nrw_sigmoid(__half2float(src_cell[16 + 3 * 4 + sub]));

        float rd0 = expm1f(nrw_softplus(fminf(fmaxf(up[0], -12.0f), 3.8f)));
        float rd1 = expm1f(nrw_softplus(fminf(fmaxf(up[1], -12.0f), 3.8f)));
        float rd2 = expm1f(nrw_softplus(fminf(fmaxf(up[2], -12.0f), 3.8f)));
        float rs0 = expm1f(nrw_softplus(fminf(fmaxf(up[3], -12.0f), 3.8f)));
        float rs1 = expm1f(nrw_softplus(fminf(fmaxf(up[4], -12.0f), 3.8f)));
        float rs2 = expm1f(nrw_softplus(fminf(fmaxf(up[5], -12.0f), 3.8f)));

        float alpha_dir   = 0.15f + 0.85f * nrw_sigmoid(up[6]);
        float beta_dir_s  = nrw_sigmoid(up[7]);
        float alpha_ind_d = 0.10f + 0.80f * nrw_sigmoid(up[8]);
        float w_nf_d      = 1.50f * nrw_sigmoid(up[9]);
        float w_probe_d   = 1.50f * nrw_sigmoid(up[10]);
        float w_spec_net  = nrw_sigmoid(up[11]);
        float alpha_ind_s = 0.15f + 0.70f * nrw_sigmoid(up[12]);
        float w_nf_s      = 1.50f * nrw_sigmoid(up[13]);

        float4 dd_r = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&direct_diff[pix]);
        float4 dd_f = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&dd_filt[pix]);
        float4 ds_r = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&direct_spec[pix]);
        float4 ds_f = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&ds_filt[pix]);
        float4 nd   = (use_nf && !blind_zero) ? __ldg(&nn_diff[pix]) : make_float4(0, 0, 0, 0);
        float4 ns   = (use_nf && !blind_zero) ? __ldg(&nn_spec[pix]) : make_float4(0, 0, 0, 0);
        float4 pg   = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&probe_gth[pix]);
        float4 scb  = blind_zero ? make_float4(0, 0, 0, 0) : __ldg(&spec_cb[pix]);

        int wf = (has_prev && !blind_zero) ? __ldg(&warp_full[pix]) : -1;
        int swf = (has_prev && !blind_zero) ? __ldg(&spec_warp_full[pix]) : -1;

        float3 dds = make_float3(
            dd_r.x + beta_dir_s * (dd_f.x - dd_r.x),
            dd_r.y + beta_dir_s * (dd_f.y - dd_r.y),
            dd_r.z + beta_dir_s * (dd_f.z - dd_r.z)
        );
        float3 dss = make_float3(
            ds_r.x + beta_dir_s * (ds_f.x - ds_r.x),
            ds_r.y + beta_dir_s * (ds_f.y - ds_r.y),
            ds_r.z + beta_dir_s * (ds_f.z - ds_r.z)
        );

        float3 dd_c = dds, ds_c = dss;
        if (wf >= 0) {
            float4 pdd = __ldg(&prev_dir_d[wf]);
            float4 pds = __ldg(&prev_dir_s[wf]);
            dd_c.x = pdd.x + alpha_dir * (dds.x - pdd.x);
            dd_c.y = pdd.y + alpha_dir * (dds.y - pdd.y);
            dd_c.z = pdd.z + alpha_dir * (dds.z - pdd.z);
            ds_c.x = pds.x + alpha_dir * (dss.x - pds.x);
            ds_c.y = pds.y + alpha_dir * (dss.y - pds.y);
            ds_c.z = pds.z + alpha_dir * (dss.z - pds.z);
        }

        float3 id_est = make_float3(
            fmaxf(w_probe_d * fmaxf(pg.x, 0.0f) + w_nf_d * fmaxf(nd.x, 0.0f) + 0.25f * rd0 + fine0, 0.0f) * ao_m,
            fmaxf(w_probe_d * fmaxf(pg.y, 0.0f) + w_nf_d * fmaxf(nd.y, 0.0f) + 0.25f * rd1 + fine1, 0.0f) * ao_m,
            fmaxf(w_probe_d * fmaxf(pg.z, 0.0f) + w_nf_d * fmaxf(nd.z, 0.0f) + 0.25f * rd2 + fine2, 0.0f) * ao_m
        );
        float3 id_c = id_est;
        if (wf >= 0) {
            float4 pid = __ldg(&prev_ind_d[wf]);
            id_c.x = pid.x + alpha_ind_d * (id_est.x - pid.x);
            id_c.y = pid.y + alpha_ind_d * (id_est.y - pid.y);
            id_c.z = pid.z + alpha_ind_d * (id_est.z - pid.z);
        }

        float3 sp_t = make_float3(fmaxf(scb.x, 0.0f), fmaxf(scb.y, 0.0f), fmaxf(scb.z, 0.0f));
        if (swf >= 0) {
            float4 psp = __ldg(&prev_spec[swf]);
            sp_t.x = psp.x + alpha_ind_s * (sp_t.x - psp.x);
            sp_t.y = psp.y + alpha_ind_s * (sp_t.y - psp.y);
            sp_t.z = psp.z + alpha_ind_s * (sp_t.z - psp.z);
        }
        float3 sp_net = make_float3(
            w_nf_s * fmaxf(ns.x, 0.0f) + 0.25f * rs0,
            w_nf_s * fmaxf(ns.y, 0.0f) + 0.25f * rs1,
            w_nf_s * fmaxf(ns.z, 0.0f) + 0.25f * rs2
        );
        float rough = __ldg(&g_norm_r[pix]).w;
        float r_gate = fminf(fmaxf((rough - 0.08f) / 0.22f, 0.0f), 1.0f);
        float w_ns = r_gate * w_spec_net;
        float3 is_c = make_float3(
            sp_t.x + w_ns * (sp_net.x - sp_t.x),
            sp_t.y + w_ns * (sp_net.y - sp_t.y),
            sp_t.z + w_ns * (sp_net.z - sp_t.z)
        );

        out_dir_d[pix] = make_float4(dd_c.x, dd_c.y, dd_c.z, 1.0f);
        out_dir_s[pix] = make_float4(ds_c.x, ds_c.y, ds_c.z, 1.0f);
        out_ind_d[pix] = make_float4(id_c.x, id_c.y, id_c.z, 1.0f);
        out_spec[pix]  = make_float4(is_c.x, is_c.y, is_c.z, 1.0f);

        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);

        r += (dd_c.x + id_c.x) * dk0 + (ds_c.x + is_c.x) * sk0;
        g += (dd_c.y + id_c.y) * dk1 + (ds_c.y + is_c.y) * sk1;
        b += (dd_c.z + id_c.z) * dk2 + (ds_c.z + is_c.z) * sk2;
        if (vol_shaft != nullptr) {
            float4 vv = __ldg(&vol_shaft[pix]);
            r += fmaxf(vv.x, 0.0f);
            g += fmaxf(vv.y, 0.0f);
            b += fmaxf(vv.z, 0.0f);
        }
    }

    r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;

    out_hdr_rgb[pix * 3 + 0] = r;
    out_hdr_rgb[pix * 3 + 1] = g;
    out_hdr_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        out_rgba8[pix] = nrw_lin_to_srgb_u8(r * exposure) |
            (nrw_lin_to_srgb_u8(g * exposure) << 8) |
            (nrw_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
    }
}

extern "C" __global__ void nrw2_capture_pack_kernel(
    const half*   __restrict__ unet_nhwc,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ vol_shaft,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ dd_filt,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ ds_filt,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_gth,
    const float4* __restrict__ spec_cb,
    const float4* __restrict__ w_up,
    float* __restrict__ out_pix24_nchw,   // [24, H, W]
    float* __restrict__ out_aux39_nchw,   // [39, H, W]
    int W, int H, int use_nf
) {
    int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int HW = W * H;
    int tok = (y >> 1) * (W >> 1) + (x >> 1);
    int sub = ((y & 1) << 1) | (x & 1);
    const half* src = unet_nhwc + tok * 112;
    for (int c = 0; c < 24; ++c) {
        out_pix24_nchw[c * HW + pix] = __half2float(src[c * 4 + sub]);
    }

    float4 pt = __ldg(&g_pos_t[pix]);
    float surf = (pt.w >= 0.0f) ? 1.0f : 0.0f;
    float4 nr = __ldg(&g_norm_r[pix]);
    float4 da = __ldg(&g_diff_alb[pix]);
    float4 sa = __ldg(&g_spec_alb[pix]);
    float4 em = __ldg(&g_emit[pix]);
    float4 vv = (vol_shaft != nullptr) ? __ldg(&vol_shaft[pix]) : make_float4(0, 0, 0, 0);
    float4 ddr = __ldg(&direct_diff[pix]);
    float4 ddf = __ldg(&dd_filt[pix]);
    float4 dsr = __ldg(&direct_spec[pix]);
    float4 dsf = __ldg(&ds_filt[pix]);
    float4 nd = use_nf ? __ldg(&nn_diff[pix]) : make_float4(0, 0, 0, 0);
    float4 ns = use_nf ? __ldg(&nn_spec[pix]) : make_float4(0, 0, 0, 0);
    float4 pg = __ldg(&probe_gth[pix]);
    float4 scb = __ldg(&spec_cb[pix]);
    float4 wu = __ldg(&w_up[pix]);

    out_aux39_nchw[0  * HW + pix] = ddr.x;
    out_aux39_nchw[1  * HW + pix] = ddr.y;
    out_aux39_nchw[2  * HW + pix] = ddr.z;
    out_aux39_nchw[3  * HW + pix] = ddf.x;
    out_aux39_nchw[4  * HW + pix] = ddf.y;
    out_aux39_nchw[5  * HW + pix] = ddf.z;
    out_aux39_nchw[6  * HW + pix] = dsr.x;
    out_aux39_nchw[7  * HW + pix] = dsr.y;
    out_aux39_nchw[8  * HW + pix] = dsr.z;
    out_aux39_nchw[9  * HW + pix] = dsf.x;
    out_aux39_nchw[10 * HW + pix] = dsf.y;
    out_aux39_nchw[11 * HW + pix] = dsf.z;
    out_aux39_nchw[12 * HW + pix] = fmaxf(nd.x, 0.0f);
    out_aux39_nchw[13 * HW + pix] = fmaxf(nd.y, 0.0f);
    out_aux39_nchw[14 * HW + pix] = fmaxf(nd.z, 0.0f);
    out_aux39_nchw[15 * HW + pix] = fmaxf(ns.x, 0.0f);
    out_aux39_nchw[16 * HW + pix] = fmaxf(ns.y, 0.0f);
    out_aux39_nchw[17 * HW + pix] = fmaxf(ns.z, 0.0f);
    out_aux39_nchw[18 * HW + pix] = fmaxf(pg.x, 0.0f);
    out_aux39_nchw[19 * HW + pix] = fmaxf(pg.y, 0.0f);
    out_aux39_nchw[20 * HW + pix] = fmaxf(pg.z, 0.0f);
    out_aux39_nchw[21 * HW + pix] = fmaxf(scb.x, 0.0f);
    out_aux39_nchw[22 * HW + pix] = fmaxf(scb.y, 0.0f);
    out_aux39_nchw[23 * HW + pix] = fmaxf(scb.z, 0.0f);
    out_aux39_nchw[24 * HW + pix] = fmaxf(da.x * da.w, 0.03f);
    out_aux39_nchw[25 * HW + pix] = fmaxf(da.y * da.w, 0.03f);
    out_aux39_nchw[26 * HW + pix] = fmaxf(da.z * da.w, 0.03f);
    out_aux39_nchw[27 * HW + pix] = fmaxf(sa.x * sa.w, 0.03f);
    out_aux39_nchw[28 * HW + pix] = fmaxf(sa.y * sa.w, 0.03f);
    out_aux39_nchw[29 * HW + pix] = fmaxf(sa.z * sa.w, 0.03f);
    out_aux39_nchw[30 * HW + pix] = fmaxf(em.x, 0.0f) + surf * fmaxf(vv.x, 0.0f);
    out_aux39_nchw[31 * HW + pix] = fmaxf(em.y, 0.0f) + surf * fmaxf(vv.y, 0.0f);
    out_aux39_nchw[32 * HW + pix] = fmaxf(em.z, 0.0f) + surf * fmaxf(vv.z, 0.0f);
    out_aux39_nchw[33 * HW + pix] = surf;
    out_aux39_nchw[34 * HW + pix] = (surf > 0.5f) ? nr.w : 1.0f;
    out_aux39_nchw[35 * HW + pix] = wu.x;
    out_aux39_nchw[36 * HW + pix] = wu.y;
    out_aux39_nchw[37 * HW + pix] = wu.z;
    out_aux39_nchw[38 * HW + pix] = wu.w;
}

