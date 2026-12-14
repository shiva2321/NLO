// Native CUDA 3D Adjoint-Equilibrium & Lamp Power Inverse Optimization Kernels

#define MAX_C 4

extern "C" __global__ void ray_sweep_3d_bwd_kernel(
    const float* __restrict__ grad_out,  // (D, C, vox)
    const float* __restrict__ solid,     // (vox)
    const float* __restrict__ trans,     // (C, vox)
    const float* __restrict__ beta_cell, // (C, vox)
    const float* __restrict__ dirs,      // (D, 3)
    float* __restrict__ g_wall,          // (C, vox)
    float* __restrict__ g_vol,           // (D_src, C, vox)
    int D, int D_src, int C, int Z, int H, int W,
    float step_size, int max_steps
) {
    int p_in = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y;
    int hw = H * W;
    int vox = Z * hw;
    if (p_in >= vox || d >= D) return;

    int z = p_in / hw;
    int rem = p_in - z * hw;
    int y = rem / W;
    int x = rem - y * W;
    int d_src = (D_src == 1) ? 0 : d;

    float go[MAX_C];
    float T[MAX_C];
    float gmax = 0.0f;
    for (int c = 0; c < C; ++c) {
        go[c] = grad_out[(d * C + c) * vox + p_in];
        T[c] = 1.0f;
        float a = fabsf(go[c]);
        if (a > gmax) gmax = a;
    }
    if (gmax == 0.0f) return;

    float dx = dirs[d * 3 + 0];
    float dy = dirs[d * 3 + 1];
    float dz = dirs[d * 3 + 2];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    float fz = (float)z + 0.5f;
    float* gvol_d = g_vol + (d_src * C) * vox;

    for (int m = 1; m <= max_steps; ++m) {
        float dist = (float)m * step_size;
        int sx = (int)floorf(fx - dist * dx);
        int sy = (int)floorf(fy - dist * dy);
        int sz = (int)floorf(fz - dist * dz);
        if (sx < 0 || sx >= W || sy < 0 || sy >= H || sz < 0 || sz >= Z) break;

        int p = sz * hw + sy * W + sx;
        if (solid[p] > 0.5f) {
            for (int c = 0; c < C; ++c) {
                atomicAdd(&g_wall[c * vox + p], go[c] * T[c]);
            }
            break;
        } else {
            float tmax = 0.0f;
            for (int c = 0; c < C; ++c) {
                int idx = c * vox + p;
                atomicAdd(&gvol_d[idx], go[c] * T[c] * beta_cell[idx]);
                T[c] *= trans[idx];
                if (T[c] > tmax) tmax = T[c];
            }
            if (tmax < 1e-7f) break;
        }
    }
}

extern "C" __global__ void adjoint_k_prop_3d_kernel(
    const float* __restrict__ solid,        // (vox)
    const float* __restrict__ albedo,       // (C, vox)
    const float* __restrict__ sig_s_open,   // (C, vox)
    const float* __restrict__ exposed_dvox, // (D, vox)
    const float* __restrict__ hn_inv_vox,   // (vox)
    const float* __restrict__ phase_mat,    // (D, D) or dummy when iso
    const float* __restrict__ g_wall,       // (C, vox)
    const float* __restrict__ g_vol,        // (D_src, C, vox)
    float* __restrict__ grad_emit,          // (C, vox) accumulator
    float* __restrict__ g_rad_next,         // (D, C, vox)
    int D, int D_src, int C, int vox
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int dc = blockIdx.y;
    if (p >= vox || dc >= D * C) return;

    int d = dc / C;
    int c = dc - d * C;
    int idx = c * vox + p;
    float sol = solid[p];
    float w_dir = 1.0f / (float)D;

    if (d == 0) {
        float gv_sum = 0.0f;
        if (D_src == 1) {
            gv_sum = g_vol[idx];
        } else {
            for (int di = 0; di < D; ++di) {
                gv_sum += g_vol[(di * C + c) * vox + p];
            }
        }
        grad_emit[idx] += sol * g_wall[idx] + (1.0f - sol) * gv_sum;
    }

    float we = w_dir * exposed_dvox[d * vox + p] * hn_inv_vox[p];
    float w_part = sol * albedo[idx] * we * g_wall[idx];
    float v_part = 0.0f;
    if (D_src == 1) {
        v_part = (1.0f - sol) * sig_s_open[idx] * w_dir * g_vol[idx];
    } else {
        float s = 0.0f;
        for (int dj = 0; dj < D; ++dj) {
            s += phase_mat[dj * D + d] * g_vol[(dj * C + c) * vox + p];
        }
        v_part = (1.0f - sol) * sig_s_open[idx] * w_dir * s;
    }
    g_rad_next[(d * C + c) * vox + p] = w_part + v_part;
}

extern "C" __global__ void compose_lamps_3d_kernel(
    const float* __restrict__ base_wall,  // (C, vox)
    const float* __restrict__ base_vol,   // (C, vox)
    const float* __restrict__ solid,      // (vox)
    const float* __restrict__ lamp_masks, // (M, vox)
    const float* __restrict__ powers,     // (M, C)
    float* __restrict__ out_wall,         // (C, vox)
    float* __restrict__ out_vol,          // (C, vox)
    int M, int C, int vox
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (p >= vox || c >= C) return;

    float e = 0.0f;
    for (int m = 0; m < M; ++m) {
        e = fmaf(lamp_masks[m * vox + p], fmaxf(powers[m * C + c], 0.0f), e);
    }
    float sol = solid[p];
    int idx = c * vox + p;
    out_wall[idx] = base_wall[idx] + e * sol;
    out_vol[idx] = base_vol[idx] + e * (1.0f - sol);
}

extern "C" __global__ void fluence_loss_seed_3d_kernel(
    const float* __restrict__ rad,         // (D, C, vox)
    const float* __restrict__ target_phi,  // (C, vox)
    const float* __restrict__ target_mask, // (vox)
    float* __restrict__ g_rad,             // (D, C, vox)
    double* __restrict__ out_loss_sum,     // (1) zeroed
    int D, int C, int vox, float denom
) {
    __shared__ double smem[32];
    int tid = threadIdx.x;
    int p = blockIdx.x * blockDim.x + tid;
    int c = blockIdx.y;
    float sq_val = 0.0f;
    if (p < vox && c < C) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) {
            acc += rad[(d * C + c) * vox + p];
        }
        float phi = acc / (float)D;
        float m = target_mask[p];
        float diff = (phi - target_phi[c * vox + p]) * m;
        sq_val = diff * diff;
        float g = (2.0f / ((float)D * denom)) * diff * m;
        for (int d = 0; d < D; ++d) {
            g_rad[(d * C + c) * vox + p] = g;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sq_val += __shfl_down_sync(0xffffffff, sq_val, off);
    }
    if (lane == 0) smem[wid] = (double)sq_val;
    __syncthreads();
    double dsum = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            dsum += __shfl_down_sync(0xffffffff, dsum, off);
        }
        if (tid == 0 && dsum != 0.0) atomicAdd(out_loss_sum, dsum);
    }
}

extern "C" __global__ void accum_lamp_grad_3d_kernel(
    const float* __restrict__ grad_emit,  // (C, vox)
    const float* __restrict__ lamp_masks, // (M, vox)
    double* __restrict__ grad_powers,     // (M * C) zeroed
    int M, int C, int vox
) {
    __shared__ double smem[32];
    int tid = threadIdx.x;
    int mc = blockIdx.y;
    if (mc >= M * C) return;
    int m = mc / C;
    int c = mc - m * C;
    float val = 0.0f;
    for (int p = blockIdx.x * blockDim.x + tid; p < vox; p += blockDim.x * gridDim.x) {
        val = fmaf(grad_emit[c * vox + p], lamp_masks[m * vox + p], val);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    if (lane == 0) smem[wid] = (double)val;
    __syncthreads();
    double dsum = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            dsum += __shfl_down_sync(0xffffffff, dsum, off);
        }
        if (tid == 0 && dsum != 0.0) atomicAdd(&grad_powers[mc], dsum);
    }
}
