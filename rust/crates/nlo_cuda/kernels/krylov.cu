// Zero-allocation vectorized FP32-fast / FP64-reduction Krylov & vector kernels

__inline__ __device__ double warp_reduce_sum_d(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__inline__ __device__ float warp_reduce_sum_f(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__inline__ __device__ double block_reduce_sum_d(double val) {
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_d(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) val = warp_reduce_sum_d(val);
    return val;
}

__inline__ __device__ double block_reduce_sum_f_to_d(float val) {
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_f(val);
    if (lane == 0) smem[wid] = (double)val;
    __syncthreads();
    double dval = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) dval = warp_reduce_sum_d(dval);
    return dval;
}

extern "C" __global__ void norm_sq_kernel(const float* __restrict__ x, double* __restrict__ out_sq, int N) {
    float sum = 0.0f;
    if ((((size_t)x & 15) == 0) && ((N & 3) == 0)) {
        int n4 = N >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 v = x4[i];
            sum = fmaf(v.x, v.x, sum);
            sum = fmaf(v.y, v.y, sum);
            sum = fmaf(v.z, v.z, sum);
            sum = fmaf(v.w, v.w, sum);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            float v = x[i];
            sum = fmaf(v, v, sum);
        }
    }
    double bsum = block_reduce_sum_f_to_d(sum);
    if (threadIdx.x == 0 && bsum != 0.0) atomicAdd(out_sq, bsum);
}

extern "C" __global__ void dot_pair_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    double* __restrict__ out_dot,
    int N
) {
    float sum = 0.0f;
    if ((((size_t)a & 15) == 0) && (((size_t)b & 15) == 0) && ((N & 3) == 0)) {
        int n4 = N >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 va = a4[i];
            float4 vb = b4[i];
            sum = fmaf(va.x, vb.x, sum);
            sum = fmaf(va.y, vb.y, sum);
            sum = fmaf(va.z, vb.z, sum);
            sum = fmaf(va.w, vb.w, sum);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            sum = fmaf(a[i], b[i], sum);
        }
    }
    double bsum = block_reduce_sum_f_to_d(sum);
    if (threadIdx.x == 0 && bsum != 0.0) atomicAdd(out_dot, bsum);
}

extern "C" __global__ void scale_copy_kernel(const float* __restrict__ src, float* __restrict__ dst, float scale, int N) {
    if ((((size_t)src & 15) == 0) && (((size_t)dst & 15) == 0) && ((N & 3) == 0)) {
        int n4 = N >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 v = s4[i];
            d4[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            dst[i] = src[i] * scale;
        }
    }
}

extern "C" __global__ void axpby_kernel(float* __restrict__ y, float a, const float* __restrict__ x, float b, int N) {
    if ((((size_t)x & 15) == 0) && (((size_t)y & 15) == 0) && ((N & 3) == 0)) {
        int n4 = N >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 vx = x4[i];
            float4 vy = y4[i];
            y4[i] = make_float4(
                fmaf(a, vx.x, b * vy.x),
                fmaf(a, vx.y, b * vy.y),
                fmaf(a, vx.z, b * vy.z),
                fmaf(a, vx.w, b * vy.w)
            );
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            y[i] = fmaf(a, x[i], b * y[i]);
        }
    }
}

// Compute dot products h[0..k_vecs-1] = <V[k], w> AND norm_sq(w) into out_h[w_norm_slot]
// Grid: (blocks, k_chunks, 1) where k_chunks = ceil(k_vecs / 8).
extern "C" __global__ void multi_dot_kernel(
    const float* __restrict__ V_flat, // (k_vecs, N)
    const float* __restrict__ w,      // (N)
    double* __restrict__ out_h,       // zeroed (restart + 2)
    int k_vecs, int w_norm_slot, int N
) {
    int chunk = blockIdx.y;
    int k0 = chunk * 8;
    int kc = min(8, k_vecs - k0);
    if (kc <= 0) return;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w_acc = 0.0f;

    if ((((size_t)V_flat & 15) == 0) && (((size_t)w & 15) == 0) && ((N & 3) == 0)) {
        int n4 = N >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* v4_ptrs[8];
        for (int m = 0; m < kc; ++m) {
            v4_ptrs[m] = reinterpret_cast<const float4*>(V_flat + (size_t)(k0 + m) * (size_t)N);
        }
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 vw = w4[i];
            if (chunk == 0) {
                w_acc = fmaf(vw.x, vw.x, w_acc);
                w_acc = fmaf(vw.y, vw.y, w_acc);
                w_acc = fmaf(vw.z, vw.z, w_acc);
                w_acc = fmaf(vw.w, vw.w, w_acc);
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < kc) {
                    float4 vv = v4_ptrs[m][i];
                    float s = acc[m];
                    s = fmaf(vv.x, vw.x, s);
                    s = fmaf(vv.y, vw.y, s);
                    s = fmaf(vv.z, vw.z, s);
                    s = fmaf(vv.w, vw.w, s);
                    acc[m] = s;
                }
            }
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            float wf = w[i];
            if (chunk == 0) w_acc = fmaf(wf, wf, w_acc);
            for (int m = 0; m < kc; ++m) {
                acc[m] = fmaf(V_flat[(size_t)(k0 + m) * (size_t)N + i], wf, acc[m]);
            }
        }
    }

    for (int m = 0; m < kc; ++m) {
        double bs = block_reduce_sum_f_to_d(acc[m]);
        if (threadIdx.x == 0 && bs != 0.0) atomicAdd(&out_h[k0 + m], bs);
    }
    if (chunk == 0) {
        double bws = block_reduce_sum_f_to_d(w_acc);
        if (threadIdx.x == 0 && bws != 0.0) atomicAdd(&out_h[w_norm_slot], bws);
    }
}

// Fused w -= sum_k h[k] * V[k] AND reduce norm_sq(w_new) into h_dev[norm_slot]
extern "C" __global__ void sub_multi_and_norm_kernel(
    const float* __restrict__ V_flat, // (k_vecs, N)
    double* __restrict__ h_dev,       // (restart + 2), read [0..k_vecs), write atomicAdd to [norm_slot]
    float* __restrict__ w,            // (N) in-out
    int k_vecs, int norm_slot, int N
) {
    __shared__ float sh_h[32];
    if (threadIdx.x < k_vecs) {
        sh_h[threadIdx.x] = (float)h_dev[threadIdx.x];
    }
    __syncthreads();

    float nsq = 0.0f;
    if ((N & 3) == 0) {
        int n4 = N >> 2;
        float4* w4 = reinterpret_cast<float4*>(w);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 val = w4[i];
            for (int k = 0; k < k_vecs; ++k) {
                const float4* vk4 = reinterpret_cast<const float4*>(V_flat + (size_t)k * (size_t)N);
                float4 vv = vk4[i];
                float hk = sh_h[k];
                val.x = fmaf(-hk, vv.x, val.x);
                val.y = fmaf(-hk, vv.y, val.y);
                val.z = fmaf(-hk, vv.z, val.z);
                val.w = fmaf(-hk, vv.w, val.w);
            }
            w4[i] = val;
            nsq = fmaf(val.x, val.x, nsq);
            nsq = fmaf(val.y, val.y, nsq);
            nsq = fmaf(val.z, val.z, nsq);
            nsq = fmaf(val.w, val.w, nsq);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            float val = w[i];
            for (int k = 0; k < k_vecs; ++k) {
                val = fmaf(-sh_h[k], V_flat[(size_t)k * (size_t)N + i], val);
            }
            w[i] = val;
            nsq = fmaf(val, val, nsq);
        }
    }

    double bnsq = block_reduce_sum_f_to_d(nsq);
    if (threadIdx.x == 0 && bnsq != 0.0) atomicAdd(&h_dev[norm_slot], bnsq);
}

extern "C" __global__ void linear_comb_add_kernel(
    const float* __restrict__ Z_flat, // (m_done, N)
    const float* __restrict__ y_dev,  // (m_done)
    float* __restrict__ x_out,        // (N)
    int m_done, int N, int clamp_nonneg
) {
    __shared__ float sh_y[32];
    if (threadIdx.x < m_done) {
        sh_y[threadIdx.x] = y_dev[threadIdx.x];
    }
    __syncthreads();

    if ((N & 3) == 0) {
        int n4 = N >> 2;
        float4* x4 = reinterpret_cast<float4*>(x_out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
            float4 val = x4[i];
            for (int k = 0; k < m_done; ++k) {
                const float4* zk4 = reinterpret_cast<const float4*>(Z_flat + (size_t)k * (size_t)N);
                float4 vz = zk4[i];
                float yk = sh_y[k];
                val.x = fmaf(yk, vz.x, val.x);
                val.y = fmaf(yk, vz.y, val.y);
                val.z = fmaf(yk, vz.z, val.z);
                val.w = fmaf(yk, vz.w, val.w);
            }
            if (clamp_nonneg) {
                val.x = fmaxf(val.x, 0.0f);
                val.y = fmaxf(val.y, 0.0f);
                val.z = fmaxf(val.z, 0.0f);
                val.w = fmaxf(val.w, 0.0f);
            }
            x4[i] = val;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
            float val = x_out[i];
            for (int k = 0; k < m_done; ++k) {
                val = fmaf(sh_y[k], Z_flat[(size_t)k * (size_t)N + i], val);
            }
            if (clamp_nonneg && val < 0.0f) val = 0.0f;
            x_out[i] = val;
        }
    }
}

// Fluence averaging over D directions: phi[c, y, x] = (1/D) * sum_d rad[d, c, y, x]
extern "C" __global__ void fluence_kernel(
    const float* __restrict__ rad,
    float* __restrict__ phi,
    int D, int CHW
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= CHW) return;
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) {
        acc += rad[(size_t)d * (size_t)CHW + i];
    }
    phi[i] = acc / (float)D;
}
