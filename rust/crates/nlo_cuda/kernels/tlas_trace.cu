// AAA Two-Level TLAS/BLAS Ray Tracer, Bilinear PBR Texture + Normal-Map Atlas,
// Dynamic Object Motion Vectors, O(1) Walker Alias Table ReSTIR DI (Split Diff/Spec),
// Split-Lobe Half-Res Checkerboard Glossy GI, and Unbiased Multi-Bounce Pure MC Reference.

#include <cuda_fp16.h>
#include "hash_nvc_common.cuh"

#define FLT_BIG 1e20f
#define MAX_TRAIN_DEPTH 3
#define NO_TEX_ID 0xFFFFFFFFU
#define NO_MAT_OVR 0xFFFFFFFFU
#define TEX_SIZE 256

struct f3 { float x, y, z; };

__inline__ __device__ f3 mk3(float x, float y, float z) { f3 r = {x, y, z}; return r; }
__inline__ __device__ f3 add3(f3 a, f3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
__inline__ __device__ f3 sub3(f3 a, f3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
__inline__ __device__ f3 mul3(f3 a, float s) { return mk3(a.x * s, a.y * s, a.z * s); }
__inline__ __device__ f3 had3(f3 a, f3 b) { return mk3(a.x * b.x, a.y * b.y, a.z * b.z); }
__inline__ __device__ float dot3(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__inline__ __device__ f3 cross3(f3 a, f3 b) {
    return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__inline__ __device__ float len3(f3 a) { return sqrtf(fmaxf(dot3(a, a), 1e-16f)); }
__inline__ __device__ f3 norm3(f3 a) {
    float l = sqrtf(dot3(a, a));
    return (l > 1e-10f) ? mul3(a, 1.0f / l) : mk3(0.0f, 1.0f, 0.0f);
}
__inline__ __device__ float lum3(f3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

__inline__ __device__ f3 affine_pt(const float* m, f3 p) {
    return mk3(
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
    );
}
__inline__ __device__ f3 affine_vec(const float* m, f3 v) {
    return mk3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[4] * v.x + m[5] * v.y + m[6] * v.z,
        m[8] * v.x + m[9] * v.y + m[10] * v.z
    );
}
__inline__ __device__ f3 affine_norm_inv(const float* inv, f3 n) {
    return norm3(mk3(
        inv[0] * n.x + inv[4] * n.y + inv[8] * n.z,
        inv[1] * n.x + inv[5] * n.y + inv[9] * n.z,
        inv[2] * n.x + inv[6] * n.y + inv[10] * n.z
    ));
}

// PCG32 deterministic RNG
__inline__ __device__ unsigned int pcg_next(unsigned long long* state) {
    unsigned long long old = *state;
    *state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    unsigned int xsh = (unsigned int)(((old >> 18u) ^ old) >> 27u);
    unsigned int rot = (unsigned int)(old >> 59u);
    return (xsh >> rot) | (xsh << ((-rot) & 31u));
}
__inline__ __device__ void pcg_init(unsigned long long seed, unsigned long long seq, unsigned long long* st) {
    *st = 0ULL;
    pcg_next(st);
    *st += seed ^ (seq * 0x9E3779B97F4A7C15ULL);
    pcg_next(st);
}
__inline__ __device__ float rng_f32(unsigned long long* st) {
    return (float)(pcg_next(st) >> 8) * (1.0f / 16777216.0f);
}

__inline__ __device__ void onb_f(f3 n, f3* t, f3* b) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    *t = mk3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    *b = mk3(bb, s + n.y * n.y * a, -n.y);
}

// ---- PBR Texture Atlas Bilinear Sampling ----

__inline__ __device__ float4 unpack_rgba8(unsigned int p) {
    const float inv255 = 1.0f / 255.0f;
    return make_float4(
        (float)(p & 0xFFU) * inv255,
        (float)((p >> 8) & 0xFFU) * inv255,
        (float)((p >> 16) & 0xFFU) * inv255,
        (float)((p >> 24) & 0xFFU) * inv255
    );
}

__device__ void sample_pbr_atlas(
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    unsigned int tex_id, float u, float v,
    f3* alb_out, float* rough_out, f3* n_ts_out, float* metal_out
) {
    int tid = min((int)tex_id, max(num_textures - 1, 0));
    int base = tid * (TEX_SIZE * TEX_SIZE);
    float uu = u - floorf(u);
    float vv = v - floorf(v);
    float fu = uu * (float)TEX_SIZE - 0.5f;
    float fv = vv * (float)TEX_SIZE - 0.5f;
    int ix0 = (int)floorf(fu);
    int iy0 = (int)floorf(fv);
    float tx = fu - (float)ix0;
    float ty = fv - (float)iy0;
    int x0 = ix0 & (TEX_SIZE - 1);
    int y0 = iy0 & (TEX_SIZE - 1);
    int x1 = (x0 + 1) & (TEX_SIZE - 1);
    int y1 = (y0 + 1) & (TEX_SIZE - 1);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    float4 a00 = unpack_rgba8(__ldg(&atlas_ar[base + y0 * TEX_SIZE + x0]));
    float4 a10 = unpack_rgba8(__ldg(&atlas_ar[base + y0 * TEX_SIZE + x1]));
    float4 a01 = unpack_rgba8(__ldg(&atlas_ar[base + y1 * TEX_SIZE + x0]));
    float4 a11 = unpack_rgba8(__ldg(&atlas_ar[base + y1 * TEX_SIZE + x1]));

    *alb_out = mk3(
        a00.x * w00 + a10.x * w10 + a01.x * w01 + a11.x * w11,
        a00.y * w00 + a10.y * w10 + a01.y * w01 + a11.y * w11,
        a00.z * w00 + a10.z * w10 + a01.z * w01 + a11.z * w11
    );
    float r_enc = a00.w * w00 + a10.w * w10 + a01.w * w01 + a11.w * w11;
    *rough_out = 0.02f + 0.98f * r_enc;

    float4 n00 = unpack_rgba8(__ldg(&atlas_nm[base + y0 * TEX_SIZE + x0]));
    float4 n10 = unpack_rgba8(__ldg(&atlas_nm[base + y0 * TEX_SIZE + x1]));
    float4 n01 = unpack_rgba8(__ldg(&atlas_nm[base + y1 * TEX_SIZE + x0]));
    float4 n11 = unpack_rgba8(__ldg(&atlas_nm[base + y1 * TEX_SIZE + x1]));

    float nx = (n00.x * w00 + n10.x * w10 + n01.x * w01 + n11.x * w11) * 2.0f - 1.0f;
    float ny = (n00.y * w00 + n10.y * w10 + n01.y * w01 + n11.y * w11) * 2.0f - 1.0f;
    float nz = fmaxf(n00.z * w00 + n10.z * w10 + n01.z * w01 + n11.z * w11, 0.05f);
    *n_ts_out = norm3(mk3(nx, ny, nz));
    *metal_out = n00.w * w00 + n10.w * w10 + n01.w * w01 + n11.w * w11;
}

// ---- Material & Environment ----

struct PbrMat {
    f3 alb;
    f3 spec_alb;
    f3 emit;
    float rough;
    float spec_frac;
    float metallic;
    unsigned int tex_id;
    float uv_scale;
    float normal_strength;
};

__inline__ __device__ PbrMat load_raw_mat(const float* __restrict__ mats, unsigned int mat_id) {
    const float4* mp = (const float4*)(mats + mat_id * 16);
    float4 m0 = __ldg(&mp[0]);
    float4 m1 = __ldg(&mp[1]);
    float4 m2 = __ldg(&mp[2]);
    float4 m3 = __ldg(&mp[3]);
    PbrMat m;
    m.alb = mk3(m0.x, m0.y, m0.z);
    m.rough = fminf(fmaxf(m0.w, 0.02f), 1.0f);
    m.emit = mk3(m1.x, m1.y, m1.z);
    m.metallic = fminf(fmaxf(m1.w, 0.0f), 1.0f);
    m.spec_alb = mk3(m2.x, m2.y, m2.z);
    m.spec_frac = fminf(fmaxf(m2.w, 0.0f), 0.96f);
    m.tex_id = __float_as_uint(m3.x);
    m.uv_scale = m3.y;
    m.normal_strength = m3.z;
    return m;
}

__device__ void resolve_textured_pbr(
    PbrMat* mat, f3* shade_n, f3 geom_n, f3 tang_w, float tang_sign, float u, float v, f3 ray_d,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures
) {
    if (mat->tex_id == NO_TEX_ID || num_textures <= 0) return;
    f3 t_alb, n_ts;
    float t_rough, t_metal;
    sample_pbr_atlas(
        atlas_ar, atlas_nm, num_textures, mat->tex_id,
        u * mat->uv_scale, v * mat->uv_scale,
        &t_alb, &t_rough, &n_ts, &t_metal
    );
    f3 base_col = had3(mat->alb, t_alb);
    float metal = fminf(fmaxf(fmaxf(mat->metallic, t_metal), 0.0f), 1.0f);
    float rough = fminf(fmaxf(t_rough * mat->rough, 0.03f), 0.98f);
    // Physically-based dielectric/metal F0 & diffuse/specular split
    f3 f0 = mk3(
        0.04f * (1.0f - metal) + base_col.x * metal,
        0.04f * (1.0f - metal) + base_col.y * metal,
        0.04f * (1.0f - metal) + base_col.z * metal
    );
    // For wet/glossy dielectric tiles (low roughness), boost specular Fresnel share smoothly
    float sf_auto = fmaxf(mat->spec_frac, metal * 0.92f + (1.0f - metal) * (0.04f + 0.50f * fmaxf(0.0f, 0.35f - rough) / 0.35f));
    sf_auto = fminf(fmaxf(sf_auto, 0.04f), 0.96f);
    mat->alb = mk3(
        base_col.x * (1.0f - 0.85f * metal),
        base_col.y * (1.0f - 0.85f * metal),
        base_col.z * (1.0f - 0.85f * metal)
    );
    mat->spec_alb = mk3(
        fmaxf(f0.x, (1.0f - metal) * 0.85f + metal * base_col.x),
        fmaxf(f0.y, (1.0f - metal) * 0.85f + metal * base_col.y),
        fmaxf(f0.z, (1.0f - metal) * 0.85f + metal * base_col.z)
    );
    mat->rough = rough;
    mat->metallic = metal;
    mat->spec_frac = sf_auto;

    if (mat->normal_strength > 1e-4f) {
        f3 n = *shade_n;
        f3 t = norm3(sub3(tang_w, mul3(n, dot3(n, tang_w))));
        f3 b = mul3(cross3(n, t), tang_sign);
        float str = mat->normal_strength;
        f3 np = norm3(add3(add3(mul3(t, n_ts.x * str), mul3(b, n_ts.y * str)), mul3(n, fmaxf(n_ts.z, 0.2f))));
        // Guard against grazing black silhouettes by keeping perturbed normal in front hemisphere
        if (dot3(np, geom_n) > 0.08f && dot3(np, ray_d) < -0.02f) {
            *shade_n = np;
        }
    }
}

__inline__ __device__ f3 eval_env_sky_base(f3 d, const float* __restrict__ env) {
    float dy = fmaxf(d.y, 0.0f);
    // Physically-inspired Rayleigh zenith-to-horizon scattering + warm horizon haze
    float t_ray = powf(fminf(fmaxf(d.y * 0.5f + 0.5f, 0.0f), 1.0f), 0.62f);
    f3 hor = mk3(env[8], env[9], env[10]);
    f3 zen = mk3(env[11], env[12], env[13]);
    f3 col = mk3(
        hor.x + (zen.x - hor.x) * t_ray,
        hor.y + (zen.y - hor.y) * t_ray,
        hor.z + (zen.z - hor.z) * t_ray
    );
    // Forward Mie solar aureole halo around the sun disk (only when sun is active)
    float sun_sum = env[4] + env[5] + env[6];
    if (sun_sum > 1e-4f) {
        f3 sdir = mk3(env[0], env[1], env[2]);
        float cos_s = fmaxf(dot3(d, sdir), 0.0f);
        float mie_broad = powf(cos_s, 8.0f) * 0.032f;
        float mie_aureole = powf(cos_s, 48.0f) * 0.14f;
        float horizon_glow = expf(-dy * 6.0f) * (0.04f + 0.08f * cos_s * cos_s);
        float w_mie = mie_broad + mie_aureole + horizon_glow;
        col.x += env[4] * w_mie;
        col.y += env[5] * w_mie;
        col.z += env[6] * w_mie;
    }
    return col;
}

__inline__ __device__ float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_theta, 1e-4f);
    return (1.0f - g2) / (12.5663706f * denom * sqrtf(denom));
}

__inline__ __device__ f3 eval_env_sky_full(f3 d, const float* __restrict__ env) {
    f3 col = eval_env_sky_base(d, env);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(d, sdir) >= env[3]) {
        col = add3(col, mk3(env[4], env[5], env[6]));
    }
    return col;
}

// ---- Two-Level TLAS/BLAS Ray Intersection ----

__inline__ __device__ bool aabb_hit_f(f3 o, f3 inv_d, float3 bmin, float3 bmax, float tmax, float* t_near_out) {
    if (bmin.x > bmax.x) return false;
    float t0 = 0.0f, t1 = tmax;
    float x0 = (bmin.x - o.x) * inv_d.x, x1 = (bmax.x - o.x) * inv_d.x;
    t0 = fmaxf(t0, fminf(x0, x1)); t1 = fminf(t1, fmaxf(x0, x1));
    float y0 = (bmin.y - o.y) * inv_d.y, y1 = (bmax.y - o.y) * inv_d.y;
    t0 = fmaxf(t0, fminf(y0, y1)); t1 = fminf(t1, fmaxf(y0, y1));
    float z0 = (bmin.z - o.z) * inv_d.z, z1 = (bmax.z - o.z) * inv_d.z;
    t0 = fmaxf(t0, fminf(z0, z1)); t1 = fminf(t1, fmaxf(z0, z1));
    *t_near_out = t0;
    return (t1 >= t0 && t1 >= 0.0f);
}

__inline__ __device__ bool tri_hit_mt(
    f3 o, f3 d, f3 v0, f3 e1, f3 e2, float tmax, float* t_out, float* u_out, float* v_out
) {
    f3 p = cross3(d, e2);
    float det = dot3(e1, p);
    if (fabsf(det) < 1e-10f) return false;
    float inv_det = 1.0f / det;
    f3 tvec = sub3(o, v0);
    float u = dot3(tvec, p) * inv_det;
    if (u < 0.0f || u > 1.0f) return false;
    f3 q = cross3(tvec, e1);
    float v = dot3(d, q) * inv_det;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = dot3(e2, q) * inv_det;
    if (t > 1e-5f && t < tmax) {
        *t_out = t; *u_out = u; *v_out = v;
        return true;
    }
    return false;
}

struct TlasHit {
    bool found;
    float t, u, v;
    unsigned int inst_slot;
    unsigned int inst_id;
    unsigned int tri_idx;
    unsigned int mat_id;
    f3 pos;
    f3 prev_pos;
    f3 geom_n;
    f3 shade_n;
    f3 tang_w;
    float tang_sign;
    float uv_u, uv_v;
    float area;
};

__device__ TlasHit tlas_intersect_closest(
    f3 ro, f3 rd, float tmax,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade
) {
    TlasHit best;
    best.found = false;
    best.t = tmax;
    best.u = 0.0f; best.v = 0.0f;
    best.inst_slot = 0U; best.inst_id = 0U; best.tri_idx = 0U; best.mat_id = 0U;

    f3 inv_d = mk3(
        fabsf(rd.x) > 1e-8f ? 1.0f / rd.x : (rd.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.y) > 1e-8f ? 1.0f / rd.y : (rd.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.z) > 1e-8f ? 1.0f / rd.z : (rd.z >= 0.0f ? 1e8f : -1e8f)
    );

    unsigned int t_stk_ref[32];
    unsigned int t_stk_cnt[32];
    int t_sp = 0;
    t_stk_ref[t_sp] = 0U; t_stk_cnt[t_sp] = 0U; t_sp++;
    f3 best_local_p = mk3(0.0f, 0.0f, 0.0f);

    while (t_sp > 0) {
        t_sp--;
        unsigned int ref_id = t_stk_ref[t_sp];
        unsigned int cnt = t_stk_cnt[t_sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                unsigned int islot = ref_id + k;
                const float* inst = tlas_instances + islot * 40;
                f3 lo = affine_pt(inst, ro);
                f3 ld = affine_vec(inst, rd);
                f3 linv = mk3(
                    fabsf(ld.x) > 1e-8f ? 1.0f / ld.x : (ld.x >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.y) > 1e-8f ? 1.0f / ld.y : (ld.y >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.z) > 1e-8f ? 1.0f / ld.z : (ld.z >= 0.0f ? 1e8f : -1e8f)
                );
                unsigned int blas_root = __float_as_uint(inst[36]);
                unsigned int mat_ovr = __float_as_uint(inst[38]);
                unsigned int iid = __float_as_uint(inst[39]);

                unsigned int b_stk_ref[32];
                unsigned int b_stk_cnt[32];
                int b_sp = 0;
                b_stk_ref[b_sp] = blas_root; b_stk_cnt[b_sp] = 0U; b_sp++;
                while (b_sp > 0) {
                    b_sp--;
                    unsigned int bref = b_stk_ref[b_sp];
                    unsigned int bcnt = b_stk_cnt[b_sp];
                    if (bcnt > 0U) {
                        for (unsigned int tk = 0U; tk < bcnt; ++tk) {
                            unsigned int ti = bref + tk;
                            const float4* tp = (const float4*)(blas_tri_isect + ti * 12);
                            float4 a = __ldg(&tp[0]), b = __ldg(&tp[1]), c = __ldg(&tp[2]);
                            float ht, hu, hv;
                            if (tri_hit_mt(lo, ld, mk3(a.x, a.y, a.z), mk3(b.x, b.y, b.z), mk3(c.x, c.y, c.z), best.t, &ht, &hu, &hv)) {
                                best.found = true;
                                best.t = ht; best.u = hu; best.v = hv;
                                best.inst_slot = islot;
                                best.inst_id = iid;
                                best.tri_idx = ti;
                                best.mat_id = (mat_ovr != NO_MAT_OVR) ? mat_ovr : __float_as_uint(a.w);
                                best_local_p = add3(lo, mul3(ld, ht));
                            }
                        }
                        continue;
                    }
                    const float4* bnp = (const float4*)(blas_nodes + bref * 16);
                    float4 n0 = __ldg(&bnp[0]), n1 = __ldg(&bnp[1]), n2 = __ldg(&bnp[2]), n3 = __ldg(&bnp[3]);
                    float btl, btr;
                    bool bhl = aabb_hit_f(lo, linv, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), best.t, &btl);
                    bool bhr = aabb_hit_f(lo, linv, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), best.t, &btr);
                    unsigned int blr = __float_as_uint(n0.w), blc = __float_as_uint(n1.w);
                    unsigned int brr = __float_as_uint(n2.w), brc = __float_as_uint(n3.w);
                    if (blr == 0xFFFFFFFFU) bhl = false;
                    if (brr == 0xFFFFFFFFU) bhr = false;
                    if (bhl && bhr) {
                        if (btl <= btr) {
                            if (b_sp < 30) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                        } else {
                            if (b_sp < 30) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                        }
                    } else if (bhl) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhr) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                    }
                }
            }
            continue;
        }

        const float4* tnp = (const float4*)(tlas_nodes + ref_id * 16);
        float4 n0 = __ldg(&tnp[0]), n1 = __ldg(&tnp[1]), n2 = __ldg(&tnp[2]), n3 = __ldg(&tnp[3]);
        float tl, tr;
        bool hl = aabb_hit_f(ro, inv_d, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), best.t, &tl);
        bool hr = aabb_hit_f(ro, inv_d, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), best.t, &tr);
        unsigned int lr = __float_as_uint(n0.w), lc = __float_as_uint(n1.w);
        unsigned int rr = __float_as_uint(n2.w), rc = __float_as_uint(n3.w);
        if (lr == 0xFFFFFFFFU) hl = false;
        if (rr == 0xFFFFFFFFU) hr = false;
        if (hl && hr) {
            if (tl <= tr) {
                if (t_sp < 30) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
            } else {
                if (t_sp < 30) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
            }
        } else if (hl) {
            if (t_sp < 31) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hr) {
            if (t_sp < 31) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
        }
    }

    if (best.found) {
        best.pos = add3(ro, mul3(rd, best.t));
        const float* inst = tlas_instances + best.inst_slot * 40;
        const float* w2o = inst + 0;
        const float* o2w = inst + 12;
        const float* prev_o2w = inst + 24;
        best.prev_pos = affine_pt(prev_o2w, best_local_p);

        const float4* ip = (const float4*)(blas_tri_isect + best.tri_idx * 12);
        f3 e1_l = mk3(ip[1].x, ip[1].y, ip[1].z);
        f3 e2_l = mk3(ip[2].x, ip[2].y, ip[2].z);
        f3 gn = affine_norm_inv(w2o, cross3(e1_l, e2_l));
        if (dot3(gn, rd) > 0.0f) gn = mul3(gn, -1.0f);
        best.geom_n = gn;

        const float4* sp = (const float4*)(blas_tri_shade + best.tri_idx * 20);
        float4 s0 = __ldg(&sp[0]), s1 = __ldg(&sp[1]), s2 = __ldg(&sp[2]), s3 = __ldg(&sp[3]), s4 = __ldg(&sp[4]);
        float w0 = 1.0f - best.u - best.v;
        f3 sn_l = add3(mul3(mk3(s0.x, s0.y, s0.z), w0), add3(mul3(mk3(s1.x, s1.y, s1.z), best.u), mul3(mk3(s2.x, s2.y, s2.z), best.v)));
        f3 sn = affine_norm_inv(w2o, sn_l);
        if (dot3(sn, rd) > 0.0f) sn = mul3(sn, -1.0f);
        best.shade_n = sn;

        best.uv_u = s0.w * w0 + s2.w * best.u + s4.x * best.v;
        best.uv_v = s1.w * w0 + s3.w * best.u + s4.y * best.v;
        best.tang_w = norm3(affine_vec(o2w, mk3(s3.x, s3.y, s3.z)));
        best.tang_sign = s4.z;
        best.area = s4.w;
    }
    return best;
}

__device__ bool tlas_occluded(
    f3 ro, f3 rd, float tmax,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect
) {
    f3 inv_d = mk3(
        fabsf(rd.x) > 1e-8f ? 1.0f / rd.x : (rd.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.y) > 1e-8f ? 1.0f / rd.y : (rd.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.z) > 1e-8f ? 1.0f / rd.z : (rd.z >= 0.0f ? 1e8f : -1e8f)
    );
    unsigned int t_stk_ref[32];
    unsigned int t_stk_cnt[32];
    int t_sp = 0;
    t_stk_ref[t_sp] = 0U; t_stk_cnt[t_sp] = 0U; t_sp++;

    while (t_sp > 0) {
        t_sp--;
        unsigned int ref_id = t_stk_ref[t_sp];
        unsigned int cnt = t_stk_cnt[t_sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                const float* inst = tlas_instances + (ref_id + k) * 40;
                f3 lo = affine_pt(inst, ro);
                f3 ld = affine_vec(inst, rd);
                f3 linv = mk3(
                    fabsf(ld.x) > 1e-8f ? 1.0f / ld.x : (ld.x >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.y) > 1e-8f ? 1.0f / ld.y : (ld.y >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.z) > 1e-8f ? 1.0f / ld.z : (ld.z >= 0.0f ? 1e8f : -1e8f)
                );
                unsigned int blas_root = __float_as_uint(inst[36]);
                unsigned int b_stk_ref[32];
                unsigned int b_stk_cnt[32];
                int b_sp = 0;
                b_stk_ref[b_sp] = blas_root; b_stk_cnt[b_sp] = 0U; b_sp++;
                while (b_sp > 0) {
                    b_sp--;
                    unsigned int bref = b_stk_ref[b_sp];
                    unsigned int bcnt = b_stk_cnt[b_sp];
                    if (bcnt > 0U) {
                        for (unsigned int tk = 0U; tk < bcnt; ++tk) {
                            const float4* tp = (const float4*)(blas_tri_isect + (bref + tk) * 12);
                            float4 a = __ldg(&tp[0]), b = __ldg(&tp[1]), c = __ldg(&tp[2]);
                            float ht, hu, hv;
                            if (tri_hit_mt(lo, ld, mk3(a.x, a.y, a.z), mk3(b.x, b.y, b.z), mk3(c.x, c.y, c.z), tmax, &ht, &hu, &hv)) {
                                return true;
                            }
                        }
                        continue;
                    }
                    const float4* bnp = (const float4*)(blas_nodes + bref * 16);
                    float4 n0 = __ldg(&bnp[0]), n1 = __ldg(&bnp[1]), n2 = __ldg(&bnp[2]), n3 = __ldg(&bnp[3]);
                    float btl, btr;
                    bool bhl = aabb_hit_f(lo, linv, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), tmax, &btl);
                    bool bhr = aabb_hit_f(lo, linv, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), tmax, &btr);
                    unsigned int blr = __float_as_uint(n0.w), blc = __float_as_uint(n1.w);
                    unsigned int brr = __float_as_uint(n2.w), brc = __float_as_uint(n3.w);
                    if (blr == 0xFFFFFFFFU) bhl = false;
                    if (brr == 0xFFFFFFFFU) bhr = false;
                    if (bhl && bhr) {
                        if (b_sp < 30) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhl) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhr) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                    }
                }
            }
            continue;
        }
        const float4* tnp = (const float4*)(tlas_nodes + ref_id * 16);
        float4 n0 = __ldg(&tnp[0]), n1 = __ldg(&tnp[1]), n2 = __ldg(&tnp[2]), n3 = __ldg(&tnp[3]);
        float tl, tr;
        bool hl = aabb_hit_f(ro, inv_d, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), tmax, &tl);
        bool hr = aabb_hit_f(ro, inv_d, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), tmax, &tr);
        unsigned int lr = __float_as_uint(n0.w), lc = __float_as_uint(n1.w);
        unsigned int rr = __float_as_uint(n2.w), rc = __float_as_uint(n3.w);
        if (lr == 0xFFFFFFFFU) hl = false;
        if (rr == 0xFFFFFFFFU) hr = false;
        if (hl && hr) {
            if (t_sp < 30) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hl) {
            if (t_sp < 31) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hr) {
            if (t_sp < 31) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
        }
    }
    return false;
}

// Stratified Shadowed Volumetric Sun God-Rays (Henyey-Greenstein Mie forward scattering).
// Mathematically identical unbiased expectation between real-time (2 steps + SVGF) and 512-spp MC (4 steps)!
__device__ f3 eval_volumetric_sun_shafts(
    f3 ro, f3 rd, float t_hit, const float* __restrict__ env,
    unsigned long long* rng, int n_steps,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect
) {
    float fog_t = env[7];
    float sun_sum = env[4] + env[5] + env[6];
    if (fog_t <= 1e-4f || sun_sum <= 1e-4f || n_steps <= 0) {
        return mk3(0.0f, 0.0f, 0.0f);
    }
    float t_max = fminf(t_hit, 28.0f);
    if (t_max <= 0.05f) return mk3(0.0f, 0.0f, 0.0f);

    f3 sdir = mk3(env[0], env[1], env[2]);
    f3 srad = mk3(env[4], env[5], env[6]);
    f3 sig_s = mk3(env[15], env[16], env[17]);
    float g = fminf(fmaxf(env[14], 0.0f), 0.82f);
    float phase = hg_phase(dot3(rd, sdir), g);
    // Physically scaled sun-disk solid-angle factor * Mie phase
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float coeff = phase * sun_sa * 4.5f;
    float dt = t_max / (float)n_steps;

    f3 acc = mk3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < n_steps; ++i) {
        float s = ((float)i + rng_f32(rng)) * dt;
        f3 ps = add3(ro, mul3(rd, s));
        if (!tlas_occluded(ps, sdir, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) {
            float tr = expf(-fog_t * s);
            float w = tr * dt * coeff;
            acc.x += w * sig_s.x * srad.x;
            acc.y += w * sig_s.y * srad.y;
            acc.z += w * sig_s.z * srad.z;
        }
    }
    return acc;
}

// ---- Split Diffuse + GGX Specular BSDF ----

// Runtime-selectable GGX roughness^2 floor (exp_041b):
// default 0.012f (legacy frosted rough >= 0.1095) preserves exp_041 parity;
// fast_opts & 1024 (or explicit set_ggx_alpha_min) sets 0.001f (true mirror rough >= 0.0316).
__device__ float g_ggx_alpha_min = 0.012f;

extern "C" __global__ void tlas_set_ggx_alpha_min_kernel(float val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        g_ggx_alpha_min = val;
    }
}

__inline__ __device__ float ggx_d_f(float ndoth, float alpha2) {
    float sin2 = fmaxf(1.0f - ndoth * ndoth, 0.0f);
    float d = sin2 + ndoth * ndoth * alpha2;
    return alpha2 / fmaxf(3.14159265f * d * d, 1e-18f);
}
__inline__ __device__ float ggx_g1_f(float ndotv, float alpha2) {
    float s = sqrtf(fmaxf(alpha2 + (1.0f - alpha2) * ndotv * ndotv, 1e-8f));
    return (2.0f * ndotv) / fmaxf(ndotv + s, 1e-6f);
}

__device__ void eval_bsdf_split(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, f3 wi,
    f3* fc_diff_out, f3* fc_spec_out, float* pdf_out
) {
    float ndotwi = fmaxf(dot3(n, wi), 0.0f);
    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    if (ndotwi <= 0.0f) {
        *fc_diff_out = mk3(0.0f, 0.0f, 0.0f);
        *fc_spec_out = mk3(0.0f, 0.0f, 0.0f);
        *pdf_out = 0.0f;
        return;
    }
    float w_d = 1.0f - spec_frac;
    float w_s = spec_frac;
    float pdf_diff = ndotwi * 0.318309886f;
    *fc_diff_out = mul3(alb, w_d * pdf_diff);
    float pdf = w_d * pdf_diff;
    f3 fcs = mk3(0.0f, 0.0f, 0.0f);
    if (w_s > 1e-5f) {
        f3 h = norm3(add3(wo, wi));
        float ndoth = fmaxf(dot3(n, h), 0.0f);
        float wodoth = fmaxf(dot3(wo, h), 1e-4f);
        float widoth = fmaxf(dot3(wi, h), 0.0f);
        float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
        float alpha2 = alpha * alpha;
        float dv = ggx_d_f(ndoth, alpha2);
        float gv = ggx_g1_f(ndotwo, alpha2) * ggx_g1_f(ndotwi, alpha2);
        float om = 1.0f - widoth;
        float f_sch = om * om * om * om * om;
        // Turquin (2019) Multiple-Scattering GGX Energy Compensation (eliminates rough-metal darkening!)
        float e_ss = fminf(fmaxf(1.0f - 0.36f * rough * (1.0f - 0.45f * ndotwo), 0.38f), 1.0f);
        float ms_k = (1.0f - e_ss) / e_ss;
        float sc = (w_s * dv * gv) / fmaxf(4.0f * ndotwo, 1e-5f);
        float fx0 = spec_alb.x + (1.0f - spec_alb.x) * f_sch;
        float fy0 = spec_alb.y + (1.0f - spec_alb.y) * f_sch;
        float fz0 = spec_alb.z + (1.0f - spec_alb.z) * f_sch;
        fcs.x = sc * fx0 * fminf(1.0f + spec_alb.x * ms_k, 1.85f);
        fcs.y = sc * fy0 * fminf(1.0f + spec_alb.y * ms_k, 1.85f);
        fcs.z = sc * fz0 * fminf(1.0f + spec_alb.z * ms_k, 1.85f);
        float pdf_spec = (dv * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
        pdf += w_s * pdf_spec;
    }
    *fc_spec_out = fcs;
    *pdf_out = pdf;
}

__device__ bool sample_bsdf_full_split(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_out, f3* weight_out, float* spec_share_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u0 = rng_f32(rng), u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    f3 wi;
    if (u0 < spec_frac) {
        float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
        float alpha2 = alpha * alpha;
        float cos2 = (1.0f - u1) / fmaxf((1.0f - u1) + alpha2 * u1, 1e-18f);
        float cos_t = sqrtf(fmaxf(cos2, 0.0f));
        float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
        f3 h = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(n, cos_t)));
        wi = sub3(mul3(h, 2.0f * dot3(wo, h)), wo);
    } else {
        float r = sqrtf(u1);
        float z = sqrtf(fmaxf(1.0f - u1, 0.0f));
        wi = add3(add3(mul3(tx, r * cp), mul3(bx, r * sp)), mul3(n, z));
    }
    if (dot3(n, wi) <= 1e-5f) return false;
    f3 fcd, fcs; float pdf;
    eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &pdf);
    if (pdf <= 1e-7f) return false;
    float ld = lum3(fcd), ls = lum3(fcs);
    *spec_share_out = ls / fmaxf(ld + ls, 1e-7f);
    *wi_out = wi; *pdf_out = pdf; *weight_out = mul3(add3(fcd, fcs), 1.0f / pdf);
    return true;
}

__device__ bool sample_bsdf_full(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_out, f3* weight_out
) {
    float dummy_rs = 0.0f;
    return sample_bsdf_full_split(alb, spec_alb, rough, spec_frac, n, wo, rng, wi_out, pdf_out, weight_out, &dummy_rs);
}

__device__ bool sample_bsdf_dual_weights(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_out, f3* bw_diff_out, f3* bw_spec_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u0 = rng_f32(rng), u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    f3 wi;
    if (u0 < spec_frac) {
        float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
        float alpha2 = alpha * alpha;
        float cos2 = (1.0f - u1) / fmaxf((1.0f - u1) + alpha2 * u1, 1e-18f);
        float cos_t = sqrtf(fmaxf(cos2, 0.0f));
        float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
        f3 h = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(n, cos_t)));
        wi = sub3(mul3(h, 2.0f * dot3(wo, h)), wo);
    } else {
        float r = sqrtf(u1);
        float z = sqrtf(fmaxf(1.0f - u1, 0.0f));
        wi = add3(add3(mul3(tx, r * cp), mul3(bx, r * sp)), mul3(n, z));
    }
    if (dot3(n, wi) <= 1e-5f) return false;
    f3 fcd, fcs; float pdf;
    eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &pdf);
    if (pdf <= 1e-7f) return false;
    *wi_out = wi;
    *pdf_out = pdf;
    *bw_diff_out = mul3(fcd, 1.0f / pdf);
    *bw_spec_out = mul3(fcs, 1.0f / pdf);
    return true;
}

// Pure GGX Specular Lobe sampler (used in gi_mode = 2 SplitLobe!)
__device__ bool sample_ggx_spec_only(
    f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_spec_out, f3* spec_weight_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
    float alpha2 = alpha * alpha;
    float cos2 = (1.0f - u1) / fmaxf((1.0f - u1) + alpha2 * u1, 1e-18f);
    float cos_t = sqrtf(fmaxf(cos2, 0.0f));
    float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
    f3 h = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(n, cos_t)));
    f3 wi = sub3(mul3(h, 2.0f * dot3(wo, h)), wo);
    float ndotwi = dot3(n, wi);
    if (ndotwi <= 1e-5f) return false;

    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    float ndoth = fmaxf(dot3(n, h), 1e-5f);
    float wodoth = fmaxf(dot3(wo, h), 1e-4f);
    float widoth = fmaxf(dot3(wi, h), 0.0f);
    float dv = ggx_d_f(ndoth, alpha2);
    float gv = ggx_g1_f(ndotwo, alpha2) * ggx_g1_f(ndotwi, alpha2);
    float pdf_spec = (dv * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
    if (pdf_spec <= 1e-7f) return false;
    float om = 1.0f - widoth;
    float f_sch = om * om * om * om * om;
    // Turquin (2019) Multiple-Scattering GGX Energy Compensation (exact parity with eval_bsdf_split!)
    float e_ss = fminf(fmaxf(1.0f - 0.36f * rough * (1.0f - 0.45f * ndotwo), 0.38f), 1.0f);
    float ms_k = (1.0f - e_ss) / e_ss;
    // Exact fc_spec / pdf_spec = spec_frac * F_ms * G * (wo.h) / (n.wo * n.h)
    float sc = fminf((spec_frac * gv * wodoth) / fmaxf(ndotwo * ndoth, 1e-5f), 4.0f);
    float fx0 = spec_alb.x + (1.0f - spec_alb.x) * f_sch;
    float fy0 = spec_alb.y + (1.0f - spec_alb.y) * f_sch;
    float fz0 = spec_alb.z + (1.0f - spec_alb.z) * f_sch;
    *wi_out = wi;
    *pdf_spec_out = pdf_spec;
    *spec_weight_out = mk3(
        sc * fx0 * fminf(1.0f + spec_alb.x * ms_k, 1.85f),
        sc * fy0 * fminf(1.0f + spec_alb.y * ms_k, 1.85f),
        sc * fz0 * fminf(1.0f + spec_alb.z * ms_k, 1.85f)
    );
    return true;
}

// ---- O(1) Walker's Alias Table vs O(log N) Binary Search Emissive Sampling ----

__inline__ __device__ int sample_emissive_o1_or_cdf(
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias, float u
) {
    if (num_emit <= 1) return 0;
    if (use_alias) {
        float f = fminf(fmaxf(u, 0.0f), 0.9999998f) * (float)num_emit;
        int idx = min((int)f, num_emit - 1);
        float rem = f - (float)idx;
        float2 al = __ldg(&emissive_alias[idx]);
        return (rem < al.x) ? idx : (int)__float_as_uint(al.y);
    }
    int lo = 0, hi = num_emit - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (__ldg(&emissives[mid * 16 + 7]) < u) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__inline__ __device__ void sample_tri_bary(float u1, float u2, float* bu_out, float* bv_out) {
    float su = sqrtf(u1);
    *bu_out = 1.0f - su;
    *bv_out = u2 * su;
}

__device__ f3 sample_sun_dir(f3 sun_dir, float cos_half, float u1, float u2) {
    f3 tx, bx;
    onb_f(sun_dir, &tx, &bx);
    float cos_t = (1.0f - u1) + u1 * cos_half;
    float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    return norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(sun_dir, cos_t)));
}

__device__ void eval_light_candidate_split(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    int ltype, int tri_idx, float lu, float lv,
    const float* __restrict__ emissives, int num_emit, const float* __restrict__ env,
    f3* rad_diff_out, f3* rad_spec_out, f3* wi_out, float* dist_out, float* area_pdf_out
) {
    if (ltype == 2) {
        f3 s_dir = mk3(env[0], env[1], env[2]);
        float cos_h = env[3];
        f3 wi = sample_sun_dir(s_dir, cos_h, lu, lv);
        *wi_out = wi;
        *dist_out = 1e6f;
        float sun_sa = 6.283185307f * fmaxf(1.0f - cos_h, 1e-5f);
        *area_pdf_out = 1.0f / sun_sa;
        if (dot3(n, wi) <= 1e-5f) {
            *rad_diff_out = mk3(0.0f, 0.0f, 0.0f);
            *rad_spec_out = mk3(0.0f, 0.0f, 0.0f);
            return;
        }
        f3 fcd, fcs; float bpdf;
        eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &bpdf);
        f3 srad = mk3(env[4], env[5], env[6]);
        *rad_diff_out = had3(fcd, srad);
        *rad_spec_out = had3(fcs, srad);
        return;
    }
    const float4* ep = (const float4*)(emissives + tri_idx * 16);
    float4 e0 = __ldg(&ep[0]), e1p = __ldg(&ep[1]), e2p = __ldg(&ep[2]), e3p = __ldg(&ep[3]);
    f3 v0 = mk3(e0.x, e0.y, e0.z);
    float area = e0.w;
    f3 e1 = mk3(e1p.x, e1p.y, e1p.z);
    f3 e2 = mk3(e2p.x, e2p.y, e2p.z);
    float p_sel = fmaxf(e2p.w, 1e-7f);
    f3 emit = mk3(e3p.x, e3p.y, e3p.z);
    f3 ln = norm3(cross3(e1, e2));

    f3 y = add3(v0, add3(mul3(e1, lu), mul3(e2, lv)));
    f3 tol = sub3(y, x);
    float d2 = fmaxf(dot3(tol, tol), 1e-6f);
    float dist = sqrtf(d2);
    f3 wi = mul3(tol, 1.0f / dist);
    *wi_out = wi;
    *dist_out = dist;
    float cos_l = fabsf(dot3(ln, wi));
    if (cos_l <= 1e-5f || dot3(n, wi) <= 1e-5f) {
        *area_pdf_out = 1e8f;
        *rad_diff_out = mk3(0.0f, 0.0f, 0.0f);
        *rad_spec_out = mk3(0.0f, 0.0f, 0.0f);
        return;
    }
    *area_pdf_out = (p_sel * d2) / fmaxf(area * cos_l, 1e-8f);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &bpdf);
    *rad_diff_out = had3(fcd, emit);
    *rad_spec_out = had3(fcs, emit);
}

__inline__ __device__ f3 eff_albedo_pbr(f3 alb, f3 spec_alb, float sf) {
    float wd = 1.0f - sf;
    return mk3(
        wd * alb.x + sf * spec_alb.x,
        wd * alb.y + sf * spec_alb.y,
        wd * alb.z + sf * spec_alb.z
    );
}

__inline__ __device__ void write_soa_q(
    float* q_geom, float* q_thru, int stride, int idx,
    f3 pos, f3 wo, f3 n, f3 alb, float rough, float spec_frac, f3 thru
) {
    q_geom[0 * stride + idx] = pos.x; q_geom[1 * stride + idx] = pos.y; q_geom[2 * stride + idx] = pos.z;
    q_geom[3 * stride + idx] = wo.x;  q_geom[4 * stride + idx] = wo.y;  q_geom[5 * stride + idx] = wo.z;
    q_geom[6 * stride + idx] = n.x;   q_geom[7 * stride + idx] = n.y;   q_geom[8 * stride + idx] = n.z;
    q_geom[9 * stride + idx] = alb.x; q_geom[10 * stride + idx] = alb.y; q_geom[11 * stride + idx] = alb.z;
    q_geom[12 * stride + idx] = rough;
    q_geom[13 * stride + idx] = spec_frac;
    q_geom[14 * stride + idx] = fabsf(dot3(n, wo));
    q_geom[15 * stride + idx] = 1.0f;
    q_thru[0 * stride + idx] = thru.x;
    q_thru[1 * stride + idx] = thru.y;
    q_thru[2 * stride + idx] = thru.z;
}

// ---- Kernel 1: Primary G-Buffer (TLAS/BLAS + PBR Texture Atlas + Exact Dynamic Object Motion Vectors) ----

extern "C" __global__ void tlas_gbuffer_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float jx, float jy, float pjx, float pjy,
    float4* __restrict__ g_pos_t,
    float4* __restrict__ g_norm_r,
    float4* __restrict__ g_diff_alb,
    float4* __restrict__ g_spec_alb,
    float4* __restrict__ g_emit,
    unsigned int* __restrict__ g_mat_id,
    float2* __restrict__ g_motion,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W;
    int y = pix / W;
    float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    TlasHit hit = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    if (!hit.found) {
        f3 sky = eval_env_sky_full(d, env);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_norm_r[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        g_diff_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_spec_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_emit[pix] = make_float4(sky.x, sky.y, sky.z, 1.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        g_motion[pix] = make_float2(0.0f, 0.0f);
        return;
    }

    PbrMat mat = load_raw_mat(mats, hit.mat_id);
    f3 shade_n = hit.shade_n;
    resolve_textured_pbr(&mat, &shade_n, hit.geom_n, hit.tang_w, hit.tang_sign, hit.uv_u, hit.uv_v, d, atlas_ar, atlas_nm, num_textures);

    float fog_t = env[7];
    float t_vis = (fog_t > 1e-6f) ? expf(-fog_t * hit.t) : 1.0f;

    g_pos_t[pix] = make_float4(hit.pos.x, hit.pos.y, hit.pos.z, hit.t);
    g_norm_r[pix] = make_float4(shade_n.x, shade_n.y, shade_n.z, mat.rough);
    g_diff_alb[pix] = make_float4(mat.alb.x, mat.alb.y, mat.alb.z, 1.0f - mat.spec_frac);
    g_spec_alb[pix] = make_float4(mat.spec_alb.x, mat.spec_alb.y, mat.spec_alb.z, mat.spec_frac);
    g_emit[pix] = make_float4(mat.emit.x * t_vis, mat.emit.y * t_vis, mat.emit.z * t_vis, t_vis);
    g_mat_id[pix] = ((hit.inst_id & 0xFFFFU) << 16) | (hit.mat_id & 0xFFFFU);

    // Exact dynamic object + camera motion vector using prev_obj_to_world * local_hit!
    f3 rel = sub3(hit.prev_pos, mk3(pcx, pcy, pcz));
    float pz = dot3(rel, mk3(pfx_u, pfy_u, pfz_u));
    if (pz > 1e-4f) {
        float px_ndc = dot3(rel, mk3(prx_u, pry_u, prz_u)) * prev_inv_half_w / pz;
        float py_ndc = dot3(rel, mk3(pux_u, puy_u, puz_u)) * prev_inv_half_h / pz;
        float prev_px = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
        float prev_py = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
        g_motion[pix] = make_float2(prev_px - (float)x, prev_py - (float)y);
    } else {
        g_motion[pix] = make_float2(1e6f, 1e6f);
    }
}

// ---- Kernel 2A: ReSTIR DI Pass 1 (O(1) Alias Table RIS + Visibility + Temporal Reuse) ----

extern "C" __global__ void tlas_restir_initial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ res_a_prev,
    const float4* __restrict__ res_b_prev,
    float4* __restrict__ res_a_mid,
    float4* __restrict__ res_b_mid,
    float cx, float cy, float cz,
    int W, int H, int has_prev, int use_restir, int separate_sun, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && (!has_sun || separate_sun != 0)) {
        res_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 1ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    unsigned int r_code = 0U;
    float r_u = 0.0f, r_v = 0.0f, r_w_sum = 0.0f, r_phat = 0.0f, r_M = 0.0f;

    float p_sun_prob = (has_sun && separate_sun == 0) ? (num_emit > 0 ? 0.35f : 1.0f) : 0.0f;
    const int M_CAND = use_restir ? 8 : 1;
    for (int k = 0; k < M_CAND; ++k) {
        int ltype = (rng_f32(&rng) < p_sun_prob) ? 2 : 1;
        int tid = 0;
        float cu, cv;
        if (ltype == 1) {
            tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
            sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &cu, &cv);
        } else {
            cu = rng_f32(&rng); cv = rng_f32(&rng);
        }
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, ltype, tid, cu, cv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        float p_mix_pdf = (ltype == 2) ? (fmaxf(p_sun_prob, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun_prob, 1e-4f) * apdf);
        float phat = lum3(add3(rd_c, rs_c));
        float w_cand = (p_mix_pdf > 1e-8f) ? (phat / p_mix_pdf) : 0.0f;
        r_w_sum += w_cand;
        r_M += 1.0f;
        if (r_w_sum > 0.0f && rng_f32(&rng) * r_w_sum < w_cand) {
            r_code = ((unsigned int)ltype << 24) | ((unsigned int)tid & 0x00FFFFFFU);
            r_u = cu; r_v = cv; r_phat = phat;
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (r_w_sum / (r_phat * r_M)) : 0.0f;

    // Shadow visibility test
    if (W_fin > 0.0f) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f && tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) {
            W_fin = 0.0f;
            r_w_sum = 0.0f;
            r_phat = 0.0f;
        }
    }

    // Temporal reservoir reuse via dynamic motion vectors (unbiased zero-weight r_M += pM!)
    float from_temporal = 0.0f;
    if ((use_restir == 1 || use_restir == 2) && has_prev) {
        float2 mv = g_motion[pix];
        int x = pix % W, y = pix / W;
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t_prev[qpix];
            float4 nr_q = g_norm_r_prev[qpix];
            unsigned int m_q = g_mat_id_prev[qpix];
            if (pt_q.w > 0.0f && m_q == mid_full && dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) > 0.88f &&
                fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) < 0.06f) {
                float4 pa = res_a_prev[qpix];
                float4 pb = res_b_prev[qpix];
                unsigned int p_code = __float_as_uint(pa.x);
                float pW = pa.w;
                float pM = fminf(pb.y, 16.0f);
                if (pM > 0.0f) {
                    float w_prev = 0.0f, ph_cur = 0.0f;
                    if (pW > 0.0f && p_code != 0U) {
                        int lt = (int)(p_code >> 24);
                        int tid = (int)(p_code & 0x00FFFFFFU);
                        if (lt == 2 || tid < num_emit) {
                            f3 rd_c, rs_c, wi; float dist, apdf;
                            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, pa.y, pa.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
                            ph_cur = lum3(add3(rd_c, rs_c));
                            w_prev = ph_cur * pW * pM;
                        }
                    }
                    float w_comb = r_phat * W_fin * r_M + w_prev;
                    r_M += pM;
                    if (w_comb > 0.0f && rng_f32(&rng) * w_comb < w_prev) {
                        r_code = p_code; r_u = pa.y; r_v = pa.z; r_phat = ph_cur;
                        from_temporal = 1.0f;
                    }
                    W_fin = (r_phat > 1e-8f) ? (w_comb / (r_phat * r_M)) : 0.0f;
                }
            }
        }
    }

    res_a_mid[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_mid[pix] = make_float4(r_phat, r_M, sf, from_temporal);
}

// ---- Kernel 2B: ReSTIR DI Spatial Reuse + Separate Diffuse & Specular Direct Demodulation ----

extern "C" __global__ void tlas_restir_spatial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ diff_irrad_out,
    float4* __restrict__ spec_irrad_out,
    const float4* __restrict__ sun_vis_in,
    float4* __restrict__ direct_diff_out,
    float4* __restrict__ vol_shaft_out,
    float cx, float cy, float cz,
    int W, int H, int use_restir, int dual_lobe, int gi_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (direct_diff_out != nullptr) direct_diff_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (vol_shaft_out != nullptr) vol_shaft_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    float4 ca = res_a_mid[pix];
    float4 cb = res_b_mid[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const float rad_sp = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 9.0f : 10.0f;
    const float nd_min = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 0.88f : 0.88f;
    const float rz_max = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 0.05f : 0.06f;
    if (use_restir == 1 || use_restir == 3) {
        int sp_iters = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 4 : 3;
        for (int k = 0; k < sp_iters; ++k) {
            float ang = 6.283185307f * rng_f32(&rng);
            float rr = rad_sp * sqrtf(rng_f32(&rng));
            int qx = x + (int)llroundf(rr * cosf(ang));
            int qy = y + (int)llroundf(rr * sinf(ang));
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t[qpix];
            float4 nr_q = g_norm_r[qpix];
            if (pt_q.w < 0.0f) continue;
            if (g_mat_id[qpix] != mid_full) continue;
            if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < nd_min) continue;
            if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > rz_max) continue;

            float4 na = res_a_mid[qpix];
            float4 nb = res_b_mid[qpix];
            unsigned int n_code = __float_as_uint(na.x);
            float nW = na.w, nM = fminf(nb.y, 16.0f);
            if (nM <= 0.0f) continue;
            // CRITICAL UNBIASED FIX: always accumulate r_M for geometrically valid neighbors even if nW == 0
            r_M += nM;
            if (nW <= 0.0f || n_code == 0U) continue;
            int lt = (int)(n_code >> 24);
            int tid = (int)(n_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, na.y, na.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float ph_here = lum3(add3(rd_c, rs_c));
            float wn = ph_here * nW * nM;
            w_sum += wn;
            if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
                r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
                from_neighbor = true;
            }
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    f3 direct_diff = mk3(0.0f, 0.0f, 0.0f);
    f3 direct_spec = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f && r_code != 0U) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        bool occ = from_neighbor ? tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect) : false;
        if (occ) {
            W_fin = 0.0f;
        } else {
            float fog_t = env[7];
            float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float sc = W_fin * t_med * t_cam;
            bool do_mis_d = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
            float p_sun = (has_sun && sun_vis_in == nullptr) ? (num_emit > 0 ? 0.35f : 1.0f) : 0.0f;
            float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
            float w_mis_d = 1.0f;
            if (do_mis_d) {
                float pdf_d_mis = fmaxf(dot3(norm, wi), 0.0f) * 0.318309886f;
                w_mis_d = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_d_mis * pdf_d_mis, 1e-12f);
            }
            direct_diff = mul3(rd_c, sc * w_mis_d);
            float w_mis_s = 1.0f;
            bool do_spec_mis = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19)
                ? (sf > 0.04f && rough < 0.72f)
                : ((gi_mode == 2 || gi_mode == 4 || gi_mode == 5 || gi_mode == 6) && sf > 0.15f && rough < 0.48f);
            if (do_spec_mis) {
                f3 h = norm3(add3(wo, wi));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = mul3(rs_c, sc * w_mis_s);
        }
    }

    // Dedicated soft-disk directional sun lighting + blocker penumbra distance (when gi_mode == 6)
    float sun_blk = 0.0f;
    if (sun_vis_in != nullptr && (env[4] + env[5] + env[6]) > 1e-4f) {
        float4 sv = sun_vis_in[pix];
        sun_blk = fmaxf(sv.y, 0.0f);
        float sun_vis = fminf(fmaxf(sv.x, 0.0f), 1.0f);
        if (sun_vis > 0.005f) {
            f3 rd_s, rs_s, wi_s; float d_s, ap_s;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, 2, 0, sv.z, sv.w, emissives, num_emit, env, &rd_s, &rs_s, &wi_s, &d_s, &ap_s);
            float fog_t = env[7];
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float inv_p = (t_cam * sun_vis) / fmaxf(ap_s, 1e-4f);
            bool do_mis_d_s = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            float w_mis_ds = 1.0f;
            if (do_mis_d_s) {
                float pdf_d_s = fmaxf(dot3(norm, wi_s), 0.0f) * 0.318309886f;
                w_mis_ds = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_d_s * pdf_d_s, 1e-12f);
            }
            direct_diff = add3(direct_diff, mul3(rd_s, inv_p * w_mis_ds));
            float w_mis_s = 1.0f;
            bool do_spec_mis_s = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? (sf > 0.04f && rough < 0.72f) : (sf > 0.15f && rough < 0.48f);
            if (do_spec_mis_s) {
                f3 h = norm3(add3(wo, wi_s));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = add3(direct_spec, mul3(rs_s, inv_p * w_mis_s));
        }
    }

    // Shadowed volumetric sun god-rays (4 stratified steps -> isolated cleanly when vol_shaft_out != nullptr)
    f3 cam_o = mk3(cx, cy, cz);
    f3 ray_d = mul3(wo, -1.0f);
    f3 godray = eval_volumetric_sun_shafts(
        cam_o, ray_d, pt.w, env, &rng, 4,
        tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect
    );
    if (vol_shaft_out != nullptr) {
        vol_shaft_out[pix] = make_float4(godray.x, godray.y, godray.z, 1.0f);
    } else {
        direct_diff = add3(direct_diff, godray);
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), 0.0f, 0.0f);

    if (dual_lobe) {
        float wd = 1.0f - sf;
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
        float dm = (gi_mode == 16) ? 4096.0f : 1e9f;
        if (direct_diff_out != nullptr) {
            direct_diff_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), sun_blk);
            diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            diff_irrad_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), 1.0f);
        }
        spec_irrad_out[pix] = make_float4(fminf(direct_spec.x / sk0, dm), fminf(direct_spec.y / sk1, dm), fminf(direct_spec.z / sk2, dm), 1.0f);
    } else {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
        f3 tot = add3(direct_diff, direct_spec);
        if (direct_diff_out != nullptr) {
            direct_diff_out[pix] = make_float4(tot.x / d0, tot.y / d1, tot.z / d2, sun_blk);
            diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            diff_irrad_out[pix] = make_float4(tot.x / d0, tot.y / d1, tot.z / d2, 1.0f);
        }
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---- Secondary-hit NEE helper using O(1) Alias Table + Exact MIS ----

__device__ f3 sample_nee_tlas(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float sf,
    unsigned long long* rng,
    const float* tlas_nodes, const float* tlas_instances,
    const float* blas_nodes, const float* blas_tri_isect,
    const float* emissives, const float2* emissive_alias, int num_emit, int use_alias,
    const float* env
) {
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) return mk3(0.0f, 0.0f, 0.0f);
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    int lt = (rng_f32(rng) < p_sun) ? 2 : 1;
    int tid = 0;
    float lu, lv;
    if (lt == 1) {
        tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(rng));
        sample_tri_bary(rng_f32(rng), rng_f32(rng), &lu, &lv);
    } else {
        lu = rng_f32(rng); lv = rng_f32(rng);
    }
    f3 rd_c, rs_c, wi; float dist, apdf;
    eval_light_candidate_split(x, n, wo, alb, spec_alb, rough, sf, lt, tid, lu, lv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
    f3 rad = add3(rd_c, rs_c);
    if (lum3(rad) <= 1e-8f) return mk3(0.0f, 0.0f, 0.0f);
    f3 orig = add3(x, mul3(n, 4e-4f));
    float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
    if (tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) return mk3(0.0f, 0.0f, 0.0f);
    float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, sf, n, wo, wi, &fcd, &fcs, &bpdf);
    float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
    float fog_t = env[7];
    float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
    return mul3(rad, (w_mis * t_med) / fmaxf(p_mix, 1e-7f));
}

// ---- Kernel 3: GI Query Generator (gi_mode=0 ZeroInd, gi_mode=1 Hyb1B, gi_mode=2 SplitLobe Half-Res Glossy) ----

extern "C" __global__ void tlas_gi_query_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ q_diff_geom,
    float* __restrict__ q_diff_thru,
    float* __restrict__ q_spec_geom,      // compact half-res stride = H * ((W+1)/2)
    float* __restrict__ q_spec_thru,
    int*   __restrict__ q_spec_pix_map,   // maps half_idx -> full pix
    const float4* __restrict__ nbsrf_spec_pred_unc, // optional (nullptr outside gi_mode 4/5): (L_spec_rgb, sigma_spec)
    unsigned int* __restrict__ adaptive_stats,      // optional [2]: [0]=skipped_glossy, [1]=traced_glossy
    float tau_unc, int unc_mode,          // unc_mode: 0=learned sigma, 2=random drop @ prob=tau_unc
    float cx, float cy, float cz,
    int W, int H, int gi_mode, int dual_lobe, int frame_parity, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    int half_w = (W + 1) >> 1;
    int half_total = H * half_w;
    bool is_cb_active = (((x + y + frame_parity) & 1) == 0);
    int hidx = y * half_w + (x >> 1);

    q_diff_geom[15 * total + pix] = 0.0f;
    if (is_cb_active && hidx < half_total) {
        q_spec_geom[15 * half_total + hidx] = 0.0f;
        q_spec_pix_map[hidx] = pix;
    }

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    // Mode 0: ZeroInd (0 indirect screen rays!)
    if (gi_mode == 0) {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        if (dual_lobe) {
            float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
            f3 thru = mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, sf, thru);
        } else {
            float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
            f3 thru = mk3(t_cam / d0, t_cam / d1, t_cam / d2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, sf, thru);
        }
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0xA5A55A5AULL, (unsigned long long)pix + 31ULL, &rng);

    // Modes 2 (Single-Head SplitLobe), 4 (N-BSRF Uncertainty-Guided Adaptive), 5 (N-BSRF Full Half-Res Specular)
    if (gi_mode == 2 || gi_mode == 4 || gi_mode == 5) {
        bool is_glossy = (sf > 0.15f && rough < 0.48f);
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

        // Diffuse indirect: ALWAYS 0 screen rays via neural diffuse head!
        if (!is_glossy) {
            f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
            f3 thru = dual_lobe
                ? mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2)
                : mk3(t_cam / fmaxf(eff.x, 0.05f), t_cam / fmaxf(eff.y, 0.05f), t_cam / fmaxf(eff.z, 0.05f));
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, sf, thru);
            if (dual_lobe) {
                float4 sp_cur = spec_irrad_buf[pix];
                spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 1.0f);
            }
            return;
        }

        // Glossy surface: diffuse lobe still 0 rays (geom[9..11] = alb * wd so diffuse head outputs diffuse L_ind directly)
        if (wd > 0.02f) {
            f3 diff_refl = mul3(alb, wd);
            f3 thru_d = mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, diff_refl, 0.85f, 0.0f, thru_d);
        }

        // N-BSRF Uncertainty-Guided Adaptive Specular Ray Gate (gi_mode == 4)!
        if (gi_mode == 4 && nbsrf_spec_pred_unc != nullptr && rough > 0.14f) {
            float4 pu = nbsrf_spec_pred_unc[pix];
            bool skip_ray = false;
            if (unc_mode == 2) {
                // Random ray-dropping null control at matched probability tau_unc
                skip_ray = (rng_f32(&rng) < tau_unc);
            } else {
                // Learned aleatoric residual uncertainty gate: skip ray where Head 2 is confident!
                skip_ray = (pu.w < tau_unc);
            }
            if (skip_ray) {
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[0], 1U);
                float4 sp_cur = spec_irrad_buf[pix];
                // pu.xyz is Head 2 predicted specular radiance (already multiplied by spec_alb * sf)!
                spec_irrad_buf[pix] = make_float4(
                    sp_cur.x + pu.x * t_cam / sk0,
                    sp_cur.y + pu.y * t_cam / sk1,
                    sp_cur.z + pu.z * t_cam / sk2,
                    1.0f
                );
                return;
            }
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
        } else if (gi_mode == 4 && adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[1], 1U);
        }

        // Specular lobe: Half-Res Checkerboard Glossy Ray!
        if (!is_cb_active) {
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 0.0f);
            return;
        }

        // Active checkerboard glossy pixel: trace 1 GGX specular bounce ray
        f3 wi, spec_w; float pdf_spec;
        if (!sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi, &pdf_spec, &spec_w)) {
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 1.0f);
            return;
        }

        f3 ro1 = add3(pos, mul3(norm, 5e-4f));
        TlasHit h1 = tlas_intersect_closest(ro1, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        f3 add_spec = mk3(0.0f, 0.0f, 0.0f);
        if (!h1.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            add_spec = mul3(had3(spec_w, sky), t_cam);
        } else {
            PbrMat m1 = load_raw_mat(mats, h1.mat_id);
            f3 n1 = h1.shade_n;
            resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
            float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
            f3 w_tot = mul3(spec_w, t_cam * t_b1);

            if (lum3(m1.emit) > 1e-5f) {
                float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_em * p_em, 1e-12f);
                add_spec = add3(add_spec, mul3(had3(w_tot, m1.emit), w_mis));
            } else {
                f3 wo1 = mul3(wi, -1.0f);
                f3 nee1 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                add_spec = add3(add_spec, had3(w_tot, nee1));

                // Multi-bounce indirect tail at h1 via compact half-res neural query (with m1.spec_frac for N-BSRF dual-head routing!)
                f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
                f3 q_th = mk3(
                    fminf(w_tot.x / sk0, 8.0f),
                    fminf(w_tot.y / sk1, 8.0f),
                    fminf(w_tot.z / sk2, 8.0f)
                );
                if (hidx < half_total) {
                    write_soa_q(q_spec_geom, q_spec_thru, half_total, hidx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
                }
            }
        }
        float4 sp_cur = spec_irrad_buf[pix];
        spec_irrad_buf[pix] = make_float4(
            sp_cur.x + add_spec.x / sk0,
            sp_cur.y + add_spec.y / sk1,
            sp_cur.z + add_spec.z / sk2,
            1.0f
        );
        return;
    }

    // Mode 1: Hyb1B — Full-res 1-bounce BRDF ray + Hash-NRC multi-bounce tail
    f3 wi, bw; float bpdf;
    if (!sample_bsdf_full(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw)) return;
    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
    TlasHit h1 = tlas_intersect_closest(ro1, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
    float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
    if (dual_lobe) {
        d0 = fmaxf(alb.x * wd, 0.03f); d1 = fmaxf(alb.y * wd, 0.03f); d2 = fmaxf(alb.z * wd, 0.03f);
    }

    f3 add_rad = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        add_rad = mul3(had3(bw, sky), t_cam);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(bw, t_cam * t_b1);
        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
            add_rad = add3(add_rad, mul3(had3(w_tot, m1.emit), w_mis));
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            add_rad = add3(add_rad, had3(w_tot, nee1));
            f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
            f3 q_th = mk3(
                fminf(w_tot.x / d0, 8.0f),
                fminf(w_tot.y / d1, 8.0f),
                fminf(w_tot.z / d2, 8.0f)
            );
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
        }
    }
    float4 cur = diff_irrad_buf[pix];
    diff_irrad_buf[pix] = make_float4(cur.x + add_rad.x / d0, cur.y + add_rad.y / d1, cur.z + add_rad.z / d2, cur.w);
}

// ---- Kernel 4: Online Self-Consistent 3-Bounce Suffix Training Path Collector (with Infinite-Bounce Tail!) ----

extern "C" __global__ void tlas_collect_train_paths_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,      // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_direct_w,  // M_rays * MAX_TRAIN_DEPTH * 6
    float* __restrict__ tail_geom,      // M_rays * 16
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[(r * MAX_TRAIN_DEPTH + k) * 6 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x1337BEEFULL, (unsigned long long)r + 17ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        if (rec_k > 0) {
            f3 dl = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl.z;
        }

        if (bounce >= start_off) {
            if (rec_k == MAX_TRAIN_DEPTH) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                break;
            }
            f3 wi, bw; float bpdf, r_s;
            if (!sample_bsdf_full_split(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw, &r_s)) {
                break;
            }
            float* gp = step_geom + (r * MAX_TRAIN_DEPTH + rec_k) * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f + r_s;
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;
            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// ---- Kernel 5: Unbiased Multi-Bounce Pure MC Path Tracer (512-spp Reference & Equal-Time Baseline) ----

extern "C" __global__ void tlas_pure_mc_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ out_rgb,
    int W, int H, int spp, int max_bounces, int accum_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 997ULL, &rng);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    f3 sum = mk3(0.0f, 0.0f, 0.0f);
    for (int s = 0; s < spp; ++s) {
        float jx = rng_f32(&rng) - 0.5f;
        float jy = rng_f32(&rng) - 0.5f;
        float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
        float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
        f3 ro = mk3(cx, cy, cz);
        f3 rd = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));
        f3 thru = mk3(1.0f, 1.0f, 1.0f);
        f3 rad = mk3(0.0f, 0.0f, 0.0f);
        float prev_bpdf = 1e6f;

        for (int b = 0; b <= max_bounces; ++b) {
            TlasHit h = tlas_intersect_closest(ro, rd, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
            if (!h.found) {
                f3 sky = eval_env_sky_base(rd, env);
                if (has_sun && dot3(rd, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (b == 0) ? 1.0f
                        : (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                rad = add3(rad, had3(thru, sky));
                break;
            }
            if (b == 0) {
                f3 godray = eval_volumetric_sun_shafts(
                    ro, rd, h.t, env, &rng, 4,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect
                );
                rad = add3(rad, godray);
            }
            float t_med = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
            thru = mul3(thru, t_med);

            PbrMat mat = load_raw_mat(mats, h.mat_id);
            f3 n = h.shade_n;
            resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, rd, atlas_ar, atlas_nm, num_textures);
            f3 wo = mul3(rd, -1.0f);

            if (lum3(mat.emit) > 1e-5f) {
                if (b == 0) {
                    rad = add3(rad, had3(thru, mat.emit));
                } else {
                    // MIS against NEE on emissive hit
                    float cos_l = fabsf(dot3(h.geom_n, rd));
                    float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * fmaxf(cos_l, 1e-5f), 1e-8f);
                    float w_mis = (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_em * p_em, 1e-12f);
                    rad = add3(rad, mul3(had3(thru, mat.emit), w_mis));
                }
                break;
            }

            f3 nee = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            rad = add3(rad, had3(thru, nee));

            if (b == max_bounces) break;
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) break;
            thru = had3(thru, bw);

            // Russian roulette from bounce 2+
            if (b >= 2) {
                float p_rr = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.05f), 0.95f);
                if (rng_f32(&rng) > p_rr) break;
                thru = mul3(thru, 1.0f / p_rr);
            }
            ro = add3(h.pos, mul3(n, 5e-4f));
            rd = wi;
            prev_bpdf = bpdf;
        }
        sum = add3(sum, rad);
    }

    float inv_s = 1.0f / (float)max(spp, 1);
    if (accum_mode) {
        out_rgb[pix * 3 + 0] += sum.x;
        out_rgb[pix * 3 + 1] += sum.y;
        out_rgb[pix * 3 + 2] += sum.z;
    } else {
        out_rgb[pix * 3 + 0] = sum.x * inv_s;
        out_rgb[pix * 3 + 1] = sum.y * inv_s;
        out_rgb[pix * 3 + 2] = sum.z * inv_s;
    }
}

// =================================================================================================
// Kernel 6A/6B: Spatiotemporal ReSTIR GI Baseline (Ouyang et al. 2021 style, gi_mode == 3)
// =================================================================================================
// Uses 3 float4 buffers per pixel (ping-pong prev/mid/out):
//   gi_a: (hit_pos.x, hit_pos.y, hit_pos.z, W_gi)
//   gi_b: (hit_norm.x, hit_norm.y, hit_norm.z, M_gi)
//   gi_c: (L_sample.x, L_sample.y, L_sample.z, phat_gi)
// Uses identical ReSTIR DI direct pass & Dual SVGF denoiser as N-BSRF for apples-to-apples comparison!

extern "C" __global__ void tlas_restir_gi_initial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ gi_a_prev,
    const float4* __restrict__ gi_b_prev,
    const float4* __restrict__ gi_c_prev,
    float4* __restrict__ gi_a_mid,
    float4* __restrict__ gi_b_mid,
    float4* __restrict__ gi_c_mid,
    float cx, float cy, float cz,
    int W, int H, int has_prev, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        gi_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        gi_b_mid[pix] = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        gi_c_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x51A7C0DEULL, (unsigned long long)pix + 131ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    // 1. Trace 1 initial BSDF indirect sample ray
    f3 s_pos = add3(pos, mul3(norm, 100.0f));
    f3 s_nrm = mul3(norm, -1.0f);
    f3 s_rad = mk3(0.0f, 0.0f, 0.0f);
    float s_W = 0.0f, s_phat = 0.0f, s_M = 1.0f;

    f3 wi, bw; float bpdf;
    if (sample_bsdf_full(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw)) {
        f3 ro1 = add3(pos, mul3(norm, 5e-4f));
        TlasHit h1 = tlas_intersect_closest(ro1, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h1.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            s_pos = add3(pos, mul3(wi, 500.0f));
            s_nrm = mul3(wi, -1.0f);
            s_rad = sky;
        } else {
            PbrMat m1 = load_raw_mat(mats, h1.mat_id);
            f3 n1 = h1.shade_n;
            resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
            float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
            s_pos = h1.pos;
            s_nrm = n1;
            if (lum3(m1.emit) > 1e-5f) {
                float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
                s_rad = mul3(m1.emit, w_mis * t_b1);
            } else {
                f3 wo1 = mul3(wi, -1.0f);
                f3 nee1 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                s_rad = mul3(nee1, t_b1);
            }
        }
        // Target function phat = lum(f_cos * L_s)
        f3 fcd, fcs; float pdf_e;
        eval_bsdf_split(alb, spec_alb, rough, sf, norm, wo, wi, &fcd, &fcs, &pdf_e);
        s_phat = lum3(had3(add3(fcd, fcs), s_rad));
        s_W = (s_phat > 1e-7f && bpdf > 1e-7f) ? (1.0f / bpdf) : 0.0f;
    }

    // 2. Temporal GI reservoir reuse via dynamic motion vectors
    float w_sum = s_phat * s_W * s_M;
    if (has_prev) {
        float2 mv = g_motion[pix];
        int x = pix % W, y = pix / W;
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t_prev[qpix];
            float4 nr_q = g_norm_r_prev[qpix];
            if (pt_q.w > 0.0f && g_mat_id_prev[qpix] == mid_full &&
                dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) > 0.88f &&
                fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) < 0.06f) {
                float4 pa = gi_a_prev[qpix];
                float4 pb = gi_b_prev[qpix];
                float4 pc = gi_c_prev[qpix];
                float pW = pa.w;
                float pM = fminf(pb.w, 16.0f);
                if (pM > 0.0f) {
                    s_M += pM;
                    if (pW > 0.0f) {
                        f3 p_pos = mk3(pa.x, pa.y, pa.z);
                        f3 p_rad = mk3(pc.x, pc.y, pc.z);
                        f3 to_p = sub3(p_pos, pos);
                        float d2 = dot3(to_p, to_p);
                        if (d2 > 1e-5f) {
                            f3 p_wi = mul3(to_p, rsqrtf(d2));
                            if (dot3(norm, p_wi) > 1e-4f) {
                                f3 fcd, fcs; float pdf_e;
                                eval_bsdf_split(alb, spec_alb, rough, sf, norm, wo, p_wi, &fcd, &fcs, &pdf_e);
                                float ph_cur = lum3(had3(add3(fcd, fcs), p_rad));
                                float w_prev = ph_cur * pW * pM;
                                w_sum += w_prev;
                                if (w_sum > 0.0f && rng_f32(&rng) * w_sum < w_prev) {
                                    s_pos = p_pos;
                                    s_nrm = mk3(pb.x, pb.y, pb.z);
                                    s_rad = p_rad;
                                    s_phat = ph_cur;
                                }
                            }
                        }
                    }
                    s_W = (s_phat > 1e-7f) ? (w_sum / (s_phat * s_M)) : 0.0f;
                }
            }
        }
    }

    gi_a_mid[pix] = make_float4(s_pos.x, s_pos.y, s_pos.z, fminf(s_W, 20.0f));
    gi_b_mid[pix] = make_float4(s_nrm.x, s_nrm.y, s_nrm.z, s_M);
    gi_c_mid[pix] = make_float4(s_rad.x, s_rad.y, s_rad.z, s_phat);
}

extern "C" __global__ void tlas_restir_gi_spatial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ gi_a_mid,
    const float4* __restrict__ gi_b_mid,
    const float4* __restrict__ gi_c_mid,
    float4* __restrict__ gi_a_out,
    float4* __restrict__ gi_b_out,
    float4* __restrict__ gi_c_out,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float cx, float cy, float cz,
    int W, int H, int dual_lobe, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        gi_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        gi_b_out[pix] = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        gi_c_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x61C88647ULL, (unsigned long long)pix + 313ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float wd = 1.0f - sf;
    unsigned int mid_full = g_mat_id[pix];

    float4 ca = gi_a_mid[pix];
    float4 cb = gi_b_mid[pix];
    float4 cc = gi_c_mid[pix];
    f3 s_pos = mk3(ca.x, ca.y, ca.z);
    f3 s_nrm = mk3(cb.x, cb.y, cb.z);
    f3 s_rad = mk3(cc.x, cc.y, cc.z);
    float s_W = ca.w, s_M = cb.w, s_phat = cc.w;
    float w_sum = s_phat * s_W * s_M;
    bool from_nb = false;

    int x = pix % W, y = pix / W;
    for (int k = 0; k < 3; ++k) {
        float ang = 6.283185307f * rng_f32(&rng);
        float rr = 12.0f * sqrtf(rng_f32(&rng));
        int qx = x + (int)llroundf(rr * cosf(ang));
        int qy = y + (int)llroundf(rr * sinf(ang));
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qpix = qy * W + qx;
        float4 pt_q = g_pos_t[qpix];
        float4 nr_q = g_norm_r[qpix];
        if (pt_q.w < 0.0f) continue;
        if (g_mat_id[qpix] != mid_full) continue;
        if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < 0.88f) continue;
        if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > 0.06f) continue;

        float4 na = gi_a_mid[qpix];
        float4 nb = gi_b_mid[qpix];
        float4 nc = gi_c_mid[qpix];
        float nW = na.w, nM = fminf(nb.w, 16.0f);
        if (nM <= 0.0f) continue;
        s_M += nM;
        if (nW <= 0.0f) continue;

        f3 n_pos = mk3(na.x, na.y, na.z);
        f3 n_nrm = mk3(nb.x, nb.y, nb.z);
        f3 n_rad = mk3(nc.x, nc.y, nc.z);
        f3 q_pos = mk3(pt_q.x, pt_q.y, pt_q.z);
        f3 v_cur = sub3(n_pos, pos);
        f3 v_nb  = sub3(n_pos, q_pos);
        float d2_c = dot3(v_cur, v_cur);
        float d2_n = dot3(v_nb, v_nb);
        if (d2_c < 1e-4f || d2_n < 1e-4f) continue;
        f3 wi_c = mul3(v_cur, rsqrtf(d2_c));
        f3 wi_n = mul3(v_nb, rsqrtf(d2_n));
        if (dot3(norm, wi_c) <= 1e-4f) continue;

        // ReSTIR GI geometric Jacobian (clamped to prevent firefly explosion!)
        float cos_c = fmaxf(fabsf(dot3(n_nrm, wi_c)), 0.05f);
        float cos_n = fmaxf(fabsf(dot3(n_nrm, wi_n)), 0.05f);
        float jac = fminf((cos_c * d2_n) / fmaxf(cos_n * d2_c, 1e-5f), 4.0f);

        f3 fcd, fcs; float pdf_e;
        eval_bsdf_split(alb, spec_alb, rough, sf, norm, wo, wi_c, &fcd, &fcs, &pdf_e);
        float ph_here = lum3(had3(add3(fcd, fcs), n_rad));
        float wn = ph_here * jac * nW * nM;
        w_sum += wn;
        if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
            s_pos = n_pos; s_nrm = n_nrm; s_rad = n_rad; s_phat = ph_here;
            from_nb = true;
        }
    }

    float W_fin = (s_phat > 1e-7f && s_M > 0.0f) ? fminf(w_sum / (s_phat * s_M), 20.0f) : 0.0f;
    f3 ind_diff = mk3(0.0f, 0.0f, 0.0f);
    f3 ind_spec = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f) {
        f3 to_s = sub3(s_pos, pos);
        float dist = len3(to_s);
        f3 wi = mul3(to_s, 1.0f / fmaxf(dist, 1e-5f));
        bool occ = false;
        if (from_nb && dist < 400.0f) {
            f3 orig = add3(pos, mul3(norm, 5e-4f));
            occ = tlas_occluded(orig, wi, dist - 8e-4f, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect);
        }
        if (occ) {
            W_fin = 0.0f;
        } else {
            float fog_t = env[7];
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            f3 fcd, fcs; float pdf_e;
            eval_bsdf_split(alb, spec_alb, rough, sf, norm, wo, wi, &fcd, &fcs, &pdf_e);
            float sc = W_fin * t_cam;
            ind_diff = mul3(had3(fcd, s_rad), sc);
            ind_spec = mul3(had3(fcs, s_rad), sc);
        }
    }

    gi_a_out[pix] = make_float4(s_pos.x, s_pos.y, s_pos.z, W_fin);
    gi_b_out[pix] = make_float4(s_nrm.x, s_nrm.y, s_nrm.z, fminf(s_M, 20.0f));
    gi_c_out[pix] = make_float4(s_rad.x, s_rad.y, s_rad.z, s_phat);

    if (dual_lobe) {
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
        float4 dc = diff_irrad_buf[pix];
        diff_irrad_buf[pix] = make_float4(dc.x + ind_diff.x / dk0, dc.y + ind_diff.y / dk1, dc.z + ind_diff.z / dk2, dc.w);
        float4 sc4 = spec_irrad_buf[pix];
        spec_irrad_buf[pix] = make_float4(sc4.x + ind_spec.x / sk0, sc4.y + ind_spec.y / sk1, sc4.z + ind_spec.z / sk2, 1.0f);
    } else {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
        f3 tot = add3(ind_diff, ind_spec);
        float4 dc = diff_irrad_buf[pix];
        diff_irrad_buf[pix] = make_float4(dc.x + tot.x / d0, dc.y + tot.y / d1, dc.z + tot.z / d2, dc.w);
    }
}

// =================================================================================================
// Kernel 7A..7G: Wavefront Zero-Copy Vulkan HW RT (`VK_KHR_ray_query`) Bridge Kernels
// =================================================================================================
// Shared VRAM layout (VK_KHR_external_memory_win32 + cuImportExternalMemory):
//   shared_ray_in[i]:  float4[2] = { (ox, oy, oz, tmin), (dx, dy, dz, tmax) }  (tmax <= 0 => inactive!)
//   shared_hit_out[i]: float4[2] = { (t_hit, bary_u, bary_v, u2f(inst_slot)), (u2f(local_tri), u2f(occ), 0, 0) }

__device__ TlasHit reconstruct_hit_from_hwrt(
    f3 ro, f3 rd, float4 h0, float4 h1,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade
) {
    TlasHit best;
    best.found = (h0.x > 0.0f);
    best.t = h0.x;
    best.u = h0.y;
    best.v = h0.z;
    if (!best.found) return best;

    unsigned int islot = __float_as_uint(h0.w);
    unsigned int local_tri = __float_as_uint(h1.x);
    const float* inst = tlas_instances + islot * 40;
    const float* w2o = inst + 0;
    const float* o2w = inst + 12;
    const float* prev_o2w = inst + 24;
    unsigned int blas_tri_off = __float_as_uint(inst[37]);
    unsigned int mat_ovr = __float_as_uint(inst[38]);
    unsigned int iid = __float_as_uint(inst[39]);

    unsigned int global_tri = blas_tri_off + local_tri;
    const float4* ip = (const float4*)(blas_tri_isect + global_tri * 12);
    float4 a0 = __ldg(&ip[0]);
    f3 e1_l = mk3(ip[1].x, ip[1].y, ip[1].z);
    f3 e2_l = mk3(ip[2].x, ip[2].y, ip[2].z);

    best.inst_slot = islot;
    best.inst_id = iid;
    best.tri_idx = global_tri;
    best.mat_id = (mat_ovr != NO_MAT_OVR) ? mat_ovr : __float_as_uint(a0.w);
    best.pos = add3(ro, mul3(rd, best.t));
    f3 local_p = affine_pt(w2o, best.pos);
    best.prev_pos = affine_pt(prev_o2w, local_p);

    f3 gn = affine_norm_inv(w2o, cross3(e1_l, e2_l));
    if (dot3(gn, rd) > 0.0f) gn = mul3(gn, -1.0f);
    best.geom_n = gn;

    const float4* sp = (const float4*)(blas_tri_shade + global_tri * 20);
    float4 s0 = __ldg(&sp[0]), s1 = __ldg(&sp[1]), s2 = __ldg(&sp[2]), s3 = __ldg(&sp[3]), s4 = __ldg(&sp[4]);
    float w0 = 1.0f - best.u - best.v;
    f3 sn_l = add3(mul3(mk3(s0.x, s0.y, s0.z), w0), add3(mul3(mk3(s1.x, s1.y, s1.z), best.u), mul3(mk3(s2.x, s2.y, s2.z), best.v)));
    f3 sn = affine_norm_inv(w2o, sn_l);
    if (dot3(sn, rd) > 0.0f) sn = mul3(sn, -1.0f);
    best.shade_n = sn;

    best.uv_u = s0.w * w0 + s2.w * best.u + s4.x * best.v;
    best.uv_v = s1.w * w0 + s3.w * best.u + s4.y * best.v;
    best.tang_w = norm3(affine_vec(o2w, mk3(s3.x, s3.y, s3.z)));
    best.tang_sign = s4.z;
    best.area = s4.w;
    return best;
}

// 7A: Shade G-Buffer from Vulkan HW RT Primary Hit Buffer (0 SW BVH traversal!)
extern "C" __global__ void tlas_shade_gbuffer_from_hwrt_kernel(
    const float4* __restrict__ shared_hit_out,  // 2 float4s per pixel from Vulkan HW RT!
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float jx, float jy, float pjx, float pjy,
    float4* __restrict__ g_pos_t,
    float4* __restrict__ g_norm_r,
    float4* __restrict__ g_diff_alb,
    float4* __restrict__ g_spec_alb,
    float4* __restrict__ g_emit,
    unsigned int* __restrict__ g_mat_id,
    float2* __restrict__ g_motion,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    float4 h0 = shared_hit_out[pix * 2 + 0];
    float4 h1 = shared_hit_out[pix * 2 + 1];
    TlasHit hit = reconstruct_hit_from_hwrt(o, d, h0, h1, tlas_instances, blas_tri_isect, blas_tri_shade);
    if (!hit.found) {
        f3 sky = eval_env_sky_full(d, env);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_norm_r[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        g_diff_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_spec_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_emit[pix] = make_float4(sky.x, sky.y, sky.z, 1.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        g_motion[pix] = make_float2(0.0f, 0.0f);
        return;
    }

    PbrMat mat = load_raw_mat(mats, hit.mat_id);
    f3 shade_n = hit.shade_n;
    resolve_textured_pbr(&mat, &shade_n, hit.geom_n, hit.tang_w, hit.tang_sign, hit.uv_u, hit.uv_v, d, atlas_ar, atlas_nm, num_textures);

    float fog_t = env[7];
    float t_vis = (fog_t > 1e-6f) ? expf(-fog_t * hit.t) : 1.0f;
    g_pos_t[pix] = make_float4(hit.pos.x, hit.pos.y, hit.pos.z, hit.t);
    g_norm_r[pix] = make_float4(shade_n.x, shade_n.y, shade_n.z, mat.rough);
    g_diff_alb[pix] = make_float4(mat.alb.x, mat.alb.y, mat.alb.z, 1.0f - mat.spec_frac);
    g_spec_alb[pix] = make_float4(mat.spec_alb.x, mat.spec_alb.y, mat.spec_alb.z, mat.spec_frac);
    g_emit[pix] = make_float4(mat.emit.x * t_vis, mat.emit.y * t_vis, mat.emit.z * t_vis, t_vis);
    g_mat_id[pix] = ((hit.inst_id & 0xFFFFU) << 16) | (hit.mat_id & 0xFFFFU);

    f3 rel = sub3(hit.prev_pos, mk3(pcx, pcy, pcz));
    float pz = dot3(rel, mk3(pfx_u, pfy_u, pfz_u));
    if (pz > 1e-4f) {
        float px_ndc = dot3(rel, mk3(prx_u, pry_u, prz_u)) * prev_inv_half_w / pz;
        float py_ndc = dot3(rel, mk3(pux_u, puy_u, puz_u)) * prev_inv_half_h / pz;
        float prev_px = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
        float prev_py = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
        g_motion[pix] = make_float2(prev_px - (float)x, prev_py - (float)y);
    } else {
        g_motion[pix] = make_float2(1e6f, 1e6f);
    }
}

// 7B: ReSTIR DI Initial RIS -> Emit Shadow Rays into shared_ray_in[W*H]
extern "C" __global__ void tlas_restir_initial_emit_rays_kernel(
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ res_a_mid,
    float4* __restrict__ res_b_mid,
    float4* __restrict__ shared_ray_in,
    float cx, float cy, float cz,
    int W, int H, int use_restir, int separate_sun, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);

    float4 pt = g_pos_t[pix];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (pt.w < 0.0f || (num_emit <= 0 && (!has_sun || separate_sun != 0))) {
        res_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 1ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;

    unsigned int r_code = 0U;
    float r_u = 0.0f, r_v = 0.0f, r_w_sum = 0.0f, r_phat = 0.0f, r_M = 0.0f;
    float p_sun_prob = (has_sun && separate_sun == 0) ? (num_emit > 0 ? 0.35f : 1.0f) : 0.0f;
    const int M_CAND = use_restir ? 8 : 1;
    for (int k = 0; k < M_CAND; ++k) {
        int ltype = (rng_f32(&rng) < p_sun_prob) ? 2 : 1;
        int tid = 0; float cu, cv;
        if (ltype == 1) {
            tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
            sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &cu, &cv);
        } else {
            cu = rng_f32(&rng); cv = rng_f32(&rng);
        }
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, ltype, tid, cu, cv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        float p_mix_pdf = (ltype == 2) ? (fmaxf(p_sun_prob, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun_prob, 1e-4f) * apdf);
        float phat = lum3(add3(rd_c, rs_c));
        float w_cand = (p_mix_pdf > 1e-8f) ? (phat / p_mix_pdf) : 0.0f;
        r_w_sum += w_cand;
        r_M += 1.0f;
        if (r_w_sum > 0.0f && rng_f32(&rng) * r_w_sum < w_cand) {
            r_code = ((unsigned int)ltype << 24) | ((unsigned int)tid & 0x00FFFFFFU);
            r_u = cu; r_v = cv; r_phat = phat;
        }
    }
    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (r_w_sum / (r_phat * r_M)) : 0.0f;

    if (W_fin > 0.0f) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f) {
            shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
            shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, tmax);
        }
    }
    res_a_mid[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_mid[pix] = make_float4(r_phat, r_M, sf, 0.0f);
}

// 7C: ReSTIR DI Initial Finish (Apply HW RT Occlusion + Temporal Reuse)
extern "C" __global__ void tlas_restir_initial_finish_kernel(
    const float4* __restrict__ shared_hit_out,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ res_a_prev,
    const float4* __restrict__ res_b_prev,
    float4* __restrict__ res_a_mid,
    float4* __restrict__ res_b_mid,
    float cx, float cy, float cz,
    int W, int H, int has_prev, int use_restir, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    float4 ca = res_a_mid[pix], cb = res_b_mid[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, W_fin = ca.w;
    float r_phat = cb.x, r_M = cb.y, sf = cb.z;

    unsigned int occ = __float_as_uint(shared_hit_out[pix * 2 + 1].y);
    if (occ != 0U) {
        W_fin = 0.0f;
        r_phat = 0.0f;
    }

    float from_temporal = 0.0f;
    if ((use_restir == 1 || use_restir == 2) && has_prev) {
        unsigned long long rng;
        pcg_init(seed ^ 0x3333AAAAULL, (unsigned long long)pix + 5ULL, &rng);
        f3 pos = mk3(pt.x, pt.y, pt.z);
        float4 nr = g_norm_r[pix];
        f3 norm = mk3(nr.x, nr.y, nr.z);
        float rough = nr.w;
        f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
        float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
        f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
        unsigned int mid_full = g_mat_id[pix];

        float2 mv = g_motion[pix];
        int x = pix % W, y = pix / W;
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t_prev[qpix];
            float4 nr_q = g_norm_r_prev[qpix];
            if (pt_q.w > 0.0f && g_mat_id_prev[qpix] == mid_full &&
                dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) > 0.88f &&
                fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) < 0.06f) {
                float4 pa = res_a_prev[qpix], pb = res_b_prev[qpix];
                unsigned int p_code = __float_as_uint(pa.x);
                float pW = pa.w, pM = fminf(pb.y, 16.0f);
                if (pM > 0.0f) {
                    float w_prev = 0.0f, ph_cur = 0.0f;
                    if (pW > 0.0f && p_code != 0U) {
                        int lt = (int)(p_code >> 24), tid = (int)(p_code & 0x00FFFFFFU);
                        if (lt == 2 || tid < num_emit) {
                            f3 rd_c, rs_c, wi; float dist, apdf;
                            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, pa.y, pa.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
                            ph_cur = lum3(add3(rd_c, rs_c));
                            w_prev = ph_cur * pW * pM;
                        }
                    }
                    float w_comb = r_phat * W_fin * r_M + w_prev;
                    r_M += pM;
                    if (w_comb > 0.0f && rng_f32(&rng) * w_comb < w_prev) {
                        r_code = p_code; r_u = pa.y; r_v = pa.z; r_phat = ph_cur;
                        from_temporal = 1.0f;
                    }
                    W_fin = (r_phat > 1e-8f) ? (w_comb / (r_phat * r_M)) : 0.0f;
                }
            }
        }
    }
    res_a_mid[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_mid[pix] = make_float4(r_phat, r_M, sf, from_temporal);
}

// 7D: ReSTIR DI Spatial Reuse -> Emit Spatial Shadow Ray [0..N) + 2 God-Ray Sun Rays [N..3N) into shared_ray_in!
extern "C" __global__ void tlas_restir_spatial_emit_rays_kernel(
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ shared_ray_in,  // 3 * W * H rays: [pix], [total + pix], [2*total + pix]
    float cx, float cy, float cz,
    int W, int H, int use_restir, unsigned long long seed,
    int gi_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
    shared_ray_in[(total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
    shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    float4 ca = res_a_mid[pix], cb = res_b_mid[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const float rad_sp = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 9.0f : 10.0f;
    const float nd_min = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 0.88f : 0.88f;
    const float rz_max = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 0.05f : 0.06f;
    if (use_restir == 1 || use_restir == 3) {
        int sp_iters = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? 4 : 3;
        for (int k = 0; k < sp_iters; ++k) {
            float ang = 6.283185307f * rng_f32(&rng);
            float rr = rad_sp * sqrtf(rng_f32(&rng));
            int qx = x + (int)llroundf(rr * cosf(ang));
            int qy = y + (int)llroundf(rr * sinf(ang));
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t[qpix], nr_q = g_norm_r[qpix];
            if (pt_q.w < 0.0f || g_mat_id[qpix] != mid_full) continue;
            if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < nd_min) continue;
            if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > rz_max) continue;

            float4 na = res_a_mid[qpix], nb = res_b_mid[qpix];
            unsigned int n_code = __float_as_uint(na.x);
            float nW = na.w, nM = fminf(nb.y, 16.0f);
            if (nM <= 0.0f) continue;
            r_M += nM;
            if (nW <= 0.0f || n_code == 0U) continue;
            int lt = (int)(n_code >> 24), tid = (int)(n_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, na.y, na.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float ph_here = lum3(add3(rd_c, rs_c));
            float wn = ph_here * nW * nM;
            w_sum += wn;
            if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
                r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
                from_neighbor = true;
            }
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    if (W_fin > 0.0f && r_code != 0U && from_neighbor) {
        int lt = (int)(r_code >> 24), tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f) {
            shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
            shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, tmax);
        }
    }

    // Emit 2 stratified volumetric sun god-ray shadow rays if sunlit fog active
    float s0_t = -1.0f, s1_t = -1.0f;
    float fog_t = env[7];
    float sun_sum = env[4] + env[5] + env[6];
    float t_max = fminf(pt.w, 28.0f);
    if (fog_t > 1e-4f && sun_sum > 1e-4f && t_max > 0.05f) {
        float dt = t_max * 0.5f;
        f3 cam_o = mk3(cx, cy, cz);
        f3 ray_d = mul3(wo, -1.0f);
        f3 sdir = mk3(env[0], env[1], env[2]);
        s0_t = rng_f32(&rng) * dt;
        s1_t = (1.0f + rng_f32(&rng)) * dt;
        f3 p0 = add3(cam_o, mul3(ray_d, s0_t));
        f3 p1 = add3(cam_o, mul3(ray_d, s1_t));
        shared_ray_in[(total + pix) * 2 + 0] = make_float4(p0.x, p0.y, p0.z, 1e-4f);
        shared_ray_in[(total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
        shared_ray_in[(2 * total + pix) * 2 + 0] = make_float4(p1.x, p1.y, p1.z, 1e-4f);
        shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), s0_t, s1_t);
}

// 7E: ReSTIR DI Spatial Finish (Apply HW RT Spatial & God-Ray Occlusions + Demodulate!)
extern "C" __global__ void tlas_restir_spatial_finish_kernel(
    const float4* __restrict__ shared_hit_out,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ diff_irrad_out,
    float4* __restrict__ spec_irrad_out,
    const float4* __restrict__ sun_vis_in,
    float4* __restrict__ direct_diff_out,
    float4* __restrict__ vol_shaft_out,
    float cx, float cy, float cz,
    int W, int H, int dual_lobe, int gi_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (direct_diff_out != nullptr) direct_diff_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (vol_shaft_out != nullptr) vol_shaft_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;

    float4 ca = res_a_out[pix], cb = res_b_out[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, W_fin = ca.w;
    float s0_t = cb.z, s1_t = cb.w;

    f3 direct_diff = mk3(0.0f, 0.0f, 0.0f);
    f3 direct_spec = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f && r_code != 0U) {
        unsigned int occ = __float_as_uint(shared_hit_out[pix * 2 + 1].y);
        if (occ != 0U) {
            W_fin = 0.0f;
            res_a_out[pix].w = 0.0f;
        } else {
            int lt = (int)(r_code >> 24), tid = (int)(r_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float fog_t = env[7];
            float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float sc = W_fin * t_med * t_cam;
            bool do_mis_d = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
            float p_sun = (has_sun && sun_vis_in == nullptr) ? (num_emit > 0 ? 0.35f : 1.0f) : 0.0f;
            float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
            float w_mis_d = 1.0f;
            if (do_mis_d) {
                float pdf_d_mis = fmaxf(dot3(norm, wi), 0.0f) * 0.318309886f;
                w_mis_d = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_d_mis * pdf_d_mis, 1e-12f);
            }
            direct_diff = mul3(rd_c, sc * w_mis_d);
            float w_mis_s = 1.0f;
            bool do_spec_mis = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19)
                ? (sf > 0.04f && rough < 0.72f)
                : ((gi_mode == 2 || gi_mode == 4 || gi_mode == 5 || gi_mode == 6) && sf > 0.15f && rough < 0.48f);
            if (do_spec_mis) {
                f3 h = norm3(add3(wo, wi));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = mul3(rs_c, sc * w_mis_s);
        }
    }

    // Dedicated directional sun lighting + blocker penumbra distance (when sun_vis_in != nullptr)
    float sun_blk = 0.0f;
    if (sun_vis_in != nullptr && (env[4] + env[5] + env[6]) > 1e-4f) {
        float4 sv = sun_vis_in[pix];
        sun_blk = fmaxf(sv.y, 0.0f);
        float sun_vis = fminf(fmaxf(sv.x, 0.0f), 1.0f);
        if (sun_vis > 0.005f) {
            f3 rd_s, rs_s, wi_s; float d_s, ap_s;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, 2, 0, sv.z, sv.w, emissives, num_emit, env, &rd_s, &rs_s, &wi_s, &d_s, &ap_s);
            float fog_t = env[7];
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float inv_p = (t_cam * sun_vis) / fmaxf(ap_s, 1e-4f);
            bool do_mis_d_s = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            float w_mis_ds = 1.0f;
            if (do_mis_d_s) {
                float pdf_d_s = fmaxf(dot3(norm, wi_s), 0.0f) * 0.318309886f;
                w_mis_ds = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_d_s * pdf_d_s, 1e-12f);
            }
            direct_diff = add3(direct_diff, mul3(rd_s, inv_p * w_mis_ds));
            float w_mis_s = 1.0f;
            bool do_spec_mis_s = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? (sf > 0.04f && rough < 0.72f) : (sf > 0.15f && rough < 0.48f);
            if (do_spec_mis_s) {
                f3 h = norm3(add3(wo, wi_s));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = add3(direct_spec, mul3(rs_s, inv_p * w_mis_s));
        }
    }

    // Apply HW RT god-ray sun shaft visibility!
    f3 godray = mk3(0.0f, 0.0f, 0.0f);
    if (s0_t >= 0.0f) {
        float fog_t = env[7];
        float t_max = fminf(pt.w, 28.0f);
        float dt = t_max * 0.5f;
        f3 ray_d = mul3(wo, -1.0f);
        f3 sdir = mk3(env[0], env[1], env[2]);
        f3 srad = mk3(env[4], env[5], env[6]);
        f3 sig_s = mk3(env[15], env[16], env[17]);
        float g = fminf(fmaxf(env[14], 0.0f), 0.82f);
        float phase = hg_phase(dot3(ray_d, sdir), g);
        float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
        float coeff = phase * sun_sa * 4.5f;
        if (__float_as_uint(shared_hit_out[(total + pix) * 2 + 1].y) == 0U) {
            float w = expf(-fog_t * s0_t) * dt * coeff;
            godray.x += w * sig_s.x * srad.x;
            godray.y += w * sig_s.y * srad.y;
            godray.z += w * sig_s.z * srad.z;
        }
        if (__float_as_uint(shared_hit_out[(2 * total + pix) * 2 + 1].y) == 0U) {
            float w = expf(-fog_t * s1_t) * dt * coeff;
            godray.x += w * sig_s.x * srad.x;
            godray.y += w * sig_s.y * srad.y;
            godray.z += w * sig_s.z * srad.z;
        }
    }
    if (vol_shaft_out != nullptr) {
        vol_shaft_out[pix] = make_float4(godray.x, godray.y, godray.z, 1.0f);
    } else {
        direct_diff = add3(direct_diff, godray);
    }
    res_b_out[pix].z = 0.0f; res_b_out[pix].w = 0.0f;

    if (dual_lobe) {
        float wd = 1.0f - sf;
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
        float dm = (gi_mode == 16) ? 4096.0f : 1e9f;
        if (direct_diff_out != nullptr) {
            direct_diff_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), sun_blk);
            diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            diff_irrad_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), 1.0f);
        }
        spec_irrad_out[pix] = make_float4(fminf(direct_spec.x / sk0, dm), fminf(direct_spec.y / sk1, dm), fminf(direct_spec.z / sk2, dm), 1.0f);
    } else {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
        f3 tot = add3(direct_diff, direct_spec);
        if (direct_diff_out != nullptr) {
            direct_diff_out[pix] = make_float4(tot.x / d0, tot.y / d1, tot.z / d2, sun_blk);
            diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            diff_irrad_out[pix] = make_float4(tot.x / d0, tot.y / d1, tot.z / d2, 1.0f);
        }
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// 7F: Wavefront GI Query Emit — writes 0-ray diffuse queries + emits ONLY adaptive glossy bounce rays into shared_ray_in[half_total]!
extern "C" __global__ void tlas_gi_emit_spec_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ q_diff_geom,
    float* __restrict__ q_diff_thru,
    float* __restrict__ q_spec_geom,
    int*   __restrict__ q_spec_pix_map,
    float4* __restrict__ shared_ray_in,       // half_total rays (2 float4s each)
    float4* __restrict__ spec_ray_w_pdf,      // half_total: (spec_w.x, spec_w.y, spec_w.z, pdf_spec)
    const float4* __restrict__ nbsrf_spec_pred_unc,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode,
    float cx, float cy, float cz,
    int W, int H, int gi_mode, int dual_lobe, int frame_parity, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    int half_w = (W + 1) >> 1;
    int half_total = H * half_w;
    bool is_cb_active = (((x + y + frame_parity) & 1) == 0);
    int hidx = y * half_w + (x >> 1);

    q_diff_geom[15 * total + pix] = 0.0f;
    if (is_cb_active && hidx < half_total) {
        q_spec_geom[15 * half_total + hidx] = 0.0f;
        q_spec_pix_map[hidx] = pix;
        shared_ray_in[hidx * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
        spec_ray_w_pdf[hidx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;
    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;

    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    if (gi_mode == 0) {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        f3 thru = dual_lobe
            ? mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2)
            : mk3(t_cam / fmaxf(eff.x, 0.05f), t_cam / fmaxf(eff.y, 0.05f), t_cam / fmaxf(eff.z, 0.05f));
        write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, sf, thru);
        return;
    }

    bool is_glossy = (sf > 0.15f && rough < 0.48f);
    if (!is_glossy) {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        f3 thru = dual_lobe
            ? mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2)
            : mk3(t_cam / fmaxf(eff.x, 0.05f), t_cam / fmaxf(eff.y, 0.05f), t_cam / fmaxf(eff.z, 0.05f));
        write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, sf, thru);
        if (dual_lobe) spec_irrad_buf[pix].w = 1.0f;
        return;
    }

    if (wd > 0.02f) {
        f3 diff_refl = mul3(alb, wd);
        write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, diff_refl, 0.85f, 0.0f, mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2));
    }

    unsigned long long rng;
    pcg_init(seed ^ 0xA5A55A5AULL, (unsigned long long)pix + 31ULL, &rng);

    if (gi_mode == 4 && nbsrf_spec_pred_unc != nullptr && rough > 0.14f) {
        float4 pu = nbsrf_spec_pred_unc[pix];
        bool skip_ray = (unc_mode == 2) ? (rng_f32(&rng) < tau_unc) : (pu.w < tau_unc);
        if (skip_ray) {
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[0], 1U);
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + pu.x * t_cam / sk0,
                sp_cur.y + pu.y * t_cam / sk1,
                sp_cur.z + pu.z * t_cam / sk2,
                1.0f
            );
            return;
        }
        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
    } else if (gi_mode == 4 && adaptive_stats != nullptr) {
        atomicAdd(&adaptive_stats[1], 1U);
    }

    if (!is_cb_active) {
        spec_irrad_buf[pix].w = 0.0f;
        return;
    }

    f3 wi, spec_w; float pdf_spec;
    if (!sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi, &pdf_spec, &spec_w)) {
        spec_irrad_buf[pix].w = 1.0f;
        return;
    }
    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
    if (hidx < half_total) {
        shared_ray_in[hidx * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
        shared_ray_in[hidx * 2 + 1] = make_float4(wi.x, wi.y, wi.z, FLT_BIG);
        spec_ray_w_pdf[hidx] = make_float4(spec_w.x, spec_w.y, spec_w.z, pdf_spec);
    }
}

// 7G: Wavefront GI Finish — consumes Vulkan HW RT Glossy Bounce Hits & shades NEE + populates bounce neural queries!
extern "C" __global__ void tlas_gi_finish_spec_rays_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ spec_ray_w_pdf,
    const int*   __restrict__ q_spec_pix_map,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ q_spec_geom,
    float* __restrict__ q_spec_thru,
    int half_total, unsigned long long seed
) {
    int hidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (hidx >= half_total) return;

    float4 wp = spec_ray_w_pdf[hidx];
    if (wp.w <= 0.0f) return;

    int pix = q_spec_pix_map[hidx];
    float4 pt = g_pos_t[pix];
    float4 sa = g_spec_alb[pix];
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    float4 r0 = shared_ray_in[hidx * 2 + 0];
    float4 r1 = shared_ray_in[hidx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    f3 spec_w = mk3(wp.x, wp.y, wp.z);
    float pdf_spec = wp.w;

    float4 h0 = shared_hit_out[hidx * 2 + 0];
    float4 h1r = shared_hit_out[hidx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    unsigned long long rng;
    pcg_init(seed ^ 0xBEEF5A5AULL, (unsigned long long)pix + 97ULL, &rng);

    f3 add_spec = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        add_spec = mul3(had3(spec_w, sky), t_cam);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(spec_w, t_cam * t_b1);

        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_em * p_em, 1e-12f);
            add_spec = add3(add_spec, mul3(had3(w_tot, m1.emit), w_mis));
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            add_spec = add3(add_spec, had3(w_tot, nee1));

            f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
            f3 q_th = mk3(
                fminf(w_tot.x / sk0, 8.0f),
                fminf(w_tot.y / sk1, 8.0f),
                fminf(w_tot.z / sk2, 8.0f)
            );
            write_soa_q(q_spec_geom, q_spec_thru, half_total, hidx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
        }
    }

    float4 sp_cur = spec_irrad_buf[pix];
    spec_irrad_buf[pix] = make_float4(
        sp_cur.x + add_spec.x / sk0,
        sp_cur.y + add_spec.y / sk1,
        sp_cur.z + add_spec.z / sk2,
        1.0f
    );
}

// =================================================================================================
// 8. EXP_016: Dedicated Soft-Sun Blocker Shadow + Control-Variate CV-NBSRF (gi_mode = 6)
// =================================================================================================

extern "C" __global__ void tlas_sun_shadow_sw_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    float4* __restrict__ sun_vis_out,
    int W, int H, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x51175117ULL, (unsigned long long)pix + 17ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    if (dot3(norm, wi) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
        return;
    }
    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    TlasHit h = tlas_intersect_closest(orig, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    if (h.found) {
        sun_vis_out[pix] = make_float4(0.0f, fmaxf(h.t, 0.02f), u1, u2);
    } else {
        sun_vis_out[pix] = make_float4(1.0f, 0.0f, u1, u2);
    }
}

extern "C" __global__ void tlas_sun_shadow_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    float4* __restrict__ sun_vis_out,
    float4* __restrict__ shared_ray_in,
    int W, int H, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }
    unsigned long long rng;
    pcg_init(seed ^ 0x51175117ULL, (unsigned long long)pix + 17ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
    if (dot3(norm, wi) <= 1e-5f) return;

    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
    shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, FLT_BIG);
}

extern "C" __global__ void tlas_sun_shadow_finish_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    float4* __restrict__ sun_vis_out,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    if (shared_ray_in[pix * 2 + 1].w <= 0.0f) return;
    float t_hit = shared_hit_out[pix * 2 + 0].x;
    float4 sv = sun_vis_out[pix];
    if (t_hit >= 0.0f) {
        sun_vis_out[pix] = make_float4(0.0f, fmaxf(t_hit, 0.02f), sv.z, sv.w);
    } else {
        sun_vis_out[pix] = make_float4(1.0f, 0.0f, sv.z, sv.w);
    }
}

extern "C" __global__ void tlas_trace_batch_sw_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float4* __restrict__ shared_ray_in,
    float4* __restrict__ shared_hit_out,
    const int* __restrict__ ray_count,
    int max_rays
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*ray_count, max_rays);
    if (idx >= n_act) return;

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    if (r1.w <= 0.0f) {
        shared_hit_out[idx * 2 + 0] = make_float4(-1.0f, 0.0f, 0.0f, 0.0f);
        shared_hit_out[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    TlasHit h = tlas_intersect_closest(
        mk3(r0.x, r0.y, r0.z), mk3(r1.x, r1.y, r1.z), r1.w,
        tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade
    );
    if (h.found) {
        unsigned int blas_tri_off = __float_as_uint(tlas_instances[h.inst_slot * 40 + 37]);
        unsigned int local_tri = (h.tri_idx >= blas_tri_off) ? (h.tri_idx - blas_tri_off) : 0U;
        shared_hit_out[idx * 2 + 0] = make_float4(h.t, h.u, h.v, __uint_as_float(h.inst_slot));
        shared_hit_out[idx * 2 + 1] = make_float4(__uint_as_float(local_tri), __uint_as_float(0U), 0.0f, 0.0f);
    } else {
        shared_hit_out[idx * 2 + 0] = make_float4(-1.0f, 0.0f, 0.0f, 0.0f);
        shared_hit_out[idx * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__inline__ __device__ f3 cosine_sample_hemisphere(f3 n, float u1, float u2) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    float r = sqrtf(fmaxf(u1, 0.0f));
    float z = sqrtf(fmaxf(1.0f - u1, 0.0f));
    return norm3(add3(add3(mul3(tx, r * cp), mul3(bx, r * sp)), mul3(n, z)));
}

extern "C" __global__ void tlas_cv_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ nbsrf_diff_pred_unc,
    const float4* __restrict__ nbsrf_spec_pred_unc,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float4* __restrict__ shared_ray_in,
    float4* __restrict__ cv_meta_w_p,
    float4* __restrict__ cv_lhat_pdf,
    int*    __restrict__ cv_pix_kind,
    int*    __restrict__ cv_count,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode,
    float cx, float cy, float cz,
    int W, int H, int max_cv_rays, int frame_idx, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    int x = pix % W, y = pix / W;
    float crevice = 0.0f;
    float t_xm = pt.w, t_xp = pt.w, t_ym = pt.w, t_yp = pt.w;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qp = qy * W + qx;
        float4 ptq = g_pos_t[qp];
        if (ptq.w < 0.0f) { crevice = 1.0f; continue; }
        if (k == 0) t_xm = ptq.w; else if (k == 1) t_xp = ptq.w;
        else if (k == 2) t_ym = ptq.w; else t_yp = ptq.w;
        float4 nrq = g_norm_r[qp];
        float nd = fmaxf(norm.x * nrq.x + norm.y * nrq.y + norm.z * nrq.z, 0.0f);
        crevice = fmaxf(crevice, fminf(fmaxf((1.0f - nd) - 0.50f, 0.0f) * 2.0f, 1.0f));
    }
    float denom_t = fmaxf(pt.w, 0.25f);
    float lap_z = (fabsf(t_xm + t_xp - 2.0f * pt.w) + fabsf(t_ym + t_yp - 2.0f * pt.w)) / denom_t;
    crevice = fmaxf(crevice, fminf(fmaxf(lap_z - 0.032f, 0.0f) * 14.0f, 1.0f));

    unsigned long long rng;
    pcg_init(seed ^ 0xC07B07C0ULL, (unsigned long long)pix + 59ULL, &rng);

    if (wd > 0.02f) {
        float4 pd_u = nbsrf_diff_pred_unc[pix];
        diff_irrad_buf[pix] = make_float4((pd_u.x * t_cam) / dk0, (pd_u.y * t_cam) / dk1, (pd_u.z * t_cam) / dk2, 1.0f);

        float p_d = (unc_mode == 3)
            ? fminf(fmaxf(tau_unc, 0.15f), 1.0f)
            : fminf(fmaxf(0.15f + 0.28f * pd_u.w + 0.24f * crevice, 0.15f), 0.62f);
        if (rng_f32(&rng) < p_d) {
            f3 wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
            float ndwi = fmaxf(dot3(norm, wi_d), 1e-4f);
            float pdf_d = ndwi * 0.318309886f;
            int slot = atomicAdd(cv_count, 1);
            if (slot < max_cv_rays) {
                f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                shared_ray_in[slot * 2 + 1] = make_float4(wi_d.x, wi_d.y, wi_d.z, FLT_BIG);
                cv_meta_w_p[slot] = make_float4(alb.x * wd * t_cam, alb.y * wd * t_cam, alb.z * wd * t_cam, p_d);
                cv_lhat_pdf[slot] = make_float4(pd_u.x * t_cam, pd_u.y * t_cam, pd_u.z * t_cam, pdf_d);
                cv_pix_kind[slot] = (int)((unsigned int)pix | 0x80000000U);
            }
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
        } else if (adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[2], 1U);
        }
    }

    if (sf > 0.04f) {
        bool mirror_cb = (rough < 0.24f);
        bool cb_active = (((x + y + frame_idx) & 1) == 0);
        if (mirror_cb && !cb_active) {
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 0.0f);
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[0], 1U);
        } else {
            float4 ps_u = nbsrf_spec_pred_unc[pix];
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + (ps_u.x * t_cam) / sk0,
                sp_cur.y + (ps_u.y * t_cam) / sk1,
                sp_cur.z + (ps_u.z * t_cam) / sk2,
                1.0f
            );

            if (rough < 0.72f) {
                float p_s = (unc_mode == 3)
                    ? fminf(fmaxf(tau_unc, 0.14f), 1.0f)
                    : (mirror_cb ? 1.0f : fminf(fmaxf(0.14f + 0.30f * ps_u.w + 0.18f * crevice, 0.14f), 0.55f));
                if (rng_f32(&rng) < p_s) {
                    f3 wi_s, spec_w; float pdf_spec;
                    if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                        int slot = atomicAdd(cv_count, 1);
                        if (slot < max_cv_rays) {
                            f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                            shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                            shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                            cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, p_s);
                            cv_lhat_pdf[slot] = make_float4(ps_u.x * t_cam, ps_u.y * t_cam, ps_u.z * t_cam, pdf_spec);
                            cv_pix_kind[slot] = (int)((unsigned int)pix | 0xC0000000U);
                        }
                        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
                    }
                } else if (adaptive_stats != nullptr) {
                    atomicAdd(&adaptive_stats[0], 1U);
                }
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[0], 1U);
            }
        }
    } else {
        spec_irrad_buf[pix].w = 1.0f;
    }
}

extern "C" __global__ void tlas_cv_shade_hits_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const int*    __restrict__ cv_count,
    const float*  __restrict__ tlas_nodes,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_nodes,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru,
    int max_cv_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*cv_count, max_cv_rays);
    if (idx >= n_act) return;

    q_cv_geom[15 * max_cv_rays + idx] = 0.0f;
    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x3FFFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);

    float4 wp = cv_meta_w_p[idx];
    float4 lp = cv_lhat_pdf[idx];
    f3 w_cam = mk3(wp.x, wp.y, wp.z);
    float p_prob = fmaxf(wp.w, 0.10f);
    f3 lhat = mk3(lp.x, lp.y, lp.z);
    float pdf_dir = fmaxf(lp.w, 1e-6f);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x99887766ULL, (unsigned long long)idx + 113ULL, &rng);

    f3 l_known = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        l_known = had3(w_cam, sky);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(w_cam, t_b1);

        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_em * p_em, 1e-12f);
            l_known = mul3(had3(w_tot, m1.emit), w_mis);
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            l_known = had3(w_tot, nee1);

            float eff_p_q = fmaxf(p_prob, 0.30f);
            f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
            f3 q_th = mk3(
                fminf(w_tot.x / (eff_p_q * k0), 12.0f),
                fminf(w_tot.y / (eff_p_q * k1), 12.0f),
                fminf(w_tot.z / (eff_p_q * k2), 12.0f)
            );
            write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
        }
    }

    // Variance-stabilized importance weight (eliminates 6x-12x 1/p_d blotch explosions while preserving responsive updates)
    float eff_p = fmaxf(p_prob, 0.30f);
    float inv_pk0 = 1.0f / (eff_p * k0);
    float inv_pk1 = 1.0f / (eff_p * k1);
    float inv_pk2 = 1.0f / (eff_p * k2);
    // Soft firefly guard on single-ray indirect bounce outliers (>18.0 HDR)
    float lk_l = 0.2126f * l_known.x + 0.7152f * l_known.y + 0.0722f * l_known.z;
    if (lk_l > 18.0f) {
        float sc = 18.0f / lk_l;
        l_known = mul3(l_known, sc);
    }
    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    dst_buf[pix] = make_float4(
        cur.x + (l_known.x - lhat.x) * inv_pk0,
        cur.y + (l_known.y - lhat.y) * inv_pk1,
        cur.z + (l_known.z - lhat.z) * inv_pk2,
        1.0f
    );
}

// =========================================================================
// Section 9: N-BSRF 3.0 Neural-First Kernels (gi_mode == 7)
//   - tlas_collect_shadow_ao_v3_kernel : 4,096 stratified probes -> (V_sun, AO_0.9m, V_area)
//   - tlas_v3_sun_sw_kernel / tlas_v3_sun_emit_kernel : Neural Sun Shadow + penumbra refinement
//   - tlas_v3_gi_emit_rays_kernel & tlas_v3_gi_shade_hits_kernel :
//       * Mirror surfaces (sf>0.08 && rough<0.14): full-res exact 1st-bounce GGX + spec_hit_t parallax
//       * Satin/rough & diffuse: V3 64-wide MLP + bounded CV (eff_p>=0.50/0.55)
// =========================================================================

extern "C" __global__ void tlas_collect_shadow_ao_v3_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    float* __restrict__ shad_geom,   // [max_probes * 16]
    float* __restrict__ shad_tgt,    // [max_probes * 3] -> (V_sun, AO_contact, V_area)
    int*   __restrict__ shad_count,
    float cx, float cy, float cz,
    int W, int H, int max_probes, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_probes) return;

    unsigned long long rng;
    pcg_init(seed ^ 0x5A170003ULL, (unsigned long long)idx + 13ULL, &rng);

    int gx = idx & 63;
    int gy = (idx >> 6) & 63;
    int px = min((int)(((float)gx + rng_f32(&rng)) * (float)W / 64.0f), W - 1);
    int py = min((int)(((float)gy + rng_f32(&rng)) * (float)H / 64.0f), H - 1);
    int pix = py * W + px;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        // Fallback random screen pixel to maintain dense surface probe count in open-sky views
        int rx = min((int)(rng_f32(&rng) * (float)W), W - 1);
        int ry = min((int)(rng_f32(&rng) * (float)H), H - 1);
        pix = ry * W + rx;
        pt = g_pos_t[pix];
        if (pt.w < 0.0f) return;
    }

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    float sf = g_spec_alb[pix].w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    f3 orig = add3(pos, mul3(norm, 8e-4f));

    // 1) Sun visibility target
    float v_sun = 1.0f;
    if ((env[4] + env[5] + env[6]) > 1e-4f) {
        f3 sdir = mk3(env[0], env[1], env[2]);
        f3 wi_s = sample_sun_dir(sdir, env[3], rng_f32(&rng), rng_f32(&rng));
        if (dot3(norm, wi_s) <= 1e-5f) {
            v_sun = 0.0f;
        } else {
            v_sun = tlas_occluded(orig, wi_s, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect) ? 0.0f : 1.0f;
        }
    }

    // 2) Contact Ambient Occlusion (2 cosine rays up to 0.90m with linear distance falloff)
    const float ao_rad = 0.90f;
    float ao_sum = 0.0f;
    for (int k = 0; k < 2; ++k) {
        f3 wi_ao = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
        bool occ = tlas_occluded(orig, wi_ao, ao_rad, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect);
        ao_sum += occ ? 0.0f : 1.0f;
    }
    float ao_contact = 0.5f * ao_sum;

    // 3) Representative Area-Light visibility target
    float v_area = 1.0f;
    if (num_emit > 0) {
        int tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
        float bu, bv;
        sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &bu, &bv);
        f3 rd_c, rs_c, wi_a; float dist_a, apdf_a;
        eval_light_candidate_split(pos, norm, wo, mk3(1.0f, 1.0f, 1.0f), mk3(0.0f, 0.0f, 0.0f), 0.9f, 0.0f, 1, tid, bu, bv, emissives, num_emit, env, &rd_c, &rs_c, &wi_a, &dist_a, &apdf_a);
        if (dot3(norm, wi_a) <= 1e-5f) {
            v_area = 0.0f;
        } else if (dist_a > 1e-3f) {
            v_area = tlas_occluded(orig, wi_a, dist_a - 6e-4f, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect) ? 0.0f : 1.0f;
        }
    }

    int slot = atomicAdd(shad_count, 1);
    if (slot >= max_probes) return;
    float* gp = shad_geom + slot * 16;
    gp[0] = pos.x; gp[1] = pos.y; gp[2] = pos.z;
    gp[3] = wo.x;  gp[4] = wo.y;  gp[5] = wo.z;
    gp[6] = norm.x; gp[7] = norm.y; gp[8] = norm.z;
    gp[9] = 1.0f;  gp[10] = 1.0f; gp[11] = 1.0f;
    gp[12] = rough; gp[13] = sf; gp[14] = fabsf(dot3(norm, wo)); gp[15] = 1.0f;
    shad_tgt[slot * 3 + 0] = v_sun;
    shad_tgt[slot * 3 + 1] = ao_contact;
    shad_tgt[slot * 3 + 2] = v_area;
}

extern "C" __global__ void tlas_v3_sun_sw_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ shad_pred_unc,
    float4* __restrict__ sun_vis_out,
    unsigned int* __restrict__ shad_stats, // [0]=skipped_neural, [1]=traced
    int W, int H, int frame_idx, int use_shadow_head, int blind_zero, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x51175117ULL, (unsigned long long)pix + 17ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    if (dot3(norm, wi) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
        return;
    }

    if (use_shadow_head != 0 && blind_zero == 0 && frame_idx >= 4 && shad_pred_unc != nullptr) {
        int x = pix % W, y = pix / W;
        if (x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
            float4 sp  = shad_pred_unc[pix];
            float4 spl = shad_pred_unc[pix - 1];
            float4 spr = shad_pred_unc[pix + 1];
            float4 spu = shad_pred_unc[pix - W];
            float4 spd = shad_pred_unc[pix + W];
            float max_sig = fmaxf(sp.w, fmaxf(fmaxf(spl.w, spr.w), fmaxf(spu.w, spd.w)));
            float min_v = fminf(sp.x, fminf(fminf(spl.x, spr.x), fminf(spu.x, spd.x)));
            float max_v = fmaxf(sp.x, fmaxf(fmaxf(spl.x, spr.x), fmaxf(spu.x, spd.x)));
            bool conf_lit = (max_sig < 0.05f && min_v > 0.96f);
            bool conf_dark = (max_sig < 0.05f && max_v < 0.04f);
            // Unbiased stochastic skip only inside deep-consensus interiors (20% random trace keeps temporal shadow accurate with zero polka-dot artifacts)
            if ((conf_lit || conf_dark) && rng_f32(&rng) >= 0.20f) {
                sun_vis_out[pix] = conf_lit
                    ? make_float4(1.0f, 0.0f, u1, u2)
                    : make_float4(0.0f, 0.25f, u1, u2);
                if (shad_stats != nullptr) atomicAdd(&shad_stats[0], 1U);
                return;
            }
        }
    }

    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    TlasHit h = tlas_intersect_closest(orig, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    if (h.found) {
        sun_vis_out[pix] = make_float4(0.0f, fmaxf(h.t, 0.02f), u1, u2);
    } else {
        sun_vis_out[pix] = make_float4(1.0f, 0.0f, u1, u2);
    }
    if (shad_stats != nullptr) atomicAdd(&shad_stats[1], 1U);
}

extern "C" __global__ void tlas_v3_sun_emit_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ shad_pred_unc,
    float4* __restrict__ sun_vis_out,
    float4* __restrict__ shared_ray_in,
    unsigned int* __restrict__ shad_stats, // [0]=skipped_neural, [1]=traced
    int W, int H, int frame_idx, int use_shadow_head, int blind_zero, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x51175117ULL, (unsigned long long)pix + 17ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
    if (dot3(norm, wi) <= 1e-5f) return;

    if (use_shadow_head != 0 && blind_zero == 0 && frame_idx >= 4 && shad_pred_unc != nullptr) {
        int x = pix % W, y = pix / W;
        if (x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
            float4 sp  = shad_pred_unc[pix];
            float4 spl = shad_pred_unc[pix - 1];
            float4 spr = shad_pred_unc[pix + 1];
            float4 spu = shad_pred_unc[pix - W];
            float4 spd = shad_pred_unc[pix + W];
            float max_sig = fmaxf(sp.w, fmaxf(fmaxf(spl.w, spr.w), fmaxf(spu.w, spd.w)));
            float min_v = fminf(sp.x, fminf(fminf(spl.x, spr.x), fminf(spu.x, spd.x)));
            float max_v = fmaxf(sp.x, fmaxf(fmaxf(spl.x, spr.x), fmaxf(spu.x, spd.x)));
            bool conf_lit = (max_sig < 0.05f && min_v > 0.96f);
            bool conf_dark = (max_sig < 0.05f && max_v < 0.04f);
            // Unbiased stochastic skip only inside deep-consensus interiors (20% random trace keeps temporal shadow accurate with zero polka-dot artifacts)
            if ((conf_lit || conf_dark) && rng_f32(&rng) >= 0.20f) {
                sun_vis_out[pix] = conf_lit
                    ? make_float4(1.0f, 0.0f, u1, u2)
                    : make_float4(0.0f, 0.25f, u1, u2);
                if (shad_stats != nullptr) atomicAdd(&shad_stats[0], 1U);
                return;
            }
        }
    }

    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
    shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, FLT_BIG);
    if (shad_stats != nullptr) atomicAdd(&shad_stats[1], 1U);
}

extern "C" __global__ void tlas_v3_gi_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v3_diff_pred_unc,
    const float4* __restrict__ v3_spec_pred_unc,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,        // initialized -1; updated on hit for virtual reflection parallax
    float4* __restrict__ shared_ray_in,
    float4* __restrict__ cv_meta_w_p,
    float4* __restrict__ cv_lhat_pdf,
    int*    __restrict__ cv_pix_kind,
    int*    __restrict__ cv_count,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode,
    float cx, float cy, float cz,
    int W, int H, int max_cv_rays, int frame_idx, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    spec_hit_t[pix] = -1.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);

    int x = pix % W, y = pix / W;
    float crevice = 0.0f;
    float t_xm = pt.w, t_xp = pt.w, t_ym = pt.w, t_yp = pt.w;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qp = qy * W + qx;
        float4 ptq = g_pos_t[qp];
        if (ptq.w < 0.0f) { crevice = 1.0f; continue; }
        if (k == 0) t_xm = ptq.w; else if (k == 1) t_xp = ptq.w;
        else if (k == 2) t_ym = ptq.w; else t_yp = ptq.w;
        float4 nrq = g_norm_r[qp];
        float nd = fmaxf(norm.x * nrq.x + norm.y * nrq.y + norm.z * nrq.z, 0.0f);
        crevice = fmaxf(crevice, fminf(fmaxf((1.0f - nd) - 0.50f, 0.0f) * 2.0f, 1.0f));
    }
    float denom_t = fmaxf(pt.w, 0.25f);
    float lap_z = (fabsf(t_xm + t_xp - 2.0f * pt.w) + fabsf(t_ym + t_yp - 2.0f * pt.w)) / denom_t;
    crevice = fmaxf(crevice, fminf(fmaxf(lap_z - 0.032f, 0.0f) * 14.0f, 1.0f));

    unsigned long long rng;
    pcg_init(seed ^ 0x3377AA55ULL, (unsigned long long)pix + 59ULL, &rng);

    // 1) Diffuse Indirect (Neural 64-wide V3 MLP + UNBIASED CV with p >= 0.24)
    if (wd > 0.02f) {
        float4 pd_u = v3_diff_pred_unc[pix];
        diff_irrad_buf[pix] = make_float4((pd_u.x * t_cam) / dk0, (pd_u.y * t_cam) / dk1, (pd_u.z * t_cam) / dk2, 1.0f);
        float p_d_min = (wd < 0.20f) ? 0.20f : 0.30f;
        float p_d = (unc_mode == 3)
            ? fminf(fmaxf(tau_unc, p_d_min), 1.0f)
            : fminf(fmaxf(p_d_min + 0.24f * pd_u.w + 0.16f * crevice, p_d_min), 0.68f);
        if (rng_f32(&rng) < p_d) {
            f3 wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
            float ndwi = fmaxf(dot3(norm, wi_d), 1e-4f);
            float pdf_d = ndwi * 0.318309886f;
            int slot = atomicAdd(cv_count, 1);
            if (slot < max_cv_rays) {
                f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                shared_ray_in[slot * 2 + 1] = make_float4(wi_d.x, wi_d.y, wi_d.z, FLT_BIG);
                cv_meta_w_p[slot] = make_float4(alb.x * wd * t_cam, alb.y * wd * t_cam, alb.z * wd * t_cam, p_d);
                cv_lhat_pdf[slot] = make_float4(pd_u.x * t_cam, pd_u.y * t_cam, pd_u.z * t_cam, pdf_d);
                cv_pix_kind[slot] = (int)((unsigned int)pix | 0x80000000U);
            }
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
        } else if (adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[2], 1U);
        }
    }

    // 2) Specular Indirect:
    //    - Pure mirrors (sf > 0.25 && rough < 0.08): 100% full-res exact 1-bounce GGX + 2nd-bounce neural
    //    - Satin/rough & textured wet tiles/walls: 64-wide V3 MLP_spec + UNBIASED CV (p >= 0.26)
    if (sf > 0.04f) {
        bool is_mirror = (sf > 0.25f && rough < 0.055f);
        if (is_mirror) {
            spec_irrad_buf[pix].w = 1.0f;
            f3 wi_s, spec_w; float pdf_spec;
            if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, 1.0f);
                    cv_lhat_pdf[slot] = make_float4(0.0f, 0.0f, 0.0f, pdf_spec);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0xE0000000U); // Mirror direct flag (bit 29)
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
            }
        } else {
            float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
            float4 ps_u = v3_spec_pred_unc[pix];
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + (ps_u.x * t_cam) / sk0,
                sp_cur.y + (ps_u.y * t_cam) / sk1,
                sp_cur.z + (ps_u.z * t_cam) / sk2,
                1.0f
            );
            if (rough < 0.72f) {
                float p_s_min = (sf < 0.20f) ? 0.18f : 0.32f;
                float p_s = (unc_mode == 3)
                    ? fminf(fmaxf(tau_unc, p_s_min), 1.0f)
                    : fminf(fmaxf(p_s_min + 0.26f * ps_u.w + 0.14f * crevice, p_s_min), 0.68f);
                if (rng_f32(&rng) < p_s) {
                    f3 wi_s, spec_w; float pdf_spec;
                    if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                        int slot = atomicAdd(cv_count, 1);
                        if (slot < max_cv_rays) {
                            f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                            shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                            shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                            cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, p_s);
                            cv_lhat_pdf[slot] = make_float4(ps_u.x * t_cam, ps_u.y * t_cam, ps_u.z * t_cam, pdf_spec);
                            cv_pix_kind[slot] = (int)((unsigned int)pix | 0xC0000000U);
                        }
                        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
                    }
                } else if (adaptive_stats != nullptr) {
                    atomicAdd(&adaptive_stats[0], 1U);
                }
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[0], 1U);
            }
        }
    } else {
        spec_irrad_buf[pix].w = 1.0f;
    }
}

extern "C" __global__ void tlas_v3_gi_shade_hits_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const int*    __restrict__ cv_count,
    const float*  __restrict__ tlas_nodes,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_nodes,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru,
    int max_cv_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*cv_count, max_cv_rays);
    if (idx >= n_act) return;

    q_cv_geom[15 * max_cv_rays + idx] = 0.0f;
    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x1FFFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);
    bool is_mirror_direct = ((pk & 0x20000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);

    float4 wp = cv_meta_w_p[idx];
    float4 lp = cv_lhat_pdf[idx];
    f3 w_cam = mk3(wp.x, wp.y, wp.z);
    float p_prob = fmaxf(wp.w, 0.10f);
    f3 lhat = mk3(lp.x, lp.y, lp.z);
    float pdf_dir = fmaxf(lp.w, 1e-6f);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    if (is_spec && h1.found) {
        spec_hit_t[pix] = h1.t;
    }

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x66554433ULL, (unsigned long long)pix + 113ULL, &rng);

    f3 l_known = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        l_known = had3(w_cam, sky);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(w_cam, t_b1);

        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_em * p_em, 1e-12f);
            l_known = mul3(had3(w_tot, m1.emit), w_mis);
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            if (is_mirror_direct && m1.rough > 0.25f) {
                f3 nee2 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                nee1 = mul3(add3(nee1, nee2), 0.5f);
            }
            l_known = had3(w_tot, nee1);

            // UNBIASED exact p_prob normalization (p_prob >= 0.24/0.26 -> max 4.16x, ZERO expectation bias!)
            float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
            f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
            f3 q_th = mk3(
                fminf(w_tot.x / (eff_p_q * k0), 14.0f),
                fminf(w_tot.y / (eff_p_q * k1), 14.0f),
                fminf(w_tot.z / (eff_p_q * k2), 14.0f)
            );
            write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
        }
    }

    float eff_p = is_mirror_direct ? 1.0f : p_prob;
    float inv_pk0 = 1.0f / (eff_p * k0);
    float inv_pk1 = 1.0f / (eff_p * k1);
    float inv_pk2 = 1.0f / (eff_p * k2);
    float lk_l = 0.2126f * l_known.x + 0.7152f * l_known.y + 0.0722f * l_known.z;
    if (lk_l > 12.0f) {
        float sc = 12.0f / lk_l;
        l_known = mul3(l_known, sc);
    }
    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    if (is_mirror_direct) {
        // Pure exact 1st-bounce mirror reflection + N-BSRF V3 2nd-bounce (no subtraction noise!)
        dst_buf[pix] = make_float4(
            cur.x + l_known.x / k0,
            cur.y + l_known.y / k1,
            cur.z + l_known.z / k2,
            1.0f
        );
    } else {
        dst_buf[pix] = make_float4(
            cur.x + (l_known.x - lhat.x) * inv_pk0,
            cur.y + (l_known.y - lhat.y) * inv_pk1,
            cur.z + (l_known.z - lhat.z) * inv_pk2,
            1.0f
        );
    }
}


// =====================================================================
// N-BSRF 4.0 Self-Reliant Neural Engine Wavefront Kernels (gi_mode = 8)
// =====================================================================

__inline__ __device__ unsigned int pack_rgb8_tlas(f3 c) {
    unsigned int r = (unsigned int)min(max((int)(c.x * 255.0f + 0.5f), 0), 255);
    unsigned int g = (unsigned int)min(max((int)(c.y * 255.0f + 0.5f), 0), 255);
    unsigned int b = (unsigned int)min(max((int)(c.z * 255.0f + 0.5f), 0), 255);
    return r | (g << 8) | (b << 16);
}

__inline__ __device__ unsigned int pack_logrgb8_tlas(f3 c) {
    const float sc = 255.0f / 4.5f;
    unsigned int r = (unsigned int)min(max((int)(log1pf(fmaxf(c.x, 0.0f)) * sc + 0.5f), 0), 255);
    unsigned int g = (unsigned int)min(max((int)(log1pf(fmaxf(c.y, 0.0f)) * sc + 0.5f), 0), 255);
    unsigned int b = (unsigned int)min(max((int)(log1pf(fmaxf(c.z, 0.0f)) * sc + 0.5f), 0), 255);
    return r | (g << 8) | (b << 16);
}

// Collect 3-bounce training paths + auxiliary demodulated albedos, exact mirror d_hit, and direct outgoing L_scene
extern "C" __global__ void tlas_collect_v4_train_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,      // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_direct_w,  // M_rays * MAX_TRAIN_DEPTH * 6
    float* __restrict__ step_aux,       // M_rays * MAX_TRAIN_DEPTH * 4: [da_u32, sa_u32, d_hit_gt, dl_logrgb8]
    float* __restrict__ tail_geom,      // M_rays * 16
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        int cidx = r * MAX_TRAIN_DEPTH + k;
        step_geom[cidx * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[cidx * 6 + j] = 0.0f;
        for (int j = 0; j < 4; ++j) step_aux[cidx * 4 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x4B37BEEFULL, (unsigned long long)r + 29ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        f3 dl_here = mk3(0.0f, 0.0f, 0.0f);
        bool has_dl_here = false;
        if (rec_k > 0) {
            dl_here = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            has_dl_here = true;
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl_here.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl_here.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl_here.z;
        }

        if (bounce >= start_off) {
            if (rec_k == MAX_TRAIN_DEPTH) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                break;
            }
            f3 wi, bw; float bpdf, r_s;
            if (!sample_bsdf_full_split(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw, &r_s)) {
                break;
            }
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            float* gp = step_geom + cidx * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f + r_s;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;

            // Auxiliary: [0]=da_rgb8, [1]=sa_rgb8, [2]=mirror reflection hit distance d_hit, [3]=direct outgoing log-RGB (+valid flag)
            step_aux[cidx * 4 + 0] = __uint_as_float(pack_rgb8_tlas(mat.alb));
            step_aux[cidx * 4 + 1] = __uint_as_float(pack_rgb8_tlas(mat.spec_alb));
            float hit_t_gt = 0.0f;
            if (mat.spec_frac > 0.12f && mat.rough < 0.22f) {
                float ndw = dot3(n, wo);
                f3 w_r = norm3(sub3(mul3(n, 2.0f * ndw), wo));
                if (dot3(n, w_r) > 1e-4f) {
                    TlasHit hr = tlas_intersect_closest(add3(h.pos, mul3(n, 5e-4f)), w_r, 40.0f, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                    hit_t_gt = hr.found ? fminf(fmaxf(hr.t, 0.05f), 40.0f) : 16.0f;
                }
            }
            step_aux[cidx * 4 + 2] = hit_t_gt;
            unsigned int dl_pk = has_dl_here ? (0x01000000U | pack_logrgb8_tlas(dl_here)) : 0U;
            step_aux[cidx * 4 + 3] = __uint_as_float(dl_pk);

            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// Stratified V4 Shadow/Penumbra/AO/Area Probe Collector -> shad_tgt[slot*4 + 0..3]: (V_sun, d_occ_norm, AO, V_area)
extern "C" __global__ void tlas_collect_shadow_ao_v4_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    float* __restrict__ shad_geom,   // [max_probes * 16]
    float* __restrict__ shad_tgt,    // [max_probes * 4]
    int*   __restrict__ shad_count,
    float cx, float cy, float cz,
    int W, int H, int max_probes, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_probes) return;

    unsigned long long rng;
    pcg_init(seed ^ 0x4A170004ULL, (unsigned long long)idx + 19ULL, &rng);

    int gx = idx & 63;
    int gy = (idx >> 6) & 63;
    int px = min((int)(((float)gx + rng_f32(&rng)) * (float)W / 64.0f), W - 1);
    int py = min((int)(((float)gy + rng_f32(&rng)) * (float)H / 64.0f), H - 1);
    int pix = py * W + px;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        int rx = min((int)(rng_f32(&rng) * (float)W), W - 1);
        int ry = min((int)(rng_f32(&rng) * (float)H), H - 1);
        pix = ry * W + rx;
        pt = g_pos_t[pix];
        if (pt.w < 0.0f) return;
    }

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    float sf = g_spec_alb[pix].w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    f3 orig = add3(pos, mul3(norm, 8e-4f));

    // 1) Sun visibility + blocker distance d_occ_norm = min(t_occ / 12m, 1)
    float v_sun = 1.0f;
    float d_occ_norm = 1.0f;
    if ((env[4] + env[5] + env[6]) > 1e-4f) {
        f3 sdir = mk3(env[0], env[1], env[2]);
        f3 wi_s = sample_sun_dir(sdir, env[3], rng_f32(&rng), rng_f32(&rng));
        if (dot3(norm, wi_s) <= 1e-5f) {
            v_sun = 0.0f;
            d_occ_norm = 0.02f;
        } else {
            TlasHit hs = tlas_intersect_closest(orig, wi_s, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
            if (hs.found) {
                v_sun = 0.0f;
                d_occ_norm = fminf(fmaxf(hs.t / 12.0f, 0.01f), 1.0f);
            } else {
                v_sun = 1.0f;
                d_occ_norm = 1.0f;
            }
        }
    }

    // 2) Contact Ambient Occlusion (2 cosine rays up to 0.90m)
    const float ao_rad = 0.90f;
    float ao_sum = 0.0f;
    for (int k = 0; k < 2; ++k) {
        f3 wi_ao = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
        bool occ = tlas_occluded(orig, wi_ao, ao_rad, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect);
        ao_sum += occ ? 0.0f : 1.0f;
    }
    float ao_contact = 0.5f * ao_sum;

    // 3) Representative Area-Light visibility target
    float v_area = 1.0f;
    if (num_emit > 0) {
        int tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
        float bu, bv;
        sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &bu, &bv);
        f3 rd_c, rs_c, wi_a; float dist_a, apdf_a;
        eval_light_candidate_split(pos, norm, wo, mk3(1.0f, 1.0f, 1.0f), mk3(0.0f, 0.0f, 0.0f), 0.9f, 0.0f, 1, tid, bu, bv, emissives, num_emit, env, &rd_c, &rs_c, &wi_a, &dist_a, &apdf_a);
        if (dot3(norm, wi_a) <= 1e-5f) {
            v_area = 0.0f;
        } else if (dist_a > 1e-3f) {
            v_area = tlas_occluded(orig, wi_a, dist_a - 6e-4f, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect) ? 0.0f : 1.0f;
        }
    }

    int slot = atomicAdd(shad_count, 1);
    if (slot >= max_probes) return;
    float* gp = shad_geom + slot * 16;
    gp[0] = pos.x; gp[1] = pos.y; gp[2] = pos.z;
    gp[3] = wo.x;  gp[4] = wo.y;  gp[5] = wo.z;
    gp[6] = norm.x; gp[7] = norm.y; gp[8] = norm.z;
    gp[9] = 1.0f;  gp[10] = 1.0f; gp[11] = 1.0f;
    gp[12] = rough; gp[13] = sf; gp[14] = fabsf(dot3(norm, wo)); gp[15] = 1.0f;
    shad_tgt[slot * 4 + 0] = v_sun;
    shad_tgt[slot * 4 + 1] = d_occ_norm;
    shad_tgt[slot * 4 + 2] = ao_contact;
    shad_tgt[slot * 4 + 3] = v_area;
}

extern "C" __global__ void tlas_v4_sun_sw_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ shad_pred_unc, // (V_sun, d_occ_norm, AO, sigma_shad)
    float4* __restrict__ sun_vis_out,
    unsigned int* __restrict__ shad_stats,
    int W, int H, int frame_idx, int use_shadow_head, int blind_zero, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x41175117ULL, (unsigned long long)pix + 31ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    if (dot3(norm, wi) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
        return;
    }

    if (use_shadow_head != 0 && blind_zero == 0 && frame_idx >= 3 && shad_pred_unc != nullptr) {
        int x = pix % W, y = pix / W;
        if (x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
            float4 sp  = shad_pred_unc[pix];
            float4 spl = shad_pred_unc[pix - 1];
            float4 spr = shad_pred_unc[pix + 1];
            float4 spu = shad_pred_unc[pix - W];
            float4 spd = shad_pred_unc[pix + W];
            float max_sig = fmaxf(sp.w, fmaxf(fmaxf(spl.w, spr.w), fmaxf(spu.w, spd.w)));
            float min_v = fminf(sp.x, fminf(fminf(spl.x, spr.x), fminf(spu.x, spd.x)));
            float max_v = fmaxf(sp.x, fmaxf(fmaxf(spl.x, spr.x), fmaxf(spu.x, spd.x)));
            bool conf_lit = (max_sig < 0.075f && min_v > 0.92f && sp.x > 0.95f);
            bool conf_dark = (max_sig < 0.075f && max_v < 0.08f && sp.x < 0.05f);
            if ((conf_lit || conf_dark) && rng_f32(&rng) >= 0.08f) {
                float d_occ = fminf(fmaxf(sp.y * 12.0f, 0.03f), 12.0f);
                sun_vis_out[pix] = conf_lit
                    ? make_float4(1.0f, 0.0f, u1, u2)
                    : make_float4(0.0f, d_occ, u1, u2);
                if (shad_stats != nullptr) atomicAdd(&shad_stats[0], 1U);
                return;
            }
        }
    }

    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    TlasHit sh = tlas_intersect_closest(orig, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    if (sh.found) {
        sun_vis_out[pix] = make_float4(0.0f, fmaxf(sh.t, 0.02f), u1, u2);
    } else {
        sun_vis_out[pix] = make_float4(1.0f, 0.0f, u1, u2);
    }
    if (shad_stats != nullptr) atomicAdd(&shad_stats[1], 1U);
}

extern "C" __global__ void tlas_v4_sun_emit_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ shad_pred_unc,
    float4* __restrict__ sun_vis_out,
    float4* __restrict__ shared_ray_in,
    unsigned int* __restrict__ shad_stats,
    int W, int H, int frame_idx, int use_shadow_head, int blind_zero, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);

    float4 pt = g_pos_t[pix];
    float sun_sum = env[4] + env[5] + env[6];
    if (pt.w < 0.0f || sun_sum <= 1e-4f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(norm, sdir) <= 1e-5f) {
        sun_vis_out[pix] = make_float4(0.0f, 0.05f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0x41175117ULL, (unsigned long long)pix + 31ULL, &rng);
    float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
    f3 wi = sample_sun_dir(sdir, env[3], u1, u2);
    sun_vis_out[pix] = make_float4(0.0f, 0.05f, u1, u2);
    if (dot3(norm, wi) <= 1e-5f) return;

    if (use_shadow_head != 0 && blind_zero == 0 && frame_idx >= 3 && shad_pred_unc != nullptr) {
        int x = pix % W, y = pix / W;
        if (x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
            float4 sp  = shad_pred_unc[pix];
            float4 spl = shad_pred_unc[pix - 1];
            float4 spr = shad_pred_unc[pix + 1];
            float4 spu = shad_pred_unc[pix - W];
            float4 spd = shad_pred_unc[pix + W];
            float max_sig = fmaxf(sp.w, fmaxf(fmaxf(spl.w, spr.w), fmaxf(spu.w, spd.w)));
            float min_v = fminf(sp.x, fminf(fminf(spl.x, spr.x), fminf(spu.x, spd.x)));
            float max_v = fmaxf(sp.x, fmaxf(fmaxf(spl.x, spr.x), fmaxf(spu.x, spd.x)));
            bool conf_lit = (max_sig < 0.075f && min_v > 0.92f && sp.x > 0.95f);
            bool conf_dark = (max_sig < 0.075f && max_v < 0.08f && sp.x < 0.05f);
            if ((conf_lit || conf_dark) && rng_f32(&rng) >= 0.08f) {
                float d_occ = fminf(fmaxf(sp.y * 12.0f, 0.03f), 12.0f);
                sun_vis_out[pix] = conf_lit
                    ? make_float4(1.0f, 0.0f, u1, u2)
                    : make_float4(0.0f, d_occ, u1, u2);
                if (shad_stats != nullptr) atomicAdd(&shad_stats[0], 1U);
                return;
            }
        }
    }

    f3 orig = add3(mk3(pt.x, pt.y, pt.z), mul3(norm, 5e-4f));
    shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
    shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, FLT_BIG);
    if (shad_stats != nullptr) atomicAdd(&shad_stats[1], 1U);
}

// Confidence-Split Two-Level GI Ray Emitter for N-BSRF 4.0:
// Level A (u < tau_unc): 0 rays & ZERO CV subtraction noise (100% pure demodulated/mirror-warped neural field)
// Level B (u >= tau_unc || crevice || early warmup): p >= 0.32..0.72 unbiased CV trace
extern "C" __global__ void tlas_v4_gi_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v4_diff_pred_unc,
    const float4* __restrict__ v4_spec_pred_unc,
    const float4* __restrict__ v4_area_shad_unc, // .z = sig_dhit
    const float*  __restrict__ v4_dhit_pred,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float4* __restrict__ shared_ray_in,
    float4* __restrict__ cv_meta_w_p,
    float4* __restrict__ cv_lhat_pdf,
    int*    __restrict__ cv_pix_kind,
    int*    __restrict__ cv_count,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode,
    float cx, float cy, float cz,
    int W, int H, int max_cv_rays, int frame_idx, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    spec_hit_t[pix] = -1.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);

    int x = pix % W, y = pix / W;
    float min_nd = 1.0f, sky_edge = 0.0f;
    float t_xm = pt.w, t_xp = pt.w, t_ym = pt.w, t_yp = pt.w;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qp = qy * W + qx;
        float4 ptq = g_pos_t[qp];
        if (ptq.w < 0.0f) { sky_edge = 1.0f; continue; }
        if (k == 0) t_xm = ptq.w; else if (k == 1) t_xp = ptq.w;
        else if (k == 2) t_ym = ptq.w; else t_yp = ptq.w;
        float4 nrq = g_norm_r[qp];
        min_nd = fminf(min_nd, fmaxf(norm.x * nrq.x + norm.y * nrq.y + norm.z * nrq.z, 0.0f));
    }
    float denom_t = fmaxf(pt.w, 0.25f);
    float lap_z = (fabsf(t_xm + t_xp - 2.0f * pt.w) + fabsf(t_ym + t_yp - 2.0f * pt.w)) / denom_t;
    // Diffuse GI only needs CV on real depth discontinuities or sharp geometric corners (ignore normal-map bumps)
    float crevice_diff = fmaxf(sky_edge, fminf(fmaxf((1.0f - min_nd) - 0.72f, 0.0f) * 3.0f, 1.0f));
    crevice_diff = fmaxf(crevice_diff, fminf(fmaxf(lap_z - 0.11f, 0.0f) * 8.0f, 1.0f));
    float crevice_spec = fmaxf(sky_edge, fminf(fmaxf((1.0f - min_nd) - 0.55f, 0.0f) * 2.2f, 1.0f));
    crevice_spec = fmaxf(crevice_spec, fminf(fmaxf(lap_z - 0.055f, 0.0f) * 10.0f, 1.0f));

    unsigned long long rng;
    pcg_init(seed ^ 0x4477AA55ULL, (unsigned long long)pix + 67ULL, &rng);
    float tau = (tau_unc > 0.01f) ? tau_unc : 0.16f;
    float warmup = (frame_idx < 3) ? 1.0f : 0.0f;

    // 1) Diffuse Indirect (Demodulated NIRC + Two-Level Confidence Split)
    if (wd > 0.02f) {
        float4 pd_u = v4_diff_pred_unc[pix];
        diff_irrad_buf[pix] = make_float4((pd_u.x * t_cam) / dk0, (pd_u.y * t_cam) / dk1, (pd_u.z * t_cam) / dk2, 1.0f);
        float p_d = 0.0f;
        if (unc_mode == 3) {
            p_d = fminf(fmaxf(tau_unc, 0.02f), 1.0f);
        } else {
            float u_d = fmaxf(fmaxf(pd_u.w, crevice_diff), warmup);
            if (u_d >= tau) {
                p_d = fminf(fmaxf(0.32f + 0.36f * fminf(u_d, 1.0f), 0.32f), 0.72f);
            }
        }
        if (p_d > 0.0f && rng_f32(&rng) < p_d) {
            f3 wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
            float ndwi = fmaxf(dot3(norm, wi_d), 1e-4f);
            float pdf_d = ndwi * 0.318309886f;
            int slot = atomicAdd(cv_count, 1);
            if (slot < max_cv_rays) {
                f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                shared_ray_in[slot * 2 + 1] = make_float4(wi_d.x, wi_d.y, wi_d.z, FLT_BIG);
                cv_meta_w_p[slot] = make_float4(alb.x * wd * t_cam, alb.y * wd * t_cam, alb.z * wd * t_cam, p_d);
                cv_lhat_pdf[slot] = make_float4(pd_u.x * t_cam, pd_u.y * t_cam, pd_u.z * t_cam, pdf_d);
                cv_pix_kind[slot] = (int)((unsigned int)pix | 0x80000000U);
            }
            if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
        } else if (adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[2], 1U);
        }
    }

    // 2) Specular Indirect (Exact 1-bounce on metallic hero mirrors OR Cone-Prefiltered + d_hit Mirror-Warped N-BSRF 4.0)
    if (sf > 0.04f) {
        bool is_mirror = (sf > 0.45f && rough < 0.045f);
        if (is_mirror) {
            spec_irrad_buf[pix].w = 1.0f;
            f3 wi_s, spec_w; float pdf_spec;
            if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, 1.0f);
                    cv_lhat_pdf[slot] = make_float4(0.0f, 0.0f, 0.0f, pdf_spec);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0xE0000000U);
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
            }
        } else {
            float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
            float4 ps_u = v4_spec_pred_unc[pix];
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + (ps_u.x * t_cam) / sk0,
                sp_cur.y + (ps_u.y * t_cam) / sk1,
                sp_cur.z + (ps_u.z * t_cam) / sk2,
                1.0f
            );
            if (v4_dhit_pred != nullptr && v4_dhit_pred[pix] > 0.0f) {
                spec_hit_t[pix] = v4_dhit_pred[pix];
            }
            if (rough < 0.72f) {
                float p_s = 0.0f;
                if (unc_mode == 3) {
                    p_s = fminf(fmaxf(tau_unc, 0.02f), 1.0f);
                } else {
                    float sig_dh = (v4_area_shad_unc != nullptr && rough < 0.22f) ? (0.55f * v4_area_shad_unc[pix].z) : 0.0f;
                    float u_s = fmaxf(fmaxf(ps_u.w, fmaxf(crevice_spec, sig_dh)), warmup);
                    if (u_s >= tau) {
                        p_s = fminf(fmaxf(0.32f + 0.38f * fminf(u_s, 1.0f), 0.32f), 0.72f);
                    }
                }
                if (p_s > 0.0f && rng_f32(&rng) < p_s) {
                    f3 wi_s, spec_w; float pdf_spec;
                    if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                        int slot = atomicAdd(cv_count, 1);
                        if (slot < max_cv_rays) {
                            f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                            shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                            shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                            cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, p_s);
                            cv_lhat_pdf[slot] = make_float4(ps_u.x * t_cam, ps_u.y * t_cam, ps_u.z * t_cam, pdf_spec);
                            cv_pix_kind[slot] = (int)((unsigned int)pix | 0xC0000000U);
                        }
                        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
                    }
                } else if (adaptive_stats != nullptr) {
                    atomicAdd(&adaptive_stats[0], 1U);
                }
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[0], 1U);
            }
        }
    } else {
        spec_irrad_buf[pix].w = 1.0f;
    }
}

// =====================================================================
// Section 11: N-BSRF 5.0 Neural-First Kernels (gi_mode == 10)
//   - Demodulated training paths + direction probe (zero extra mirror trace)
//   - Exact unbiased Folded-vMF + Cosine Mixture Neural Path Guiding
//   - Mirror-into-Mirror 2-bounce + unclipped mirror HDR (<= 80.0)
// =====================================================================

__inline__ __device__ unsigned int pack_dir10_tlas(f3 v) {
    unsigned int ix = (unsigned int)min(max((int)((v.x * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    unsigned int iy = (unsigned int)min(max((int)((v.y * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    unsigned int iz = (unsigned int)min(max((int)((v.z * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    return 0x40000000U | ix | (iy << 10) | (iz << 20);
}

extern "C" __global__ void tlas_collect_v5_train_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,      // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_direct_w,  // M_rays * MAX_TRAIN_DEPTH * 6
    float* __restrict__ step_aux,       // M_rays * MAX_TRAIN_DEPTH * 4: [da_u32, sa_u32, wi_u32, 0]
    float* __restrict__ tail_geom,      // M_rays * 16
    float* __restrict__ tail_aux,       // M_rays * 2: [da_u32, sa_u32]
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        int cidx = r * MAX_TRAIN_DEPTH + k;
        step_geom[cidx * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[cidx * 6 + j] = 0.0f;
        for (int j = 0; j < 4; ++j) step_aux[cidx * 4 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;
    tail_aux[r * 2 + 0] = 0.0f;
    tail_aux[r * 2 + 1] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x5B91C22FULL, (unsigned long long)r + 41ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        if (rec_k > 0) {
            f3 dl_here = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl_here.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl_here.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl_here.z;
        }

        if (bounce >= start_off) {
            if (rec_k == MAX_TRAIN_DEPTH) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                tail_aux[r * 2 + 0] = __uint_as_float(pack_rgb8_tlas(mat.alb));
                tail_aux[r * 2 + 1] = __uint_as_float(pack_rgb8_tlas(mat.spec_alb));
                break;
            }
            f3 wi, bw; float bpdf, r_s;
            if (!sample_bsdf_full_split(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw, &r_s)) {
                break;
            }
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            float* gp = step_geom + cidx * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f + r_s;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;

            step_aux[cidx * 4 + 0] = __uint_as_float(pack_rgb8_tlas(mat.alb));
            step_aux[cidx * 4 + 1] = __uint_as_float(pack_rgb8_tlas(mat.spec_alb));
            step_aux[cidx * 4 + 2] = __uint_as_float(pack_dir10_tlas(wi));
            step_aux[cidx * 4 + 3] = 0.0f;

            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// Exact match to Karis (2013) UE4 EnvBRDFApprox + Turquin MS-GGX factor (exp_035b parity with kpcn_wmma.cu)
__device__ __forceinline__ void env_brdf_sk_tlas(
    f3 sa_xyz, float sf, float rough, float ndotv,
    float* sk0, float* sk1, float* sk2
) {
    float nv = fminf(fmaxf(ndotv, 1e-3f), 1.0f);
    float r = fminf(fmaxf(rough, 0.03f), 0.98f);
    float rx = -r + 1.0f;
    float ry = -0.0275f * r + 0.0425f;
    float rz = -0.572f * r + 1.04f;
    float rw =  0.022f * r - 0.04f;
    float a004 = fminf(rx * rx, exp2f(-9.28f * nv)) * rx + ry;
    float brdf_s = fmaxf(-1.04f * a004 + rz, 0.0f);
    float brdf_b = fmaxf( 1.04f * a004 + rw, 0.0f);
    float e_ss = fminf(fmaxf(1.0f - 0.36f * r * (1.0f - 0.45f * nv), 0.38f), 1.0f);
    float ms_k = (1.0f - e_ss) / e_ss;
    float m0 = fminf(1.0f + sa_xyz.x * ms_k, 1.85f);
    float m1 = fminf(1.0f + sa_xyz.y * ms_k, 1.85f);
    float m2 = fminf(1.0f + sa_xyz.z * ms_k, 1.85f);
    *sk0 = fmaxf(sf * (sa_xyz.x * brdf_s + brdf_b) * m0, 0.025f);
    *sk1 = fmaxf(sf * (sa_xyz.y * brdf_s + brdf_b) * m1, 0.025f);
    *sk2 = fmaxf(sf * (sa_xyz.z * brdf_s + brdf_b) * m2, 0.025f);
}

extern "C" __global__ void tlas_v5_gi_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v5_diff_pred_unc,
    const float4* __restrict__ v5_spec_pred_unc,
    const float4* __restrict__ v5_guide_pred,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float4* __restrict__ shared_ray_in,
    float4* __restrict__ cv_meta_w_p,
    float4* __restrict__ cv_lhat_pdf,
    int*    __restrict__ cv_pix_kind,
    int*    __restrict__ cv_count,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode,
    float cx, float cy, float cz,
    int W, int H, int max_cv_rays, int frame_idx, unsigned long long seed, int gi_mode,
    int use_envbrdf
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    spec_hit_t[pix] = -1.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);

    int x = pix % W, y = pix / W;
    float crevice = 0.0f;
    float t_xm = pt.w, t_xp = pt.w, t_ym = pt.w, t_yp = pt.w;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qp = qy * W + qx;
        float4 ptq = g_pos_t[qp];
        if (ptq.w < 0.0f) { crevice = 1.0f; continue; }
        if (k == 0) t_xm = ptq.w; else if (k == 1) t_xp = ptq.w;
        else if (k == 2) t_ym = ptq.w; else t_yp = ptq.w;
        float4 nrq = g_norm_r[qp];
        float nd = fmaxf(norm.x * nrq.x + norm.y * nrq.y + norm.z * nrq.z, 0.0f);
        crevice = fmaxf(crevice, fminf(fmaxf((1.0f - nd) - 0.50f, 0.0f) * 2.0f, 1.0f));
    }
    float denom_t = fmaxf(pt.w, 0.25f);
    float lap_z = (fabsf(t_xm + t_xp - 2.0f * pt.w) + fabsf(t_ym + t_yp - 2.0f * pt.w)) / denom_t;
    crevice = fmaxf(crevice, fminf(fmaxf(lap_z - 0.032f, 0.0f) * 14.0f, 1.0f));

    unsigned long long rng;
    pcg_init(seed ^ 0x5577CC11ULL, (unsigned long long)pix + 73ULL, &rng);

    // 1) Diffuse Indirect: Demodulated V5 MLP_diff + Exact Folded-vMF Path Guiding Mixture CV
    if (wd > 0.02f) {
        float4 pd_u = v5_diff_pred_unc[pix];
        diff_irrad_buf[pix] = make_float4((pd_u.x * t_cam) / dk0, (pd_u.y * t_cam) / dk1, (pd_u.z * t_cam) / dk2, 1.0f);
        float p_d_min = (wd < 0.20f) ? 0.20f : 0.28f;
        float p_d = (unc_mode == 3)
            ? fminf(fmaxf(tau_unc, p_d_min), 1.0f)
            : ((gi_mode == 19 && tau_unc > 0.0f)
                ? fminf(fmaxf(tau_unc, 0.20f), 1.0f)
                : fminf(fmaxf(p_d_min + 0.24f * pd_u.w + 0.16f * crevice, p_d_min), 0.68f));
        if (rng_f32(&rng) < p_d) {
            float4 gp = (v5_guide_pred != nullptr) ? v5_guide_pred[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float glen = sqrtf(gp.x * gp.x + gp.y * gp.y + gp.z * gp.z);
            float w_g = (unc_mode != 5 && unc_mode != 3 && gp.w > 0.12f && glen > 1e-4f) ? (0.45f * fminf(gp.w, 1.0f)) : 0.0f;
            f3 mu = norm3(add3(mul3(mk3(gp.x, gp.y, gp.z), 1.0f / fmaxf(glen, 1e-4f)), mul3(norm, 0.25f)));
            float kappa = 2.0f + 12.0f * fminf(gp.w, 1.0f);

            f3 wi_d;
            if (w_g > 0.0f && rng_f32(&rng) < w_g) {
                float u1 = fminf(fmaxf(rng_f32(&rng), 1e-6f), 1.0f - 1e-6f);
                float u2 = rng_f32(&rng);
                float cos_t = 1.0f + (1.0f / kappa) * logf(fmaxf(u1 + (1.0f - u1) * expf(-2.0f * kappa), 1e-7f));
                float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
                float sp, cp;
                sincosf(6.283185307f * u2, &sp, &cp);
                f3 tx, bx;
                onb_f(mu, &tx, &bx);
                f3 w_raw = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(mu, cos_t)));
                float nd_raw = dot3(norm, w_raw);
                wi_d = (nd_raw <= 0.0f) ? sub3(w_raw, mul3(norm, 2.0f * nd_raw)) : w_raw;
            } else {
                wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
            }

            float ndwi = dot3(norm, wi_d);
            if (ndwi > 1e-5f) {
                float p_cos = ndwi * 0.318309886f;
                float pdf_d = p_cos;
                if (w_g > 0.0f) {
                    f3 wi_flip = sub3(wi_d, mul3(norm, 2.0f * ndwi));
                    float vmf_norm = kappa / (6.283185307f * fmaxf(1.0f - expf(-2.0f * kappa), 1e-6f));
                    float p_v1 = vmf_norm * expf(kappa * (dot3(wi_d, mu) - 1.0f));
                    float p_v2 = vmf_norm * expf(kappa * (dot3(wi_flip, mu) - 1.0f));
                    pdf_d = (1.0f - w_g) * p_cos + w_g * (p_v1 + p_v2);
                }
                float wf_g = p_cos / fmaxf(pdf_d, 1e-5f);
                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_d.x, wi_d.y, wi_d.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(alb.x * wd * t_cam * wf_g, alb.y * wd * t_cam * wf_g, alb.z * wd * t_cam * wf_g, p_d);
                    cv_lhat_pdf[slot] = make_float4(pd_u.x * t_cam * wf_g, pd_u.y * t_cam * wf_g, pd_u.z * t_cam * wf_g, pdf_d);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0x80000000U | ((gi_mode == 17 || gi_mode == 19) ? 0x10000000U : 0U));
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[2], 1U);
            }
        } else if (adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[2], 1U);
        }
    }

    // 2) Specular Indirect: Pure mirrors exact GGX (0.25/0.055; or 0.20/0.14 in gi_mode==17) OR Demodulated V5 MLP_spec + CV
    if (sf > 0.04f) {
        bool is_mirror = (gi_mode == 17 || gi_mode == 19) ? (sf > 0.20f && rough < 0.14f) : (sf > 0.25f && rough < 0.055f);
        if (is_mirror) {
            spec_irrad_buf[pix].w = 1.0f;
            f3 wi_s, spec_w; float pdf_spec;
            if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, 1.0f);
                    cv_lhat_pdf[slot] = make_float4(0.0f, 0.0f, 0.0f, pdf_spec);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0xE0000000U | ((gi_mode == 17 || gi_mode == 19) ? 0x10000000U : 0U) | ((gi_mode == 19) ? 0x08000000U : 0U));
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
            }
        } else {
            float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
            if (use_envbrdf != 0) {
                env_brdf_sk_tlas(spec_alb, sf, rough, fmaxf(dot3(norm, wo), 1e-3f), &sk0, &sk1, &sk2);
            }
            float4 ps_u = v5_spec_pred_unc[pix];
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + (ps_u.x * t_cam) / sk0,
                sp_cur.y + (ps_u.y * t_cam) / sk1,
                sp_cur.z + (ps_u.z * t_cam) / sk2,
                1.0f
            );
            if (rough < 0.72f) {
                float p_s_min = (sf < 0.20f) ? 0.18f : 0.30f;
                float p_s = (unc_mode == 3)
                    ? fminf(fmaxf(tau_unc, p_s_min), 1.0f)
                    : ((gi_mode == 19 && tau_unc > 0.0f)
                        ? fminf(fmaxf(tau_unc, 0.20f), 1.0f)
                        : fminf(fmaxf(p_s_min + 0.26f * ps_u.w + 0.14f * crevice, p_s_min), 0.68f));
                if (rng_f32(&rng) < p_s) {
                    f3 wi_s, spec_w; float pdf_spec;
                    if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                        int slot = atomicAdd(cv_count, 1);
                        if (slot < max_cv_rays) {
                            f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                            shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                            shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                            cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, p_s);
                            cv_lhat_pdf[slot] = make_float4(ps_u.x * t_cam, ps_u.y * t_cam, ps_u.z * t_cam, pdf_spec);
                            cv_pix_kind[slot] = (int)((unsigned int)pix | 0xC0000000U | ((gi_mode == 17 || gi_mode == 19) ? 0x10000000U : 0U) | ((gi_mode == 19) ? 0x08000000U : 0U));
                        }
                        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
                    }
                } else if (adaptive_stats != nullptr) {
                    atomicAdd(&adaptive_stats[0], 1U);
                }
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[0], 1U);
            }
        }
    } else {
        spec_irrad_buf[pix].w = 1.0f;
    }
}

extern "C" __global__ void tlas_v5_gi_shade_hits_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const int*    __restrict__ cv_count,
    const float*  __restrict__ tlas_nodes,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_nodes,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru, // [5 * max_cv_rays]: thru.xyz + rows 3,4 da/sa_rgb8
    int max_cv_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*cv_count, max_cv_rays);
    if (idx >= n_act) return;

    q_cv_geom[15 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[3 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[4 * max_cv_rays + idx] = 0.0f;
    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x07FFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);
    bool is_mirror_direct = ((pk & 0x20000000U) != 0U);
    bool is_hi_cap = ((pk & 0x10000000U) != 0U);
    bool is_glossy_mb3 = ((pk & 0x08000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);

    float4 wp = cv_meta_w_p[idx];
    float4 lp = cv_lhat_pdf[idx];
    f3 w_cam = mk3(wp.x, wp.y, wp.z);
    float p_prob = fmaxf(wp.w, 0.10f);
    f3 lhat = mk3(lp.x, lp.y, lp.z);
    float pdf_dir = fmaxf(lp.w, 1e-6f);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    if (is_spec && h1.found) {
        spec_hit_t[pix] = h1.t;
    }

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    // Bounce-1 matches separate_sun == 1 in ReSTIR DI (p_sun_em=0 for emissives, p_sun_dir=1/sun_sa for sun)
    float p_sun_dir_b1 = (has_sun ? 1.0f : 0.0f) / sun_sa;
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x77443322ULL, (unsigned long long)pix + 131ULL, &rng);

    f3 l_known = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_sun_dir_b1 * p_sun_dir_b1, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        l_known = had3(w_cam, sky);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(w_cam, t_b1);

        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_em * p_em, 1e-12f);
            l_known = mul3(had3(w_tot, m1.emit), w_mis);
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            if (is_mirror_direct && m1.rough > 0.25f) {
                f3 nee2 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                nee1 = mul3(add3(nee1, nee2), 0.5f);
            }
            l_known = had3(w_tot, nee1);

            bool do_mb3_cont = is_glossy_mb3 && is_spec && (m1.spec_frac > 0.20f && m1.rough < 0.42f && fmaxf(w_tot.x, fmaxf(w_tot.y, w_tot.z)) > 0.05f);
            if (do_mb3_cont) {
                // Multi-bounce glossy/metallic continuation (b = 2, 3) -> exact neon/sky reflections before N-BSRF tail!
                f3 p_cur = h1.pos, n_cur = n1, wo_cur = wo1, w_cur = w_tot;
                PbrMat m_cur = m1;
                bool terminated = false;
                for (int b_ext = 2; b_ext <= 3; ++b_ext) {
                    f3 wi_e, sw_e; float pdf_e;
                    if (!sample_ggx_spec_only(m_cur.spec_alb, m_cur.rough, m_cur.spec_frac, n_cur, wo_cur, &rng, &wi_e, &pdf_e, &sw_e)) {
                        terminated = true;
                        break;
                    }
                    f3 ro_e = add3(p_cur, mul3(n_cur, 5e-4f));
                    TlasHit h_e = tlas_intersect_closest(ro_e, wi_e, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                    f3 w_next = had3(w_cur, sw_e);
                    if (!h_e.found) {
                        f3 sky_e = eval_env_sky_base(wi_e, env);
                        if (has_sun && dot3(wi_e, mk3(env[0], env[1], env[2])) >= env[3]) {
                            float w_mis_e = (pdf_e * pdf_e) / fmaxf(pdf_e * pdf_e + p_sun_dir * p_sun_dir, 1e-12f);
                            sky_e = add3(sky_e, mul3(mk3(env[4], env[5], env[6]), w_mis_e));
                        }
                        l_known = add3(l_known, had3(w_next, sky_e));
                        terminated = true;
                        break;
                    }
                    float t_be = (fog_t > 1e-6f) ? expf(-fog_t * h_e.t) : 1.0f;
                    w_next = mul3(w_next, t_be);
                    PbrMat m_e = load_raw_mat(mats, h_e.mat_id);
                    f3 n_e = h_e.shade_n;
                    resolve_textured_pbr(&m_e, &n_e, h_e.geom_n, h_e.tang_w, h_e.tang_sign, h_e.uv_u, h_e.uv_v, wi_e, atlas_ar, atlas_nm, num_textures);
                    if (lum3(m_e.emit) > 1e-5f) {
                        float cos_e = fmaxf(fabsf(dot3(h_e.geom_n, wi_e)), 1e-5f);
                        float p_em_e = (1.0f - p_sun) * (h_e.t * h_e.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h_e.area, 1e-6f) * cos_e, 1e-8f);
                        float w_mis_e = (pdf_e * pdf_e) / fmaxf(pdf_e * pdf_e + p_em_e * p_em_e, 1e-12f);
                        l_known = add3(l_known, mul3(had3(w_next, m_e.emit), w_mis_e));
                        terminated = true;
                        break;
                    }
                    f3 wo_e = mul3(wi_e, -1.0f);
                    f3 nee_e = sample_nee_tlas(
                        h_e.pos, n_e, wo_e, m_e.alb, m_e.spec_alb, m_e.rough, m_e.spec_frac, &rng,
                        tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                        emissives, emissive_alias, num_emit, use_alias, env
                    );
                    if (is_mirror_direct && m_e.rough > 0.25f) {
                        f3 nee_eb = sample_nee_tlas(
                            h_e.pos, n_e, wo_e, m_e.alb, m_e.spec_alb, m_e.rough, m_e.spec_frac, &rng,
                            tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                            emissives, emissive_alias, num_emit, use_alias, env
                        );
                        nee_e = mul3(add3(nee_e, nee_eb), 0.5f);
                    }
                    l_known = add3(l_known, had3(w_next, nee_e));
                    p_cur = h_e.pos; n_cur = n_e; wo_cur = wo_e; w_cur = w_next; m_cur = m_e;
                    if (!(b_ext < 3 && m_cur.spec_frac > 0.20f && m_cur.rough < 0.42f && fmaxf(w_cur.x, fmaxf(w_cur.y, w_cur.z)) > 0.05f)) {
                        break;
                    }
                }
                if (!terminated) {
                    float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
                    f3 eff_e = eff_albedo_pbr(m_cur.alb, m_cur.spec_alb, m_cur.spec_frac);
                    f3 q_th_e = mk3(
                        fminf(w_cur.x / (eff_p_q * k0), 16.0f),
                        fminf(w_cur.y / (eff_p_q * k1), 16.0f),
                        fminf(w_cur.z / (eff_p_q * k2), 16.0f)
                    );
                    write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, p_cur, wo_cur, n_cur, eff_e, m_cur.rough, m_cur.spec_frac, q_th_e);
                    q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m_cur.alb));
                    q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m_cur.spec_alb));
                }
            } else if (is_mirror_direct && m1.spec_frac > 0.25f && m1.rough < 0.055f) {
                // Mirror-into-Mirror exact 2nd bounce + bounce-3 N-BSRF 5.0 query!
                f3 wi2, sw2; float pdf2;
                if (sample_ggx_spec_only(m1.spec_alb, m1.rough, m1.spec_frac, n1, wo1, &rng, &wi2, &pdf2, &sw2)) {
                    f3 ro2 = add3(h1.pos, mul3(n1, 5e-4f));
                    TlasHit h2 = tlas_intersect_closest(ro2, wi2, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                    f3 w_tot2 = had3(w_tot, sw2);
                    if (!h2.found) {
                        f3 sky2 = eval_env_sky_base(wi2, env);
                        if (has_sun && dot3(wi2, mk3(env[0], env[1], env[2])) >= env[3]) {
                            float w_mis2 = (pdf2 * pdf2) / fmaxf(pdf2 * pdf2 + p_sun_dir * p_sun_dir, 1e-12f);
                            sky2 = add3(sky2, mul3(mk3(env[4], env[5], env[6]), w_mis2));
                        }
                        l_known = add3(l_known, had3(w_tot2, sky2));
                    } else {
                        float t_b2 = (fog_t > 1e-6f) ? expf(-fog_t * h2.t) : 1.0f;
                        w_tot2 = mul3(w_tot2, t_b2);
                        PbrMat m2 = load_raw_mat(mats, h2.mat_id);
                        f3 n2 = h2.shade_n;
                        resolve_textured_pbr(&m2, &n2, h2.geom_n, h2.tang_w, h2.tang_sign, h2.uv_u, h2.uv_v, wi2, atlas_ar, atlas_nm, num_textures);
                        if (lum3(m2.emit) > 1e-5f) {
                            float cos2 = fmaxf(fabsf(dot3(h2.geom_n, wi2)), 1e-5f);
                            float p_em2 = (1.0f - p_sun) * (h2.t * h2.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h2.area, 1e-6f) * cos2, 1e-8f);
                            float w_mis2 = (pdf2 * pdf2) / fmaxf(pdf2 * pdf2 + p_em2 * p_em2, 1e-12f);
                            l_known = add3(l_known, mul3(had3(w_tot2, m2.emit), w_mis2));
                        } else {
                            f3 wo2 = mul3(wi2, -1.0f);
                            f3 nee2 = sample_nee_tlas(
                                h2.pos, n2, wo2, m2.alb, m2.spec_alb, m2.rough, m2.spec_frac, &rng,
                                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                emissives, emissive_alias, num_emit, use_alias, env
                            );
                            if (m2.rough > 0.25f) {
                                f3 nee2b = sample_nee_tlas(
                                    h2.pos, n2, wo2, m2.alb, m2.spec_alb, m2.rough, m2.spec_frac, &rng,
                                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                    emissives, emissive_alias, num_emit, use_alias, env
                                );
                                nee2 = mul3(add3(nee2, nee2b), 0.5f);
                            }
                            l_known = add3(l_known, had3(w_tot2, nee2));
                            f3 eff2 = eff_albedo_pbr(m2.alb, m2.spec_alb, m2.spec_frac);
                            f3 q_th2 = mk3(fminf(w_tot2.x / k0, 16.0f), fminf(w_tot2.y / k1, 16.0f), fminf(w_tot2.z / k2, 16.0f));
                            write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h2.pos, wo2, n2, eff2, m2.rough, m2.spec_frac, q_th2);
                            q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m2.alb));
                            q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m2.spec_alb));
                        }
                    }
                }
            } else {
                float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
                f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
                f3 q_th = mk3(
                    fminf(w_tot.x / (eff_p_q * k0), 14.0f),
                    fminf(w_tot.y / (eff_p_q * k1), 14.0f),
                    fminf(w_tot.z / (eff_p_q * k2), 14.0f)
                );
                write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
                q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.alb));
                q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.spec_alb));
            }
        }
    }

    float eff_p = is_mirror_direct ? 1.0f : p_prob;
    float inv_pk0 = 1.0f / (eff_p * k0);
    float inv_pk1 = 1.0f / (eff_p * k1);
    float inv_pk2 = 1.0f / (eff_p * k2);
    float lk_l = 0.2126f * l_known.x + 0.7152f * l_known.y + 0.0722f * l_known.z;
    float l_cap = is_mirror_direct ? 80.0f : (is_hi_cap ? (is_spec ? 45.0f : 24.0f) : 20.0f);
    if (lk_l > l_cap) {
        float sc = l_cap / lk_l;
        l_known = mul3(l_known, sc);
    }
    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    if (is_mirror_direct) {
        dst_buf[pix] = make_float4(
            cur.x + l_known.x / k0,
            cur.y + l_known.y / k1,
            cur.z + l_known.z / k2,
            1.0f
        );
    } else {
        dst_buf[pix] = make_float4(
            cur.x + (l_known.x - lhat.x) * inv_pk0,
            cur.y + (l_known.y - lhat.y) * inv_pk1,
            cur.z + (l_known.z - lhat.z) * inv_pk2,
            1.0f
        );
    }
}


// ====================================================================================================
// Section 12: Faithful Müller et al. (2021) Area-Spread NRC Training & Wavefront Path Termination
// ====================================================================================================

// Training path collection using Müller et al. (2021) c=0.01 area-spread termination heuristic.
extern "C" __global__ void tlas_collect_muller_train_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,      // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_direct_w,  // M_rays * MAX_TRAIN_DEPTH * 6
    float* __restrict__ tail_geom,      // M_rays * 16
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[(r * MAX_TRAIN_DEPTH + k) * 6 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x4D554C4CULL, (unsigned long long)r + 29ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float a0 = 0.0f;
    float sqrt_a = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (bounce == 0) {
            float cos1 = fmaxf(fabsf(dot3(n, d)), 0.05f);
            a0 = (h.t * h.t) / (12.5663706f * cos1);
        } else if (bounce >= start_off && prev_pdf > 0.0f) {
            float cos_k = fmaxf(fabsf(dot3(n, d)), 0.05f);
            sqrt_a += sqrtf((h.t * h.t) / fmaxf(prev_pdf * cos_k, 1e-4f));
        }

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        if (rec_k > 0) {
            f3 dl = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl.z;
        }

        if (bounce >= start_off) {
            bool spread_done = (rec_k >= 1) && ((sqrt_a * sqrt_a) > 0.01f * a0);
            if (rec_k == MAX_TRAIN_DEPTH || spread_done) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                break;
            }
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            float* gp = step_geom + (r * MAX_TRAIN_DEPTH + rec_k) * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f;
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;
            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// Stage 4A (Müller NRC): Emit 1 full-res GI bounce ray per non-sky pixel for Vulkan HW RT or SW TLAS batch!
extern "C" __global__ void tlas_muller_gi_emit_b1_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ spec_hit_t_buf,
    float* __restrict__ ray_in_out,         // stride 8
    float* __restrict__ m_meta_w_p,         // stride 4: (w.x, w.y, w.z, pdf1)
    float* __restrict__ m_a0_out,           // stride 4: (a0, k0, k1, k2)
    int*   __restrict__ m_pix_kind,         // pix<<1 | is_spec
    int*   __restrict__ m_ray_count,
    unsigned int* __restrict__ adaptive_stats,
    float cx, float cy, float cz,
    int W, int H, int max_rays, int frame_idx, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    spec_hit_t_buf[pix] = 0.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float wd = 1.0f - sf;

    float dk0 = fmaxf(alb.x * wd, 0.05f), dk1 = fmaxf(alb.y * wd, 0.05f), dk2 = fmaxf(alb.z * wd, 0.05f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.05f), sk1 = fmaxf(spec_alb.y * sf, 0.05f), sk2 = fmaxf(spec_alb.z * sf, 0.05f);

    unsigned long long rng;
    pcg_init(seed ^ (unsigned long long)(frame_idx + 1) * 0x517cc1b727220a95ULL, (unsigned long long)pix + 313ULL, &rng);

    f3 wi, bw; float bpdf, r_s;
    if (!sample_bsdf_full_split(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw, &r_s)) return;
    bool is_spec = (r_s > 0.5f);
    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    f3 w_tot = mul3(bw, t_cam);

    float cos0 = fmaxf(fabsf(dot3(norm, wo)), 0.05f);
    float d0_sq = (pos.x - cx) * (pos.x - cx) + (pos.y - cy) * (pos.y - cy) + (pos.z - cz) * (pos.z - cz);
    float a0 = d0_sq / (12.5663706f * cos0);

    float k0 = is_spec ? sk0 : dk0;
    float k1 = is_spec ? sk1 : dk1;
    float k2 = is_spec ? sk2 : dk2;

    int slot = atomicAdd(m_ray_count, 1);
    if (slot >= max_rays) return;

    f3 ro = add3(pos, mul3(norm, 5e-4f));
    float* ri = ray_in_out + slot * 8;
    ri[0] = ro.x; ri[1] = ro.y; ri[2] = ro.z; ri[3] = 5e-4f;
    ri[4] = wi.x; ri[5] = wi.y; ri[6] = wi.z; ri[7] = 1e6f;

    m_meta_w_p[slot * 4 + 0] = w_tot.x;
    m_meta_w_p[slot * 4 + 1] = w_tot.y;
    m_meta_w_p[slot * 4 + 2] = w_tot.z;
    m_meta_w_p[slot * 4 + 3] = bpdf;

    m_a0_out[slot * 4 + 0] = a0;
    m_a0_out[slot * 4 + 1] = k0;
    m_a0_out[slot * 4 + 2] = k1;
    m_a0_out[slot * 4 + 3] = k2;
    m_pix_kind[slot] = (pix << 1) | (is_spec ? 1 : 0);

    if (adaptive_stats != nullptr) {
        atomicAdd(&adaptive_stats[is_spec ? 1 : 3], 1U);
    }
}

// Stage 4B (Müller NRC): Consume Bounce-1 hits, apply c=0.01 area-spread check; trace bounces 2..4 only when a <= 0.01 * a0!
extern "C" __global__ void tlas_muller_gi_finish_b1_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float* __restrict__ m_meta_w_p,
    const float* __restrict__ m_a0_in,
    const int*   __restrict__ m_pix_kind,
    const int*   __restrict__ m_ray_count,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ spec_hit_t_buf,
    float* __restrict__ q_geom_soa,         // stride max_q * 16
    float* __restrict__ q_thru_soa,         // stride max_q * 3
    int*   __restrict__ q_pix_kind,
    int*   __restrict__ q_count,
    int max_rays, int use_nrc, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int active = min(m_ray_count[0], max_rays);
    if (idx >= active) return;

    int pk = m_pix_kind[idx];
    int pix = pk >> 1;
    bool is_spec = ((pk & 1) != 0);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 cur_o = mk3(r0.x, r0.y, r0.z);
    f3 wi = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];

    float bpdf = m_meta_w_p[idx * 4 + 3];
    f3 thru = mk3(m_meta_w_p[idx * 4 + 0], m_meta_w_p[idx * 4 + 1], m_meta_w_p[idx * 4 + 2]);
    float a0 = m_a0_in[idx * 4 + 0];
    float k0 = m_a0_in[idx * 4 + 1];
    float k1 = m_a0_in[idx * 4 + 2];
    float k2 = m_a0_in[idx * 4 + 3];

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0xA9E3B119ULL, (unsigned long long)pix + 719ULL, &rng);

    f3 acc = mk3(0.0f, 0.0f, 0.0f);
    float sqrt_a = 0.0f;

    // Evaluate Bounce 1 from pre-traced HWRT/SW buffer, then loop up to Bounce 4 if spread a <= 0.01 * a0
    for (int b = 0; b < 4; ++b) {
        TlasHit h = (b == 0)
            ? reconstruct_hit_from_hwrt(cur_o, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade)
            : tlas_intersect_closest(cur_o, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);

        if (b == 0 && is_spec && h.found) {
            spec_hit_t_buf[pix] = h.t;
        }

        if (!h.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            acc = add3(acc, had3(thru, sky));
            break;
        }

        PbrMat m = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&m, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        thru = mul3(thru, t_b);

        if (lum3(m.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
            acc = add3(acc, mul3(had3(thru, m.emit), w_mis));
            break;
        }

        f3 wo_b = mul3(wi, -1.0f);
        f3 nee = sample_nee_tlas(
            h.pos, n, wo_b, m.alb, m.spec_alb, m.rough, m.spec_frac, &rng,
            tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
            emissives, emissive_alias, num_emit, use_alias, env
        );
        acc = add3(acc, had3(thru, nee));

        // Update cumulative Müller et al. (2021) area spread
        float cos_h = fmaxf(fabsf(dot3(n, wi)), 0.05f);
        sqrt_a += sqrtf((h.t * h.t) / fmaxf(bpdf * cos_h, 1e-4f));
        bool terminate_to_nrc = ((sqrt_a * sqrt_a) > 0.01f * a0) || (b == 3);

        if (terminate_to_nrc) {
            if (use_nrc != 0) {
                int qslot = atomicAdd(q_count, 1);
                if (qslot < max_rays) {
                    f3 eff = eff_albedo_pbr(m.alb, m.spec_alb, m.spec_frac);
                    f3 q_th = mk3(fminf(thru.x / k0, 14.0f), fminf(thru.y / k1, 14.0f), fminf(thru.z / k2, 14.0f));
                    write_soa_q(q_geom_soa, q_thru_soa, max_rays, qslot, h.pos, wo_b, n, eff, m.rough, m.spec_frac, q_th);
                    q_pix_kind[qslot] = pk;
                }
            }
            break;
        }

        // Continue tracing next bounce when area spread is still smaller than 0.01 * a0
        f3 wi_next, bw_next; float bpdf_next;
        if (!sample_bsdf_full(m.alb, m.spec_alb, m.rough, m.spec_frac, n, wo_b, &rng, &wi_next, &bpdf_next, &bw_next)) {
            break;
        }
        thru = had3(thru, bw_next);
        wi = wi_next;
        bpdf = bpdf_next;
        cur_o = add3(h.pos, mul3(n, 5e-4f));
    }

    float acc_l = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
    if (acc_l > 64.0f) {
        acc = mul3(acc, 64.0f / acc_l);
    }
    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    dst_buf[pix] = make_float4(cur.x + acc.x / k0, cur.y + acc.y / k1, cur.z + acc.z / k2, 1.0f);
}

// ====================================================================================================
// Section 13: Pure Neural Engine (exp_024) — Demodulated Multi-Bounce Collector & 1/16 Sparse Probes
// ====================================================================================================

// Multi-bounce path collector for NeuralField64+ (records separate diffuse/specular demodulated steps + tail spec_k)
extern "C" __global__ void tlas_nf_collect_train_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,     // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_info16,   // M_rays * MAX_TRAIN_DEPTH * 16: nee[3], wd_demod[3], ws_demod[3], term_rad[3], bw_tot[3], pad
    float* __restrict__ tail_geom,     // M_rays * 16 ([9..12]=dk)
    float* __restrict__ tail_spec_k,   // M_rays * 3  (sk)
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * 16 + 15] = 0.0f;
        for (int j = 0; j < 16; ++j) step_info16[(r * MAX_TRAIN_DEPTH + k) * 16 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;
    tail_spec_k[r * 3 + 0] = 0.0f; tail_spec_k[r * 3 + 1] = 0.0f; tail_spec_k[r * 3 + 2] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x4E463634ULL, (unsigned long long)r + 41ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float a0 = 0.0f;
    float sqrt_a = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_info16[pidx * 16 + 9]  += sky.x;
                step_info16[pidx * 16 + 10] += sky.y;
                step_info16[pidx * 16 + 11] += sky.z;
            }
            break;
        }

        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_info16[pidx * 16 + 3] *= seg_t; step_info16[pidx * 16 + 4] *= seg_t; step_info16[pidx * 16 + 5] *= seg_t;
            step_info16[pidx * 16 + 6] *= seg_t; step_info16[pidx * 16 + 7] *= seg_t; step_info16[pidx * 16 + 8] *= seg_t;
            step_info16[pidx * 16 + 12] *= seg_t; step_info16[pidx * 16 + 13] *= seg_t; step_info16[pidx * 16 + 14] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (bounce == 0) {
            float cos1 = fmaxf(fabsf(dot3(n, d)), 0.05f);
            a0 = (h.t * h.t) / (12.5663706f * cos1);
        } else if (bounce >= start_off && prev_pdf > 0.0f) {
            float cos_k = fmaxf(fabsf(dot3(n, d)), 0.05f);
            sqrt_a += sqrtf((h.t * h.t) / fmaxf(prev_pdf * cos_k, 1e-4f));
        }

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_info16[pidx * 16 + 9]  += mat.emit.x * w_mis;
                step_info16[pidx * 16 + 10] += mat.emit.y * w_mis;
                step_info16[pidx * 16 + 11] += mat.emit.z * w_mis;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        float wd = 1.0f - mat.spec_frac;
        f3 dk = mk3(fmaxf(mat.alb.x * wd, 0.03f), fmaxf(mat.alb.y * wd, 0.03f), fmaxf(mat.alb.z * wd, 0.03f));
        f3 sk = mk3(fmaxf(mat.spec_alb.x * mat.spec_frac, 0.03f), fmaxf(mat.spec_alb.y * mat.spec_frac, 0.03f), fmaxf(mat.spec_alb.z * mat.spec_frac, 0.03f));

        f3 nee = mk3(0.0f, 0.0f, 0.0f);
        if (bounce >= start_off) {
            nee = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
        }

        if (bounce >= start_off) {
            bool spread_done = (rec_k >= 1) && ((sqrt_a * sqrt_a) > 0.01f * a0);
            if (rec_k == MAX_TRAIN_DEPTH || spread_done) {
                if (rec_k > 0) {
                    int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                    step_info16[pidx * 16 + 9]  += nee.x;
                    step_info16[pidx * 16 + 10] += nee.y;
                    step_info16[pidx * 16 + 11] += nee.z;
                }
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = dk.x;    tg[10] = dk.y;   tg[11] = dk.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                tail_spec_k[r * 3 + 0] = sk.x;
                tail_spec_k[r * 3 + 1] = sk.y;
                tail_spec_k[r * 3 + 2] = sk.z;
                break;
            }
            f3 wi, bw_d, bw_s; float bpdf;
            if (!sample_bsdf_dual_weights(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw_d, &bw_s)) {
                break;
            }
            float* gp = step_geom + (r * MAX_TRAIN_DEPTH + rec_k) * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = dk.x;    gp[10] = dk.y;   gp[11] = dk.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo));
            gp[15] = 1.0f;

            float* si = step_info16 + (r * MAX_TRAIN_DEPTH + rec_k) * 16;
            si[0] = nee.x; si[1] = nee.y; si[2] = nee.z;
            si[3] = bw_d.x / dk.x; si[4] = bw_d.y / dk.y; si[5] = bw_d.z / dk.z;
            si[6] = bw_s.x / sk.x; si[7] = bw_s.y / sk.y; si[8] = bw_s.z / sk.z;
            si[12] = bw_d.x + bw_s.x; si[13] = bw_d.y + bw_s.y; si[14] = bw_d.z + bw_s.z;
            si[15] = 0.0f;
            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// Emit 1 sparse multi-bounce indirect probe ONLY on 1 pixel per 4x4 jittered tile (max 57,600 probes @ 720p!)
extern "C" __global__ void tlas_sparse_probe_emit_kernel(
    const float*  __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ probe_diff_buf,
    float4* __restrict__ probe_spec_buf,
    float*  __restrict__ probe_mask_buf,
    float*  __restrict__ ray_in_out,     // stride 8
    float*  __restrict__ m_meta_w_p,     // stride 4: (wd_demod.x, wd_demod.y, wd_demod.z, pdf1)
    float*  __restrict__ m_a0_out,       // stride 4: (ws_demod.x, ws_demod.y, ws_demod.z, unused)
    int*    __restrict__ m_pix_kind,     // pix
    int*    __restrict__ m_ray_count,
    unsigned int* __restrict__ adaptive_stats,
    float cx, float cy, float cz,
    int W, int H, int max_rays, int frame_idx, int jx, int jy, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    probe_diff_buf[pix] = make_float4(0, 0, 0, 0);
    probe_spec_buf[pix] = make_float4(0, 0, 0, 0);
    if (probe_mask_buf != nullptr) probe_mask_buf[pix] = 0.0f;

    int x = pix % W, y = pix / W;
    if ((x & 3) != jx || (y & 3) != jy) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float wd = da.w;

    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    unsigned long long rng;
    pcg_init(seed ^ (unsigned long long)(frame_idx + 1) * 0x517cc1b727220a95ULL, (unsigned long long)pix + 911ULL, &rng);

    f3 wi, bw_d, bw_s; float bpdf;
    if (!sample_bsdf_dual_weights(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw_d, &bw_s)) return;
    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;

    int slot = atomicAdd(m_ray_count, 1);
    if (slot >= max_rays) return;

    f3 ro = add3(pos, mul3(norm, 5e-4f));
    float* ri = ray_in_out + slot * 8;
    ri[0] = ro.x; ri[1] = ro.y; ri[2] = ro.z; ri[3] = 5e-4f;
    ri[4] = wi.x; ri[5] = wi.y; ri[6] = wi.z; ri[7] = 1e6f;

    m_meta_w_p[slot * 4 + 0] = (bw_d.x * t_cam) / dk0;
    m_meta_w_p[slot * 4 + 1] = (bw_d.y * t_cam) / dk1;
    m_meta_w_p[slot * 4 + 2] = (bw_d.z * t_cam) / dk2;
    m_meta_w_p[slot * 4 + 3] = bpdf;

    m_a0_out[slot * 4 + 0] = (bw_s.x * t_cam) / sk0;
    m_a0_out[slot * 4 + 1] = (bw_s.y * t_cam) / sk1;
    m_a0_out[slot * 4 + 2] = (bw_s.z * t_cam) / sk2;
    m_a0_out[slot * 4 + 3] = 1.0f;
    m_pix_kind[slot] = pix;

    if (adaptive_stats != nullptr) {
        atomicAdd(&adaptive_stats[3], 1U);
    }
}

// Consume 1/16 sparse Bounce-1 hits -> unbiased 4-bounce indirect GI probe separating BOTH diffuse & specular!
extern "C" __global__ void tlas_sparse_probe_finish_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float* __restrict__ m_meta_w_p,
    const float* __restrict__ m_a0_in,
    const int*   __restrict__ m_pix_kind,
    const int*   __restrict__ m_ray_count,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float4* __restrict__ probe_diff_buf,
    float4* __restrict__ probe_spec_buf,
    float*  __restrict__ probe_mask_buf,
    int max_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int active = min(m_ray_count[0], max_rays);
    if (idx >= active) return;

    int pix = m_pix_kind[idx];
    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 cur_o = mk3(r0.x, r0.y, r0.z);
    f3 wi = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];

    float bpdf = m_meta_w_p[idx * 4 + 3];
    f3 wd_demod = mk3(m_meta_w_p[idx * 4 + 0], m_meta_w_p[idx * 4 + 1], m_meta_w_p[idx * 4 + 2]);
    f3 ws_demod = mk3(m_a0_in[idx * 4 + 0], m_a0_in[idx * 4 + 1], m_a0_in[idx * 4 + 2]);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x5B2E9103ULL, (unsigned long long)pix + 1777ULL, &rng);

    f3 thru = mk3(1.0f, 1.0f, 1.0f);
    f3 acc = mk3(0.0f, 0.0f, 0.0f);
    for (int b = 0; b < 5; ++b) {
        TlasHit h = (b == 0)
            ? reconstruct_hit_from_hwrt(cur_o, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade)
            : tlas_intersect_closest(cur_o, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);

        if (!h.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            acc = add3(acc, had3(thru, sky));
            break;
        }

        PbrMat m = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&m, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        thru = mul3(thru, t_b);

        if (lum3(m.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
            acc = add3(acc, mul3(had3(thru, m.emit), w_mis));
            break;
        }

        f3 wo_b = mul3(wi, -1.0f);
        f3 nee = sample_nee_tlas(
            h.pos, n, wo_b, m.alb, m.spec_alb, m.rough, m.spec_frac, &rng,
            tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
            emissives, emissive_alias, num_emit, use_alias, env
        );
        acc = add3(acc, had3(thru, nee));

        if (b >= 1) {
            float q_rr = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.08f), 0.92f);
            if (rng_f32(&rng) > q_rr) break;
            thru = mul3(thru, 1.0f / q_rr);
        }

        f3 wi_next, bw_next; float bpdf_next;
        if (!sample_bsdf_full(m.alb, m.spec_alb, m.rough, m.spec_frac, n, wo_b, &rng, &wi_next, &bpdf_next, &bw_next)) {
            break;
        }
        thru = had3(thru, bw_next);
        wi = wi_next;
        bpdf = bpdf_next;
        cur_o = add3(h.pos, mul3(n, 5e-4f));
    }

    float acc_l = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
    if (acc_l > 64.0f) acc = mul3(acc, 64.0f / acc_l);

    f3 pd = had3(acc, wd_demod);
    f3 ps = had3(acc, ws_demod);
    probe_diff_buf[pix] = make_float4(fminf(pd.x, 64.0f), fminf(pd.y, 64.0f), fminf(pd.z, 64.0f), 1.0f);
    probe_spec_buf[pix] = make_float4(fminf(ps.x, 64.0f), fminf(ps.y, 64.0f), fminf(ps.z, 64.0f), 1.0f);
    if (probe_mask_buf != nullptr) probe_mask_buf[pix] = 1.0f;
}

// ====================================================================================================
// Section 14: exp_025 NeuralPT_WMMA Hybrid Adaptive Specular + 1/16 Multi-Bounce Probe Emitter
// ====================================================================================================

extern "C" __global__ void tlas_npt_emit_hybrid_kernel(
    const float*  __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ probe_diff_buf,
    float4* __restrict__ probe_spec_buf,
    float*  __restrict__ probe_mask_buf,
    float*  __restrict__ spec_hit_t,
    float*  __restrict__ ray_in_out,     // stride 8
    float*  __restrict__ m_meta_w_p,     // stride 4: (wd.x, wd.y, wd.z, pdf1)
    float*  __restrict__ m_a0_out,       // stride 4: (ws.x, ws.y, ws.z, write_spec_flag)
    int*    __restrict__ m_pix_kind,     // pix | (is_spec ? 0x40000000 : 0)
    int*    __restrict__ m_ray_count,
    unsigned int* __restrict__ adaptive_stats,
    float cx, float cy, float cz,
    int W, int H, int max_rays, int frame_idx, int jx, int jy, int probe_stride, int emit_spec, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    probe_diff_buf[pix] = make_float4(0, 0, 0, 0);
    probe_spec_buf[pix] = make_float4(0, 0, 0, 0);
    if (probe_mask_buf != nullptr) probe_mask_buf[pix] = 0.0f;
    if (spec_hit_t != nullptr) spec_hit_t[pix] = -1.0f;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    int x = pix % W, y = pix / W;
    bool is_probe = (probe_stride == 3)
        ? ((x % 3) == jx && (y % 3) == jy)
        : ((x & 3) == jx && (y & 3) == jy);

    float4 nr = g_norm_r[pix];
    float rough = nr.w;
    float4 sa = g_spec_alb[pix];
    float sf = sa.w;

    bool is_mirror = (sf > 0.25f && rough < 0.07f);
    bool is_glossy_cb = (sf > 0.05f && rough < 0.30f) && (((x ^ y) & 1) == (frame_idx & 1));
    bool want_spec = (emit_spec != 0) && (is_mirror || is_glossy_cb);
    if (!is_probe && !want_spec) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float wd = da.w;

    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    f3 ro = add3(pos, mul3(norm, 5e-4f));

    if (is_probe) {
        unsigned long long rng;
        pcg_init(seed ^ (unsigned long long)(frame_idx + 1) * 0x517cc1b727220a95ULL, (unsigned long long)pix + 911ULL, &rng);
        f3 wi, bw_d, bw_s; float bpdf;
        if (sample_bsdf_dual_weights(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw_d, &bw_s)) {
            int slot = atomicAdd(m_ray_count, 1);
            if (slot < max_rays) {
                float* ri = ray_in_out + slot * 8;
                ri[0] = ro.x; ri[1] = ro.y; ri[2] = ro.z; ri[3] = 5e-4f;
                ri[4] = wi.x; ri[5] = wi.y; ri[6] = wi.z; ri[7] = 1e6f;
                m_meta_w_p[slot * 4 + 0] = (bw_d.x * t_cam) / dk0;
                m_meta_w_p[slot * 4 + 1] = (bw_d.y * t_cam) / dk1;
                m_meta_w_p[slot * 4 + 2] = (bw_d.z * t_cam) / dk2;
                m_meta_w_p[slot * 4 + 3] = bpdf;
                m_a0_out[slot * 4 + 0] = (bw_s.x * t_cam) / sk0;
                m_a0_out[slot * 4 + 1] = (bw_s.y * t_cam) / sk1;
                m_a0_out[slot * 4 + 2] = (bw_s.z * t_cam) / sk2;
                m_a0_out[slot * 4 + 3] = want_spec ? 0.0f : 1.0f;
                m_pix_kind[slot] = pix;
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
            }
        }
    }

    if (want_spec) {
        unsigned long long rng_s;
        pcg_init(seed ^ (unsigned long long)(frame_idx + 17) * 0x9E3779B97F4A7C15ULL, (unsigned long long)pix + 31337ULL, &rng_s);
        f3 wi_s, bw_s; float pdf_s;
        if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng_s, &wi_s, &pdf_s, &bw_s)) {
            int slot = atomicAdd(m_ray_count, 1);
            if (slot < max_rays) {
                float* ri = ray_in_out + slot * 8;
                ri[0] = ro.x; ri[1] = ro.y; ri[2] = ro.z; ri[3] = 5e-4f;
                ri[4] = wi_s.x; ri[5] = wi_s.y; ri[6] = wi_s.z; ri[7] = 1e6f;
                m_meta_w_p[slot * 4 + 0] = 0.0f;
                m_meta_w_p[slot * 4 + 1] = 0.0f;
                m_meta_w_p[slot * 4 + 2] = 0.0f;
                m_meta_w_p[slot * 4 + 3] = pdf_s;
                m_a0_out[slot * 4 + 0] = (bw_s.x * t_cam) / sk0;
                m_a0_out[slot * 4 + 1] = (bw_s.y * t_cam) / sk1;
                m_a0_out[slot * 4 + 2] = (bw_s.z * t_cam) / sk2;
                m_a0_out[slot * 4 + 3] = is_mirror ? 1.0f : 0.0f;
                m_pix_kind[slot] = pix | 0x40000000;
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
            }
        }
    }
}

extern "C" __global__ void tlas_npt_finish_hybrid_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float* __restrict__ m_meta_w_p,
    const float* __restrict__ m_a0_in,
    const int*   __restrict__ m_pix_kind,
    const int*   __restrict__ m_ray_count,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float4* __restrict__ probe_diff_buf,
    float4* __restrict__ probe_spec_buf,
    float*  __restrict__ probe_mask_buf,
    float*  __restrict__ spec_hit_t,
    int max_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int active = min(m_ray_count[0], max_rays);
    if (idx >= active) return;

    int pk = m_pix_kind[idx];
    bool is_spec = (pk & 0x40000000) != 0;
    int pix = pk & 0x3FFFFFFF;

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 cur_o = mk3(r0.x, r0.y, r0.z);
    f3 wi = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];

    float bpdf = m_meta_w_p[idx * 4 + 3];
    f3 wd_demod = mk3(m_meta_w_p[idx * 4 + 0], m_meta_w_p[idx * 4 + 1], m_meta_w_p[idx * 4 + 2]);
    f3 ws_demod = mk3(m_a0_in[idx * 4 + 0], m_a0_in[idx * 4 + 1], m_a0_in[idx * 4 + 2]);
    float flag = m_a0_in[idx * 4 + 3];

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ (is_spec ? 0x2468ACE1ULL : 0x5B2E9103ULL), (unsigned long long)pix + 1777ULL, &rng);

    int max_b = is_spec ? ((flag > 0.5f) ? 3 : 2) : 5;
    f3 thru = mk3(1.0f, 1.0f, 1.0f);
    f3 acc = mk3(0.0f, 0.0f, 0.0f);
    for (int b = 0; b < max_b; ++b) {
        TlasHit h = (b == 0)
            ? reconstruct_hit_from_hwrt(cur_o, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade)
            : tlas_intersect_closest(cur_o, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);

        if (!h.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            acc = add3(acc, had3(thru, sky));
            break;
        }
        if (b == 0 && is_spec && spec_hit_t != nullptr) {
            spec_hit_t[pix] = h.t;
        }

        PbrMat m = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&m, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        thru = mul3(thru, t_b);

        if (lum3(m.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
            acc = add3(acc, mul3(had3(thru, m.emit), w_mis));
            break;
        }

        f3 wo_b = mul3(wi, -1.0f);
        f3 nee = sample_nee_tlas(
            h.pos, n, wo_b, m.alb, m.spec_alb, m.rough, m.spec_frac, &rng,
            tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
            emissives, emissive_alias, num_emit, use_alias, env
        );
        acc = add3(acc, had3(thru, nee));

        if (!is_spec && b >= 1) {
            float q_rr = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.08f), 0.92f);
            if (rng_f32(&rng) > q_rr) break;
            thru = mul3(thru, 1.0f / q_rr);
        }

        f3 wi_next, bw_next; float bpdf_next;
        if (!sample_bsdf_full(m.alb, m.spec_alb, m.rough, m.spec_frac, n, wo_b, &rng, &wi_next, &bpdf_next, &bw_next)) {
            break;
        }
        thru = had3(thru, bw_next);
        wi = wi_next;
        bpdf = bpdf_next;
        cur_o = add3(h.pos, mul3(n, 5e-4f));
    }

    float cap = (is_spec && flag > 0.5f) ? 80.0f : 64.0f;
    float acc_l = 0.2126f * acc.x + 0.7152f * acc.y + 0.0722f * acc.z;
    if (acc_l > cap) acc = mul3(acc, cap / acc_l);

    if (is_spec) {
        f3 ps = had3(acc, ws_demod);
        probe_spec_buf[pix] = make_float4(fminf(ps.x, cap), fminf(ps.y, cap), fminf(ps.z, cap), 1.0f);
    } else {
        f3 pd = had3(acc, wd_demod);
        probe_diff_buf[pix] = make_float4(fminf(pd.x, 64.0f), fminf(pd.y, 64.0f), fminf(pd.z, 64.0f), 1.0f);
        if (probe_mask_buf != nullptr) probe_mask_buf[pix] = 1.0f;
        if (flag > 0.5f) {
            f3 ps = had3(acc, ws_demod);
            probe_spec_buf[pix] = make_float4(fminf(ps.x, 64.0f), fminf(ps.y, 64.0f), fminf(ps.z, 64.0f), 0.25f);
        }
    }
}

// ====================================================================================================
// Section 15: exp_027 Zero-Data Independent Split-Sample Targets for Online Nonlinear Noise2Noise KPN
// ====================================================================================================
extern "C" __global__ void tlas_kpn_n2n_collect_targets_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    int*    __restrict__ out_split_pix,
    float4* __restrict__ out_split_diff,
    float4* __restrict__ out_split_spec,
    float cx, float cy, float cz,
    int W, int H, int n_split, unsigned long long seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_split) return;

    int total = W * H;
    unsigned long long rng;
    pcg_init(seed ^ 0xA3C59AC3ULL, (unsigned long long)tid * 977ULL + 17ULL, &rng);
    unsigned long long stride = (unsigned long long)max(total / max(n_split, 1), 1);
    int pix = (int)(((unsigned long long)tid * stride + (unsigned long long)(rng_f32(&rng) * (float)stride)) % (unsigned long long)total);

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        out_split_pix[tid] = -1;
        out_split_diff[tid] = make_float4(0, 0, 0, 0);
        out_split_spec[tid] = make_float4(0, 0, 0, 0);
        return;
    }

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
    float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    // 1) Independent Direct Specular NEE (matches spec_raw direct component!)
    f3 spec_acc = mk3(0.0f, 0.0f, 0.0f);
    if (sf > 0.04f && (num_emit > 0 || has_sun)) {
        int lt = (rng_f32(&rng) < p_sun) ? 2 : 1;
        int lid = 0; float lu, lv;
        if (lt == 1) {
            lid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
            sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &lu, &lv);
        } else {
            lu = rng_f32(&rng); lv = rng_f32(&rng);
        }
        f3 rd_c, rs_c, wi_l; float dist_l, apdf_l;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, lid, lu, lv, emissives, num_emit, env, &rd_c, &rs_c, &wi_l, &dist_l, &apdf_l);
        if (lum3(rs_c) > 1e-7f) {
            f3 orig_l = add3(pos, mul3(norm, 4e-4f));
            float tmax_l = (lt == 2) ? FLT_BIG : (dist_l - 6e-4f);
            if (!tlas_occluded(orig_l, wi_l, tmax_l, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) {
                float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf_l) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf_l);
                f3 fcd, fcs; float bpdf;
                eval_bsdf_split(alb, spec_alb, rough, sf, norm, wo, wi_l, &fcd, &fcs, &bpdf);
                float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
                float t_med = (fog_t > 1e-6f && dist_l < 1e5f) ? expf(-fog_t * dist_l) : 1.0f;
                float sc = (w_mis * t_med * t_cam) / fmaxf(p_mix, 1e-7f);
                spec_acc = add3(spec_acc, mk3((rs_c.x * sc) / sk0, (rs_c.y * sc) / sk1, (rs_c.z * sc) / sk2));
            }
        }
    }

    // 2) Independent 3-bounce Unbiased Indirect Diffuse Target (demodulated by dk!)
    f3 diff_acc = mk3(0.0f, 0.0f, 0.0f);
    if (wd > 0.02f) {
        f3 wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
        float ndwi = fmaxf(dot3(norm, wi_d), 0.0f);
        if (ndwi > 1e-5f) {
            float p_cos = ndwi * 0.318309886f;
            f3 cur_o = add3(pos, mul3(norm, 5e-4f));
            f3 wi = wi_d;
            f3 thru = mk3(t_cam, t_cam, t_cam);
            float bpdf = p_cos;
            for (int b = 0; b < 2; ++b) {
                TlasHit h = tlas_intersect_closest(cur_o, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                if (!h.found) {
                    f3 sky = eval_env_sky_base(wi, env);
                    if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                        float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                        sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                    }
                    diff_acc = add3(diff_acc, had3(thru, sky));
                    break;
                }
                PbrMat m = load_raw_mat(mats, h.mat_id);
                f3 n = h.shade_n;
                resolve_textured_pbr(&m, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, wi, atlas_ar, atlas_nm, num_textures);
                float tb = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
                thru = mul3(thru, tb);
                if (lum3(m.emit) > 1e-5f) {
                    float cos_l = fmaxf(fabsf(dot3(h.geom_n, wi)), 1e-5f);
                    float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                    float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
                    diff_acc = add3(diff_acc, mul3(had3(thru, m.emit), w_mis));
                    break;
                }
                f3 wo_b = mul3(wi, -1.0f);
                f3 nee = sample_nee_tlas(h.pos, n, wo_b, m.alb, m.spec_alb, m.rough, m.spec_frac, &rng,
                                         tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                         emissives, emissive_alias, num_emit, use_alias, env);
                diff_acc = add3(diff_acc, had3(thru, nee));
                if (b == 1) break;
                f3 wi_n, bw_n; float pdf_n;
                if (!sample_bsdf_full(m.alb, m.spec_alb, m.rough, m.spec_frac, n, wo_b, &rng, &wi_n, &pdf_n, &bw_n)) break;
                thru = had3(thru, bw_n);
                wi = wi_n; bpdf = pdf_n;
                cur_o = add3(h.pos, mul3(n, 5e-4f));
            }
            diff_acc = mk3(diff_acc.x * alb.x * wd / dk0, diff_acc.y * alb.y * wd / dk1, diff_acc.z * alb.z * wd / dk2);
        }
    }

    // 3) Independent 2-bounce Unbiased Indirect Specular Target (demodulated by sk!)
    if (sf > 0.04f) {
        f3 wi_s, sw; float pdf_s;
        if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_s, &sw)) {
            f3 cur_o = add3(pos, mul3(norm, 5e-4f));
            f3 wi = wi_s;
            f3 thru = mk3((sw.x * t_cam) / sk0, (sw.y * t_cam) / sk1, (sw.z * t_cam) / sk2);
            float bpdf = pdf_s;
            for (int b = 0; b < 2; ++b) {
                TlasHit h = tlas_intersect_closest(cur_o, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                if (!h.found) {
                    f3 sky = eval_env_sky_base(wi, env);
                    if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                        float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                        sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                    }
                    spec_acc = add3(spec_acc, had3(thru, sky));
                    break;
                }
                PbrMat m = load_raw_mat(mats, h.mat_id);
                f3 n = h.shade_n;
                resolve_textured_pbr(&m, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, wi, atlas_ar, atlas_nm, num_textures);
                float tb = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
                thru = mul3(thru, tb);
                if (lum3(m.emit) > 1e-5f) {
                    float cos_l = fmaxf(fabsf(dot3(h.geom_n, wi)), 1e-5f);
                    float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                    float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
                    spec_acc = add3(spec_acc, mul3(had3(thru, m.emit), w_mis));
                    break;
                }
                f3 wo_b = mul3(wi, -1.0f);
                f3 nee = sample_nee_tlas(h.pos, n, wo_b, m.alb, m.spec_alb, m.rough, m.spec_frac, &rng,
                                         tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                         emissives, emissive_alias, num_emit, use_alias, env);
                spec_acc = add3(spec_acc, had3(thru, nee));
                if (b == 1) break;
                f3 wi_n, bw_n; float pdf_n;
                if (!sample_bsdf_full(m.alb, m.spec_alb, m.rough, m.spec_frac, n, wo_b, &rng, &wi_n, &pdf_n, &bw_n)) break;
                thru = had3(thru, bw_n);
                wi = wi_n; bpdf = pdf_n;
                cur_o = add3(h.pos, mul3(n, 5e-4f));
            }
        }
    }

    out_split_pix[tid] = pix;
    out_split_diff[tid] = make_float4(fminf(fmaxf(diff_acc.x, 0.0f), 80.0f), fminf(fmaxf(diff_acc.y, 0.0f), 80.0f), fminf(fmaxf(diff_acc.z, 0.0f), 80.0f), 1.0f);
    out_split_spec[tid] = make_float4(fminf(fmaxf(spec_acc.x, 0.0f), 80.0f), fminf(fmaxf(spec_acc.y, 0.0f), 80.0f), fminf(fmaxf(spec_acc.z, 0.0f), 80.0f), 1.0f);
}

// =====================================================================
// Section 16: N-BSRF 6.0 (exp_028) — SH2 Directional CV + Live HWRT Harvesting
// =====================================================================

__inline__ __device__ void sh2_basis_tlas_v6(float x, float y, float z, float* b) {
    b[0] = 1.0f;
    b[1] = x;   b[2] = y;   b[3] = z;
    b[4] = x * y; b[5] = y * z; b[6] = x * z;
    b[7] = x * x - y * y;
    b[8] = 3.0f * z * z - 1.0f;
}

__inline__ __device__ float unpack_half_lo_tlas(unsigned int p) {
    half h;
    unsigned short s = (unsigned short)(p & 0xFFFFU);
    h = *reinterpret_cast<const half*>(&s);
    return __half2float(h);
}

__inline__ __device__ float unpack_half_hi_tlas(unsigned int p) {
    half h;
    unsigned short s = (unsigned short)((p >> 16) & 0xFFFFU);
    h = *reinterpret_cast<const half*>(&s);
    return __half2float(h);
}

extern "C" __global__ void tlas_v6_gi_emit_rays_kernel(
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v6_diff_pred_unc,
    const float4* __restrict__ v6_diff_base,
    const unsigned int* __restrict__ v6_sh_h2, // [W*H * 14] packed half2 (nullptr when sh_order==0)
    const float4* __restrict__ v6_spec_pred_unc,
    const float4* __restrict__ v6_guide_pred,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float4* __restrict__ shared_ray_in,
    float4* __restrict__ cv_meta_w_p,
    float4* __restrict__ cv_lhat_pdf,
    int*    __restrict__ cv_pix_kind,
    int*    __restrict__ cv_count,
    unsigned int* __restrict__ adaptive_stats,
    float tau_unc, int unc_mode, int sh_order,
    float cx, float cy, float cz,
    int W, int H, int max_cv_rays, int frame_idx, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    spec_hit_t[pix] = -1.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w, wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);

    int x = pix % W, y = pix / W;
    float crevice = 0.0f;
    float t_xm = pt.w, t_xp = pt.w, t_ym = pt.w, t_yp = pt.w;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qp = qy * W + qx;
        float4 ptq = g_pos_t[qp];
        if (ptq.w < 0.0f) { crevice = 1.0f; continue; }
        if (k == 0) t_xm = ptq.w; else if (k == 1) t_xp = ptq.w;
        else if (k == 2) t_ym = ptq.w; else t_yp = ptq.w;
        float4 nrq = g_norm_r[qp];
        float nd = fmaxf(norm.x * nrq.x + norm.y * nrq.y + norm.z * nrq.z, 0.0f);
        crevice = fmaxf(crevice, fminf(fmaxf((1.0f - nd) - 0.50f, 0.0f) * 2.0f, 1.0f));
    }
    float denom_t = fmaxf(pt.w, 0.25f);
    float lap_z = (fabsf(t_xm + t_xp - 2.0f * pt.w) + fabsf(t_ym + t_yp - 2.0f * pt.w)) / denom_t;
    crevice = fmaxf(crevice, fminf(fmaxf(lap_z - 0.032f, 0.0f) * 14.0f, 1.0f));

    unsigned long long rng;
    pcg_init(seed ^ 0x6A09E667ULL, (unsigned long long)pix + 89ULL, &rng);

    // 1) Diffuse Indirect: Exact Analytical SH-Integrated Baseline + Directional SH CV Residual
    if (wd > 0.02f) {
        float4 pd_u = v6_diff_pred_unc[pix];
        diff_irrad_buf[pix] = make_float4((pd_u.x * t_cam) / dk0, (pd_u.y * t_cam) / dk1, (pd_u.z * t_cam) / dk2, 1.0f);
        float p_d_min = (wd < 0.20f) ? 0.20f : 0.28f;
        float p_d = fminf(fmaxf(p_d_min + 0.24f * pd_u.w + 0.16f * crevice, p_d_min), 0.68f);
        if (rng_f32(&rng) < p_d) {
            float4 gp = (v6_guide_pred != nullptr) ? v6_guide_pred[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float glen = sqrtf(gp.x * gp.x + gp.y * gp.y + gp.z * gp.z);
            float w_g = (gp.w > 0.12f && glen > 1e-4f) ? (0.45f * fminf(gp.w, 1.0f)) : 0.0f;
            f3 mu = norm3(add3(mul3(mk3(gp.x, gp.y, gp.z), 1.0f / fmaxf(glen, 1e-4f)), mul3(norm, 0.25f)));
            float kappa = 2.0f + 12.0f * fminf(gp.w, 1.0f);

            f3 wi_d;
            if (w_g > 0.0f && rng_f32(&rng) < w_g) {
                float u1 = fminf(fmaxf(rng_f32(&rng), 1e-6f), 1.0f - 1e-6f);
                float u2 = rng_f32(&rng);
                float cos_t = 1.0f + (1.0f / kappa) * logf(fmaxf(u1 + (1.0f - u1) * expf(-2.0f * kappa), 1e-7f));
                float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
                float sp, cp;
                sincosf(6.283185307f * u2, &sp, &cp);
                f3 tx, bx;
                onb_f(mu, &tx, &bx);
                f3 w_raw = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(mu, cos_t)));
                float nd_raw = dot3(norm, w_raw);
                wi_d = (nd_raw <= 0.0f) ? sub3(w_raw, mul3(norm, 2.0f * nd_raw)) : w_raw;
            } else {
                wi_d = cosine_sample_hemisphere(norm, rng_f32(&rng), rng_f32(&rng));
            }

            float ndwi = dot3(norm, wi_d);
            if (ndwi > 1e-5f) {
                float p_cos = ndwi * 0.318309886f;
                float pdf_d = p_cos;
                if (w_g > 0.0f) {
                    f3 wi_flip = sub3(wi_d, mul3(norm, 2.0f * ndwi));
                    float vmf_norm = kappa / (6.283185307f * fmaxf(1.0f - expf(-2.0f * kappa), 1e-6f));
                    float p_v1 = vmf_norm * expf(kappa * (dot3(wi_d, mu) - 1.0f));
                    float p_v2 = vmf_norm * expf(kappa * (dot3(wi_flip, mu) - 1.0f));
                    pdf_d = (1.0f - w_g) * p_cos + w_g * (p_v1 + p_v2);
                }
                float wf_g = p_cos / fmaxf(pdf_d, 1e-5f);

                // Exact unbiased SH directional control variate matching diff_pred_unc integral bit-for-bit!
                f3 lhat_rgb = mk3(pd_u.x, pd_u.y, pd_u.z);
                if (sh_order > 0 && v6_sh_h2 != nullptr && v6_diff_base != nullptr) {
                    float4 base = v6_diff_base[pix];
                    float bk[9];
                    sh2_basis_tlas_v6(wi_d.x, wi_d.y, wi_d.z, bk);
                    int n_k = (sh_order >= 2) ? 9 : 4;
                    const unsigned int* src_sh = v6_sh_h2 + (size_t)pix * 14U;
                    float sh_vals[28];
                    int n_u32 = (sh_order >= 2) ? 14 : 6;
                    for (int j = 0; j < n_u32; ++j) {
                        unsigned int pk = src_sh[j];
                        sh_vals[j * 2 + 0] = unpack_half_lo_tlas(pk);
                        sh_vals[j * 2 + 1] = unpack_half_hi_tlas(pk);
                    }
                    float d0 = base.x, d1 = base.y, d2 = base.z;
                    for (int k = 0; k < n_k; ++k) {
                        d0 += sh_vals[k * 3 + 0] * bk[k];
                        d1 += sh_vals[k * 3 + 1] * bk[k];
                        d2 += sh_vals[k * 3 + 2] * bk[k];
                    }
                    lhat_rgb = mk3(d0 * alb.x * wd, d1 * alb.y * wd, d2 * alb.z * wd);
                }

                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_d.x, wi_d.y, wi_d.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(alb.x * wd * t_cam * wf_g, alb.y * wd * t_cam * wf_g, alb.z * wd * t_cam * wf_g, p_d);
                    cv_lhat_pdf[slot] = make_float4(lhat_rgb.x * t_cam * wf_g, lhat_rgb.y * t_cam * wf_g, lhat_rgb.z * t_cam * wf_g, pdf_d);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0x80000000U | 0x10000000U);
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[3], 1U);
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[2], 1U);
            }
        } else if (adaptive_stats != nullptr) {
            atomicAdd(&adaptive_stats[2], 1U);
        }
    }

    // 2) Specular Indirect: Exact wet-floor/mirror bounce (0.20 / 0.14) OR Demodulated MLP_spec + CV
    if (sf > 0.04f) {
        bool is_mirror = (sf > 0.20f && rough < 0.14f);
        if (is_mirror) {
            spec_irrad_buf[pix].w = 1.0f;
            f3 wi_s, spec_w; float pdf_spec;
            if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                int slot = atomicAdd(cv_count, 1);
                if (slot < max_cv_rays) {
                    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                    shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                    shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                    cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, 1.0f);
                    cv_lhat_pdf[slot] = make_float4(0.0f, 0.0f, 0.0f, pdf_spec);
                    cv_pix_kind[slot] = (int)((unsigned int)pix | 0xE0000000U | 0x10000000U);
                }
                if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
            }
        } else {
            float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
            float4 ps_u = v6_spec_pred_unc[pix];
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(
                sp_cur.x + (ps_u.x * t_cam) / sk0,
                sp_cur.y + (ps_u.y * t_cam) / sk1,
                sp_cur.z + (ps_u.z * t_cam) / sk2,
                1.0f
            );
            if (rough < 0.72f) {
                float p_s_min = (sf < 0.20f) ? 0.18f : 0.30f;
                float p_s = fminf(fmaxf(p_s_min + 0.26f * ps_u.w + 0.14f * crevice, p_s_min), 0.68f);
                if (rng_f32(&rng) < p_s) {
                    f3 wi_s, spec_w; float pdf_spec;
                    if (sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi_s, &pdf_spec, &spec_w)) {
                        int slot = atomicAdd(cv_count, 1);
                        if (slot < max_cv_rays) {
                            f3 ro1 = add3(pos, mul3(norm, 5e-4f));
                            shared_ray_in[slot * 2 + 0] = make_float4(ro1.x, ro1.y, ro1.z, 1e-4f);
                            shared_ray_in[slot * 2 + 1] = make_float4(wi_s.x, wi_s.y, wi_s.z, FLT_BIG);
                            cv_meta_w_p[slot] = make_float4(spec_w.x * t_cam, spec_w.y * t_cam, spec_w.z * t_cam, p_s);
                            cv_lhat_pdf[slot] = make_float4(ps_u.x * t_cam, ps_u.y * t_cam, ps_u.z * t_cam, pdf_spec);
                            cv_pix_kind[slot] = (int)((unsigned int)pix | 0xC0000000U | 0x10000000U);
                        }
                        if (adaptive_stats != nullptr) atomicAdd(&adaptive_stats[1], 1U);
                    }
                } else if (adaptive_stats != nullptr) {
                    atomicAdd(&adaptive_stats[0], 1U);
                }
            } else if (adaptive_stats != nullptr) {
                atomicAdd(&adaptive_stats[0], 1U);
            }
        }
    } else {
        spec_irrad_buf[pix].w = 1.0f;
    }
}

extern "C" __global__ void tlas_v6_gi_shade_hits_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const int*    __restrict__ cv_count,
    const float*  __restrict__ tlas_nodes,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_nodes,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float*  __restrict__ spec_hit_t,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru,
    // Live HWRT diffuse harvest buffers (nullptr when do_harvest == 0)
    float*  __restrict__ hv_prim_geom,
    float*  __restrict__ hv_hit_geom,
    float*  __restrict__ hv_hit_aux,
    float*  __restrict__ hv_l1_wf,
    float*  __restrict__ hv_prim_aux,
    int*    __restrict__ hv_count,
    int max_hv, int do_harvest,
    float cx, float cy, float cz,
    int max_cv_rays, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*cv_count, max_cv_rays);
    if (idx >= n_act) return;

    q_cv_geom[15 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[3 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[4 * max_cv_rays + idx] = 0.0f;
    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x07FFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);
    bool is_mirror_direct = ((pk & 0x20000000U) != 0U);
    bool is_hi_cap = ((pk & 0x10000000U) != 0U);
    bool is_glossy_mb3 = ((pk & 0x08000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);

    float4 wp = cv_meta_w_p[idx];
    float4 lp = cv_lhat_pdf[idx];
    f3 w_cam = mk3(wp.x, wp.y, wp.z);
    float p_prob = fmaxf(wp.w, 0.10f);
    f3 lhat = mk3(lp.x, lp.y, lp.z);
    float pdf_dir = fmaxf(lp.w, 1e-6f);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    if (is_spec && h1.found) {
        spec_hit_t[pix] = h1.t;
    }

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x77443322ULL, (unsigned long long)pix + 131ULL, &rng);

    f3 l_known = mk3(0.0f, 0.0f, 0.0f);
    f3 li_raw = mk3(0.0f, 0.0f, 0.0f);
    float hv_tb1 = 1.0f;
    bool hv_has_b2 = false;
    PbrMat hv_m1; f3 hv_n1 = mk3(0, 1, 0); f3 hv_wo1 = mk3(0, 1, 0);

    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        li_raw = sky;
        l_known = had3(w_cam, sky);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        hv_tb1 = t_b1;
        f3 w_tot = mul3(w_cam, t_b1);

        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_em * p_em, 1e-12f);
            li_raw = mul3(m1.emit, t_b1 * w_mis);
            l_known = mul3(had3(w_tot, m1.emit), w_mis);
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            if (is_mirror_direct && m1.rough > 0.25f) {
                f3 nee2 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                nee1 = mul3(add3(nee1, nee2), 0.5f);
            }
            li_raw = mul3(nee1, t_b1);
            l_known = had3(w_tot, nee1);
            hv_has_b2 = true;
            hv_m1 = m1;
            hv_n1 = n1;
            hv_wo1 = wo1;

            if (is_mirror_direct && m1.spec_frac > 0.25f && m1.rough < 0.055f) {
                f3 wi2, sw2; float pdf2;
                if (sample_ggx_spec_only(m1.spec_alb, m1.rough, m1.spec_frac, n1, wo1, &rng, &wi2, &pdf2, &sw2)) {
                    f3 ro2 = add3(h1.pos, mul3(n1, 5e-4f));
                    TlasHit h2 = tlas_intersect_closest(ro2, wi2, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
                    f3 w_tot2 = had3(w_tot, sw2);
                    if (!h2.found) {
                        f3 sky2 = eval_env_sky_base(wi2, env);
                        if (has_sun && dot3(wi2, mk3(env[0], env[1], env[2])) >= env[3]) {
                            float w_mis2 = (pdf2 * pdf2) / fmaxf(pdf2 * pdf2 + p_sun_dir * p_sun_dir, 1e-12f);
                            sky2 = add3(sky2, mul3(mk3(env[4], env[5], env[6]), w_mis2));
                        }
                        l_known = add3(l_known, had3(w_tot2, sky2));
                    } else {
                        float t_b2 = (fog_t > 1e-6f) ? expf(-fog_t * h2.t) : 1.0f;
                        w_tot2 = mul3(w_tot2, t_b2);
                        PbrMat m2 = load_raw_mat(mats, h2.mat_id);
                        f3 n2 = h2.shade_n;
                        resolve_textured_pbr(&m2, &n2, h2.geom_n, h2.tang_w, h2.tang_sign, h2.uv_u, h2.uv_v, wi2, atlas_ar, atlas_nm, num_textures);
                        if (lum3(m2.emit) > 1e-5f) {
                            float cos2 = fmaxf(fabsf(dot3(h2.geom_n, wi2)), 1e-5f);
                            float p_em2 = (1.0f - p_sun) * (h2.t * h2.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h2.area, 1e-6f) * cos2, 1e-8f);
                            float w_mis2 = (pdf2 * pdf2) / fmaxf(pdf2 * pdf2 + p_em2 * p_em2, 1e-12f);
                            l_known = add3(l_known, mul3(had3(w_tot2, m2.emit), w_mis2));
                        } else {
                            f3 wo2 = mul3(wi2, -1.0f);
                            f3 nee2 = sample_nee_tlas(
                                h2.pos, n2, wo2, m2.alb, m2.spec_alb, m2.rough, m2.spec_frac, &rng,
                                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                emissives, emissive_alias, num_emit, use_alias, env
                            );
                            if (m2.rough > 0.25f) {
                                f3 nee2b = sample_nee_tlas(
                                    h2.pos, n2, wo2, m2.alb, m2.spec_alb, m2.rough, m2.spec_frac, &rng,
                                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                                    emissives, emissive_alias, num_emit, use_alias, env
                                );
                                nee2 = mul3(add3(nee2, nee2b), 0.5f);
                            }
                            l_known = add3(l_known, had3(w_tot2, nee2));
                            f3 eff2 = eff_albedo_pbr(m2.alb, m2.spec_alb, m2.spec_frac);
                            f3 q_th2 = mk3(fminf(w_tot2.x / k0, 16.0f), fminf(w_tot2.y / k1, 16.0f), fminf(w_tot2.z / k2, 16.0f));
                            write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h2.pos, wo2, n2, eff2, m2.rough, m2.spec_frac, q_th2);
                            q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m2.alb));
                            q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m2.spec_alb));
                        }
                    }
                }
            } else {
                float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
                f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
                f3 q_th = mk3(
                    fminf(w_tot.x / (eff_p_q * k0), 14.0f),
                    fminf(w_tot.y / (eff_p_q * k1), 14.0f),
                    fminf(w_tot.z / (eff_p_q * k2), 14.0f)
                );
                write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
                q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.alb));
                q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.spec_alb));
            }
        }
    }

    // Harvest a uniform random subset (~1/96) of live HWRT diffuse bounce-1 hits for zero-extra-ray training + SH2!
    if (do_harvest && !is_spec && !is_mirror_direct && wd > 0.04f && hv_count != nullptr) {
        unsigned long long h_rng = (seed ^ 0x3C6EF372ULL) + (unsigned long long)idx * 0x9E3779B97F4A7C15ULL;
        h_rng = (h_rng ^ (h_rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
        if ((h_rng & 127ULL) == 0ULL) {
            int hs = atomicAdd(hv_count, 1);
            if (hs < max_hv) {
                float4 pt_p = g_pos_t[pix];
                float4 nr_p = g_norm_r[pix];
                f3 pos_p = mk3(pt_p.x, pt_p.y, pt_p.z);
                f3 norm_p = mk3(nr_p.x, nr_p.y, nr_p.z);
                f3 wo_p = norm3(sub3(mk3(cx, cy, cz), pos_p));
                f3 eff_p = eff_albedo_pbr(mk3(da.x, da.y, da.z), mk3(sa.x, sa.y, sa.z), sf);
                float* pg = hv_prim_geom + hs * 16;
                pg[0] = pos_p.x; pg[1] = pos_p.y; pg[2] = pos_p.z;
                pg[3] = wo_p.x;  pg[4] = wo_p.y;  pg[5] = wo_p.z;
                pg[6] = norm_p.x; pg[7] = norm_p.y; pg[8] = norm_p.z;
                pg[9] = eff_p.x; pg[10] = eff_p.y; pg[11] = eff_p.z;
                pg[12] = nr_p.w; pg[13] = sf; pg[14] = fabsf(dot3(norm_p, wo_p)); pg[15] = 1.0f;

                float* hg = hv_hit_geom + hs * 16;
                if (hv_has_b2) {
                    hg[0] = h1.pos.x; hg[1] = h1.pos.y; hg[2] = h1.pos.z;
                    hg[3] = hv_wo1.x; hg[4] = hv_wo1.y; hg[5] = hv_wo1.z;
                    hg[6] = hv_n1.x;  hg[7] = hv_n1.y;  hg[8] = hv_n1.z;
                    hg[9] = hv_tb1;   hg[10] = hv_tb1;  hg[11] = hv_tb1;
                    hg[12] = hv_m1.rough; hg[13] = hv_m1.spec_frac; hg[14] = fabsf(dot3(hv_n1, hv_wo1)); hg[15] = 1.0f;
                    hv_hit_aux[hs * 2 + 0] = __uint_as_float(pack_rgb8_tlas(hv_m1.alb));
                    hv_hit_aux[hs * 2 + 1] = __uint_as_float(pack_rgb8_tlas(hv_m1.spec_alb));
                } else {
                    hg[15] = 0.0f;
                    hv_hit_aux[hs * 2 + 0] = 0.0f;
                    hv_hit_aux[hs * 2 + 1] = 0.0f;
                }

                float p_cos = fmaxf(dot3(norm_p, wi), 0.0f) * 0.318309886f;
                float wf_g = p_cos / pdf_dir;
                hv_l1_wf[hs * 4 + 0] = fminf(fmaxf(li_raw.x, 0.0f), 80.0f);
                hv_l1_wf[hs * 4 + 1] = fminf(fmaxf(li_raw.y, 0.0f), 80.0f);
                hv_l1_wf[hs * 4 + 2] = fminf(fmaxf(li_raw.z, 0.0f), 80.0f);
                hv_l1_wf[hs * 4 + 3] = wf_g;

                hv_prim_aux[hs * 4 + 0] = __uint_as_float(pack_rgb8_tlas(mk3(da.x, da.y, da.z)));
                hv_prim_aux[hs * 4 + 1] = __uint_as_float(pack_rgb8_tlas(mk3(sa.x, sa.y, sa.z)));
                hv_prim_aux[hs * 4 + 2] = __uint_as_float(pack_dir10_tlas(wi));
                hv_prim_aux[hs * 4 + 3] = wf_g;
            }
        }
    }

    float eff_p = is_mirror_direct ? 1.0f : p_prob;
    float inv_pk0 = 1.0f / (eff_p * k0);
    float inv_pk1 = 1.0f / (eff_p * k1);
    float inv_pk2 = 1.0f / (eff_p * k2);
    float lk_l = 0.2126f * l_known.x + 0.7152f * l_known.y + 0.0722f * l_known.z;
    // Cap by max(luma, max_channel) so pure blue/magenta neon strips (luma_w=0.0722) cannot spike to 3,791 HDR!
    float lk_peak = fmaxf(lk_l, fmaxf(l_known.x, fmaxf(l_known.y, l_known.z)));
    float l_cap = is_mirror_direct ? 80.0f : (is_hi_cap ? (is_spec ? 45.0f : 24.0f) : 20.0f);
    if (lk_peak > l_cap) {
        float sc = l_cap / lk_peak;
        l_known = mul3(l_known, sc);
    }
    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    if (is_mirror_direct) {
        dst_buf[pix] = make_float4(
            cur.x + l_known.x / k0,
            cur.y + l_known.y / k1,
            cur.z + l_known.z / k2,
            1.0f
        );
    } else {
        dst_buf[pix] = make_float4(
            cur.x + (l_known.x - lhat.x) * inv_pk0,
            cur.y + (l_known.y - lhat.y) * inv_pk1,
            cur.z + (l_known.z - lhat.z) * inv_pk2,
            1.0f
        );
    }
}

// =================================================================================================
// Diagnostic Read-Only Kernel (exp_033a): Exact Split-Component 512-spp MC Oracle Decomposition
// Zero modification to any production rendering kernel.
// =================================================================================================

__device__ void sample_nee_tlas_split(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float sf,
    unsigned long long* rng,
    const float* tlas_nodes, const float* tlas_instances,
    const float* blas_nodes, const float* blas_tri_isect,
    const float* emissives, const float2* emissive_alias, int num_emit, int use_alias,
    const float* env,
    f3* out_diff, f3* out_spec
) {
    *out_diff = mk3(0.0f, 0.0f, 0.0f);
    *out_spec = mk3(0.0f, 0.0f, 0.0f);
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) return;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    int lt = (rng_f32(rng) < p_sun) ? 2 : 1;
    int tid = 0;
    float lu, lv;
    if (lt == 1) {
        tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(rng));
        sample_tri_bary(rng_f32(rng), rng_f32(rng), &lu, &lv);
    } else {
        lu = rng_f32(rng); lv = rng_f32(rng);
    }
    f3 rd_c, rs_c, wi; float dist, apdf;
    eval_light_candidate_split(x, n, wo, alb, spec_alb, rough, sf, lt, tid, lu, lv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
    f3 rad = add3(rd_c, rs_c);
    if (lum3(rad) <= 1e-8f) return;
    f3 orig = add3(x, mul3(n, 4e-4f));
    float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
    if (tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) return;
    float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, sf, n, wo, wi, &fcd, &fcs, &bpdf);
    float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
    float fog_t = env[7];
    float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
    float scale = (w_mis * t_med) / fmaxf(p_mix, 1e-7f);
    *out_diff = mul3(rd_c, scale);
    *out_spec = mul3(rs_c, scale);
}

extern "C" __global__ void tlas_pure_mc_decomp_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ out_dir_diff,
    float* __restrict__ out_dir_spec,
    float* __restrict__ out_ind_diff,
    float* __restrict__ out_ind_spec,
    float* __restrict__ out_emit_vol,
    float* __restrict__ out_prim_alb,
    float* __restrict__ out_prim_norm,
    int W, int H, int spp, int max_bounces, int accum_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 997ULL, &rng);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    f3 sum_dd = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_ds = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_id = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_is = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_ev = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_pa = mk3(0.0f, 0.0f, 0.0f);
    f3 sum_pn = mk3(0.0f, 0.0f, 0.0f);

    for (int s = 0; s < spp; ++s) {
        float jx = rng_f32(&rng) - 0.5f;
        float jy = rng_f32(&rng) - 0.5f;
        float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
        float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
        f3 ro = mk3(cx, cy, cz);
        f3 rd = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));
        f3 thru = mk3(1.0f, 1.0f, 1.0f);
        float prev_bpdf = 1e6f;
        float spec_share0 = 0.0f;

        for (int b = 0; b <= max_bounces; ++b) {
            TlasHit h = tlas_intersect_closest(ro, rd, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
            if (!h.found) {
                f3 sky = eval_env_sky_base(rd, env);
                if (has_sun && dot3(rd, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (b == 0) ? 1.0f
                        : (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                f3 c = had3(thru, sky);
                if (b == 0) {
                    sum_ev = add3(sum_ev, c);
                } else {
                    sum_id = add3(sum_id, mul3(c, 1.0f - spec_share0));
                    sum_is = add3(sum_is, mul3(c, spec_share0));
                }
                break;
            }
            if (b == 0) {
                f3 godray = eval_volumetric_sun_shafts(
                    ro, rd, h.t, env, &rng, 4,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect
                );
                sum_ev = add3(sum_ev, godray);
            }
            float t_med = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
            thru = mul3(thru, t_med);

            PbrMat mat = load_raw_mat(mats, h.mat_id);
            f3 n = h.shade_n;
            resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, rd, atlas_ar, atlas_nm, num_textures);
            f3 wo = mul3(rd, -1.0f);

            if (b == 0) {
                sum_pa = add3(sum_pa, eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac));
                sum_pn = add3(sum_pn, n);
            }

            if (lum3(mat.emit) > 1e-5f) {
                if (b == 0) {
                    sum_ev = add3(sum_ev, had3(thru, mat.emit));
                } else {
                    float cos_l = fabsf(dot3(h.geom_n, rd));
                    float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * fmaxf(cos_l, 1e-5f), 1e-8f);
                    float w_mis = (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_em * p_em, 1e-12f);
                    f3 c = mul3(had3(thru, mat.emit), w_mis);
                    sum_id = add3(sum_id, mul3(c, 1.0f - spec_share0));
                    sum_is = add3(sum_is, mul3(c, spec_share0));
                }
                break;
            }

            if (b == 0) {
                f3 nd_c, ns_c;
                sample_nee_tlas_split(
                    h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env,
                    &nd_c, &ns_c
                );
                sum_dd = add3(sum_dd, had3(thru, nd_c));
                sum_ds = add3(sum_ds, had3(thru, ns_c));
            } else {
                f3 nee = sample_nee_tlas(
                    h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                f3 c = had3(thru, nee);
                sum_id = add3(sum_id, mul3(c, 1.0f - spec_share0));
                sum_is = add3(sum_is, mul3(c, spec_share0));
            }

            if (b == max_bounces) break;
            f3 wi, bw; float bpdf;
            if (b == 0) {
                if (!sample_bsdf_full_split(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw, &spec_share0)) break;
            } else {
                if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) break;
            }
            thru = had3(thru, bw);

            if (b >= 2) {
                float p_rr = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.05f), 0.95f);
                if (rng_f32(&rng) > p_rr) break;
                thru = mul3(thru, 1.0f / p_rr);
            }
            ro = add3(h.pos, mul3(n, 5e-4f));
            rd = wi;
            prev_bpdf = bpdf;
        }
    }

    int o = pix * 3;
    float s = accum_mode ? 1.0f : (1.0f / (float)max(spp, 1));
    if (accum_mode) {
        out_dir_diff[o+0] += sum_dd.x; out_dir_diff[o+1] += sum_dd.y; out_dir_diff[o+2] += sum_dd.z;
        out_dir_spec[o+0] += sum_ds.x; out_dir_spec[o+1] += sum_ds.y; out_dir_spec[o+2] += sum_ds.z;
        out_ind_diff[o+0] += sum_id.x; out_ind_diff[o+1] += sum_id.y; out_ind_diff[o+2] += sum_id.z;
        out_ind_spec[o+0] += sum_is.x; out_ind_spec[o+1] += sum_is.y; out_ind_spec[o+2] += sum_is.z;
        out_emit_vol[o+0] += sum_ev.x; out_emit_vol[o+1] += sum_ev.y; out_emit_vol[o+2] += sum_ev.z;
        out_prim_alb[o+0] += sum_pa.x; out_prim_alb[o+1] += sum_pa.y; out_prim_alb[o+2] += sum_pa.z;
        out_prim_norm[o+0] += sum_pn.x; out_prim_norm[o+1] += sum_pn.y; out_prim_norm[o+2] += sum_pn.z;
    } else {
        out_dir_diff[o+0] = sum_dd.x * s; out_dir_diff[o+1] = sum_dd.y * s; out_dir_diff[o+2] = sum_dd.z * s;
        out_dir_spec[o+0] = sum_ds.x * s; out_dir_spec[o+1] = sum_ds.y * s; out_dir_spec[o+2] = sum_ds.z * s;
        out_ind_diff[o+0] = sum_id.x * s; out_ind_diff[o+1] = sum_id.y * s; out_ind_diff[o+2] = sum_id.z * s;
        out_ind_spec[o+0] = sum_is.x * s; out_ind_spec[o+1] = sum_is.y * s; out_ind_spec[o+2] = sum_is.z * s;
        out_emit_vol[o+0] = sum_ev.x * s; out_emit_vol[o+1] = sum_ev.y * s; out_emit_vol[o+2] = sum_ev.z * s;
        out_prim_alb[o+0] = sum_pa.x * s; out_prim_alb[o+1] = sum_pa.y * s; out_prim_alb[o+2] = sum_pa.z * s;
        out_prim_norm[o+0] = sum_pn.x * s; out_prim_norm[o+1] = sum_pn.y * s; out_prim_norm[o+2] = sum_pn.z * s;
    }
}

// ====================================================================================================
// Section 13: exp_036 Pure-HWRT Wavefront MB3 (Bounce-2/3 + Batched NEE Occlusion, zero SW-BVH!)
// ====================================================================================================

__device__ __forceinline__ bool prep_nee_ray_tlas(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float sf,
    unsigned long long* rng,
    const float* emissives, const float2* emissive_alias, int num_emit, int use_alias,
    const float* env,
    f3* out_orig, f3* out_wi, float* out_tmax, f3* out_unocc
) {
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) return false;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    int lt = (rng_f32(rng) < p_sun) ? 2 : 1;
    int tid = 0;
    float lu, lv;
    if (lt == 1) {
        tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(rng));
        sample_tri_bary(rng_f32(rng), rng_f32(rng), &lu, &lv);
    } else {
        lu = rng_f32(rng); lv = rng_f32(rng);
    }
    f3 rd_c, rs_c, wi; float dist, apdf;
    eval_light_candidate_split(x, n, wo, alb, spec_alb, rough, sf, lt, tid, lu, lv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
    f3 rad = add3(rd_c, rs_c);
    if (lum3(rad) <= 1e-8f) return false;
    float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, sf, n, wo, wi, &fcd, &fcs, &bpdf);
    float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
    float fog_t = env[7];
    float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
    *out_orig = add3(x, mul3(n, 4e-4f));
    *out_wi = wi;
    *out_tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
    *out_unocc = mul3(rad, (w_mis * t_med) / fmaxf(p_mix, 1e-7f));
    return true;
}

extern "C" __global__ void tlas_copy_ray_pair_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    int n_rays
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rays) return;
    dst[i * 2 + 0] = src[i * 2 + 0];
    dst[i * 2 + 1] = src[i * 2 + 1];
}

extern "C" __global__ void tlas_v5_mb3_shade_b1_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const int*    __restrict__ cv_count,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float*  __restrict__ spec_hit_t,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru,
    float4* __restrict__ mb3_l_known,
    float4* __restrict__ mb3_b_ray_out,
    float4* __restrict__ mb3_b_w_pdf_out,
    unsigned int* __restrict__ mb3_b_cv_flags_out,
    float4* __restrict__ mb3_sh_ray_out,
    float4* __restrict__ mb3_sh_rgb_cv_out,
    int*    __restrict__ mb3_counts,
    int max_cv_rays, int max_b_rays, int max_sh_rays, unsigned long long seed,
    const float4* __restrict__ g_pos_t, const float4* __restrict__ g_norm_r,
    float cx, float cy, float cz, int use_envbrdf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*cv_count, max_cv_rays);
    if (idx >= n_act) return;

    q_cv_geom[15 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[3 * max_cv_rays + idx] = 0.0f;
    q_cv_thru[4 * max_cv_rays + idx] = 0.0f;
    mb3_l_known[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x07FFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);
    bool is_mirror_direct = ((pk & 0x20000000U) != 0U);
    bool is_glossy_mb3 = ((pk & 0x08000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);
    if (is_spec && use_envbrdf != 0 && g_pos_t != nullptr && g_norm_r != nullptr) {
        float4 pt_p = g_pos_t[pix], nr_p = g_norm_r[pix];
        f3 wo_p = norm3(sub3(mk3(cx, cy, cz), mk3(pt_p.x, pt_p.y, pt_p.z)));
        env_brdf_sk_tlas(mk3(sa.x, sa.y, sa.z), sf, nr_p.w, fmaxf(dot3(mk3(nr_p.x, nr_p.y, nr_p.z), wo_p), 1e-3f), &k0, &k1, &k2);
    }

    float4 wp = cv_meta_w_p[idx];
    float4 lp = cv_lhat_pdf[idx];
    f3 w_cam = mk3(wp.x, wp.y, wp.z);
    float p_prob = fmaxf(wp.w, 0.10f);
    float pdf_dir = fmaxf(lp.w, 1e-6f);

    float4 r0 = shared_ray_in[idx * 2 + 0];
    float4 r1 = shared_ray_in[idx * 2 + 1];
    f3 ro1 = mk3(r0.x, r0.y, r0.z);
    f3 wi  = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[idx * 2 + 0];
    float4 h1r = shared_hit_out[idx * 2 + 1];
    TlasHit h1 = reconstruct_hit_from_hwrt(ro1, wi, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    if (is_spec && h1.found) spec_hit_t[pix] = h1.t;

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir_b1 = (has_sun ? 1.0f : 0.0f) / sun_sa;

    unsigned long long rng;
    pcg_init(seed ^ 0x77443322ULL, (unsigned long long)pix + 131ULL, &rng);

    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_sun_dir_b1 * p_sun_dir_b1, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        f3 lk = had3(w_cam, sky);
        mb3_l_known[idx] = make_float4(lk.x, lk.y, lk.z, 0.0f);
        return;
    }

    PbrMat m1 = load_raw_mat(mats, h1.mat_id);
    f3 n1 = h1.shade_n;
    resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
    float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
    f3 w_tot = mul3(w_cam, t_b1);

    if (lum3(m1.emit) > 1e-5f) {
        float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
        float p_em = (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
        float w_mis = (pdf_dir * pdf_dir) / fmaxf(pdf_dir * pdf_dir + p_em * p_em, 1e-12f);
        f3 lk = mul3(had3(w_tot, m1.emit), w_mis);
        mb3_l_known[idx] = make_float4(lk.x, lk.y, lk.z, 0.0f);
        return;
    }

    f3 wo1 = mul3(wi, -1.0f);
    int nee_cnt = (is_mirror_direct && m1.rough > 0.25f) ? 2 : 1;
    float nee_sc = (nee_cnt == 2) ? 0.5f : 1.0f;
    for (int ns = 0; ns < nee_cnt; ++ns) {
        f3 s_orig, s_wi, s_rgb; float s_tmax;
        if (prep_nee_ray_tlas(h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                              emissives, emissive_alias, num_emit, use_alias, env,
                              &s_orig, &s_wi, &s_tmax, &s_rgb)) {
            int ss = atomicAdd(&mb3_counts[2], 1);
            if (ss < max_sh_rays) {
                f3 wrgb = mul3(had3(w_tot, s_rgb), nee_sc);
                mb3_sh_ray_out[ss * 2 + 0] = make_float4(s_orig.x, s_orig.y, s_orig.z, 4e-4f);
                mb3_sh_ray_out[ss * 2 + 1] = make_float4(s_wi.x, s_wi.y, s_wi.z, s_tmax);
                mb3_sh_rgb_cv_out[ss] = make_float4(wrgb.x, wrgb.y, wrgb.z, __int_as_float(idx));
            }
        }
    }

    bool do_mb3_cont = is_glossy_mb3 && is_spec && (m1.spec_frac > 0.20f && m1.rough < 0.42f && fmaxf(w_tot.x, fmaxf(w_tot.y, w_tot.z)) > 0.05f);
    bool do_mir2 = !do_mb3_cont && (is_mirror_direct && m1.spec_frac > 0.25f && m1.rough < 0.055f);
    if (do_mb3_cont || do_mir2) {
        f3 wi_e, sw_e; float pdf_e;
        if (sample_ggx_spec_only(m1.spec_alb, m1.rough, m1.spec_frac, n1, wo1, &rng, &wi_e, &pdf_e, &sw_e)) {
            int bs = atomicAdd(&mb3_counts[0], 1);
            if (bs < max_b_rays) {
                f3 ro_e = add3(h1.pos, mul3(n1, 5e-4f));
                f3 w_next = had3(w_tot, sw_e);
                mb3_b_ray_out[bs * 2 + 0] = make_float4(ro_e.x, ro_e.y, ro_e.z, 1e-4f);
                mb3_b_ray_out[bs * 2 + 1] = make_float4(wi_e.x, wi_e.y, wi_e.z, FLT_BIG);
                mb3_b_w_pdf_out[bs] = make_float4(w_next.x, w_next.y, w_next.z, pdf_e);
                mb3_b_cv_flags_out[bs] = (unsigned int)idx | (is_mirror_direct ? 0x80000000U : 0U) | (do_mb3_cont ? 0x40000000U : 0U);
            }
            return;
        }
    }

    float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
    f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
    f3 q_th = mk3(
        fminf(w_tot.x / (eff_p_q * k0), 14.0f),
        fminf(w_tot.y / (eff_p_q * k1), 14.0f),
        fminf(w_tot.z / (eff_p_q * k2), 14.0f)
    );
    write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, idx, h1.pos, wo1, n1, eff1, m1.rough, m1.spec_frac, q_th);
    q_cv_thru[3 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.alb));
    q_cv_thru[4 * max_cv_rays + idx] = __uint_as_float(pack_rgb8_tlas(m1.spec_alb));
}

extern "C" __global__ void tlas_v5_mb3_shade_bnext_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ mb3_b_w_pdf_in,
    const unsigned int* __restrict__ mb3_b_cv_flags_in,
    int n_b, int bounce_id,
    const float4* __restrict__ cv_meta_w_p,
    const int*    __restrict__ cv_pix_kind,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float*  __restrict__ env,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float*  __restrict__ q_cv_geom,
    float*  __restrict__ q_cv_thru,
    float4* __restrict__ mb3_l_known,
    float4* __restrict__ mb3_b_ray_out,
    float4* __restrict__ mb3_b_w_pdf_out,
    unsigned int* __restrict__ mb3_b_cv_flags_out,
    float4* __restrict__ mb3_sh_ray_out,
    float4* __restrict__ mb3_sh_rgb_cv_out,
    int*    __restrict__ mb3_counts,
    int max_cv_rays, int max_b_rays, int max_sh_rays, unsigned long long seed,
    const float4* __restrict__ g_pos_t, const float4* __restrict__ g_norm_r,
    float cx, float cy, float cz, int use_envbrdf
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_b) return;

    unsigned int cf = mb3_b_cv_flags_in[bi];
    int cv_idx = (int)(cf & 0x3FFFFFFFU);
    bool is_mirror_direct = ((cf & 0x80000000U) != 0U);
    bool is_mb3 = ((cf & 0x40000000U) != 0U);
    unsigned int pk = (unsigned int)cv_pix_kind[cv_idx];
    int pix = (int)(pk & 0x07FFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);

    float4 wp_e = mb3_b_w_pdf_in[bi];
    f3 w_next = mk3(wp_e.x, wp_e.y, wp_e.z);
    float pdf_e = fmaxf(wp_e.w, 1e-6f);

    float4 r0 = shared_ray_in[bi * 2 + 0];
    float4 r1 = shared_ray_in[bi * 2 + 1];
    f3 ro_e = mk3(r0.x, r0.y, r0.z);
    f3 wi_e = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[bi * 2 + 0];
    float4 h1r = shared_hit_out[bi * 2 + 1];
    TlasHit h_e = reconstruct_hit_from_hwrt(ro_e, wi_e, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    if (!h_e.found) {
        f3 sky_e = eval_env_sky_base(wi_e, env);
        if (has_sun && dot3(wi_e, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis_e = (pdf_e * pdf_e) / fmaxf(pdf_e * pdf_e + p_sun_dir * p_sun_dir, 1e-12f);
            sky_e = add3(sky_e, mul3(mk3(env[4], env[5], env[6]), w_mis_e));
        }
        f3 contrib = had3(w_next, sky_e);
        atomicAdd(&mb3_l_known[cv_idx].x, contrib.x);
        atomicAdd(&mb3_l_known[cv_idx].y, contrib.y);
        atomicAdd(&mb3_l_known[cv_idx].z, contrib.z);
        return;
    }

    float t_be = (fog_t > 1e-6f) ? expf(-fog_t * h_e.t) : 1.0f;
    w_next = mul3(w_next, t_be);
    PbrMat m_e = load_raw_mat(mats, h_e.mat_id);
    f3 n_e = h_e.shade_n;
    resolve_textured_pbr(&m_e, &n_e, h_e.geom_n, h_e.tang_w, h_e.tang_sign, h_e.uv_u, h_e.uv_v, wi_e, atlas_ar, atlas_nm, num_textures);

    if (lum3(m_e.emit) > 1e-5f) {
        float cos_e = fmaxf(fabsf(dot3(h_e.geom_n, wi_e)), 1e-5f);
        float p_em_e = (1.0f - p_sun) * (h_e.t * h_e.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h_e.area, 1e-6f) * cos_e, 1e-8f);
        float w_mis_e = (pdf_e * pdf_e) / fmaxf(pdf_e * pdf_e + p_em_e * p_em_e, 1e-12f);
        f3 contrib = mul3(had3(w_next, m_e.emit), w_mis_e);
        atomicAdd(&mb3_l_known[cv_idx].x, contrib.x);
        atomicAdd(&mb3_l_known[cv_idx].y, contrib.y);
        atomicAdd(&mb3_l_known[cv_idx].z, contrib.z);
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ (0x77443322ULL + 0x11111111ULL * (unsigned long long)bounce_id), (unsigned long long)pix + 131ULL, &rng);
    f3 wo_e = mul3(wi_e, -1.0f);
    int nee_cnt = (is_mirror_direct && m_e.rough > 0.25f) ? 2 : 1;
    float nee_sc = (nee_cnt == 2) ? 0.5f : 1.0f;
    for (int ns = 0; ns < nee_cnt; ++ns) {
        f3 s_orig, s_wi, s_rgb; float s_tmax;
        if (prep_nee_ray_tlas(h_e.pos, n_e, wo_e, m_e.alb, m_e.spec_alb, m_e.rough, m_e.spec_frac, &rng,
                              emissives, emissive_alias, num_emit, use_alias, env,
                              &s_orig, &s_wi, &s_tmax, &s_rgb)) {
            int ss = atomicAdd(&mb3_counts[2], 1);
            if (ss < max_sh_rays) {
                f3 wrgb = mul3(had3(w_next, s_rgb), nee_sc);
                mb3_sh_ray_out[ss * 2 + 0] = make_float4(s_orig.x, s_orig.y, s_orig.z, 4e-4f);
                mb3_sh_ray_out[ss * 2 + 1] = make_float4(s_wi.x, s_wi.y, s_wi.z, s_tmax);
                mb3_sh_rgb_cv_out[ss] = make_float4(wrgb.x, wrgb.y, wrgb.z, __int_as_float(cv_idx));
            }
        }
    }

    if (bounce_id == 2 && is_mb3 && m_e.spec_frac > 0.20f && m_e.rough < 0.42f && fmaxf(w_next.x, fmaxf(w_next.y, w_next.z)) > 0.05f) {
        f3 wi3, sw3; float pdf3;
        if (sample_ggx_spec_only(m_e.spec_alb, m_e.rough, m_e.spec_frac, n_e, wo_e, &rng, &wi3, &pdf3, &sw3)) {
            int bs = atomicAdd(&mb3_counts[1], 1);
            if (bs < max_b_rays) {
                f3 ro3 = add3(h_e.pos, mul3(n_e, 5e-4f));
                f3 w3 = had3(w_next, sw3);
                mb3_b_ray_out[bs * 2 + 0] = make_float4(ro3.x, ro3.y, ro3.z, 1e-4f);
                mb3_b_ray_out[bs * 2 + 1] = make_float4(wi3.x, wi3.y, wi3.z, FLT_BIG);
                mb3_b_w_pdf_out[bs] = make_float4(w3.x, w3.y, w3.z, pdf3);
                mb3_b_cv_flags_out[bs] = cf;
            }
            return;
        }
    }

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);
    if (is_spec && use_envbrdf != 0 && g_pos_t != nullptr && g_norm_r != nullptr) {
        float4 pt_p = g_pos_t[pix], nr_p = g_norm_r[pix];
        f3 wo_p = norm3(sub3(mk3(cx, cy, cz), mk3(pt_p.x, pt_p.y, pt_p.z)));
        env_brdf_sk_tlas(mk3(sa.x, sa.y, sa.z), sf, nr_p.w, fmaxf(dot3(mk3(nr_p.x, nr_p.y, nr_p.z), wo_p), 1e-3f), &k0, &k1, &k2);
    }
    float p_prob = fmaxf(cv_meta_w_p[cv_idx].w, 0.10f);
    float eff_p_q = is_mirror_direct ? 1.0f : p_prob;
    f3 eff_e = eff_albedo_pbr(m_e.alb, m_e.spec_alb, m_e.spec_frac);
    f3 q_th_e = mk3(
        fminf(w_next.x / (eff_p_q * k0), 16.0f),
        fminf(w_next.y / (eff_p_q * k1), 16.0f),
        fminf(w_next.z / (eff_p_q * k2), 16.0f)
    );
    write_soa_q(q_cv_geom, q_cv_thru, max_cv_rays, cv_idx, h_e.pos, wo_e, n_e, eff_e, m_e.rough, m_e.spec_frac, q_th_e);
    q_cv_thru[3 * max_cv_rays + cv_idx] = __uint_as_float(pack_rgb8_tlas(m_e.alb));
    q_cv_thru[4 * max_cv_rays + cv_idx] = __uint_as_float(pack_rgb8_tlas(m_e.spec_alb));
}

extern "C" __global__ void tlas_v5_mb3_accum_shadow_kernel(
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ mb3_sh_rgb_cv,
    float4* __restrict__ mb3_l_known,
    int n_sh
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sh) return;
    unsigned int occ = __float_as_uint(shared_hit_out[i * 2 + 1].y);
    if (occ != 0U) return;
    float4 rc = mb3_sh_rgb_cv[i];
    int cv_idx = __float_as_int(rc.w);
    atomicAdd(&mb3_l_known[cv_idx].x, rc.x);
    atomicAdd(&mb3_l_known[cv_idx].y, rc.y);
    atomicAdd(&mb3_l_known[cv_idx].z, rc.z);
}

extern "C" __global__ void tlas_v5_mb3_finalize_cv_kernel(
    const float4* __restrict__ cv_meta_w_p,
    const float4* __restrict__ cv_lhat_pdf,
    const int*    __restrict__ cv_pix_kind,
    const float4* __restrict__ mb3_l_known,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    int n_act,
    const float4* __restrict__ g_pos_t, const float4* __restrict__ g_norm_r,
    float cx, float cy, float cz, int use_envbrdf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_act) return;
    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;

    int pix = (int)(pk & 0x07FFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);
    bool is_mirror_direct = ((pk & 0x20000000U) != 0U);
    bool is_hi_cap = ((pk & 0x10000000U) != 0U);

    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    float sf = sa.w, wd = 1.0f - sf;
    float k0 = is_spec ? fmaxf(sa.x * sf, 0.03f) : fmaxf(da.x * wd, 0.03f);
    float k1 = is_spec ? fmaxf(sa.y * sf, 0.03f) : fmaxf(da.y * wd, 0.03f);
    float k2 = is_spec ? fmaxf(sa.z * sf, 0.03f) : fmaxf(da.z * wd, 0.03f);
    if (is_spec && use_envbrdf != 0 && g_pos_t != nullptr && g_norm_r != nullptr) {
        float4 pt_p = g_pos_t[pix], nr_p = g_norm_r[pix];
        f3 wo_p = norm3(sub3(mk3(cx, cy, cz), mk3(pt_p.x, pt_p.y, pt_p.z)));
        env_brdf_sk_tlas(mk3(sa.x, sa.y, sa.z), sf, nr_p.w, fmaxf(dot3(mk3(nr_p.x, nr_p.y, nr_p.z), wo_p), 1e-3f), &k0, &k1, &k2);
    }

    float p_prob = fmaxf(cv_meta_w_p[idx].w, 0.10f);
    float4 lp = cv_lhat_pdf[idx];
    f3 lhat = mk3(lp.x, lp.y, lp.z);
    float4 lk4 = mb3_l_known[idx];
    f3 l_known = mk3(lk4.x, lk4.y, lk4.z);
    float lk_l = 0.2126f * l_known.x + 0.7152f * l_known.y + 0.0722f * l_known.z;
    float l_cap = is_mirror_direct ? 80.0f : (is_hi_cap ? (is_spec ? 45.0f : 24.0f) : 20.0f);
    if (lk_l > l_cap) l_known = mul3(l_known, l_cap / lk_l);

    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[pix];
    if (is_mirror_direct) {
        dst_buf[pix] = make_float4(cur.x + l_known.x / k0, cur.y + l_known.y / k1, cur.z + l_known.z / k2, 1.0f);
    } else {
        dst_buf[pix] = make_float4(
            cur.x + (l_known.x - lhat.x) / (p_prob * k0),
            cur.y + (l_known.y - lhat.y) / (p_prob * k1),
            cur.z + (l_known.z - lhat.z) / (p_prob * k2),
            1.0f
        );
    }
}

// exp_040 OPT-3: Lean ReSTIR spatial emit — exact math match, skips 29.5 MB dead godray writes when !has_godrays, uses __ldg!
extern "C" __global__ void tlas_restir_spatial_emit_rays_fast_kernel(
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ shared_ray_in,
    float cx, float cy, float cz,
    int W, int H, int use_restir, unsigned long long seed,
    int gi_mode, int has_godrays
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
    if (has_godrays) {
        shared_ray_in[(total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
        shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
    }

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = __ldg(&g_norm_r[pix]);
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = __ldg(&g_diff_alb[pix]), sa = __ldg(&g_spec_alb[pix]);
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = __ldg(&g_mat_id[pix]);

    float4 ca = __ldg(&res_a_mid[pix]), cb = __ldg(&res_b_mid[pix]);
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const bool is_new = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19);
    const float rad_sp = is_new ? 9.0f : 10.0f;
    const float rz_max = is_new ? 0.05f : 0.06f;
    if (use_restir == 1 || use_restir == 3) {
        int sp_iters = is_new ? 4 : 3;
        for (int k = 0; k < sp_iters; ++k) {
            float ang = 6.283185307f * rng_f32(&rng);
            float rr = rad_sp * sqrtf(rng_f32(&rng));
            float sa_ang, ca_ang;
            __sincosf(ang, &sa_ang, &ca_ang);
            int qx = x + (int)llroundf(rr * ca_ang);
            int qy = y + (int)llroundf(rr * sa_ang);
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int qpix = qy * W + qx;
            float4 pt_q = __ldg(&g_pos_t[qpix]);
            if (pt_q.w < 0.0f || __ldg(&g_mat_id[qpix]) != mid_full) continue;
            float4 nr_q = __ldg(&g_norm_r[qpix]);
            if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < 0.88f) continue;
            if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > rz_max) continue;

            float4 na = __ldg(&res_a_mid[qpix]), nb = __ldg(&res_b_mid[qpix]);
            unsigned int n_code = __float_as_uint(na.x);
            float nW = na.w, nM = fminf(nb.y, 16.0f);
            if (nM <= 0.0f) continue;
            r_M += nM;
            if (nW <= 0.0f || n_code == 0U) continue;
            int lt = (int)(n_code >> 24), tid = (int)(n_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, na.y, na.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float ph_here = lum3(add3(rd_c, rs_c));
            float wn = ph_here * nW * nM;
            w_sum += wn;
            if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
                r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
                from_neighbor = true;
            }
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    if (W_fin > 0.0f && r_code != 0U && from_neighbor) {
        int lt = (int)(r_code >> 24), tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f) {
            shared_ray_in[pix * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
            shared_ray_in[pix * 2 + 1] = make_float4(wi.x, wi.y, wi.z, tmax);
        }
    }

    float s0_t = -1.0f, s1_t = -1.0f;
    if (has_godrays) {
        float fog_t = env[7];
        float sun_sum = env[4] + env[5] + env[6];
        float t_max = fminf(pt.w, 28.0f);
        if (fog_t > 1e-4f && sun_sum > 1e-4f && t_max > 0.05f) {
            float dt = t_max * 0.5f;
            f3 cam_o = mk3(cx, cy, cz);
            f3 ray_d = mul3(wo, -1.0f);
            f3 sdir = mk3(env[0], env[1], env[2]);
            s0_t = rng_f32(&rng) * dt;
            s1_t = (1.0f + rng_f32(&rng)) * dt;
            f3 p0 = add3(cam_o, mul3(ray_d, s0_t));
            f3 p1 = add3(cam_o, mul3(ray_d, s1_t));
            shared_ray_in[(total + pix) * 2 + 0] = make_float4(p0.x, p0.y, p0.z, 1e-4f);
            shared_ray_in[(total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
            shared_ray_in[(2 * total + pix) * 2 + 0] = make_float4(p1.x, p1.y, p1.z, 1e-4f);
            shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
        }
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), s0_t, s1_t);
}

// ---- exp_041: Bidirectional Emissive-Seeded Online Training (BD-NBSRF, fast_opts & 512) ----
// 25% of training walks seed directly from the scene's emissive alias table (two-sided cosine launch)
// so N-BSRF discovers small hidden lights (fire_core, doorway lamps, dark vaults) even when the camera
// faces away from the emitter. Every recorded node uses the exact same unbiased backward NEE + tail target.
extern "C" __global__ void tlas_collect_v5_train_bd_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,
    float* __restrict__ step_direct_w,
    float* __restrict__ step_aux,
    float* __restrict__ tail_geom,
    float* __restrict__ tail_aux,
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        int cidx = r * MAX_TRAIN_DEPTH + k;
        step_geom[cidx * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[cidx * 6 + j] = 0.0f;
        for (int j = 0; j < 4; ++j) step_aux[cidx * 4 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;
    tail_aux[r * 2 + 0] = 0.0f;
    tail_aux[r * 2 + 1] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x5B91C22FULL, (unsigned long long)r + 41ULL, &rng);

    f3 o, d;
    int start_off = (r & 1);
    if ((r & 3) == 3 && num_emit > 0) {
        int tri_idx = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
        const float4* ep = (const float4*)(emissives + tri_idx * 16);
        float4 e0 = __ldg(&ep[0]), e1p = __ldg(&ep[1]), e2p = __ldg(&ep[2]);
        f3 v0 = mk3(e0.x, e0.y, e0.z), e1 = mk3(e1p.x, e1p.y, e1p.z), e2 = mk3(e2p.x, e2p.y, e2p.z);
        f3 ln = norm3(cross3(e1, e2));
        float bu, bv;
        sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &bu, &bv);
        f3 yp = add3(v0, add3(mul3(e1, bu), mul3(e2, bv)));
        if (rng_f32(&rng) < 0.5f) ln = mul3(ln, -1.0f);
        f3 tx, bx;
        onb_f(ln, &tx, &bx);
        float u1 = rng_f32(&rng), u2 = rng_f32(&rng);
        float sp, cp;
        sincosf(6.283185307f * u2, &sp, &cp);
        float sr = sqrtf(u1), ct = sqrtf(fmaxf(1.0f - u1, 0.0f));
        d = norm3(add3(add3(mul3(tx, sr * cp), mul3(bx, sr * sp)), mul3(ln, ct)));
        o = add3(yp, mul3(ln, 8e-4f));
        start_off = 0;
    } else {
        float u = rng_f32(&rng) * 2.0f - 1.0f;
        float v = 1.0f - rng_f32(&rng) * 2.0f;
        o = mk3(cx, cy, cz);
        d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));
    }

    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        if (rec_k > 0) {
            f3 dl_here = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl_here.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl_here.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl_here.z;
        }

        if (bounce >= start_off) {
            if (rec_k == MAX_TRAIN_DEPTH) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = mat.spec_frac; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                tail_aux[r * 2 + 0] = __uint_as_float(pack_rgb8_tlas(mat.alb));
                tail_aux[r * 2 + 1] = __uint_as_float(pack_rgb8_tlas(mat.spec_alb));
                break;
            }
            f3 wi, bw; float bpdf, r_s;
            if (!sample_bsdf_full_split(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw, &r_s)) {
                break;
            }
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            float* gp = step_geom + cidx * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = mat.spec_frac; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f + r_s;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;

            step_aux[cidx * 4 + 0] = __uint_as_float(pack_rgb8_tlas(mat.alb));
            step_aux[cidx * 4 + 1] = __uint_as_float(pack_rgb8_tlas(mat.spec_alb));
            step_aux[cidx * 4 + 2] = __uint_as_float(pack_dir10_tlas(wi));
            step_aux[cidx * 4 + 3] = 0.0f;

            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// ---- exp_041: 2-Bounce Mirror Primary Surface Replacement (PSR, fast_opts & 256) ----
// Replaces sharp specular mirror primary hits (spec_frac > 0.25 && rough < 0.08) with their exact
// deterministic reflected surface so direct emitters render razor-sharp (zero confetti!) and room
// surfaces reflected in mirrors receive full ReSTIR DI + multi-bounce GI + N-BSRF + filtering.
extern "C" __global__ void tlas_psr_emit_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ shared_ray_in,
    int*    __restrict__ psr_pix_out,
    float4* __restrict__ psr_thru_out,
    int*    __restrict__ psr_count,
    float cx, float cy, float cz,
    int total
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) return;
    float4 nr = __ldg(&g_norm_r[pix]);
    float4 sa = __ldg(&g_spec_alb[pix]);
    // True mirrors only (avoids hijacking textured dielectrics like oak_floor or brushed brass).
    if (nr.w >= 0.05f || sa.w <= 0.75f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    f3 n = mk3(nr.x, nr.y, nr.z);
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    f3 r_dir = norm3(sub3(mul3(n, 2.0f * ndotwo), wo));
    if (dot3(n, r_dir) <= 1e-4f) return;

    float om = 1.0f - ndotwo;
    float f_sch = om * om * om * om * om;
    float sf = sa.w;
    float fx = sf * (sa.x + (1.0f - sa.x) * f_sch);
    float fy = sf * (sa.y + (1.0f - sa.y) * f_sch);
    float fz = sf * (sa.z + (1.0f - sa.z) * f_sch);

    int slot = atomicAdd(&psr_count[0], 1);
    if (slot < total) {
        f3 orig = add3(pos, mul3(n, 5e-4f));
        shared_ray_in[slot * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
        shared_ray_in[slot * 2 + 1] = make_float4(r_dir.x, r_dir.y, r_dir.z, FLT_BIG);
        psr_pix_out[slot] = pix;
        psr_thru_out[slot] = make_float4(fx, fy, fz, pt.w);
    }
}

extern "C" __global__ void tlas_psr_shade_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const int*    __restrict__ psr_pix_in,
    const float4* __restrict__ psr_thru_in,
    int n_in, int bounce_id,
    const float*  __restrict__ tlas_instances,
    const float*  __restrict__ blas_tri_isect,
    const float*  __restrict__ blas_tri_shade,
    const float*  __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float*  __restrict__ env,
    float4* __restrict__ g_pos_t,
    float4* __restrict__ g_norm_r,
    float4* __restrict__ g_diff_alb,
    float4* __restrict__ g_spec_alb,
    float4* __restrict__ g_emit,
    unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ next_ray_out,
    int*    __restrict__ next_pix_out,
    float4* __restrict__ next_thru_out,
    int*    __restrict__ psr_count,
    int max_rays
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_in) return;

    int pix = psr_pix_in[slot];
    float4 th_t = psr_thru_in[slot];
    f3 thru = mk3(th_t.x, th_t.y, th_t.z);
    float t_prev = th_t.w;

    float4 r0 = shared_ray_in[slot * 2 + 0];
    float4 r1 = shared_ray_in[slot * 2 + 1];
    f3 ro = mk3(r0.x, r0.y, r0.z);
    f3 rd = mk3(r1.x, r1.y, r1.z);
    float4 h0 = shared_hit_out[slot * 2 + 0];
    float4 h1r = shared_hit_out[slot * 2 + 1];
    TlasHit h = reconstruct_hit_from_hwrt(ro, rd, h0, h1r, tlas_instances, blas_tri_isect, blas_tri_shade);

    float fog_t = env[7];
    if (!h.found) {
        f3 sky = eval_env_sky_full(rd, env);
        float4 em_old = g_emit[pix];
        g_emit[pix] = make_float4(em_old.x + thru.x * sky.x, em_old.y + thru.y * sky.y, em_old.z + thru.z * sky.z, 1.0f);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        return;
    }

    float t_seg = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
    f3 wt = mul3(thru, t_seg);
    PbrMat mat = load_raw_mat(mats, h.mat_id);
    f3 n = h.shade_n;
    resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, rd, atlas_ar, atlas_nm, num_textures);

    if (lum3(mat.emit) > 1e-5f) {
        float4 em_old = g_emit[pix];
        g_emit[pix] = make_float4(em_old.x + wt.x * mat.emit.x, em_old.y + wt.y * mat.emit.y, em_old.z + wt.z * mat.emit.z, t_seg);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        return;
    }

    if (bounce_id == 1 && mat.rough < 0.05f && mat.spec_frac > 0.75f) {
        f3 wo = mul3(rd, -1.0f);
        float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
        f3 r_next = norm3(sub3(mul3(n, 2.0f * ndotwo), wo));
        if (dot3(n, r_next) > 1e-4f) {
            float om = 1.0f - ndotwo;
            float f_sch = om * om * om * om * om;
            float sf = mat.spec_frac;
            f3 f_next = mk3(
                wt.x * sf * (mat.spec_alb.x + (1.0f - mat.spec_alb.x) * f_sch),
                wt.y * sf * (mat.spec_alb.y + (1.0f - mat.spec_alb.y) * f_sch),
                wt.z * sf * (mat.spec_alb.z + (1.0f - mat.spec_alb.z) * f_sch)
            );
            int ns = atomicAdd(&psr_count[1], 1);
            if (ns < max_rays) {
                f3 orig_n = add3(h.pos, mul3(n, 5e-4f));
                next_ray_out[ns * 2 + 0] = make_float4(orig_n.x, orig_n.y, orig_n.z, 1e-4f);
                next_ray_out[ns * 2 + 1] = make_float4(r_next.x, r_next.y, r_next.z, FLT_BIG);
                next_pix_out[ns] = pix;
                next_thru_out[ns] = make_float4(f_next.x, f_next.y, f_next.z, t_prev + h.t);
                return;
            }
        }
    }

    // Replace primary G-buffer with reflected room surface tinted by exact mirror throughput!
    g_pos_t[pix] = make_float4(h.pos.x, h.pos.y, h.pos.z, t_prev + h.t);
    g_norm_r[pix] = make_float4(n.x, n.y, n.z, mat.rough);
    g_diff_alb[pix] = make_float4(mat.alb.x * wt.x, mat.alb.y * wt.y, mat.alb.z * wt.z, 1.0f - mat.spec_frac);
    g_spec_alb[pix] = make_float4(mat.spec_alb.x * wt.x, mat.spec_alb.y * wt.y, mat.spec_alb.z * wt.z, mat.spec_frac);
    g_mat_id[pix] = ((h.inst_id & 0x7FFFU) << 16) | (h.mat_id & 0xFFFFU) | 0x80000000U;
}

// ---- exp_042 Path B: Online Neural Visibility Cache (NVC) Compacted Shadow Kernels ----
// nvc_mode: 1=CompactRS, 2=NVC_RS, 3=NVC_Both, 4=UniformSkip, 5=Untrained, 6=HashOnly.
// nvc_counts[6]: [0]=rs_traced, [1]=rs_active, [2]=sh_traced, [3]=sh_active, [4]=train_cnt, [5]=reserved.

extern "C" __global__ void tlas_restir_spatial_emit_rays_nvc_kernel(
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ shared_ray_in,
    const float* __restrict__ nvc_params,
    const float2* __restrict__ nvc_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ nvc_rs_meta,
    int* __restrict__ nvc_counts,
    float cx, float cy, float cz,
    int W, int H, int use_restir, unsigned long long seed,
    int gi_mode, int has_godrays, int nvc_mode, float nvc_p_uni
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    if (has_godrays) {
        shared_ray_in[pix * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
        shared_ray_in[(total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
        shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(0.0f, 1.0f, 0.0f, -1.0f);
    }

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        nvc_rs_meta[pix] = make_float4(0.0f, 1.0f, -1.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = __ldg(&g_norm_r[pix]);
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = __ldg(&g_diff_alb[pix]), sa = __ldg(&g_spec_alb[pix]);
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = __ldg(&g_mat_id[pix]);

    float4 ca = __ldg(&res_a_mid[pix]), cb = __ldg(&res_b_mid[pix]);
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const bool is_new = (gi_mode == 7 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19);
    const float rad_sp = is_new ? 9.0f : 10.0f;
    const float rz_max = is_new ? 0.05f : 0.06f;
    if (use_restir == 1 || use_restir == 3) {
        int sp_iters = is_new ? 4 : 3;
        for (int k = 0; k < sp_iters; ++k) {
            float ang = 6.283185307f * rng_f32(&rng);
            float rr = rad_sp * sqrtf(rng_f32(&rng));
            float sa_ang, ca_ang;
            __sincosf(ang, &sa_ang, &ca_ang);
            int qx = x + (int)llroundf(rr * ca_ang);
            int qy = y + (int)llroundf(rr * sa_ang);
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int qpix = qy * W + qx;
            float4 pt_q = __ldg(&g_pos_t[qpix]);
            if (pt_q.w < 0.0f || __ldg(&g_mat_id[qpix]) != mid_full) continue;
            float4 nr_q = __ldg(&g_norm_r[qpix]);
            if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < 0.88f) continue;
            if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > rz_max) continue;

            float4 na = __ldg(&res_a_mid[qpix]), nb = __ldg(&res_b_mid[qpix]);
            unsigned int n_code = __float_as_uint(na.x);
            float nW = na.w, nM = fminf(nb.y, 16.0f);
            if (nM <= 0.0f) continue;
            r_M += nM;
            if (nW <= 0.0f || n_code == 0U) continue;
            int lt = (int)(n_code >> 24), tid = (int)(n_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, na.y, na.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float ph_here = lum3(add3(rd_c, rs_c));
            float wn = ph_here * nW * nM;
            w_sum += wn;
            if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
                r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
                from_neighbor = true;
            }
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    float4 meta = make_float4(0.0f, 1.0f, -1.0f, 0.0f);
    if (W_fin > 0.0f && r_code != 0U && from_neighbor) {
        int lt = (int)(r_code >> 24), tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f) {
            atomicAdd(&nvc_counts[1], 1);
            float v_hat = 0.0f;
            float p_keep = 1.0f;
            float q_dist = (lt == 2) ? 50.0f : dist;
            if (nvc_mode == 2 || nvc_mode == 3 || nvc_mode == 5) {
                v_hat = nvc_predict_mlp(nvc_params, world_box, orig.x, orig.y, orig.z, wi.x, wi.y, wi.z, q_dist);
                p_keep = nvc_keep_prob(v_hat, NVC_P_MIN);
            } else if (nvc_mode == 4) {
                v_hat = 0.0f;
                p_keep = fminf(fmaxf(nvc_p_uni, 0.05f), 1.0f);
            } else if (nvc_mode == 6) {
                v_hat = nvc_predict_hash_only(nvc_ema, world_box, orig.x, orig.y, orig.z, wi.x, wi.y, wi.z, q_dist);
                p_keep = nvc_keep_prob(v_hat, NVC_P_MIN);
            }
            bool do_trace = (nvc_mode == 1) || (rng_f32(&rng) < p_keep);
            if (do_trace) {
                int slot = has_godrays ? pix : atomicAdd(&nvc_counts[0], 1);
                if (has_godrays) atomicAdd(&nvc_counts[0], 1);
                shared_ray_in[slot * 2 + 0] = make_float4(orig.x, orig.y, orig.z, 1e-4f);
                shared_ray_in[slot * 2 + 1] = make_float4(wi.x, wi.y, wi.z, tmax);
                meta = make_float4(v_hat, p_keep, __int_as_float(slot), 1.0f);
            } else {
                meta = make_float4(v_hat, p_keep, __int_as_float(-1), 1.0f);
            }
        }
    }
    nvc_rs_meta[pix] = meta;

    float s0_t = -1.0f, s1_t = -1.0f;
    if (has_godrays) {
        float fog_t = env[7];
        float sun_sum = env[4] + env[5] + env[6];
        float t_max = fminf(pt.w, 28.0f);
        if (fog_t > 1e-4f && sun_sum > 1e-4f && t_max > 0.05f) {
            float dt = t_max * 0.5f;
            f3 cam_o = mk3(cx, cy, cz);
            f3 ray_d = mul3(wo, -1.0f);
            f3 sdir = mk3(env[0], env[1], env[2]);
            s0_t = rng_f32(&rng) * dt;
            s1_t = (1.0f + rng_f32(&rng)) * dt;
            f3 p0 = add3(cam_o, mul3(ray_d, s0_t));
            f3 p1 = add3(cam_o, mul3(ray_d, s1_t));
            shared_ray_in[(total + pix) * 2 + 0] = make_float4(p0.x, p0.y, p0.z, 1e-4f);
            shared_ray_in[(total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
            shared_ray_in[(2 * total + pix) * 2 + 0] = make_float4(p1.x, p1.y, p1.z, 1e-4f);
            shared_ray_in[(2 * total + pix) * 2 + 1] = make_float4(sdir.x, sdir.y, sdir.z, FLT_BIG);
        }
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), s0_t, s1_t);
}

extern "C" __global__ void tlas_restir_spatial_finish_nvc_kernel(
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ nvc_rs_meta,
    float4* __restrict__ nvc_train_rec,
    int* __restrict__ nvc_counts,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ diff_irrad_out,
    float4* __restrict__ spec_irrad_out,
    const float4* __restrict__ sun_vis_in,
    float4* __restrict__ direct_diff_out,
    float4* __restrict__ vol_shaft_out,
    float cx, float cy, float cz,
    int W, int H, int dual_lobe, int gi_mode, int nvc_mode, unsigned int frame_hash
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (direct_diff_out != nullptr) direct_diff_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (vol_shaft_out != nullptr) vol_shaft_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix], sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z), spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;

    float4 ca = res_a_out[pix], cb = res_b_out[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, W_fin = ca.w;
    float s0_t = cb.z, s1_t = cb.w;

    f3 direct_diff = mk3(0.0f, 0.0f, 0.0f);
    f3 direct_spec = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f && r_code != 0U) {
        float4 meta = nvc_rs_meta[pix];
        float v_est = 1.0f;
        int lt = (int)(r_code >> 24), tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);

        if (meta.w > 0.5f) {
            float v_hat = meta.x;
            float p_keep = fmaxf(meta.y, 0.05f);
            int slot = __float_as_int(meta.z);
            if (slot >= 0) {
                unsigned int occ = __float_as_uint(shared_hit_out[slot * 2 + 1].y);
                float v_ray = (occ == 0U) ? 1.0f : 0.0f;
                v_est = (nvc_mode == 1) ? v_ray : (v_hat + (v_ray - v_hat) / p_keep);
                // Keep v_est unbiased for current-frame direct shading, but drop occluded candidates
                // from ReSTIR's temporal reservoir so occluded lights don't inflate next-frame rs_active.
                if (v_ray == 0.0f) {
                    res_a_out[pix].w = 0.0f;
                }
                // Uniform strided reservoir push into online NVC training buffer
                if ((nvc_mode == 2 || nvc_mode == 3 || nvc_mode == 6) && (((unsigned int)pix * 2654435761U ^ frame_hash) & 63U) == 0U) {
                    int ti = atomicAdd(&nvc_counts[4], 1);
                    if (ti < NVC_TRAIN_CAP) {
                        f3 orig = add3(pos, mul3(norm, 4e-4f));
                        float q_dist = (lt == 2) ? 50.0f : dist;
                        nvc_train_rec[ti * 2 + 0] = make_float4(orig.x, orig.y, orig.z, q_dist);
                        nvc_train_rec[ti * 2 + 1] = make_float4(wi.x, wi.y, wi.z, v_ray);
                    }
                }
            } else {
                v_est = v_hat;
            }
        }

        if (v_est == 0.0f) {
            W_fin = 0.0f;
            res_a_out[pix].w = 0.0f;
        } else {
            float fog_t = env[7];
            float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float sc = W_fin * v_est * t_med * t_cam;
            bool do_mis_d = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
            float p_sun = (has_sun && sun_vis_in == nullptr) ? (num_emit > 0 ? 0.35f : 1.0f) : 0.0f;
            float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
            float w_mis_d = 1.0f;
            if (do_mis_d) {
                float pdf_d_mis = fmaxf(dot3(norm, wi), 0.0f) * 0.318309886f;
                w_mis_d = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_d_mis * pdf_d_mis, 1e-12f);
            }
            direct_diff = mul3(rd_c, sc * w_mis_d);
            float w_mis_s = 1.0f;
            bool do_spec_mis = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19)
                ? (sf > 0.04f && rough < 0.72f)
                : ((gi_mode == 2 || gi_mode == 4 || gi_mode == 5 || gi_mode == 6) && sf > 0.15f && rough < 0.48f);
            if (do_spec_mis) {
                f3 h = norm3(add3(wo, wi));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = mul3(rs_c, sc * w_mis_s);
        }
    }

    float sun_blk = 0.0f;
    if (sun_vis_in != nullptr && (env[4] + env[5] + env[6]) > 1e-4f) {
        float4 sv = sun_vis_in[pix];
        sun_blk = fmaxf(sv.y, 0.0f);
        float sun_vis = fminf(fmaxf(sv.x, 0.0f), 1.0f);
        if (sun_vis > 0.005f) {
            f3 rd_s, rs_s, wi_s; float d_s, ap_s;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, 2, 0, sv.z, sv.w, emissives, num_emit, env, &rd_s, &rs_s, &wi_s, &d_s, &ap_s);
            float fog_t = env[7];
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float inv_p = (t_cam * sun_vis) / fmaxf(ap_s, 1e-4f);
            bool do_mis_d_s = (gi_mode >= 7 && gi_mode <= 11) || gi_mode == 17 || gi_mode == 18 || gi_mode == 19;
            float w_mis_ds = 1.0f;
            if (do_mis_d_s) {
                float pdf_d_s = fmaxf(dot3(norm, wi_s), 0.0f) * 0.318309886f;
                w_mis_ds = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_d_s * pdf_d_s, 1e-12f);
            }
            direct_diff = add3(direct_diff, mul3(rd_s, inv_p * w_mis_ds));
            float w_mis_s = 1.0f;
            bool do_spec_mis_s = (gi_mode == 7 || gi_mode == 8 || gi_mode == 9 || gi_mode == 10 || gi_mode == 11 || gi_mode == 16 || gi_mode == 17 || gi_mode == 18 || gi_mode == 19) ? (sf > 0.04f && rough < 0.72f) : (sf > 0.15f && rough < 0.48f);
            if (do_spec_mis_s) {
                f3 h = norm3(add3(wo, wi_s));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, __ldg(&g_ggx_alpha_min)), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (ap_s * ap_s) / fmaxf(ap_s * ap_s + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = add3(direct_spec, mul3(rs_s, inv_p * w_mis_s));
        }
    }

    f3 godray = mk3(0.0f, 0.0f, 0.0f);
    if (s0_t >= 0.0f) {
        float fog_t = env[7];
        float t_max = fminf(pt.w, 28.0f);
        float dt = t_max * 0.5f;
        f3 ray_d = mul3(wo, -1.0f);
        f3 sdir = mk3(env[0], env[1], env[2]);
        f3 srad = mk3(env[4], env[5], env[6]);
        f3 sig_s = mk3(env[15], env[16], env[17]);
        float g = fminf(fmaxf(env[14], 0.0f), 0.82f);
        float phase = hg_phase(dot3(ray_d, sdir), g);
        float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
        float coeff = phase * sun_sa * 4.5f;
        if (__float_as_uint(shared_hit_out[(total + pix) * 2 + 1].y) == 0U) {
            float w = expf(-fog_t * s0_t) * dt * coeff;
            godray.x += w * sig_s.x * srad.x; godray.y += w * sig_s.y * srad.y; godray.z += w * sig_s.z * srad.z;
        }
        if (__float_as_uint(shared_hit_out[(2 * total + pix) * 2 + 1].y) == 0U) {
            float w = expf(-fog_t * s1_t) * dt * coeff;
            godray.x += w * sig_s.x * srad.x; godray.y += w * sig_s.y * srad.y; godray.z += w * sig_s.z * srad.z;
        }
    }
    if (vol_shaft_out != nullptr) {
        vol_shaft_out[pix] = make_float4(godray.x, godray.y, godray.z, 1.0f);
    } else {
        direct_diff = add3(direct_diff, godray);
    }
    res_b_out[pix].z = 0.0f; res_b_out[pix].w = 0.0f;

    if (dual_lobe) {
        float wd = 1.0f - sf;
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
        float dm = (gi_mode == 16) ? 4096.0f : 1e9f;
        if (direct_diff_out != nullptr) {
            direct_diff_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), sun_blk);
            diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            diff_irrad_out[pix] = make_float4(fminf(direct_diff.x / dk0, dm), fminf(direct_diff.y / dk1, dm), fminf(direct_diff.z / dk2, dm), 1.0f);
        }
        spec_irrad_out[pix] = make_float4(fminf(direct_spec.x / sk0, dm), fminf(direct_spec.y / sk1, dm), fminf(direct_spec.z / sk2, dm), 1.0f);
    } else {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        f3 tot = add3(direct_diff, direct_spec);
        diff_irrad_out[pix] = make_float4(tot.x / eff.x, tot.y / eff.y, tot.z / eff.z, 1.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

extern "C" __global__ void tlas_v5_mb3_filter_sh_nvc_kernel(
    const float4* __restrict__ mb3_sh_ray_in,
    const float4* __restrict__ mb3_sh_rgb_cv_in,
    int n_sh,
    const float* __restrict__ nvc_params,
    const float2* __restrict__ nvc_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ mb3_l_known,
    float4* __restrict__ shared_ray_out,
    float4* __restrict__ nvc_sh_rgb_cv_out,
    float2* __restrict__ nvc_sh_meta_out,
    int* __restrict__ nvc_counts,
    int nvc_mode, float nvc_p_uni, unsigned long long seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sh) return;
    atomicAdd(&nvc_counts[3], 1);

    float4 r0 = __ldg(&mb3_sh_ray_in[i * 2 + 0]);
    float4 r1 = __ldg(&mb3_sh_ray_in[i * 2 + 1]);
    float4 rc = __ldg(&mb3_sh_rgb_cv_in[i]);
    float q_dist = fminf(r1.w, 50.0f);

    float v_hat = 0.0f;
    float p_keep = 1.0f;
    if (nvc_mode == 3 || nvc_mode == 5) {
        v_hat = nvc_predict_mlp(nvc_params, world_box, r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, q_dist);
        p_keep = nvc_keep_prob(v_hat, NVC_P_MIN);
    } else if (nvc_mode == 4) {
        v_hat = 0.0f;
        p_keep = fminf(fmaxf(nvc_p_uni, 0.05f), 1.0f);
    } else if (nvc_mode == 6) {
        v_hat = nvc_predict_hash_only(nvc_ema, world_box, r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, q_dist);
        p_keep = nvc_keep_prob(v_hat, NVC_P_MIN);
    }

    unsigned long long rng;
    pcg_init(seed ^ 0xA17C93F1ULL, (unsigned long long)i + 53ULL, &rng);
    if (rng_f32(&rng) < p_keep) {
        int slot = atomicAdd(&nvc_counts[2], 1);
        shared_ray_out[slot * 2 + 0] = r0;
        shared_ray_out[slot * 2 + 1] = r1;
        nvc_sh_rgb_cv_out[slot] = rc;
        nvc_sh_meta_out[slot] = make_float2(v_hat, p_keep);
    } else if (v_hat != 0.0f) {
        int cv_idx = __float_as_int(rc.w);
        atomicAdd(&mb3_l_known[cv_idx].x, rc.x * v_hat);
        atomicAdd(&mb3_l_known[cv_idx].y, rc.y * v_hat);
        atomicAdd(&mb3_l_known[cv_idx].z, rc.z * v_hat);
    }
}

extern "C" __global__ void tlas_v5_mb3_accum_shadow_nvc_kernel(
    const float4* __restrict__ shared_ray_in,
    const float4* __restrict__ shared_hit_out,
    const float4* __restrict__ nvc_sh_rgb_cv_in,
    const float2* __restrict__ nvc_sh_meta_in,
    float4* __restrict__ mb3_l_known,
    float4* __restrict__ nvc_train_rec,
    int* __restrict__ nvc_counts,
    int n_sh_traced, int nvc_mode, unsigned int frame_hash
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sh_traced) return;
    unsigned int occ = __float_as_uint(shared_hit_out[i * 2 + 1].y);
    float v_ray = (occ == 0U) ? 1.0f : 0.0f;
    float2 mp = __ldg(&nvc_sh_meta_in[i]);
    float v_hat = mp.x;
    float p_keep = fmaxf(mp.y, 0.05f);
    float v_est = v_hat + (v_ray - v_hat) / p_keep;

    float4 rc = __ldg(&nvc_sh_rgb_cv_in[i]);
    int cv_idx = __float_as_int(rc.w);
    atomicAdd(&mb3_l_known[cv_idx].x, rc.x * v_est);
    atomicAdd(&mb3_l_known[cv_idx].y, rc.y * v_est);
    atomicAdd(&mb3_l_known[cv_idx].z, rc.z * v_est);

    if ((nvc_mode == 3 || nvc_mode == 6) && (((unsigned int)i * 2654435761U ^ frame_hash) & 127U) == 0U) {
        int ti = atomicAdd(&nvc_counts[4], 1);
        if (ti < NVC_TRAIN_CAP) {
            float4 r0 = __ldg(&shared_ray_in[i * 2 + 0]);
            float4 r1 = __ldg(&shared_ray_in[i * 2 + 1]);
            nvc_train_rec[ti * 2 + 0] = make_float4(r0.x, r0.y, r0.z, fminf(r1.w, 50.0f));
            nvc_train_rec[ti * 2 + 1] = make_float4(r1.x, r1.y, r1.z, v_ray);
        }
    }
}


