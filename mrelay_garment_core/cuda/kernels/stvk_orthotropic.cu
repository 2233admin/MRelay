#include "../include/garment_pod.cuh"
#include <math.h>

__device__ __forceinline__ float3 f3_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 f3_scale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float f3_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float f3_norm(float3 a) { return sqrtf(f3_dot(a, a)); }

// Exact GPU mirror of Rust `kernels_cpu::project_tri_stvk`:
// Coupled 3x3 Orthotropic StVK membrane XPBD over conflict-free color batches.
extern "C" __global__ void project_tri_stvk_batch(
    const TriStvkConstraintPod* __restrict__ constraints,
    uint32_t batch_start,
    uint32_t batch_count,
    float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    float dt,
    float* __restrict__ out_tri_strain,
    float* __restrict__ out_tri_stress_kpa
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_count) return;

    const uint32_t cid = batch_start + tid;
    const TriStvkConstraintPod c = constraints[cid];

    const uint32_t i0 = c.v[0], i1 = c.v[1], i2 = c.v[2];
    const float w0 = inv_mass[i0], w1 = inv_mass[i1], w2 = inv_mass[i2];
    if (w0 + w1 + w2 <= 0.0f || c.rest_area <= 1e-12f) return;

    float3 x0 = make_float3(pos_xyz[3 * i0], pos_xyz[3 * i0 + 1], pos_xyz[3 * i0 + 2]);
    float3 x1 = make_float3(pos_xyz[3 * i1], pos_xyz[3 * i1 + 1], pos_xyz[3 * i1 + 2]);
    float3 x2 = make_float3(pos_xyz[3 * i2], pos_xyz[3 * i2 + 1], pos_xyz[3 * i2 + 2]);

    float3 e1 = f3_sub(x1, x0);
    float3 e2 = f3_sub(x2, x0);

    float d00 = c.dm_inv[0], d10 = c.dm_inv[1], d01 = c.dm_inv[2], d11 = c.dm_inv[3];
    float3 f_u = f3_add(f3_scale(e1, d00), f3_scale(e2, d10));
    float3 f_v = f3_add(f3_scale(e1, d01), f3_scale(e2, d11));

    float e_uu = 0.5f * (f3_dot(f_u, f_u) - 1.0f);
    float e_vv = 0.5f * (f3_dot(f_v, f_v) - 1.0f);
    float gamma_uv = f3_dot(f_u, f_v);

    float ku = (e_uu < 0.0f) ? fmaxf(c.stretch_warp * c.comp_ratio, 1e-3f) : c.stretch_warp;
    float kv = (e_vv < 0.0f) ? fmaxf(c.stretch_weft * c.comp_ratio, 1e-3f) : c.stretch_weft;
    float ks = fmaxf(c.shear, 1e-3f);
    float nu = fminf(fmaxf(c.poisson, 0.0f), 0.48f);

    float sqrt_kukv = sqrtf(ku * kv);
    float inv_area_dt2 = 1.0f / fmaxf(c.rest_area * dt * dt, 1e-12f);
    float alpha00 = inv_area_dt2 / ku;
    float alpha11 = inv_area_dt2 / kv;
    float alpha01 = -inv_area_dt2 * (nu / sqrt_kukv);
    float alpha22 = inv_area_dt2 / ks;

    float b0_u = -(d00 + d10), b1_u = d00, b2_u = d10;
    float b0_v = -(d01 + d11), b1_v = d01, b2_v = d11;

    float3 g_u0 = f3_scale(f_u, b0_u), g_u1 = f3_scale(f_u, b1_u), g_u2 = f3_scale(f_u, b2_u);
    float3 g_v0 = f3_scale(f_v, b0_v), g_v1 = f3_scale(f_v, b1_v), g_v2 = f3_scale(f_v, b2_v);
    float3 g_s0 = f3_add(f3_scale(f_u, b0_v), f3_scale(f_v, b0_u));
    float3 g_s1 = f3_add(f3_scale(f_u, b1_v), f3_scale(f_v, b1_u));
    float3 g_s2 = f3_add(f3_scale(f_u, b2_v), f3_scale(f_v, b2_u));

    double m00 = (double)(w0 * f3_dot(g_u0, g_u0) + w1 * f3_dot(g_u1, g_u1) + w2 * f3_dot(g_u2, g_u2) + alpha00);
    double m01 = (double)(w0 * f3_dot(g_u0, g_v0) + w1 * f3_dot(g_u1, g_v1) + w2 * f3_dot(g_u2, g_v2) + alpha01);
    double m02 = (double)(w0 * f3_dot(g_u0, g_s0) + w1 * f3_dot(g_u1, g_s1) + w2 * f3_dot(g_u2, g_s2));
    double m11 = (double)(w0 * f3_dot(g_v0, g_v0) + w1 * f3_dot(g_v1, g_v1) + w2 * f3_dot(g_v2, g_v2) + alpha11);
    double m12 = (double)(w0 * f3_dot(g_v0, g_s0) + w1 * f3_dot(g_v1, g_s1) + w2 * f3_dot(g_v2, g_s2));
    double m22 = (double)(w0 * f3_dot(g_s0, g_s0) + w1 * f3_dot(g_s1, g_s1) + w2 * f3_dot(g_s2, g_s2) + alpha22);

    double c00 = m11 * m22 - m12 * m12;
    double c01 = -(m01 * m22 - m12 * m02);
    double c02 = m01 * m12 - m11 * m02;
    double c11 = m00 * m22 - m02 * m02;
    double c12 = -(m00 * m12 - m01 * m02);
    double c22 = m00 * m11 - m01 * m01;
    double det = m00 * c00 + m01 * c01 + m02 * c02;

    if (fabs(det) > 1e-24) {
        double inv_det = 1.0 / det;
        float dl0 = (float)((c00 * (-e_uu) + c01 * (-e_vv) + c02 * (-gamma_uv)) * inv_det);
        float dl1 = (float)((c01 * (-e_uu) + c11 * (-e_vv) + c12 * (-gamma_uv)) * inv_det);
        float dl2 = (float)((c02 * (-e_uu) + c12 * (-e_vv) + c22 * (-gamma_uv)) * inv_det);

        x0 = f3_add(x0, f3_scale(f3_add(f3_add(f3_scale(g_u0, dl0), f3_scale(g_v0, dl1)), f3_scale(g_s0, dl2)), w0));
        x1 = f3_add(x1, f3_scale(f3_add(f3_add(f3_scale(g_u1, dl0), f3_scale(g_v1, dl1)), f3_scale(g_s1, dl2)), w1));
        x2 = f3_add(x2, f3_scale(f3_add(f3_add(f3_scale(g_u2, dl0), f3_scale(g_v2, dl1)), f3_scale(g_s2, dl2)), w2));
    }

    pos_xyz[3 * i0] = x0.x; pos_xyz[3 * i0 + 1] = x0.y; pos_xyz[3 * i0 + 2] = x0.z;
    pos_xyz[3 * i1] = x1.x; pos_xyz[3 * i1 + 1] = x1.y; pos_xyz[3 * i1 + 2] = x1.z;
    pos_xyz[3 * i2] = x2.x; pos_xyz[3 * i2 + 1] = x2.y; pos_xyz[3 * i2 + 2] = x2.z;

    if (out_tri_strain && out_tri_stress_kpa) {
        float su = f3_norm(f_u), sv = f3_norm(f_v);
        float inv_1mnu2 = 1.0f / fmaxf(1.0f - nu * nu, 0.1f);
        float s_uu = inv_1mnu2 * (ku * e_uu + nu * sqrt_kukv * e_vv);
        float s_vv = inv_1mnu2 * (nu * sqrt_kukv * e_uu + kv * e_vv);
        float s_uv = ks * gamma_uv;
        out_tri_strain[cid] = fmaxf(fabsf(su - 1.0f), fabsf(sv - 1.0f));
        out_tri_stress_kpa[cid] = sqrtf(fmaxf(s_uu * s_uu - s_uu * s_vv + s_vv * s_vv + 3.0f * s_uv * s_uv, 0.0f));
    }
}
