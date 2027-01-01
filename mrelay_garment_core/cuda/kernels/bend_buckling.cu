#include "../include/garment_pod.cuh"
#include <math.h>

__device__ __forceinline__ float3 v_add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 v_sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 v_scale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float v_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 v_cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

// Exact GPU mirror of Rust `kernels_cpu::project_bend_buckling`:
// Anisotropic dihedral bending + Buckling Stiffness Dropoff + Vellum Plasticity.
extern "C" __global__ void project_bend_buckling_batch(
    BendConstraintPod* __restrict__ bends,
    uint32_t batch_start,
    uint32_t batch_count,
    float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    float dt
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_count) return;

    BendConstraintPod b = bends[batch_start + tid];
    const uint32_t i0 = b.v[0], i1 = b.v[1], i2 = b.v[2], i3 = b.v[3];
    const float w0 = inv_mass[i0], w1 = inv_mass[i1], w2 = inv_mass[i2], w3 = inv_mass[i3];
    if (w0 + w1 + w2 + w3 <= 0.0f || b.bend_stiff <= 0.0f) return;

    float3 p0 = make_float3(pos_xyz[3 * i0], pos_xyz[3 * i0 + 1], pos_xyz[3 * i0 + 2]);
    float3 p1 = make_float3(pos_xyz[3 * i1], pos_xyz[3 * i1 + 1], pos_xyz[3 * i1 + 2]);
    float3 p2 = make_float3(pos_xyz[3 * i2], pos_xyz[3 * i2 + 1], pos_xyz[3 * i2 + 2]);
    float3 p3 = make_float3(pos_xyz[3 * i3], pos_xyz[3 * i3 + 1], pos_xyz[3 * i3 + 2]);

    float3 e = v_sub(p1, p0);
    float e_len = sqrtf(v_dot(e, e));
    if (e_len < 1e-8f) return;
    float3 e_hat = v_scale(e, 1.0f / e_len);

    float3 n1 = v_cross(e, v_sub(p2, p0));
    float3 n2 = v_cross(v_sub(p3, p0), e);
    float n1_len2 = v_dot(n1, n1);
    float n2_len2 = v_dot(n2, n2);
    if (n1_len2 < 1e-14f || n2_len2 < 1e-14f) return;

    float3 n1h = v_scale(n1, rsqrtf(n1_len2));
    float3 n2h = v_scale(n2, rsqrtf(n2_len2));
    float cos_a = fminf(fmaxf(v_dot(n1h, n2h), -1.0f), 1.0f);
    float sin_a = v_dot(v_cross(n1h, n2h), e_hat);
    float phi = atan2f(sin_a, cos_a);

    float dphi = phi - b.rest_angle;
    const float PI = 3.14159265359f;
    if (dphi > PI) dphi -= 2.0f * PI;
    else if (dphi < -PI) dphi += 2.0f * PI;

    float abs_dphi = fabsf(dphi);
    if (b.plastic_rate > 0.0f && abs_dphi > b.plastic_thresh_rad) {
        float excess = abs_dphi - b.plastic_thresh_rad;
        float sgn = (dphi >= 0.0f) ? 1.0f : -1.0f;
        float shift = excess * fminf(fmaxf(b.plastic_rate, 0.0f), 1.0f) * sgn;
        b.rest_angle = fminf(fmaxf(b.rest_angle + shift, -PI), PI);
        b.plastic_thresh_rad += excess * fmaxf(b.plastic_hardening, 0.0f) * b.plastic_rate;
        bends[batch_start + tid] = b;
        dphi = phi - b.rest_angle;
        abs_dphi = fabsf(dphi);
    }

    float k_eff = (abs_dphi <= b.buckling_angle_rad)
        ? b.bend_stiff
        : b.bend_stiff * fminf(fmaxf(b.buckling_stiffness, 0.01f), 1.0f);
    if (k_eff <= 1e-12f) return;

    float3 g2 = v_scale(n1, -e_len / n1_len2);
    float3 g3 = v_scale(n2, -e_len / n2_len2);
    float c0_1 = v_dot(v_sub(p2, p1), e_hat) / e_len;
    float c0_2 = v_dot(v_sub(p3, p1), e_hat) / e_len;
    float c1_1 = -v_dot(v_sub(p2, p0), e_hat) / e_len;
    float c1_2 = -v_dot(v_sub(p3, p0), e_hat) / e_len;
    float3 g0 = v_add(v_scale(g2, c0_1), v_scale(g3, c0_2));
    float3 g1 = v_add(v_scale(g2, c1_1), v_scale(g3, c1_2));

    float denom = w0 * v_dot(g0, g0) + w1 * v_dot(g1, g1) + w2 * v_dot(g2, g2) + w3 * v_dot(g3, g3);
    float alpha = 1.0f / fmaxf(k_eff * dt * dt * fmaxf(b.rest_edge_len, 1e-3f), 1e-12f);
    if (denom + alpha < 1e-12f) return;
    float dlam = -dphi / (denom + alpha);

    p0 = v_add(p0, v_scale(g0, w0 * dlam));
    p1 = v_add(p1, v_scale(g1, w1 * dlam));
    p2 = v_add(p2, v_scale(g2, w2 * dlam));
    p3 = v_add(p3, v_scale(g3, w3 * dlam));

    pos_xyz[3 * i0] = p0.x; pos_xyz[3 * i0 + 1] = p0.y; pos_xyz[3 * i0 + 2] = p0.z;
    pos_xyz[3 * i1] = p1.x; pos_xyz[3 * i1 + 1] = p1.y; pos_xyz[3 * i1 + 2] = p1.z;
    pos_xyz[3 * i2] = p2.x; pos_xyz[3 * i2 + 1] = p2.y; pos_xyz[3 * i2 + 2] = p2.z;
    pos_xyz[3 * i3] = p3.x; pos_xyz[3 * i3 + 1] = p3.y; pos_xyz[3 * i3 + 2] = p3.z;
}
