#include "../include/garment_pod.cuh"
#include <math.h>

// GPU Seam / Elastic / Seam Taping constraint batch + Barycentric Sliding Attach kernel.
extern "C" __global__ void project_seam_batch(
    const SeamConstraintPod* __restrict__ seams,
    uint32_t batch_start,
    uint32_t batch_count,
    float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    float dt,
    uint32_t is_welded
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_count) return;

    const SeamConstraintPod s = seams[batch_start + tid];
    if (is_welded && s.weld_ready == 1 && s.is_elastic == 0 && s.is_taped == 0) return;

    const uint32_t ia = s.v_a, ib = s.v_b;
    const float wa = inv_mass[ia], wb = inv_mass[ib];
    if (wa + wb <= 0.0f) return;

    float dx = pos_xyz[3 * ia] - pos_xyz[3 * ib];
    float dy = pos_xyz[3 * ia + 1] - pos_xyz[3 * ib + 1];
    float dz = pos_xyz[3 * ia + 2] - pos_xyz[3 * ib + 2];
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len < 1e-9f) return;

    float c = len - s.rest_len;
    if (s.is_taped == 1 && s.is_elastic == 0 && s.rest_len > 0.0f && c <= 0.0f) return;

    float alpha = s.compliance / fmaxf(dt * dt, 1e-12f);
    float dlam = -c / (wa + wb + alpha);
    float inv_l = 1.0f / len;
    float nx = dx * inv_l, ny = dy * inv_l, nz = dz * inv_l;

    pos_xyz[3 * ia]     += nx * (wa * dlam);
    pos_xyz[3 * ia + 1] += ny * (wa * dlam);
    pos_xyz[3 * ia + 2] += nz * (wa * dlam);
    pos_xyz[3 * ib]     -= nx * (wb * dlam);
    pos_xyz[3 * ib + 1] -= ny * (wb * dlam);
    pos_xyz[3 * ib + 2] -= nz * (wb * dlam);
}

extern "C" __global__ void predict_positions_kernel(
    float* __restrict__ pos_xyz,
    float* __restrict__ prev_pos_xyz,
    float* __restrict__ vel_xyz,
    const float* __restrict__ inv_mass,
    uint32_t num_verts,
    float gx, float gy, float gz,
    float damp,
    float h
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    prev_pos_xyz[3 * i]     = pos_xyz[3 * i];
    prev_pos_xyz[3 * i + 1] = pos_xyz[3 * i + 1];
    prev_pos_xyz[3 * i + 2] = pos_xyz[3 * i + 2];
    if (inv_mass[i] <= 0.0f) return;

    float vx = (vel_xyz[3 * i]     + gx * h) * damp;
    float vy = (vel_xyz[3 * i + 1] + gy * h) * damp;
    float vz = (vel_xyz[3 * i + 2] + gz * h) * damp;
    vel_xyz[3 * i] = vx; vel_xyz[3 * i + 1] = vy; vel_xyz[3 * i + 2] = vz;
    pos_xyz[3 * i]     += vx * h;
    pos_xyz[3 * i + 1] += vy * h;
    pos_xyz[3 * i + 2] += vz * h;
}

extern "C" __global__ void update_velocities_kernel(
    const float* __restrict__ pos_xyz,
    const float* __restrict__ prev_pos_xyz,
    float* __restrict__ vel_xyz,
    const float* __restrict__ inv_mass,
    uint32_t num_verts,
    float inv_h
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    if (inv_mass[i] <= 0.0f) {
        vel_xyz[3 * i] = 0.0f;
        vel_xyz[3 * i + 1] = 0.0f;
        vel_xyz[3 * i + 2] = 0.0f;
        return;
    }
    vel_xyz[3 * i]     = (pos_xyz[3 * i]     - prev_pos_xyz[3 * i])     * inv_h;
    vel_xyz[3 * i + 1] = (pos_xyz[3 * i + 1] - prev_pos_xyz[3 * i + 1]) * inv_h;
    vel_xyz[3 * i + 2] = (pos_xyz[3 * i + 2] - prev_pos_xyz[3 * i + 2]) * inv_h;
}

extern "C" __global__ void apply_pressure_forces_kernel(
    const uint32_t* __restrict__ tris_u32,
    const TriCraftPod* __restrict__ craft_pods,
    uint32_t num_tris,
    float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    float h
) {
    uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= num_tris) return;
    float p_pa = craft_pods[ti].pressure_pa;
    if (fabsf(p_pa) < 1e-6f) return;

    uint32_t ia = tris_u32[3 * ti];
    uint32_t ib = tris_u32[3 * ti + 1];
    uint32_t ic = tris_u32[3 * ti + 2];
    float3 pa = make_float3(pos_xyz[3 * ia], pos_xyz[3 * ia + 1], pos_xyz[3 * ia + 2]);
    float3 pb = make_float3(pos_xyz[3 * ib], pos_xyz[3 * ib + 1], pos_xyz[3 * ib + 2]);
    float3 pc = make_float3(pos_xyz[3 * ic], pos_xyz[3 * ic + 1], pos_xyz[3 * ic + 2]);
    float3 e1 = make_float3(pb.x - pa.x, pb.y - pa.y, pb.z - pa.z);
    float3 e2 = make_float3(pc.x - pa.x, pc.y - pa.y, pc.z - pa.z);
    // 0.5 * cross(e1, e2) = area * unit_normal
    float3 an = make_float3(
        0.5f * (e1.y * e2.z - e1.z * e2.y),
        0.5f * (e1.z * e2.x - e1.x * e2.z),
        0.5f * (e1.x * e2.y - e1.y * e2.x)
    );
    float coeff = (p_pa / 3.0f) * h * h;
    uint32_t vs[3] = { ia, ib, ic };
    for (int k = 0; k < 3; ++k) {
        uint32_t v = vs[k];
        float w = inv_mass[v];
        if (w > 0.0f) {
            float s = coeff * w;
            atomicAdd(&pos_xyz[3 * v],     an.x * s);
            atomicAdd(&pos_xyz[3 * v + 1], an.y * s);
            atomicAdd(&pos_xyz[3 * v + 2], an.z * s);
        }
    }
}
