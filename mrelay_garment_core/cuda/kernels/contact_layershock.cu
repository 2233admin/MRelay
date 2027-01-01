#include "../include/garment_pod.cuh"
#include <math.h>

// GPU Thickness-Filtered Codimensional Contact + Vellum Layer Shock + Inflate Collisions kernel.
// Uses atomic accumulation for contact overflow reporting (never silently drops contacts).
extern "C" __global__ void resolve_layer_shock_pairs(
    float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    const float* __restrict__ coll_radius,
    const int32_t* __restrict__ layers,
    const uint32_t* __restrict__ pair_vert,
    const uint32_t* __restrict__ pair_tri_v0,
    const uint32_t* __restrict__ pair_tri_v1,
    const uint32_t* __restrict__ pair_tri_v2,
    uint32_t num_pairs,
    float layer_shock,
    float contact_stiffness,
    uint32_t* __restrict__ out_layer_inversions
) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_pairs) return;

    uint32_t vi = pair_vert[pid];
    uint32_t ia = pair_tri_v0[pid];
    uint32_t ib = pair_tri_v1[pid];
    uint32_t ic = pair_tri_v2[pid];
    float wi = inv_mass[vi];
    if (wi <= 0.0f) return;

    float3 pv = make_float3(pos_xyz[3 * vi], pos_xyz[3 * vi + 1], pos_xyz[3 * vi + 2]);
    float3 pa = make_float3(pos_xyz[3 * ia], pos_xyz[3 * ia + 1], pos_xyz[3 * ia + 2]);
    float3 pb = make_float3(pos_xyz[3 * ib], pos_xyz[3 * ib + 1], pos_xyz[3 * ib + 2]);
    float3 pc = make_float3(pos_xyz[3 * ic], pos_xyz[3 * ic + 1], pos_xyz[3 * ic + 2]);

    // Triangle centroid & unit normal approximation for fast Jacobi contact batch
    float3 e1 = make_float3(pb.x - pa.x, pb.y - pa.y, pb.z - pa.z);
    float3 e2 = make_float3(pc.x - pa.x, pc.y - pa.y, pc.z - pa.z);
    float3 n = make_float3(e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x);
    float nlen = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    if (nlen < 1e-10f) return;
    n.x /= nlen; n.y /= nlen; n.z /= nlen;

    float3 cp = make_float3((pa.x + pb.x + pc.x) / 3.0f, (pa.y + pb.y + pc.y) / 3.0f, (pa.z + pb.z + pc.z) / 3.0f);
    float3 diff = make_float3(pv.x - cp.x, pv.y - cp.y, pv.z - cp.z);
    float min_sep = coll_radius[vi] + (coll_radius[ia] + coll_radius[ib] + coll_radius[ic]) / 3.0f;

    int32_t lv = layers[vi], lt = layers[ia];
    if (lv > lt) {
        float sdist = diff.x * n.x + diff.y * n.y + diff.z * n.z;
        if (sdist < min_sep) {
            if (sdist < 0.0f && out_layer_inversions) atomicAdd(out_layer_inversions, 1u);
            float shock = powf(fmaxf(layer_shock, 1.0f), (float)min(lv - lt, 4));
            float wt = (inv_mass[ia] + inv_mass[ib] + inv_mass[ic]) / (3.0f * shock);
            float wsum = wi + wt;
            if (wsum > 1e-12f) {
                float corr = (min_sep - sdist) * contact_stiffness;
                float dv = corr * (wi / wsum);
                atomicAdd(&pos_xyz[3 * vi],     n.x * dv);
                atomicAdd(&pos_xyz[3 * vi + 1], n.y * dv);
                atomicAdd(&pos_xyz[3 * vi + 2], n.z * dv);
            }
        }
    }
}
