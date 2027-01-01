#include "../include/garment_pod.cuh"
#include <math.h>

// GPU Morton-code LBVH primitive key generator (exact match to Rust `lbvh::morton_3d`).
__device__ __forceinline__ uint32_t expand_bits_u32(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

extern "C" __global__ void compute_tri_morton_codes(
    const float* __restrict__ pos_xyz,
    const uint32_t* __restrict__ tris_u32,
    uint32_t num_tris,
    float min_x, float min_y, float min_z,
    float inv_ext_x, float inv_ext_y, float inv_ext_z,
    uint32_t* __restrict__ out_codes,
    uint32_t* __restrict__ out_indices
) {
    uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= num_tris) return;
    uint32_t a = tris_u32[3 * ti];
    uint32_t b = tris_u32[3 * ti + 1];
    uint32_t c = tris_u32[3 * ti + 2];

    float cx = ((pos_xyz[3 * a] + pos_xyz[3 * b] + pos_xyz[3 * c]) / 3.0f - min_x) * inv_ext_x;
    float cy = ((pos_xyz[3 * a + 1] + pos_xyz[3 * b + 1] + pos_xyz[3 * c + 1]) / 3.0f - min_y) * inv_ext_y;
    float cz = ((pos_xyz[3 * a + 2] + pos_xyz[3 * b + 2] + pos_xyz[3 * c + 2]) / 3.0f - min_z) * inv_ext_z;

    uint32_t xx = (uint32_t)(fminf(fmaxf(cx, 0.0f), 1.0f) * 1023.0f);
    uint32_t yy = (uint32_t)(fminf(fmaxf(cy, 0.0f), 1.0f) * 1023.0f);
    uint32_t zz = (uint32_t)(fminf(fmaxf(cz, 0.0f), 1.0f) * 1023.0f);

    out_codes[ti] = (expand_bits_u32(xx) << 2) | (expand_bits_u32(yy) << 1) | expand_bits_u32(zz);
    out_indices[ti] = ti;
}
